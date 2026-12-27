"""Curated model defaults: the launch settings a model starts with here (D115).

A default belongs to a model id, or to a pattern with ``*``. It stands where "nothing saved"
used to mean "all automatic": a model without saved settings of its own launches with it,
and settings somebody saved always win. Nothing is copied into the saved settings, so a
default that is corrected reaches every model that follows it.

A default can name the cards it was made for (``2x RTX 5090``). It applies only where those
cards exist. A model that follows it loads there when it can, else wherever it fits, and
never against cards a request or a lease names. A model can have one for each set: it starts
with the preferred one, else the newest. Another is chosen with :func:`use_default`, which
saves that choice, and a saved choice of cards is binding.

Some ship with the program (``data/model_defaults.json``); the rest are added on this
machine, by a person or by an agent, and win over a shipped one with the same match.

The values are the model maker's wherever the maker gives one: samplers and native context
from the model card. ``source`` says where they were read, ``note`` why one differs. What
the maker cannot know (cache type, slots, micro-batch) is chosen for these cards.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache
from importlib import resources
from typing import Any

from pydantic import ValidationError

from studioforge.core.tested import tested_configs
from studioforge.errors import BadRequestError, ModelNotFoundError, StudioForgeError
from studioforge.logging import get_logger
from studioforge.types import ModelSettings

log = get_logger(__name__)

__all__ = [
    "ModelDefault",
    "check",
    "clean_settings",
    "delete_default",
    "defaults_for",
    "find_default",
    "is_in_use",
    "listing",
    "parse_cards",
    "pick",
    "read_defaults",
    "save_default",
    "shipped_defaults",
    "use_default",
]

#: State of one model on one machine, not a way to launch it.
_NOT_A_DEFAULT = frozenset({"pinned", "adapters"})

#: Setting -> the name a tested configuration has for it (:mod:`studioforge.core.tested`).
_MEASURED_AS = {
    "ctx_size": "ctx_per_slot",
    "parallel": "parallel",
    "kv_cache_type": "kv_cache_type",
    "kv_cache_type_v": "kv_cache_type_v",
    "ubatch_size": "ubatch",
    "split_mode": "split_mode",
    "engine_tag": "engine_tag",
}

_MAX_RUNS = 1000

#: The cards of this machine, ``(CUDA index, "RTX 5090")``.
Cards = Sequence[tuple[int, str]]

#: Settings that say on which cards, which is what ``cards`` is for.
_PLACEMENT = ("allowed_devices", "device_override", "prefer_single_gpu")


def parse_cards(text: str) -> tuple[int, str] | None:
    """``"2x RTX 5090"`` as ``(2, "RTX 5090")``; ``None`` for "any cards"."""
    text = " ".join(text.split())
    if not text:
        return None
    found = re.fullmatch(r"(?:(\d{1,2})\s*x\s+)?([A-Za-z].*)", text, re.IGNORECASE)
    if found is None or found[1] in ("0", "00"):
        raise BadRequestError(
            'cards must look like "2x RTX 5090" or "1x RTX 3090", or be empty for any',
            param="cards",
        )
    return int(found[1] or 1), found[2]


@dataclass(frozen=True)
class ModelDefault:
    match: str
    settings: dict[str, Any]
    #: ``"2x RTX 5090"``, or empty: whatever the planner picks.
    cards: str = ""
    preferred: bool = False
    #: Where the maker's values were read: the model card's address.
    source: str = ""
    note: str = ""
    shipped: bool = False
    updated_at: float | None = None

    def fits(self, model_id: str) -> bool:
        if self.match.casefold() == model_id.casefold():
            return True
        # ``[`` is an ordinary character in a model id; only ``*`` is special.
        pattern = self.match.casefold().replace("[", "[[]").replace("?", "[?]")
        return "*" in pattern and fnmatchcase(model_id.casefold(), pattern)

    @property
    def key(self) -> tuple[str, str]:
        return self.match.casefold(), self.cards.casefold()

    def placement(self, here: Cards) -> dict[str, Any] | None:
        """The settings that say where, or ``None`` when this machine lacks the cards."""
        wanted = parse_cards(self.cards)
        if wanted is None:
            return {}
        count, name = wanted
        have = [index for index, card in here if card.casefold() == name.casefold()]
        if len(have) < count:
            return None
        out: dict[str, Any] = {"allowed_devices": have}
        if count == 1:
            out["prefer_single_gpu"] = True
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "match": self.match,
            "cards": self.cards,
            "preferred": self.preferred,
            "settings": dict(self.settings),
            "source": self.source,
            "note": self.note,
            "shipped": self.shipped,
            "updated_at": self.updated_at,
        }


def clean_settings(values: Mapping[str, Any]) -> dict[str, Any]:
    """``values`` as a default holds them: known, valid, and without the empty ones."""
    known = set(ModelSettings.model_fields)
    for name in values:
        if name not in known:
            raise BadRequestError(f"unknown settings field: {name}", param=name)
        if name in _NOT_A_DEFAULT:
            raise BadRequestError(
                f"{name} belongs to one model, not to a default; set it on the model", param=name
            )
    given = {name: value for name, value in values.items() if value is not None}
    try:
        model = ModelSettings.model_validate(given)
    except ValidationError as exc:
        raise BadRequestError(f"invalid settings: {exc}", param="settings") from exc
    full = model.model_dump(mode="json")
    return {name: full[name] for name in given}


@lru_cache(maxsize=1)
def shipped_defaults() -> tuple[ModelDefault, ...]:
    text = (resources.files("studioforge") / "data" / "model_defaults.json").read_text("utf-8")
    return tuple(
        ModelDefault(
            row["match"],
            clean_settings(row["settings"]),
            cards=row.get("cards", ""),
            preferred=row.get("preferred", False),
            source=row["source"],
            note=row["note"],
            shipped=True,
        )
        for row in json.loads(text)["defaults"]
    )


def read_defaults(db: Any) -> list[ModelDefault]:
    """Added ones first, the most specific match first. A row that cannot be read is skipped."""
    added: list[ModelDefault] = []
    for row in db.list_model_defaults():
        try:
            settings = clean_settings(json.loads(row["settings_json"]))
        except (ValueError, TypeError, AttributeError, StudioForgeError) as exc:
            log.warning("model_default_unreadable", match=row["match"], error=str(exc))
            continue
        added.append(
            ModelDefault(
                row["match"],
                settings,
                cards=row["cards"],
                preferred=bool(row["preferred"]),
                source=row["source"],
                note=row["note"],
                updated_at=row["updated_at"],
            )
        )
    taken = {entry.key for entry in added}
    shipped = [entry for entry in shipped_defaults() if entry.key not in taken]
    return [*sorted(added, key=_rank), *sorted(shipped, key=_rank)]


def _rank(entry: ModelDefault) -> tuple[bool, int, bool, float]:
    return (
        "*" in entry.match,
        -len(entry.match),
        not entry.preferred,
        -(entry.updated_at or 0.0),
    )


def defaults_for(defaults: Iterable[ModelDefault], model_id: str) -> list[ModelDefault]:
    """Every default of ``model_id``, the one it would start with first."""
    return [entry for entry in defaults if entry.fits(model_id)]


def find_default(
    defaults: Iterable[ModelDefault], model_id: str, here: Cards
) -> ModelDefault | None:
    """The default ``model_id`` starts with on these cards.

    An empty one for certain cards only turns that one off; an empty one for any cards
    turns off all that come after it.
    """
    for entry in defaults_for(defaults, model_id):
        if entry.cards and not entry.settings:
            continue
        if entry.placement(here) is not None:
            return entry
    return None


# ---------------------------------------------------------------------------
# What the API, the agents' tools and the panel share. ``state`` is the server's.
# ---------------------------------------------------------------------------


def _record(state: Any, model_id: str) -> Any:
    record = state.registry.resolve(model_id)
    if record is None:
        raise ModelNotFoundError(model_id, known=state.registry.known_ids())
    if record.is_virtual or record.ephemeral:
        raise BadRequestError(
            f"{record.id} is a variant of {record.base_model_id}; defaults belong to that model",
            param="model_id",
        )
    return record


def _not_while_measuring(state: Any) -> None:
    busy = getattr(getattr(state, "benchmarker", None), "benchmarking", None)
    if busy is not None:
        raise BadRequestError(
            f"{busy} is being benchmarked right now and the run puts its settings back at the "
            "end; wait for it to finish",
            code="model_benchmarking",
            param="model_id",
        )


def is_in_use(registry: Any, entry: ModelDefault, record: Any) -> bool:
    """Does ``record`` launch with this default: by following it, or by a saved choice?"""
    followed = registry.followed_default(record.id)
    if followed is not None:
        return bool(followed.key == entry.key)
    where = entry.placement(registry.cards())
    current = record.settings.model_dump(mode="json")
    return where is not None and not _differences({**entry.settings, **where}, current)


def _differences(wanted: Mapping[str, Any], settings: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: {"default": value, "current": settings.get(name)}
        for name, value in wanted.items()
        if settings.get(name) != value
    }


def _maker(record: Any) -> dict[str, Any]:
    """What the model file itself says its maker recommends.

    From the GGUF header, so it can be missing or behind the model card; the card decides.
    """
    meta = record.meta
    says: dict[str, Any] = dict((getattr(meta, "extra", None) or {}).get("sampling") or {})
    if getattr(meta, "n_ctx_train", 0):
        says["ctx_size"] = meta.n_ctx_train
    return says


def _maker_differences(record: Any, settings: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: {"maker": value, "default": settings.get(name)}
        for name, value in _maker(record).items()
        if settings.get(name) != value
    }


def _same_cards(wanted: tuple[int, str], names: Sequence[str]) -> bool:
    count, name = wanted
    return len(names) == count and all(n.casefold() == name.casefold() for n in names)


def _tested(entry: ModelDefault, rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Measurements that were made with this default's settings."""
    wanted = {
        _MEASURED_AS[name]: value for name, value in entry.settings.items() if name in _MEASURED_AS
    }
    cards = parse_cards(entry.cards)
    return [
        dict(row)
        for row in rows
        if row.get("config_recorded")
        and (cards is None or _same_cards(cards, row.get("gpus") or ()))
        and all(row.get(name) == value for name, value in wanted.items())
    ]


def listing(state: Any) -> dict[str, Any]:
    """Every default, the models here it is for, and what was measured with it."""
    registry = state.registry
    defaults = registry.model_defaults()
    here = registry.cards()
    records = [r for r in registry.all() if not (r.is_virtual or r.ephemeral)]
    measured = tested_configs(state.db.list_benchmarks(None, _MAX_RUNS), records)
    out = []
    for entry in defaults:
        models = []
        for record in records:
            if not entry.fits(record.id):
                continue
            tests = _tested(entry, [m for m in measured if m["model_id"] == record.id])
            models.append(
                {
                    "id": record.id,
                    "in_use": is_in_use(state.registry, entry, record),
                    "verified": bool(tests),
                }
            )
        cards_here = entry.placement(here) is not None
        out.append({**entry.to_dict(), "cards_here": cards_here, "models": models})
    return {"defaults": out, "count": len(out)}


def check(state: Any, model_id: str) -> dict[str, Any]:
    """One model against its defaults: which it uses, do they fit now, were they measured."""
    record = _record(state, model_id)
    registry = state.registry
    here = registry.cards()
    entries = defaults_for(registry.model_defaults(), record.id)
    current = record.settings.model_dump(mode="json")
    measured = tested_configs(state.db.list_benchmarks(record.id, _MAX_RUNS), [record])
    first = find_default(entries, record.id, here)
    found = []
    for entry in entries:
        where = entry.placement(here)
        found.append(
            {
                **entry.to_dict(),
                "cards_here": where is not None,
                "starts_with": entry is first,
                "in_use": is_in_use(state.registry, entry, record),
                "differences": _differences(entry.settings, current),
                "verified": bool(tests := _tested(entry, measured)),
                "tested": tests,
                "plan": (
                    _plan(state, record.id, {**entry.settings, **where})
                    if where is not None
                    else None
                ),
                "maker_differences": _maker_differences(record, entry.settings),
            }
        )
    return {"model_id": record.id, "defaults": found, "maker": _maker(record)}


def _plan(state: Any, model_id: str, wanted: Mapping[str, Any]) -> dict[str, Any]:
    try:
        plan: dict[str, Any] = state.manager.plan_preview(
            model_id,
            ctx_size=wanted.get("ctx_size"),
            kv_cache_type=wanted.get("kv_cache_type"),
            kv_cache_type_v=wanted.get("kv_cache_type_v"),
            parallel=wanted.get("parallel"),
            allowed_devices=wanted.get("allowed_devices"),
        )
    except StudioForgeError as exc:
        return {"fits": False, "reason": str(exc)}
    return plan


def pick(state: Any, record: Any, cards: str | None) -> ModelDefault:
    """The default for ``cards``, or the one the model starts with."""
    here = state.registry.cards()
    entries = defaults_for(state.registry.model_defaults(), record.id)
    if cards is not None:
        wanted = parse_cards(cards)
        entries = [entry for entry in entries if _norm(entry.cards) == _norm_pair(wanted)]
    found = find_default(entries, record.id, here)
    if found is None:
        raise BadRequestError(
            f"there is no default for {record.id}" + (f" on {cards}" if cards else " here"),
            param="cards" if cards else "model_id",
        )
    return found


def _norm_pair(wanted: tuple[int, str] | None) -> tuple[int, str] | None:
    return None if wanted is None else (wanted[0], wanted[1].casefold())


def _norm(cards: str) -> tuple[int, str] | None:
    return _norm_pair(parse_cards(cards))


async def save_default(
    state: Any,
    match: str,
    settings: Mapping[str, Any],
    source: str,
    note: str = "",
    *,
    cards: str = "",
    preferred: bool = False,
) -> dict[str, Any]:
    """Add a default or replace the one with this ``match`` for these ``cards``.

    ``source`` is asked for so that the maker's recommendation is looked up, not guessed.
    """
    _not_while_measuring(state)
    match = match.strip()
    if not match or not match.replace("*", "").strip("/ "):
        raise BadRequestError(
            "match must be a model id, or a pattern with * that names a model", param="match"
        )
    values = clean_settings(settings)
    pair = parse_cards(cards)
    cards = f"{pair[0]}x {pair[1]}" if pair else ""
    placed = [name for name in _PLACEMENT if pair and values.get(name) is not None]
    if placed:
        raise BadRequestError(
            f"cards says where it runs; leave out {', '.join(placed)}", param=placed[0]
        )
    source = source.strip()
    if values and not source:
        raise BadRequestError(
            "say in source where the maker's recommended values were read (the model card's "
            "address), or that the maker gives none",
            param="source",
        )
    if str(values.get("extra_flags") or "").strip():
        errors = await state.engine_manager.validate_extra_flags(
            values.get("engine_tag") or state.config.engine.pinned_tag,
            values["extra_flags"],
            allow_partial_cpu_offload=bool(values.get("allow_partial_cpu_offload")),
        )
        if errors:
            raise BadRequestError("extra_flags rejected: " + "; ".join(errors), param="extra_flags")
    await asyncio.to_thread(
        state.db.save_model_default, match, cards, preferred, values, source, note.strip()
    )
    await asyncio.to_thread(state.registry.defaults_changed)
    log.info("model_default_saved", match=match, cards=cards, fields=sorted(values))
    key = (match.casefold(), cards.casefold())
    rows = (await asyncio.to_thread(listing, state))["defaults"]
    return next(r for r in rows if (r["match"].casefold(), r["cards"].casefold()) == key)


async def delete_default(state: Any, match: str, cards: str = "") -> dict[str, Any]:
    """Forget an added default. One that ships stays; an empty default over it turns it off."""
    _not_while_measuring(state)
    match, pair = match.strip(), parse_cards(cards)
    cards = f"{pair[0]}x {pair[1]}" if pair else ""
    if not await asyncio.to_thread(state.db.delete_model_default, match, cards):
        ships = any(e.key == (match.casefold(), cards.casefold()) for e in shipped_defaults())
        raise BadRequestError(
            f"{match} ships with StudioForge; save a default with empty settings to turn it off"
            if ships
            else f"there is no added default for {match}" + (f" on {cards}" if cards else ""),
            param="match",
        )
    await asyncio.to_thread(state.registry.defaults_changed)
    log.info("model_default_deleted", match=match)
    return {"deleted": match, "cards": cards}


async def use_default(state: Any, model_id: str, cards: str | None = None) -> dict[str, Any]:
    """Let a model follow a default from its next load; ``cards`` chooses among several.

    Only the fields the model's defaults name are given up; other saved settings (a pin, a
    time to live) stay. Choosing one it would not start with by itself saves that choice.
    """
    record = _record(state, model_id)
    _not_while_measuring(state)
    entry = pick(state, record, cards)
    await asyncio.to_thread(state.registry.use_default, record.id, entry)
    log.info("model_default_used", model_id=record.id, match=entry.match, cards=entry.cards)
    return await asyncio.to_thread(check, state, record.id)
