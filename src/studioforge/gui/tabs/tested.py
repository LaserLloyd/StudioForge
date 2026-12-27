"""The Tested list of the Models page: configurations that ran here, with their figures (D114)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from studioforge.core.tested import tested_configs
from studioforge.gui import models_view as mv
from studioforge.gui import state as st
from studioforge.gui.tabs import GuiContext
from studioforge.gui.tabs import native as n
from studioforge.logging import get_logger

log = get_logger(__name__)

#: Saved benchmark runs that are read. A run is a few kilobytes and a person's click.
_MAX_RUNS = 1000

_COLUMNS = (
    ("Model", "", ""),
    ("Setup", "", "Context for each conversation, slots, the type of the KV cache"),
    ("Generation", "num", "Writing the answer, in tokens per second (llama-bench: tg)"),
    ("Prompt", "num", "Reading the prompt, in tokens per second (llama-bench: pp)"),
    ("VRAM", "num", "Memory taken on the graphics cards"),
    ("RAM", "num", "The part of the model that stays in system memory"),
    ("First token", "num", "From sending the prompt to the first word of the answer"),
    ("Cards", "", "The graphics cards it ran on"),
    ("Tested", "", "When, and with which engine build"),
)


def newest_run(ctx: GuiContext) -> Any:
    """The id of the last saved run: cheap to ask, and a new one means a new list."""
    db = getattr(ctx.manager, "db", None)
    try:
        rows = db.list_benchmarks(limit=1) if db is not None else []
        return rows[0]["id"] if rows else None
    except Exception:  # noqa: BLE001 - history must not break the Models page
        return None


def entries(ctx: GuiContext, records: Sequence[Any]) -> list[dict[str, Any]]:
    """The list for ``records``; empty when the history cannot be read."""
    db = getattr(ctx.manager, "db", None)
    if db is None:
        return []
    try:
        return tested_configs(db.list_benchmarks(limit=_MAX_RUNS), records)
    except Exception as exc:  # noqa: BLE001
        log.debug("tested configurations unavailable", error=str(exc))
        return []


def _context(tokens: Any) -> str:
    if not tokens:
        return "context not recorded"
    return f"{tokens // 1024}k context" if tokens >= 1024 else f"{tokens} context"


def setup_text(entry: Mapping[str, Any]) -> tuple[str, str]:
    """``(first line, second line)`` of the Setup cell."""
    first = _context(entry.get("ctx_per_slot"))
    if not entry.get("config_recorded"):
        return first, "other settings not recorded"
    slots = entry.get("parallel") or 1
    first += f", {slots} {'slot' if slots == 1 else 'slots'}"
    k, v = entry.get("kv_cache_type"), entry.get("kv_cache_type_v")
    parts = [f"{k} cache" if k == v else f"{k}/{v} cache"]
    if entry.get("ubatch"):
        parts.append(f"ubatch {entry['ubatch']}")
    if entry.get("spec_type") not in (None, "none"):
        parts.append(str(entry["spec_type"]))
    if entry.get("rope_scaling"):
        parts.append(f"{entry['rope_scaling']} scaling")
    return first, ", ".join(parts)


def cards_text(entry: Mapping[str, Any]) -> str:
    """``"2x RTX 5090"``, from the names stored with the measurement."""
    names = entry.get("gpus") or []
    if not names:
        return str(entry.get("placement") or st.UNKNOWN)
    counts: dict[str, int] = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    text = " + ".join(f"{c}x {name}" if c > 1 else name for name, c in counts.items())
    return f"{text}, {entry['split_mode']} split" if entry.get("split_mode") == "tensor" else text


def speed_text(tps: Any, tokens: Any) -> tuple[str, str]:
    if tps is None:
        return st.UNKNOWN, ""
    shown = f"{tps:,.0f}" if tps >= 100 else f"{tps:.1f}"
    return f"{shown} t/s", f"over {tokens:,} tokens" if tokens else ""


def render(
    rows: Sequence[Mapping[str, Any]], records: Sequence[Any], open_model: Callable[[str], None]
) -> None:
    """The table. ``records`` are the models left by the search box and the tag."""
    by_id = {record.id: record for record in records}
    shown = [row for row in rows if row["model_id"] in by_id]
    if not shown:
        with n.Tag("div", cls="ui-empty"):
            n.Tag(
                "p",
                "No tested configuration matches."
                if rows
                else "No tested configurations yet. Run a benchmark from a model's details, and "
                "its settings, memory use and speed are listed here.",
                cls="ui-empty__desc",
            )
        return

    def cell(first: str, second: str = "", *, cls: str = "") -> None:
        with n.Tag("td", cls=cls):
            n.Tag("div", first)
            if second:
                n.note(second)

    with (
        n.Tag("div", cls="ui-table-wrap", tabindex="0", role="region", aria_label="Tested"),
        n.Tag("table", cls="ui-table ui-table--compact sf-tested"),
    ):
        with n.Tag("thead"), n.Tag("tr"):
            for label, cls, title in _COLUMNS:
                n.Tag("th", label, cls=cls, title=title or None, scope="col")
        with n.Tag("tbody"):
            for row in shown:
                record = by_id[row["model_id"]]
                with n.Tag("tr"):
                    with n.Tag("td"):
                        n.button(
                            mv.friendly_name(record),
                            lambda _=None, m=record.id: open_model(m),
                            variant="ghost",
                            title=f"Open details for {record.id}",
                        )
                        n.note(record.quant)
                    cell(*setup_text(row))
                    cell(*speed_text(row["tg_tps"], row["tg_tokens"]), cls="num")
                    cell(*speed_text(row["pp_tps"], row["pp_tokens"]), cls="num")
                    cell(st.format_gib(row["vram_bytes"], precision=1), cls="num")
                    ram = row["ram_bytes"]
                    cell(st.format_gib(ram, precision=1) if ram else st.UNKNOWN, cls="num")
                    ttft = row["ttft_s"]
                    cell(st.UNKNOWN if ttft is None else f"{ttft:.1f} s", cls="num")
                    cell(cards_text(row))
                    cell(
                        st.format_when(row["tested_at"]),
                        f"llama.cpp {row['engine_tag']}" if row["engine_tag"] else "",
                    )
