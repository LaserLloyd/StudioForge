"""Several llama.cpp builds side by side, and which one each model uses (D98).

``core.engine`` installs, verifies and runs one build. This module is the layer
above it, for a machine that keeps several:

* **what each build is**: a display name, a version, where it came from, the
  SHA-256 of every file it was installed with, the owner's notes, and the last
  health check. Kept in ``engines/<tag>/about.json`` beside ``engine.json``, so
  builds installed before this existed need nothing done to them and an older
  StudioForge simply does not read the file;
* **custom builds**: a fork's GitHub release, an archive at a URL with a known
  SHA-256, or a build already on this machine. Always copied into a new folder of
  its own, always checked before it can be chosen, never made the default as a
  side effect;
* **which build a model uses** (:meth:`EngineLibrary.choose`), in this order:

  1. the model's own ``settings.engine_tag`` -- a person pinned it;
  2. a rule a person wrote (``engines/rules.json``);
  3. the default build -- what every other model uses;
  4. only when the default build is *certain* not to include the model's
     architecture (D66): an installed, healthy build that does.

  So nothing moves a model that loads on the default build. A build added for one
  odd model cannot change what the others run on, and neither can a table of known
  requirements: that one only ever *suggests*.

The default build is what ``engines/active.json`` always named; "activate" and
"set default" are the same act.
"""

from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import json
import re
import shutil
import stat
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal
from urllib.parse import unquote, urlsplit

import httpx

from studioforge.core.engine import (
    BIN_NAME,
    ENGINE_TAG_RE,
    GITHUB_API,
    LLAMA_LIBRARY_NAMES,
    SMOKE_BINARY_ONLY,
    EngineAsset,
    EngineChecksumError,
    EngineError,
    EngineFeatures,
    EngineManager,
    Verification,
    _is_tarball,
    _make_executable,
    _swap_engine_dir,
    _verify_archive,
    _version_line,
    architecture_table,
    build_assets,
    build_number,
    cached_engine_features,
    extract_engine_archive,
    find_llama_library,
    find_server_binary,
    guess_variant,
    same_tag,
    sha256_file,
    tag_key,
    variant_backend,
)
from studioforge.errors import BadRequestError
from studioforge.logging import get_logger
from studioforge.types import EngineInfo, ModelRecord

log = get_logger(__name__)

__all__ = [
    "ABOUT_FILE",
    "REQUIRED_FLAGS",
    "RULES_FILE",
    "EngineChoice",
    "EngineExistsError",
    "EngineInUseError",
    "EngineIncompatibleError",
    "EngineLibrary",
    "EngineNotFoundError",
    "EngineRule",
    "EngineSourceNotAllowedError",
    "engine_id",
]

ABOUT_FILE: Final = "about.json"
RULES_FILE: Final = "rules.json"
REQUIREMENTS_FILE: Final = "engine_requirements.json"

#: Moving a build's folder back after a refused removal (:meth:`EngineLibrary.remove`).
PUT_BACK_TRIES: Final = 10
PUT_BACK_WAIT_S: Final = 0.3

MAX_NAME: Final = 80
MAX_NOTES: Final = 4000
#: A build is a folder of libraries. The caps stop a wrong path ("C:\\") from
#: being copied into the data directory, not any real build.
MAX_ENGINE_FILES: Final = 2000
MAX_ENGINE_BYTES: Final = 12 * 1024**3

#: Flags on every launch StudioForge makes. ``llama-server`` exits on a flag it
#: does not know, so a build whose ``--help`` lacks one of these cannot serve
#: anything here, and saying so at install beats a failed load later.
REQUIRED_FLAGS: Final[tuple[str, ...]] = (
    "--model",
    "--alias",
    "--host",
    "--port",
    "--ctx-size",
    "--parallel",
    "--cache-type-k",
    "--cache-type-v",
    "--flash-attn",
    "--no-webui",
    "--props",
    "--slots",
    "--metrics",
    "--device",
    "--n-gpu-layers",
    "--fit",
)

#: Ids that mean something else under ``engines/`` or in the URL space.
_RESERVED_IDS: Final = frozenset({"stub", "rules", "rollback", "add", "prune", "active", "default"})

SourceKind = Literal["official", "source-build", "fork", "url", "local", "unknown"]
ChoiceSource = Literal["pin", "rule", "default", "automatic"]
HealthState = Literal["ok", "warning", "failed", "unknown"]

#: Builds StudioForge did not fetch from the official repository.
CUSTOM_SOURCES: Final = frozenset({"fork", "url", "local"})


class EngineNotFoundError(EngineError):
    """No installed build has that tag."""

    status_code = 404
    code = "engine_not_found"


class EngineExistsError(EngineError):
    """A build with that id is installed already; builds are never replaced in place."""

    status_code = 409
    code = "engine_exists"


class EngineInUseError(EngineError):
    """The build is the default, or a model, a rule or a running child depends on it."""

    status_code = 409
    code = "engine_in_use"


class EngineIncompatibleError(EngineError):
    """The files are not a ``llama-server`` this StudioForge can drive."""

    status_code = 422
    code = "engine_incompatible"


class EngineSourceNotAllowedError(EngineError):
    """``engine.custom_engines`` does not let this caller add a build from there."""

    status_code = 403
    code = "engine_source_not_allowed"


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EngineChoice:
    """Which build a model uses, and why."""

    #: What a launch asks for: a tag, or ``None`` for "the default build".
    tag: str | None
    #: The build that request lands on; ``None`` when no engine is installed.
    resolved: str | None
    source: ChoiceSource
    reason: str
    rule_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine_tag": self.resolved,
            "source": self.source,
            "reason": self.reason,
            "rule_id": self.rule_id,
        }


@dataclass(frozen=True)
class EngineRule:
    """ "Models like this use that build", written by a person."""

    id: str
    engine_tag: str
    #: Exact ``general.architecture`` (``"k2-horizon"``), or ``""``.
    architecture: str = ""
    #: Case-insensitive glob over the model id (``"infini/K2-*"``), or ``""``.
    model: str = ""
    note: str = ""
    created_at: float = 0.0

    def matches(self, model_id: str, architecture: str) -> bool:
        if not self.architecture and not self.model:
            return False
        if self.architecture and self.architecture != architecture:
            return False
        return not self.model or fnmatch.fnmatchcase(model_id.lower(), self.model.lower())

    def describe(self) -> str:
        parts = []
        if self.architecture:
            parts.append(f"architecture '{self.architecture}'")
        if self.model:
            parts.append(f"models named '{self.model}'")
        return " and ".join(parts) or "nothing"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "engine_tag": self.engine_tag,
            "architecture": self.architecture,
            "model": self.model,
            "note": self.note,
            "created_at": self.created_at,
        }


@dataclass
class About:
    """The contents of ``about.json``: what :class:`EngineInfo` has no field for."""

    name: str = ""
    version: str = ""
    notes: str = ""
    source: SourceKind = "unknown"
    #: The release page, the URL, or the folder's own name. Never a full local
    #: path: this is served to any ``read`` key.
    origin: str = ""
    files: dict[str, str] = field(default_factory=dict)
    added_at: float | None = None
    health: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": 1,
            "name": self.name,
            "version": self.version,
            "notes": self.notes,
            "source": self.source,
            "origin": self.origin,
            "files": self.files,
            "added_at": self.added_at,
            "health": self.health,
        }

    @classmethod
    def read(cls, directory: Path) -> About:
        """The record in ``directory``; empty when there is none or it is damaged."""
        try:
            data = json.loads((directory / ABOUT_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        if not isinstance(data, dict):
            return cls()
        files = data.get("files")
        health = data.get("health")
        added = data.get("added_at")
        source = data.get("source")
        known: tuple[str, ...] = ("official", "source-build", "fork", "url", "local")
        return cls(
            name=str(data.get("name") or ""),
            version=str(data.get("version") or ""),
            notes=str(data.get("notes") or ""),
            source=source if source in known else "unknown",
            origin=str(data.get("origin") or ""),
            files={str(k): str(v) for k, v in files.items()} if isinstance(files, dict) else {},
            added_at=float(added) if isinstance(added, int | float) else None,
            health=health if isinstance(health, dict) else {},
        )

    def write(self, directory: Path) -> None:
        _write_json(directory / ABOUT_FILE, self.to_dict())


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload: Any) -> None:
    """Write beside, then rename. The folder must exist: a record written for a build
    that was removed meanwhile must not bring its folder back."""
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        for attempt in range(5):
            try:
                tmp.replace(path)
                return
            except PermissionError:  # Windows: somebody is reading it this instant
                if attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def _read_text(path: Path) -> str:
    """Read a file another program may be holding for a moment."""
    for _ in range(3):
        with contextlib.suppress(PermissionError):
            return path.read_text(encoding="utf-8-sig")
        time.sleep(0.03)
    return path.read_text(encoding="utf-8-sig")


def _make_writable(directory: Path) -> None:
    """Clear read-only flags, which Windows copies along and then will not delete past."""
    for path in directory.rglob("*"):
        with contextlib.suppress(OSError):
            if not path.is_symlink():
                path.chmod(path.stat().st_mode | stat.S_IWRITE)


def _delete_tree(directory: Path) -> bool:
    """Delete a folder, read-only files included; whether it is really gone."""
    if directory.exists():
        shutil.rmtree(directory, ignore_errors=True)
    if directory.exists():
        _make_writable(directory)
        shutil.rmtree(directory, ignore_errors=True)
    return not directory.exists()


def _reason(exc: BaseException) -> str:
    return str(getattr(exc, "message", None) or exc or type(exc).__name__)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9._]+", "-", text.strip().lower()).strip("-._")


def engine_id(name: str, version: str) -> str:
    """The folder and tag of a custom build: ``<name>-<version>``.

    Never shaped like an official ``bNNNN`` tag: that name promises a build from
    the official repository, and update checks compare those numbers.
    """
    tag = "-".join(part for part in (_slug(name), _slug(version)) if part)
    if len(tag) > 64:
        raise BadRequestError(
            f"the name and version together make an id of {len(tag)} characters; 64 is the most"
        )
    if not tag:
        raise BadRequestError("a custom engine needs a name with at least one letter or digit")
    if ENGINE_TAG_RE.match(tag) or re.fullmatch(r"b\d+-local", tag):
        raise BadRequestError(
            f"'{tag}' is how official llama.cpp builds are named; give this one its own name "
            "(for example 'k2-fork')"
        )
    if tag in _RESERVED_IDS or tag.startswith("src-") or tag.endswith(".json"):
        raise BadRequestError(f"'{tag}' is reserved; choose another name")
    return tag


#: StudioForge's own records in an engine folder. They change over time, and one
#: copied along with a build would describe the build it came from.
_OUR_FILES: Final = frozenset({ABOUT_FILE, "engine.json", "features.json", "flags.txt", "help.txt"})


def _hash_tree(directory: Path) -> dict[str, str]:
    """``{relative path: sha256}`` of the installed program files, without our own records."""
    out: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory).as_posix()
        if path.is_symlink() or not path.is_file() or relative in _OUR_FILES:
            continue
        out[relative] = sha256_file(path)
    return out


def _path_kind(path: Path) -> Literal["file", "folder"] | None:
    try:
        return "file" if path.is_file() else "folder" if path.is_dir() else None
    except OSError:  # a drive that went away, a name Windows cannot parse
        return None


def _tree_size(directory: Path) -> int:
    total = 0
    with contextlib.suppress(OSError):
        for path in directory.rglob("*"):
            with contextlib.suppress(OSError):
                if path.is_file() and not path.is_symlink():
                    total += path.stat().st_size
    return total


def _copy_build(source: Path, dest: Path) -> None:
    """Copy the folder a ``llama-server`` lives in, with limits and no links out."""
    root = source.resolve()
    chosen: list[tuple[Path, Path]] = []
    total = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.relative_to(root).as_posix() in _OUR_FILES:
            continue
        real = path.resolve()
        if not real.is_relative_to(root):
            log.warning("engine.custom.skip_outside_link", file=path.name)
            continue
        total += real.stat().st_size
        chosen.append((real, path.relative_to(root)))
        if len(chosen) > MAX_ENGINE_FILES or total > MAX_ENGINE_BYTES:
            raise EngineIncompatibleError(
                f"the folder '{root.name}' holds more than an engine build should "
                f"(over {MAX_ENGINE_FILES} files or {MAX_ENGINE_BYTES // 1024**3} GiB). Point at "
                f"the folder that holds only {BIN_NAME} and its libraries"
            )
    for real, relative in chosen:
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(real, target)


def _arch_of(record: ModelRecord) -> str:
    arch = record.architecture
    if (not arch or arch == "unknown") and record.meta is not None:
        arch = record.meta.architecture
    return arch or ""


def load_requirements() -> list[dict[str, Any]]:
    """The shipped table of architectures known to need a particular build."""
    path = Path(__file__).resolve().parent.parent / "data" / REQUIREMENTS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("engine.requirements.unreadable", error=str(exc))
        return []
    rows = data.get("architectures") if isinstance(data, dict) else None
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


# ---------------------------------------------------------------------------
# The library
# ---------------------------------------------------------------------------


class EngineLibrary:
    """Every installed build, and the choice between them. Wraps an :class:`EngineManager`."""

    def __init__(self, engines: EngineManager) -> None:
        self.engines = engines
        #: Every known model, to tell which of them depend on a build -- wired to the
        #: registry by ``api.app.build_state``; an unwired library (the CLI) cannot tell.
        self.models: Callable[[], Iterable[ModelRecord]] | None = None
        #: ``{model id: engine tag}`` of every saved pin, the ones of models that are
        #: not listed at the moment included (files being moved, a drive away).
        self.saved_pins: Callable[[], Mapping[str, str]] | None = None
        #: Ids of models being loaded right now. Between a crash and its one retry a
        #: load has no process, so the list of running ones does not show it.
        self.loading: Callable[[], Iterable[str]] | None = None
        #: Who else needs a build: a trial that may go back to it, a comparison that is
        #: about to load it (D103). Shown and refused like a pin.
        self.also_needed_by: Callable[[str], Iterable[str]] | None = None
        self._rules: tuple[tuple[int, int] | None, list[EngineRule]] | None = None
        self._requirements: list[dict[str, Any]] | None = None
        #: For archives from a URL; tests put a fake here.
        self.url_client: httpx.AsyncClient | None = None
        #: ``(default tag, architecture) -> build`` for the automatic choice, so a
        #: listing of a hundred models reads the libraries once.
        self._auto: dict[tuple[str | None, str], str | None] = {}
        #: Counts :meth:`forget`: a scan that began before one must not be kept.
        self._generation = 0
        #: Read the builds' architecture tables in a thread at start-up and after a
        #: change (several MB per build), so that no listing has to wait for them.
        self.warm_in_background = False
        self._lock = threading.Lock()
        self._add_lock = asyncio.Lock()

    @property
    def config(self) -> Any:
        return self.engines.config

    # -- reading ---------------------------------------------------------

    def _default_tag(self) -> str | None:
        info = self.engines.active()
        return info.tag if info is not None else None

    def about(self, info: EngineInfo) -> About:
        """What is known about ``info``; the gaps are filled from ``engine.json``."""
        about = About.read(info.path)
        if about.source == "unknown":
            if info.tag.endswith("-local") or info.variant.startswith("source"):
                about.source = "source-build"
            elif build_number(info.tag) is not None:
                about.source = "official"
        if not about.name:
            label = "llama.cpp" if about.source in ("official", "source-build") else info.tag
            about.name = f"{label} {info.tag}" if label != info.tag else label
        about.version = about.version or info.tag
        return about

    def previous_default(self) -> str | None:
        """The build that was the default before this one, when it is still installed."""
        try:
            path = self.engines.engines_dir / "active.json"
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        tag = data.get("previous") if isinstance(data, dict) else None
        if not isinstance(tag, str) or same_tag(tag, self._default_tag()):
            return None
        info = self._get(tag)
        return info.tag if info is not None else None

    def _get(self, tag: str) -> EngineInfo | None:
        try:
            return self.engines.get(tag)
        except EngineError:
            return None

    def _require(self, tag: str) -> EngineInfo:
        info = self._get(tag)
        if info is None:
            known = ", ".join(e.tag for e in self.engines.installed()) or "none"
            raise EngineNotFoundError(f"engine '{tag}' is not installed (installed: {known})")
        return info

    def users(self, tag: str, *, memo: dict[Any, Any] | None = None) -> dict[str, list[str]]:
        """What depends on a build: running models, pins, rules, automatic choices.

        ``memo`` (fresh per listing) asks about the models once for all builds.
        """
        key = "engine-library:models"
        found = memo.get(key) if memo is not None else None
        if found is None:
            found = self._model_choices()
            if memo is not None:
                memo[key] = found
        mine = found.get(tag_key(tag), {})
        unknown = list(found.get("?", {}).get("pin", []))
        if self.also_needed_by is not None:
            unknown += self.also_needed_by(tag)
        return {
            "running": sorted({*self.engines._tag_holders(tag), *self._loading_on(tag)}),
            "pinned": sorted([*mine.get("pin", []), *unknown]),
            "rules": self._rules_on(tag),
            "automatic": sorted(mine.get("automatic", [])),
        }

    def _rules_on(self, tag: str) -> list[str]:
        rules, error = self._read_rules()
        found = [rule.id for rule in rules if same_tag(rule.engine_tag, tag)]
        if error is not None:  # "cannot tell" is not "none"
            found.append("(the rules file could not be read)")
        return found

    def _loading_on(self, tag: str) -> list[str]:
        if self.loading is None or self.models is None:
            return []
        busy = set(self.loading())
        return [
            record.id
            for record in (self.models() if busy else ())
            if record.id in busy and same_tag(self.choose(record).resolved, tag)
        ]

    def _model_choices(self) -> dict[str, dict[str, list[str]]]:
        """``{tag key: {"pin": [model ids], "automatic": [model ids]}}``."""
        out: dict[str, dict[str, list[str]]] = {}
        if self.models is None:
            return out
        try:
            memo: dict[Any, Any] = {}
            listed: set[str] = set()
            for record in self.models():
                listed.add(record.id)
                choice = self.choose(record, memo=memo)
                if choice.source in ("pin", "automatic"):
                    row = out.setdefault(tag_key(choice.tag), {})
                    row.setdefault(choice.source, []).append(record.id)
            saved = self.saved_pins() if self.saved_pins is not None else {}
            for model_id, tag in saved.items():
                if model_id not in listed:
                    info = self._get(tag)
                    row = out.setdefault(tag_key(info.tag if info is not None else tag), {})
                    row.setdefault("pin", []).append(f"{model_id} (not listed right now)")
        except Exception as exc:  # noqa: BLE001 - never read "cannot tell" as "nobody"
            log.warning("engine.model_choices.failed", error=str(exc))
            out["?"] = {"pin": ["(could not check which models use it)"]}
        return out

    def row(
        self, info: EngineInfo, *, detail: bool = False, memo: dict[Any, Any] | None = None
    ) -> dict[str, Any]:
        """One build as the API shows it."""
        about = self.about(info)
        features = (
            self.engines.stub_features(info.tag)
            if self.engines.stub_mode
            else cached_engine_features(info.path, info.tag)
        )
        binary = info.server_binary
        relative = (
            binary.relative_to(info.path).as_posix() if binary.is_relative_to(info.path) else ""
        )
        row: dict[str, Any] = {
            "tag": info.tag,
            "name": about.name,
            "version": about.version,
            "source": about.source,
            "origin": about.origin,
            "custom": about.source in CUSTOM_SOURCES,
            "notes": about.notes,
            "is_default": info.active or info.tag == self._default_tag(),
            "backend": info.backend,
            "variant": info.variant,
            "version_string": info.version_string,
            "installed_at": info.installed_at,
            "verified": info.verified,
            "verified_by": info.verified_by,
            "archive_sha256": info.archive_sha256,
            "binary_sha256": about.files.get(relative),
            "warnings": list(info.warnings),
            "health": self.health(info, about),
            "capabilities": _capability_notes(features),
            "used_by": self.users(info.tag, memo=memo),
        }
        if detail:
            row["size_bytes"] = _tree_size(info.path)
            row["files"] = about.files
            row["features"] = features.to_dict()
        return row

    @staticmethod
    def health(info: EngineInfo, about: About) -> dict[str, Any]:
        """The last check, or what the smoke test alone says when none has run.

        A failed load test outlives a later check that did not load anything: only a
        load that works clears it.
        """
        if about.health and (
            info.smoke_result != "failed" or about.health.get("state") == "failed"
        ):
            return dict(about.health)
        state: HealthState = "unknown"
        summary = "not checked yet"
        if info.smoke_result == "passed":
            state, summary = "ok", "loaded a small model when it was last smoke-tested"
        elif info.smoke_result == "failed":
            state, summary = "failed", "its last smoke test failed"
        elif info.smoke_result == SMOKE_BINARY_ONLY:
            state, summary = "ok", "the program runs; it has not loaded a model yet"
        return {
            "state": state,
            "summary": summary,
            "checked_at": about.health.get("checked_at") or info.smoke_tested_at,
            "checks": list(about.health.get("checks") or []),
        }

    def overview(self) -> dict[str, Any]:
        installed = sorted(self.engines.installed(), key=lambda i: i.installed_at, reverse=True)
        memo: dict[Any, Any] = {}
        return {
            "default": self._default_tag(),
            "previous_default": self.previous_default(),
            "auto_select": bool(self.config.engine.auto_select),
            "custom_engines": self.config.engine.custom_engines,
            "engines": [self.row(info, memo=memo) for info in installed],
            "rules": [self.rule_row(rule) for rule in self.rules()],
        }

    # -- rules -----------------------------------------------------------

    @property
    def _rules_path(self) -> Path:
        return self.engines.engines_dir / RULES_FILE

    def rules(self) -> list[EngineRule]:
        """The owner's rules, first match wins."""
        return self._read_rules()[0]

    def _read_rules(self) -> tuple[list[EngineRule], str | None]:
        """``(rules, why the file could not be read or None)``. Re-read when it changes.

        A file that cannot be read for a moment (a backup or a virus scanner holds
        it) leaves the last good rules in force and is tried again next time: losing
        them would move every model that has one. A bad row costs that row.
        """
        path = self._rules_path
        signature: tuple[int, int] | None = None
        with contextlib.suppress(OSError):
            info = path.stat()
            signature = (info.st_mtime_ns, info.st_size)
        cached = self._rules
        if cached is not None and cached[0] == signature:
            return list(cached[1]), None
        rules: list[EngineRule] = []
        if signature is not None:
            try:
                # utf-8-sig: an editor on Windows may have put a byte-order mark there.
                data = json.loads(_read_text(path))
                rows = data["rules"]
                if not isinstance(rows, list):
                    raise TypeError("'rules' is not a list")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                kept = list(cached[1]) if cached is not None else []
                log.warning("engine.rules.unreadable", error=str(exc), rules_kept=len(kept))
                return kept, f"{type(exc).__name__}: {exc}"
            for row in rows:
                try:
                    rules.append(
                        EngineRule(
                            id=str(row["id"]),
                            engine_tag=str(row["engine_tag"]),
                            architecture=str(row.get("architecture") or ""),
                            model=str(row.get("model") or ""),
                            note=str(row.get("note") or ""),
                            created_at=float(row.get("created_at") or 0.0),
                        )
                    )
                except (KeyError, ValueError, TypeError, AttributeError) as exc:
                    log.warning("engine.rules.bad_row", row=str(row)[:200], error=str(exc))
        self._rules = (signature, rules)
        return list(rules), None

    def _rules_to_change(self) -> list[EngineRule]:
        """The rules, for an edit: refused while the file cannot be read, or the edit
        would write back less than was there."""
        rules, error = self._read_rules()
        if error is not None:
            raise EngineError(
                f"the engine rules could not be read just now ({error}), so nothing "
                f"was changed. Try again; if it stays, look at engines/{RULES_FILE}",
                status_code=503,
            )
        return rules

    def rule_row(self, rule: EngineRule) -> dict[str, Any]:
        row = rule.to_dict()
        row["engine_installed"] = self._get(rule.engine_tag) is not None
        return row

    def _save_rules(self, rules: Sequence[EngineRule]) -> None:
        self._rules_path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(self._rules_path, {"schema": 1, "rules": [r.to_dict() for r in rules]})
        # Kept as the last good copy, under no signature: the next read looks at the
        # file, and has these to fall back on if it cannot.
        self._rules = ((-1, -1), list(rules))

    def add_rule(
        self, engine_tag: str, *, architecture: str = "", model: str = "", note: str = ""
    ) -> EngineRule:
        """Make every matching model use ``engine_tag`` from its next load."""
        engine_tag = self._require(engine_tag).tag
        architecture, model = architecture.strip().lower(), model.strip()
        if not architecture and not model:
            raise BadRequestError(
                "a rule needs an architecture (such as 'k2-horizon') or a model name pattern "
                "(such as 'infini/K2-*')"
            )
        if model and not model.strip("*?"):
            raise BadRequestError(
                f"the pattern '{model}' matches every model. To change the build for all of them, "
                "set the default engine instead"
            )
        rule = EngineRule(
            id=uuid.uuid4().hex[:8],
            engine_tag=engine_tag,
            architecture=architecture,
            model=model,
            note=note.strip()[:MAX_NOTES],
            created_at=time.time(),
        )
        with self._lock:
            rules = self._rules_to_change()
            for existing in rules:
                if (existing.architecture, existing.model.lower()) == (architecture, model.lower()):
                    raise EngineExistsError(
                        f"rule {existing.id} already covers {existing.describe()} "
                        f"(it uses {existing.engine_tag}); remove it first"
                    )
            self._save_rules([*rules, rule])
        log.info("engine.rule.added", rule=rule.id, engine_tag=engine_tag, match=rule.describe())
        return rule

    def rule_effect(
        self, rule: EngineRule, records: Iterable[ModelRecord]
    ) -> tuple[list[str], list[str]]:
        """``(models that now follow the rule, those among them the engine cannot load)``."""
        memo: dict[Any, Any] = {}
        table = self.engines.architecture_table(rule.engine_tag)
        affected = [r for r in records if self.choose(r, memo=memo).rule_id == rule.id]
        bad = [r.id for r in affected if table is not None and table.knows(_arch_of(r)) is False]
        return [r.id for r in affected], bad

    def remove_rule(self, rule_id: str) -> EngineRule:
        with self._lock:
            rules = self._rules_to_change()
            for rule in rules:
                if rule.id == rule_id:
                    self._save_rules([r for r in rules if r.id != rule_id])
                    log.info("engine.rule.removed", rule=rule_id, engine_tag=rule.engine_tag)
                    return rule
        raise EngineNotFoundError(f"there is no engine rule '{rule_id}'")

    # -- the choice ------------------------------------------------------

    def forget(self) -> None:
        """An engine was installed, removed or made the default: choose afresh."""
        self._generation += 1
        self._auto = {}
        if self.warm_in_background:
            threading.Thread(target=self.warm, name="sf-engine-tables", daemon=True).start()

    def warm(self) -> None:
        """Read every build's architecture table into the process-wide cache."""
        try:
            for info in self.engines.installed():
                architecture_table(info.server_binary)
            if self.models is not None:
                self._model_choices()
        except Exception as exc:  # noqa: BLE001 - the listing then reads them itself
            log.debug("engine tables were not read ahead", error=str(exc))

    def choose(self, record: ModelRecord, *, memo: dict[Any, Any] | None = None) -> EngineChoice:
        """Which build the next load of ``record`` uses.

        Never raises for a missing build: a pin naming one that is gone comes back
        as itself, and the load says so. ``memo`` (any dict, fresh per listing)
        keeps a listing of many models from re-reading the default for each.
        """
        # Everything here that touches the disk is read once per listing: these run for
        # every model of /v1/models, on the event loop.
        if memo is None:
            memo = {}
        if "engine-library:default" not in memo:
            memo["engine-library:default"] = self._default_tag()
            memo["engine-library:table"] = self.engines.architecture_table(None)
            memo["engine-library:rules"] = self.rules()
        default: str | None = memo["engine-library:default"]

        def installed(tag: str) -> str | None:
            key = ("engine-library:installed", tag)
            if key not in memo:
                info = self._get(tag)
                memo[key] = info.tag if info is not None else None
            real: str | None = memo[key]
            return real

        pin = record.settings.engine_tag
        if pin:
            pin = installed(pin) or pin
            return EngineChoice(pin, pin, "pin", "this model is pinned to it")
        arch = _arch_of(record)
        for rule in memo["engine-library:rules"]:
            # A copy (``X:2`` under a lease, ``X@tag``, a persona) follows its base's rule.
            names = [record.id, *([record.base_model_id] if record.base_model_id else [])]
            if not any(rule.matches(name, arch) for name in names):
                continue
            target = installed(rule.engine_tag)
            if target is None:
                log.warning("engine.rule.engine_missing", rule=rule.id, engine=rule.engine_tag)
                continue
            return EngineChoice(
                target,
                target,
                "rule",
                f"your rule for {rule.describe()}",
                rule_id=rule.id,
            )
        plain = EngineChoice(None, default, "default", "it uses the default engine")
        if not arch or not self.config.engine.auto_select or default is None:
            return plain
        table = memo["engine-library:table"]
        if table is None or table.knows(arch) is not False:
            return plain  # it loads there, or nobody can tell: leave it alone
        found = self._capable(default, arch)
        if found is None or installed(found) is None:
            return plain
        return EngineChoice(
            found,
            found,
            "automatic",
            f"the default engine {default} does not include the '{arch}' architecture, "
            f"and {found} does",
        )

    def _capable(self, default: str | None, arch: str, *, without: str | None = None) -> str | None:
        """The best installed, healthy build that includes ``arch``, or ``None``.

        ``without`` answers "and if that build were gone?", for a removal.
        """
        key = (default, arch)
        generation = self._generation
        if without is None and key in self._auto:
            cached = self._auto[key]
            # Somebody may have deleted the folder by hand.
            if cached is None or self._get(cached) is not None:
                return cached
        backend = self.engines.active_backend()
        ranked: list[tuple[int, int, float, str]] = []
        for info in self.engines.installed():
            if info.tag == default or same_tag(info.tag, without):
                continue
            health = self.health(info, self.about(info))
            if health["state"] == "failed" or any(
                check.get("check") == "devices" and check.get("state") != "ok"
                for check in health.get("checks", [])
            ):
                continue  # broken, or it sees no GPU
            if backend and info.backend != backend:
                continue  # built for another GPU API than this machine uses, or for none
            table = architecture_table(info.server_binary)
            if table is None or table.knows(arch) is not True:
                continue
            ranked.append(
                (
                    1 if table.evidence(arch) == "exact" else 0,
                    build_number(info.tag) or 0,
                    info.installed_at,
                    info.tag,
                )
            )
        found = max(ranked)[-1] if ranked else None
        if without is None and generation == self._generation:
            self._auto[key] = found
        return found

    def suggestion(
        self, record: ModelRecord, *, memo: dict[Any, Any] | None = None
    ) -> dict[str, Any] | None:
        """What to do about a model its build cannot load, or ``None`` when there is nothing to say.

        ``memo`` is :meth:`choose`'s: a listing passes its own, so that this does not
        read the rules file once more for every model that cannot be loaded.
        ``action`` is ``pin`` (an installed build includes it), ``install`` (the
        table of known requirements names one) or ``find`` (nobody here knows one).
        """
        memo = {} if memo is None else memo
        arch = _arch_of(record)
        choice = self.choose(record, memo=memo)
        if not arch or self.engines.knows_architecture(choice.tag, arch) is not False:
            return None
        default: str | None = memo["engine-library:default"]
        if choice.tag is not None and self.engines.knows_architecture(None, arch) is True:
            text = f"The default engine {default} includes '{arch}': "
            if choice.source == "rule":
                text += (
                    f"rule {choice.rule_id} sends this model to {choice.tag}, which does not. "
                    f"Remove the rule (`sfctl engine rules remove {choice.rule_id}`)."
                )
            else:
                text += "let this model use it."
            return {"action": "unpin", "engine_tag": default, "text": text}
        found = self._capable(default, arch)
        if found is not None:
            return {
                "action": "pin",
                "engine_tag": found,
                "text": f"The installed engine {found} includes '{arch}': "
                f"use it for this model (`sfctl engine pin {record.id} {found}`).",
            }
        for row in self.requirements():
            if row.get("architecture") != arch:
                continue
            build = row.get("min_build")
            note = str(row.get("note") or "")
            if isinstance(build, int):
                return {
                    "action": "install",
                    "engine_tag": f"b{build}",
                    "text": f"llama.cpp b{build} or newer includes '{arch}'. Install it beside the "
                    f"default (`sfctl engine install b{build}`); this model then uses it "
                    "and the others stay where they are.",
                }
            if note:
                return {"action": "find", "engine_tag": None, "text": note}
        return {
            "action": "find",
            "engine_tag": None,
            "text": f"No installed engine includes '{arch}'. A newer llama.cpp build may "
            "(`sfctl engine releases`), or the model's own page may name a fork: add that with "
            "`sfctl engine add`. Only this model will use it.",
        }

    def requirements(self) -> list[dict[str, Any]]:
        if self._requirements is None:
            self._requirements = load_requirements()
        return self._requirements

    def for_model(self, record: ModelRecord) -> dict[str, Any]:
        """Everything the engine picker of one model needs."""
        arch = _arch_of(record)
        memo: dict[Any, Any] = {}
        rows = []
        for info in sorted(self.engines.installed(), key=lambda i: i.installed_at, reverse=True):
            about = self.about(info)
            rows.append(
                {
                    "tag": info.tag,
                    "name": about.name,
                    "is_default": info.tag == self._default_tag(),
                    "health": self.health(info, about)["state"],
                    "includes_architecture": self.engines.knows_architecture(info.tag, arch),
                }
            )
        return {
            "model_id": record.id,
            "architecture": arch,
            "pinned": record.settings.engine_tag,
            "default": self._default_tag(),
            "choice": self.choose(record, memo=memo).to_dict(),
            "suggestion": self.suggestion(record, memo=memo),
            "engines": rows,
        }

    # -- changing builds ---------------------------------------------------

    def describe(self, tag: str, *, name: str | None = None, notes: str | None = None) -> None:
        """Rename a build or write a note on it. The tag never changes."""
        info = self._require(tag)
        about = self.about(info)
        if name is not None:
            if not name.strip():
                raise BadRequestError("the name cannot be empty")
            about.name = name.strip()[:MAX_NAME]
        if notes is not None:
            about.notes = notes.strip()[:MAX_NOTES]
        about.write(info.path)

    def remove(self, tag: str) -> dict[str, Any]:
        """Delete a build nobody needs. There is no force: every blocker has its own fix."""
        info = self._require(tag)
        tag = info.tag  # as the folder is spelled: every check compares text
        self._refuse_removal(tag)
        freed = _tree_size(info.path)
        # Renamed first: Windows refuses that as a whole while any file in it is
        # open, where a delete would stop halfway through a working build.
        doomed = info.path.with_name(f"_{info.path.name}.removed-{int(time.time())}")
        # Measuring the folder took a while: ask again, and once more when the build is
        # out of reach, so that one made the default or pinned meanwhile is put back.
        self._refuse_removal(tag)
        try:
            info.path.rename(doomed)
        except OSError as exc:
            raise EngineInUseError(
                f"engine '{tag}' was not removed: a program is holding a file of it open ({exc})"
            ) from exc
        try:
            self._refuse_removal(tag, gone=True)
        except BaseException as exc:
            # Whatever stopped the question, the build is not known to be free.
            self._put_folder_back(tag, doomed, info.path, exc)
            raise
        gone = _delete_tree(doomed)
        self._changed(tag, "remove")
        if not gone:
            left = _tree_size(doomed)
            log.warning("engine.remove.leftovers", tag=tag, folder=doomed.name, bytes=left)
            return {
                "tag": tag,
                "removed": True,
                "freed_bytes": max(0, freed - left),
                "leftovers": doomed.name,
            }
        log.info("engine.removed", tag=tag, freed_bytes=freed)
        return {"tag": tag, "removed": True, "freed_bytes": freed}

    def _put_folder_back(self, tag: str, doomed: Path, home: Path, why: BaseException) -> None:
        """Undo the rename of a build that turned out to be needed.

        A virus scanner or an indexer opens a folder the moment it is renamed, so
        the first try may be refused; a second later it no longer is.
        """
        try:
            for attempt in range(PUT_BACK_TRIES):
                try:
                    doomed.rename(home)
                    return
                except OSError as exc:
                    log.warning("engine.remove.put_back_failed", tag=tag, error=str(exc))
                    if attempt + 1 == PUT_BACK_TRIES:
                        raise EngineInUseError(
                            f"engine '{tag}' is still needed ({_reason(why)}), but its folder "
                            "could not be moved back. Nothing was deleted: rename "
                            f"'{doomed.name}' to '{home.name}' in the engines folder",
                            details={"tag": tag, "leftovers": doomed.name},
                        ) from exc
                    time.sleep(PUT_BACK_WAIT_S)
        finally:
            # Anything asked while the folder was away was told the build is gone.
            self.engines.forget_caches(tag)
            self.forget()

    def _refuse_removal(self, tag: str, *, gone: bool = False) -> None:
        """409 naming everything that still depends on ``tag``.

        ``gone``: its folder has just been moved away, so what the disk says about
        the default is read from ``active.json`` alone.
        """
        blockers: list[str] = []
        if same_tag(tag, self.engines._read_active() if gone else self._default_tag()):
            blockers.append("it is the default engine (set another default first)")
        elif same_tag(tag, self.config.engine.pinned_tag):
            blockers.append("engine.pinned_tag in the configuration names it")
        users = self.users(tag)
        if users["running"]:
            blockers.append(f"running now: {', '.join(users['running'])} (unload first)")
        if users["pinned"]:
            blockers.append(f"pinned by {', '.join(users['pinned'])} (unpin first)")
        if users["rules"]:
            blockers.append(f"used by rule {', '.join(users['rules'])} (remove the rule first)")
        stranded = self._stranded(tag, users["automatic"])
        if stranded:
            blockers.append(
                f"the only engine here that can load {', '.join(stranded)} "
                "(install another that can, or delete the model first)"
            )
        if blockers:
            raise EngineInUseError(
                f"engine '{tag}' was not removed: {'; '.join(blockers)}",
                details={"tag": tag, "used_by": users},
            )

    def _stranded(self, tag: str, automatic: Sequence[str]) -> list[str]:
        """Which of the models that chose ``tag`` by themselves nothing else could load."""
        if not automatic or self.models is None:
            return []
        default = self._default_tag()
        return [
            record.id
            for record in self.models()
            if record.id in automatic
            and self._capable(default, _arch_of(record), without=tag) is None
        ]

    def prune(self, keep: int | None = None, *, dry_run: bool = True) -> dict[str, Any]:
        """Remove old official builds, keeping the newest ``keep`` and all that is needed.

        Kept whatever their age: the default, the one before it (a rollback needs
        it), a custom build (nobody can download it again), and anything a model, a
        rule or a running server uses. ``dry_run`` only says what would go.
        """
        limit = self.config.engine.keep_versions if keep is None else keep
        if limit < 1:
            raise BadRequestError("keep at least 1 engine", param="keep")
        previous = self.previous_default()
        official = [
            info for info in self.engines.installed() if self.about(info).source == "official"
        ]
        official.sort(key=lambda info: build_number(info.tag) or 0, reverse=True)
        remove: list[dict[str, Any]] = []
        kept: list[dict[str, str]] = []
        memo: dict[Any, Any] = {}
        default = self._default_tag()
        for index, info in enumerate(official):
            users = self.users(info.tag, memo=memo)
            if same_tag(info.tag, default) or same_tag(info.tag, self.config.engine.pinned_tag):
                why = "the default"
            elif same_tag(info.tag, previous):
                why = "the previous default"
            elif any(users.values()):
                why = "in use"
            elif index < limit:
                why = f"one of the newest {limit}"
            else:
                remove.append({"tag": info.tag, "size_bytes": _tree_size(info.path)})
                continue
            kept.append({"tag": info.tag, "why": why})
        failed: list[dict[str, str]] = []
        if not dry_run:
            for row in list(remove):
                try:
                    self.remove(row["tag"])
                except EngineError as exc:  # taken into use meanwhile, or a file held open
                    remove.remove(row)
                    failed.append({"tag": row["tag"], "why": exc.message})
        return {
            "dry_run": dry_run,
            "keep": limit,
            "removed": remove,
            "freed_bytes": sum(int(row["size_bytes"]) for row in remove),
            "kept": kept,
            "failed": failed,
        }

    def _changed(self, tag: str, what: str) -> None:
        self.engines.forget_caches(tag)
        self.forget()
        self.engines._notify_engine_change(tag, what)

    # -- adding a custom build ---------------------------------------------

    async def add(
        self,
        source: Literal["local", "url", "github"],
        *,
        name: str,
        version: str = "",
        notes: str = "",
        path: str | None = None,
        url: str | None = None,
        sha256: str | None = None,
        repo: str | None = None,
        release: str | None = None,
        asset: str | None = None,
    ) -> dict[str, Any]:
        """Install a build from somewhere other than the official releases.

        It gets a folder of its own, is run with ``--version`` and ``--help`` to
        prove it is a ``llama-server`` this StudioForge can drive, and is only then
        moved into place. It is never made the default and changes no model:
        pin a model to it, or write a rule. A failure leaves nothing behind.
        """
        if self.engines.stub_mode:
            raise BadRequestError("the stub engine takes no custom builds")
        name = name.strip()[:MAX_NAME]
        version = version.strip() or (release or "").strip() or time.strftime("%Y%m%d-%H%M")
        tag = engine_id(name, version)
        async with self._add_lock:
            dest = self.engines.engine_dir(tag)
            if dest.exists():
                raise EngineExistsError(
                    f"engine '{tag}' exists already. Builds are never replaced in place: give this "
                    "one another version, then remove the old one"
                )
            staging = dest.parent / f"_{tag}.new"
            if not await asyncio.to_thread(_delete_tree, staging):
                raise EngineError(
                    f"the remains of an earlier attempt, engines/{staging.name}, could not be "
                    "deleted. Close whatever has it open and try again",
                    status_code=409,
                )
            report = self.engines._progress_tracker(tag, None)
            try:
                if source == "local":
                    verification, origin = await self._stage_local(path, sha256, staging, report)
                elif source == "url":
                    verification, origin = await self._stage_url(tag, url, sha256, staging, report)
                else:
                    verification, origin = await self._stage_github(
                        tag, repo, release, asset, sha256, staging, report
                    )
                report("check", 0.0)
                binary, version_line = await self._prove(staging)
                await asyncio.to_thread(_make_writable, staging)
                files = await asyncio.to_thread(_hash_tree, staging)
                variant = guess_variant((staging / binary).parent)
                info = EngineInfo(
                    tag=tag,
                    path=dest,
                    server_binary=dest / binary,
                    variant=variant,
                    version_string=version_line,
                    installed_at=time.time(),
                    backend=variant_backend(variant),
                    verified=verification.verified,
                    verified_by=verification.by,
                    archive_sha256=verification.sha256,
                    warnings=list(verification.warnings),
                    smoke_result=SMOKE_BINARY_ONLY,
                )
                # Both records go in before the folder gets its name: a build is either
                # installed with them or not installed.
                self.engines._write_meta(info.model_copy(update={"path": staging}))
                About(
                    name=name,
                    version=version,
                    notes=notes.strip()[:MAX_NOTES],
                    source="fork" if source == "github" else source,
                    origin=origin,
                    files=files,
                    added_at=time.time(),
                ).write(staging)
                await asyncio.to_thread(_swap_engine_dir, staging, dest)
            except BaseException as exc:
                await asyncio.to_thread(_delete_tree, staging)
                self.engines._note_progress(tag, "error", 1.0, error=str(exc) or type(exc).__name__)
                raise
            self._changed(tag, "install")
            await self.engines._warm_flag_cache(tag)
            await self.check(tag)
            self.engines._note_progress(tag, "done", 1.0, done=True)
            log.info("engine.custom.added", tag=tag, source=source, origin=origin)
            return self.row(self._require(tag), detail=True)

    async def _stage_local(
        self, path: str | None, sha256: str | None, staging: Path, report: Callable[..., None]
    ) -> tuple[Verification, str]:
        if not path or not path.strip():
            raise BadRequestError(f"give the path of {BIN_NAME}, its folder, or an archive")
        given = Path(path.strip().strip('"'))
        if not given.is_absolute() or str(given).startswith(("\\\\", "//")):
            raise BadRequestError(
                "the path must be a full path on one of this machine's own drives"
            )
        kind = await asyncio.to_thread(_path_kind, given)
        if kind is None:
            raise EngineNotFoundError(f"there is nothing at '{given.name}' on the server's disk")
        if kind == "file" and (given.suffix.lower() == ".zip" or _is_tarball(given)):
            digest = await asyncio.to_thread(sha256_file, given)
            self._expect(digest, sha256, given.name)
            await asyncio.to_thread(_verify_archive, given)
            await asyncio.to_thread(extract_engine_archive, given, staging)
            by = "sha256 given by you" if sha256 else "none: added from this machine"
            return Verification(bool(sha256), by, digest), given.name
        if kind == "file":
            if given.name != BIN_NAME:
                raise EngineIncompatibleError(
                    f"'{given.name}' is not {BIN_NAME}. Point at the {BIN_NAME} of the build, at "
                    "its folder, or at a .zip / .tar.gz of it"
                )
            folder = given.parent
            digest = await asyncio.to_thread(sha256_file, given)
            self._expect(digest, sha256, given.name)
        else:
            binary = find_server_binary(given)
            if binary is None:
                raise EngineIncompatibleError(f"the folder '{given.name}' has no {BIN_NAME} in it")
            # A CMake tree: the libraries sit beside the program, not at its root.
            has_library = any((given / name).is_file() for name in LLAMA_LIBRARY_NAMES)
            folder = given if has_library or binary.parent == given else binary.parent
            self._expect(await asyncio.to_thread(sha256_file, binary), sha256, binary.name)
        report("copy", 0.0)
        await asyncio.to_thread(_copy_build, folder, staging)
        # Never "verified": the checksum given is that of one file, not of the folder.
        by = f"none: only {BIN_NAME} was compared" if sha256 else "none: added from this machine"
        return Verification(False, by, None), folder.name

    async def _stage_url(
        self,
        tag: str,
        url: str | None,
        sha256: str | None,
        staging: Path,
        report: Callable[..., None],
    ) -> tuple[Verification, str]:
        parts = urlsplit((url or "").strip())
        if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
            raise BadRequestError(
                "the address must start with https:// and carry no user name or password"
            )
        if not sha256:
            raise BadRequestError(
                "an engine from a URL needs its sha256: it is a program this server will run, and "
                "the checksum is what says it is the one you mean"
            )
        filename = Path(unquote(parts.path)).name
        if not filename.lower().endswith((".zip", ".tar.gz", ".tgz")):
            raise BadRequestError("the address must end in .zip, .tar.gz or .tgz")
        archive = self.config.downloads_dir / f"{tag}--{filename}"
        assert url is not None
        # A client of its own: the shared one carries the GitHub token, if there is one.
        client = self.url_client or httpx.AsyncClient(
            follow_redirects=True, timeout=httpx.Timeout(30.0, read=300.0)
        )
        try:
            await self.engines._download(url.strip(), archive, 0, "download", report, client=client)
            digest = await asyncio.to_thread(sha256_file, archive)
            self._expect(digest, sha256, filename)
            await asyncio.to_thread(_verify_archive, archive)
            await asyncio.to_thread(extract_engine_archive, archive, staging)
        finally:
            with contextlib.suppress(OSError):
                archive.unlink(missing_ok=True)
            if client is not self.url_client:
                await client.aclose()
        origin = f"{parts.hostname}{parts.path}"
        return Verification(True, "sha256 given by you", digest), origin

    async def _stage_github(
        self,
        tag: str,
        repo: str | None,
        release: str | None,
        asset_name: str | None,
        sha256: str | None,
        staging: Path,
        report: Callable[..., None],
    ) -> tuple[Verification, str]:
        repo, release = (repo or "").strip(), (release or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9._-]{1,100}", repo):
            raise BadRequestError("the repository must look like 'owner/name'")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,99}", release):
            raise BadRequestError("give the release tag to install")
        asset, offered = await self._fork_asset(repo, release, asset_name)
        if asset is None:
            raise EngineNotFoundError(
                f"{repo} {release} has no archive for this machine that can be picked "
                "automatically. Name one with `asset`: " + (", ".join(offered[:20]) or "none")
            )
        archive = self.config.downloads_dir / f"{tag}--{asset.name}"
        companion: Path | None = None
        try:
            await self.engines._download(asset.url, archive, asset.size_bytes, "download", report)
            await asyncio.to_thread(_verify_archive, archive)
            if sha256:
                digest = await asyncio.to_thread(sha256_file, archive)
                self._expect(digest, sha256, asset.name)
                verification = Verification(True, "sha256 given by you", digest)
            else:
                verification = await self.engines._verify_download(asset, archive)
            await asyncio.to_thread(extract_engine_archive, archive, staging)
            if asset.needs_cudart and asset.cudart_url:
                companion = self.config.downloads_dir / f"{tag}--cudart.zip"
                await self.engines._download(asset.cudart_url, companion, 0, "cudart", report)
                verification = await self.engines._verify_companion(asset, companion, verification)
                await asyncio.to_thread(extract_engine_archive, companion, staging)
        finally:
            for leftover in (archive, companion):
                if leftover is not None:
                    with contextlib.suppress(OSError):
                        leftover.unlink(missing_ok=True)
        return verification, f"github.com/{repo}/releases/tag/{release}"

    async def _fork_asset(
        self, repo: str, release: str, wanted: str | None
    ) -> tuple[EngineAsset | None, list[str]]:
        """The archive of a fork's release to install, and the names it offers."""
        address = f"{GITHUB_API}/repos/{repo}/releases/tags/{release}"
        try:
            resp = await self.engines.client.get(address)
            if resp.status_code == 404:
                raise EngineNotFoundError(f"{repo} has no release '{release}' on GitHub")
            resp.raise_for_status()
            payload = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise EngineError(
                f"could not read {repo} {release} from GitHub: {exc}", status_code=502
            ) from exc
        raw = payload.get("assets") if isinstance(payload, dict) else None
        raw = [a for a in raw if isinstance(a, dict)] if isinstance(raw, list) else []
        names = [str(a.get("name") or "") for a in raw]
        archives = [n for n in names if n.lower().endswith((".zip", ".tar.gz", ".tgz"))]
        parsed = build_assets(release, raw)
        if not wanted:
            gpus = self.engines._gpus()
            driver = self.engines._cuda_driver_version()
            return self.engines.select_asset(parsed, gpus=gpus, cuda_driver=driver), archives
        for known in parsed:
            if known.name == wanted:
                return known, archives
        for row in raw:
            if row.get("name") != wanted or wanted not in archives:
                continue
            digest = str(row.get("digest") or "")
            return (
                EngineAsset(
                    tag=release,
                    name=wanted,
                    url=str(row.get("browser_download_url") or ""),
                    size_bytes=int(row.get("size") or 0),
                    os_token=self.engines.os_token,
                    arch=self.engines.arch_token,
                    variant="unknown",
                    needs_cudart=False,
                    cudart_url=None,
                    sha256=digest.removeprefix("sha256:") if digest.startswith("sha256:") else None,
                ),
                archives,
            )
        return None, archives

    @staticmethod
    def _expect(actual: str, expected: str | None, name: str) -> None:
        if not expected:
            return
        want = expected.strip().lower().removeprefix("sha256:")
        if not re.fullmatch(r"[0-9a-f]{64}", want):
            raise BadRequestError("a sha256 is 64 hexadecimal characters")
        if want != actual:
            raise EngineChecksumError(
                f"{name} does not have the sha256 you gave (expected {want}, got {actual}); "
                "nothing was installed",
                details={"expected": want, "actual": actual},
            )

    async def _prove(self, staging: Path) -> tuple[Path, str]:
        """Run the staged program's ``--version`` and ``--help``; ``(relative binary, version)``."""
        _make_executable(staging)
        binary = find_server_binary(staging)
        if binary is None:
            raise EngineIncompatibleError(f"there is no {BIN_NAME} in it")
        code, text = await self.engines._capture(binary, ["--version"])
        version = _version_line(text)
        if code != 0 or version is None:
            tail = " / ".join(line.strip() for line in text.splitlines()[-4:] if line.strip())
            raise EngineIncompatibleError(
                f"'{BIN_NAME} --version' did not answer like llama.cpp (exit code {code}). "
                "The usual causes are a missing library beside it or a build for another "
                f"processor or CUDA version. It said: {tail[:400] or 'nothing'}"
            )
        _code, help_output = await self.engines._capture(binary, ["--help"])
        missing = [flag for flag in REQUIRED_FLAGS if not _mentions(help_output, flag)]
        if missing:
            raise EngineIncompatibleError(
                f"this build does not have {len(missing)} option(s) StudioForge uses on every "
                f"load: {', '.join(missing)}. It is probably too old; use a build made from a "
                "newer llama.cpp",
                details={"missing_flags": missing},
            )
        return binary.relative_to(staging), version

    # -- health ------------------------------------------------------------

    async def check(self, tag: str, *, load_test: bool = False) -> dict[str, Any]:
        """Is this build intact and able to run here? Records and returns the answer.

        Cheap by default (files, ``--version``, options, the GPUs it sees).
        ``load_test`` also loads a small model on a GPU, like the smoke test.
        """
        info = self._require(tag)
        tag = info.tag
        about = self.about(info)
        checks: list[dict[str, Any]] = []

        def note(what: str, state: HealthState, text: str) -> None:
            checks.append({"check": what, "state": state, "text": text})

        if self.engines.stub_mode:
            return {
                "state": "ok",
                "summary": "stub engine",
                "checks": [],
                "checked_at": time.time(),
            }
        if about.files:
            now = await asyncio.to_thread(_hash_tree, info.path)
            changed = sorted(n for n, digest in about.files.items() if now.get(n) != digest)
            # A library that was not there at install is as bad as a changed one:
            # Windows loads what lies beside the program first.
            changed += sorted(
                n
                for n in now.keys() - about.files.keys()
                if n.lower().endswith((".dll", ".exe", ".so", ".dylib")) or ".so." in n
            )
            if changed:
                shown = ", ".join(changed[:5]) + ("..." if len(changed) > 5 else "")
                note(
                    "files", "failed", f"{len(changed)} file(s) changed, missing or added: {shown}"
                )
            else:
                note("files", "ok", f"all {len(about.files)} files are as they were installed")
        else:
            note("files", "unknown", "installed before checksums per file were kept")

        code, text = await self.engines._capture(info.server_binary, ["--version"])
        version = _version_line(text)
        if code == 0 and version:
            note("runs", "ok", version)
            try:
                help_output = await self.engines.help_text(tag)
            except EngineError as exc:
                note("options", "warning", f"its option list could not be read: {exc}")
            else:
                missing = [f for f in REQUIRED_FLAGS if not _mentions(help_output, f)]
                if missing:
                    note("options", "failed", f"it lacks {', '.join(missing)}")
                else:
                    note("options", "ok", "it has every option StudioForge uses")
            try:
                devices = await self.engines.list_devices(tag)
            except EngineError as exc:
                raise EngineNotFoundError(
                    f"engine '{tag}' was removed while it was being checked"
                ) from exc
            if devices:
                note("devices", "ok", f"it sees {len(devices)} device(s)")
            else:
                note("devices", "warning", "it lists no GPU (a CPU build, or no driver)")
        else:
            note("runs", "failed", f"'--version' failed with exit code {code}")
        if find_llama_library(info.server_binary) is None:
            note("models", "warning", "no llama library to read the known architectures from")
        elif architecture_table(info.server_binary) is None:
            note("models", "warning", "its list of architectures could not be read")
        else:
            note("models", "ok", "its list of architectures is readable")
        if load_test:
            ok, label, detail = await self.engines.smoke_check(tag)
            text = "loaded a small model" if ok else detail.splitlines()[0][:300]
            note("load", "ok" if label == "passed" else "warning" if ok else "failed", text)

        states = {entry["state"] for entry in checks}
        state: HealthState = (
            "failed" if "failed" in states else "warning" if "warning" in states else "ok"
        )
        worst = [entry["text"] for entry in checks if entry["state"] == state]
        summary = "everything checked is fine" if state == "ok" else "; ".join(worst)
        health = {
            "state": state,
            "summary": summary[:500],
            "checked_at": time.time(),
            "checks": checks,
        }
        # Re-read: a rename may have landed while the program was running.
        latest = self.about(info)
        latest.health = health
        with contextlib.suppress(OSError):
            latest.write(info.path)
        self.forget()
        fresh = self._get(tag)
        return self.health(fresh, latest) if fresh is not None else health


def _mentions(help_output: str, flag: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(flag)}(?![\w-])", help_output) is not None


def _capability_notes(features: EngineFeatures) -> dict[str, Any]:
    """The few facts that decide between builds, from the program's own ``--help``."""
    data = features.to_dict()
    return {
        "known": bool(data.get("known")),
        "spec_types": list(data.get("spec_types") or []),
        "split_modes": list(data.get("split_modes") or []),
    }


def protected_tags(library: EngineLibrary, tags: Iterable[str]) -> set[str]:
    """The tags among ``tags`` something depends on: never pruned."""
    return {tag for tag in tags if any(library.users(tag).values())}
