"""Back up and restore the settings a person would hate to lose (D102).

One zip: ``config.yaml``, every per-model settings row with its tags and note,
the engine rules, the virtual models and the saved benchmark reports, with a
``manifest.json`` naming the app version, the database schema version, a sha256
for each entry and the custom engines (names only, never their files).

Format 2 keeps format 1's four file names and puts the new data inside
``model_settings.json``. A build that reads only format 1 then refuses the file by
its version ("made by a newer StudioForge, update first"); a new file name would
have made it say "not a StudioForge backup". Format 1 is still read.

**No secret goes in**: not ``server.api_key``, ``mcp.pin`` or ``hf.token``, and
not the API keys or accounts (their hashes stay in the database). A restore
keeps whatever the install has. A stored value this build cannot read is left out
on its own, named in the manifest, and never deleted by a restore. GPU leases and
tenants are runtime arrangements and are left out too, as are model files.

A restore is planned first (:func:`plan_restore`, the dry run) and applied by
:func:`apply_restore`: everything is validated before anything is written, the
current state is backed up, and the database rows and ``config.yaml`` change
together or not at all. A backup is a file somebody hands you, so it is read as
untrusted: only the known entry names are accepted (no paths, so no zip-slip),
each with a size limit enforced while decompressing.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import io
import json
import lzma
import time
import zipfile
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from studioforge import __version__
from studioforge.config import (
    CONFIG_SCHEMA_VERSION,
    SECRET_CONFIG_PATHS,
    Config,
    apply_overrides,
    explain_validation_error,
    restart_required_for,
    saved_dump,
)
from studioforge.config_explain import drop_empty_entries, section_paths, unknown_keys
from studioforge.core.engine_library import ABOUT_FILE, CUSTOM_SOURCES, RULES_FILE
from studioforge.core.model_notes import ModelNotes, clean_note, clean_tags
from studioforge.core.support_bundle import secret_values
from studioforge.db import SCHEMA_VERSION
from studioforge.errors import BadRequestError, StudioForgeError
from studioforge.logging import get_logger
from studioforge.secure_files import write_private
from studioforge.types import AdapterAttachment, ModelSettings, VirtualPreset

__all__ = [
    "MAX_ARCHIVE_BYTES",
    "Backup",
    "BackupError",
    "Plan",
    "apply_restore",
    "auto_backup",
    "backup_name",
    "create_backup",
    "plan_restore",
    "plan_to_text",
    "read_backup",
]

log = get_logger(__name__)

FORMAT = "studioforge-settings-backup"
FORMAT_VERSION = 2
MAX_ARCHIVE_BYTES = 32 << 20
_MANIFEST = "manifest.json"
_CONFIG = "config.yaml"
_SETTINGS = "model_settings.json"
_VIRTUAL = "virtual_models.json"
_BENCHMARKS = "benchmarks.json"
#: Entry name -> largest decompressed size accepted. No other name is read.
ENTRY_LIMITS: dict[str, int] = {
    _MANIFEST: 64 << 10,
    _CONFIG: 1 << 20,
    _SETTINGS: 8 << 20,
    _VIRTUAL: 8 << 20,
    _BENCHMARKS: 64 << 20,
}
#: Automatic pre-restore backups kept, newest first.
AUTO_BACKUPS_KEPT = 10
_AUTO_PREFIX = "pre-restore-"
#: Config sections that are not settings to carry over.
EXCLUDED_SECTIONS = ("tenants",)
EXCLUDED = (
    "server.api_key, mcp.pin, hf.token, notices.webhook_url (secrets)",
    "API keys and accounts (their hashes are secrets)",
    "GPU leases and tenants",
    "model and adapter files, download history, usage totals, planner calibration",
    "engine builds (custom ones are listed by name in the manifest)",
)
MODES = ("merge", "replace")
#: What replaces a secret found inside an otherwise ordinary value.
REDACTED = "[REDACTED]"
_MAX_REPORTED = 10


class BackupError(StudioForgeError):
    """A backup that cannot be read or must not be applied."""

    status_code = 400
    error_type = "invalid_request_error"
    code = "invalid_backup"


_VERSIONS = (
    ("format_version", FORMAT_VERSION, "backup format"),
    ("schema_version", SCHEMA_VERSION, "database schema"),
)
#: The parts of a plan that are compared row by row.
_ROW_PARTS = ("model_settings", "virtual_models", "model_notes", "engine_rules")
#: Values that name a row: never rewritten by redaction.
_ID_KEYS = frozenset({"model_id", "id", "base_model_id"})
_RULE_TEXT = ("architecture", "model", "note")
_MAX_RULES = 500
_MAX_ENGINES_LISTED = 50


@dataclass
class Backup:
    """A backup that passed every check that needs no install to compare with."""

    manifest: dict[str, Any]
    config: dict[str, Any]
    #: model id -> the settings row, as stored.
    settings: dict[str, dict[str, Any]]
    virtual: dict[str, dict[str, Any]]
    benchmarks: list[dict[str, Any]]
    #: model id -> {"tags", "note"}; ``None`` = the file says nothing about them (format 1).
    notes: dict[str, dict[str, Any]] | None = None
    #: In file order, which is the order they match in; ``None`` = says nothing.
    rules: list[dict[str, Any]] | None = None
    #: What could not be read when the file was made: ``kind``, ``id``, ``fields``
    #: (empty: the whole row).
    skipped: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    custom_engines: list[dict[str, str]] = dataclasses.field(default_factory=list)


@dataclass
class Plan:
    """What a restore would do. :meth:`to_dict` is the dry run."""

    mode: str
    backup: Backup
    changes: dict[str, Any]
    warnings: list[str]
    needs_restart: list[str]
    needs_reload: list[str]
    #: The validated new configuration; ``None`` when no setting changes.
    updated: Config | None = None
    #: Who asked, for rebuilding the configuration at apply time.
    accounts: Any = None
    local_admin: bool = False

    @property
    def empty(self) -> bool:
        return (
            self.updated is None
            and not any(
                self.changes[part][kind]
                for part in _ROW_PARTS
                for kind in ("added", "changed", "removed")
            )
            and not self.changes["benchmarks"]["added"]
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "manifest": self.backup.manifest,
            "changes": self.changes,
            "warnings": self.warnings,
            "needs_restart": self.needs_restart,
            "needs_reload": self.needs_reload,
            "nothing_to_change": self.empty,
        }


def backup_name(prefix: str = "studioforge-backup-") -> str:
    return f"{prefix}{time.strftime('%Y%m%d-%H%M%S')}.zip"


# ---------------------------------------------------------------------------
# Create
# ---------------------------------------------------------------------------


def _portable_config(config: Config) -> dict[str, Any]:
    """The saved configuration without secrets and without the excluded sections."""
    data = saved_dump(config)
    for section, key in SECRET_CONFIG_PATHS:
        if isinstance(data.get(section), dict):
            data[section].pop(key, None)
    for section in EXCLUDED_SECTIONS:
        data.pop(section, None)
    return data


def _virtual_rows(db: Any) -> list[dict[str, Any]]:
    return [
        {
            key: row.get(key)
            for key in ("id", "base_model_id", "name", "adapters", "preset", "created_at")
        }
        for row in db.list_virtual_models()
    ]


def _benchmark_rows(db: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = db.query(
        "SELECT model_id, ts, ctx_size, max_tokens, report_json FROM benchmarks ORDER BY id"
    )
    return rows


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, indent=1, sort_keys=True, default=str).encode("utf-8")


def _readable(model: Any, payload: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """``payload`` without the fields ``model`` refuses, and their names.

    The registry's own rule (``Registry._settings_from``): one field this build
    cannot read costs that field, not the row. ``({}, every field)`` when even the
    rest is refused.
    """
    try:
        model.model_validate(payload)
    except ValidationError as exc:
        bad = sorted({str(e["loc"][0]) for e in exc.errors() if e.get("loc")})
        kept = {key: value for key, value in payload.items() if key not in bad}
        try:
            model.model_validate(kept)
        except ValidationError:
            return {}, sorted(str(key) for key in payload)
        return kept, bad
    return dict(payload), []


def _skip(kind: str, ident: str, fields: list[str] | None = None) -> dict[str, Any]:
    return {"kind": kind, "id": ident, "fields": fields or []}


def _skip_text(item: Mapping[str, Any]) -> str:
    noun = {"settings": "settings of", "virtual_model": "virtual model"}.get(
        item["kind"], item["kind"]
    )
    fields = ", ".join(item["fields"])
    return f"{noun} {item['id']}" + (f": {fields}" if fields else "")


def _valid_rows(
    db: Any, skipped: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The settings and virtual models a restore would accept.

    A stored value this build cannot read is already being ignored by the
    registry; putting it in the zip would make the whole backup unrestorable. It
    is left out on its own and named in ``skipped``.
    """
    settings: dict[str, Any] = {}
    for model_id, values in sorted(db.all_model_settings().items()):
        if not isinstance(values, dict):
            skipped.append(_skip("settings", model_id))
            continue
        kept, bad = _readable(ModelSettings, values)
        if bad:
            skipped.append(_skip("settings", model_id, bad if kept else None))
        if kept or not bad:
            settings[model_id] = kept
    virtual: list[dict[str, Any]] = []
    for row in _virtual_rows(db):
        parts: list[str] = []
        adapters = row["adapters"] or []
        if not isinstance(adapters, list) or not all(
            _text(row.get(key)) for key in ("id", "base_model_id", "name")
        ):
            skipped.append(_skip("virtual_model", str(row.get("id"))))
            continue
        good = []
        for attachment in adapters:
            try:
                AdapterAttachment.model_validate(attachment)
            except (ValidationError, TypeError):
                parts = ["adapters"]
                continue
            good.append(attachment)
        preset = row["preset"]
        if preset is not None:
            kept, bad = (
                _readable(VirtualPreset, preset) if isinstance(preset, dict) else ({}, ["?"])
            )
            if bad:
                parts.append("preset")
            preset = kept or None
        if parts:
            skipped.append(_skip("virtual_model", row["id"], parts))
        virtual.append({**row, "adapters": good, "preset": preset})
    return settings, virtual


def _note_rows(db: Any) -> dict[str, dict[str, Any]]:
    return {
        model_id: {"tags": list(note.tags), "note": note.note}
        for model_id, note in sorted(ModelNotes(db).all().items())
        if not note.empty
    }


def _rule(row: Any) -> dict[str, Any] | None:
    """One engine rule in its stored shape, or ``None`` when it is not one."""
    if not (isinstance(row, dict) and _text(row.get("id")) and _text(row.get("engine_tag"))):
        return None
    created = row.get("created_at")
    out = {"id": row["id"], "engine_tag": row["engine_tag"]}
    for key in _RULE_TEXT:
        value = row.get(key) or ""
        if not isinstance(value, str):
            return None
        out[key] = value
    out["created_at"] = created if isinstance(created, (int, float)) else 0.0
    return out


def _engine_rules(config: Config) -> list[dict[str, Any]] | None:
    """``engines/rules.json``; ``[]`` without one, ``None`` when it cannot be read."""
    path = config.engines_dir / RULES_FILE
    try:
        if not path.is_file():
            return []
        rows = json.loads(path.read_text(encoding="utf-8-sig"))["rules"]
        if not isinstance(rows, list):
            return None
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return None
    return [rule for row in rows[:_MAX_RULES] if (rule := _rule(row)) is not None]


def _custom_engines(config: Config) -> list[dict[str, str]]:
    """The builds nobody can download again, by name: their files are not backed up."""
    found: list[dict[str, str]] = []
    try:
        folders = sorted(config.engines_dir.iterdir())
    except OSError:
        return found
    for folder in folders:
        try:
            about = json.loads((folder / ABOUT_FILE).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError, RecursionError):
            continue
        if not isinstance(about, dict) or about.get("source") not in CUSTOM_SOURCES:
            continue
        found.append(
            {
                "tag": folder.name,
                **{
                    k: str(about.get(k) or "")[:300] for k in ("name", "version", "notes", "source")
                },
            }
        )
    return found[:_MAX_ENGINES_LISTED]


def _redact(value: Any, secrets_: list[str]) -> Any:
    """``value`` with every secret blanked out of its *strings*.

    Done before serialising: replacing in the finished bytes also rewrote numbers
    (an MCP PIN of 131072 and a ``ctx_size`` of 131072) and left a file that could
    not be read back.
    """
    if isinstance(value, str):
        for secret in secrets_:
            value = value.replace(secret, REDACTED)
        return value
    if isinstance(value, Mapping):
        return {k: v if k in _ID_KEYS else _redact(v, secrets_) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact(v, secrets_) for v in value]
    return value


def _benchmarks_for_backup(
    db: Any, secrets_: list[str], skipped: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    out = []
    for row in _benchmark_rows(db):
        try:
            report = json.loads(row["report_json"])
        except (TypeError, ValueError, RecursionError):
            report = None
        if not (isinstance(report, dict) and _good_benchmark(row)):
            skipped.append(_skip("benchmark", str(row.get("model_id"))))
            continue
        cleaned = _redact(report, secrets_)
        if cleaned != report:
            row = {**row, "report_json": json.dumps(cleaned)}
        out.append(row)
    return out


def _good_benchmark(row: Mapping[str, Any]) -> bool:
    return (
        _text(row.get("model_id"))
        and isinstance(row.get("ts"), (int, float))
        and _optional_int(row.get("ctx_size"))
        and _optional_int(row.get("max_tokens"))
        and isinstance(row.get("report_json"), str)
    )


def create_backup(config: Config, db: Any) -> bytes:
    """The zip, in memory. It is read back before it is returned."""
    skipped: list[dict[str, Any]] = []
    settings, virtual = _valid_rows(db, skipped)
    # A secret pasted somewhere it does not belong (an expert flag, a system
    # prompt, a note) is still a secret.
    secrets_ = secret_values(config)
    library: dict[str, Any] = {
        "model_settings": [{"model_id": k, "settings": v} for k, v in settings.items()],
        "model_notes": [{"model_id": k, **v} for k, v in _note_rows(db).items()],
    }
    rules = _engine_rules(config)
    if rules is None:
        skipped.append(_skip("engine_rules", RULES_FILE))
    else:
        library["engine_rules"] = rules
    entries = {
        _CONFIG: yaml.safe_dump(
            _redact(_portable_config(config), secrets_), sort_keys=False
        ).encode("utf-8"),
        _SETTINGS: _json_bytes(_redact(library, secrets_)),
        _VIRTUAL: _json_bytes(_redact(virtual, secrets_)),
        _BENCHMARKS: _json_bytes(_benchmarks_for_backup(db, secrets_, skipped)),
    }
    if skipped:
        log.warning(
            "left out of the backup: stored values this version refuses",
            rows=[_skip_text(item) for item in skipped],
        )
    too_big = [n for n, payload in entries.items() if len(payload) > ENTRY_LIMITS[n]]
    if too_big:
        raise BackupError(f"{', '.join(too_big)} is too large to back up", status_code=500)
    manifest = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "app_version": __version__,
        "schema_version": SCHEMA_VERSION,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "secrets_included": False,
        "excluded": list(EXCLUDED),
        "skipped_invalid": [_skip_text(item) for item in skipped],
        "skipped": skipped,
        "custom_engines": _redact(_custom_engines(config), secrets_),
        "entries": [
            {"name": name, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
            for name, payload in entries.items()
        ],
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(_MANIFEST, _json_bytes(manifest))
        for name, payload in entries.items():
            archive.writestr(name, payload)
    if buffer.tell() > MAX_ARCHIVE_BYTES:
        raise BackupError(
            f"the backup would be larger than the {MAX_ARCHIVE_BYTES >> 20} MiB a restore reads",
            status_code=500,
        )
    data = buffer.getvalue()
    try:
        read_backup(data)
    except BackupError as exc:  # better no file than one that fails when it is needed
        raise BackupError(
            f"the backup just made cannot be read back, so it was not kept: {exc.message}",
            status_code=500,
        ) from exc
    return data


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------


def _read_entries(data: bytes) -> dict[str, bytes]:
    if len(data) > MAX_ARCHIVE_BYTES:
        raise BackupError(f"the file is larger than {MAX_ARCHIVE_BYTES >> 20} MiB")
    out: dict[str, bytes] = {}
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            infos = archive.infolist()
            if len(infos) > len(ENTRY_LIMITS) or any(i.filename not in ENTRY_LIMITS for i in infos):
                _refuse_if_newer(archive)  # say "newer" before "not a backup"
            if len(infos) > len(ENTRY_LIMITS):
                raise BackupError("the zip holds more files than a settings backup does")
            for info in infos:
                limit = ENTRY_LIMITS.get(info.filename)
                if limit is None:
                    raise BackupError(
                        f"unexpected entry {info.filename[:80]!r}: not a StudioForge backup"
                    )
                if info.filename in out:
                    raise BackupError(f"{info.filename} appears twice in the zip")
                if info.flag_bits & 0x1:
                    raise BackupError(f"{info.filename} is encrypted")
                # Read one byte past the limit: the header's size is only a claim.
                with archive.open(info) as handle:
                    payload = handle.read(limit + 1)
                if len(payload) > limit:
                    raise BackupError(f"{info.filename} is larger than {limit} bytes")
                out[info.filename] = payload
    except BackupError:
        raise
    except (
        zipfile.BadZipFile,
        zlib.error,
        lzma.LZMAError,
        EOFError,
        OSError,
        ValueError,
        NotImplementedError,
    ) as exc:
        raise BackupError(f"not a readable zip file ({exc})") from exc
    return out


def _newer(what: str, theirs: int, ours: int) -> BackupError:
    return BackupError(
        f"this backup was made by a newer StudioForge ({what} {theirs}; this one "
        f"reads up to {ours}). Update this install first.",
        code="backup_too_new",
    )


def _refuse_if_newer(archive: zipfile.ZipFile) -> None:
    """Raise ``backup_too_new`` when the manifest of an unfamiliar zip says so."""
    try:
        with archive.open(_MANIFEST) as handle:
            manifest = json.loads(handle.read(ENTRY_LIMITS[_MANIFEST]).decode("utf-8"))
        assert manifest["format"] == FORMAT
    except Exception:  # noqa: BLE001 - not ours, or unreadable: the usual refusal follows
        return
    for key, ours, what in _VERSIONS:
        theirs = manifest.get(key)
        if isinstance(theirs, int) and theirs > ours:
            raise _newer(what, theirs, ours)


def _load_json(entries: Mapping[str, bytes], name: str, kind: type) -> Any:
    try:
        value = json.loads(entries[name].decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise BackupError(f"{name} is not valid JSON") from exc
    if not isinstance(value, kind):
        raise BackupError(f"{name} does not hold what a backup holds")
    return value


def _check_manifest(entries: Mapping[str, bytes]) -> dict[str, Any]:
    if _MANIFEST not in entries:
        raise BackupError("there is no manifest.json: not a StudioForge backup")
    manifest = _load_json(entries, _MANIFEST, dict)
    if manifest.get("format") != FORMAT:
        raise BackupError("the manifest does not describe a StudioForge settings backup")
    for key, ours, what in _VERSIONS:
        theirs = manifest.get(key)
        if not isinstance(theirs, int):
            raise BackupError(f"the manifest has no {key}")
        if theirs > ours:
            raise _newer(what, theirs, ours)
    listed = manifest.get("entries")
    if not isinstance(listed, list) or not all(isinstance(e, dict) for e in listed):
        raise BackupError("the manifest has no entry list")
    hashes = {str(e.get("name")): e.get("sha256") for e in listed}
    present = set(entries) - {_MANIFEST}
    if set(hashes) != present or present != set(ENTRY_LIMITS) - {_MANIFEST}:
        raise BackupError("the zip and its manifest do not list the same files")
    for name in present:
        if hashlib.sha256(entries[name]).hexdigest() != hashes[name]:
            raise BackupError(f"{name} does not match its checksum: the backup is damaged")
    return dict(manifest)


def _parse_config(payload: bytes) -> dict[str, Any]:
    try:
        text = payload.decode("utf-8")
        # No aliases: we write none, and they let a small file expand enormously.
        if any(isinstance(e, yaml.AliasEvent) for e in yaml.parse(text, Loader=yaml.SafeLoader)):
            raise BackupError(f"{_CONFIG} uses YAML aliases, which a backup never does")
        value = yaml.safe_load(text)
    except (yaml.YAMLError, UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise BackupError(f"{_CONFIG} is not valid YAML") from exc
    if not isinstance(value, dict):
        raise BackupError(f"{_CONFIG} must hold a mapping of settings")
    return value


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _optional_int(value: Any) -> bool:
    return value is None or (isinstance(value, int) and -(2**62) < value < 2**62)


def read_backup(data: bytes) -> Backup:
    """Parse and validate every entry; raises :class:`BackupError` naming what is wrong."""
    entries = _read_entries(data)
    manifest = _check_manifest(entries)
    config = _parse_config(entries[_CONFIG])
    wrong: list[str] = []

    settings: dict[str, dict[str, Any]] = {}
    notes: dict[str, dict[str, Any]] | None = None
    rules: list[dict[str, Any]] | None = None
    if manifest["format_version"] >= 2:
        library = _load_json(entries, _SETTINGS, dict)
        rows = library.get("model_settings")
        if not isinstance(rows, list):
            raise BackupError(f"{_SETTINGS} has no list of model settings")
        notes = _read_notes(library.get("model_notes"), wrong)
        rules = _read_rules(library.get("engine_rules"), wrong)
    else:
        rows = _load_json(entries, _SETTINGS, list)
    for index, row in enumerate(rows):
        model_id = str(row.get("model_id") or "") if isinstance(row, dict) else ""
        values = row.get("settings") if isinstance(row, dict) else None
        if not isinstance(values, dict) or not _text(model_id) or model_id in settings:
            wrong.append(f"{_SETTINGS} item {index}: needs a unique model_id and settings")
            continue
        try:
            ModelSettings.model_validate(values)
        except ValidationError as exc:
            wrong.append(f"settings of {model_id}: {_first(exc)}")
            continue
        settings[model_id] = values

    virtual: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(_load_json(entries, _VIRTUAL, list)):
        if not (
            isinstance(row, dict)
            and all(_text(row.get(k)) for k in ("id", "base_model_id", "name"))
            and isinstance(row.get("adapters"), list)
            and row["id"] not in virtual
        ):
            wrong.append(f"{_VIRTUAL} item {index}: needs a unique id, base_model_id and name")
            continue
        try:
            for attachment in row["adapters"]:
                AdapterAttachment.model_validate(attachment)
            if row.get("preset") is not None:
                VirtualPreset.model_validate(row["preset"])
        except ValidationError as exc:
            wrong.append(f"virtual model {row['id']}: {_first(exc)}")
            continue
        virtual[row["id"]] = row

    benchmarks = _load_json(entries, _BENCHMARKS, list)
    for index, row in enumerate(benchmarks):
        good = (
            isinstance(row, dict)
            and _text(row.get("model_id"))
            and isinstance(row.get("ts"), (int, float))
            and _optional_int(row.get("ctx_size"))
            and _optional_int(row.get("max_tokens"))
            and isinstance(row.get("report_json"), str)
        )
        if good:
            try:
                good = isinstance(json.loads(row["report_json"]), dict)
            except (ValueError, RecursionError):
                good = False
        if not good:
            wrong.append(f"{_BENCHMARKS} item {index} is not a benchmark report")

    if wrong:
        more = f" (and {len(wrong) - _MAX_REPORTED} more)" if len(wrong) > _MAX_REPORTED else ""
        raise BackupError(
            "the backup holds values this version refuses: "
            + "; ".join(wrong[:_MAX_REPORTED])
            + more
        )
    return Backup(
        manifest,
        config,
        settings,
        virtual,
        benchmarks,
        notes=notes,
        rules=rules,
        skipped=_read_skipped(manifest),
        custom_engines=_read_engines(manifest),
    )


def _read_notes(rows: Any, wrong: list[str]) -> dict[str, dict[str, Any]] | None:
    if rows is None:
        return None
    if not isinstance(rows, list):
        wrong.append("model_notes is not a list")
        return None
    notes: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows):
        model_id = str(row.get("model_id") or "") if isinstance(row, dict) else ""
        if not _text(model_id) or not isinstance(row.get("tags"), list) or model_id in notes:
            wrong.append(f"note {index}: needs a unique model_id, tags and a note")
            continue
        try:
            notes[model_id] = {
                "tags": list(clean_tags(row["tags"])),
                "note": clean_note(row.get("note", "")),
            }
        except BadRequestError as exc:
            wrong.append(f"note of {model_id}: {exc.message}")
    return notes


def _read_rules(rows: Any, wrong: list[str]) -> list[dict[str, Any]] | None:
    if rows is None:
        return None
    if not isinstance(rows, list) or len(rows) > _MAX_RULES:
        wrong.append("engine_rules is not a list of rules")
        return None
    rules: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        rule = _rule(row)
        if rule is None or any(rule["id"] == other["id"] for other in rules):
            wrong.append(f"engine rule {index}: needs a unique id and an engine_tag")
            continue
        rules.append(rule)
    return rules


def _read_skipped(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    """What the file says it left out. Format 1 wrote sentences; the rows count."""
    found: list[dict[str, Any]] = []
    listed = manifest.get("skipped")
    if isinstance(listed, list):
        for item in listed:
            if isinstance(item, dict) and _text(item.get("kind")) and _text(item.get("id")):
                fields = item.get("fields")
                names = [str(f) for f in fields] if isinstance(fields, list) else []
                found.append(_skip(item["kind"], item["id"], names))
        return found
    for text in manifest.get("skipped_invalid") or []:
        for prefix, kind in (("settings of ", "settings"), ("virtual model ", "virtual_model")):
            if isinstance(text, str) and text.startswith(prefix):
                found.append(_skip(kind, text[len(prefix) :]))
    return found


def _read_engines(manifest: Mapping[str, Any]) -> list[dict[str, str]]:
    listed = manifest.get("custom_engines")
    if not isinstance(listed, list):
        return []
    return [
        {"tag": item["tag"], "name": str(item.get("name") or "")}
        for item in listed[:_MAX_ENGINES_LISTED]
        if isinstance(item, dict) and _text(item.get("tag"))
    ]


def _first(exc: ValidationError) -> str:
    error = exc.errors()[0]
    where = ".".join(str(part) for part in error.get("loc", ()))
    return f"{where}: {error.get('msg')}"


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


def _config_changes(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[dict[str, Any]]:
    sections = section_paths()
    secret = {f"{section}.{key}" for section, key in SECRET_CONFIG_PATHS}
    changes: list[dict[str, Any]] = []

    def walk(old: Mapping[str, Any], new: Mapping[str, Any], prefix: str) -> None:
        for key, value in new.items():
            dotted = f"{prefix}{key}"
            previous = old.get(key)
            if value == previous or dotted in secret:
                continue
            if dotted in sections and isinstance(previous, Mapping):
                walk(previous, value, f"{dotted}.")
            else:
                changes.append({"key": dotted, "from": previous, "to": value})

    walk(before, after, "")
    return changes


def _is_redacted(value: Any) -> bool:
    return REDACTED in json.dumps(value, default=str)


def _unredacted(
    values: Mapping[str, Any],
    current: Mapping[str, Any] | None,
    label: str,
    warnings: list[str],
) -> dict[str, Any]:
    """``values`` with each field that had a secret blanked out taken from this install.

    Writing the placeholder back would replace a working value with it. A field
    this install does not have is left unset.
    """
    out = dict(values)
    for name, value in values.items():
        if not _is_redacted(value):
            continue
        if current is not None and name in current:
            out[name] = current[name]
        else:
            del out[name]
            warnings.append(f"{label}: {name} held a secret, which is not in the backup; unset")
    return out


def _restorable(backup: Backup, db: Any, warnings: list[str]) -> Backup:
    """The backup as it would be written here: redacted and unreadable values resolved."""
    have = db.all_model_settings()
    settings = {
        model_id: _unredacted(values, have.get(model_id), f"settings of {model_id}", warnings)
        for model_id, values in backup.settings.items()
    }
    # A value here that this build cannot read, and the file says nothing about,
    # stays: overwriting the row must not be how it gets lost.
    for model_id, values in settings.items():
        current = have.get(model_id)
        if isinstance(current, dict):
            for name in _readable(ModelSettings, current)[1]:
                if name in current:
                    values.setdefault(name, current[name])
    stored = {row["id"]: row for row in _virtual_rows(db)}
    lost = {s["id"]: s["fields"] for s in backup.skipped if s["kind"] == "virtual_model"}
    virtual = {}
    for model_id, row in backup.virtual.items():
        current = stored.get(model_id)
        preset = row.get("preset")
        if preset is not None:
            preset = _unredacted(
                preset, (current or {}).get("preset"), f"virtual model {model_id}", warnings
            )
        row = {**row, "preset": preset}
        for part in lost.get(model_id, []):
            if current is not None and part in ("adapters", "preset"):
                row[part] = current[part]
        virtual[model_id] = row
    notes = backup.notes
    if notes is not None:
        mine = _note_rows(db)
        notes = {
            model_id: _unredacted(note, mine.get(model_id), f"note of {model_id}", warnings)
            for model_id, note in notes.items()
        }
        notes = {
            k: {"tags": v.get("tags", []), "note": v.get("note", "")} for k, v in notes.items()
        }
    return dataclasses.replace(backup, settings=settings, virtual=virtual, notes=notes)


def _protected(backup: Backup, db: Any, kind: str) -> set[str]:
    """Rows a ``replace`` must not remove: the file could not carry them, or this
    build cannot read them, so the pre-restore backup would not have them either."""
    found = {item["id"] for item in backup.skipped if item["kind"] == kind}
    if kind == "settings":
        for model_id, values in db.all_model_settings().items():
            if not isinstance(values, dict) or (values and not _readable(ModelSettings, values)[0]):
                found.add(model_id)
    return found


def _skipped_warnings(backup: Backup, db: Any, warnings: list[str]) -> None:
    here = {
        "settings": set(db.all_model_settings()),
        "virtual_model": {row["id"] for row in _virtual_rows(db)},
    }
    for item in backup.skipped:
        if item["kind"] not in here:
            continue
        what = _skip_text(item)
        kept = item["id"] in here[item["kind"]]
        warnings.append(
            f"{what}: could not be read when the backup was made, so the file does not have it"
            + ("; what is here is kept" if kept else "")
        )


def _rule_shapes(rules: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    # The first matching rule wins, so in ``replace`` the place in the list counts.
    return {
        rule["id"]: (
            index if mode == "replace" else 0,
            rule["engine_tag"],
            rule["architecture"],
            rule["model"],
            rule["note"],
        )
        for index, rule in enumerate(rules)
    }


def _merged_rules(plan: Plan, current: list[dict[str, Any]]) -> list[dict[str, Any]]:
    wanted = plan.backup.rules or []
    if plan.mode == "replace":
        return wanted
    incoming = {rule["id"]: rule for rule in wanted}
    have = {rule["id"] for rule in current}
    return [incoming.get(rule["id"], rule) for rule in current] + [
        rule for rule in wanted if rule["id"] not in have
    ]


def _engine_warnings(
    backup: Backup, config: Config, rules: dict[str, Any], warnings: list[str]
) -> None:
    listed = {engine["tag"] for engine in backup.custom_engines}
    for engine in backup.custom_engines:
        if not (config.engines_dir / engine["tag"]).is_dir():
            warnings.append(
                f"custom engine {engine['tag']} ({engine['name'] or 'no name'}) is not installed "
                "here and is not in the backup; add it again"
            )
    touched = set(rules["added"]) | set(rules["changed"])
    for rule in backup.rules or []:
        tag = rule["engine_tag"]
        new_here = rule["id"] in touched and tag not in listed
        if new_here and not (config.engines_dir / tag).is_dir():
            warnings.append(f"an engine rule names {tag}, which is not installed here")
    if touched or rules["removed"]:
        warnings.append("engine rules change which build a model uses from its next load")


def _config_warnings(changes: list[dict[str, Any]], warnings: list[str]) -> None:
    """Changes worth a second look before saying yes."""
    for change in changes:
        key, value = change["key"], change["to"]
        if key in (
            "models.dir",
            "models.extra_dirs",
            "server.tls.cert_file",
            "server.tls.key_file",
        ):
            for path in value if isinstance(value, list) else [value]:
                if path and not Path(path).exists():
                    note = "; the server will not start with it" if "tls" in key else ""
                    warnings.append(f"{key}: {path} does not exist on this machine{note}")
        elif key in ("engine.repo", "update.repo"):
            warnings.append(f"{key} changes where programs are downloaded from: {value}")
        elif key == "engine.pinned_tag":
            warnings.append(
                "engine.pinned_tag changes the setting only: install and activate that build "
                "to run it"
            )


def _plan_config(
    backup: Backup,
    config: Config,
    *,
    accounts: Any,
    local_admin: bool,
    warnings: list[str],
) -> tuple[list[dict[str, Any]], Config | None, list[str]]:
    incoming = drop_empty_entries(backup.config)
    incoming.pop("data_dir", None)
    version = incoming.pop("schema", CONFIG_SCHEMA_VERSION)
    if not isinstance(version, int) or version > CONFIG_SCHEMA_VERSION:
        raise BackupError(
            "this backup's config.yaml is from a newer StudioForge; update this install first",
            code="backup_too_new",
        )
    for section in EXCLUDED_SECTIONS:
        if incoming.pop(section, None) is not None:
            warnings.append(f"the {section} section is not restored")
    for section, key in SECRET_CONFIG_PATHS:
        if isinstance(incoming.get(section), dict) and key in incoming[section]:
            del incoming[section][key]
            warnings.append(f"{section}.{key} is in the file but secrets are never restored")
    for section, values in list(incoming.items()):
        if isinstance(values, dict):
            for key in [k for k, v in values.items() if _is_redacted(v)]:
                del values[key]
                warnings.append(f"{section}.{key} held a secret; this install's value is kept")
    for dotted in unknown_keys(incoming):
        warnings.append(f"{dotted} is not a setting this version reads; skipped")
        cursor: Any = incoming
        *parents, leaf = dotted.split(".")
        for part in parents:
            cursor = cursor.get(part) if isinstance(cursor, dict) else None
        if isinstance(cursor, dict):
            cursor.pop(leaf, None)

    before = saved_dump(config)
    try:
        updated = apply_overrides(config, incoming, accounts=accounts, local_admin=local_admin)
    except StudioForgeError as exc:
        raise BackupError(
            f"the backup's settings cannot be applied here: {exc.message}",
            code=exc.code or "invalid_backup",
            status_code=exc.status_code,
        ) from exc
    except ValidationError as exc:  # pragma: no cover - apply_overrides wraps these
        raise BackupError(explain_validation_error(exc)) from exc
    after = updated.to_yaml_dict()
    changes = _config_changes(before, after)
    if not changes:
        return [], None, []
    _config_warnings(changes, warnings)
    return changes, updated, restart_required_for(before, after)


def _diff_rows(
    current: Mapping[str, Any],
    incoming: Mapping[str, Any],
    mode: str,
    protected: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any]:
    added = sorted(k for k in incoming if k not in current)
    changed = sorted(k for k in incoming if k in current and incoming[k] != current[k])
    only_here = sorted(k for k in current if k not in incoming)
    return {
        "added": added,
        "changed": changed,
        "removed": [k for k in only_here if k not in protected] if mode == "replace" else [],
        "kept": [k for k in only_here if mode != "replace" or k in protected],
        "unchanged": len(incoming) - len(added) - len(changed),
    }


def _normalised_settings(values: Mapping[str, Any]) -> dict[str, Any]:
    try:
        return ModelSettings.model_validate(values).model_dump(mode="json")
    except ValidationError:
        return dict(values)


def _virtual_shape(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (row["base_model_id"], row["name"], row.get("adapters"), row.get("preset") or None)


def _new_benchmarks(backup: Backup, db: Any) -> list[dict[str, Any]]:
    seen = {(row["model_id"], row["ts"]) for row in _benchmark_rows(db)}
    fresh = []
    for row in backup.benchmarks:
        identity = (row["model_id"], row["ts"])
        if identity not in seen:
            seen.add(identity)
            fresh.append(row)
    return fresh


def _model_warnings(backup: Backup, registry: Any, touched: list[str], warnings: list[str]) -> None:
    for model_id, row in backup.virtual.items():
        existing = registry.get(model_id)
        if existing is not None and not existing.is_virtual:
            raise BackupError(
                f"the backup's virtual model {model_id!r} has the id of a real model here; "
                "nothing was restored"
            )
        if registry.get(row["base_model_id"]) is None:
            warnings.append(
                f"virtual model {model_id}: its base {row['base_model_id']} is not in this "
                "library; it appears once the base does"
            )
    for model_id in touched:
        values = backup.settings[model_id]
        if registry.get(model_id) is None and model_id not in backup.virtual:
            warnings.append(f"settings of {model_id}: no such model here yet; kept for when it is")
        if values.get("pinned"):
            warnings.append(f"settings of {model_id}: pinned, so a running server loads it")
        for field in ("chat_template_file", "mtp_draft_file"):
            path = values.get(field)
            if path and not Path(path).is_file():
                warnings.append(f"settings of {model_id}: {field} {path} does not exist here")


def plan_restore(
    backup: Backup,
    config: Config,
    db: Any,
    *,
    mode: str = "merge",
    registry: Any = None,
    loaded: tuple[str, ...] = (),
    accounts: Any = None,
    local_admin: bool = False,
) -> Plan:
    """Compare a validated backup with this install. Writes nothing.

    ``merge`` adds and overwrites what the backup holds and keeps the rest;
    ``replace`` also removes settings rows and virtual models the backup does not
    have. Benchmarks are only ever added.
    """
    if mode not in MODES:
        raise BackupError(f"mode must be merge or replace, not {mode!r}", param="mode")
    warnings: list[str] = []
    config_changes, updated, needs_restart = _plan_config(
        backup, config, accounts=accounts, local_admin=local_admin, warnings=warnings
    )
    backup = _restorable(backup, db, warnings)
    _skipped_warnings(backup, db, warnings)

    current_settings = {k: _normalised_settings(v) for k, v in db.all_model_settings().items()}
    settings_diff = _diff_rows(
        current_settings,
        {k: _normalised_settings(v) for k, v in backup.settings.items()},
        mode,
        _protected(backup, db, "settings"),
    )
    settings_diff["fields"] = {
        model_id: sorted(
            name
            for name, value in _normalised_settings(backup.settings[model_id]).items()
            if current_settings[model_id].get(name) != value
        )
        for model_id in settings_diff["changed"]
    }
    virtual_diff = _diff_rows(
        {row["id"]: _virtual_shape(row) for row in _virtual_rows(db)},
        {k: _virtual_shape(v) for k, v in backup.virtual.items()},
        mode,
        _protected(backup, db, "virtual_model"),
    )
    # A format 1 file says nothing about notes or rules: they stay as they are.
    notes_diff = (
        _diff_rows(_note_rows(db), backup.notes, mode)
        if backup.notes is not None
        else _diff_rows({}, {}, mode)
    )
    current_rules = _engine_rules(config)
    rules_diff = _diff_rows({}, {}, mode)
    if backup.rules is not None and current_rules is None:
        warnings.append(f"engines/{RULES_FILE} cannot be read here; the engine rules are left")
        backup = dataclasses.replace(backup, rules=None)
    elif backup.rules is not None:
        rules_diff = _diff_rows(
            _rule_shapes(current_rules or [], mode), _rule_shapes(backup.rules, mode), mode
        )
    touched = settings_diff["added"] + settings_diff["changed"]
    if registry is not None:
        _model_warnings(backup, registry, touched, warnings)
    affected = {*touched, *settings_diff["removed"], *virtual_diff["changed"]}
    affected |= set(virtual_diff["removed"])
    _engine_warnings(backup, config, rules_diff, warnings)
    return Plan(
        mode=mode,
        backup=backup,
        changes={
            "config": config_changes,
            "model_settings": settings_diff,
            "virtual_models": virtual_diff,
            "model_notes": notes_diff,
            "engine_rules": rules_diff,
            "benchmarks": {"added": len(_new_benchmarks(backup, db))},
        },
        warnings=warnings,
        needs_restart=needs_restart,
        needs_reload=sorted(affected & set(loaded)),
        updated=updated,
        accounts=accounts,
        local_admin=local_admin,
    )


# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------


def auto_backup(config: Config, db: Any) -> Path:
    """Write the current state to ``<data dir>/backups`` and keep the newest few."""
    folder = config.data_dir / "backups"
    folder.mkdir(parents=True, exist_ok=True)
    stem = backup_name(_AUTO_PREFIX).removesuffix(".zip")
    target = folder / f"{stem}.zip"
    serial = 1
    while target.exists():
        serial += 1
        target = folder / f"{stem}-{serial}.zip"
    write_private(target, create_backup(config, db))
    older = sorted(folder.glob(f"{_AUTO_PREFIX}*.zip"), key=lambda p: p.stat().st_mtime_ns)
    for old in older[:-AUTO_BACKUPS_KEPT]:
        if old != target:
            with contextlib.suppress(OSError):
                old.unlink()
    return target


def _write_rows(conn: Any, plan: Plan, fresh: list[dict[str, Any]]) -> None:
    now = time.time()
    backup, changes = plan.backup, plan.changes
    settings, virtual = changes["model_settings"], changes["virtual_models"]
    for model_id in settings["removed"]:
        conn.execute("DELETE FROM model_settings WHERE model_id = ?", (model_id,))
    for model_id in settings["added"] + settings["changed"]:
        conn.execute(
            "INSERT INTO model_settings (model_id, settings_json, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT (model_id) DO UPDATE SET settings_json = excluded.settings_json, "
            "updated_at = excluded.updated_at",
            (model_id, json.dumps(backup.settings[model_id]), now),
        )
    for model_id in virtual["removed"]:
        conn.execute("DELETE FROM virtual_models WHERE id = ?", (model_id,))
    for model_id in virtual["added"] + virtual["changed"]:
        row = backup.virtual[model_id]
        adapters, preset = row["adapters"], row.get("preset")
        # The two stored shapes of Database.save_virtual_model.
        payload: Any = {"adapters": adapters, "preset": preset} if preset else adapters
        created = row.get("created_at")
        conn.execute(
            "INSERT INTO virtual_models (id, base_model_id, name, adapters_json, created_at) "
            "VALUES (?, ?, ?, ?, ?) ON CONFLICT (id) DO UPDATE SET "
            "base_model_id = excluded.base_model_id, name = excluded.name, "
            "adapters_json = excluded.adapters_json",
            (
                model_id,
                row["base_model_id"],
                row["name"],
                json.dumps(payload),
                created if isinstance(created, (int, float)) else now,
            ),
        )
    notes = changes["model_notes"]
    for model_id in notes["removed"]:
        conn.execute("DELETE FROM model_notes WHERE model_id = ?", (model_id,))
    for model_id in notes["added"] + notes["changed"]:
        note = (backup.notes or {})[model_id]
        conn.execute(
            "INSERT INTO model_notes (model_id, tags_json, note, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT (model_id) DO UPDATE SET tags_json = excluded.tags_json, "
            "note = excluded.note, updated_at = excluded.updated_at",
            (model_id, json.dumps(note["tags"]), note["note"], now),
        )
    conn.executemany(
        "INSERT INTO benchmarks (model_id, ts, ctx_size, max_tokens, report_json) "
        "VALUES (?, ?, ?, ?, ?)",
        [
            (r["model_id"], r["ts"], r.get("ctx_size"), r.get("max_tokens"), r["report_json"])
            for r in fresh
        ],
    )


def _write_rules(path: Path, rules: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".restore.tmp")
    temporary.write_text(json.dumps({"schema": 1, "rules": rules}, indent=2), encoding="utf-8")
    temporary.replace(path)


def _put_back(path: Path, previous: bytes | None) -> None:
    with contextlib.suppress(OSError):
        if previous is None:
            path.unlink(missing_ok=True)
        else:
            write_private(path, previous)


def apply_restore(
    plan: Plan, config: Config, db: Any, *, pre_restore: Path | None = None
) -> dict[str, Any]:
    """Apply a plan. All of it, or none of it.

    The configuration is rebuilt from what is there *now*: a settings change made
    after the plan must not be written back to its old value. ``pre_restore`` is
    an :func:`auto_backup` the caller already made; a server makes it off the
    event loop and then calls this on the loop, so no settings request can slip in
    between the rebuild and the write. The caller then refreshes what it holds in
    memory (``config.apply_live`` with ``plan.updated``, and a registry scan).
    Returns the dry-run payload plus ``applied`` and ``auto_backup``.
    """
    changes, updated, needs_restart = _plan_config(
        plan.backup, config, accounts=plan.accounts, local_admin=plan.local_admin, warnings=[]
    )
    plan.changes["config"], plan.updated, plan.needs_restart = changes, updated, needs_restart
    result = plan.to_dict()
    if plan.empty:
        return {**result, "applied": False, "auto_backup": None}
    saved = pre_restore or auto_backup(config, db)
    path = config.config_path
    rules_path = config.engines_dir / RULES_FILE
    previous = path.read_bytes() if path.is_file() else None
    rules_before = rules_path.read_bytes() if rules_path.is_file() else None
    fresh = _new_benchmarks(plan.backup, db)
    rules = plan.changes["engine_rules"]
    written: list[tuple[Path, bytes | None]] = []
    try:
        with db.transaction() as conn:
            _write_rows(conn, plan, fresh)
            # Inside the transaction: a file that cannot be written rolls the rows back.
            if rules["added"] or rules["changed"] or rules["removed"]:
                _write_rules(rules_path, _merged_rules(plan, _engine_rules(config) or []))
                written.append((rules_path, rules_before))
            if plan.updated is not None:
                plan.updated.save(path)
                written.append((path, previous))
    except BaseException:
        for target, before in written:  # the commit failed after a file changed
            _put_back(target, before)
        raise
    log.info(
        "settings restored from a backup",
        mode=plan.mode,
        config_keys=[c["key"] for c in plan.changes["config"]],
        models=len(plan.changes["model_settings"]["added"])
        + len(plan.changes["model_settings"]["changed"]),
        auto_backup=saved.name,
    )
    return {**result, "applied": True, "auto_backup": str(saved)}


def plan_to_text(result: Mapping[str, Any]) -> str:
    """The dry run as lines for a terminal or a panel."""
    manifest, changes = result["manifest"], result["changes"]
    lines = [
        f"Backup of StudioForge {manifest.get('app_version')} made {manifest.get('created_at')}"
        f" ({result['mode']})"
    ]
    if result["nothing_to_change"]:
        lines.append("Nothing to change: this install already matches.")
    for change in changes["config"]:
        lines.append(
            f"  setting {change['key']}: {json.dumps(change['from'], default=str)} -> "
            f"{json.dumps(change['to'], default=str)}"
        )
    for part, noun in (
        ("model_settings", "settings of"),
        ("virtual_models", "virtual model"),
        ("model_notes", "tags and note of"),
        ("engine_rules", "engine rule"),
    ):
        diff = changes[part]
        for kind in ("added", "changed", "removed"):
            for model_id in diff[kind]:
                detail = diff.get("fields", {}).get(model_id) if kind == "changed" else None
                suffix = f" ({', '.join(detail)})" if detail else ""
                lines.append(f"  {kind}: {noun} {model_id}{suffix}")
        if diff["kept"]:
            lines.append(f"  kept (not in the backup): {len(diff['kept'])} {part}")
    if changes["benchmarks"]["added"]:
        lines.append(f"  added: {changes['benchmarks']['added']} benchmark report(s)")
    for warning in result["warnings"]:
        lines.append(f"Note: {warning}")
    if result["needs_restart"]:
        lines.append("Needs a server restart: " + ", ".join(result["needs_restart"]))
    if result["needs_reload"]:
        lines.append("Reload to apply to: " + ", ".join(result["needs_reload"]))
    return "\n".join(lines)
