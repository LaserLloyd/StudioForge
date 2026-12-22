"""Back up and restore the settings a person would hate to lose (D102).

One zip: ``config.yaml``, every per-model settings row, the virtual models and
the saved benchmark reports, with a ``manifest.json`` naming the app version,
the database schema version and a sha256 for each entry.

**No secret goes in**: not ``server.api_key``, ``mcp.pin`` or ``hf.token``, and
not the API keys or accounts (their hashes stay in the database). A restore
keeps whatever the install has. GPU leases and tenants are runtime arrangements
and are left out too, as are model files.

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
from studioforge.core.support_bundle import secret_values
from studioforge.db import SCHEMA_VERSION
from studioforge.errors import StudioForgeError
from studioforge.logging import get_logger
from studioforge.secure_files import write_private
from studioforge.types import AdapterAttachment, ModelSettings, VirtualPreset

__all__ = [
    "MAX_ARCHIVE_BYTES",
    "Backup",
    "BackupError",
    "Plan",
    "apply_restore",
    "backup_name",
    "create_backup",
    "plan_restore",
    "plan_to_text",
    "read_backup",
]

log = get_logger(__name__)

FORMAT = "studioforge-settings-backup"
FORMAT_VERSION = 1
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


@dataclass
class Backup:
    """A backup that passed every check that needs no install to compare with."""

    manifest: dict[str, Any]
    config: dict[str, Any]
    #: model id -> the settings row, as stored.
    settings: dict[str, dict[str, Any]]
    virtual: dict[str, dict[str, Any]]
    benchmarks: list[dict[str, Any]]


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

    @property
    def empty(self) -> bool:
        return (
            self.updated is None
            and not any(
                self.changes[part][kind]
                for part in ("model_settings", "virtual_models")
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


def _valid_rows(db: Any, skipped: list[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The settings and virtual models a restore would accept.

    A stored row this version cannot read is already being ignored by the
    registry; putting it in the zip would make the whole backup unrestorable.
    """
    settings: dict[str, Any] = {}
    for model_id, values in sorted(db.all_model_settings().items()):
        try:
            ModelSettings.model_validate(values)
        except ValidationError:
            skipped.append(f"settings of {model_id}")
            continue
        settings[model_id] = values
    virtual: list[dict[str, Any]] = []
    for row in _virtual_rows(db):
        try:
            for attachment in row["adapters"] or []:
                AdapterAttachment.model_validate(attachment)
            if row["preset"] is not None:
                VirtualPreset.model_validate(row["preset"])
        except (ValidationError, TypeError):
            skipped.append(f"virtual model {row['id']}")
            continue
        virtual.append(row)
    return settings, virtual


def create_backup(config: Config, db: Any) -> bytes:
    """The zip, in memory."""
    skipped: list[str] = []
    settings, virtual = _valid_rows(db, skipped)
    if skipped:
        log.warning("left out of the backup: stored values this version refuses", rows=skipped)
    entries = {
        _CONFIG: yaml.safe_dump(_portable_config(config), sort_keys=False).encode("utf-8"),
        _SETTINGS: _json_bytes([{"model_id": k, "settings": v} for k, v in settings.items()]),
        _VIRTUAL: _json_bytes(virtual),
        _BENCHMARKS: _json_bytes(_benchmark_rows(db)),
    }
    # A secret pasted somewhere it does not belong (an expert flag, a system
    # prompt) is still a secret.
    for secret in secret_values(config):
        for name, payload in entries.items():
            entries[name] = payload.replace(secret.encode("utf-8"), REDACTED.encode())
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
        "skipped_invalid": skipped,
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
    return buffer.getvalue()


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
    for key, ours, what in (
        ("format_version", FORMAT_VERSION, "backup format"),
        ("schema_version", SCHEMA_VERSION, "database schema"),
    ):
        theirs = manifest.get(key)
        if not isinstance(theirs, int):
            raise BackupError(f"the manifest has no {key}")
        if theirs > ours:
            raise BackupError(
                f"this backup was made by a newer StudioForge ({what} {theirs}; this one "
                f"reads up to {ours}). Update this install first.",
                code="backup_too_new",
            )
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
    for index, row in enumerate(_load_json(entries, _SETTINGS, list)):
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
    return Backup(manifest, config, settings, virtual, benchmarks)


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
    """The backup as it would be written here: redacted fields resolved."""
    have = db.all_model_settings()
    settings = {
        model_id: _unredacted(values, have.get(model_id), f"settings of {model_id}", warnings)
        for model_id, values in backup.settings.items()
    }
    presets = {row["id"]: row.get("preset") for row in _virtual_rows(db)}
    virtual = {}
    for model_id, row in backup.virtual.items():
        preset = row.get("preset")
        if preset is not None:
            preset = _unredacted(
                preset, presets.get(model_id), f"virtual model {model_id}", warnings
            )
        virtual[model_id] = {**row, "preset": preset}
    return dataclasses.replace(backup, settings=settings, virtual=virtual)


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
    current: Mapping[str, Any], incoming: Mapping[str, Any], mode: str
) -> dict[str, Any]:
    added = sorted(k for k in incoming if k not in current)
    changed = sorted(k for k in incoming if k in current and incoming[k] != current[k])
    only_here = sorted(k for k in current if k not in incoming)
    return {
        "added": added,
        "changed": changed,
        "removed": only_here if mode == "replace" else [],
        "kept": [] if mode == "replace" else only_here,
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

    current_settings = {k: _normalised_settings(v) for k, v in db.all_model_settings().items()}
    settings_diff = _diff_rows(
        current_settings,
        {k: _normalised_settings(v) for k, v in backup.settings.items()},
        mode,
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
    )
    touched = settings_diff["added"] + settings_diff["changed"]
    if registry is not None:
        _model_warnings(backup, registry, touched, warnings)
    affected = {*touched, *settings_diff["removed"], *virtual_diff["changed"]}
    affected |= set(virtual_diff["removed"])
    return Plan(
        mode=mode,
        backup=backup,
        changes={
            "config": config_changes,
            "model_settings": settings_diff,
            "virtual_models": virtual_diff,
            "benchmarks": {"added": len(_new_benchmarks(backup, db))},
        },
        warnings=warnings,
        needs_restart=needs_restart,
        needs_reload=sorted(affected & set(loaded)),
        updated=updated,
    )


# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------


def _auto_backup(config: Config, db: Any) -> Path:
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
    conn.executemany(
        "INSERT INTO benchmarks (model_id, ts, ctx_size, max_tokens, report_json) "
        "VALUES (?, ?, ?, ?, ?)",
        [
            (r["model_id"], r["ts"], r.get("ctx_size"), r.get("max_tokens"), r["report_json"])
            for r in fresh
        ],
    )


def apply_restore(plan: Plan, config: Config, db: Any) -> dict[str, Any]:
    """Apply a plan made a moment ago. All of it, or none of it.

    The caller then refreshes what it holds in memory (``config.apply_live`` with
    ``plan.updated``, and a registry scan). Returns the dry-run payload plus
    ``applied`` and ``auto_backup``.
    """
    result = plan.to_dict()
    if plan.empty:
        return {**result, "applied": False, "auto_backup": None}
    saved = _auto_backup(config, db)
    path = config.config_path
    previous = path.read_bytes() if path.is_file() else None
    fresh = _new_benchmarks(plan.backup, db)
    written = False
    try:
        with db.transaction() as conn:
            _write_rows(conn, plan, fresh)
            if plan.updated is not None:
                # Inside the transaction: a config that cannot be written rolls
                # the rows back.
                plan.updated.save(path)
                written = True
    except BaseException:
        if written:  # the commit failed after the file changed: put it back
            with contextlib.suppress(OSError):
                if previous is None:
                    path.unlink(missing_ok=True)
                else:
                    write_private(path, previous)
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
    for part, noun in (("model_settings", "settings of"), ("virtual_models", "virtual model")):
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
