"""The audit log: an append-only JSONL record of every admin mutation.

``<data_dir>/logs/audit.jsonl``, one JSON object per line::

    {"ts": "2026-10-18T09:30:00.123Z", "actor": "key:3f9a...", "action": "config.set",
     "target": "models.default_ctx", "result": "ok", "surface": "api", "peer": "192.168.1.20"}

* ``actor``     -- who: ``key:<id>``, ``owner:<username>``, ``legacy``, ``pin``,
  ``local`` (no credential, this machine) or ``anonymous``.
* ``action``    -- what, as ``<area>.<verb>`` (``mcp.delete_model``, ``api.DELETE /api/models/x``).
* ``target``    -- the thing acted on; never a secret value (a config change lists
  the *keys* touched, and a secret key's value is not recorded at all).
* ``result``    -- ``ok``, ``denied`` or ``error``.

Append-only by construction: the file is only ever opened in append mode, a line
is written and flushed in one call, and rotation renames the whole file (to
``audit.<stamp>.jsonl``) rather than editing it. A stdlib-only leaf, because the
watchdog -- a separate process -- writes to the same file for the destructive
tools it carries; both open the file per line, so neither pins it against the
other's rotation.

An audit failure must never take the server down or block a request, so
:meth:`AuditLog.record` swallows I/O errors (and says so once on the logger).

Refusals are the one kind of line a caller with no credential can produce at
will, and rotation keeps a fixed number of files, so an unthrottled refusal is a
way to push the interesting lines out. Each address may therefore write
:data:`DENIED_BURST` refusals at once and one more every
:data:`DENIED_REFILL_S` seconds; the ones in between are counted and reported as
``suppressed`` on that address's next line (D101).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from studioforge.authkeys import mask_tokens
from studioforge.credential_guard import client_key
from studioforge.logfiles import MB, backups_of, rotate_if_large
from studioforge.secure_files import restrict_to_owner

__all__ = [
    "AuditFilter",
    "AuditLog",
    "audit_path",
    "parse_when",
    "redact_update_keys",
]

_log = logging.getLogger("studioforge.audit")

AUDIT_FILE = "audit.jsonl"

#: Refusals one address may write in a burst, and the pause that earns it one more.
DENIED_BURST = 30
DENIED_REFILL_S = 10.0
#: Addresses the refusal throttle remembers; the least recently seen go first.
_DENIED_MAX_TRACKED = 1024

#: Ceiling on the free-text fields. ``action`` holds a request path and ``actor``
#: a typed username, both of which a caller chooses the length of.
_MAX_FIELD = 300


def audit_path(logs_dir: Path) -> Path:
    return Path(logs_dir) / AUDIT_FILE


def redact_update_keys(updates: dict[str, Any]) -> str:
    """``"models.default_ctx, server.api_key"`` -- the keys a config change touched, no values."""
    return ", ".join(sorted(str(k) for k in updates))


def parse_when(value: str | None, *, now: datetime | None = None) -> str | None:
    """``since``/``until`` as the timestamp the file uses, or ``None`` for no bound.

    Accepts an age (``30m``, ``24h``, ``7d``, ``2w``: that long ago) or an ISO date or
    date-time; one without a zone is UTC, like the file. Raises ``ValueError``.
    """
    text = (value or "").strip()
    if not text:
        return None
    units = {"m": 60, "h": 3600, "d": 86400, "w": 604800}
    moment = now or datetime.now(UTC)
    try:
        if text[-1].lower() in units and text[:-1].replace(".", "", 1).isdigit():
            when = moment - timedelta(seconds=float(text[:-1]) * units[text[-1].lower()])
        else:
            when = datetime.fromisoformat(text)
            when = when.replace(tzinfo=UTC) if when.tzinfo is None else when.astimezone(UTC)
    except (ValueError, OverflowError) as exc:
        raise ValueError(
            f"{text!r} is not a time: use an age such as 30m, 24h or 7d, or an ISO date such "
            "as 2026-12-01 or 2026-12-01T09:30"
        ) from exc
    return when.strftime("%Y-%m-%dT%H:%M:%S.") + f"{when.microsecond // 1000:03d}Z"


@dataclass(frozen=True)
class AuditFilter:
    """Which entries to read back. Every field that is set must match.

    ``result``, ``surface`` and ``peer`` compare whole (case-insensitively);
    ``actor``, ``action`` and ``text`` are substrings, ``text`` over the whole entry.
    ``since`` and ``until`` are what :func:`parse_when` returns.
    """

    actor: str | None = None
    action: str | None = None
    result: str | None = None
    surface: str | None = None
    peer: str | None = None
    text: str | None = None
    since: str | None = None
    until: str | None = None

    def matches(self, entry: dict[str, Any]) -> bool:
        stamp = str(entry.get("ts", ""))
        if self.since and stamp < self.since:
            return False
        if self.until and stamp > self.until:
            return False
        for name in ("result", "surface", "peer"):
            wanted = getattr(self, name)
            if wanted and str(entry.get(name, "")).lower() != wanted.strip().lower():
                return False
        for name in ("actor", "action"):
            wanted = getattr(self, name)
            if wanted and wanted.strip().lower() not in str(entry.get(name, "")).lower():
                return False
        if self.text:
            haystack = " ".join(str(v) for v in entry.values()).lower()
            return self.text.strip().lower() in haystack
        return True


class AuditLog:
    """Append one JSON line per event. Thread-safe; safe to share between processes."""

    def __init__(
        self, logs_dir: Path, *, max_mb: int = 10, backups: int = 5, check_every: int = 50
    ) -> None:
        self.path = audit_path(logs_dir)
        self._max_bytes = max(0, int(max_mb)) * MB
        self._backups = max(1, int(backups))
        self._check_every = max(1, check_every)
        self._lock = threading.Lock()
        self._since_check = 0
        self._warned = False
        #: ``address -> [tokens, last refill, refusals not written]``
        self._denied: OrderedDict[str, list[float]] = OrderedDict()

    def _admit_denied(self, peer: str) -> int | None:
        """Refusals suppressed since this address's last line, or ``None``: do not write.

        Addresses are grouped as the lockout groups them (``client_key``), or one machine
        with an IPv6 network of its own would have 2**64 budgets. Called with
        ``self._lock`` held.
        """
        peer = client_key(peer) or peer
        now = time.monotonic()
        bucket = self._denied.pop(peer, None) or [float(DENIED_BURST), now, 0.0]
        bucket[0] = min(float(DENIED_BURST), bucket[0] + (now - bucket[1]) / DENIED_REFILL_S)
        bucket[1] = now
        self._denied[peer] = bucket  # most recently seen last
        while len(self._denied) > _DENIED_MAX_TRACKED:
            self._denied.popitem(last=False)
        if bucket[0] < 1.0:
            bucket[2] += 1
            return None
        bucket[0] -= 1.0
        suppressed, bucket[2] = int(bucket[2]), 0.0
        return suppressed

    def record(
        self,
        *,
        actor: str,
        action: str,
        target: str = "",
        result: str = "ok",
        surface: str = "api",
        peer: str | None = None,
        detail: str | None = None,
    ) -> None:
        # Before anything is cut to length: half a key is no longer recognised as one.
        actor, action, target = mask_tokens(actor), mask_tokens(action), mask_tokens(target)
        detail = mask_tokens(detail) if detail else detail
        now = time.time()  # read once: two reads can straddle a second and step back
        entry: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(now))
            + f".{int((now % 1) * 1000):03d}Z",
            "actor": actor[:_MAX_FIELD],
            "action": action[:_MAX_FIELD],
            "target": target[:500],
            "result": result,
            "surface": surface,
        }
        if peer:
            entry["peer"] = peer
        if detail:
            entry["detail"] = detail[:500]
        try:
            with self._lock:
                if result == "denied" and peer:
                    suppressed = self._admit_denied(peer)
                    if suppressed is None:
                        return
                    if suppressed:
                        entry["suppressed"] = suppressed
                line = json.dumps(entry, separators=(",", ":"), ensure_ascii=True) + "\n"
                self.path.parent.mkdir(parents=True, exist_ok=True)
                fresh = not self.path.exists()
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line)
                    handle.flush()
                if fresh:
                    restrict_to_owner(self.path)
                self._since_check += 1
                if self._max_bytes and self._since_check >= self._check_every:
                    self._since_check = 0
                    rotate_if_large(
                        self.path, max_bytes=self._max_bytes, backup_count=self._backups
                    )
        except OSError as exc:
            if not self._warned:
                self._warned = True
                _log.warning("could not write the audit log %s: %s", self.path, exc)

    def _newest_first(self) -> list[Path]:
        """The live file, then the rotated ones from the newest back."""
        return [self.path, *reversed(backups_of(self.path))]

    def search(self, where: AuditFilter, n: int = 100) -> list[dict[str, Any]]:
        """The last ``n`` entries that match ``where``, oldest first, rotated files included."""
        wanted = max(1, n)
        found: list[dict[str, Any]] = []
        for path in self._newest_first():
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeDecodeError):
                continue
            for entry in _parse(reversed(lines)):
                if where.matches(entry):
                    found.append(entry)
                    if len(found) >= wanted:
                        return found[::-1]
        return found[::-1]

    def tail(self, n: int = 100) -> list[dict[str, Any]]:
        """The last ``n`` entries, oldest first, reaching into rotated files when needed.

        Unreadable lines are skipped. Reading across a rotation matters: the file is
        renamed away the moment it is large, so a tail of only the live file would
        read empty right after the entries that most deserve a look.
        """
        wanted = max(1, n)
        lines: list[str] = []
        for path in self._newest_first():
            try:
                lines = path.read_text(encoding="utf-8").splitlines() + lines
            except OSError:
                continue
            if len(lines) >= wanted:
                break
        return list(_parse(lines[-wanted:]))


def _parse(lines: Iterable[str]) -> Iterable[dict[str, Any]]:
    """The JSON objects in ``lines``; a torn or foreign line is skipped."""
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict):
            yield entry
