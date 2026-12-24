"""Things a person would want to hear about without looking (D104).

A **condition** is something that is true for a while: a model given up on, a library
drive that is gone, a disk running low, an API key about to lapse, an engine that
failed its check, a failed download, a failed settings backup, damaged model files.
Each episode of a condition is one row: raised once, updated in place while it lasts
(announced again only if it gets worse), and resolved once when it ends.

Facts come from what the server already holds -- the supervisor's table, the key
store, the download queue, stored verify results, a ``stat`` of each model folder.
Nothing here polls a GPU or asks an engine anything.

With ``notices.webhook_url`` set, each of those three moments is also POSTed there:
the address follows the rule for every URL this server is told to call
(:func:`studioforge.netguard.validate_tenant_url`), redirects are not followed, each
send has five seconds and three attempts, and it all happens on one background
task. A message carries names, never keys, prompts or completions.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from studioforge.core.diskspace import dir_available
from studioforge.core.key_notices import stage_of
from studioforge.core.model_files import FILE_MISMATCH, FILE_STRUCTURE_BAD, path_key
from studioforge.core.support_bundle import redact_text
from studioforge.logging import get_logger
from studioforge.netguard import TenantUrlError, validate_tenant_url

__all__ = ["Condition", "NoticeService", "NoticeStore"]

log = get_logger(__name__)

SEVERITIES: tuple[str, ...] = ("info", "warning", "error")
FIRST_CHECK_S = 30.0
TIMEOUT_S = 5.0
MAX_ATTEMPTS = 3
#: Wait before the second and third attempt.
RETRY_AFTER_S = (60.0, 600.0)
#: Most sends in one round, so a flood cannot keep the task busy for long.
SENDS_PER_ROUND = 20
KEEP_RESOLVED_S = 90 * 86400.0
_GIB = 1024**3
_URL_EXTRAS = re.compile(r"(https?://[^\s?#'\"]+)[?#][^\s'\"]*")
_URL_CREDENTIALS = re.compile(r"(https?://)[^/\s'\"@]+@")


@dataclass(frozen=True)
class Condition:
    """Something that is true right now. ``key`` names the episode."""

    key: str
    kind: str
    severity: str
    subject: str
    message: str
    action: str
    #: ``False`` when the person the webhook would reach is told by another route.
    webhook: bool = True


def _rank(severity: str) -> int:
    return SEVERITIES.index(severity) if severity in SEVERITIES else 0


def _view(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "kind": row["kind"],
        "severity": row["severity"],
        "subject": row["subject"],
        "message": row["message"],
        "action": row["action"],
        "raised_at": row["raised_at"],
        "resolved_at": row["resolved_at"],
        "active": row["resolved_at"] is None,
        "read": row["read_at"] is not None,
    }


class NoticeStore:
    """The ``notices`` table. Safe to use from any thread."""

    def __init__(self, db: Any, *, clock: Callable[[], float] = time.time) -> None:
        self.db = db
        self._clock = clock
        self._lock = threading.Lock()

    def _open(self, key: str) -> dict[str, Any] | None:
        rows = self.db.query("SELECT * FROM notices WHERE key = ? AND resolved_at IS NULL", (key,))
        return rows[0] if rows else None

    def is_open(self, key: str) -> bool:
        return self._open(key) is not None

    def raise_(self, condition: Condition) -> str | None:
        """Record that ``condition`` holds: ``"raised"``, ``"updated"`` (it got
        worse) or ``None`` when there is nothing new to announce."""
        now = self._clock()
        c = condition
        with self._lock:
            row = self._open(c.key)
            if row is None:
                self.db.execute_write(
                    "INSERT INTO notices (key, kind, severity, subject, message, action, "
                    "raised_at, updated_at, webhook, send_event) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        c.key,
                        c.kind,
                        c.severity,
                        c.subject,
                        c.message,
                        c.action,
                        now,
                        now,
                        int(c.webhook),
                        "raised" if c.webhook else None,
                    ),
                )
                return "raised"
            if _rank(c.severity) > _rank(row["severity"]):
                self.db.execute_write(
                    "UPDATE notices SET severity = ?, message = ?, action = ?, updated_at = ?, "
                    "read_at = NULL, webhook = ?, send_event = ?, send_attempts = 0, "
                    "send_after = 0 WHERE id = ?",
                    (
                        c.severity,
                        c.message,
                        c.action,
                        now,
                        int(c.webhook),
                        "updated" if c.webhook else None,
                        row["id"],
                    ),
                )
                return "updated"
            if (c.message, c.action) != (row["message"], row["action"]):
                self.db.execute_write(
                    "UPDATE notices SET message = ?, action = ? WHERE id = ?",
                    (c.message, c.action, row["id"]),
                )
            return None

    def resolve(self, key: str) -> bool:
        """End the open episode of ``key``. It becomes unread again, once."""
        now = self._clock()
        with self._lock:
            row = self._open(key)
            if row is None:
                return False
            self.db.execute_write(
                "UPDATE notices SET resolved_at = ?, updated_at = ?, read_at = NULL, "
                "send_event = ?, send_attempts = 0, send_after = 0 WHERE id = ?",
                (now, now, "resolved" if row["webhook"] else None, row["id"]),
            )
            return True

    def sync(self, kind: str, conditions: list[Condition]) -> None:
        """``conditions`` is everything of ``kind`` that holds now; the rest has ended."""
        for condition in conditions:
            self.raise_(condition)
        current = {condition.key for condition in conditions}
        for row in self.db.query(
            "SELECT key FROM notices WHERE kind = ? AND resolved_at IS NULL", (kind,)
        ):
            if row["key"] not in current:
                self.resolve(row["key"])

    def recent(
        self, *, unread: bool = False, active: bool = False, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Newest change first."""
        clauses = [
            *(["read_at IS NULL"] if unread else []),
            *(["resolved_at IS NULL"] if active else []),
        ]
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.db.query(
            f"SELECT * FROM notices{where} ORDER BY updated_at DESC, id DESC LIMIT ?",
            (max(1, min(int(limit), 500)),),
        )
        return [_view(row) for row in rows]

    def counts(self) -> dict[str, int]:
        row = self.db.query(
            "SELECT COALESCE(SUM(read_at IS NULL), 0) AS unread, "
            "COALESCE(SUM(resolved_at IS NULL), 0) AS active FROM notices"
        )[0]
        return {"unread": int(row["unread"]), "active": int(row["active"])}

    def mark_read(self, ids: list[int] | None = None) -> int:
        """Mark these notices (``None`` = all) as read; returns how many changed."""
        now = self._clock()
        if ids is None:
            return int(
                self.db.execute_write(
                    "UPDATE notices SET read_at = ? WHERE read_at IS NULL", (now,)
                )
            )
        changed = 0
        for notice_id in ids:
            changed += self.db.execute_write(
                "UPDATE notices SET read_at = ? WHERE id = ? AND read_at IS NULL",
                (now, int(notice_id)),
            )
        return changed

    def prune(self) -> None:
        self.db.execute_write(
            "DELETE FROM notices WHERE resolved_at IS NOT NULL AND resolved_at < ?",
            (self._clock() - KEEP_RESOLVED_S,),
        )

    # -- the webhook's side -------------------------------------------------

    def owed(self) -> list[dict[str, Any]]:
        return self.db.query(
            "SELECT * FROM notices WHERE send_event IS NOT NULL AND send_after <= ? "
            "ORDER BY updated_at, id LIMIT ?",
            (self._clock(), SENDS_PER_ROUND),
        )

    def claim(self, notice_id: int, attempts: int, wait_s: float) -> None:
        self.db.execute_write(
            "UPDATE notices SET send_attempts = ?, send_after = ? WHERE id = ?",
            (attempts, self._clock() + wait_s, notice_id),
        )

    def settle(self, notice_id: int, event: str) -> None:
        """Nothing more to send for ``event``; a newer event is left alone."""
        self.db.execute_write(
            "UPDATE notices SET send_event = NULL WHERE id = ? AND send_event = ?",
            (notice_id, event),
        )

    def forget_owed(self) -> None:
        """With no webhook set, nothing queues up to flood one that is set later."""
        self.db.execute_write("UPDATE notices SET send_event = NULL WHERE send_event IS NOT NULL")


def _iso(stamp: float | None) -> str | None:
    if stamp is None:
        return None
    return datetime.fromtimestamp(stamp, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class NoticeService:
    """Looks at the server every so often, and sends what the webhook is owed."""

    def __init__(
        self,
        state: Any,
        store: NoticeStore,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.state = state
        self.store = store
        self.transport = transport
        self._clock = clock
        self._task: asyncio.Task[None] | None = None
        #: Why the last send failed, for ``GET /api/notices``. Never holds the URL.
        self.webhook_error: str | None = None
        #: Model folders that have been reachable since this process started.
        self._seen_folders: set[Path] = set()

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop(), name="studioforge-notices")

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(BaseException):
                await task

    async def _loop(self) -> None:
        await asyncio.sleep(FIRST_CHECK_S)
        while True:
            try:
                await self.check()
                await self.deliver()
            except Exception as exc:  # noqa: BLE001 - the next round may do better
                log.warning("could not check for notices", error=str(exc))
            await asyncio.sleep(self.state.config.notices.check_interval_s)

    # -- hooks for things that happen rather than last ------------------------

    def report(self, condition: Condition) -> None:
        """Raise from the place that knows. Never raises: it must not break its caller."""
        if not self.state.config.notices.enabled:
            return
        try:
            self.store.raise_(condition)
        except Exception as exc:  # noqa: BLE001
            log.warning("could not record a notice", kind=condition.kind, error=str(exc))

    def clear(self, key: str) -> None:
        try:
            self.store.resolve(key)
        except Exception as exc:  # noqa: BLE001
            log.warning("could not resolve a notice", key=key, error=str(exc))

    def backup_result(self, error: BaseException | None) -> None:
        """A settings backup was made (``None``) or could not be."""
        if error is None:
            self.clear("backup")
            return
        self.report(
            Condition(
                "backup",
                "backup",
                "error",
                "settings backup",
                "The settings backup could not be made: "
                f"{self._reason(f'{type(error).__name__}: {error}')}",
                "Check that the data directory is writable and has room, then make a backup again.",
            )
        )

    # -- the checks -----------------------------------------------------------

    async def check(self) -> None:
        if not self.state.config.notices.enabled:
            return
        # The supervisor's table belongs to the event loop; the rest touches disks.
        sources: tuple[tuple[str, Callable[[], list[Condition]], bool], ...] = (
            ("model_gave_up", self._models_given_up, False),
            ("library_drive", self._library_drives, True),
            ("disk_space", self._disk_space, True),
            ("key_expiry", self._keys, True),
            ("engine_check", self._engines, True),
            ("download_failed", self._downloads, True),
            ("damaged_files", self._damaged_files, True),
        )
        for kind, source, blocking in sources:
            try:
                found = await asyncio.to_thread(source) if blocking else source()
                await asyncio.to_thread(self.store.sync, kind, found)
            except Exception as exc:  # noqa: BLE001 - leave that kind as it was
                log.warning("notice check failed", kind=kind, error=str(exc))
        await asyncio.to_thread(self.store.prune)

    def _reason(self, text: str | None) -> str:
        """The first line of an error, without URL queries, credentials or secrets."""
        head = str(text or "").partition(" Last output:")[0].strip()
        line = head.splitlines()[0] if head else "no reason was recorded"
        line = _URL_CREDENTIALS.sub(r"\1", _URL_EXTRAS.sub(r"\1", line))
        return redact_text(line, self.state.config)[:300]

    def _models_given_up(self) -> list[Condition]:
        return [
            Condition(
                f"model_gave_up:{info.model_id}",
                "model_gave_up",
                "error",
                info.model_id,
                f"{info.model_id} is down and is not being restarted: "
                f"{self._reason(info.last_error)}",
                "Read its log (Settings > Notices and logs), fix the cause, then load it again.",
            )
            for info in self.state.supervisor.list()
            if info.state == "failed"
        ]

    def _library_drives(self) -> list[Condition]:
        found = []
        for folder in self.state.config.model_dirs():
            path = Path(folder)
            if dir_available(path):
                self._seen_folders.add(path)
                continue
            if self._not_made_yet(path):
                continue
            found.append(
                Condition(
                    f"library_drive:{folder}",
                    "library_drive",
                    "error",
                    str(folder),
                    f"The model folder {folder} cannot be reached, so its models cannot be loaded.",
                    "Reconnect the drive, or correct models.dir / models.extra_dirs, then Rescan.",
                )
            )
        return found

    def _not_made_yet(self, folder: Path) -> bool:
        """A new install's own ``models.dir`` before the first download: nothing is wrong."""
        return (
            folder == Path(self.state.config.models.dir)
            and folder not in self._seen_folders
            and dir_available(folder.anchor)
            and not any(folder in Path(r.path).parents for r in self.state.registry.all())
        )

    def _disk_space(self) -> list[Condition]:
        config = self.state.config
        limit = config.notices.low_disk_gb * _GIB
        if limit <= 0:
            return []
        volumes: dict[int, tuple[Path, int]] = {}
        for folder in [*config.model_dirs(), config.data_dir]:
            try:
                volumes.setdefault(
                    Path(folder).stat().st_dev, (Path(folder), shutil.disk_usage(folder).free)
                )
            except OSError:
                continue  # a drive that is away has a notice of its own
        found = []
        for folder, free in volumes.values():
            key = f"disk_space:{folder}"
            # A little slack before "resolved", or a download at the edge flaps.
            if free >= limit * (1.1 if self.store.is_open(key) else 1.0):
                continue
            found.append(
                Condition(
                    key,
                    "disk_space",
                    "error" if free < limit / 4 else "warning",
                    str(folder),
                    f"The drive holding {folder} has {free / _GIB:.1f} GiB free, under the "
                    f"{config.notices.low_disk_gb:g} GiB you asked to be told about.",
                    "Delete models or downloads you no longer need (Models page: disk use).",
                )
            )
        return found

    def _keys(self) -> list[Condition]:
        now = self._clock()
        webhook = self.state.config.notices.webhook_url
        levels = {"expires_in_14_days": "info", "expires_in_3_days": "warning", "lapsed": "error"}
        found = []
        for record in self.state.accounts.list_keys():
            stage = stage_of(record, now)
            if stage is None:
                continue
            when = datetime.fromtimestamp(record.expires_at or now, UTC)
            verb = "lapsed" if stage == "lapsed" else "lapses"
            found.append(
                Condition(
                    f"key_expiry:{record.id}",
                    "key_expiry",
                    levels[stage],
                    record.name,
                    f"The API key '{record.name}' {verb} on {when:%Y-%m-%d %H:%M} UTC.",
                    f"Renew it (`studioforge keys renew {record.id}` or Settings > Accounts "
                    "and keys), or revoke it if nothing uses it.",
                    # The key's own notice_url already hears of this; not twice to one place.
                    webhook=not (record.notice_url and record.notice_url == webhook),
                )
            )
        return found

    def _engines(self) -> list[Condition]:
        manager = self.state.engine_manager
        active = manager.active()
        if active is None:
            return [
                Condition(
                    "engine_check:none",
                    "engine_check",
                    "error",
                    "llama.cpp engine",
                    "No llama.cpp engine is installed, so no model can be loaded.",
                    "Install one under Setup > llama.cpp engine.",
                )
            ]
        return [
            Condition(
                f"engine_check:{info.tag}",
                "engine_check",
                "error" if info.tag == active.tag else "warning",
                info.tag,
                f"Engine {info.tag} failed its check"
                + (" and it is the default build." if info.tag == active.tag else "."),
                "Make another build the default, or run its check again (Setup > engines).",
            )
            for info in manager.installed()
            if info.smoke_result == "failed"
        ]

    def _downloads(self) -> list[Condition]:
        groups: dict[str, dict[str, Any]] = {}
        for row in self.state.db.list_downloads(statuses=["failed"]):
            groups.setdefault(str(row.get("group_id") or row["id"]), row)
        return [
            Condition(
                f"download_failed:{group}",
                "download_failed",
                "warning",
                str(row["repo_id"]),
                f"The download of {row['filename']} from {row['repo_id']} failed: "
                f"{self._reason(row.get('error'))}",
                "Resume or cancel it on the Download page.",
            )
            for group, row in groups.items()
        ]

    def _damaged_files(self) -> list[Condition]:
        rows = self.state.db.query(
            "SELECT path_key, size_bytes, mtime FROM file_checks WHERE status IN (?, ?)",
            (FILE_MISMATCH, FILE_STRUCTURE_BAD),
        )
        if not rows:
            return []
        owners: dict[str, tuple[str, Path]] = {}
        for record in self.state.registry.all():
            if record.is_virtual:
                continue
            for path in record.all_files:
                owners.setdefault(path_key(path), (record.id, Path(path)))
        damaged: dict[str, list[str]] = {}
        for row in rows:
            owner = owners.get(str(row["path_key"]))
            if owner is None:
                continue
            with contextlib.suppress(OSError):
                stat = owner[1].stat()
                if (stat.st_size, stat.st_mtime) != (row["size_bytes"], row["mtime"]):
                    continue  # the file has changed since: that result is about another one
            damaged.setdefault(owner[0], []).append(owner[1].name)
        return [
            Condition(
                f"damaged_files:{model_id}",
                "damaged_files",
                "error",
                model_id,
                f"Verification found damage in {model_id}: {', '.join(sorted(names))}.",
                "Delete the model and download it again, then verify it.",
            )
            for model_id, names in damaged.items()
        ]

    # -- the webhook -----------------------------------------------------------

    def webhook_status(self) -> dict[str, Any]:
        url = self.state.config.notices.webhook_url
        return {
            "configured": bool(url),
            # The host only: a path or query may hold the receiver's own secret.
            "host": urlsplit(url).netloc.rpartition("@")[2] if url else None,
            "last_error": self.webhook_error if url else None,
        }

    def _target(self) -> str:
        return validate_tenant_url(
            self.state.config.notices.webhook_url,
            field="notices.webhook_url",
            allowed_hosts=list(self.state.config.tenants.allowed_hosts),
        )

    def _payload(self, event: str, row: dict[str, Any]) -> dict[str, Any]:
        config = self.state.config
        message = redact_text(str(row["message"]), config)
        action = redact_text(str(row["action"]), config)
        lead = {"resolved": "Resolved: ", "updated": "Worse: "}.get(event, "")
        return {
            "schema": "studioforge.notice/v1",
            "event": event,
            "id": row["id"],
            "kind": row["kind"],
            "severity": row["severity"],
            "subject": redact_text(str(row["subject"]), config),
            "message": message,
            "action": action,
            "raised_at": _iso(row["raised_at"]),
            "resolved_at": _iso(row["resolved_at"]),
            # For receivers that only show one string.
            "text": f"{lead}{message}" + ("" if event == "resolved" else f" {action}"),
        }

    async def _post(self, client: httpx.AsyncClient, url: str, body: dict[str, Any]) -> str:
        """``""`` when accepted, else why not (never naming the URL)."""
        try:
            reply = await client.post(url, json=body)
        except (httpx.HTTPError, ValueError) as exc:
            return type(exc).__name__
        return "" if 200 <= reply.status_code < 300 else f"HTTP {reply.status_code}"

    def _client(self) -> httpx.AsyncClient:
        # trust_env off: a system proxy would be handed the whole address, which is a
        # secret, and the message with it.
        return httpx.AsyncClient(
            timeout=TIMEOUT_S,
            follow_redirects=False,
            trust_env=False,
            transport=self.transport,
        )

    async def deliver(self) -> int:
        """Send what is owed; returns how many were accepted."""
        if not self.state.config.notices.webhook_url:
            await asyncio.to_thread(self.store.forget_owed)
            return 0
        rows = await asyncio.to_thread(self.store.owed)
        if not rows:
            return 0
        try:
            url = self._target()
        except TenantUrlError as exc:
            self.webhook_error = str(exc)
            log.warning("the notice webhook is not usable", error=str(exc))
            return 0
        sent = 0
        async with self._client() as client:
            for row in rows:
                event, attempt = str(row["send_event"]), int(row["send_attempts"]) + 1
                wait = RETRY_AFTER_S[min(attempt, len(RETRY_AFTER_S)) - 1]
                # Claimed first, so a restart mid-send cannot turn into a loop.
                await asyncio.to_thread(self.store.claim, row["id"], attempt, wait)
                problem = await self._post(client, url, self._payload(event, row))
                if not problem:
                    sent += 1
                    self.webhook_error = None
                else:
                    self.webhook_error = problem
                    log.warning(
                        "a notice was not delivered",
                        kind=row["kind"],
                        attempt=attempt,
                        error=problem,
                    )
                if not problem or attempt >= MAX_ATTEMPTS:
                    await asyncio.to_thread(self.store.settle, row["id"], event)
        return sent

    async def test(self) -> dict[str, Any]:
        """One send now, saying in plain words whether it arrived."""
        if not self.state.config.notices.webhook_url:
            return {"ok": False, "detail": "notices.webhook_url is not set"}
        try:
            url = self._target()
        except TenantUrlError as exc:
            return {"ok": False, "detail": str(exc)}
        now = self._clock()
        row = {
            "id": 0,
            "kind": "test",
            "severity": "info",
            "subject": "test",
            "message": "This is a test notice from StudioForge.",
            "action": "Nothing to do.",
            "raised_at": now,
            "resolved_at": None,
        }
        async with self._client() as client:
            problem = await self._post(client, url, self._payload("test", row))
        self.webhook_error = problem or None
        return {"ok": not problem, "detail": problem or "the receiver accepted it"}
