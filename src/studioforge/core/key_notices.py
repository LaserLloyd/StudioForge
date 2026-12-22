"""Telling a key's owner, over HTTP, that the key is about to lapse (D101).

Optional and per key: a key with a ``notice_url`` has a small JSON body POSTed there once
when it comes within 14 days of its expiry, once within 3 days and once when it lapses.
The body names the key and says how to renew it; it carries no secret and no part of one.

* **Where.** The URL follows the rule for every address a caller hands this server
  (:func:`studioforge.netguard.validate_tenant_url`): loopback, the tailnet, or a host in
  ``tenants.allowed_hosts``. It is checked when it is saved and again before each send,
  and redirects are not followed, since they could lead anywhere.
* **Once.** What was sent is stored with the expiry it was about, *before* the request goes
  out, so a restart in the middle does not repeat it and a renewed key starts afresh. A
  receiver that refuses or cannot be reached is tried again an hour later, three times in
  all. A server that was off for a while sends only the notice that applies now.
* **Never in the way.** One background task, a five-second limit per request; a failure is
  a log line and an audit line.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

import httpx

from studioforge.authkeys import KeyRecord
from studioforge.logging import get_logger
from studioforge.netguard import TenantUrlError, validate_tenant_url

__all__ = ["KeyNotices", "stage_of"]

log = get_logger(__name__)

CHECK_EVERY_S = 600.0
FIRST_CHECK_S = 20.0
TIMEOUT_S = 5.0
MAX_ATTEMPTS = 3
RETRY_AFTER_S = 3600.0
_AT_ONCE = 4

#: Earliest first. The event name in the body is the stage's.
STAGES: tuple[str, ...] = ("expires_in_14_days", "expires_in_3_days", "lapsed")


def stage_of(record: KeyRecord, now: float) -> str | None:
    """The notice that applies to ``record`` at ``now``, ``None`` when none does."""
    if record.revoked or record.expires_at is None:
        return None
    left = record.expires_at - now
    if left <= 0:
        return "lapsed"
    if left <= 3 * 86400:
        return "expires_in_3_days"
    return "expires_in_14_days" if left <= 14 * 86400 else None


def due(record: KeyRecord, now: float) -> tuple[str, int] | None:
    """``(stage, attempt number)`` when a notice should go out now, else ``None``."""
    stage = stage_of(record, now)
    if stage is None or not record.notice_url:
        return None
    try:
        state = json.loads(record.notice_state or "{}")
        if state.get("for") != record.expires_at or state.get("stage") not in STAGES:
            return stage, 1
        if STAGES.index(state["stage"]) < STAGES.index(stage):
            return stage, 1
        # ``ok`` is None between "about to send" and "answered": a restart in between
        # leaves it so, and that counts as sent.
        attempts = int(state.get("attempts") or 1)
        failed = state.get("ok") is False and attempts < MAX_ATTEMPTS
        if failed and now - float(state.get("at") or 0) >= RETRY_AFTER_S:
            return stage, attempts + 1
    except (ValueError, TypeError, AttributeError):
        return stage, 1
    return None


def body_of(record: KeyRecord, stage: str, now: float) -> dict[str, Any]:
    expires = record.expires_at or now
    return {
        "schema": "studioforge.key-notice/v1",
        "event": stage,
        "key_id": record.id,
        "key_name": record.name,
        "expires_at": datetime.fromtimestamp(expires, UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "days_left": max(0.0, round((expires - now) / 86400, 2)),
        "how_to_renew": (
            f"An admin of this StudioForge server renews it with `studioforge keys renew "
            f"{record.id}`, `sfctl keys renew {record.id}`, or Renew on the panel's Accounts & "
            "keys page. The key itself does not change."
        ),
    }


class KeyNotices:
    """The background task. ``accounts`` stores what was sent, ``audit`` records it."""

    def __init__(
        self,
        accounts: Any,
        audit: Any = None,
        *,
        allowed_hosts: Callable[[], list[str]] = list,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.accounts = accounts
        self.audit = audit
        self._allowed_hosts = allowed_hosts
        self._transport = transport
        self._clock = clock
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop(), name="studioforge-key-notices")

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
            except Exception as exc:  # noqa: BLE001 - the next round may do better
                log.warning("could not check for keys about to lapse", error=str(exc))
            await asyncio.sleep(CHECK_EVERY_S)

    async def check(self) -> int:
        """Send every notice that is due; returns how many went out."""
        now = self._clock()
        records = await asyncio.to_thread(self.accounts.list_keys)
        wanted = [(r, *found) for r in records if (found := due(r, now)) is not None]
        if not wanted:
            return 0
        gate = asyncio.Semaphore(_AT_ONCE)
        async with httpx.AsyncClient(
            timeout=TIMEOUT_S,
            follow_redirects=False,
            transport=self._transport,
            # A proxy from the environment would be handed the notice (as for tenants).
            trust_env=False,
        ) as client:

            async def one(record: KeyRecord, stage: str, attempt: int) -> bool:
                async with gate:
                    return await self._send(client, record, stage, attempt, now)

            results = await asyncio.gather(*(one(*w) for w in wanted), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                log.warning("a key notice could not be handled", error=repr(result))
        return sum(1 for r in results if r is True)

    async def _send(
        self, client: httpx.AsyncClient, record: KeyRecord, stage: str, attempt: int, now: float
    ) -> bool:
        state = {"for": record.expires_at, "stage": stage, "attempts": attempt, "at": now}
        # Claimed first. If this write fails nothing is sent: better no notice than one
        # every ten minutes.
        await asyncio.to_thread(self._store, record.id, {**state, "ok": None})
        problem = ""
        try:
            url = validate_tenant_url(
                record.notice_url, field="notice_url", allowed_hosts=self._allowed_hosts()
            )
            reply = await client.post(url, json=body_of(record, stage, now))
            if not 200 <= reply.status_code < 300:
                problem = f"HTTP {reply.status_code}"
        except TenantUrlError as exc:
            problem = str(exc)
        except (httpx.HTTPError, ValueError) as exc:
            problem = type(exc).__name__
        await asyncio.to_thread(self._store, record.id, {**state, "ok": not problem})
        # The host only: a URL's path or query may hold the receiver's own secret.
        host = urlsplit(record.notice_url or "").netloc
        if problem:
            log.warning("a key notice was not delivered", key_id=record.id, to=host, error=problem)
        if self.audit is not None:
            await asyncio.to_thread(
                self.audit.record,
                actor="server",
                action="key.notice",
                target=f"{record.name} id={record.id} {stage} to {host}",
                result="error" if problem else "ok",
                surface="internal",
                detail=problem or None,
            )
        return not problem

    def _store(self, key_id: str, state: dict[str, Any]) -> None:
        self.accounts.store_notice_state(key_id, json.dumps(state))
