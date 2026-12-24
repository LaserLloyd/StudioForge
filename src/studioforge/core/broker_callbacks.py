# SPDX-License-Identifier: MIT-0
"""Webhooks of the broker: the news of a lease or ticket, to the address its client gave.

Signed as in Standard Webhooks (docs/BROKER.md section 8). An address is only ever one whose host
is on the tenant's list; that was checked when it was given. Events are hints: a delivery that fails
a few times is given up, and the resources still say it all.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Callable
from typing import Any

import httpx

from studioforge.broker.core import Broker
from studioforge.broker.events import Event, signature_headers
from studioforge.broker.model import Lease, Request
from studioforge.logging import get_logger

log = get_logger(__name__)

#: Pauses before the second, third and fourth try: all within the shortest usual grace.
RETRY_S = (1.0, 4.0, 10.0)
TIMEOUT_S = 5.0
MAX_AT_ONCE = 50
MAX_GONE = 1000


class Callbacks:
    """``offer`` is called on the broker's thread, with its lock held: it only looks up."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        broker: Callable[[], Broker],
        *,
        client: Callable[[], httpx.AsyncClient] | None = None,
    ) -> None:
        self._loop = loop
        self._broker = broker
        self._new_client = client or (
            lambda: httpx.AsyncClient(timeout=TIMEOUT_S, follow_redirects=False)
        )
        self._tasks: set[asyncio.Task[None]] = set()
        #: Addresses that said ``410``: no more of this callback, whatever its ticket becomes.
        self._gone: set[str] = set()

    def offer(self, event: Event, _tenant: str | None) -> None:
        subject = str(event.get("subject") or "")
        kind, _, item_id = subject.partition("/")
        broker = self._broker()
        item: Lease | Request | None = None
        if kind in ("leases", "requests"):
            item = broker.leases.get(item_id) or broker.requests.get(item_id)
        callback = item.spec.passthrough.get("callback") if item is not None else None
        if not callback or callback["url"] in self._gone:
            return
        with contextlib.suppress(RuntimeError):  # the loop is closed
            self._loop.call_soon_threadsafe(self._begin, dict(callback), event)

    def _begin(self, callback: dict[str, Any], event: Event) -> None:
        if len(self._tasks) >= MAX_AT_ONCE:
            log.warning("broker callback dropped: too many are under way", type=event["type"])
            return
        task = self._loop.create_task(self._send(callback, event))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _send(self, callback: dict[str, Any], event: Event) -> None:
        body = json.dumps(event, separators=(",", ":")).encode()
        status = "not sent"
        async with self._new_client() as client:
            for pause in (0.0, *RETRY_S):
                await asyncio.sleep(pause)
                if callback["url"] in self._gone:
                    return
                headers = signature_headers(
                    callback["secret"], str(event["id"]), int(time.time()), body
                )
                headers["content-type"] = "application/json"
                try:
                    reply = await client.post(callback["url"], content=body, headers=headers)
                except httpx.HTTPError as exc:
                    status = type(exc).__name__
                    continue
                status = str(reply.status_code)
                if reply.status_code == 410:
                    if len(self._gone) < MAX_GONE:
                        self._gone.add(callback["url"])
                    return
                if reply.is_success:
                    return
        # Never the address: its path may hold a secret of the receiver.
        log.info("broker callback not delivered", type=event["type"], status=status)

    async def close(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*list(self._tasks), return_exceptions=True)
