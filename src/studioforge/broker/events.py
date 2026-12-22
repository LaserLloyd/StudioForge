# SPDX-License-Identifier: MIT-0
"""Events: the CloudEvents envelope, the ring they are kept in, and who may see what.

The same object goes into the stream and into a webhook (docs/BROKER.md section 8). Nothing in
here sends anything; the integration does.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from studioforge.broker.model import EventNote

PREFIX = "com.laserlloyd.studioforge."
SOURCE = "/studioforge/broker"
KEEP_S = 86400.0
KEEP_COUNT = 10_000
#: What another tenant's event may say: tenant, priority and resources (section 13).
_PUBLIC = frozenset(
    {
        "tenant",
        "priority",
        "devices",
        "lease_id",
        "request_id",
        "phase",
        "resource",
        "reason_code",
        "by_priority",
        "deadline_in_s",
        "seq",
        "end_reason",
        "forced",
        "gib",
        "level",
    }
)

Event = dict[str, Any]


def envelope(event_id: int, note: EventNote, wall: float) -> Event:
    """``note`` as a CloudEvent."""
    out: Event = {
        "specversion": "1.0",
        "id": str(event_id),
        "source": SOURCE,
        "type": PREFIX + note.type,
        "time": datetime.fromtimestamp(wall, UTC).isoformat(timespec="milliseconds"),
        "datacontenttype": "application/json",
        "data": {k: v for k, v in note.data.items() if v is not None},
    }
    if note.subject:
        out["subject"] = note.subject
    return out


class EventLog:
    """The last events, by rising id. Ids never repeat, also after a restart."""

    def __init__(
        self, *, last_id: int = 0, keep_s: float = KEEP_S, keep_count: int = KEEP_COUNT
    ) -> None:
        self.last_id = last_id
        self._keep_s = keep_s
        self._events: deque[tuple[int, float, str | None, Event]] = deque(maxlen=keep_count)
        #: The highest id that is no longer here; nothing before it can be replayed.
        self._forgotten = last_id

    def append(self, note: EventNote, wall: float) -> Event:
        self.last_id += 1
        event = envelope(self.last_id, note, wall)
        if self._events and len(self._events) == self._events.maxlen:
            self._forgotten = self._events[0][0]
        self._events.append((self.last_id, wall, note.tenant, event))
        while self._events and wall - self._events[0][1] > self._keep_s:
            self._forgotten = self._events.popleft()[0]
        return event

    def after(self, last_id: int) -> tuple[list[tuple[int, str | None, Event]], bool]:
        """``(events after last_id, gap)``. ``gap``: some are missing; send ``sync.required``."""
        gap = last_id < self._forgotten or last_id > self.last_id
        return [(i, t, e) for i, _, t, e in self._events if i > last_id or gap], gap

    def sync_required(self, wall: float) -> Event:
        return envelope(self.last_id, EventNote("sync.required", "", None, {}), wall)


def visible(
    event: Event, *, own: bool, tenant_name: Callable[[str | None], str | None] = lambda name: name
) -> Event:
    """The event as a caller may see it: everything about its own, only the outline of others'.

    ``tenant_name``: what somebody else's tenant is called for this caller.
    """
    if own:
        return event
    data = {k: v for k, v in event["data"].items() if k in _PUBLIC}
    if "tenant" in data:
        data["tenant"] = tenant_name(data["tenant"])
    return {**event, "data": data}


def sse_frame(event: Event) -> str:
    data = json.dumps(event, separators=(",", ":"))
    return f"id: {event['id']}\nevent: {event['type']}\ndata: {data}\n\n"


def signature_headers(secret: str, message_id: str, timestamp: int, body: bytes) -> dict[str, str]:
    """The Standard Webhooks headers for ``body``."""
    key = base64.b64decode(secret.removeprefix("whsec_"))
    signed = f"{message_id}.{timestamp}.".encode() + body
    digest = base64.b64encode(hmac.new(key, signed, hashlib.sha256).digest()).decode()
    return {
        "webhook-id": message_id,
        "webhook-timestamp": str(timestamp),
        "webhook-signature": f"v1,{digest}",
    }
