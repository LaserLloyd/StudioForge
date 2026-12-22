# SPDX-License-Identifier: MIT-0
"""Broker events: the server-sent stream and the signed webhook (docs/BROKER.md section 8).

Both carry the same CloudEvents 1.0 object. **Events are hints**: a program that sees one asks
the resource (a renewal, the ticket) what is true. :meth:`BrokerSession.handle_event
<studioforge_tenant.broker.BrokerSession.handle_event>` does exactly that.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import secrets
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping
from typing import Any

EVENT_PREFIX = "com.laserlloyd.studioforge."
SECRET_PREFIX = "whsec_"
TOLERANCE_S = 300.0
MAX_BODY_BYTES = 64 * 1024

Event = dict[str, Any]


def parse_sse(lines: Iterable[str]) -> Iterator[Event]:
    """The JSON objects of an event stream. Comments and unreadable data are skipped."""
    data: list[str] = []
    for line in lines:
        if line == "":
            if data:
                try:
                    event = json.loads("\n".join(data))
                except ValueError:
                    event = None
                if isinstance(event, dict):
                    yield event
            data = []
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))


# -- webhooks (Standard Webhooks) ------------------------------------------------------


def new_webhook_secret() -> str:
    """A fresh ``whsec_...`` secret. Make one per process; it goes only into the acquire body."""
    return SECRET_PREFIX + base64.b64encode(secrets.token_bytes(32)).decode()


def _secret_bytes(secret: str) -> bytes:
    try:
        return base64.b64decode(secret.removeprefix(SECRET_PREFIX), validate=True)
    except binascii.Error as exc:
        raise ValueError("a webhook secret is whsec_ followed by base64") from exc


def sign_webhook(secret: str, message_id: str, timestamp: int, body: bytes) -> str:
    """The ``webhook-signature`` value for ``body``."""
    signed = f"{message_id}.{timestamp}.".encode() + body
    digest = hmac.new(_secret_bytes(secret), signed, hashlib.sha256).digest()
    return "v1," + base64.b64encode(digest).decode()


class WebhookVerifier:
    """Checks signature, age and repetition of incoming webhooks."""

    def __init__(
        self,
        secret: str,
        *,
        tolerance_s: float = TOLERANCE_S,
        clock: Callable[[], float] = time.time,
        remember: int = 2000,
    ) -> None:
        _secret_bytes(secret)  # a malformed secret fails here, not at the first notice
        self._secret = secret
        self._tolerance = tolerance_s
        self._clock = clock
        self._remember = remember
        self._seen: OrderedDict[str, None] = OrderedDict()

    def __repr__(self) -> str:
        return "WebhookVerifier(...)"

    def verify(self, headers: Mapping[str, str], body: bytes) -> str:
        """``ok``, ``repeat`` (good, but seen before), ``stale`` or ``bad``."""
        low = {k.lower(): v for k, v in headers.items()}
        message_id = low.get("webhook-id", "")
        stamp = low.get("webhook-timestamp", "")
        # isascii: int() also reads other scripts' digits, and an id outside ASCII is not ours.
        if not message_id or not (stamp.isascii() and stamp.isdigit()):
            return "bad"
        expected = sign_webhook(self._secret, message_id, int(stamp), body).encode()
        given = [part.encode() for part in low.get("webhook-signature", "").split()]
        # Compare all of them, so that the time taken says nothing about which one matched.
        matches = [hmac.compare_digest(part, expected) for part in given]
        if not any(matches):
            return "bad"
        if abs(self._clock() - int(stamp)) > self._tolerance:
            return "stale"
        if message_id in self._seen:
            return "repeat"
        self._seen[message_id] = None
        while len(self._seen) > self._remember:
            self._seen.popitem(last=False)
        return "ok"


def webhook_asgi_route(
    secret: str,
    on_event: Callable[[Event], Awaitable[Any] | Any],
    **options: Any,
) -> Callable[[dict[str, Any], Callable[..., Any], Callable[..., Any]], Awaitable[None]]:
    """An ASGI app for the callback URL. ``on_event`` gets each good event once."""
    verifier = WebhookVerifier(secret, **options)

    async def app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            return

        async def reply(status: int) -> None:
            await send(
                {
                    "type": "http.response.start",
                    "status": status,
                    "headers": [(b"content-length", b"0")],
                }
            )
            await send({"type": "http.response.body", "body": b""})

        if str(scope.get("method", "")).upper() != "POST":
            await reply(405)
            return
        body = b""
        more = True
        while more:
            message = await receive()
            if message.get("type") == "http.disconnect":
                return
            body += message.get("body") or b""
            if len(body) > MAX_BODY_BYTES:
                await reply(413)
                return
            more = bool(message.get("more_body"))
        headers = {
            bytes(k).decode("latin-1"): bytes(v).decode("latin-1")
            for k, v in scope.get("headers") or []
        }
        verdict = verifier.verify(headers, body)
        if verdict in ("bad", "stale"):
            await reply(401)
            return
        if verdict == "ok":
            try:
                event = json.loads(body)
            except ValueError:
                event = None
            if not isinstance(event, dict):
                await reply(400)
                return
            result = on_event(event)
            if isinstance(result, Awaitable):
                await result
        await reply(204)

    return app
