# SPDX-License-Identifier: MIT-0
"""What both clients share: outcomes, reading replies, and a small HTTP client.

Standard library only, so that :class:`~studioforge_tenant.broker.BrokerSession` works in a
program that has nothing else installed.
"""

from __future__ import annotations

import http.client
import json
import socket
import ssl
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlencode, urlsplit

PROTOCOL_VERSION = "vt.1"


@dataclass(frozen=True)
class Granted:
    lease_id: str
    devices: list[int]
    view: dict[str, Any] = field(default_factory=dict)
    #: ``{"mode": "auto", "devices": [...], "considered": [...]}`` for an
    #: automatic placement; ``None`` when devices were named.
    placement: dict[str, Any] | None = None


#: Refusals that waiting can change, as :class:`Refused` has always read them.
RETRYABLE = ("lease_vacating", "model_busy", "priority_hold", "benchmark_busy")


@dataclass(frozen=True)
class Refused:
    status: int
    code: str
    message: str
    retry_after_s: float | None
    #: Per-card verdicts (``device``, ``verdict``, ``detail``, ``free_gib``...)
    #: when the server considered cards for an automatic placement.
    considered: list[dict[str, Any]] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def retryable(self) -> bool:
        """Whether waiting ``retry_after_s`` and asking again can change the answer."""
        return self.code in RETRYABLE


@dataclass(frozen=True)
class Unreachable:
    #: An exception CLASS name or ``"http <status>"``; never a message.
    reason: str


@dataclass(frozen=True)
class Unsupported:
    #: What the server lacks: ``"lease_api"`` or ``"auto_placement"``.
    missing: str
    reason: str


Outcome = Granted | Refused | Unreachable | Unsupported


# -- reading replies (httpx.Response and Response below are alike enough) ------------------


def read_json(response: Any) -> dict[str, Any]:
    try:
        data = response.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def read_error(body: dict[str, Any]) -> dict[str, Any]:
    err = body.get("error")
    return err if isinstance(err, dict) else {}


def read_details(body: dict[str, Any]) -> dict[str, Any]:
    details = read_error(body).get("studioforge")
    return details if isinstance(details, dict) else {}


def read_retry_after(response: Any, body: dict[str, Any]) -> float | None:
    header = response.headers.get("retry-after")
    if header:
        try:
            return max(1.0, float(header))
        except ValueError:
            pass
    for source in (read_details(body), read_error(body), body):
        value = source.get("retry_after_s")
        if isinstance(value, int | float) and not isinstance(value, bool) and value > 0:
            return float(value)
    return None


def utc_now_iso() -> str:
    """A ``renew_time`` value; the server stamps its own clock, so this is informative only."""
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


# -- a small HTTP client --------------------------------------------------------------------


class Down(Exception):
    """No usable answer. ``sent``: the request may have arrived; only its answer is missing."""

    def __init__(self, reason: str, *, sent: bool = True) -> None:
        super().__init__(reason)
        self.sent = sent


@dataclass(frozen=True)
class Response:
    status_code: int
    #: Lower-case names.
    headers: dict[str, str]
    content: bytes = field(repr=False, default=b"")

    @property
    def is_success(self) -> bool:
        return 200 <= self.status_code < 300

    def json(self) -> Any:
        return json.loads(self.content)


#: ``(method, url, headers, body, timeout_s) -> Response``; raises :class:`Down`.
Transport = Callable[[str, str, dict[str, str], bytes | None, float], Response]


def _connect(url: str, timeout_s: float) -> tuple[http.client.HTTPConnection, str]:
    """An open connection and the request target. No proxies, and nobody follows a redirect."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    connection: http.client.HTTPConnection
    if parts.scheme == "https":
        context = ssl.create_default_context()
        connection = http.client.HTTPSConnection(
            host, parts.port, timeout=timeout_s, context=context
        )
    else:
        connection = http.client.HTTPConnection(host, parts.port, timeout=timeout_s)
    try:
        connection.connect()
    except OSError as exc:
        raise Down(type(exc).__name__, sent=False) from None
    if connection.sock is not None:
        connection.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return connection, parts.path + (f"?{parts.query}" if parts.query else "")


def _ask(
    connection: http.client.HTTPConnection,
    method: str,
    target: str,
    headers: Mapping[str, str],
    body: bytes | None,
) -> http.client.HTTPResponse:
    connection.request(method, target or "/", body=body, headers=dict(headers))
    return connection.getresponse()


def send(
    method: str, url: str, headers: dict[str, str], body: bytes | None, timeout_s: float
) -> Response:
    """One call on a connection of its own (so threads never share one)."""
    connection, target = _connect(url, timeout_s)
    try:
        answer = _ask(connection, method, target, {**headers, "Connection": "close"}, body)
        found = {name.lower(): value for name, value in answer.getheaders()}
        return Response(answer.status, found, answer.read())
    except (OSError, http.client.HTTPException) as exc:
        raise Down(type(exc).__name__) from None
    finally:
        connection.close()


@contextmanager
def lines(url: str, headers: dict[str, str], timeout_s: float) -> Iterator[Iterator[str]]:
    """The lines of an event stream. ``timeout_s``: the longest silence."""
    connection, target = _connect(url, timeout_s)
    try:
        answer = _ask(connection, "GET", target, headers, None)
        if answer.status != 200:
            raise Down(f"http {answer.status}")

        def each() -> Iterator[str]:
            while raw := answer.readline(MAX_LINE):
                yield raw.decode("utf-8", "replace").rstrip("\r\n")

        yield each()
    except (OSError, http.client.HTTPException) as exc:
        raise Down(type(exc).__name__) from None
    finally:
        connection.close()


MAX_LINE = 1024 * 1024


def with_query(path: str, params: Mapping[str, Any] | None) -> str:
    return f"{path}?{urlencode(params)}" if params else path
