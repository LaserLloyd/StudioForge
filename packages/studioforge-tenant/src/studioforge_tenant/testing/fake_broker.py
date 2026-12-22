# SPDX-License-Identifier: MIT-0
"""A fake StudioForge broker to test tenants against: real HTTP on loopback, no GPUs.

``with FakeBroker() as fake:`` serves ``docs/contracts/broker/openapi.yaml`` (``vt.2``) or, with
``protocol="vt.1"``, a server from before the broker (``docs/TENANTS.md`` section 7). Standard
library only; one lock; everything is held in memory.

**Time.** The fake has one clock (real time plus :meth:`FakeBroker.advance`). ``speed`` divides
every server-side duration when a deadline is set (``speed=60``: a 60 s limit ends after 1 s), so
every ``..._in_s`` value is the real number of seconds left. Configured durations (``idle_ttl_s``,
``termination_grace_period_seconds``, ``lease_duration_seconds``) are echoed as sent.

**Scheduler.** Rank is (owner override, class, original request time). Free cards first; only a
strictly worse class is preempted, and only a lease that accepted it (``preempt_notice``, or the
``unload`` case of BROKER.md section 4). Cards being freed for a request are set aside for it.

**Left out:** aging (``aged``/``reserved``), windows (stored and listed, never applied), idle and
resident models (``residents`` is empty), terms, shared claims (given a whole card, with a
warning), growing a lease when an optional claim becomes free, setting cards aside for a big request
that has nothing to preempt, ``preempt_limit_per_hour``, wait estimates, ``usage_mismatch``,
instances (D91), the tenant registry (``/api/tenants``), key rotation and the network rules
(it only listens on loopback).
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import copy
import hashlib
import hmac
import http.client
import ipaddress
import json
import os
import queue
import re
import secrets
import select
import socket
import socketserver
import struct
import threading
import time
import traceback
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qsl, urlsplit

__all__ = ["Call", "FakeBroker", "FakeCard", "FakeKey"]

PROTOCOLS = ("vt.1", "vt.2")
_REDACTED = "<redacted>"
_VT1_FEATURES = ("lease_auto_placement", "lease_persistence", "lease_vacate")
_VT2_FEATURES = ("broker_v1", "lease_preempt", "lease_queue")
_SCOPES = ("read", "inference", "models", "admin")
_CLASS_NAMES = {1: "interactive", 2: "requested", 3: "background"}
_DEPRECATED = (
    "holder",
    "idle_ttl_s",
    "created_at",
    "last_activity_at",
    "lease_id",
    "expires_in_s",
)
_REASONS = (
    "higher_priority",
    "term_ended",
    "host_memory",
    "owner_override",
    "reservation",
    "manual",
)
_EVENT_PREFIX = "com.laserlloyd.studioforge."
_TENANT_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_OPAQUE_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
_SECRET_RE = re.compile(r"^whsec_[A-Za-z0-9+/=]{32,128}$")
_SECRET_HEADERS = {"authorization", "x-api-key", "x-mcp-pin", "x-sf-vacate-token", "cookie"}
_SECRET_FIELDS = {"secret", "vacate_token", "token", "api_key", "authorization", "password"}
_QUERY_CREDENTIALS = {
    "api_key",
    "apikey",
    "key",
    "token",
    "access_token",
    "authorization",
    "secret",
}
#: Request fields that did not exist in vt.1: sending one is using vt.2.
_VT2_ONLY_FIELDS = (
    "client_capabilities",
    "on_behalf_of",
    "job_id",
    "label",
    "claims",
    "host_memory_gib",
    "expected_duration_s",
    "termination_grace_period_seconds",
    "max_wait_s",
    "exact",
    "callback",
    "usage",
)
_VACATE_WINDOW_S = 180.0
_RETRY_CAP_S = 300.0
_KEEP_LEASES_S = 86400.0
_KEEP_TICKETS_S = 604800.0
_KEEP_EVENTS_S = 86400.0
_MAX_EVENTS = 10000
_MAX_BODY = 1 << 20
_REQUEST_FIELDS = frozenset(
    {
        "protocol",
        "queue",
        "client_capabilities",
        "holder",
        "on_behalf_of",
        "priority",
        "job_id",
        "label",
        "claims",
        "host_memory_gib",
        "expected_duration_s",
        "termination_grace_period_seconds",
        "idle_ttl_s",
        "max_wait_s",
        "exact",
        "callback",
        "devices",
        "count",
        "min_free_gib",
        "prefer",
        "avoid",
        "model_ids",
        "instances",
        "usage",
        "exclusive",
        "force",
        "reason",
        "vacate_url",
        "vacate_token",
    }
)
_SETTINGS: dict[str, float] = {
    "claim_s": 60,
    "request_keepalive_s": 900,
    "min_runtime_s": 120,
    "guard_max_s": 4500,
    "grace_default_s": 45,
    "settling_s": 120,
    "presence_away_after_s": 300,
    "queue_per_tenant": 20,
    "queue_total": 200,
    "event_streams": 32,
    "host_reserve_gib": 16,
    "host_low_gib": 24,
    "disk_low_gib": 20,
    "disk_critical_gib": 5,
    "host_short_gib": 16,
    "host_critical_gib": 8,
}


def _default_policy() -> dict[str, Any]:
    def row(name: str, default: int, ceiling: int, role: str | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": name,
            "default_priority": default,
            "priority_ceiling": ceiling,
        }
        if role:
            out["role"] = role
        return out

    return {
        "schema": "studioforge.broker.policy/v1",
        "tenants": [
            row("chat-app", 1, 1, "interactive_chat"),
            row("video-pipeline", 2, 1),
            row("bench", 3, 2, "benchmark"),
            row("tenant-a", 3, 1),
        ],
    }


@dataclass(frozen=True)
class FakeCard:
    index: int
    class_key: str
    total_gib: float


DEFAULT_CARDS = (
    FakeCard(0, "sm_120-32g", 32.0),
    FakeCard(1, "sm_120-32g", 32.0),
    FakeCard(2, "sm_86-24g", 24.0),
    FakeCard(3, "sm_86-24g", 24.0),
)


@dataclass(frozen=True)
class FakeKey:
    """What a token stands for. The token itself is the key of the ``keys`` dict."""

    id: str
    scope: str
    tenants: tuple[str, ...] | list[str] | None = None
    default_tenant: str | None = None


@dataclass(frozen=True)
class Call:
    """One request the fake received. Header names are lower case; secrets are redacted."""

    method: str
    path: str
    headers: dict[str, str]
    body: Any


class _Refuse(Exception):
    """An error answer, rendered as problem details or as the vt.1 error object."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        param: str | None = None,
        details: dict[str, Any] | None = None,
        retry_after: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.param = param
        self.details = details or {}
        self.retry_after = retry_after
        #: Extra top-level members: successor_request, phase.
        self.extra = extra or {}


def _bad(message: str, param: str | None = None, code: str = "invalid_request_error") -> _Refuse:
    return _Refuse(400, code, message, param=param)


@dataclass
class _Reply:
    status: int
    body: Any = None
    headers: dict[str, str] = field(default_factory=dict)
    content_type: str = "application/json"


@dataclass
class _Principal:
    kind: str
    key_id: str | None
    scope: str
    tenants: tuple[str, ...] | None = None
    default_tenant: str | None = None

    def allows(self, need: str) -> bool:
        return _SCOPES.index(self.scope) >= _SCOPES.index(need)

    @property
    def admin(self) -> bool:
        return self.scope == "admin"

    @property
    def actor(self) -> str:
        if self.key_id is None:
            return "local"
        return "key:" + (re.sub(r"[^A-Za-z0-9_-]", "-", self.key_id) or "key")


@dataclass
class _Callback:
    url: str
    key: bytes = field(repr=False)
    gone: bool = False


@dataclass
class _Spec:
    """What was asked for. A successor request is made from the same one."""

    tenant: str
    holder: str
    claims: list[dict[str, Any]]
    key_id: str | None = None
    key_cap: int | None = None
    on_behalf_of: str | None = None
    priority_requested: int | None = None
    #: A vt.1 claim keeps the class it asked for: no ceiling, no presence.
    fixed: bool = False
    protocol: str = "vt.1"
    caps: tuple[str, ...] = ()
    job_id: str | None = None
    label: str | None = None
    host_memory_gib: float | None = None
    grace_s: float | None = None
    idle_ttl_s: float | None = 3600.0
    max_wait_s: float = 86400.0
    model_ids: list[str] = field(default_factory=list)
    reason: str = ""
    vacate_url: str | None = None
    vacate_token: str | None = field(default=None, repr=False)
    callback: _Callback | None = None
    warnings: list[str] = field(default_factory=list)
    #: Processes this program says it already runs (``usage.pids``).
    pids: tuple[int, ...] = ()
    #: A ``hold()`` lease: it never gets a successor, there is nobody to claim one.
    simulated: bool = False


@dataclass
class _Notice:
    id: str
    reason_code: str
    resource: str
    devices: list[int]
    by_priority: int | None
    deadline: float
    total_s: float
    forced: bool


@dataclass
class _Lease:
    id: str
    spec: _Spec
    devices: list[int]
    created_at: float
    origin_at: float
    renewed_at: float
    priority: int
    clamped_by: str | None = None
    phase: str = "active"
    claim_deadline: float | None = None
    preemption: _Notice | None = None
    guard_until: float | None = None
    guard_used: bool = False
    ended_at: float | None = None
    end_reason: str | None = None
    successor: str | None = None
    predecessor: str | None = None
    claim_retry: bool = False
    missing: list[str] = field(default_factory=list)
    placed: list[dict[str, Any]] = field(default_factory=list)
    auto: dict[str, Any] | None = None
    restored_at: float | None = None
    vacate_requested_at: float | None = None
    vacate_requested_by: str | None = None
    vacate_deadline: float | None = None
    vacate_reask_at: float | None = None
    vacate_delivery: str | None = None
    vacate_delivery_status: str | None = None
    #: ``idle_ttl_s`` after ``speed``; set when the lease is made.
    ttl_real: float = 0.0

    @property
    def standing(self) -> bool:
        return self.ended_at is None

    @property
    def expires_at(self) -> float | None:
        return None if self.spec.idle_ttl_s is None else self.renewed_at + self.ttl_real


@dataclass
class _Ticket:
    id: str
    spec: _Spec
    created_at: float
    queued_at: float
    asked_at: float
    priority: int
    seq: int
    clamped_by: str | None = None
    phase: str = "queued"
    lease: _Lease | None = None
    error: str | None = None
    ended_at: float | None = None
    blocked_by: list[dict[str, Any]] = field(default_factory=list)
    position: int | None = None
    ahead: dict[str, int] = field(default_factory=dict)
    predecessor: str | None = None
    claim_retry: bool = False
    #: Answered directly with 200: there is no ticket anybody can see.
    direct: bool = False

    @property
    def done(self) -> bool:
        return self.phase in ("granted", "cancelled", "expired")


@dataclass
class _Override:
    id: str
    doc: dict[str, Any]
    origin: str
    key_id: str | None
    set_by: str
    created_at: float


# -- the HTTP layer -------------------------------------------------------------------


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False
    # On Windows SO_REUSEADDR lets a second program take the port; elsewhere it is wanted.
    allow_reuse_address = os.name != "nt"

    def __init__(self, port: int, broker: FakeBroker) -> None:
        self.broker = broker
        self.open_sockets: set[socket.socket] = set()
        self.sockets_lock = threading.Lock()
        super().__init__(("127.0.0.1", port), _Handler)

    def server_bind(self) -> None:
        # HTTPServer's own also looks the host name up, which can take a second on Windows.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = "127.0.0.1", self.server_address[1]

    def verify_request(self, request: Any, client_address: Any) -> bool:
        if self.broker._down:
            _reset(request)
            return False
        return True

    def process_request(self, request: Any, client_address: Any) -> None:
        with self.sockets_lock:
            self.open_sockets.add(request)
        super().process_request(request, client_address)

    def shutdown_request(self, request: Any) -> None:
        with self.sockets_lock:
            self.open_sockets.discard(request)
        super().shutdown_request(request)

    def drop_connections(self) -> None:
        with self.sockets_lock:
            sockets = list(self.open_sockets)
        for sock in sockets:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)

    def handle_error(self, request: Any, client_address: Any) -> None:
        """A client that went away is normal here; never print anything."""


def _reset(sock: socket.socket) -> None:
    with contextlib.suppress(OSError):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("hh", 1, 0))


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    server: _Server

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Silent: a request line can carry a credential."""

    def do_GET(self) -> None:  # noqa: N802
        self._serve()

    do_POST = do_PUT = do_PATCH = do_DELETE = do_GET  # noqa: N815

    def _serve(self) -> None:
        broker = self.server.broker
        try:
            length = int(self.headers.get("content-length") or 0)
        except ValueError:
            length = -1
        if length < 0 or length > _MAX_BODY or self.headers.get("transfer-encoding"):
            self.close_connection = True
            return self._send(_Reply(411, {"detail": "a Content-Length of at most 1 MiB"}))
        raw = self.rfile.read(length) if length else b""
        if broker._down:
            self.close_connection = True
            return None
        headers = {k.lower(): v for k, v in self.headers.items()}
        outcome = broker._dispatch(self.command, self.path, headers, raw)
        if broker._down:
            self.close_connection = True
            return None
        if isinstance(outcome, _Reply):
            return self._send(outcome)
        return outcome(self)

    def _send(self, reply: _Reply) -> None:
        data = b"" if reply.body is None else json.dumps(reply.body).encode()
        try:
            self.send_response(reply.status)
            if reply.body is not None:
                self.send_header("Content-Type", reply.content_type)
            if reply.status != 304:
                self.send_header("Content-Length", str(len(data)))
            for name, value in reply.headers.items():
                self.send_header(name, value)
            self.end_headers()
            if data:
                self.wfile.write(data)
        except OSError:
            self.close_connection = True


# -- small checks ---------------------------------------------------------------------


def _is_num(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_class(value: Any) -> bool:
    return _is_int(value) and value in (1, 2, 3)


def _is_devices(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) <= 16
        and all(_is_int(d) and 0 <= d <= 255 for d in value)
        and len(set(value)) == len(value)
    )


def _is_tenant(value: Any) -> bool:
    return isinstance(value, str) and bool(_TENANT_RE.match(value))


def _loopback_url(url: Any) -> bool:
    if not isinstance(url, str) or len(url) > 2048:
        return False
    try:
        parts = urlsplit(url)
        host = parts.hostname
        _ = parts.port
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or not host or parts.username or parts.password:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_usage(value: Any) -> bool:
    if not isinstance(value, dict) or not set(value) <= {"pids"}:
        return False
    pids = value.get("pids", [])
    return isinstance(pids, list) and len(pids) <= 64 and all(_is_int(p) and p >= 1 for p in pids)


def _family(holder: str) -> str:
    return re.split(r"[-:]", holder, maxsplit=1)[0].lower()


def _kind(holder: str) -> str:
    kinds = {"bench": "benchmark", "video": "render"}
    return kinds.get(_family(holder), "other")


def _iso(stamp: float) -> str:
    return datetime.fromtimestamp(stamp, UTC).isoformat(timespec="milliseconds")


def _check_policy(doc: Any) -> None:
    """policy.schema.json, by hand. Raises ``invalid_policy`` naming what is wrong."""

    def need(ok: bool, param: str) -> None:
        if not ok:
            raise _bad(f"the policy has a mistake at {param}", param, "invalid_policy")

    def nullable(check: Callable[[Any], bool]) -> Callable[[Any], bool]:
        return lambda v: v is None or check(v)

    def strings(value: Any) -> bool:
        return isinstance(value, list) and all(isinstance(s, str) for s in value)

    def tenants_list(value: Any) -> bool:
        return isinstance(value, list) and len(value) > 0 and all(map(_is_tenant, value))

    def rows(value: Any, where: str, required: Iterable[str], fields: dict[str, Any]) -> None:
        need(isinstance(value, list), where)
        for index, row in enumerate(value):
            at = f"{where}[{index}]"
            need(isinstance(row, dict), at)
            for name in required:
                need(name in row, f"{at}.{name}")
            for name, item in row.items():
                need(name in fields and fields[name](item), f"{at}.{name}")

    need(isinstance(doc, dict), "policy")
    need(doc.get("schema") == "studioforge.broker.policy/v1", "schema")
    need("tenants" in doc, "tenants")
    for name in doc:
        need(name in ("$comment", "schema", "tenants", "keys", "windows", "settings"), name)
    need(isinstance(doc.get("$comment", ""), str), "$comment")
    rows(
        doc["tenants"],
        "tenants",
        ("name",),
        {
            "name": _is_tenant,
            "role": lambda v: v in (None, "interactive_chat", "benchmark"),
            "default_priority": _is_class,
            "priority_ceiling": _is_class,
            "preemption": lambda v: v in ("notified", "opt_in"),
            "idle_evict_after": nullable(lambda v: _is_num(v) and v >= 60),
            "idle_priority": nullable(_is_class),
            "presence_rule": lambda v: isinstance(v, bool),
            "callback_hosts": strings,
        },
    )
    names = [t["name"] for t in doc["tenants"]]
    need(len(set(names)) == len(names), "tenants")

    def model_rules(value: Any) -> bool:
        rows(
            value,
            "keys.model_rules",
            ("models", "tenant"),
            {
                "models": lambda v: strings(v) and len(v) > 0,
                "tenant": _is_tenant,
                "default_priority": _is_class,
                "priority_ceiling": _is_class,
            },
        )
        return True

    rows(
        doc.get("keys", []),
        "keys",
        ("key_id", "tenants", "default_tenant"),
        {
            "key_id": lambda v: isinstance(v, str),
            "tenants": tenants_list,
            "default_tenant": _is_tenant,
            "priority_ceiling": nullable(_is_class),
            "networks": lambda v: strings(v) and set(v) <= {"loopback", "tailnet", "lan-tls"},
            "model_rules": model_rules,
        },
    )
    days = {"mon", "tue", "wed", "thu", "fri", "sat", "sun"}
    clock = re.compile(r"^[0-2][0-9]:[0-5][0-9]$")
    rows(
        doc.get("windows", []),
        "windows",
        ("from", "to", "tenants"),
        {
            "days": lambda v: v == "daily" or (strings(v) and set(v) <= days),
            "from": lambda v: isinstance(v, str) and bool(clock.match(v)),
            "to": lambda v: isinstance(v, str) and bool(clock.match(v)),
            "utc_offset_minutes": lambda v: _is_int(v) and -720 <= v <= 840,
            "tenants": tenants_list,
            "counts_as": lambda v: v == 2,
            "turn_s": nullable(lambda v: _is_num(v) and v >= 300),
        },
    )
    settings = doc.get("settings", {})
    need(isinstance(settings, dict), "settings")
    for name, value in settings.items():
        need(value is None or isinstance(value, bool) or _is_num(value), f"settings.{name}")


# -- the broker -----------------------------------------------------------------------


class FakeBroker:
    """The fake server. Use as a context manager, or call :meth:`start` and :meth:`close`.

    ``keys`` maps a token to :class:`FakeKey`; ``None`` means no key is needed and every caller is
    ``local`` with the admin scope. Only hashes of the tokens are kept. ``local`` counts as the
    person at the panel for overrides (no ``until`` needed, may clear any).
    """

    def __init__(
        self,
        port: int = 0,
        cards: Iterable[FakeCard] | None = None,
        protocol: str = "vt.2",
        keys: Mapping[str, FakeKey] | None = None,
        policy: dict[str, Any] | None = None,
        speed: float = 1.0,
    ) -> None:
        if protocol not in PROTOCOLS:
            raise ValueError(f"protocol must be one of {PROTOCOLS}")
        if not speed > 0:
            raise ValueError("speed must be above 0")
        self.protocol = protocol
        self.speed = float(speed)
        self.cards = {c.index: c for c in (DEFAULT_CARDS if cards is None else cards)}
        self._keys: dict[bytes, FakeKey] | None = None
        if keys is not None:
            if any(k.scope not in _SCOPES for k in keys.values()):
                raise ValueError(f"a key scope is one of {_SCOPES}")
            self._keys = {hashlib.sha256(t.encode()).digest(): k for t, k in keys.items()}
        document = copy.deepcopy(policy) if policy is not None else _default_policy()
        try:
            _check_policy(document)
        except _Refuse as exc:
            raise ValueError(exc.message) from None
        self._policy = document

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._wall0 = time.time()
        self._mono0 = time.monotonic()
        self._offset = 0.0
        self._epoch = 1
        self._seq = 0
        self._version = 0
        self._leases: dict[str, _Lease] = {}
        self._tickets: dict[str, _Ticket] = {}
        self._overrides: dict[str, _Override] = {}
        self._set_aside: dict[int, str] = {}
        self._occupied: dict[int, tuple[float, float, int | None]] = {}
        self._presence: dict[str, tuple[float | None, float]] = {}
        self._probe_healthy = True
        self._commit_free = 128.0
        self._commit_limit = 192.0
        self._disk_free = 500.0
        self._memory_level = "ok"
        self._queue_writable = True
        self._settle_until = 0.0
        self._events: list[tuple[int, float, dict[str, Any]]] = []
        self._event_id = 0
        self._streams: dict[int, str | None] = {}
        self._idempotency: dict[tuple[str | None, str, str], dict[str, Any]] = {}
        self._audit: list[dict[str, Any]] = []
        self._calls: list[Call] = []
        #: Tracebacks of bugs in the fake itself (each one was answered with a 500).
        self.errors: list[str] = []

        self._down = False
        self._closed = False
        self._port = port
        self._server: _Server | None = None
        self._threads: list[threading.Thread] = []
        self._outbox: queue.Queue[tuple[str, Any] | None] = queue.Queue()

    # -- life ---------------------------------------------------------------------------

    def start(self) -> FakeBroker:
        if self._server is not None:
            return self
        self._server = _Server(self._port, self)
        self._port = self._server.server_address[1]
        serve = threading.Thread(target=self._server.serve_forever, args=(0.02,), daemon=True)
        ticker = threading.Thread(target=self._ticker, daemon=True)
        sender = threading.Thread(target=self._sender, daemon=True)
        self._threads = [serve, ticker, sender]
        for thread in self._threads:
            thread.start()
        return self

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._cond.notify_all()
        self._outbox.put(None)
        if self._server is not None:
            self._server.shutdown()
            self._server.drop_connections()
            self._server.server_close()
        for thread in self._threads:
            thread.join(2.0)

    def __enter__(self) -> FakeBroker:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._port}"

    def __repr__(self) -> str:
        return f"FakeBroker(url={self.url!r}, protocol={self.protocol!r})"

    # -- test controls ------------------------------------------------------------------

    def hold(
        self,
        devices: Iterable[int],
        tenant: str = "other",
        priority: int = 2,
        cuttable: bool = False,
    ) -> str:
        """Put a lease on ``devices`` as some other program would. It has no TTL.

        ``cuttable`` means it sent ``preempt_notice``. However it ends, no successor is queued:
        there is nobody behind it who could claim one.
        """
        with self._lock:
            wanted = sorted(set(devices))
            held = self._holders()
            if not wanted or any(d not in self.cards or d in held for d in wanted):
                raise ValueError(f"hold() needs existing, unheld cards, not {wanted}")
            spec = _Spec(
                tenant=tenant,
                holder=tenant,
                claims=[{"name": "main", "devices": wanted}],
                key_id="test-holder",
                priority_requested=priority,
                fixed=True,
                protocol="vt.2" if cuttable and self.protocol == "vt.2" else "vt.1",
                caps=("preempt_notice",) if cuttable and self.protocol == "vt.2" else (),
                idle_ttl_s=None,
                simulated=True,
            )
            lease = self._new_lease(spec, wanted, self._now())
            lease.placed = [{"name": "main", "devices": wanted, "optional": False}]
            self._lease_event("lease.granted", lease)
            self._tick()
            return lease.id

    def end(self, lease_id: str) -> None:
        """The holder leaves, as with a ``DELETE`` without ``requeue``."""
        with self._lock:
            self._let_go(self._standing(lease_id), None)
            self._tick()

    def preempt(
        self,
        lease_id: str,
        *,
        devices: Iterable[int] | None = None,
        reason_code: str = "higher_priority",
        by_priority: int | None = 1,
        grace_s: float | None = None,
        vanish: bool = False,
    ) -> str | None:
        """Give a notice, whatever the classes, guard or runtime. Returns its id.

        ``term_ended`` is only ever ``asked``. ``vanish=True`` gives no notice: the lease ends
        as ``preempted`` at once, without a successor, and ``None`` is returned.
        """
        if self.protocol == "vt.1":
            raise ValueError("vt.1 has no preemption notices")
        with self._lock:
            if reason_code not in _REASONS:
                raise ValueError(f"reason_code is one of {_REASONS}")
            lease = self._standing(lease_id)
            wanted = sorted(set(devices)) if devices is not None else list(lease.devices)
            if not wanted or not set(wanted) <= set(lease.devices):
                raise ValueError("preempt() can only name cards the lease holds")
            if vanish:
                self._end_lease(lease, "preempted", "preempted")
                self._lease_event("lease.preempted", lease, successor_request=None, forced=True)
                self._tick()
                return None
            lease.preemption = None
            self._notice(lease, wanted, reason_code, by_priority, grace_s=grace_s)
            assert lease.preemption is not None
            notice_id = lease.preemption.id
            self._tick()
            return notice_id

    def set_occupied(self, device: int, gib: float, pid: int | None = None) -> None:
        """A program outside the broker takes memory on a card.

        With ``pid``, the card counts as free for a request (and a lease) whose ``usage.pids``
        names it.
        """
        with self._lock:
            if device not in self.cards:
                raise ValueError(f"no card {device}")
            self._occupied[device] = (float(gib), self._now(), pid)
            data = {"devices": [device], "gib": float(gib)}
            self._emit("device.occupied", f"devices/{device}", data)
            self._tick()

    def clear_occupied(self, device: int) -> None:
        with self._lock:
            if self._occupied.pop(device, None) is not None:
                self._emit("device.free", f"devices/{device}", {"devices": [device]})
            self._tick()

    def set_probe_healthy(self, healthy: bool) -> None:
        with self._lock:
            self._probe_healthy = bool(healthy)
            self._version += 1
            self._tick()

    def set_host_memory(self, commit_free_gib: float) -> None:
        with self._lock:
            self._commit_free = float(commit_free_gib)
            self._commit_limit = max(self._commit_limit, self._commit_free)
            self._version += 1
            self._tick()

    def set_disk(self, free_gib: float) -> None:
        """The free space the state document shows."""
        with self._lock:
            self._disk_free = float(free_gib)

    def set_queue_writable(self, writable: bool) -> None:
        with self._lock:
            self._queue_writable = bool(writable)

    def advance(self, seconds: float) -> None:
        """Jump the clock: every ``..._in_s`` is ``seconds`` smaller afterwards."""
        with self._lock:
            self._offset += float(seconds)
            self._tick()
            self._cond.notify_all()

    def restart(self) -> None:
        """A server restart: the epoch rises, streams drop, notices start again."""
        with self._lock:
            now = self._now()
            self._epoch += 1
            self._settle_until = now + self._duration("settling_s")
            for lease in self._standing_leases():
                lease.restored_at = now
                if lease.preemption is not None:
                    lease.preemption.deadline = now + lease.preemption.total_s
            self._version += 1
            self._tick()
            self._cond.notify_all()

    def go_down(self) -> None:
        """Drop every connection, old and new, until :meth:`come_up`. The port stays ours."""
        with self._lock:
            self._down = True
            self._streams.clear()
            self._cond.notify_all()
        if self._server is not None:
            self._server.drop_connections()

    def come_up(self) -> None:
        with self._lock:
            self._down = False

    @property
    def calls(self) -> list[Call]:
        with self._lock:
            return list(self._calls)

    def lease(self, lease_id: str) -> dict[str, Any] | None:
        """The lease as an admin sees it (vt.2 fields too, in either protocol)."""
        with self._lock:
            self._tick()
            lease = self._leases.get(lease_id)
            if lease is None:
                return None
            return self._view(lease, _Principal("local", None, "admin"), extended=True)

    def tickets(self) -> list[dict[str, Any]]:
        """Every ticket still remembered, ended ones too, oldest first."""
        with self._lock:
            self._tick()
            admin = _Principal("local", None, "admin")
            rows = sorted(self._tickets.values(), key=lambda t: t.seq)
            return [self._operation(t, admin) for t in rows if not t.direct]

    def wait_for(self, predicate: Callable[[], Any], timeout_s: float = 5.0) -> Any:
        """Poll ``predicate()`` until it is truthy; return that value or raise ``TimeoutError``."""
        deadline = time.monotonic() + timeout_s
        while True:
            value = predicate()
            if value:
                return value
            if time.monotonic() >= deadline:
                raise TimeoutError(f"not true within {timeout_s} s")
            time.sleep(0.01)

    # -- clock, policy, events ----------------------------------------------------------

    def _now(self) -> float:
        return self._wall0 + (time.monotonic() - self._mono0) + self._offset

    def _setting(self, name: str) -> float:
        value = (self._policy.get("settings") or {}).get(name)
        if isinstance(value, int | float) and not isinstance(value, bool):
            return float(value)
        return float(_SETTINGS[name])

    def _flag(self, name: str, default: bool) -> bool:
        value = (self._policy.get("settings") or {}).get(name)
        return value if isinstance(value, bool) else default

    def _duration(self, name: str) -> float:
        return self._setting(name) / self.speed

    def _left(self, deadline: float | None) -> float | None:
        return None if deadline is None else round(max(0.0, deadline - self._now()), 3)

    def _new_id(self, prefix: str = "") -> str:
        return prefix + secrets.token_hex(6)

    def _tenant_row(self, name: str) -> dict[str, Any] | None:
        for row in self._policy.get("tenants", []):
            if row["name"] == name:
                return row
        return None

    def _tenant(self, name: str) -> dict[str, Any]:
        """A tenant's policy with role and schema defaults filled in."""
        row = self._tenant_row(name) or {}
        role = row.get("role")
        return {
            "default_priority": 3,
            "priority_ceiling": 3,
            "preemption": "opt_in" if role == "benchmark" else "notified",
            "idle_evict_after": 1800 if role == "interactive_chat" else None,
            "presence_rule": False,
            **row,
        }

    def _key_row(self, key_id: str | None) -> dict[str, Any] | None:
        if key_id is None:
            return None
        for row in self._policy.get("keys", []):
            if row["key_id"] == key_id:
                return row
        return None

    def _caller_tenant(self, who: _Principal, headers: Mapping[str, str], holder: str = "") -> str:
        label = (headers.get("x-sf-client") or "").strip().lower()
        row = self._key_row(who.key_id)
        allowed = tuple(row["tenants"]) if row else who.tenants
        if allowed:
            if label in allowed:
                return label
            default = row["default_tenant"] if row else who.default_tenant
            return default or allowed[0]
        for name in (label, holder.strip().lower()):
            if _is_tenant(name):
                return name
        return "local"

    def _present(self, tenant: str) -> bool:
        sign, until = self._presence.get(tenant, (None, 0.0))
        if sign is None:
            return False
        now = self._now()
        return now < max(until, sign + self._duration("presence_away_after_s"))

    def _override_for(
        self, kind: str, tenant: str, request_id: str | None, lease_id: str | None
    ) -> _Override | None:
        for override in self._overrides.values():
            target = override.doc.get("target") or {}
            if override.doc["kind"] != kind:
                continue
            if (
                target.get("tenant") == tenant
                or (request_id and target.get("request_id") == request_id)
                or (lease_id and target.get("lease_id") == lease_id)
            ):
                return override
        return None

    def _effective(
        self, spec: _Spec, request_id: str | None = None, lease_id: str | None = None
    ) -> tuple[int, str | None]:
        tenant = self._tenant(spec.tenant)
        value = self._requested(spec)
        clamped: str | None = None
        if not spec.fixed:
            if value < tenant["priority_ceiling"]:
                value, clamped = tenant["priority_ceiling"], "tenant_ceiling"
            if spec.key_cap is not None and value < spec.key_cap:
                value, clamped = spec.key_cap, "key_ceiling"
            if spec.on_behalf_of:
                other = self._tenant(spec.on_behalf_of)
                ceiling = other["priority_ceiling"]
                if other["presence_rule"] and not self._present(spec.on_behalf_of):
                    ceiling = 3
                if value < ceiling:
                    value, clamped = ceiling, "on_behalf_of"
            if tenant["presence_rule"] and not self._present(spec.tenant) and value < 3:
                value, clamped = 3, "presence"
        override = self._override_for("priority", spec.tenant, request_id, lease_id)
        if override is not None:
            value, clamped = override.doc["priority"], None
        return value, clamped

    def _requested(self, spec: _Spec) -> int:
        """The class asked for, else the default."""
        if spec.priority_requested is not None:
            return spec.priority_requested
        return 3 if spec.fixed else self._tenant(spec.tenant)["default_priority"]

    def _emit(
        self, name: str, subject: str | None, data: dict[str, Any], spec: _Spec | None = None
    ) -> None:
        self._version += 1
        if self.protocol == "vt.1":
            return
        self._event_id += 1
        event: dict[str, Any] = {
            "specversion": "1.0",
            "id": str(self._event_id),
            "source": "/studioforge/broker",
            "type": _EVENT_PREFIX + name,
            "time": _iso(self._now()),
            "datacontenttype": "application/json",
            "data": data,
        }
        if subject:
            event["subject"] = subject
        self._events.append((self._event_id, self._now(), event))
        del self._events[:-_MAX_EVENTS]
        if spec is not None and spec.callback is not None and not spec.callback.gone:
            self._outbox.put(("webhook", (spec.callback, event)))
        self._cond.notify_all()

    def _lease_event(self, name: str, lease: _Lease, **extra: Any) -> None:
        data = {
            "tenant": lease.spec.tenant,
            "priority": lease.priority,
            "devices": list(lease.devices),
            "lease_id": lease.id,
            "phase": lease.phase,
            **extra,
        }
        self._emit(name, f"leases/{lease.id}", data, lease.spec)

    def _request_event(self, name: str, ticket: _Ticket) -> None:
        if ticket.direct:
            return
        data = {
            "tenant": ticket.spec.tenant,
            "priority": ticket.priority,
            "request_id": ticket.id,
            "phase": ticket.phase,
            "position": ticket.position,
        }
        self._emit(name, f"requests/{ticket.id}", data, ticket.spec)

    def _record(self, actor: str, action: str, target: str, **change: Any) -> None:
        entry = {"at": self._now(), "actor": actor, "action": f"broker.{action}", "target": target}
        self._audit.append({**entry, **change})

    # -- background threads -------------------------------------------------------------

    def _ticker(self) -> None:
        while True:
            with self._lock:
                if self._closed:
                    return
                try:
                    self._tick()
                except Exception:  # noqa: BLE001 - keep ticking; a test reads .errors
                    self.errors.append(traceback.format_exc(limit=-3))
                self._cond.notify_all()
            time.sleep(0.02)

    def _sender(self) -> None:
        while True:
            item = self._outbox.get()
            if item is None:
                return
            kind, payload = item
            if kind == "webhook":
                self._send_webhook(*payload)
            else:
                self._send_vacate(*payload)

    def _post_loopback(self, url: str, body: bytes, headers: dict[str, str]) -> int:
        """One POST, no proxy, no redirect. 0 when there was no answer."""
        parts = urlsplit(url)
        kind = (
            http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        )
        path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        connection = kind(parts.hostname or "127.0.0.1", parts.port, timeout=2.0)
        try:
            connection.request("POST", path, body, headers)
            return connection.getresponse().status
        except (OSError, http.client.HTTPException, ValueError):
            return 0
        finally:
            connection.close()

    def _send_webhook(self, callback: _Callback, event: dict[str, Any]) -> None:
        if callback.gone:
            return
        body = json.dumps(event).encode()
        message_id = f"evt_{event['id']}"
        stamp = str(int(time.time()))
        signed = f"{message_id}.{stamp}.".encode() + body
        digest = base64.b64encode(hmac.new(callback.key, signed, hashlib.sha256).digest()).decode()
        headers = {
            "Content-Type": "application/json",
            "webhook-id": message_id,
            "webhook-timestamp": stamp,
            "webhook-signature": f"v1,{digest}",
        }
        if self._post_loopback(callback.url, body, headers) == 410:
            callback.gone = True

    def _send_vacate(self, lease_id: str, url: str, token: str, body: dict[str, Any]) -> None:
        headers = {
            "Content-Type": "application/json",
            "X-SF-Vacate-Token": token,
            "X-SF-Lease-Id": lease_id,
        }
        status = self._post_loopback(url, json.dumps(body).encode(), headers)
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None or not lease.standing:
                return
            lease.vacate_delivery_status = str(status or "unreachable")
            if 200 <= status < 300:
                lease.vacate_delivery = "delivered"
                return
            lease.vacate_delivery = "failed"
            now = self._now()
            lease.vacate_deadline = min(lease.vacate_deadline or now, now)
            lease.vacate_reask_at = now + _VACATE_WINDOW_S / self.speed
            notice = lease.preemption
            if notice is not None and not notice.forced and notice.reason_code != "term_ended":
                notice.deadline = now
            self._version += 1

    def _ask_to_vacate(self, lease: _Lease, requester: str, priority: int) -> None:
        now = self._now()
        if lease.vacate_deadline is not None and now < (lease.vacate_reask_at or 0.0):
            return
        window = _VACATE_WINDOW_S / self.speed
        lease.vacate_requested_at = now
        lease.vacate_requested_by = requester
        lease.vacate_deadline = now + window
        lease.vacate_reask_at = now + 2 * window
        lease.vacate_delivery = lease.vacate_delivery_status = None
        self._version += 1
        body = {
            "lease_id": lease.id,
            "devices": list(lease.devices),
            "requester": requester,
            "requester_priority": priority,
            "deadline_s": window,
            "deadline_at": now + window,
        }
        spec = lease.spec
        assert spec.vacate_url and spec.vacate_token
        self._outbox.put(("vacate", (lease.id, spec.vacate_url, spec.vacate_token, body)))
        if self.protocol == "vt.2" and lease.preemption is None:
            lease.preemption = _Notice(
                id=self._new_id("pr_"),
                reason_code="higher_priority",
                resource="gpu",
                devices=list(lease.devices),
                by_priority=priority,
                deadline=now + window,
                total_s=window,
                forced=False,
            )
            lease.phase = "preempting"
            self._notice_event(lease)

    def _vacating(self, lease: _Lease) -> bool:
        return lease.vacate_deadline is not None and self._now() < lease.vacate_deadline

    # -- leases -------------------------------------------------------------------------

    def _standing_leases(self) -> list[_Lease]:
        return [x for x in self._leases.values() if x.standing]

    def _standing(self, lease_id: str) -> _Lease:
        lease = self._leases.get(lease_id)
        if lease is None or not lease.standing:
            raise KeyError(f"no standing lease {lease_id}")
        return lease

    def _holders(self) -> dict[int, _Lease]:
        return {d: x for x in self._standing_leases() for d in x.devices}

    def _new_lease(self, spec: _Spec, devices: list[int], origin: float) -> _Lease:
        now = self._now()
        priority, clamped = self._effective(spec)
        lease = _Lease(
            id=self._new_id(),
            spec=spec,
            devices=devices,
            created_at=now,
            origin_at=origin,
            renewed_at=now,
            priority=priority,
            clamped_by=clamped,
            ttl_real=(spec.idle_ttl_s or 0.0) / self.speed,
        )
        self._leases[lease.id] = lease
        return lease

    def _preempt_mode(self, lease: _Lease) -> str:
        spec = lease.spec
        if "preempt_notice" in spec.caps:
            return "requeue"
        own_models = bool(spec.vacate_url and spec.model_ids)
        if own_models and self._tenant(spec.tenant)["preemption"] == "notified":
            return "unload"
        return "ask"

    def _notice(
        self,
        lease: _Lease,
        devices: list[int],
        reason_code: str,
        by_priority: int | None,
        *,
        grace_s: float | None = None,
    ) -> None:
        mode = self._preempt_mode(lease)
        forced = mode != "ask" and reason_code != "term_ended"
        # A forced notice replaces an asked one; nothing replaces a forced one.
        if lease.preemption is not None and (lease.preemption.forced or not forced):
            return
        if "shrink" not in lease.spec.caps:
            devices = list(lease.devices)
        if grace_s is None:
            grace_s = lease.spec.grace_s or self._setting("grace_default_s")
            if mode != "requeue" and lease.spec.vacate_url:
                grace_s = _VACATE_WINDOW_S
        total = grace_s / self.speed
        lease.preemption = _Notice(
            id=self._new_id("pr_"),
            reason_code=reason_code,
            resource="host_memory" if reason_code == "host_memory" else "gpu",
            devices=sorted(devices),
            by_priority=by_priority,
            deadline=self._now() + total,
            total_s=total,
            forced=forced,
        )
        lease.phase = "preempting"
        if mode != "requeue" and lease.spec.vacate_url and lease.spec.vacate_token:
            self._ask_to_vacate(lease, "studioforge", by_priority or 1)
        self._notice_event(lease)

    def _notice_event(self, lease: _Lease) -> None:
        notice = lease.preemption
        assert notice is not None
        self._lease_event(
            "lease.preempt_notice",
            lease,
            resource=notice.resource,
            reason_code=notice.reason_code,
            by_priority=notice.by_priority,
            deadline_in_s=round(max(0.0, notice.deadline - self._now()), 3),
        )

    def _end_lease(self, lease: _Lease, phase: str, end_reason: str) -> None:
        lease.ended_at = self._now()
        lease.phase = phase
        lease.end_reason = end_reason
        lease.claim_deadline = None
        lease.preemption = None
        if phase != "preempted":
            name = "lease.expired" if phase == "expired" else "lease.released"
            self._lease_event(name, lease, end_reason=end_reason)

    def _successor(self, lease: _Lease, *, claim_retry: bool = False) -> str | None:
        """Queue the same request again with its original time; its id."""
        if lease.spec.simulated:
            return None
        ticket = self._new_ticket(lease.spec, lease.origin_at)
        ticket.predecessor = lease.id
        ticket.claim_retry = claim_retry
        self._tickets[ticket.id] = ticket
        lease.successor = ticket.id
        self._request_event("request.queued", ticket)
        return ticket.id

    def _let_go(self, lease: _Lease, requeue: bool | None) -> str | None:
        """The holder gives the lease up (BROKER.md section 4, "Leaving in time")."""
        vt2 = self.protocol == "vt.2"
        if vt2 and lease.preemption is not None and self._preempt_mode(lease) == "requeue":
            self._end_lease(lease, "preempted", "preempted")
            successor = None if requeue is False else self._successor(lease)
            self._lease_event("lease.preempted", lease, successor_request=successor, forced=False)
            return successor
        again = vt2 and requeue is True
        self._end_lease(lease, "released", "yielded" if again else "released")
        return self._successor(lease) if again else None

    def _force_end(self, lease: _Lease) -> None:
        mode = self._preempt_mode(lease)
        if lease.spec.model_ids:
            self._record("broker", "forced_unload", f"leases/{lease.id}")
        self._end_lease(lease, "preempted", "preempted")
        successor = self._successor(lease) if mode == "requeue" else None
        self._lease_event("lease.preempted", lease, successor_request=successor, forced=True)

    def _state_word(self, lease: _Lease) -> str:
        if not lease.standing:
            return {"preempted": "vacating", "expired": "expiring"}.get(lease.phase, "idle")
        if lease.phase == "preempting" or self._vacating(lease):
            return "vacating"
        expires = lease.expires_at
        cap = 300.0 / self.speed
        ttl = None if expires is None else lease.ttl_real
        if expires is not None and expires - self._now() <= min(cap, lease.ttl_real * 0.25):
            return "expiring"
        idle = self._now() - lease.renewed_at
        return "idle" if idle >= (cap if ttl is None else min(cap, ttl * 0.5)) else "active"

    def _view(
        self, lease: _Lease, who: _Principal, *, extended: bool | None = None, reveal: bool = False
    ) -> dict[str, Any]:
        """The vt.1 record; on a vt.2 server (or ``extended``) with the added fields."""
        extended = self.protocol == "vt.2" if extended is None else extended
        spec = lease.spec
        now = self._now()
        mine = who.admin or spec.key_id == who.key_id
        hidden = extended and not mine
        expires = lease.expires_at
        left = None if expires is None or not lease.standing else max(0.0, expires - now)
        retry = None
        if left is not None:
            retry = max(1, int(min(left, _RETRY_CAP_S)))
        view: dict[str, Any] = {
            "id": lease.id,
            "devices": list(lease.devices),
            "holder": spec.holder,
            "model_ids": [] if hidden else list(spec.model_ids),
            "reason": "" if hidden else spec.reason,
            "priority": lease.priority,
            "created_at": lease.created_at,
            "last_activity_at": lease.renewed_at,
            "idle_ttl_s": spec.idle_ttl_s,
            "idle_s": round(max(0.0, now - lease.renewed_at)),
            "expires_at": expires,
            "state": self._state_word(lease),
            "holder_family": _family(spec.holder),
            "kind": _kind(spec.holder),
            "retry_after_s": retry,
            "vacate_registered": bool(spec.vacate_url),
            "vacate_requested_at": lease.vacate_requested_at,
            "vacate_requested_by": lease.vacate_requested_by,
            "vacate_deadline": lease.vacate_deadline,
            "vacate_reask_at": lease.vacate_reask_at,
            "vacate_delivery": lease.vacate_delivery,
            "vacate_delivery_status": lease.vacate_delivery_status,
            "restored_at": lease.restored_at,
            "instances": [],
            "holder_identity": spec.holder,
            "lease_duration_seconds": spec.idle_ttl_s,
            "acquire_time": lease.created_at,
            "renew_time": lease.renewed_at,
            "lease_transitions": 0,
            "allocation": {"devices": [{"index": d, "uuid": None} for d in lease.devices]},
            "lease_id": lease.id,
            "expires_in_s": None if left is None else round(left),
        }
        if reveal:
            view["vacate_url"] = spec.vacate_url
        if not extended:
            return view
        notice = lease.preemption
        guard = lease.guard_until if lease.guard_until and lease.guard_until > now else None
        view.update(
            placement={
                "claims": copy.deepcopy(lease.placed),
                "missing": list(lease.missing),
            },
            protocol=spec.protocol,
            tenant=spec.tenant,
            on_behalf_of=spec.on_behalf_of,
            phase=lease.phase,
            priority_class_name=_CLASS_NAMES[lease.priority],
            priority_requested=self._requested(spec),
            priority_clamped_by=lease.clamped_by,
            claim_in_s=self._left(lease.claim_deadline),
            host_memory_gib=spec.host_memory_gib,
            termination_grace_period_seconds=spec.grace_s or self._setting("grace_default_s"),
            preempt_mode=self._preempt_mode(lease),
            preemption=None if notice is None else self._notice_view(notice),
            no_preempt_until=guard,
            no_preempt_in_s=self._left(guard),
            term_ends_in_s=None,
            job_id=None if hidden else spec.job_id,
            usage_mismatch=False,
            ended_at=lease.ended_at,
            end_reason=lease.end_reason,
            successor_request=lease.successor,
            predecessor_lease=lease.predecessor,
            epoch=self._epoch,
            warnings=list(spec.warnings),
        )
        return view

    def _notice_view(self, notice: _Notice) -> dict[str, Any]:
        return {
            "id": notice.id,
            "reason_code": notice.reason_code,
            "resource": notice.resource,
            "devices": list(notice.devices),
            "by_priority": notice.by_priority,
            "deadline_at": notice.deadline,
            "deadline_in_s": self._left(notice.deadline),
            "at_deadline": "forced" if notice.forced else "asked",
        }

    # -- cards and placement ------------------------------------------------------------

    def _reservation(self, device: int) -> _Override | None:
        now = self._now()
        for override in self._overrides.values():
            doc = override.doc
            if doc["kind"] != "reserve_devices" or device not in doc["devices"]:
                continue
            if doc.get("from") is None or doc["from"] <= now:
                return override
        return None

    def _own_memory(self, device: int, pids: tuple[int, ...]) -> bool:
        """Whether what occupies this card is one of ``pids``."""
        return device in self._occupied and self._occupied[device][2] in pids

    def _barred(
        self,
        device: int,
        spec: _Spec,
        set_aside: Mapping[int, str],
        *,
        allow_occupied: bool = False,
    ) -> str | None:
        """Why ``spec`` cannot have this card, holders aside."""
        if not self._probe_healthy:
            return "probe_unhealthy"
        taken = device in self._occupied and not self._own_memory(device, spec.pids)
        if taken and not allow_occupied:
            return "occupied"
        override = self._reservation(device)
        if override is not None and override.doc["tenant"] != spec.tenant:
            return "reserved"
        if device in set_aside:
            return "set_aside"
        return None

    def _free_gib(self, device: int, pids: tuple[int, ...] = ()) -> float:
        used = 0.0
        if device in self._occupied and not self._own_memory(device, pids):
            used = self._occupied[device][0]
        return max(0.0, self.cards[device].total_gib - used)

    def _assign(
        self,
        claims: list[dict[str, Any]],
        cost: Mapping[int, tuple[float, ...]],
        pids: tuple[int, ...] = (),
    ) -> dict[str, list[int]] | None:
        """Give every claim cards out of ``cost`` (cheapest first), or nothing."""
        taken: set[int] = set()
        out: dict[str, list[int]] = {}
        order = sorted(claims, key=lambda c: (not c.get("devices"), not c.get("class_key")))
        for claim in order:
            if claim.get("devices"):
                chosen = list(claim["devices"])
                if any(d not in cost or d in taken for d in chosen):
                    return None
            else:
                count = claim.get("count") or 1
                prefer = list(claim.get("prefer") or [])
                groups: dict[str, list[int]] = {}
                for d in cost:
                    card = self.cards[d]
                    if d in taken or d in (claim.get("avoid") or []):
                        continue
                    if claim.get("class_key") not in (None, card.class_key):
                        continue
                    if self._free_gib(d, pids) < (claim.get("min_free_gib") or 0):
                        continue
                    groups.setdefault(card.class_key, []).append(d)

                def rank(d: int, prefer: list[int] = prefer) -> tuple[Any, ...]:
                    wish = prefer.index(d) if d in prefer else len(prefer)
                    return (cost[d], wish, -self._free_gib(d, pids), d)

                options = [sorted(g, key=rank)[:count] for g in groups.values() if len(g) >= count]
                if not options:
                    return None
                chosen = min(options, key=lambda g: [rank(d) for d in g])
            taken.update(chosen)
            out[claim["name"]] = chosen
        return out

    def _satisfiable(self, claims: list[dict[str, Any]]) -> bool:
        probe = [{**c, "min_free_gib": 0} for c in claims if not c.get("optional")]
        if any((c.get("min_free_gib") or 0) > self._largest(c) for c in claims):
            return False
        return self._assign(probe, dict.fromkeys(self.cards, (0,))) is not None

    def _largest(self, claim: dict[str, Any]) -> float:
        sizes = [
            c.total_gib
            for c in self.cards.values()
            if claim.get("class_key") in (None, c.class_key)
        ]
        return max(sizes, default=0.0)

    def _memory_available(self) -> float:
        unused = sum(
            x.spec.host_memory_gib or 0.0
            for x in self._standing_leases()
            if x.claim_deadline is not None
        )
        return self._commit_free - unused - self._setting("host_reserve_gib")

    def _level(self) -> str:
        for level in ("critical", "short", "low"):
            if self._commit_free < self._setting(f"host_{level}_gib"):
                return level
        return "ok"

    def _memory_blocks(self, spec: _Spec, priority: int) -> bool:
        if not spec.host_memory_gib:
            return False
        level = self._level()
        if level in ("critical", "short") and priority >= 2:
            return True
        if level == "low" and priority >= 3:
            return True
        return spec.host_memory_gib > self._memory_available()

    def _paused(self, tenant: str) -> bool:
        return self._override_for("pause_tenant", tenant, None, None) is not None

    # -- the scheduler ------------------------------------------------------------------

    def _tick(self) -> None:
        now = self._now()
        for override in list(self._overrides.values()):
            until = override.doc.get("until")
            if until is not None and until <= now:
                del self._overrides[override.id]
                self._version += 1
        for lease in self._standing_leases():
            self._tick_lease(lease, now)
        if self.protocol == "vt.2":
            self._tick_memory()
            for ticket in [t for t in self._tickets.values() if not t.done]:
                self._tick_ticket(ticket, now)
            self._schedule(now)
        self._prune(now)

    def _tick_lease(self, lease: _Lease, now: float) -> None:
        priority, clamped = self._effective(lease.spec, lease_id=lease.id)
        if (priority, clamped) != (lease.priority, lease.clamped_by):
            lease.priority, lease.clamped_by = priority, clamped
            self._version += 1
        notice = lease.preemption
        if lease.claim_deadline is not None and now >= lease.claim_deadline:
            self._end_lease(lease, "expired", "claim_missed")
            if not lease.claim_retry:
                self._successor(lease, claim_retry=True)
        elif notice is not None and notice.forced and now >= notice.deadline:
            self._force_end(lease)
        elif lease.expires_at is not None and now >= lease.expires_at:
            self._end_lease(lease, "expired", "ttl_expired")
        elif notice is not None and now >= notice.deadline:
            # An asked notice nobody followed: a term stays, a vt.1 window is over.
            if not notice.forced and notice.reason_code != "term_ended":
                lease.preemption = None
                lease.phase = "active" if lease.claim_deadline is None else "pending_claim"
                self._version += 1

    def _tick_memory(self) -> None:
        level = self._level()
        if level != self._memory_level:
            self._memory_level = level
            if level != "ok":
                self._emit("host_memory.low", None, {"level": level, "resource": "host_memory"})
        if level != "critical":
            return
        leases = self._standing_leases()
        if any(x.preemption and x.preemption.resource == "host_memory" for x in leases):
            return
        victims = [
            x
            for x in leases
            if x.priority >= 2 and x.preemption is None and self._preempt_mode(x) == "requeue"
        ]
        if victims:
            worst = max(victims, key=lambda x: (x.priority, x.spec.host_memory_gib or 0.0))
            self._notice(worst, list(worst.devices), "host_memory", None)

    def _tick_ticket(self, ticket: _Ticket, now: float) -> None:
        priority, clamped = self._effective(ticket.spec, request_id=ticket.id)
        if (priority, clamped) != (ticket.priority, ticket.clamped_by):
            ticket.priority, ticket.clamped_by = priority, clamped
            self._request_event("request.updated", ticket)
        spec = ticket.spec
        watched = (spec.callback is not None and not spec.callback.gone) or (
            spec.key_id in self._streams.values()
        )
        if watched:
            ticket.asked_at = now
        if (
            now - ticket.queued_at >= spec.max_wait_s / self.speed
            or now - ticket.asked_at >= self._duration("request_keepalive_s")
        ):
            self._end_ticket(ticket, "expired", "request_expired")

    def _end_ticket(self, ticket: _Ticket, phase: str, error: str) -> None:
        ticket.phase = phase
        ticket.error = error
        ticket.ended_at = self._now()
        ticket.position = None
        ticket.blocked_by = []
        self._request_event("request.ended", ticket)

    def _rank(self, ticket: _Ticket) -> tuple[Any, ...]:
        boost = self._override_for("outrank_all", ticket.spec.tenant, ticket.id, None)
        return (0 if boost else 1, ticket.priority, ticket.created_at, ticket.seq)

    def _schedule(self, now: float) -> None:
        waiting = sorted((t for t in self._tickets.values() if not t.done), key=self._rank)
        set_aside: dict[int, str] = {}
        self._reservation_notices()
        for ticket in waiting:
            phase = self._place(ticket, set_aside, now)
            if phase is not None and phase != ticket.phase:
                ticket.phase = phase
                self._request_event("request.updated", ticket)
        self._set_aside = set_aside
        ahead: dict[str, int] = {"1": 0, "2": 0, "3": 0}
        position = 0
        for ticket in waiting:
            if ticket.done:
                continue
            position += 1
            if (ticket.position, ticket.ahead) != (position, ahead):
                ticket.position, ticket.ahead = position, dict(ahead)
                self._version += 1
            ahead[str(ticket.priority)] += 1

    def _reservation_notices(self) -> None:
        for override in self._overrides.values():
            doc = override.doc
            if doc["kind"] != "reserve_devices" or not doc.get("preempt"):
                continue
            if doc.get("from") is not None and doc["from"] > self._now():
                continue
            for lease in self._standing_leases():
                cards = sorted(set(lease.devices) & set(doc["devices"]))
                asked = f"{override.id}:{lease.id}"
                if not cards or lease.spec.tenant == doc["tenant"]:
                    continue
                if lease.preemption is None and asked not in doc.setdefault("_asked", set()):
                    doc["_asked"].add(asked)
                    self._notice(lease, cards, "reservation", None)

    def _place(self, ticket: _Ticket, set_aside: dict[int, str], now: float) -> str | None:
        """Grant ``ticket``, start freeing cards for it, or say what is in the way."""
        spec = ticket.spec
        if self._paused(spec.tenant):
            return self._blocked(ticket, [{"code": "tenant_paused", "tenant": spec.tenant}])
        if not self._probe_healthy:
            return self._blocked(
                ticket, [{"code": "probe_unhealthy", "devices": sorted(self.cards)}]
            )
        if self._memory_blocks(spec, ticket.priority):
            return self._blocked(ticket, [{"code": "host_memory"}])
        required = [c for c in spec.claims if not c.get("optional")]
        holders = self._holders()
        usable = [d for d in self.cards if not self._barred(d, spec, set_aside)]
        cost: dict[int, tuple[float, ...]] = {d: (0, 0, 0) for d in usable if d not in holders}
        given = self._assign(required, cost, spec.pids)
        if given is not None:
            self._grant(ticket, given, set_aside)
            return None

        boost = self._override_for("outrank_all", spec.tenant, ticket.id, None) is not None
        victims: set[int] = set()
        for d in usable:
            lease = holders.get(d)
            if lease is None:
                continue
            notice = lease.preemption
            if notice is not None and notice.forced:
                if d in notice.devices:
                    cost[d] = (1, 0, 0)
            elif self._may_cut(lease, ticket.priority, boost, now):
                cost[d] = (2, -lease.priority, -lease.created_at)
                victims.add(d)
        given = self._assign(required, cost, spec.pids)
        if given is None:
            self._ask_holders(ticket, holders)
            return self._blocked(ticket, self._explain(ticket, set_aside, holders))
        chosen = sorted(d for cards in given.values() for d in cards)
        cut: dict[str, list[int]] = {}
        for d in chosen:
            if d in victims:
                cut.setdefault(holders[d].id, []).append(d)
        if cut and now < self._settle_until:
            settled = self._settle_until
            entry = {"code": "settling", "until": settled, "until_in_s": self._left(settled)}
            return self._blocked(ticket, [entry])
        reason = "owner_override" if boost else "higher_priority"
        for lease_id, cards in cut.items():
            self._notice(self._leases[lease_id], cards, reason, ticket.priority)
        blocked = []
        for lease_id in sorted({holders[d].id for d in chosen if d in holders}):
            lease = self._leases[lease_id]
            until = lease.preemption.deadline if lease.preemption else None
            blocked.append(
                self._held("held", lease, sorted(set(chosen) & set(lease.devices)), until)
            )
        for d in chosen:
            set_aside[d] = ticket.id
        self._blocked(ticket, blocked)
        return "preparing"

    def _may_cut(self, lease: _Lease, priority: int, boost: bool, now: float) -> bool:
        if self._preempt_mode(lease) == "ask":
            return False
        if boost:
            return self._override_for("outrank_all", lease.spec.tenant, None, lease.id) is None
        if lease.priority <= priority:
            return False
        if lease.guard_until is not None and now < lease.guard_until:
            return False
        return priority == 1 or now - lease.created_at >= self._duration("min_runtime_s")

    def _ask_holders(self, ticket: _Ticket, holders: Mapping[int, _Lease]) -> None:
        for lease in {x.id: x for x in holders.values()}.values():
            spec = lease.spec
            if (
                self._preempt_mode(lease) == "ask"
                and spec.vacate_url
                and spec.vacate_token
                and lease.priority > ticket.priority
            ):
                self._ask_to_vacate(lease, ticket.spec.holder, ticket.priority)

    def _held(
        self, code: str, lease: _Lease, devices: list[int], until: float | None
    ) -> dict[str, Any]:
        return {
            "code": code,
            "devices": devices,
            "tenant": lease.spec.tenant,
            "priority": lease.priority,
            "until": until,
            "until_in_s": self._left(until),
        }

    def _explain(
        self, ticket: _Ticket, set_aside: Mapping[int, str], holders: Mapping[int, _Lease]
    ) -> list[dict[str, Any]]:
        plain: dict[str, list[int]] = {}
        out: list[dict[str, Any]] = []
        leased: dict[str, list[int]] = {}
        claims = [c for c in ticket.spec.claims if not c.get("optional")]
        for d, card in sorted(self.cards.items()):
            if not any(
                d in c["devices"]
                if c.get("devices")
                else c.get("class_key") in (None, card.class_key)
                for c in claims
            ):
                continue
            why = self._barred(d, ticket.spec, set_aside)
            if d in holders and why != "occupied":
                leased.setdefault(holders[d].id, []).append(d)
            elif why:
                plain.setdefault(why, []).append(d)
        for code, devices in plain.items():
            entry: dict[str, Any] = {"code": code, "devices": devices}
            if code == "reserved":
                override = self._reservation(devices[0])
                until = override.doc.get("until") if override else None
                entry.update(until=until, until_in_s=self._left(until))
            out.append(entry)
        for lease_id, devices in leased.items():
            lease = self._leases[lease_id]
            guard = lease.guard_until
            if guard is not None and guard > self._now() and lease.priority > ticket.priority:
                out.append(self._held("guarded", lease, devices, guard))
            else:
                until = lease.preemption.deadline if lease.preemption else None
                out.append(self._held("held", lease, devices, until))
        return out or [{"code": "no_fit"}]

    def _blocked(self, ticket: _Ticket, entries: list[dict[str, Any]]) -> str:
        def key(rows: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
            return [(r["code"], r.get("devices"), r.get("tenant"), r.get("priority")) for r in rows]

        if key(entries) != key(ticket.blocked_by):
            self._version += 1
        ticket.blocked_by = entries
        return "queued"

    def _grant(
        self, ticket: _Ticket, given: dict[str, list[int]], set_aside: Mapping[int, str]
    ) -> None:
        spec = ticket.spec
        holders = self._holders()
        taken = {d for cards in given.values() for d in cards}
        free = {
            d: (0,)
            for d in self.cards
            if d not in holders and d not in taken and not self._barred(d, spec, set_aside)
        }
        missing: list[str] = []
        for claim in (c for c in spec.claims if c.get("optional")):
            extra = self._assign([claim], free, spec.pids)
            if extra is None:
                missing.append(claim["name"])
                continue
            given.update(extra)
            for d in extra[claim["name"]]:
                free.pop(d)
        devices = sorted(d for cards in given.values() for d in cards)
        lease = self._new_lease(spec, devices, ticket.created_at)
        lease.priority, lease.clamped_by = ticket.priority, ticket.clamped_by
        lease.predecessor = ticket.predecessor
        lease.claim_retry = ticket.claim_retry
        lease.missing = missing
        lease.placed = [
            {
                "name": c["name"],
                "devices": sorted(given[c["name"]]),
                "optional": bool(c.get("optional")),
                "mode": "exclusive",
            }
            for c in spec.claims
            if c["name"] in given
        ]
        ticket.phase = "granted"
        ticket.lease = lease
        ticket.ended_at = self._now()
        ticket.position = None
        ticket.blocked_by = []
        extra_data: dict[str, Any] = {}
        if not ticket.direct:
            lease.phase = "pending_claim"
            lease.claim_deadline = self._now() + self._duration("claim_s")
            extra_data = {
                "request_id": ticket.id,
                "claim_in_s": round(self._duration("claim_s"), 3),
            }
        self._lease_event("lease.granted", lease, **extra_data)

    def _prune(self, now: float) -> None:
        for lease_id, lease in list(self._leases.items()):
            if lease.ended_at is not None and now - lease.ended_at > _KEEP_LEASES_S / self.speed:
                del self._leases[lease_id]
        for ticket_id, ticket in list(self._tickets.items()):
            if ticket.ended_at is not None and now - ticket.ended_at > _KEEP_TICKETS_S / self.speed:
                del self._tickets[ticket_id]
        while self._events and now - self._events[0][1] > _KEEP_EVENTS_S / self.speed:
            del self._events[0]
        for key, entry in list(self._idempotency.items()):
            if now - entry["at"] > 86400.0 / self.speed:
                del self._idempotency[key]

    # -- requests, as answered ----------------------------------------------------------

    def _new_ticket(self, spec: _Spec, created_at: float) -> _Ticket:
        self._seq += 1
        now = self._now()
        priority, clamped = self._effective(spec)
        return _Ticket(
            id=self._new_id("rq_"),
            spec=spec,
            created_at=created_at,
            queued_at=now,
            asked_at=now,
            priority=priority,
            clamped_by=clamped,
            seq=self._seq,
        )

    def _operation(self, ticket: _Ticket, who: _Principal) -> dict[str, Any]:
        spec = ticket.spec
        now = self._now()
        mine = spec.key_id == who.key_id
        expires = None
        if not ticket.done:
            expires = min(
                ticket.queued_at + spec.max_wait_s / self.speed,
                ticket.asked_at + self._duration("request_keepalive_s"),
            )
        metadata = {
            "phase": ticket.phase,
            "tenant": spec.tenant,
            "on_behalf_of": spec.on_behalf_of,
            "priority": ticket.priority,
            "priority_class_name": _CLASS_NAMES[ticket.priority],
            "priority_requested": self._requested(spec),
            "priority_clamped_by": ticket.clamped_by,
            "position": ticket.position,
            "ahead_of_you": dict(ticket.ahead),
            "created_at": ticket.created_at,
            "age_s": round(max(0.0, now - ticket.created_at), 3),
            "aged": False,
            "reserved": False,
            "estimated_wait_s": None,
            "estimate_quality": None,
            "blocked_by": [
                {**b, "until_in_s": self._left(b["until"])} if "until" in b else dict(b)
                for b in ticket.blocked_by
            ],
            "expires_in_s": self._left(expires),
            "job_id": spec.job_id if mine or who.admin else None,
            "predecessor_lease": ticket.predecessor,
            "successor_request": ticket.lease.successor if ticket.lease else None,
            "mine": mine,
            "warnings": list(spec.warnings),
        }
        body: dict[str, Any] = {
            "name": f"requests/{ticket.id}",
            "done": ticket.done,
            "metadata": metadata,
        }
        if ticket.lease is not None:
            body["response"] = {"lease": self._view(ticket.lease, who)}
        elif ticket.error:
            message = ticket.error.replace("_", " ")
            body["error"] = {"code": ticket.error, "message": message}
        return body

    # -- dispatch -----------------------------------------------------------------------

    def _dispatch(
        self, method: str, target: str, headers: dict[str, str], raw: bytes
    ) -> _Reply | Callable[[_Handler], None]:
        parts = urlsplit(target)
        path = parts.path.rstrip("/") or "/"
        query = dict(parse_qsl(parts.query, keep_blank_values=True))
        try:
            body: Any = json.loads(raw) if raw else None
            unparsed = False
        except (ValueError, RecursionError):
            body, unparsed = None, True
        is_broker = path.startswith("/api/broker/")
        with self._cond:
            self._note_call(method, path, query, headers, body, raw if unparsed else b"")
            try:
                if unparsed:
                    raise _bad("the body is not JSON")
                self._tick()
                return self._route(method, path, query, headers, body)
            except _Refuse as exc:
                return self._error(exc, path, headers, is_broker)
            except Exception:  # noqa: BLE001 - a bug in the fake is a 500, and visible in .errors
                self.errors.append(traceback.format_exc(limit=-3))
                return _Reply(500, {"detail": "the fake broker failed; see FakeBroker.errors"})

    def _scrub(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {
                k: _REDACTED if str(k).lower() in _SECRET_FIELDS else self._scrub(v)
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [self._scrub(v) for v in value]
        if isinstance(value, str):
            digest = hashlib.sha256(value.encode(errors="replace")).digest()
            if "whsec_" in value or (self._keys and digest in self._keys):
                return _REDACTED
            return re.sub(r"(://)[^/@\s]+@", rf"\1{_REDACTED}@", value)
        return value

    def _note_call(
        self,
        method: str,
        path: str,
        query: Mapping[str, str],
        headers: Mapping[str, str],
        body: Any,
        unparsed: bytes,
    ) -> None:
        if query:
            path += "?" + "&".join(
                f"{k}={_REDACTED if k.lower() in _QUERY_CREDENTIALS else self._scrub(v)}"
                for k, v in query.items()
            )
        seen = {
            k: _REDACTED if k in _SECRET_HEADERS else self._scrub(v) for k, v in headers.items()
        }
        kept = f"<not JSON, {len(unparsed)} bytes>" if unparsed else self._scrub(body)
        self._calls.append(Call(method, path, seen, kept))

    def _error(
        self, exc: _Refuse, path: str, headers: Mapping[str, str], is_broker: bool
    ) -> _Reply:
        extra_headers: dict[str, str] = {}
        if exc.retry_after is not None:
            extra_headers["Retry-After"] = str(max(1, int(exc.retry_after)))
        error: dict[str, Any] = {
            "message": exc.message,
            "type": "invalid_request_error" if exc.status < 500 else "server_error",
            "code": exc.code,
            "param": exc.param,
        }
        if exc.details:
            error["studioforge"] = exc.details
        problem = self.protocol == "vt.2" and (
            is_broker or "application/problem+json" in headers.get("accept", "")
        )
        if not problem:
            body = {"error": error, **exc.extra}
            return _Reply(exc.status, body, extra_headers)
        body = {
            "type": f"urn:studioforge:error:{exc.code}",
            "title": exc.code.replace("_", " "),
            "status": exc.status,
            "detail": exc.message,
            "instance": path,
            "code": exc.code,
            "error": error,
            **exc.extra,
        }
        if exc.param:
            body["param"] = exc.param
        if exc.details:
            body["studioforge"] = exc.details
        if exc.retry_after is not None:
            body["retry_after_s"] = exc.retry_after
        return _Reply(exc.status, body, extra_headers, "application/problem+json")

    def _authenticate(self, headers: Mapping[str, str], need: str) -> _Principal:
        if self._keys is None:
            return _Principal("local", None, "admin")
        presented = headers.get("x-api-key", "")
        scheme, _, value = headers.get("authorization", "").partition(" ")
        if scheme.lower() == "bearer" and value.strip():
            presented = value.strip()
        if not presented:
            code = "invalid_api_key" if self.protocol == "vt.1" else "missing_api_key"
            raise _Refuse(401, code, "An API key is required.")
        key = self._keys.get(hashlib.sha256(presented.encode(errors="replace")).digest())
        if key is None:
            raise _Refuse(401, "invalid_api_key", "Incorrect API key provided.")
        tenants = tuple(key.tenants) if key.tenants else None
        who = _Principal("key", key.id, key.scope, tenants, key.default_tenant)
        if not who.allows(need):
            raise _Refuse(
                403,
                "permission_denied",
                f"This credential's scope ({who.scope}) is not enough; it needs {need}.",
                details={"scope": who.scope, "needed": need},
            )
        return who

    def _route(
        self,
        method: str,
        path: str,
        query: Mapping[str, str],
        headers: Mapping[str, str],
        body: Any,
    ) -> _Reply | Callable[[_Handler], None]:
        parts = path.strip("/").split("/")
        vt2 = self.protocol == "vt.2"
        if vt2 and any(name.lower() in _QUERY_CREDENTIALS for name in query):
            raise _bad("a credential in the URL is refused", code="credential_in_query")
        not_found = _Reply(404, {"detail": "Not Found"})
        not_allowed = _Reply(405, {"detail": "Method Not Allowed"})
        if parts == ["api", "capabilities"]:
            if method != "GET":
                return not_allowed
            if str(query.get("brief", "")).lower() not in ("1", "true"):
                self._authenticate(headers, "read")
            return _Reply(200, self._capabilities())
        if parts[:2] == ["api", "leases"]:
            return self._route_leases(method, parts[2:], query, headers, body)
        if parts[:3] != ["api", "broker", "v1"] or not vt2 or len(parts) < 4:
            return not_found
        name, rest = parts[3], parts[4:]
        #: route -> {method: scope needed}
        table: dict[tuple[str, int], dict[str, str]] = {
            ("whoami", 0): {"GET": "read"},
            ("state", 0): {"GET": "read"},
            ("requests", 0): {"GET": "read"},
            ("requests", 1): {"GET": "read", "PATCH": "inference", "DELETE": "inference"},
            ("events", 0): {"GET": "read"},
            ("presence", 0): {"PUT": "inference"},
            ("tenants", 0): {"GET": "read"},
            ("tenants", 1): {"PATCH": "admin"},
            ("policy", 0): {"GET": "admin", "PUT": "admin"},
            ("keys", 2): {"GET": "admin", "PUT": "admin"},
            ("overrides", 0): {"GET": "read", "POST": "admin"},
            ("overrides", 1): {"DELETE": "admin"},
            ("preemptions", 0): {"POST": "admin"},
            ("audit", 0): {"GET": "admin"},
        }
        methods = table.get((name, len(rest)))
        if methods is None or (name == "keys" and rest[1] != "policy"):
            return not_found
        if method not in methods:
            return not_allowed
        who = self._authenticate(headers, methods[method])
        if name == "whoami":
            return _Reply(200, self._whoami(who, headers))
        if name == "state":
            tag = f'"{self._epoch}-{self._version}"'
            if headers.get("if-none-match") == tag:
                return _Reply(304, headers={"ETag": tag})
            return _Reply(200, self._state(who), {"ETag": tag})
        if name == "requests":
            if rest:
                return self._one_request(method, rest[0], query, who, body)
            waiting = sorted((t for t in self._tickets.values() if not t.done), key=self._rank)
            rows = [self._operation(t, who) for t in waiting]
            return _Reply(200, {"requests": rows, "count": len(rows)})
        if name == "events":
            return self._open_stream(headers, who)
        if name == "presence":
            return self._put_presence(who, headers, body)
        if name == "tenants":
            if rest:
                return self._patch_tenant(who, rest[0], body)
            rows = copy.deepcopy(self._policy.get("tenants", []))
            return _Reply(200, {"tenants": rows, "count": len(rows)})
        if name == "policy":
            if method == "PUT":
                _check_policy(body)
                self._record(who.actor, "policy_changed", "policy")
                self._policy = copy.deepcopy(body)
                self._emit("policy.changed", None, {})
                self._tick()
            return _Reply(200, copy.deepcopy(self._policy))
        if name == "keys":
            return self._key_policy(method, rest[0], who, body)
        if name == "overrides":
            if rest:
                return self._delete_override(rest[0], who)
            if method == "POST":
                return self._idempotent(
                    who,
                    "POST overrides",
                    headers,
                    body,
                    lambda: self._create_override(who, body),
                )
            rows = [self._override_view(o, who) for o in self._overrides.values()]
            return _Reply(200, {"overrides": rows, "count": len(rows)})
        if name == "preemptions":
            return self._preempt_by_hand(who, body)
        try:
            limit = min(1000, max(1, int(query.get("limit", 100))))
        except ValueError:
            raise _bad("limit is a number", "limit") from None
        entries = self._audit[::-1][:limit]
        return _Reply(200, {"entries": entries, "count": len(entries)})

    def _capabilities(self) -> dict[str, Any]:
        features = list(_VT1_FEATURES)
        if self.protocol == "vt.2":
            features += _VT2_FEATURES
        return {
            "product": "StudioForge",
            "version": "0.0.0-fake",
            "implemented": {
                "latest_decision": "D97",
                "features": sorted(features),
                "decisions": [f"D{n}" for n in range(1, 98)],
                "feature_decisions": {},
            },
        }

    def _idempotent(
        self,
        who: _Principal,
        route: str,
        headers: Mapping[str, str],
        body: Any,
        run: Callable[[], _Reply],
    ) -> _Reply:
        key = headers.get("idempotency-key")
        if self.protocol == "vt.1" or not key:
            return run()
        slot = (who.key_id, route, key)
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        entry = self._idempotency.get(slot)
        if entry is not None:
            if entry["digest"] != digest:
                raise _Refuse(422, "idempotency_mismatch", "that key was used with another body")
            if entry["reply"] is None:
                raise _Refuse(409, "idempotency_in_progress", "still being answered", retry_after=1)
            return copy.deepcopy(entry["reply"])
        entry = self._idempotency[slot] = {"digest": digest, "reply": None, "at": self._now()}
        try:
            reply = run()
        except BaseException:
            # A refusal is not kept: asking again may well succeed.
            self._idempotency.pop(slot, None)
            raise
        entry["reply"] = copy.deepcopy(reply)
        return reply

    # -- /api/leases --------------------------------------------------------------------

    def _route_leases(
        self,
        method: str,
        rest: list[str],
        query: Mapping[str, str],
        headers: Mapping[str, str],
        body: Any,
    ) -> _Reply:
        vt2 = self.protocol == "vt.2"
        not_allowed = _Reply(405, {"detail": "Method Not Allowed"})
        if not rest:
            if method == "GET":
                who = self._authenticate(headers, "read")
                rows = [self._view(x, who, reveal=who.admin) for x in self._standing_leases()]
                listing: dict[str, Any] = {"leases": rows, "count": len(rows)}
                listing["deprecated_fields"] = list(_DEPRECATED)
                return _Reply(200, listing)
            if method == "POST":
                who = self._authenticate(headers, "inference")
                return self._idempotent(
                    who,
                    "POST leases",
                    headers,
                    body,
                    lambda: self._acquire(who, headers, body),
                )
            return not_allowed
        lease_id = rest[0]
        touch = rest[1:] == ["touch"]
        if rest[1:] and not touch:
            return _Reply(404, {"detail": "Not Found"})
        if touch and method != "POST":
            return not_allowed
        if not touch and method not in (("GET", "PATCH", "DELETE") if vt2 else ("PATCH", "DELETE")):
            return not_allowed
        who = self._authenticate(headers, "read" if method == "GET" else "inference")
        lease = self._leases.get(lease_id)
        if method == "GET":
            if lease is None:
                raise self._no_lease(lease_id)
            return _Reply(200, self._view(lease, who, reveal=who.admin))
        if method == "PATCH":
            self._check_patch(body)
        if lease is None:
            raise self._no_lease(lease_id)
        if not who.admin and lease.spec.key_id != who.key_id:
            code = (
                "not_your_lease" if vt2 and lease.spec.protocol == "vt.2" else "permission_denied"
            )
            raise _Refuse(403, code, f"lease {lease_id} was not created by this API key")
        if not lease.standing:
            raise self._gone(lease, method)
        if method == "DELETE":
            return self._release(lease, who, self._requeue_wish(query))
        if method == "PATCH":
            self._apply_patch(lease, body)
        lease.renewed_at = self._now()
        self._claim(lease)
        self._tick()
        reply = _Reply(200, self._view(lease, who))
        if touch:
            reply.headers = {
                "Deprecation": "@1794182400",
                "Link": '<docs/MIGRATION.md>; rel="deprecation"',
            }
        return reply

    def _claim(self, lease: _Lease) -> bool:
        if lease.claim_deadline is None:
            return False
        lease.claim_deadline = None
        if lease.phase == "pending_claim":
            lease.phase = "active"
        self._version += 1
        return True

    def _no_lease(self, lease_id: str) -> _Refuse:
        message = f"no lease '{lease_id}'; GET /api/leases lists the standing ones"
        return _Refuse(404, "lease_not_found", message, param="lease_id")

    def _gone(self, lease: _Lease, method: str) -> _Refuse:
        if self.protocol == "vt.1" or lease.spec.protocol != "vt.2":
            return self._no_lease(lease.id)
        extra = {"phase": lease.phase, "successor_request": lease.successor}
        if lease.phase == "preempted" and method != "DELETE":
            return _Refuse(
                503,
                "preempted",
                f"lease {lease.id} was preempted",
                retry_after=5,
                extra=extra,
                details=dict(extra),
            )
        refusal = self._no_lease(lease.id)
        refusal.extra, refusal.details = extra, dict(extra)
        return refusal

    def _check_patch(self, body: Any) -> None:
        if not isinstance(body, dict):
            raise _bad("send a JSON object", "body")
        if self.protocol == "vt.1":
            if "renew_time" not in body:
                raise _bad('send {"renew_time": "<now>"} to renew this lease', "renew_time")
            unknown = sorted(set(body) - {"renew_time"})
            if unknown:
                raise _bad(f"not changeable here: {', '.join(unknown)}", unknown[0])
            return
        checks: dict[str, Callable[[Any], bool]] = {
            "renew_time": lambda v: True,
            "priority": _is_class,
            "checkpoint": lambda v: isinstance(v, bool),
            "no_preempt_for_s": lambda v: _is_num(v) and v >= 0,
            "expected_remaining_s": lambda v: v is None or (_is_num(v) and v >= 0),
            "release_devices": _is_devices,
            "usage": _is_usage,
        }
        if not body:
            raise _bad("nothing to change", "renew_time")
        for name, value in body.items():
            if name not in checks or not checks[name](value):
                raise _bad(f"not a field of this route, or a wrong value: {name}", name)

    def _apply_patch(self, lease: _Lease, body: Mapping[str, Any]) -> None:
        """Everything is checked before anything changes."""
        released = list(body.get("release_devices") or [])
        if released:
            if "shrink" not in lease.spec.caps:
                raise _bad("this lease did not declare shrink", "release_devices")
            if not set(released) < set(lease.devices):
                raise _bad("name some, not all, of the lease's cards", "release_devices")
        guard = body.get("no_preempt_for_s")
        if guard:
            priority = body.get("priority")
            if priority is not None:
                priority = self._effective(_replace_priority(lease.spec, priority))[0]
            if (priority or lease.priority) != 2:
                raise _Refuse(403, "priority_not_allowed", "only a class 2 lease can be guarded")
            used = lease.guard_used and not body.get("checkpoint")
            if used or guard > self._setting("guard_max_s"):
                message = "a guard is at most 75 minutes, and needs a checkpoint after the last"
                raise _bad(message, "no_preempt_for_s", "no_preempt_too_long")
        if "priority" in body:
            lease.spec = _replace_priority(lease.spec, body["priority"])
            lease.priority, lease.clamped_by = self._effective(lease.spec, lease_id=lease.id)
        if "pids" in body.get("usage", {}):
            lease.spec = copy.copy(lease.spec)
            lease.spec.pids = tuple(body["usage"]["pids"])
        if body.get("checkpoint"):
            lease.guard_until, lease.guard_used = None, False
            # A request that waited out the guard may cut now.
        if guard is not None:
            if guard == 0:
                lease.guard_until = None
            else:
                lease.guard_until = self._now() + guard / self.speed
                lease.guard_used = True
        if released:
            lease.devices = [d for d in lease.devices if d not in released]
            for claim in lease.placed:
                claim["devices"] = [d for d in claim["devices"] if d not in released]
            notice = lease.preemption
            if notice is not None:
                notice.devices = [d for d in notice.devices if d not in released]
                if not notice.devices:
                    lease.preemption = None
                    lease.phase = "active" if lease.claim_deadline is None else "pending_claim"
        self._version += 1

    def _requeue_wish(self, query: Mapping[str, str]) -> bool | None:
        """``?requeue=``: None when not said (or on a vt.1 server, which has no such thing)."""
        word = query.get("requeue")
        if word is None or self.protocol == "vt.1":
            return None
        if word.lower() not in ("true", "false", "1", "0"):
            raise _bad("requeue is true or false", "requeue")
        return word.lower() in ("true", "1")

    def _release(self, lease: _Lease, who: _Principal, requeue: bool | None) -> _Reply:
        successor = self._let_go(lease, requeue)
        body: dict[str, Any] = {
            "released": self._view(lease, who),
            "unloaded": [],
            "kept": [],
            "instances_ended": [],
        }
        if self.protocol == "vt.2":
            body["successor_request"] = successor
        self._tick()
        return _Reply(200, body)

    # -- acquiring ----------------------------------------------------------------------

    def _acquire(self, who: _Principal, headers: Mapping[str, str], body: Any) -> _Reply:
        if not isinstance(body, dict):
            raise _bad("send a JSON object", "body")
        prefer = {}
        for item in headers.get("prefer", "").split(","):
            name, _, value = item.strip().partition("=")
            prefer[name.lower()] = value.strip()
        vt2 = self.protocol == "vt.2"
        queued = vt2 and ("respond-async" in prefer or body.get("queue") is True)
        aware = vt2 and (
            queued
            or body.get("protocol") == "vt.2"
            or any(body.get(name) is not None for name in _VT2_ONLY_FIELDS)
        )
        spec = self._parse_spec(who, headers, body, queued=queued, aware=aware)
        if not queued:
            return self._direct(who, spec, body)
        try:
            wait = float(prefer.get("wait") or 0)
        except ValueError:
            wait = 0.0
        return self._queued(who, spec, max(0.0, min(60.0, wait)) / self.speed)

    def _parse_spec(
        self,
        who: _Principal,
        headers: Mapping[str, str],
        body: Mapping[str, Any],
        *,
        queued: bool,
        aware: bool,
    ) -> _Spec:
        def check(name: str, ok: Callable[[Any], bool]) -> Any:
            value = body.get(name)
            if value is not None and not ok(value):
                raise _bad(f"wrong value for {name}", name)
            return value

        def strings(value: Any) -> bool:
            return isinstance(value, list) and all(isinstance(s, str) for s in value)

        holder = check("holder", lambda v: isinstance(v, str) and len(v) <= 128)
        holder = holder or (headers.get("x-sf-client") or "").strip() or "anonymous"
        priority = check("priority", _is_class)
        ids = check("model_ids", strings) or []
        url = check("vacate_url", lambda v: isinstance(v, str))
        token = check("vacate_token", lambda v: isinstance(v, str) and v.isascii() and len(v) > 0)
        if token and not url:
            raise _bad("a vacate_token needs a vacate_url", "vacate_token")
        if url and not _loopback_url(url):
            raise _bad("the fake only calls loopback URLs", "vacate_url", "tenant_url_refused")
        check("exclusive", lambda v: isinstance(v, bool))
        if body.get("exclusive") is False:
            raise _bad("share leases are not supported", "exclusive", "unsupported")
        ttl = check("idle_ttl_s", lambda v: _is_num(v) and v > 0)
        if "idle_ttl_s" not in body:
            ttl = 3600.0
        row = self._key_row(who.key_id)
        tenant = self._caller_tenant(who, headers, holder)
        spec = _Spec(
            tenant=tenant,
            holder=holder,
            claims=[],
            key_id=who.key_id,
            key_cap=row.get("priority_ceiling") if row else None,
            priority_requested=priority,
            fixed=not aware and not (self.protocol == "vt.2" and self._flag("clamp_vt1", False)),
            idle_ttl_s=ttl,
            model_ids=list(ids),
            vacate_url=url,
            vacate_token=token,
        )
        if not aware and not spec.fixed and priority is None:
            spec.priority_requested = 3  # vt.1's default, then clamped
        if not queued:
            spec.reason = str(body.get("reason") or "")
        if self.protocol == "vt.1":
            spec.claims = [self._plain_claim(body)]
            return spec

        check("protocol", lambda v: v in PROTOCOLS)
        check("queue", lambda v: isinstance(v, bool))
        caps = check(
            "client_capabilities",
            lambda v: strings(v) and set(v) <= {"preempt_notice", "shrink"},
        )
        spec.caps = tuple(caps or ())
        spec.pids = tuple((check("usage", _is_usage) or {}).get("pids", []))
        spec.protocol = "vt.2" if aware else "vt.1"
        spec.on_behalf_of = check("on_behalf_of", _is_tenant)
        spec.job_id = check("job_id", lambda v: isinstance(v, str) and bool(_OPAQUE_RE.match(v)))
        spec.label = check("label", lambda v: isinstance(v, str) and len(v) <= 40)
        spec.host_memory_gib = check("host_memory_gib", lambda v: _is_num(v) and v >= 0)
        check("expected_duration_s", lambda v: _is_num(v) and v >= 0)
        check("exact", lambda v: isinstance(v, bool))
        spec.grace_s = check(
            "termination_grace_period_seconds", lambda v: _is_num(v) and 5 <= v <= 180
        )
        spec.max_wait_s = check("max_wait_s", lambda v: _is_num(v) and 0 < v <= 604800) or 86400.0
        callback = check("callback", lambda v: isinstance(v, dict))
        if callback is not None:
            spec.callback = self._parse_callback(callback)
        claims = check("claims", lambda v: isinstance(v, list) and 1 <= len(v) <= 8)
        if claims is None:
            spec.claims = [self._plain_claim(body)]
        else:
            beside = ("devices", "count", "min_free_gib", "prefer", "avoid")
            if any(body.get(name) is not None for name in beside):
                raise _bad("claims cannot stand beside devices, count and the like", "claims")
            spec.claims = [self._parse_claim(i, c, spec.warnings) for i, c in enumerate(claims)]
            names = [c["name"] for c in spec.claims]
            if len(set(names)) != len(names) or all(c.get("optional") for c in spec.claims):
                raise _bad("claim names differ, and one claim is required", "claims")
        unknown = sorted(set(body) - _REQUEST_FIELDS)
        spec.warnings += [f"unknown field ignored: {name}" for name in unknown]
        return spec

    def _parse_callback(self, value: Mapping[str, Any]) -> _Callback:
        url, secret = value.get("url"), value.get("secret")
        if set(value) != {"url", "secret"} or not isinstance(url, str):
            raise _bad("a callback is {url, secret}", "callback")
        if not isinstance(secret, str) or not _SECRET_RE.match(secret):
            raise _bad("the secret is whsec_ and base64", "callback.secret")
        try:
            key = base64.b64decode(secret.removeprefix("whsec_"), validate=True)
        except (binascii.Error, ValueError):
            raise _bad("the secret is whsec_ and base64", "callback.secret") from None
        if not _loopback_url(url):
            raise _bad("the fake only calls loopback URLs", "callback.url", "callback_refused")
        return _Callback(url, key)

    def _plain_claim(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """The vt.1 card fields as one claim."""
        devices = body.get("devices")
        steer = [n for n in ("min_free_gib", "prefer", "avoid", "count") if body.get(n) is not None]
        if devices is None or devices == "auto":
            count = body.get("count", 1)
            count = 1 if count is None else count
            if not _is_int(count) or not 1 <= count <= 16:
                raise _bad("count is 1 to 16", "count")
            minimum = body.get("min_free_gib")
            if minimum is not None and not (_is_num(minimum) and minimum >= 0):
                raise _bad("min_free_gib is a number", "min_free_gib")
            for name in ("prefer", "avoid"):
                value = body.get(name)
                if value is not None and not (
                    isinstance(value, list) and all(_is_int(d) for d in value)
                ):
                    raise _bad(f"{name} is a list of cards", name)
            return {
                "name": "main",
                "count": count,
                "min_free_gib": minimum,
                "prefer": body.get("prefer"),
                "avoid": body.get("avoid"),
            }
        if not _is_devices(devices) or not devices:
            raise _bad('devices is a list of cards, or "auto"', "devices")
        unknown = sorted(set(devices) - set(self.cards))
        if unknown:
            raise _bad(f"unknown device(s) {unknown}", "devices")
        if steer:
            raise _bad(f"{', '.join(steer)} steer an automatic placement only", "devices")
        return {"name": "main", "devices": sorted(devices)}

    def _parse_claim(self, index: int, value: Any, warnings: list[str]) -> dict[str, Any]:
        where = f"claims[{index}]"
        checks: dict[str, Callable[[Any], bool]] = {
            "name": lambda v: isinstance(v, str) and bool(re.match(r"^[a-z0-9_-]{1,24}$", v)),
            "devices": lambda v: _is_devices(v) and set(v) <= set(self.cards),
            "count": lambda v: _is_int(v) and 1 <= v <= 16,
            "class_key": lambda v: isinstance(v, str) and len(v) <= 64,
            "min_free_gib": lambda v: _is_num(v) and v >= 0,
            "prefer": _is_devices,
            "avoid": _is_devices,
            "mode": lambda v: v in ("exclusive", "shared"),
            "vram_gib": lambda v: _is_num(v) and v >= 0,
            "optional": lambda v: isinstance(v, bool),
        }
        if not isinstance(value, dict):
            raise _bad("a claim is an object", where)
        for name, item in value.items():
            if name not in checks or not checks[name](item):
                raise _bad(f"wrong claim field {name}", f"{where}.{name}")
        if value.get("mode") == "shared":
            if "vram_gib" not in value:
                raise _bad("a shared claim says vram_gib", f"{where}.vram_gib")
            warnings.append("the fake has no shared cards: a whole card was claimed")
        return {"name": f"claim-{index}", **value}

    def _direct(self, who: _Principal, spec: _Spec, body: Mapping[str, Any]) -> _Reply:
        """The vt.1 grant: now or not at all."""
        vt2 = self.protocol == "vt.2"
        claim = spec.claims[0]
        holders = self._holders()
        priority = self._effective(spec)[0]
        auto: dict[str, Any] | None = None
        if len(spec.claims) > 1 or claim.get("class_key") or claim.get("optional"):
            raise _bad("claims need queueing: send Prefer: respond-async", "claims")

        if vt2 and self._paused(spec.tenant):
            paused = {"code": "tenant_paused"}
            raise _Refuse(409, "lease_conflict", "this tenant is paused", details=paused)

        as_before = spec.protocol == "vt.1" and not self._flag("vt1_refuse_occupied", True)

        def barred(d: int) -> str | None:
            if not vt2:
                return None
            return self._barred(d, spec, self._set_aside, allow_occupied=as_before)

        if claim.get("devices"):
            wanted = list(claim["devices"])
            clash = list({holders[d].id: holders[d] for d in wanted if d in holders}.values())
            if clash:
                raise self._conflict(wanted, clash, spec, priority)
            why = next((barred(d) for d in wanted if barred(d)), None)
            if why == "probe_unhealthy":
                raise _Refuse(503, "broker_not_ready", "the GPU reading is broken", retry_after=5)
            if why:
                raise _Refuse(
                    409,
                    "lease_conflict",
                    f"CUDA {wanted} is not available",
                    param="devices",
                    details={"code": why, "retry_after_s": 15},
                    retry_after=15,
                )
        else:
            if not self._probe_healthy:
                raise _bad("the GPU probe did not answer", "devices", "placement_unavailable")
            usable = {d: (0,) for d in self.cards if d not in holders and not barred(d)}
            given = self._assign([claim], usable, spec.pids)
            considered = self._considered(claim, holders, usable, given, spec.pids)
            if given is None:
                details: dict[str, Any] = {"considered": considered, "placement": "auto"}
                if (claim.get("min_free_gib") or 0) > self._largest(claim):
                    raise _Refuse(
                        507, "insufficient_vram", "no card has that much", details=details
                    )
                if not self._satisfiable([{**claim, "min_free_gib": 0}]):
                    message = "no card class has that many cards"
                    raise _Refuse(400, "placement_unavailable", message, details=details)
                raise _Refuse(
                    409,
                    "lease_conflict",
                    "no card is free",
                    param="devices",
                    details={**details, "retry_after_s": 15},
                    retry_after=15,
                )
            wanted = sorted(given["main"])
            auto = {"mode": "auto", "devices": wanted, "considered": considered}
        lease = self._new_lease(spec, wanted, self._now())
        lease.auto = auto
        lease.placed = [{"name": "main", "devices": wanted, "optional": False}]
        self._lease_event("lease.granted", lease)
        self._tick()
        return self._granted(lease, who)

    def _granted(self, lease: _Lease, who: _Principal) -> _Reply:
        view = self._view(lease, who, reveal=True)
        if lease.auto is not None:
            view["placement"] = {**view.get("placement", {}), **copy.deepcopy(lease.auto)}
        body = {**view, "lease": dict(view), "evicted": [], "adopted": []}
        body["deprecated_fields"] = list(_DEPRECATED)
        return _Reply(200, body)

    def _considered(
        self,
        claim: Mapping[str, Any],
        holders: Mapping[int, _Lease],
        usable: Mapping[int, Any],
        given: Mapping[str, list[int]] | None,
        pids: tuple[int, ...] = (),
    ) -> list[dict[str, Any]]:
        rows = []
        for d, card in sorted(self.cards.items()):
            if given and d in given["main"]:
                verdict = "chosen"
            elif d in (claim.get("avoid") or []):
                verdict = "avoided"
            elif d in holders:
                verdict = "leased"
            elif d not in usable:
                verdict = "excluded"
            elif self._free_gib(d, pids) < (claim.get("min_free_gib") or 0):
                verdict = "too_little_free"
            else:
                verdict = "candidate"
            free = 0.0 if d in holders else self._free_gib(d, pids)
            rows.append(
                {
                    "device": d,
                    "name": f"fake {card.class_key}",
                    "class_key": card.class_key,
                    "free_gib": free,
                    "reclaimable_gib": 0.0,
                    "projected_free_gib": free,
                    "residents": [],
                    "evictions": 0,
                    "verdict": verdict,
                    "detail": None,
                }
            )
        return rows

    def _conflict(
        self, wanted: list[int], clash: list[_Lease], spec: _Spec, priority: int
    ) -> _Refuse:
        """vt.1's 409: ``lease_vacating`` if every holder can be asked, else ``lease_conflict``."""
        now = self._now()
        nobody = _Principal("anonymous", None, "read")
        rows = [self._view(x, nobody) for x in clash]
        askable = all(
            x.priority > priority and x.spec.vacate_url and x.spec.vacate_token for x in clash
        )
        if askable:
            for lease in clash:
                self._ask_to_vacate(lease, spec.holder, priority)
            if all(self._vacating(x) for x in clash):
                deadline = min(x.vacate_deadline or now for x in clash)
                wait = max(1, int(min(15.0, deadline - now)))
                details: dict[str, Any] = {
                    "leases": rows,
                    "vacate": {
                        "state": "vacating",
                        "leases": [x.id for x in clash],
                        "requester": spec.holder,
                        "requester_priority": priority,
                        "deadline": deadline,
                    },
                    "retry_after_s": wait,
                }
                message = f"CUDA {wanted} is leased and the holder has been asked to vacate"
                return _Refuse(
                    409,
                    "lease_vacating",
                    message,
                    param="devices",
                    details=details,
                    retry_after=wait,
                )
        waits = [r["retry_after_s"] if r["retry_after_s"] is not None else 60 for r in rows]
        outranked = any(x.priority <= priority for x in clash)
        details = {
            "code": "lease_outranked" if outranked else "lease_conflict",
            "leases": rows,
            "retry_after_s": max(1, int(min(waits))),
        }
        lapsed = [x for x in clash if x.vacate_deadline is not None and now >= x.vacate_deadline]
        if lapsed:
            failed = [x.id for x in lapsed if x.vacate_delivery == "failed"]
            details["vacate"] = {
                "state": "undeliverable" if len(failed) == len(lapsed) else "timed_out",
                "leases": [x.id for x in lapsed],
                "undeliverable": failed,
                "reask_at": min(x.vacate_reask_at or now for x in lapsed),
            }
        names = "; ".join(f"lease {x.id} ({x.spec.holder})" for x in clash)
        return _Refuse(
            409,
            "lease_conflict",
            f"CUDA {wanted} is already leased: {names}.",
            param="devices",
            details=details,
            retry_after=details["retry_after_s"],
        )

    def _queued(self, who: _Principal, spec: _Spec, wait: float) -> _Reply:
        if not self._satisfiable(spec.claims):
            param = "claims"
            raise _Refuse(422, "unsatisfiable", "this machine can never meet that", param=param)
        holders = self._holders()
        now_free = {
            d: (0,)
            for d in self.cards
            if d not in holders and not self._barred(d, spec, self._set_aside)
        }
        required = [c for c in spec.claims if not c.get("optional")]
        ticket = self._new_ticket(spec, self._now())
        at_once = (
            not self._paused(spec.tenant)
            and not self._memory_blocks(spec, ticket.priority)
            and self._assign(required, now_free, spec.pids) is not None
        )
        if not at_once:
            self._admit(spec)
        ticket.direct = True
        self._tickets[ticket.id] = ticket
        self._tick()
        applied = {"Preference-Applied": "respond-async"}
        ticket.direct = ticket.phase == "granted"
        if not ticket.done:
            self._request_event("request.queued", ticket)
            deadline = time.monotonic() + wait
            # Held on the condition: the lock is free while we wait.
            while (
                not ticket.done and not (self._down or self._closed) and time.monotonic() < deadline
            ):
                ticket.asked_at = self._now()
                self._cond.wait(min(0.05, max(0.001, deadline - time.monotonic())))
        lease = ticket.lease
        if lease is not None:
            if self._claim(lease):
                lease.renewed_at = self._now()
            reply = self._granted(lease, who)
            reply.headers = applied
            return reply
        headers = {
            **applied,
            "Location": f"/api/broker/v1/requests/{ticket.id}",
            "Retry-After": str(self._retry_after()),
        }
        return _Reply(202, self._operation(ticket, who), headers)

    def _admit(self, spec: _Spec) -> None:
        """May this request wait in the queue at all?"""
        if not self._queue_writable:
            raise _Refuse(503, "queue_unavailable", "the queue cannot be saved", retry_after=30)
        waiting = [t for t in self._tickets.values() if not t.done]
        mine = sum(t.spec.tenant == spec.tenant for t in waiting)
        total = self._setting("queue_total")
        if mine >= self._setting("queue_per_tenant") or len(waiting) >= total:
            raise _Refuse(429, "queue_limit", "too many waiting requests", retry_after=30)
        for lease in self._standing_leases():
            if lease.spec.tenant != spec.tenant:
                continue
            if spec.job_id is None or lease.spec.job_id in (None, spec.job_id):
                message = f"{spec.tenant} already holds lease {lease.id}: release it first"
                raise _Refuse(409, "would_hold_and_wait", message)

    def _retry_after(self) -> int:
        return max(1, int(10 / self.speed))

    # -- tickets ------------------------------------------------------------------------

    def _one_request(
        self,
        method: str,
        request_id: str,
        query: Mapping[str, str],
        who: _Principal,
        body: Any,
    ) -> _Reply:
        ticket = self._tickets.get(request_id)
        if ticket is None or ticket.direct:
            raise _Refuse(404, "request_not_found", f"no request {request_id}")
        mine = who.admin or ticket.spec.key_id == who.key_id
        if method == "GET":
            try:
                wait = float(query.get("wait", 0))
            except ValueError:
                raise _bad("wait is a number of seconds", "wait") from None
            if not 0 <= wait <= 60:
                raise _bad("wait is 0 to 60", "wait")

            def seen() -> tuple[Any, ...]:
                codes = [b["code"] for b in ticket.blocked_by]
                return (ticket.phase, ticket.position, ticket.priority, codes)

            first = seen()
            deadline = time.monotonic() + wait / self.speed
            while True:
                if mine and not ticket.done:
                    ticket.asked_at = self._now()
                left = deadline - time.monotonic()
                if left <= 0 or ticket.done or seen() != first or self._down or self._closed:
                    break
                self._cond.wait(min(0.05, left))
            headers = {} if ticket.done else {"Retry-After": str(self._retry_after())}
            return _Reply(200, self._operation(ticket, who), headers)
        if not mine:
            raise _Refuse(403, "not_your_lease", "another key made this request")
        if method == "PATCH":
            if not isinstance(body, dict) or set(body) != {"priority"}:
                raise _bad("only priority can be changed", "priority")
            if not _is_class(body["priority"]):
                raise _bad("priority is 1, 2 or 3", "priority")
            if not ticket.done:
                ticket.spec = _replace_priority(ticket.spec, body["priority"])
                ticket.asked_at = self._now()
                self._tick()
        elif not ticket.done:
            self._end_ticket(ticket, "cancelled", "request_cancelled")
            self._record(who.actor, "request_cancelled", f"requests/{ticket.id}")
            self._tick()
        return _Reply(200, self._operation(ticket, who))

    # -- events -------------------------------------------------------------------------

    def _open_stream(
        self, headers: Mapping[str, str], who: _Principal
    ) -> Callable[[_Handler], None]:
        if len(self._streams) >= self._setting("event_streams"):
            raise _Refuse(429, "stream_limit", "too many event streams", retry_after=30)
        last = headers.get("last-event-id")
        if last is not None and not re.match(r"^[0-9]+$", last):
            raise _bad("Last-Event-ID is a number", "Last-Event-ID")
        cursor = self._event_id
        first: list[dict[str, Any]] = []
        if last is not None:
            oldest = self._events[0][0] if self._events else self._event_id + 1
            if int(last) > self._event_id or int(last) < oldest - 1:
                first.append(
                    {
                        "specversion": "1.0",
                        "id": str(self._event_id),
                        "source": "/studioforge/broker",
                        "type": _EVENT_PREFIX + "sync.required",
                        "time": _iso(self._now()),
                        "datacontenttype": "application/json",
                        "data": {},
                    }
                )
            else:
                cursor = int(last)
        self._seq += 1
        stream_id = self._seq
        self._streams[stream_id] = who.key_id
        epoch = self._epoch
        return lambda handler: self._serve_stream(handler, stream_id, epoch, cursor, first)

    def _serve_stream(
        self,
        handler: _Handler,
        stream_id: int,
        epoch: int,
        cursor: int,
        first: list[dict[str, Any]],
    ) -> None:
        def frame(event: Mapping[str, Any]) -> bytes:
            data = json.dumps(event)
            return f"id: {event['id']}\nevent: {event['type']}\ndata: {data}\n\n".encode()

        handler.close_connection = True
        keepalive = max(0.05, 15.0 / self.speed)
        try:
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Cache-Control", "no-store")
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.wfile.write(b": open\n\n" + b"".join(map(frame, first)))
            spoke = time.monotonic()
            while True:
                with self._cond:
                    if self._down or self._closed or self._epoch != epoch:
                        return
                    fresh = [e for i, _, e in self._events if i > cursor]
                    if not fresh:
                        self._cond.wait(0.05)
                if fresh:
                    cursor = int(fresh[-1]["id"])
                    handler.wfile.write(b"".join(map(frame, fresh)))
                    spoke = time.monotonic()
                elif select.select([handler.connection], [], [], 0)[0]:
                    if not handler.connection.recv(1024):
                        return
                elif time.monotonic() - spoke >= keepalive:
                    handler.wfile.write(b": keep-alive\n\n")
                    spoke = time.monotonic()
        except (OSError, ValueError):
            return
        finally:
            with self._lock:
                self._streams.pop(stream_id, None)

    # -- state, identity, presence, policy ----------------------------------------------

    def _state(self, who: _Principal) -> dict[str, Any]:
        disk = "ok"
        if self._disk_free < self._setting("disk_low_gib"):
            disk = "critical" if self._disk_free < self._setting("disk_critical_gib") else "low"
        holders = self._holders()
        devices = []
        unleased = []
        for d, card in sorted(self.cards.items()):
            override = self._reservation(d)
            occupied = None
            explained = d in holders and self._own_memory(d, holders[d].spec.pids)
            if d in self._occupied and self._probe_healthy and not explained:
                gib, since, _pid = self._occupied[d]
                occupied = {"by": "outside_broker", "gib": gib, "attributed": False, "since": since}
                if d not in holders:
                    unleased.append({"device": d, "gib": gib, "attributed": False})
            if not self._probe_healthy:
                status = "unknown"
            elif d in holders:
                status = "leased"
            elif occupied:
                status = "occupied"
            elif override:
                status = "reserved"
            else:
                status = "free"
            devices.append(
                {
                    "index": d,
                    "class_key": card.class_key,
                    "status": status,
                    "total_gib": card.total_gib,
                    "free_gib": None
                    if status == "unknown"
                    else (0.0 if d in holders else self._free_gib(d)),
                    "lease_ids": [holders[d].id] if d in holders else [],
                    "reserved_by_override": override.id if override else None,
                    "set_aside_for": self._set_aside.get(d),
                    "occupied": occupied,
                }
            )
        leases = []
        for lease in self._standing_leases():
            view = self._view(lease, who)
            mine = lease.spec.key_id == who.key_id
            names = (
                "id tenant on_behalf_of priority phase protocol devices host_memory_gib "
                "acquire_time expires_in_s no_preempt_until preempt_mode preemption "
                "usage_mismatch job_id"
            )
            row = {name: view[name] for name in names.split()}
            row.update(mode="exclusive", mine=mine)
            row["label"] = lease.spec.label if who.admin or mine else None
            leases.append(row)
        requests = []
        for ticket in sorted((t for t in self._tickets.values() if not t.done), key=self._rank):
            meta = self._operation(ticket, who)["metadata"]
            mine = meta["mine"]
            names = (
                "tenant on_behalf_of priority phase position age_s aged reserved "
                "estimated_wait_s blocked_by mine job_id"
            )
            row = {name: meta[name] for name in names.split()}
            row.update(id=ticket.id, claims=copy.deepcopy(ticket.spec.claims))
            row["label"] = ticket.spec.label if who.admin or mine else None
            requests.append(row)
        tenants = []
        for stored in self._policy.get("tenants", []):
            tenant = self._tenant(stored["name"])
            reports = tenant["presence_rule"] or tenant["name"] in self._presence
            tenants.append(
                {
                    "name": tenant["name"],
                    "default_priority": tenant["default_priority"],
                    "priority_ceiling": tenant["priority_ceiling"],
                    "preemption": tenant["preemption"],
                    "idle_evict_after": tenant["idle_evict_after"],
                    "present": self._present(tenant["name"]) if reports else None,
                }
            )
        return {
            "schema": "studioforge.broker.state/v1",
            "generated_at": self._now(),
            "mode": "enforce",
            "ready": self._probe_healthy,
            "not_ready_reason": None if self._probe_healthy else "probe_unhealthy",
            "epoch": self._epoch,
            "devices": devices,
            "host_memory": {
                "commit_limit_gib": self._commit_limit,
                "commit_free_gib": self._commit_free,
                "available_gib": self._memory_available(),
                "reserve_gib": self._setting("host_reserve_gib"),
                "level": self._level(),
            },
            "system_disk": {"total_gib": 1000.0, "free_gib": self._disk_free, "level": disk},
            "leases": leases,
            "requests": requests,
            "tenants": tenants,
            "residents": [],
            "unleased": unleased,
            "overrides": [self._override_view(o, who) for o in self._overrides.values()],
            "windows": copy.deepcopy(self._policy.get("windows", [])),
        }

    def _whoami(self, who: _Principal, headers: Mapping[str, str]) -> dict[str, Any]:
        row = self._key_row(who.key_id)
        cap = row.get("priority_ceiling") if row else None
        current = self._caller_tenant(who, headers)
        allowed = list(row["tenants"]) if row else list(who.tenants or ())
        if not allowed:
            allowed = [t["name"] for t in self._policy.get("tenants", [])]
        if current not in allowed:
            allowed.append(current)

        def entry(name: str) -> dict[str, Any]:
            tenant = self._tenant(name)
            ceiling = max(tenant["priority_ceiling"], cap or 1)
            return {
                "name": name,
                "default_priority": max(tenant["default_priority"], ceiling),
                "priority_ceiling": ceiling,
            }

        mine = entry(current)
        return {
            "schema": "studioforge.broker.whoami/v1",
            "authenticated": who.kind == "key",
            "principal": {
                "kind": who.kind,
                "key_id": who.key_id,
                "key_name": who.key_id,
                "expires_in_s": None,
                "replaced_by_rotation": False,
            },
            "scope": who.scope,
            "scopes": list(_SCOPES[: _SCOPES.index(who.scope) + 1]),
            "tenant": current,
            "tenants": [entry(name) for name in allowed],
            "default_priority": mine["default_priority"],
            "priority_ceiling": mine["priority_ceiling"],
            "model_rules": bool(row and row.get("model_rules")),
            "may": {
                "read_state": True,
                "take_leases": who.allows("inference"),
                "change_policy": who.admin,
            },
            "server": {"version": "0.0.0-fake", "protocols": list(PROTOCOLS), "mode": "enforce"},
        }

    def _put_presence(self, who: _Principal, headers: Mapping[str, str], body: Any) -> _Reply:
        if not isinstance(body, dict) or not set(body) <= {"present", "ttl_s"}:
            raise _bad("send present and ttl_s only", "present")
        present, ttl = body.get("present"), body.get("ttl_s", 90)
        if not isinstance(present, bool):
            raise _bad("present is true or false", "present")
        if not _is_num(ttl) or not 10 <= ttl <= 300:
            raise _bad("ttl_s is 10 to 300", "ttl_s")
        tenant = self._caller_tenant(who, headers)
        now = self._now()
        if present:
            self._presence[tenant] = (now, now + ttl / self.speed)
        else:
            self._presence[tenant] = (self._presence.get(tenant, (None, 0.0))[0], now)
        self._version += 1
        self._tick()
        expires = round(ttl / self.speed, 3)
        return _Reply(200, {"tenant": tenant, "present": present, "expires_in_s": expires})

    def _patch_tenant(self, who: _Principal, name: str, body: Any) -> _Reply:
        row = self._tenant_row(name)
        allowed = {
            "default_priority",
            "priority_ceiling",
            "preemption",
            "idle_evict_after",
            "idle_priority",
            "presence_rule",
        }
        if not isinstance(body, dict) or not body or not set(body) <= allowed:
            raise _bad(f"change some of {sorted(allowed)}", "body")
        changed = {**(row or {"name": name}), **body}
        _check_policy({"schema": "studioforge.broker.policy/v1", "tenants": [changed]})
        old = None if row is None else dict(row)
        self._record(who.actor, "policy_changed", f"tenants/{name}", old=old, new=dict(changed))
        if row is None:
            self._policy["tenants"].append(dict(changed))
        else:
            row.update(body)
        self._emit("policy.changed", f"tenants/{name}", {"tenant": name})
        self._tick()
        return _Reply(200, changed)

    def _key_policy(self, method: str, key_id: str, who: _Principal, body: Any) -> _Reply:
        row = self._key_row(key_id)
        known = next((k for k in (self._keys or {}).values() if k.id == key_id), None)
        if row is None and known is None:
            raise _Refuse(404, "key_not_found", f"no key with id {key_id}", param="key_id")
        if method == "PUT":
            document = {"schema": "studioforge.broker.policy/v1", "tenants": [], "keys": [body]}
            _check_policy(document)
            if body["key_id"] != key_id:
                raise _bad("key_id differs from the URL", "key_id", "invalid_policy")
            rows = [r for r in self._policy.get("keys", []) if r["key_id"] != key_id]
            self._policy["keys"] = [*rows, copy.deepcopy(body)]
            self._record(who.actor, "policy_changed", f"keys/{key_id}")
            self._emit("policy.changed", None, {})
            row = body
        if row is None:
            assert known is not None
            names = list(known.tenants or ()) or [t["name"] for t in self._policy["tenants"]]
            names = names or ["local"]
            default = known.default_tenant or names[0]
            row = {"key_id": key_id, "tenants": names, "default_tenant": default}
        return _Reply(200, copy.deepcopy(row))

    # -- overrides and preemption by hand -----------------------------------------------

    def _override_view(self, override: _Override, who: _Principal) -> dict[str, Any]:
        doc = {k: copy.deepcopy(v) for k, v in override.doc.items() if not k.startswith("_")}
        view = {
            **doc,
            "id": override.id,
            "origin": override.origin,
            "created_at": override.created_at,
            "until_in_s": self._left(doc.get("until")),
            "mine": override.key_id == who.key_id,
            "waiting_for": [],
        }
        if doc["kind"] == "reserve_devices":
            view["waiting_for"] = [
                x.id
                for x in self._standing_leases()
                if set(x.devices) & set(doc["devices"]) and x.spec.tenant != doc["tenant"]
            ]
        if who.admin:
            view["set_by"] = override.set_by
        return view

    def _create_override(self, who: _Principal, body: Any) -> _Reply:
        def nullable_number(value: Any) -> bool:
            return value is None or _is_num(value)

        checks: dict[str, Callable[[Any], bool]] = {
            "kind": lambda v: v in ("reserve_devices", "priority", "outrank_all", "pause_tenant"),
            "devices": lambda v: _is_devices(v) and set(v) <= set(self.cards),
            "tenant": lambda v: v is None or isinstance(v, str),
            "target": lambda v: (
                isinstance(v, dict)
                and len(v) == 1
                and set(v) <= {"tenant", "request_id", "lease_id"}
                and all(isinstance(i, str) for i in v.values())
            ),
            "priority": _is_class,
            "preempt": lambda v: isinstance(v, bool),
            "from": nullable_number,
            "until": nullable_number,
            "client_ref": lambda v: isinstance(v, str) and bool(_OPAQUE_RE.match(v)),
        }
        if not isinstance(body, dict) or "kind" not in body:
            raise _bad("an override says its kind", "kind")
        for name, value in body.items():
            if name not in checks or not checks[name](value):
                raise _bad(f"wrong override field {name}", name)
        needed = {"reserve_devices": ("devices", "tenant"), "priority": ("target", "priority")}
        for name in needed.get(body["kind"], ("target",)):
            if name not in body or (name == "devices" and not body[name]):
                raise _bad(f"{body['kind']} needs {name}", name)
        if who.kind == "key" and body.get("until") is None:
            raise _bad("a key must say until when", "until")
        if body["kind"] == "reserve_devices":
            for other in self._overrides.values():
                reserved = other.doc.get("devices", [])
                if other.doc["kind"] == "reserve_devices" and set(reserved) & set(body["devices"]):
                    message = "a reservation already covers one of these cards"
                    raise _Refuse(409, "override_conflict", message, param="devices")
        override = _Override(
            id=self._new_id("ov_"),
            doc=copy.deepcopy(body),
            origin="key" if who.kind == "key" else "panel",
            key_id=who.key_id,
            set_by=who.actor,
            created_at=self._now(),
        )
        self._overrides[override.id] = override
        self._record(who.actor, "override_set", f"overrides/{override.id}")
        self._version += 1
        self._tick()
        headers = {"Location": f"/api/broker/v1/overrides/{override.id}"}
        return _Reply(201, self._override_view(override, who), headers)

    def _delete_override(self, override_id: str, who: _Principal) -> _Reply:
        override = self._overrides.get(override_id)
        if override is None:
            raise _Refuse(404, "override_not_found", f"no override {override_id}")
        if who.kind == "key" and override.key_id != who.key_id:
            raise _Refuse(403, "not_your_override", "another key or a person made this override")
        view = self._override_view(override, who)
        del self._overrides[override_id]
        self._record(who.actor, "override_cleared", f"overrides/{override_id}")
        self._version += 1
        self._tick()
        return _Reply(200, view)

    def _preempt_by_hand(self, who: _Principal, body: Any) -> _Reply:
        if not isinstance(body, dict) or not set(body) <= {"lease_id", "force_uncuttable"}:
            raise _bad("send lease_id and force_uncuttable only", "lease_id")
        if not isinstance(body.get("lease_id"), str):
            raise _bad("lease_id is required", "lease_id")
        if body.get("force_uncuttable"):
            message = "only a person signed in at the panel may force that"
            raise _Refuse(403, "owner_session_required", message)
        lease = self._leases.get(body["lease_id"])
        if lease is None or not lease.standing:
            raise self._no_lease(body["lease_id"])
        if self._preempt_mode(lease) == "ask":
            raise _Refuse(409, "not_preemptible", "this lease's client did not opt in")
        self._notice(lease, list(lease.devices), "manual", None)
        self._record(who.actor, "preempted_by_hand", f"leases/{lease.id}")
        self._tick()
        return _Reply(202, self._view(lease, who))


def _replace_priority(spec: _Spec, priority: int) -> _Spec:
    changed = copy.copy(spec)
    changed.priority_requested = priority
    return changed
