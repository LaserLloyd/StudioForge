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

**Modes.** ``mode="enforce"`` is the broker. ``"observe"`` and ``"off"`` grant like ``vt.1``, take
no tickets and cut nothing; ``observe`` still lists ``broker_v1``.

**Models.** ``POST /api/models/{id}/load`` and ``POST /v1/chat/completions`` are stubs that follow
the "under a lease" rules of BROKER.md section 4; :attr:`FakeBroker.loaded` lists every load they
did. A grant never loads anything.

**Left out:** aging (``aged``/``reserved``), and with it the term of a class 2 lease (class 3
terms work), windows (stored and listed, never applied), idle and resident models (``residents``
is empty), shared claims (given a whole card, with a warning), growing a lease when an
optional claim becomes free, setting cards aside for a big request that has nothing to preempt,
``preempt_limit_per_hour``, wait estimates, ``usage_mismatch``, instances (D91), the tenant registry
(``/api/tenants``), the mid-stream error frame and the network rules (it only listens on loopback).
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import copy
import fnmatch
import hashlib
import hmac
import http.client
import ipaddress
import json
import math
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
from urllib.parse import parse_qsl, unquote, urlsplit

__all__ = ["Call", "FakeBroker", "FakeCard", "FakeKey"]

PROTOCOLS = ("vt.1", "vt.2")
MODES = ("enforce", "observe", "off")
_REDACTED = "<redacted>"
_VT1_FEATURES = ("lease_auto_placement", "lease_persistence", "lease_vacate")
_ENFORCE_FEATURES = ("lease_preempt", "lease_queue")
#: The retry advice of errors.json for the cases of a 409 ``lease_conflict``.
_CASE_WAIT_S = {
    "occupied": 60,
    "reserved": 300,
    "queued_ahead": 30,
    "set_aside": 30,
    "reacquire_hold": 30,
    "tenant_paused": 300,
}
_OPERATION_ERRORS = (
    "request_expired",
    "request_cancelled",
    "broker_disabled",
    "load_failed",
    "exact_load_unavailable",
    "unsatisfiable",
    "key_revoked",
)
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
    "keepalive_s",
)
_KEEP_AUDIT_S = 180 * 86400.0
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
        "keepalive_s",
        "exact",
        "callback",
        "devices",
        "count",
        "min_free_gib",
        "class_keys",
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
    "guard_class3_max_s": 1200,
    "term_class2_s": 14400,
    "term_class3_s": 43200,
    "cut_yield_s": 1800,
    "notice_delivery_s": 20,
    "reacquire_hold_s": 60,
    "override_max_s": 604800,
    "grace_default_s": 45,
    "settling_s": 120,
    "presence_away_after_s": 300,
    "queue_per_tenant": 20,
    "queue_total": 200,
    "event_streams": 32,
    "host_reserve_gib": 4,
    "host_low_gib": 8,
    "disk_low_gib": 20,
    "disk_critical_gib": 5,
    "host_short_gib": 4,
    "host_critical_gib": 2,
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
    """What a token stands for. The token itself is the key of the ``keys`` dict.

    ``tenants`` / ``default_tenant`` become the key's stored policy row when the policy has none
    for this id; a key without a row acts as any tenant and may pause none.
    """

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
    #: ``X-SF-Client`` and ``X-SF-Job`` of this call.
    client: str = ""
    job: str | None = None
    #: ``X-SF-Protocol: vt.2``: leases of others come filtered.
    vt2: bool = False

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
    expected_duration_s: float | None = None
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
    #: The ``X-SF-Client`` the request came with: part of who the holder is.
    client_label: str | None = None
    matched_by: str = "name"
    keepalive_s: float | None = None


@dataclass
class _Notice:
    id: str
    reason_code: str
    resource: str
    devices: list[int]
    by_priority: int | None
    created: float
    total_s: float
    forced: bool
    seq: int = 1
    #: When the holder saw it; the grace runs from then.
    delivered_at: float | None = None
    #: A ``vt.1`` vacate request that could not be delivered ends the window.
    cut_short: float | None = None
    #: The ticket the cards are wanted for.
    for_request: str | None = None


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
    #: Waiting time of the tickets this lease came from.
    waited: float = 0.0
    claim_misses: int = 0
    checkpoint_seq: int | None = None
    #: Time held before the preemptions that led here; it counts towards the term.
    held: float = 0.0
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
    #: The free cards named in the last vacate request.
    move_to: list[dict[str, Any]] = field(default_factory=list)
    #: When its holder said it will be done.
    expected_end: float | None = None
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
    #: What it is ranked by: ``created_at``, or later after ``term_ended``.
    rank_at: float = 0.0
    waited_before: float = 0.0
    held: float = 0.0
    claim_misses: int = 0
    dormant: bool = False
    #: A successor stays behind the request it was cut for, until ``yield_until``.
    yields_to: str | None = None
    yield_until: float = 0.0
    #: Answered directly with 200: there is no ticket anybody can see.
    direct: bool = False

    @property
    def done(self) -> bool:
        return self.phase in ("granted", "cancelled", "expired", "failed")


@dataclass
class _Override:
    id: str
    doc: dict[str, Any]
    origin: str
    key_id: str | None
    set_by: str
    created_at: float
    #: The leases already asked to leave for it.
    asked: set[str] = field(default_factory=set)


@dataclass
class _Hold:
    """Cards kept for a ``vt.1`` holder that has just released them (``reacquire_hold_s``)."""

    devices: set[int]
    key_id: str | None
    family: str
    until: float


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
            if broker._take_drop(self.path):
                self.close_connection = True
                return _reset(self.connection)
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
    number = isinstance(value, int | float) and not isinstance(value, bool)
    return number and math.isfinite(value)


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
            "labels": lambda v: strings(v) and len(v) <= 32 and all(1 <= len(s) <= 64 for s in v),
            "min_runtime_s": lambda v: _is_num(v) and 0 <= v <= 3600,
            "reacquire_hold_s": lambda v: _is_num(v) and 0 <= v <= 900,
            "host_memory_gib": nullable(lambda v: _is_num(v) and 0 < v <= 4096),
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
            "tail_s": lambda v: _is_num(v) and 0 <= v <= 7200,
        },
    )
    settings = doc.get("settings", {})
    need(isinstance(settings, dict), "settings")
    for name, value in settings.items():
        need(value is None or isinstance(value, bool) or _is_num(value), f"settings.{name}")


def _paused_tenants(doc: Mapping[str, Any]) -> list[str]:
    target = doc.get("target") or {}
    return list(target.get("tenants") or ([target["tenant"]] if "tenant" in target else []))


# -- the broker -----------------------------------------------------------------------


class FakeBroker:
    """The fake server. Use as a context manager, or call :meth:`start` and :meth:`close`.

    ``keys`` maps a token to :class:`FakeKey`; ``None`` means no key is needed and every caller is
    ``local`` with the admin scope. Only hashes of the tokens are kept. ``local`` counts as the
    person at the panel for overrides (no end needed, may change any). ``mode`` is the broker's:
    ``enforce``, ``observe`` or ``off``.
    """

    def __init__(
        self,
        port: int = 0,
        cards: Iterable[FakeCard] | None = None,
        protocol: str = "vt.2",
        keys: Mapping[str, FakeKey] | None = None,
        policy: dict[str, Any] | None = None,
        speed: float = 1.0,
        mode: str = "enforce",
        plan_ahead: bool = False,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if protocol not in PROTOCOLS:
            raise ValueError(f"protocol must be one of {PROTOCOLS}")
        if not speed > 0:
            raise ValueError("speed must be above 0")
        self.protocol = protocol
        self.mode = mode
        #: The server's setting ``leases.plan_ahead`` (docs/BROKER.md section 20).
        self.plan_ahead = plan_ahead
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
        for key in (keys or {}).values():
            if key.tenants and all(r["key_id"] != key.id for r in document.get("keys", [])):
                names = list(key.tenants)
                default = key.default_tenant or names[0]
                row = {"key_id": key.id, "tenants": names, "default_tenant": default}
                document.setdefault("keys", []).append(row)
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
        self._model_disk_free: float | None = 500.0
        self._holds: list[_Hold] = []
        #: new key id -> the id it continues
        self._continued: dict[str, str] = {}
        #: model id -> {"lease": id or None, "device": card}
        self._models: dict[str, dict[str, Any]] = {}
        self._loads: list[str] = []
        self._drops: list[str] = []
        self._audit_id = 0
        self._memory_level = "ok"
        self._disks_told: dict[str, str] = {}
        self._queue_writable = True
        self._settle_until = 0.0
        self._events: list[tuple[int, float, dict[str, Any]]] = []
        self._event_id = 0
        self._streams: dict[int, str | None] = {}
        self._idempotency: dict[tuple[str | None, str, str, str], dict[str, Any]] = {}
        self._audit: list[dict[str, Any]] = []
        self._calls: list[Call] = []
        #: Tracebacks of bugs in the fake itself (each one was answered with a 500).
        self.errors: list[str] = []
        #: Labels that no tenant answers to, in the order they were seen (a dict used as a set).
        self._unmatched_labels: dict[str, None] = {}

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
        return f"FakeBroker(url={self.url!r}, protocol={self.protocol!r}, mode={self.mode!r})"

    @property
    def _enforcing(self) -> bool:
        return self.protocol == "vt.2" and self.mode == "enforce"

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
        """The holder itself leaves, as with a ``DELETE`` without ``requeue``."""
        with self._lock:
            self._let_go(self._standing(lease_id), None, by_holder=True)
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

        As for any notice the grace runs from its delivery: a lease whose holder neither renews
        nor streams gets ``notice_delivery_s`` (20 s) longer. A ``hold()`` lease has nobody to
        deliver to, so its grace runs at once.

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
            old, lease.preemption = lease.preemption, None
            self._notice(lease, wanted, reason_code, by_priority, grace_s=grace_s)
            notice = lease.preemption
            assert notice is not None
            if old is not None:
                notice.seq = old.seq + 1
            notice_id = notice.id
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
        """The free space on the server's disk. Below ``disk_low_gib`` everybody is told."""
        with self._lock:
            self._disk_free = float(free_gib)
            self._version += 1
            self._tick()

    def set_model_disk(self, free_gib: float | None) -> None:
        """The free space on the model disk; ``None``: the disk is gone (``unknown``)."""
        with self._lock:
            self._model_disk_free = None if free_gib is None else float(free_gib)
            self._version += 1
            self._tick()

    def set_mode(self, mode: str) -> None:
        """Switch the broker. Leaving ``enforce`` ends tickets and withdraws notices."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        with self._lock:
            self.mode = mode
            if mode != "enforce":
                for ticket in [t for t in self._tickets.values() if not t.done]:
                    self._end_ticket(ticket, "failed", "broker_disabled")
                for lease in self._standing_leases():
                    lease.preemption = None
                    if lease.phase == "preempting":
                        lease.phase = "active" if lease.claim_deadline is None else "pending_claim"
                self._holds.clear()
                self._set_aside = {}
            self._version += 1
            self._tick()

    def fail_request(self, request_id: str, code: str = "load_failed") -> None:
        """End a waiting ticket as ``failed`` with one of the ticket error codes."""
        if code not in _OPERATION_ERRORS or code.startswith("request_"):
            raise ValueError(f"not a failure code: {code}")
        with self._lock:
            ticket = self._tickets.get(request_id)
            if ticket is None or ticket.done:
                raise KeyError(f"no waiting request {request_id}")
            self._end_ticket(ticket, "failed", code)
            self._tick()

    def continue_key(self, old_id: str, new_id: str) -> None:
        """``new_id`` continues ``old_id`` (a rotation, or a new key under the same name)."""
        with self._lock:
            root = self._root(old_id)
            if root is None or root == self._root(new_id):
                return
            self._continued[new_id] = root
            row = self._key_row(old_id)
            if row is not None and self._key_row(new_id) is None:
                rows = self._policy.setdefault("keys", [])
                rows.append({**copy.deepcopy(row), "key_id": new_id})
            self._version += 1

    def drop_next_reply(self, path: str = "") -> None:
        """Do the work of the next request whose path starts with ``path``, then say nothing."""
        with self._lock:
            self._drops.append(path)

    @property
    def loaded(self) -> list[str]:
        """Every model the stubs loaded, in order. A grant never loads one."""
        with self._lock:
            return list(self._loads)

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
        """A server restart: the epoch rises, streams drop, notices start again under new ids."""
        with self._lock:
            now = self._now()
            self._epoch += 1
            self._settle_until = now + self._duration("settling_s")
            for lease in self._standing_leases():
                lease.restored_at = now
                notice = lease.preemption
                if notice is not None:
                    notice.id = self._new_id("pr_")
                    notice.created, notice.cut_short = now, None
                    notice.delivered_at = now if lease.spec.simulated else None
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

    def _take_drop(self, target: str) -> bool:
        with self._lock:
            path = urlsplit(target).path
            for index, wanted in enumerate(self._drops):
                if path.startswith(wanted):
                    del self._drops[index]
                    return True
            return False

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
        bench = role == "benchmark"
        return {
            "default_priority": 3,
            "priority_ceiling": 3,
            "preemption": "opt_in" if bench else "notified",
            "idle_evict_after": 1800 if role == "interactive_chat" else None,
            "presence_rule": False,
            "min_runtime_s": 600 if bench else self._setting("min_runtime_s"),
            "reacquire_hold_s": 300 if bench else self._setting("reacquire_hold_s"),
            **row,
        }

    def _key_row(self, key_id: str | None) -> dict[str, Any] | None:
        if key_id is None:
            return None
        for row in self._policy.get("keys", []):
            if row["key_id"] == key_id:
                return row
        return None

    def _stored_tenants(self, who: _Principal) -> tuple[str, ...]:
        """The tenants of the key's own stored row; none for a key with the built-in one."""
        row = self._key_row(who.key_id)
        return tuple(row["tenants"]) if row else ()

    def _match_tenant(self, who: _Principal, holder: str = "") -> tuple[str, str]:
        """``X-SF-Client`` to (tenant, ``tenant_matched_by``): a name, a label, else the default."""
        label = who.client.lower()
        allowed = self._stored_tenants(who)
        names = allowed or tuple(t["name"] for t in self._policy.get("tenants", []))
        if label in names:
            return label, "name"
        if label:
            for name in names:
                patterns = (self._tenant_row(name) or {}).get("labels") or []
                if any(fnmatch.fnmatchcase(label, p.lower()) for p in patterns):
                    return name, "label"
        row = self._key_row(who.key_id)
        if label and self.protocol == "vt.2":
            self._unmatched_labels.setdefault(who.client[:64], None)
        if row is not None:
            return row["default_tenant"], "default"
        for name in (label, holder.strip().lower()):
            if _is_tenant(name):
                return name, "default"
        return "local", "default"

    def _root(self, key_id: str | None) -> str | None:
        while key_id is not None and key_id in self._continued:
            key_id = self._continued[key_id]
        return key_id

    def _same_principal(self, one: str | None, other: str | None) -> bool:
        return self._root(one) == self._root(other)

    def _is_holder(self, who: _Principal, spec: _Spec, lease: _Lease | None = None) -> bool:
        """BROKER.md section 10: the same principal, and not another holder's label."""
        if not self._same_principal(who.key_id, spec.key_id):
            return False
        client = who.client.lower()
        if not client or (who.job and who.job == spec.job_id):
            return True
        if client in (spec.holder.lower(), (spec.client_label or "").lower()):
            return True
        if client != _family(spec.holder):
            return False
        others = self._standing_leases()
        return not any(x is not lease and x.spec.holder.lower() == client for x in others)

    def _kind_of(self, spec: _Spec) -> str:
        if self.protocol == "vt.2" and self._tenant(spec.tenant).get("role") == "benchmark":
            return "benchmark"
        return _kind(spec.holder)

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

    def _record(
        self,
        actor: str,
        action: str,
        target: str,
        *,
        old: dict[str, Any] | None = None,
        new: dict[str, Any] | None = None,
        tenant: str | None = None,
    ) -> None:
        """One audit line: closed fields, never a model id, holder text or key name."""
        self._audit_id += 1
        kind, _, name = target.partition("/")
        if name:
            target = f"{kind}/{re.sub(r'[^A-Za-z0-9._-]', '-', name)[:64]}"
        self._audit.append(
            {
                "id": self._audit_id,
                "at": self._now(),
                "actor": actor,
                "action": f"broker.{action}",
                "target": target,
                "old": old,
                "new": new,
                "tenant": tenant,
            }
        )

    def _record_cut(self, lease: _Lease, devices: list[int], *, forced: bool) -> None:
        notice = lease.preemption
        self._record(
            "broker",
            "preempted",
            f"leases/{lease.id}",
            old={"priority": lease.priority, "devices": list(devices)},
            new={
                "reason_code": notice.reason_code if notice else "manual",
                "by_priority": notice.by_priority if notice else None,
                "for_request": notice.for_request if notice else None,
                "forced": forced,
            },
            tenant=lease.spec.tenant,
        )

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
                self._deliver(lease)
                return
            lease.vacate_delivery = "failed"
            now = self._now()
            lease.vacate_deadline = min(lease.vacate_deadline or now, now)
            lease.vacate_reask_at = now + _VACATE_WINDOW_S / self.speed
            notice = lease.preemption
            if notice is not None and not notice.forced and notice.reason_code != "term_ended":
                notice.cut_short = now
            self._version += 1

    def _booked(self, tenant: str, until: float | None) -> dict[int, int]:
        """-1: booked for this tenant before ``until``; 1: for somebody else, or it is kept off."""
        if not self.plan_ahead:
            return {}
        out: dict[int, int] = {}
        for override in self._overrides.values():
            doc = override.doc
            if until is not None and (doc.get("from") or 0.0) >= until:
                continue
            if doc["kind"] == "reserve_devices":
                mark = -1 if doc.get("tenant") == tenant else 1
            elif doc["kind"] == "pause_tenant" and tenant in _paused_tenants(doc):
                mark = 1
            else:
                continue
            for d in doc.get("devices") or self.cards:  # none named: all of them
                out[d] = max(mark, out.get(d, mark))
        return out

    def _cards_to_move_to(self, lease: _Lease, wanted: Iterable[int]) -> list[dict[str, Any]]:
        """Free cards that fit the holder, as many as it has; what the server would say."""
        if not self.plan_ahead:
            return []
        now, claim = self._now(), lease.spec.claims[0] if lease.spec.claims else {}
        end = lease.expected_end if (lease.expected_end or 0.0) > now else None
        booked = self._booked(lease.spec.tenant, end)
        out_of_question = {*wanted, *self._holders(), *(d for d, m in booked.items() if m > 0)}
        for other in self._standing_leases():
            if other is not lease and self._vacating(other):
                out_of_question |= {card["index"] for card in other.move_to}
        classes = claim.get("class_keys")
        if not classes and not claim.get("min_free_gib"):
            classes = sorted({self.cards[d].class_key for d in lease.devices})
        ask = {
            "name": "main",
            "count": len(lease.devices),
            "class_keys": classes,
            "min_free_gib": claim.get("min_free_gib"),
        }
        open_ = {d: (booked.get(d, 0),) for d in self.cards if d not in out_of_question}
        given = self._assign([ask], open_)
        return [
            {"index": d, "class_key": self.cards[d].class_key, "free_gib": self._free_gib(d)}
            for d in (given or {}).get("main", [])
        ]

    def _ask_to_vacate(
        self, lease: _Lease, requester: str, priority: int, wanted: Iterable[int] = ()
    ) -> None:
        now = self._now()
        if lease.vacate_deadline is not None and now < (lease.vacate_reask_at or 0.0):
            return
        window = _VACATE_WINDOW_S / self.speed
        lease.vacate_requested_at = now
        lease.vacate_requested_by = requester
        lease.vacate_deadline = now + window
        lease.vacate_reask_at = now + 2 * window
        lease.vacate_delivery = lease.vacate_delivery_status = None
        lease.move_to = self._cards_to_move_to(lease, wanted)
        self._version += 1
        body = {
            "lease_id": lease.id,
            "devices": list(lease.devices),
            "requester": requester,
            "requester_priority": priority,
            "deadline_s": window,
            "deadline_at": now + window,
            **({"move_to": copy.deepcopy(lease.move_to)} if lease.move_to else {}),
        }
        spec = lease.spec
        assert spec.vacate_url and spec.vacate_token
        self._outbox.put(("vacate", (lease.id, spec.vacate_url, spec.vacate_token, body)))
        if self._enforcing and lease.preemption is None:
            lease.preemption = _Notice(
                id=self._new_id("pr_"),
                reason_code="higher_priority",
                resource="gpu",
                devices=list(lease.devices),
                by_priority=priority,
                created=now,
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
            expected_end=now + spec.expected_duration_s / self.speed
            if spec.expected_duration_s
            else None,
        )
        self._leases[lease.id] = lease
        for model, where in list(self._models.items()):
            if where["lease"] is None and where["device"] in devices:
                del self._models[model]  # an idle model gives way to the grant
        family = _family(spec.holder)
        self._holds = [
            h
            for h in self._holds
            if not (
                h.family == family
                and self._same_principal(h.key_id, spec.key_id)
                and h.devices & set(devices)
            )
        ]
        return lease

    def _preempt_mode(self, lease: _Lease) -> str:
        spec = lease.spec
        if "preempt_notice" in spec.caps:
            return "requeue"
        own_models = bool(spec.vacate_url and spec.model_ids)
        # Never a tenant that was only guessed.
        listed = self._tenant_row(spec.tenant) is not None and spec.matched_by != "default"
        if own_models and listed and self._tenant(spec.tenant)["preemption"] == "notified":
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
        for_request: str | None = None,
    ) -> None:
        mode = self._preempt_mode(lease)
        forced = mode != "ask" and reason_code != "term_ended"
        old = lease.preemption
        # A forced notice replaces an asked one; nothing replaces a forced one.
        if old is not None and (old.forced or not forced):
            return
        if "shrink" not in lease.spec.caps:
            devices = list(lease.devices)
        if grace_s is None:
            grace_s = lease.spec.grace_s or self._setting("grace_default_s")
            if mode != "requeue" and lease.spec.vacate_url:
                grace_s = _VACATE_WINDOW_S
        now = self._now()
        lease.preemption = _Notice(
            id=self._new_id("pr_"),
            reason_code=reason_code,
            resource="host_memory" if reason_code == "host_memory" else "gpu",
            devices=sorted(devices),
            by_priority=by_priority,
            created=now,
            total_s=grace_s / self.speed,
            forced=forced,
            seq=1 if old is None else old.seq + 1,
            delivered_at=now if lease.spec.simulated else None,
            for_request=for_request,
        )
        lease.phase = "preempting"
        if mode != "requeue" and lease.spec.vacate_url and lease.spec.vacate_token:
            self._ask_to_vacate(lease, "studioforge", by_priority or 1)
        self._notice_event(lease)

    def _deadline(self, notice: _Notice) -> float:
        """The grace in full from delivery; an unseen notice waits a little longer for that."""
        start = notice.delivered_at
        if start is None:
            start = min(self._now(), notice.created + self._duration("notice_delivery_s"))
        deadline = start + notice.total_s
        return deadline if notice.cut_short is None else min(deadline, notice.cut_short)

    def _deliver(self, lease: _Lease) -> None:
        notice = lease.preemption
        if notice is not None and notice.delivered_at is None:
            notice.delivered_at = self._now()
            self._version += 1

    def _notice_event(self, lease: _Lease) -> None:
        notice = lease.preemption
        assert notice is not None
        self._lease_event(
            "lease.preempt_notice",
            lease,
            resource=notice.resource,
            reason_code=notice.reason_code,
            by_priority=notice.by_priority,
            deadline_in_s=round(max(0.0, self._deadline(notice) - self._now()), 3),
        )

    def _end_lease(
        self, lease: _Lease, phase: str, end_reason: str, *, forced: bool = True
    ) -> None:
        if phase == "preempted":
            self._record_cut(lease, lease.devices, forced=forced)
        lease.ended_at = self._now()
        lease.phase = phase
        lease.end_reason = end_reason
        lease.claim_deadline = None
        lease.preemption = None
        for model, where in list(self._models.items()):
            if where["lease"] == lease.id:
                del self._models[model]
        if phase != "preempted":
            name = "lease.expired" if phase == "expired" else "lease.released"
            self._lease_event(name, lease, end_reason=end_reason)

    def _successor(
        self, lease: _Lease, *, claim_missed: bool = False, notice: _Notice | None = None
    ) -> str | None:
        """Queue the same request again with its original time; its id."""
        if lease.spec.simulated or not self._enforcing:
            return None
        ticket = self._new_ticket(lease.spec, lease.origin_at)
        ticket.predecessor = lease.id
        ticket.waited_before = lease.waited
        if notice is None or notice.reason_code != "term_ended":
            ticket.held = lease.held + max(0.0, self._now() - lease.created_at)
        if claim_missed:
            ticket.claim_misses = lease.claim_misses + 1
            ticket.dormant = ticket.claim_misses >= 2
        if notice is not None and notice.reason_code == "term_ended":
            ticket.rank_at = self._now()
        elif notice is not None and notice.for_request:
            ticket.yields_to = notice.for_request
            ticket.yield_until = self._now() + self._duration("cut_yield_s")
        self._tickets[ticket.id] = ticket
        lease.successor = ticket.id
        self._request_event("request.queued", ticket)
        return ticket.id

    def _let_go(self, lease: _Lease, requeue: bool | None, *, by_holder: bool) -> str | None:
        """A lease is given up (BROKER.md section 4, "Leaving in time")."""
        vt2 = self.protocol == "vt.2"
        notice = lease.preemption
        if vt2 and notice is not None and self._preempt_mode(lease) == "requeue":
            self._end_lease(lease, "preempted", "preempted", forced=False)
            wanted = by_holder if requeue is None else requeue
            successor = self._successor(lease, notice=notice) if wanted else None
            self._lease_event("lease.preempted", lease, successor_request=successor, forced=False)
            return successor
        again = self._enforcing and requeue is True
        self._end_lease(lease, "released", "yielded" if again else "released")
        if again:
            return self._successor(lease)
        self._hold_for_reacquire(lease)
        return None

    def _hold_for_reacquire(self, lease: _Lease) -> None:
        spec = lease.spec
        if not self._enforcing or spec.protocol != "vt.1" or spec.simulated:
            return
        seconds = self._tenant(spec.tenant)["reacquire_hold_s"] / self.speed
        if seconds > 0:
            until = self._now() + seconds
            hold = _Hold(set(lease.devices), spec.key_id, _family(spec.holder), until)
            self._holds.append(hold)

    def _force_end(self, lease: _Lease) -> None:
        mode = self._preempt_mode(lease)
        notice = lease.preemption
        if lease.spec.model_ids:
            self._record(
                "broker",
                "forced_unload",
                f"leases/{lease.id}",
                new={
                    "devices": list(lease.devices),
                    "reason_code": notice.reason_code if notice else "manual",
                },
                tenant=lease.spec.tenant,
            )
        self._end_lease(lease, "preempted", "preempted")
        successor = self._successor(lease, notice=notice) if mode == "requeue" else None
        self._lease_event("lease.preempted", lease, successor_request=successor, forced=True)

    def _state_word(self, lease: _Lease) -> str:
        if not lease.standing:
            return {"preempted": "vacating", "expired": "expiring"}.get(lease.phase, "idle")
        forced = lease.preemption is not None and lease.preemption.forced
        if forced or self._vacating(lease):
            return "vacating"
        expires = lease.expires_at
        cap = 300.0 / self.speed
        ttl = None if expires is None else lease.ttl_real
        if expires is not None and expires - self._now() <= min(cap, lease.ttl_real * 0.25):
            return "expiring"
        idle = self._now() - lease.renewed_at
        return "idle" if idle >= (cap if ttl is None else min(cap, ttl * 0.5)) else "active"

    def _view(
        self,
        lease: _Lease,
        who: _Principal,
        *,
        extended: bool | None = None,
        reveal: bool = False,
        filtered: bool | None = None,
    ) -> dict[str, Any]:
        """The vt.1 record; on a vt.2 server (or ``extended``) with the added fields."""
        extended = self.protocol == "vt.2" if extended is None else extended
        spec = lease.spec
        now = self._now()
        mine = who.admin or self._is_holder(who, spec, lease)
        # Old callers see what they always saw; an emptied field would tell them something false.
        hidden = extended and not mine and (who.vt2 if filtered is None else filtered)
        expires = lease.expires_at
        left = None if expires is None or not lease.standing else max(0.0, expires - now)
        retry = None
        if left is not None:
            retry = max(1, int(min(left, _RETRY_CAP_S)))
        view: dict[str, Any] = {
            "id": lease.id,
            "devices": list(lease.devices),
            "holder": spec.tenant if hidden else spec.holder,
            "model_ids": list(spec.model_ids),
            "reason": spec.reason,
            "priority": lease.priority,
            "created_at": lease.created_at,
            "last_activity_at": lease.renewed_at,
            "idle_ttl_s": spec.idle_ttl_s,
            "idle_s": round(max(0.0, now - lease.renewed_at)),
            "expires_at": expires,
            "state": self._state_word(lease),
            "holder_family": _family(spec.holder),
            "kind": self._kind_of(spec),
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
        classes = spec.claims[0].get("class_keys") if spec.claims else None
        if classes or lease.expected_end or spec.host_memory_gib:
            view["needs"] = {
                "min_free_gib": spec.claims[0].get("min_free_gib") if spec.claims else None,
                "class_keys": list(classes or []),
                "host_memory_gib": spec.host_memory_gib,
                "expected_end_at": lease.expected_end,
            }
        if lease.move_to and self._vacating(lease):
            view["vacate_move_to"] = copy.deepcopy(lease.move_to)
        view |= self._low_disks()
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
            tenant_matched_by=spec.matched_by,
            renew_within_s=self._renew_within(lease),
            server_time=now,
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
            term_ends_in_s=None
            if self._term_left(lease) is None
            else round(self._term_left(lease) or 0.0, 3),
            job_id=spec.job_id if mine else None,
            usage_mismatch=False,
            ended_at=lease.ended_at,
            end_reason=lease.end_reason,
            successor_request=lease.successor if mine else None,
            predecessor_lease=lease.predecessor if mine else None,
            epoch=self._epoch,
            warnings=list(spec.warnings),
            filtered=hidden,
        )
        if hidden:
            for name in ("model_ids", "reason", "instances", "job_id"):
                view.pop(name, None)
            for name in ("successor_request", "predecessor_lease"):
                view.pop(name, None)
            view["holder_identity"] = spec.tenant
            view["holder_family"] = _family(spec.tenant)
        return view

    def _notice_view(self, notice: _Notice) -> dict[str, Any]:
        deadline = self._deadline(notice)
        return {
            "id": notice.id,
            "seq": notice.seq,
            "reason_code": notice.reason_code,
            "resource": notice.resource,
            "devices": list(notice.devices),
            "by_priority": notice.by_priority,
            "deadline_at": deadline,
            "deadline_in_s": self._left(deadline),
            "at_deadline": "forced" if notice.forced else "asked",
            "delivered": notice.delivered_at is not None,
        }

    def _renew_within(self, lease: _Lease) -> float | None:
        """A quarter of the TTL, and at most 20 s while the holder has no event stream open."""
        if not lease.standing:
            return None
        bounds = [] if lease.spec.idle_ttl_s is None else [lease.ttl_real / 4]
        if not any(self._same_principal(k, lease.spec.key_id) for k in self._streams.values()):
            bounds.append(20.0 / self.speed)
        return round(min(bounds), 3) if bounds else None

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

    def _active(self, doc: Mapping[str, Any]) -> bool:
        return doc.get("from") is None or doc["from"] <= self._now()

    def _paused_on(self, tenant: str, device: int) -> _Override | None:
        for override in self._overrides.values():
            doc = override.doc
            if doc["kind"] != "pause_tenant" or tenant not in _paused_tenants(doc):
                continue
            if self._active(doc) and (not doc.get("devices") or device in doc["devices"]):
                return override
        return None

    def _held_for(self, device: int, spec: _Spec) -> _Hold | None:
        """Another holder's ``reacquire_hold`` on the card; only class 1 passes it."""
        now = self._now()
        for hold in self._holds:
            if device not in hold.devices or hold.until <= now:
                continue
            if hold.family == _family(spec.holder) and self._same_principal(
                hold.key_id, spec.key_id
            ):
                continue
            return None if self._effective(spec)[0] == 1 else hold
        return None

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
        if not self._enforcing:
            return None
        if self._paused_on(spec.tenant, device) is not None:
            return "tenant_paused"
        taken = device in self._occupied and not self._own_memory(device, spec.pids)
        if taken and not allow_occupied:
            return "occupied"
        override = self._reservation(device)
        if override is not None and override.doc["tenant"] != spec.tenant:
            return "reserved"
        if self._held_for(device, spec) is not None:
            return "reacquire_hold"
        if device in set_aside:
            return "set_aside"
        return None

    def _wants(self, spec: _Spec, device: int) -> bool:
        card = self.cards[device]
        return any(
            device in c["devices"]
            if c.get("devices")
            else c.get("class_key") in (None, card.class_key)
            for c in spec.claims
            if not c.get("optional")
        )

    def _waiting_first(self, device: int, priority: int) -> str | None:
        """Why a ``vt.1`` call of this class may not have the card: a ticket ranks before it."""
        found = None
        for ticket in self._tickets.values():
            if ticket.done or ticket.dormant:
                continue
            boost = self._override_for("outrank_all", ticket.spec.tenant, ticket.id, None)
            if boost is None and ticket.priority > priority:
                continue
            if self._set_aside.get(device) == ticket.id:
                return "set_aside"
            if self._wants(ticket.spec, device) and not self._barred(device, ticket.spec, {}):
                found = "queued_ahead"
        return found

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
                    if claim.get("class_keys") and card.class_key not in claim["class_keys"]:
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

    # -- the scheduler ------------------------------------------------------------------

    def _tick(self) -> None:
        now = self._now()
        for override in list(self._overrides.values()):
            until = override.doc.get("until")
            if until is not None and until <= now:
                del self._overrides[override.id]
                self._version += 1
        if any(h.until <= now for h in self._holds):
            self._holds = [h for h in self._holds if h.until > now]
            self._version += 1
        for lease in self._standing_leases():
            self._tick_lease(lease, now)
        self._tick_disks()
        if self._enforcing:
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
        due = notice is not None and now >= self._deadline(notice)
        if lease.claim_deadline is not None and now >= lease.claim_deadline:
            self._end_lease(lease, "expired", "claim_missed")
            self._successor(lease, claim_missed=True)
        elif notice is not None and notice.forced and due:
            self._force_end(lease)
        elif lease.expires_at is not None and now >= lease.expires_at:
            self._end_lease(lease, "expired", "ttl_expired")
        elif notice is not None and due and notice.reason_code != "term_ended":
            # An asked notice nobody followed: a term stays, a vt.1 window is over.
            lease.preemption = None
            lease.phase = "active" if lease.claim_deadline is None else "pending_claim"
            self._version += 1

    def _disk_level(self, free: float | None) -> str:
        if free is None:
            return "unknown"
        if free < self._setting("disk_critical_gib"):
            return "critical"
        return "low" if free < self._setting("disk_low_gib") else "ok"

    def _disks(self) -> dict[str, float | None]:
        return {"system_disk": self._disk_free, "model_disk": self._model_disk_free}

    def _tick_disks(self) -> None:
        for name, free in self._disks().items():
            level, told = self._disk_level(free), self._disks_told.get(name)
            if (level == "critical" and told != "critical") or (level == "low" and told is None):
                self._disks_told[name] = level
                self._emit("disk.low", None, {"level": level, "resource": name, "gib": free})
            elif free is not None and free > self._setting("disk_low_gib") * 1.1:
                self._disks_told.pop(name, None)

    def _low_disks(self) -> dict[str, Any]:
        rows = [
            {"disk": name, "free_gib": free, "level": self._disk_level(free)}
            for name, free in self._disks().items()
            if self._disk_level(free) in ("low", "critical")
        ]
        return {"disk_low": rows} if rows else {}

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
            or now - ticket.asked_at >= self._keepalive(spec)
        ):
            self._end_ticket(ticket, "expired", "request_expired")

    def _end_ticket(self, ticket: _Ticket, phase: str, error: str) -> None:
        ticket.phase = phase
        ticket.error = error
        ticket.ended_at = self._now()
        ticket.position = None
        ticket.blocked_by = []
        self._request_event("request.ended", ticket)

    def _keepalive(self, spec: _Spec) -> float:
        return (spec.keepalive_s or self._setting("request_keepalive_s")) / self.speed

    def _rank(self, ticket: _Ticket) -> tuple[Any, ...]:
        boost = self._override_for("outrank_all", ticket.spec.tenant, ticket.id, None)
        return (0 if boost else 1, ticket.priority, ticket.rank_at, ticket.seq)

    def _ordered(self) -> list[_Ticket]:
        """The queue, best first; a successor stays behind the request it was cut for."""
        waiting = sorted((t for t in self._tickets.values() if not t.done), key=self._rank)
        now = self._now()
        for ticket in list(waiting):
            if not ticket.yields_to or now >= ticket.yield_until:
                continue
            target = next((x for x in waiting if x.id == ticket.yields_to), None)
            if target is not None and waiting.index(target) > waiting.index(ticket):
                waiting.remove(ticket)
                waiting.insert(waiting.index(target) + 1, ticket)
        return waiting

    def _schedule(self, now: float) -> None:
        waiting = self._ordered()
        set_aside: dict[int, str] = {}
        self._override_notices()
        for ticket in waiting:
            if ticket.dormant:
                self._blocked(ticket, [{"code": "dormant"}])
                continue
            phase = self._place(ticket, set_aside, now)
            if phase is not None and phase != ticket.phase:
                ticket.phase = phase
                self._request_event("request.updated", ticket)
        self._set_aside = set_aside
        self._term_notices([t for t in waiting if not t.done and not t.dormant])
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

    def _leaving(self, override: _Override, lease: _Lease) -> list[int]:
        """The cards a standing lease is in the way of an override on."""
        doc = override.doc
        if doc["kind"] == "reserve_devices":
            if lease.spec.tenant == doc["tenant"]:
                return []
            return sorted(set(lease.devices) & set(doc["devices"]))
        if doc["kind"] != "pause_tenant" or lease.spec.tenant not in _paused_tenants(doc):
            return []
        return sorted(set(lease.devices) & set(doc.get("devices") or lease.devices))

    def _override_notices(self) -> None:
        for override in self._overrides.values():
            if not override.doc.get("preempt") or not self._active(override.doc):
                continue
            for lease in self._standing_leases():
                cards = self._leaving(override, lease)
                asked = f"{lease.id}:{cards}"
                notice = lease.preemption
                if not cards or asked in override.asked or (notice is not None and notice.forced):
                    continue
                override.asked.add(asked)
                self._notice(lease, cards, "reservation", None)

    def _term_left(self, lease: _Lease) -> float | None:
        """Real seconds of its term a class 2 or 3 lease has left; class 1 has none."""
        if lease.priority == 1 or not lease.standing:
            return None
        term = self._setting(f"term_class{lease.priority}_s") / self.speed
        return max(0.0, term - lease.held - (self._now() - lease.created_at))

    def _term_notices(self, waiting: list[_Ticket]) -> None:
        """Ask a class 3 lease past its term to hand over, while somebody waits for its cards."""
        for lease in self._standing_leases():
            wanting = next(
                (
                    t
                    for t in waiting
                    if t.phase != "preparing"
                    and any(
                        self._wants(t.spec, d) and not self._barred(d, t.spec, {})
                        for d in lease.devices
                    )
                ),
                None,
            )
            notice = lease.preemption
            if notice is None:
                due = lease.priority == 3 and self._term_left(lease) == 0
                cuttable = self._preempt_mode(lease) == "requeue"
                if due and wanting and cuttable and not self._guarded(lease, wanting.priority):
                    cards = list(lease.devices)
                    self._notice(lease, cards, "term_ended", None, for_request=wanting.id)
            elif notice.reason_code == "term_ended" and notice.for_request and not wanting:
                lease.preemption = None  # nobody wants the cards any more
                lease.phase = "active" if lease.claim_deadline is None else "pending_claim"
                self._version += 1

    def _place(self, ticket: _Ticket, set_aside: dict[int, str], now: float) -> str | None:
        """Grant ``ticket``, start freeing cards for it, or say what is in the way."""
        spec = ticket.spec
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
            lease = self._leases[lease_id]
            self._notice(lease, cards, reason, ticket.priority, for_request=ticket.id)
        blocked = []
        for lease_id in sorted({holders[d].id for d in chosen if d in holders}):
            lease = self._leases[lease_id]
            until = self._deadline(lease.preemption) if lease.preemption else None
            blocked.append(
                self._held("held", lease, sorted(set(chosen) & set(lease.devices)), until)
            )
        for d in chosen:
            set_aside[d] = ticket.id
        self._blocked(ticket, blocked)
        return "preparing"

    def _guarded(self, lease: _Lease, priority: int) -> bool:
        """A class 3 guard holds against class 2 only; a class 2 guard against every class."""
        if lease.guard_until is None or self._now() >= lease.guard_until:
            return False
        return not (lease.priority == 3 and priority == 1)

    def _may_cut(self, lease: _Lease, priority: int, boost: bool, now: float) -> bool:
        if self._preempt_mode(lease) == "ask":
            return False
        if boost:
            return self._override_for("outrank_all", lease.spec.tenant, None, lease.id) is None
        if lease.priority <= priority or self._guarded(lease, priority):
            return False
        minimum = self._tenant(lease.spec.tenant)["min_runtime_s"] / self.speed
        return priority == 1 or now - lease.created_at >= minimum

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
        for d in sorted(self.cards):
            if not self._wants(ticket.spec, d):
                continue
            why = self._barred(d, ticket.spec, set_aside)
            if d in holders and why not in ("occupied", "tenant_paused"):
                leased.setdefault(holders[d].id, []).append(d)
            elif why:
                plain.setdefault(why, []).append(d)
        for code, devices in plain.items():
            entry: dict[str, Any] = {"code": code, "devices": devices}
            until = None
            if code == "reserved":
                override = self._reservation(devices[0])
                until = override.doc.get("until") if override else None
            elif code == "tenant_paused":
                paused = self._paused_on(ticket.spec.tenant, devices[0])
                until = paused.doc.get("until") if paused else None
                entry["tenant"] = ticket.spec.tenant
            elif code == "reacquire_hold":
                hold = self._held_for(devices[0], ticket.spec)
                until = hold.until if hold else None
            if code in ("reserved", "tenant_paused", "reacquire_hold"):
                entry.update(until=until, until_in_s=self._left(until))
            out.append(entry)
        for lease_id, devices in leased.items():
            lease = self._leases[lease_id]
            if self._guarded(lease, ticket.priority) and lease.priority > ticket.priority:
                out.append(self._held("guarded", lease, devices, lease.guard_until))
            else:
                until = self._deadline(lease.preemption) if lease.preemption else None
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
        lease.waited = ticket.waited_before + max(0.0, self._now() - ticket.queued_at)
        lease.claim_misses = ticket.claim_misses
        lease.held = ticket.held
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
        while self._audit and now - self._audit[0]["at"] > _KEEP_AUDIT_S / self.speed:
            del self._audit[0]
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
            rank_at=created_at,
        )

    def _operation(self, ticket: _Ticket, who: _Principal) -> dict[str, Any]:
        spec = ticket.spec
        now = self._now()
        mine = self._is_holder(who, spec)
        expires = None
        if not ticket.done:
            expires = min(
                ticket.queued_at + spec.max_wait_s / self.speed,
                ticket.asked_at + self._keepalive(spec),
            )
        waited_until = ticket.ended_at if ticket.ended_at is not None else now
        waited = ticket.waited_before + max(0.0, waited_until - ticket.queued_at)
        metadata = {
            "phase": ticket.phase,
            "tenant": spec.tenant,
            "tenant_matched_by": spec.matched_by,
            "server_time": now,
            "waited_total_s": round(waited, 3),
            "dormant": ticket.dormant,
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
                return self._idempotent(method, path, query, headers, body)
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
        client = (headers.get("x-sf-client") or "").strip()
        job = headers.get("x-sf-job") or None
        vt2 = headers.get("x-sf-protocol", "").strip().lower() == "vt.2"
        if self._keys is None:
            return _Principal("local", None, "admin", client, job, vt2)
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
        who = _Principal("key", key.id, key.scope, client, job, vt2)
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
        if parts == ["api", "status"]:
            if method != "GET":
                return not_allowed
            return self._status(self._authenticate(headers, "read"))
        loads = parts[:2] == ["api", "models"] and len(parts) > 3 and parts[-1] == "load"
        if loads or parts == ["v1", "chat", "completions"]:
            if method != "POST":
                return not_allowed
            who = self._authenticate(headers, "inference")
            if not loads:
                return self._chat(who, headers, body)
            return self._load_model(who, unquote("/".join(parts[2:-1])), query, headers, body)
        if parts[:3] != ["api", "broker", "v1"] or not vt2 or len(parts) < 4:
            return not_found
        name, rest = parts[3], parts[4:]
        #: route -> {method: scope needed}
        table: dict[tuple[str, int], dict[str, str]] = {
            ("whoami", 0): {"GET": "read"},
            ("state", 0): {"GET": "read"},
            ("plan", 0): {"GET": "read"},
            ("requests", 0): {"GET": "read"},
            ("requests", 1): {"GET": "read", "PATCH": "inference", "DELETE": "inference"},
            ("events", 0): {"GET": "read"},
            ("presence", 0): {"PUT": "inference"},
            ("tenants", 0): {"GET": "read"},
            ("tenants", 1): {"PATCH": "admin"},
            ("policy", 0): {"GET": "admin", "PUT": "admin"},
            ("keys", 2): {"GET": "admin", "PUT": "admin"},
            ("overrides", 0): {"GET": "read", "POST": "inference"},
            ("overrides", 1): {"PATCH": "inference", "DELETE": "inference"},
            ("preemptions", 0): {"POST": "admin"},
            ("audit", 0): {"GET": "inference"},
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
        if name == "plan":
            return _Reply(200, self._plan(who))
        if name == "requests":
            if rest:
                return self._one_request(method, rest[0], query, who, body)
            rows = [self._operation(t, who) for t in self._ordered()]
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
            if rest and method == "PATCH":
                return self._patch_override(rest[0], who, body)
            if rest:
                return self._delete_override(rest[0], who)
            if method == "POST":
                return self._create_override(who, body)
            rows = [self._override_view(o, who) for o in self._overrides.values()]
            return _Reply(200, {"overrides": rows, "count": len(rows)})
        if name == "preemptions":
            return self._preempt_by_hand(who, body)
        return self._audit_page(who, query)

    def _audit_page(self, who: _Principal, query: Mapping[str, str]) -> _Reply:
        """Newest first. Below admin: the lines of the key's own tenants, without the actor."""
        try:
            limit = min(1000, max(1, int(query.get("limit", 100))))
            since = float(query.get("since", 0))
            cursor = int(query["cursor"]) if "cursor" in query else None
        except ValueError:
            raise _bad("limit, since and cursor are numbers", "limit") from None
        entries = [
            e
            for e in reversed(self._audit)
            if e["at"] >= since and (not cursor or e["id"] < cursor)
        ]
        if not who.admin:
            own = set(self._stored_tenants(who))
            entries = [
                {k: v for k, v in e.items() if k != "actor"} for e in entries if e["tenant"] in own
            ]
        page = copy.deepcopy(entries[:limit])
        following = page[-1]["id"] if len(entries) > limit else None
        return _Reply(200, {"entries": page, "count": len(page), "next_cursor": following})

    # -- the stubs: status, load, chat --------------------------------------------------

    def _status(self, who: _Principal) -> _Reply:
        rows = [self._view(x, who) for x in self._standing_leases()]
        return _Reply(200, {"version": "0.0.0-fake", "leases": rows})

    def _load_model(
        self,
        who: _Principal,
        model: str,
        query: Mapping[str, str],
        headers: Mapping[str, str],
        body: Any,
    ) -> _Reply:
        named = body.get("lease_id") if isinstance(body, dict) else None
        lease_id = named or query.get("lease_id") or headers.get("x-sf-lease")
        if lease_id is not None and not isinstance(lease_id, str):
            raise _bad("lease_id is a string", "lease_id")
        self._serve_model(who, model, lease_id, chat=False)
        where = self._models[model]
        reply = {"id": model, "status": "loaded", "devices": [where["device"]]}
        return _Reply(200, {**reply, "lease_id": where["lease"]})

    def _chat(self, who: _Principal, headers: Mapping[str, str], body: Any) -> _Reply:
        model = body.get("model") if isinstance(body, dict) else None
        if not isinstance(model, str) or not model:
            raise _bad("model is required", "model")
        self._serve_model(who, model, headers.get("x-sf-lease"), chat=True)
        message = {"role": "assistant", "content": "ok"}
        return _Reply(
            200,
            {
                "id": "chatcmpl-" + secrets.token_hex(6),
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            },
        )

    def _serve_model(
        self, who: _Principal, model: str, lease_id: str | None, *, chat: bool
    ) -> None:
        """Load ``model`` if this call may (BROKER.md section 4); raise if not."""
        up = self._models.get(model)
        if lease_id:
            lease = self._leases.get(lease_id)
            if lease is None:
                raise self._no_lease(lease_id)
            if not self._may_touch(who, lease):
                raise self._not_yours(lease)
            if not lease.standing:
                if lease.phase == "preempted" and self.protocol == "vt.2":
                    raise self._preempted(lease)
                raise self._no_lease(lease_id)
            if chat and up is not None and up["lease"] == lease.id:
                return
            if lease.preemption is not None and lease.preemption.forced:
                view = self._notice_view(lease.preemption)
                raise _Refuse(
                    503,
                    "preempting",
                    "this lease is being preempted: nothing was loaded",
                    retry_after=5,
                    details={"preemption": view},
                    extra={"preemption": view},
                )
            self._load(model, lease.id, lease.devices[0])
            return
        gone = self._preempted_holder(who)
        if gone is not None:
            raise self._preempted(gone)
        if chat and up is not None:
            if up["lease"] is None and up["device"] in self._set_aside:
                raise _Refuse(503, "priority_hold", "the model is being moved", retry_after=15)
            return
        holders = self._holders()
        tenant = self._match_tenant(who)[0]
        spec = _Spec(tenant, who.client or "anonymous", [], key_id=who.key_id)
        free = [
            d for d in self.cards if d not in holders and not self._barred(d, spec, self._set_aside)
        ]
        if free:
            self._load(model, None, free[0])
            return
        if holders:
            lease = next(iter(holders.values()))
            fact = {"id": lease.id, "kind": self._kind_of(lease.spec), "devices": lease.devices}
            raise _Refuse(507, "gpu_leased", "every card is leased", details={"lease": fact})
        raise _Refuse(503, "priority_hold", "no card may be used now", retry_after=15)

    def _load(self, model: str, lease_id: str | None, device: int) -> None:
        self._models[model] = {"lease": lease_id, "device": device}
        self._loads.append(model)

    def _preempted_holder(self, who: _Principal) -> _Lease | None:
        """The preempted lease a call without a lease id still comes under, if any."""
        if not self._enforcing:
            return None
        client = who.client.lower()
        for lease in reversed(list(self._leases.values())):
            spec = lease.spec
            if lease.phase != "preempted" or spec.simulated:
                continue
            if not self._same_principal(who.key_id, spec.key_id):
                continue
            names = (spec.holder.lower(), (spec.client_label or "").lower(), _family(spec.holder))
            if (client not in names) if client else spec.client_label is not None:
                continue
            newer = any(
                x.created_at > lease.created_at
                and x.spec.holder == spec.holder
                and self._same_principal(x.spec.key_id, spec.key_id)
                for x in self._leases.values()
            )
            successor = self._tickets.get(lease.successor or "")
            if not newer and not (successor is not None and successor.done):
                return lease
        return None

    def _capabilities(self) -> dict[str, Any]:
        features = list(_VT1_FEATURES)
        if self.protocol == "vt.2" and self.mode != "off":
            features += ["broker_v1", "gpu_plan"]
        if self._enforcing:
            features += _ENFORCE_FEATURES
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
        method: str,
        path: str,
        query: Mapping[str, str],
        headers: Mapping[str, str],
        body: Any,
    ) -> _Reply | Callable[[_Handler], None]:
        """``Idempotency-Key`` on every changing call: done once, answered with the present."""
        key = headers.get("idempotency-key")
        changing = method in ("POST", "PATCH", "DELETE") and path.startswith(
            ("/api/leases", "/api/broker/v1/")
        )
        if self.protocol == "vt.1" or not key or not changing:
            return self._route(method, path, query, headers, body)
        who = self._authenticate(headers, "read")
        holder = body.get("holder") if isinstance(body, dict) else None
        tenant = self._match_tenant(who, holder if isinstance(holder, str) else "")[0]
        slot = (self._root(who.key_id), tenant, f"{method} {path}", key)
        sent = json.dumps([body, sorted(query.items())], sort_keys=True)
        digest = hashlib.sha256(sent.encode()).hexdigest()
        entry = self._idempotency.get(slot)
        if entry is not None:
            if entry["digest"] != digest:
                raise _Refuse(422, "idempotency_mismatch", "that key was used with another body")
            if entry["made"] is None:
                raise _Refuse(409, "idempotency_in_progress", "still being answered", retry_after=2)
            return self._present_state(entry, who)
        entry = {"digest": digest, "made": None, "reply": None, "at": self._now()}
        self._idempotency[slot] = entry
        try:
            reply = self._route(method, path, query, headers, body)
        except BaseException:
            # A refusal is not kept: asking again may well succeed.
            self._idempotency.pop(slot, None)
            raise
        if not isinstance(reply, _Reply) or reply.status >= 300:
            self._idempotency.pop(slot, None)
        else:
            entry["reply"] = copy.deepcopy(reply)
            entry["made"] = self._made(method, path, reply)
        return reply

    def _made(self, method: str, path: str, reply: _Reply) -> tuple[str, str]:
        """What a changing call made or touched, to answer a repeat from."""
        parts = path.strip("/").split("/")
        body = reply.body or {}
        if parts[1] == "leases":
            if len(parts) == 2 and reply.status == 202:
                return "ticket", str(body["name"]).removeprefix("requests/")
            if len(parts) == 2:
                return "grant", body["id"]
            return ("released" if method == "DELETE" else "lease"), parts[2]
        if parts[3] == "requests" and len(parts) == 5:
            return "request", parts[4]
        if parts[3] == "overrides" and method != "DELETE":
            return "override", body["id"]
        if parts[3] == "preemptions":
            return "lease", body["id"]
        return "copy", ""

    def _ended(self, name: str, ident: str, phase: str, successor: str | None) -> _Refuse:
        facts = {name: ident, "phase": phase, "successor_request": successor}
        message = f"what that key made has ended: {ident} is {phase}"
        return _Refuse(409, "idempotency_ended", message, details=facts, extra=dict(facts))

    def _present_state(self, entry: Mapping[str, Any], who: _Principal) -> _Reply:
        (kind, ident), first = entry["made"], entry["reply"]
        if kind in ("grant", "lease", "released"):
            lease = self._leases.get(ident)
            if kind == "released":
                again = copy.deepcopy(first)
                if lease is not None:
                    again.body["released"] = self._view(lease, who)
                return again
            if lease is None or not lease.standing:
                phase = "released" if lease is None else lease.phase
                successor = None if lease is None else lease.successor
                raise self._ended("lease_id", ident, phase, successor)
            if kind == "grant":
                reply = self._granted(lease, who)
            else:
                reply = _Reply(first.status, self._view(lease, who))
            reply.headers = dict(first.headers)
            return reply
        if kind in ("ticket", "request"):
            ticket = self._tickets.get(ident)
            if ticket is None:
                raise self._ended("request_id", ident, "expired", None)
            made = ticket.lease
            if kind == "ticket" and ticket.done and (made is None or not made.standing):
                phase = ticket.phase if made is None else made.phase
                successor = None if made is None else made.successor
                raise self._ended("request_id", ident, phase, successor)
            return _Reply(first.status, self._operation(ticket, who), dict(first.headers))
        if kind == "override":
            override = self._overrides.get(ident)
            if override is None:
                raise self._ended("override_id", ident, "ended", None)
            view = self._override_view(override, who)
            return _Reply(first.status, view, dict(first.headers))
        return copy.deepcopy(first)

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
                return self._acquire(who, headers, body)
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
            vt2_lease = True if lease.spec.protocol == "vt.2" else None
            return _Reply(200, self._view(lease, who, reveal=who.admin, filtered=vt2_lease))
        if method == "PATCH":
            self._check_patch(body)
        if lease is None:
            raise self._no_lease(lease_id)
        if not self._may_touch(who, lease):
            raise self._not_yours(lease)
        if not lease.standing:
            raise self._gone(lease, method)
        if method == "DELETE":
            unload = str(query.get("unload", "")).lower() not in ("false", "0")
            return self._release(lease, who, self._requeue_wish(query), unload=unload)
        by_holder = self._is_holder(who, lease.spec, lease)
        lease.renewed_at = self._now()
        if method == "PATCH":
            self._apply_patch(lease, body)
        if lease.standing:
            self._claim(lease)
        self._tick()
        if by_holder:
            self._deliver(lease)  # this reply carries the notice to its holder
        reply = _Reply(200, self._view(lease, who))
        if touch:
            reply.headers = {
                "Deprecation": "@1794182400",
                "Link": '<docs/MIGRATION.md>; rel="deprecation"',
            }
        return reply

    def _may_touch(self, who: _Principal, lease: _Lease) -> bool:
        return who.admin or self._is_holder(who, lease.spec, lease)

    def _not_yours(self, lease: _Lease) -> _Refuse:
        vt2 = self.protocol == "vt.2" and lease.spec.protocol == "vt.2"
        code = "not_your_lease" if vt2 else "permission_denied"
        return _Refuse(403, code, f"lease {lease.id} is not yours: another key or holder has it")

    def _claim(self, lease: _Lease) -> bool:
        if lease.claim_deadline is None:
            return False
        lease.claim_deadline = None
        lease.claim_misses = 0
        if lease.phase == "pending_claim":
            lease.phase = "active"
        self._version += 1
        return True

    def _no_lease(self, lease_id: str) -> _Refuse:
        message = f"no lease '{lease_id}'; GET /api/leases lists the standing ones"
        return _Refuse(404, "lease_not_found", message, param="lease_id")

    def _gone(self, lease: _Lease, method: str) -> _Refuse:
        plain = lease.spec.protocol != "vt.2" and lease.successor is None
        if self.protocol == "vt.1" or plain:
            return self._no_lease(lease.id)
        extra = {"phase": lease.phase, "successor_request": lease.successor}
        if lease.phase == "preempted" and method != "DELETE":
            return self._preempted(lease)
        refusal = self._no_lease(lease.id)
        refusal.extra, refusal.details = extra, dict(extra)
        return refusal

    def _preempted(self, lease: _Lease) -> _Refuse:
        extra = {"phase": "preempted", "successor_request": lease.successor}
        return _Refuse(
            503,
            "preempted",
            f"lease {lease.id} was preempted",
            retry_after=5,
            extra=extra,
            details=dict(extra),
        )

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
            "checkpoint_seq": lambda v: _is_int(v) and v >= 0,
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
        seq = body.get("checkpoint_seq")
        late = seq is not None and lease.checkpoint_seq is not None and seq <= lease.checkpoint_seq
        checkpoint = bool(body.get("checkpoint")) and not late
        guard = body.get("no_preempt_for_s")
        if guard:
            priority = lease.priority
            if "priority" in body:
                priority = self._effective(_replace_priority(lease.spec, body["priority"]))[0]
            if priority == 1:
                raise _Refuse(403, "priority_not_allowed", "a class 1 lease takes no guard")
            longest = self._setting("guard_max_s" if priority == 2 else "guard_class3_max_s")
            if (lease.guard_used and not checkpoint) or guard > longest:
                message = f"a guard is at most {longest:g} s, with a checkpoint since the last"
                raise _bad(message, "no_preempt_for_s", "no_preempt_too_long")
        if "priority" in body:
            lease.spec = _replace_priority(lease.spec, body["priority"])
            lease.priority, lease.clamped_by = self._effective(lease.spec, lease_id=lease.id)
        if "expected_remaining_s" in body:
            left = body["expected_remaining_s"]
            lease.expected_end = None if left is None else self._now() + left / self.speed
        if "pids" in body.get("usage", {}):
            lease.spec = copy.copy(lease.spec)
            lease.spec.pids = tuple(body["usage"]["pids"])
        if released:
            notice = lease.preemption
            if notice is not None and notice.forced:
                self._record_cut(lease, sorted(released), forced=False)
            lease.devices = [d for d in lease.devices if d not in released]
            for claim in lease.placed:
                claim["devices"] = [d for d in claim["devices"] if d not in released]
            for model, where in list(self._models.items()):
                if where["lease"] == lease.id and where["device"] in released:
                    del self._models[model]
            if notice is not None and set(notice.devices) & set(released):
                notice.devices = [d for d in notice.devices if d not in released]
                notice.seq += 1
                if not notice.devices:
                    lease.preemption = None
                    lease.phase = "active" if lease.claim_deadline is None else "pending_claim"
        if checkpoint:
            lease.guard_until, lease.guard_used = None, False
            lease.checkpoint_seq = lease.checkpoint_seq if seq is None else seq
            self._tick()  # a request that waited out the guard gets its notice in this reply
        if guard is not None:
            notice = lease.preemption
            if guard == 0:
                lease.guard_until = None
            elif notice is None or not notice.forced:  # a waiting notice wins over a guard
                lease.guard_until = self._now() + guard / self.speed
                lease.guard_used = True
        self._version += 1

    def _requeue_wish(self, query: Mapping[str, str]) -> bool | None:
        """``?requeue=``: None when not said (or on a vt.1 server, which has no such thing)."""
        word = query.get("requeue")
        if word is None or self.protocol == "vt.1":
            return None
        if word.lower() not in ("true", "false", "1", "0"):
            raise _bad("requeue is true or false", "requeue")
        return word.lower() in ("true", "1")

    def _release(
        self, lease: _Lease, who: _Principal, requeue: bool | None, *, unload: bool = True
    ) -> _Reply:
        if not unload:
            for where in self._models.values():
                if where["lease"] == lease.id:
                    where["lease"] = None
        by_holder = self._is_holder(who, lease.spec, lease)
        successor = self._let_go(lease, requeue, by_holder=by_holder)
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
        tenant, matched = self._match_tenant(who, holder)
        clamp = self._enforcing and self._flag("clamp_vt1", False)
        spec = _Spec(
            tenant=tenant,
            holder=holder,
            claims=[],
            key_id=who.key_id,
            key_cap=row.get("priority_ceiling") if row else None,
            priority_requested=priority,
            fixed=not ((aware and self._enforcing) or clamp),
            client_label=who.client or None,
            matched_by=matched,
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
        spec.label = check("label", lambda v: isinstance(v, str) and bool(_OPAQUE_RE.match(v)))
        spec.host_memory_gib = check("host_memory_gib", lambda v: _is_num(v) and v >= 0)
        if spec.host_memory_gib is None:  # what the tenant's row says its programs need
            spec.host_memory_gib = self._tenant(spec.tenant).get("host_memory_gib")
        spec.expected_duration_s = check("expected_duration_s", lambda v: _is_num(v) and v >= 0)
        check("class_keys", strings)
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
        keepalive = check("keepalive_s", lambda v: _is_num(v) and 60 <= v <= 7200)
        if keepalive is not None and keepalive > 900 and self._effective(spec)[0] != 3:
            keepalive = 900
            spec.warnings.append("keepalive_s above 900 is for class 3 only")
        spec.keepalive_s = keepalive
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
                "class_keys": body.get("class_keys"),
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
        wishes = {"class_keys": body["class_keys"]} if body.get("class_keys") else {}
        return {"name": "main", "devices": sorted(devices), **wishes}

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
        claim = spec.claims[0]
        holders = self._holders()
        priority = self._effective(spec)[0]
        auto: dict[str, Any] | None = None
        if len(spec.claims) > 1 or claim.get("class_key") or claim.get("optional"):
            raise _bad("claims need queueing: send Prefer: respond-async", "claims")

        as_before = spec.protocol == "vt.1" and not self._flag("vt1_refuse_occupied", False)

        def barred(d: int) -> str | None:
            if not self._enforcing:
                return None
            why = self._barred(d, spec, {}, allow_occupied=as_before)
            return why or self._waiting_first(d, priority)

        if claim.get("devices"):
            wanted = list(claim["devices"])
            clash = list({holders[d].id: holders[d] for d in wanted if d in holders}.values())
            if clash:
                raise self._conflict(wanted, clash, spec, priority)
            why = next((barred(d) for d in wanted if barred(d)), None)
            if why == "probe_unhealthy":
                raise _Refuse(503, "broker_not_ready", "the GPU reading is broken", retry_after=5)
            if why:
                wait_s = _CASE_WAIT_S.get(why, 15)
                raise _Refuse(
                    409,
                    "lease_conflict",
                    f"CUDA {wanted} is not available",
                    param="devices",
                    details={"code": why, "retry_after_s": wait_s},
                    retry_after=wait_s,
                )
        else:
            if not self._probe_healthy:
                raise _bad("the GPU probe did not answer", "devices", "placement_unavailable")
            end = None
            if spec.expected_duration_s:
                end = self._now() + spec.expected_duration_s / self.speed
            booked = self._booked(spec.tenant, end)
            usable = {
                d: (booked.get(d, 0),) for d in self.cards if d not in holders and not barred(d)
            }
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
                why = next((barred(d) for d in self.cards if d not in holders and barred(d)), None)
                if why:
                    details["code"] = why
                wait_s = _CASE_WAIT_S.get(why or "", 15)
                raise _Refuse(
                    409,
                    "lease_conflict",
                    "no card is free",
                    param="devices",
                    details={**details, "retry_after_s": wait_s},
                    retry_after=wait_s,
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
                self._ask_to_vacate(lease, spec.holder, priority, wanted)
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
        given = self._assign(required, now_free, spec.pids)
        at_once = given is not None and not self._memory_blocks(spec, ticket.priority)
        applied = {"Preference-Applied": "respond-async"}
        if not self._enforcing:
            raise _Refuse(409, "broker_disabled", "the broker takes no requests now")
        if not at_once:
            self._admit(spec)
        ticket.direct = True
        self._tickets[ticket.id] = ticket
        self._tick()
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
            if lease.spec.tenant != spec.tenant or lease.spec.protocol == "vt.1":
                continue  # vt.1 leases never count
            if spec.job_id is None or lease.spec.job_id == spec.job_id:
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
        owner = self._is_holder(who, ticket.spec)
        mine = who.admin or owner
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

            self._wake(ticket, owner)
            first = seen()
            deadline = time.monotonic() + wait / self.speed
            while True:
                if owner and not ticket.done:
                    ticket.asked_at = self._now()
                left = deadline - time.monotonic()
                if left <= 0 or ticket.done or seen() != first or self._down or self._closed:
                    break
                self._cond.wait(min(0.05, left))
            headers = {} if ticket.done else {"Retry-After": str(self._retry_after())}
            return _Reply(200, self._operation(ticket, who), headers)
        if not mine:
            raise _Refuse(403, "not_your_lease", "another key or holder made this request")
        if method == "PATCH":
            if not isinstance(body, dict) or set(body) != {"priority"}:
                raise _bad("only priority can be changed", "priority")
            if not _is_class(body["priority"]):
                raise _bad("priority is 1, 2 or 3", "priority")
            if not ticket.done:
                ticket.spec = _replace_priority(ticket.spec, body["priority"])
                ticket.asked_at = self._now()
                self._wake(ticket, owner)
                self._tick()
        elif not ticket.done:
            self._end_ticket(ticket, "cancelled", "request_cancelled")
            target = f"requests/{ticket.id}"
            self._record(who.actor, "request_cancelled", target, tenant=ticket.spec.tenant)
            self._tick()
        return _Reply(200, self._operation(ticket, who))

    def _wake(self, ticket: _Ticket, owner: bool) -> None:
        """A dormant ticket takes its turn again once its owner asks."""
        if owner and ticket.dormant and not ticket.done:
            ticket.dormant = False
            ticket.asked_at = self._now()
            self._version += 1
            self._tick()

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
        epoch, key_id = self._epoch, who.key_id
        return lambda handler: self._serve_stream(handler, stream_id, epoch, cursor, first, key_id)

    def _serve_stream(
        self,
        handler: _Handler,
        stream_id: int,
        epoch: int,
        cursor: int,
        first: list[dict[str, Any]],
        key_id: str | None,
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
                    self._seen(fresh, key_id)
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

    def _seen(self, events: list[dict[str, Any]], key_id: str | None) -> None:
        """A notice written to its holder's own stream is delivered."""
        with self._lock:
            for event in events:
                if not event["type"].endswith("lease.preempt_notice"):
                    continue
                lease = self._leases.get(event["data"]["lease_id"])
                if lease is not None and self._same_principal(key_id, lease.spec.key_id):
                    self._deliver(lease)

    # -- state, identity, presence, policy ----------------------------------------------

    def _plan(self, who: _Principal) -> dict[str, Any]:
        """``plan.schema.json``, from what the state says."""
        state, now = self._state(who), self._now()

        def span(override: _Override) -> dict[str, Any]:
            start = override.doc.get("from") or override.created_at
            until = override.doc.get("until")
            return {
                "override_id": override.id,
                "from": start,
                "from_in_s": round(max(0.0, start - now), 1),
                "until": until,
                "until_in_s": None if until is None else round(until - now, 1),
            }

        def booking(override: _Override) -> dict[str, Any]:
            doc = override.doc
            more = {"tenant": doc.get("tenant"), "host_memory_gib": doc.get("host_memory_gib")}
            return {**span(override), **more}

        def holder(lease: _Lease) -> dict[str, Any]:
            end = lease.expected_end
            sees = who.admin or self._is_holder(who, lease.spec, lease)
            return {
                "lease_id": lease.id,
                "tenant": lease.spec.tenant,
                "holder": lease.spec.holder if sees else None,
                "priority": lease.priority,
                "from": lease.created_at,
                "until": end,
                "until_in_s": None if end is None else round(end - now, 1),
                "renew_by_in_s": self._left(lease.expires_at),
                "host_memory_gib": lease.spec.host_memory_gib,
                "asked_to_leave": self._vacating(lease) or lease.phase == "preempting",
                "move_to": [card["index"] for card in lease.move_to]
                if self._vacating(lease)
                else [],
            }

        def on(device: int, kind: str) -> list[_Override]:
            found = [
                o
                for o in self._overrides.values()
                if o.doc["kind"] == kind and device in (o.doc.get("devices") or self.cards)
            ]
            return sorted(found, key=lambda o: (o.doc.get("from") or 0.0, o.created_at))

        holders = self._holders()
        cards = []
        for row in state["devices"]:
            d = row["index"]
            names = ("index", "class_key", "status", "total_gib", "free_gib")
            cards.append(
                {
                    **{name: row[name] for name in names},
                    "now": holder(holders[d]) if d in holders else None,
                    "outside": row["occupied"],
                    "bookings": [booking(o) for o in on(d, "reserve_devices")],
                    "kept_off": [
                        {**span(o), "tenants": _paused_tenants(o.doc)}
                        for o in on(d, "pause_tenant")
                    ],
                }
            )
        users = [holder(x) for x in self._standing_leases()]
        users += [booking(o) for o in self._overrides.values() if o.doc.get("host_memory_gib")]
        promised = [
            {name: row[name] for name in ("tenant", "host_memory_gib", "from", "until")}
            for row in users
            if row["host_memory_gib"]
        ]
        return {
            "schema": "studioforge.broker.plan/v1",
            "generated_at": state["generated_at"],
            "mode": self.mode,
            "cards": cards,
            "waiting": state["requests"],
            "host_memory": {**state["host_memory"], "promised": promised},
            "system_disk": state["system_disk"],
            "model_disk": state["model_disk"],
        }

    def _state(self, who: _Principal) -> dict[str, Any]:
        disk = self._disk_level(self._disk_free)
        free = self._model_disk_free
        model_level = self._disk_level(free)
        model_disk = {
            "total_gib": None if free is None else 2000.0,
            "free_gib": free,
            "level": model_level,
        }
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
            mine = self._is_holder(who, lease.spec, lease)
            names = (
                "id tenant on_behalf_of priority phase protocol devices host_memory_gib "
                "acquire_time expires_in_s no_preempt_until preempt_mode preemption "
                "usage_mismatch job_id kind term_ends_in_s"
            )
            row = {name: view.get(name) for name in names.split()}
            row.update(mode="exclusive", mine=mine)
            row["label"] = lease.spec.label if who.admin or mine else None
            if who.admin or mine:
                row["holder"] = lease.spec.holder
            leases.append(row)
        requests = []
        for ticket in self._ordered():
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
                    "role": tenant.get("role"),
                    "present": self._present(tenant["name"]) if reports else None,
                }
            )
        return {
            "schema": "studioforge.broker.state/v1",
            "generated_at": self._now(),
            "mode": self.mode,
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
            "model_disk": model_disk,
            "leases": leases,
            "requests": requests,
            "tenants": tenants,
            "residents": [],
            "unleased": unleased,
            "overrides": [self._override_view(o, who) for o in self._overrides.values()],
            "windows": copy.deepcopy(self._policy.get("windows", [])),
            **({"unmatched_labels": list(self._unmatched_labels)} if who.admin else {}),
        }

    def _whoami(self, who: _Principal, headers: Mapping[str, str]) -> dict[str, Any]:
        row = self._key_row(who.key_id)
        cap = row.get("priority_ceiling") if row else None
        current, matched = self._match_tenant(who)
        allowed = list(self._stored_tenants(who))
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
            "tenant_matched_by": matched,
            "server_time": self._now(),
            "tenants": [entry(name) for name in allowed],
            "default_priority": mine["default_priority"],
            "priority_ceiling": mine["priority_ceiling"],
            "model_rules": bool(row and row.get("model_rules")),
            "may": {
                "read_state": True,
                "take_leases": who.allows("inference"),
                "change_policy": who.admin,
                "pause_own_tenants": who.allows("inference") and bool(self._stored_tenants(who)),
            },
            "server": {"version": "0.0.0-fake", "protocols": list(PROTOCOLS), "mode": self.mode},
        }

    def _put_presence(self, who: _Principal, headers: Mapping[str, str], body: Any) -> _Reply:
        if not isinstance(body, dict) or not set(body) <= {"present", "ttl_s"}:
            raise _bad("send present and ttl_s only", "present")
        present, ttl = body.get("present"), body.get("ttl_s", 90)
        if not isinstance(present, bool):
            raise _bad("present is true or false", "present")
        if not _is_num(ttl) or not 10 <= ttl <= 300:
            raise _bad("ttl_s is 10 to 300", "ttl_s")
        tenant = self._match_tenant(who)[0]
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
            "labels",
            "min_runtime_s",
            "reacquire_hold_s",
            "host_memory_gib",
        }
        if not isinstance(body, dict) or not body or not set(body) <= allowed:
            raise _bad(f"change some of {sorted(allowed)}", "body")
        changed = {**(row or {"name": name}), **body}
        _check_policy({"schema": "studioforge.broker.policy/v1", "tenants": [changed]})
        if changed.get("host_memory_gib") is None:
            changed.pop("host_memory_gib", None)
        old = None if row is None else dict(row)
        target = f"tenants/{name}"
        self._record(who.actor, "policy_changed", target, old=old, new=dict(changed), tenant=name)
        if row is None:
            self._policy["tenants"].append(dict(changed))
        else:
            row.clear()
            row.update(changed)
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
            old, new = (
                None if r is None else {k: v for k, v in r.items() if k != "model_rules"}
                for r in (row, body)
            )
            self._record(who.actor, "key_policy_changed", f"keys/{key_id}", old=old, new=new)
            self._emit("policy.changed", None, {})
            row = body
        if row is None:  # the built-in row
            names = [t["name"] for t in self._policy["tenants"]] or ["local"]
            row = {"key_id": key_id, "tenants": names, "default_tenant": names[0]}
        return _Reply(200, copy.deepcopy(row))

    # -- overrides and preemption by hand -----------------------------------------------

    def _override_view(self, override: _Override, who: _Principal) -> dict[str, Any]:
        doc = copy.deepcopy(override.doc)
        view = {
            **doc,
            "id": override.id,
            "origin": override.origin,
            "created_at": override.created_at,
            "server_time": self._now(),
            "until_in_s": self._left(doc.get("until")),
            "mine": self._same_principal(override.key_id, who.key_id),
            "waiting_for": [x.id for x in self._standing_leases() if self._leaving(override, x)],
            "enforced": self._enforcing,
        }
        if who.admin:
            view["set_by"] = override.set_by
        return view

    def _check_override_fields(self, body: Mapping[str, Any], allowed: Iterable[str]) -> None:
        def target(value: Any) -> bool:
            if not isinstance(value, dict) or len(value) != 1:
                return False
            ((name, item),) = value.items()
            if name == "tenants":
                return (
                    isinstance(item, list)
                    and 1 <= len(item) <= 16
                    and all(map(_is_tenant, item))
                    and len(set(item)) == len(item)
                )
            return name in ("tenant", "request_id", "lease_id") and isinstance(item, str)

        checks: dict[str, Callable[[Any], bool]] = {
            "kind": lambda v: v in ("reserve_devices", "priority", "outrank_all", "pause_tenant"),
            "devices": lambda v: _is_devices(v) and len(v) > 0 and set(v) <= set(self.cards),
            "tenant": lambda v: v is None or isinstance(v, str),
            "target": target,
            "priority": _is_class,
            "preempt": lambda v: isinstance(v, bool),
            "from": lambda v: v is None or _is_num(v),
            "until": lambda v: v is None or _is_num(v),
            "for_s": lambda v: _is_num(v) and 0 < v <= 31536000,
            "client_ref": lambda v: isinstance(v, str) and bool(_OPAQUE_RE.match(v)),
            "starts_in_s": lambda v: _is_num(v) and v >= 0,
            "count": lambda v: _is_int(v) and 1 <= v <= 16,
            "class_keys": lambda v: isinstance(v, list) and all(isinstance(k, str) for k in v),
            "min_free_gib": lambda v: _is_num(v) and v >= 0,
            "host_memory_gib": lambda v: _is_num(v) and v >= 0,
        }
        for name, value in body.items():
            if name not in allowed or name not in checks or not checks[name](value):
                raise _bad(f"wrong override field {name}", name)

    def _end_of(self, who: _Principal, body: Mapping[str, Any]) -> float | None:
        """``until`` from ``until`` or ``for_s``; a key may set at most ``override_max_s``."""
        until, for_s = body.get("until"), body.get("for_s")
        now = self._now()
        longest = self._setting("override_max_s") if who.kind == "key" else float("inf")
        if until is not None and for_s is not None:
            raise _bad("give until or for_s, not both", "until")
        if for_s is not None:
            if for_s > longest:
                raise _bad(f"at most {longest:g} s ahead", "until")
            return now + for_s / self.speed
        if until is not None and not now < until <= now + longest:
            raise _bad("until is in the future, and not too far", "until")
        return until

    def _own_pause(self, who: _Principal, doc: Mapping[str, Any]) -> None:
        """Below admin: only ``pause_tenant``, only for tenants of the key's stored row."""
        if who.admin:
            return
        tenants = _paused_tenants(doc) if doc.get("kind") == "pause_tenant" else []
        if not tenants or not set(tenants) <= set(self._stored_tenants(who)):
            message = "this needs an admin key: you may only pause your own tenants"
            raise _Refuse(403, "permission_denied", message, details={"needed": "admin"})

    def _own_override(self, who: _Principal, override: _Override) -> None:
        if who.kind == "key" and not self._same_principal(override.key_id, who.key_id):
            raise _Refuse(403, "not_your_override", "another key or a person made this override")

    def _reserved(
        self, start: float | None, until: float | None, own: str | None = None
    ) -> set[int]:
        """The cards that a reservation other than ``own`` has in this time."""
        return {
            d
            for o in self._overrides.values()
            if o.id != own
            and o.doc["kind"] == "reserve_devices"
            and (until is None or (o.doc.get("from") or 0.0) < until)
            and (o.doc.get("until") is None or o.doc["until"] > (start or 0.0))
            for d in o.doc["devices"]
        }

    def _cards_to_book(self, body: Mapping[str, Any], start: float, end: float | None) -> list[int]:
        """The cards for a reservation that says how many (docs/BROKER.md section 11)."""
        classes, count = body.get("class_keys") or [], body["count"]
        groups: dict[str, list[int]] = {}
        for d, card in sorted(self.cards.items()):
            big = card.total_gib >= (body.get("min_free_gib") or 0)
            if big and (not classes or card.class_key in classes):
                groups.setdefault(card.class_key, []).append(d)
        if not any(len(g) >= count for g in groups.values()):
            raise _bad(f"this machine has no {count} cards of one class like that", "count")
        booked = self._reserved(start, end)
        held = {
            d
            for d, lease in self._holders().items()
            if lease.spec.tenant != body.get("tenant")
            and (lease.expected_end is None or lease.expected_end > start)
        }
        options = []
        for key, group in groups.items():
            open_ = sorted((d for d in group if d not in booked), key=lambda d: (d in held, d))
            if len(open_) >= count:
                rank = classes.index(key) if classes else self.cards[group[0]].total_gib
                chosen = open_[:count]
                options.append((sum(d in held for d in chosen), rank, chosen))
        if not options:
            message = "other reservations have too many of these cards in that time"
            raise _Refuse(409, "override_conflict", message, param="count")
        return sorted(min(options)[2])

    def _free_for_reservation(
        self,
        devices: list[int],
        own: str | None = None,
        *,
        start: float | None = None,
        until: float | None = None,
    ) -> None:
        if self._reserved(start, until, own) & set(devices):
            message = "a reservation already covers one of these cards"
            raise _Refuse(409, "override_conflict", message, param="devices")

    def _record_override(
        self, who: _Principal, action: str, override: _Override, old: Any, new: Any
    ) -> None:
        doc = override.doc
        tenants = _paused_tenants(doc) if doc["kind"] == "pause_tenant" else [doc.get("tenant")]
        target = f"overrides/{override.id}"
        for name in tenants:  # one line each, so that every paused tenant can read its own
            tenant = name if _is_tenant(name) and name != "owner" else None
            self._record(who.actor, action, target, old=old, new=new, tenant=tenant)

    def _create_override(self, who: _Principal, body: Any) -> _Reply:
        if not isinstance(body, dict) or "kind" not in body:
            raise _bad("an override says its kind", "kind")
        fields = (
            "kind devices tenant target priority preempt from until for_s client_ref "
            "starts_in_s count class_keys min_free_gib host_memory_gib"
        )
        self._check_override_fields(body, fields.split())
        kind = body["kind"]
        cards = "count" if "count" in body else "devices"
        if "count" in body and (kind != "reserve_devices" or "devices" in body):
            raise _bad("count is for a reservation that names no devices", "count")
        for name in ("class_keys", "min_free_gib"):
            if name in body and "count" not in body:
                raise _bad(f"{name} goes with count; devices names the cards", name)
        needed = {"reserve_devices": (cards, "tenant"), "priority": ("target", "priority")}
        for name in needed.get(kind, ("target",)):
            if name not in body:
                raise _bad(f"{kind} needs {name}", name)
        if kind != "reserve_devices":
            (what,) = body["target"]
            fits = (
                ("tenant", "tenants")
                if kind == "pause_tenant"
                else (
                    "tenant",
                    "request_id",
                    "lease_id",
                )
            )
            if what not in fits:
                raise _bad(f"{kind} cannot target {what}", "target")
        self._own_pause(who, body)
        until = self._end_of(who, body)
        if who.kind == "key" and until is None:
            raise _bad("a key must say for how long: for_s or until", "until")
        start = body.get("from")
        if "starts_in_s" in body:
            if start is not None:
                raise _bad("give starts_in_s or from, not both", "starts_in_s")
            start = self._now() + body["starts_in_s"] / self.speed
            if until is not None and "for_s" in body:
                until += body["starts_in_s"] / self.speed
        own_words = ("for_s", "starts_in_s", "count", "class_keys", "min_free_gib")
        doc = {k: copy.deepcopy(v) for k, v in body.items() if k not in own_words}
        if start is not None:
            doc["from"] = start
        if "count" in body:
            doc["devices"] = self._cards_to_book(body, start or self._now(), until)
        elif kind == "reserve_devices":
            self._free_for_reservation(body["devices"], start=start or self._now(), until=until)
        if until is not None:
            doc["until"] = until
        override = _Override(
            id=self._new_id("ov_"),
            doc=doc,
            origin="key" if who.kind == "key" else "panel",
            key_id=who.key_id,
            set_by=who.actor,
            created_at=self._now(),
        )
        self._overrides[override.id] = override
        self._record_override(who, "override_set", override, None, copy.deepcopy(doc))
        self._version += 1
        self._tick()
        headers = {"Location": f"/api/broker/v1/overrides/{override.id}"}
        return _Reply(201, self._override_view(override, who), headers)

    def _patch_override(self, override_id: str, who: _Principal, body: Any) -> _Reply:
        """The end, the cards or ``preempt``, changed in place."""
        override = self._overrides.get(override_id)
        if override is None:
            raise _Refuse(404, "override_not_found", f"no override {override_id}")
        self._own_pause(who, override.doc)
        self._own_override(who, override)
        if not isinstance(body, dict) or not body:
            raise _bad("change until, for_s, devices or preempt", "body")
        self._check_override_fields(body, ("until", "for_s", "devices", "preempt"))
        changes = {k: copy.deepcopy(v) for k, v in body.items() if k not in ("until", "for_s")}
        if "until" in body or "for_s" in body:
            changes["until"] = self._end_of(who, body)
            if body.get("for_s") is not None:  # not begun yet: from its start
                start = override.doc.get("from") or 0.0
                changes["until"] += max(0.0, start - self._now())
            if who.kind == "key" and changes["until"] is None:
                raise _bad("a key must say until when", "until")
        if override.doc["kind"] == "reserve_devices" and "devices" in changes:
            self._free_for_reservation(
                changes["devices"],
                override.id,
                start=override.doc.get("from"),
                until=changes.get("until", override.doc.get("until")),
            )
        old = copy.deepcopy(override.doc)
        override.doc.update(changes)
        new = copy.deepcopy(override.doc)
        self._record_override(who, "override_changed", override, old, new)
        self._version += 1
        self._tick()
        return _Reply(200, self._override_view(override, who))

    def _delete_override(self, override_id: str, who: _Principal) -> _Reply:
        override = self._overrides.get(override_id)
        if override is None:
            raise _Refuse(404, "override_not_found", f"no override {override_id}")
        self._own_pause(who, override.doc)
        self._own_override(who, override)
        view = self._override_view(override, who)
        del self._overrides[override_id]
        old = copy.deepcopy(override.doc)
        self._record_override(who, "override_cleared", override, old, None)
        self._version += 1
        self._tick()
        return _Reply(200, view)

    def _preempt_by_hand(self, who: _Principal, body: Any) -> _Reply:
        if not isinstance(body, dict) or not set(body) <= {"lease_id", "force_uncuttable"}:
            raise _bad("send lease_id and force_uncuttable only", "lease_id")
        if not isinstance(body.get("lease_id"), str):
            raise _bad("lease_id is required", "lease_id")
        if not self._enforcing:
            raise _Refuse(409, "broker_disabled", "the broker cuts nothing now")
        if body.get("force_uncuttable"):
            message = "only a person signed in at the panel may force that"
            raise _Refuse(403, "owner_session_required", message)
        lease = self._leases.get(body["lease_id"])
        if lease is None or not lease.standing:
            raise self._no_lease(body["lease_id"])
        if self._preempt_mode(lease) == "ask":
            raise _Refuse(409, "not_preemptible", "this lease's client did not opt in")
        self._notice(lease, list(lease.devices), "manual", None)
        target = f"leases/{lease.id}"
        self._record(who.actor, "preempted_by_hand", target, tenant=lease.spec.tenant)
        self._tick()
        return _Reply(202, self._view(lease, who))


def _replace_priority(spec: _Spec, priority: int) -> _Spec:
    changed = copy.copy(spec)
    changed.priority_requested = priority
    return changed
