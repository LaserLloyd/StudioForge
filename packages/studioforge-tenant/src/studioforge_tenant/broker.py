# SPDX-License-Identifier: MIT-0
"""The ``vt.2`` client: wait for cards, hold them, and give them up in time (docs/BROKER.md).

Synchronous and thread-based, for programs that work in threads::

    key = KeySource("<your data folder>/secrets.env")
    with BrokerSession("http://127.0.0.1:1234", "video-pipeline", key=key) as broker:
        request = broker.request(
            claims=[claim("render", min_free_gib=30, prefer=[1, 0]),
                    claim("helper", min_free_gib=20, prefer=[2, 3], optional=True)],
            priority=2, host_memory_gib=50, grace_s=90, on_preempt=stop_and_save)
        lease = request.wait(cancel=stop_event, on_update=show_position)
        if lease:
            work_on(lease.cards("render"), lease.cards("helper"))
            lease.release()
        else:
            show(lease.message)          # a NotGranted: cancelled, expired, refused, down, key

From asyncio: ``await wait_async(request)``, and ``await asyncio.to_thread(lease.release)``.

Rules this module keeps for you: it renews in its own thread and reads ``preemption`` in every
reply; it calls ``on_preempt`` once per notice; it sends an idempotency key with every request; it
uses ``..._in_s`` values, never the server's clock; it tells the server that the program can be
preempted **only** when you gave it an ``on_preempt``; it never sends ``force``.

**An older server** (no ``lease_queue`` in its capabilities) gets exactly the ``vt.1`` calls: the
same acquire body as :class:`~studioforge_tenant.client.TenantClient`, asked again at the
interval the server advises. Several required claims are then taken one after the other, and
all given back if one is missing.

Expected trouble is a value, not an exception: everything that can fail returns something false
with a ``message`` that can be shown to a person.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import httpx

from studioforge_tenant.client import (
    PRIORITY_BACKGROUND,
    PROTOCOL_VERSION,
    Unreachable,
    Unsupported,
    _details,
    _error,
    _json,
    _retry_after,
    _utc_now_iso,
)
from studioforge_tenant.events import EVENT_PREFIX, Event, parse_sse
from studioforge_tenant.keys import KeyProblem, KeySource

log = logging.getLogger("studioforge_tenant")

BROKER_PROTOCOL = "vt.2"
QUEUE_FEATURE = "lease_queue"
RENEW_AT_MOST_EVERY_S = 20.0
#: How long one poll may hang. Also how long ``cancel`` may take to be noticed.
POLL_WAIT_S = 5.0
DEFAULT_RETRY_S = 15.0

_PROBLEM = "application/problem+json"


def claim(
    name: str = "main",
    *,
    devices: Sequence[int] | None = None,
    count: int = 1,
    min_free_gib: float | None = None,
    prefer: Sequence[int] = (),
    avoid: Sequence[int] = (),
    class_key: str | None = None,
    optional: bool = False,
) -> dict[str, Any]:
    """One claim. ``devices`` names exact cards; otherwise the server chooses ``count`` cards."""
    body: dict[str, Any] = {"name": name}
    if devices is not None:
        body["devices"] = [int(d) for d in devices]
    else:
        body["count"] = int(count)
    if min_free_gib is not None:
        body["min_free_gib"] = float(min_free_gib)
    if prefer:
        body["prefer"] = [int(d) for d in prefer]
    if avoid:
        body["avoid"] = [int(d) for d in avoid]
    if class_key:
        body["class_key"] = class_key
    if optional:
        body["optional"] = True
    return body


@dataclass(frozen=True)
class Notice:
    """A preemption notice. ``devices`` are the cards wanted back, maybe not all you hold."""

    id: str
    reason_code: str
    resource: str
    devices: list[int]
    by_priority: int | None
    deadline_in_s: float
    #: ``True``: the server ends the lease at the deadline. ``False``: it only asks.
    forced: bool
    received_at: float = field(repr=False, default=0.0)

    def seconds_left(self) -> float:
        return max(0.0, self.deadline_in_s - (time.monotonic() - self.received_at))


@dataclass(frozen=True)
class Waiting:
    """What ``on_update`` gets while a request waits."""

    phase: str
    position: int | None
    estimated_wait_s: float | None
    blocked_by: list[dict[str, Any]]
    priority: int | None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def message(self) -> str:
        """One plain sentence for a person."""
        codes = {str(row.get("code")) for row in self.blocked_by}
        why = ""
        if "occupied" in codes:
            why = " A program outside the broker is using the card."
        elif "host_memory" in codes:
            why = " The machine is short of memory."
        elif "probe_unhealthy" in codes:
            why = " The graphics cards cannot be read at the moment."
        place = f" Place {self.position} in the queue." if self.position else ""
        minutes = (
            f" About {max(1, round(self.estimated_wait_s / 60))} min."
            if self.estimated_wait_s
            else ""
        )
        return f"Waiting for a graphics card.{place}{minutes}{why}"


@dataclass(frozen=True)
class NotGranted:
    """Why :meth:`BrokerRequest.wait` came back without a lease. Always false.

    ``reason``: ``cancelled``, ``expired``, ``refused`` (asking again unchanged will not help;
    see ``code``), ``down`` (no answer from the server) or ``key`` (see ``key_problem``).
    """

    reason: str
    message: str
    code: str = ""
    key_problem: KeyProblem | None = None
    details: dict[str, Any] = field(default_factory=dict, repr=False)

    def __bool__(self) -> bool:
        return False


@dataclass(frozen=True)
class WhoAmI:
    """What the key is and may do; ``message`` says it in one plain sentence."""

    message: str
    tenant: str | None
    scope: str | None
    scopes: list[str]
    default_priority: int | None
    priority_ceiling: int | None
    can_take_leases: bool | None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class Failed:
    """A refused call other than a wait. Always false."""

    status: int
    code: str
    message: str
    details: dict[str, Any] = field(default_factory=dict, repr=False)

    def __bool__(self) -> bool:
        return False


@dataclass(frozen=True)
class ServerDown(Unreachable):
    """No usable answer from the server. Always false."""

    message: str = "StudioForge does not answer."

    def __bool__(self) -> bool:
        return False


class _Down(Exception):
    """No usable answer: transport error, or a 5xx without a code of ours."""


def _problem(body: dict[str, Any]) -> dict[str, Any]:
    """code, message and extras from either error shape."""
    err = _error(body)
    details = dict(_details(body))
    for key in ("phase", "successor_request", "blocked_by"):
        if body.get(key) is not None:
            details[key] = body[key]
    code = body.get("code") if isinstance(body.get("code"), str) else err.get("code")
    message = body.get("detail") or err.get("message") or ""
    return {"code": str(code or ""), "message": str(message)[:400], "details": details}


def _ticket_id(value: Any) -> str | None:
    text = str(value or "").rsplit("/", 1)[-1]
    return text if text.startswith("rq_") else None


class BrokerSession:
    """One program's connection to the broker. Make one per process; close it at the end.

    ``key`` says where the key is (:class:`KeySource`); the default is the environment variable
    alone. There is deliberately no parameter for the key itself.
    """

    def __init__(
        self,
        url: str,
        tenant: str,
        *,
        key: KeySource | None = None,
        timeout_s: float = 10.0,
        events: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("url must look like http://127.0.0.1:1234")
        if parts.username or parts.password or parts.query:
            raise ValueError("a key never goes in the URL; use a KeySource")
        self.url = url.rstrip("/")
        self.tenant = tenant
        self.key = key if key is not None else KeySource()
        self._timeout = timeout_s
        kwargs: dict[str, Any] = {
            "base_url": self.url,
            "timeout": timeout_s,
            "headers": {"X-SF-Client": tenant},
            "trust_env": False,  # the key must not travel through a proxy from the environment
            "follow_redirects": False,
            # Plain http with no redirects never does TLS; loading the CA bundle takes seconds on
            # a busy machine. For https the certificate is checked, always.
            "verify": parts.scheme == "https",
        }
        if transport is not None:
            kwargs["transport"] = transport
        self._http = httpx.Client(**kwargs)
        self._features: set[str] | None = None
        self._leases: dict[str, BrokerLease] = {}
        self._lock = threading.RLock()
        self._closed = threading.Event()
        self._want_events = events
        self._events_thread: threading.Thread | None = None
        self.events_connected = False

    def __repr__(self) -> str:
        return f"BrokerSession(url={self.url!r}, tenant={self.tenant!r})"

    def __enter__(self) -> BrokerSession:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self, *, release: bool = True) -> None:
        """Stop renewing. With ``release`` (the default) also give back what is still held."""
        with self._lock:
            leases = list(self._leases.values())
        for lease in leases:
            if release:
                lease.release(requeue=False)
            else:
                lease._stop.set()
        self._closed.set()
        self._http.close()
        thread = self._events_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(2.0)

    # -- plumbing ------------------------------------------------------------------------

    def _send(
        self,
        method: str,
        path: str,
        *,
        body: Any = None,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
        vt1: bool = False,
    ) -> httpx.Response:
        """One call. Raises :class:`_Down` when nothing sensible came back."""
        sent = dict(headers or {})
        if not vt1:
            sent.setdefault("Accept", f"application/json, {_PROBLEM}")
        value = self.key.read()
        if value:
            sent["Authorization"] = f"Bearer {value}"
        extra: dict[str, Any] = {}
        if body is not None:
            extra["json"] = body
        if params:
            extra["params"] = dict(params)
        try:
            response = self._http.request(
                method, path, headers=sent, timeout=timeout_s or self._timeout, **extra
            )
        except (httpx.HTTPError, RuntimeError) as exc:
            # RuntimeError: the client was closed while a thread still wanted to renew.
            raise _Down(type(exc).__name__) from None
        if response.status_code >= 500 and not _problem(_json(response))["code"]:
            raise _Down(f"http {response.status_code}")
        return response

    def _key_problem(self, response: httpx.Response) -> KeyProblem | None:
        found = _problem(_json(response))
        code = found["code"]
        where = self.key.where
        if response.status_code == 401:
            if code == "missing_api_key" or not self.key.read():
                return KeyProblem(
                    "missing",
                    f"StudioForge at {self.url} needs a key and no usable one is set. "
                    f"Set it in {where}.",
                    where,
                    401,
                    code,
                )
            return KeyProblem(
                "rejected",
                f"StudioForge at {self.url} does not accept this key: it is unknown, revoked or "
                f"expired. Replace it in {where}.",
                where,
                401,
                code,
            )
        if response.status_code == 403 and code == "permission_denied":
            return KeyProblem(
                "too_weak",
                "StudioForge knows this key, but the key may not do this. "
                f"{found['message']} The key is in {where}.",
                where,
                403,
                code,
            )
        return None

    def _down(self, reason: str) -> ServerDown:
        return ServerDown(reason, f"StudioForge at {self.url} does not answer.")

    def _call(
        self, method: str, path: str, **kwargs: Any
    ) -> dict[str, Any] | KeyProblem | Failed | ServerDown:
        """A plain call as a value."""
        try:
            response = self._send(method, path, **kwargs)
        except _Down as exc:
            return self._down(str(exc))
        data = _json(response)
        if response.is_success:
            return data
        problem = self._key_problem(response)
        if problem is not None:
            return problem
        found = _problem(data)
        return Failed(
            response.status_code,
            found["code"] or f"http_{response.status_code}",
            found["message"],
            found["details"],
        )

    def features(self, *, refresh: bool = False) -> set[str] | None:
        """What the server can do; ``None`` when it does not answer."""
        if self._features is not None and not refresh:
            return set(self._features)
        try:
            response = self._send("GET", "/api/capabilities", vt1=True)
        except _Down:
            return None
        if response.status_code in (401, 403):
            return None
        implemented = _json(response).get("implemented") if response.is_success else None
        names = implemented.get("features") if isinstance(implemented, dict) else None
        self._features = {str(n) for n in names} if isinstance(names, list) else set()
        return set(self._features)

    # -- who am I ------------------------------------------------------------------------

    def whoami(self) -> WhoAmI | KeyProblem | ServerDown:
        """Test the key: which tenant it is, what it may do. Harmless."""
        try:
            response = self._send("GET", "/api/broker/v1/whoami")
            if response.status_code == 404:
                return self._whoami_vt1()
        except _Down as exc:
            return self._down(str(exc))
        problem = self._key_problem(response)
        if problem is not None:
            return problem
        data = _json(response)
        if not response.is_success or "scope" not in data:
            return self._down(f"http {response.status_code}")
        may = data.get("may")
        leases = bool(may.get("take_leases")) if isinstance(may, dict) else None
        ceiling = data.get("priority_ceiling")
        text = (
            "The key works." if data.get("authenticated") else "This server needs no key from here."
        )
        text += f" It counts as '{data.get('tenant')}'"
        text += f" and may use priority {ceiling} or lower." if leases else " and may only read."
        return WhoAmI(
            message=text,
            tenant=data.get("tenant"),
            scope=data.get("scope"),
            scopes=[str(s) for s in data.get("scopes") or []],
            default_priority=data.get("default_priority"),
            priority_ceiling=ceiling,
            can_take_leases=leases,
            raw=data,
        )

    def _whoami_vt1(self) -> WhoAmI | KeyProblem | ServerDown:
        response = self._send("GET", "/api/auth/status", vt1=True)
        problem = self._key_problem(response)
        if problem is not None:
            return problem
        if not response.is_success:
            return self._down(f"http {response.status_code}")
        return WhoAmI(
            message="The key is accepted. This StudioForge is too old to say what it may do."
            if self.key.read()
            else "This server needs no key to be read. It is too old to say more.",
            tenant=self.tenant,
            scope=None,
            scopes=[],
            default_priority=None,
            priority_ceiling=None,
            can_take_leases=None,
            raw=_json(response),
        )

    # -- requests ------------------------------------------------------------------------

    def request(
        self,
        claims: Sequence[Mapping[str, Any]] | None = None,
        *,
        priority: int | None = PRIORITY_BACKGROUND,
        host_memory_gib: float | None = None,
        expected_duration_s: float | None = None,
        grace_s: float = 45.0,
        ttl_s: float = 90.0,
        max_wait_s: float = 86400.0,
        on_preempt: Callable[[BrokerLease, Notice], Any] | None = None,
        on_lost: Callable[[BrokerLease], Any] | None = None,
        can_shrink: bool = False,
        job_id: str | None = None,
        label: str | None = None,
        on_behalf_of: str | None = None,
        model_ids: Sequence[str] = (),
        instances: Sequence[Mapping[str, Any]] = (),
        exact: bool = False,
        pids: Sequence[int] = (),
        callback: Mapping[str, str] | None = None,
        vt1_ttl_s: float | None = 3600.0,
        vt1_reason: str = "",
    ) -> BrokerRequest:
        """Describe what is needed. Nothing is sent before :meth:`BrokerRequest.wait`.

        ``on_preempt(lease, notice)`` runs in its own thread when the cards are wanted back. Giving
        it is what makes the lease preemptible; leave it out and the lease is never cut.
        ``on_lost(lease)`` runs when the lease ended without you. ``job_id`` must be a random id.
        """
        wanted = [dict(c) for c in (claims or [claim()])]
        names = [str(c.setdefault("name", f"claim{i}")) for i, c in enumerate(wanted)]
        if len(set(names)) != len(names):
            raise ValueError("every claim needs its own name")
        if all(c.get("optional") for c in wanted):
            raise ValueError("at least one claim must be required")
        body: dict[str, Any] = {
            "holder": self.tenant,
            "protocol": BROKER_PROTOCOL,
            "claims": wanted,
            "termination_grace_period_seconds": float(grace_s),
            "idle_ttl_s": float(ttl_s),
            "max_wait_s": float(max_wait_s),
        }
        capabilities = []
        if on_preempt is not None:
            capabilities.append("preempt_notice")
            if can_shrink:
                capabilities.append("shrink")
        body["client_capabilities"] = capabilities
        optional: dict[str, Any] = {
            "priority": priority,
            "host_memory_gib": host_memory_gib,
            "expected_duration_s": expected_duration_s,
            "job_id": job_id,
            "label": label,
            "on_behalf_of": on_behalf_of,
            "model_ids": list(model_ids) or None,
            "instances": [dict(i) for i in instances] or None,
            "exact": exact or None,
            "usage": {"pids": [int(p) for p in pids]} if pids else None,
            "callback": dict(callback) if callback else None,
        }
        body.update({k: v for k, v in optional.items() if v is not None})
        return BrokerRequest(
            self,
            body,
            on_preempt=on_preempt,
            on_lost=on_lost,
            pids=list(pids),
            vt1_ttl_s=vt1_ttl_s,
            vt1_reason=vt1_reason,
        )

    # -- presence, state, owner's settings -------------------------------------------------

    def presence(self, present: bool, ttl_s: float = 90.0) -> Any:
        """Say whether a person is there. Send it every 30 s while they are."""
        if QUEUE_FEATURE not in (self.features() or set()):
            return Unsupported("broker", "this StudioForge has no broker")
        body = {"present": bool(present), "ttl_s": float(ttl_s)}
        return self._call("PUT", "/api/broker/v1/presence", body=body)

    def state(self) -> Any:
        """The whole picture (``state.schema.json``)."""
        return self._call("GET", "/api/broker/v1/state")

    def reserve(
        self,
        devices: Sequence[int],
        *,
        for_tenant: str | None,
        until: float,
        preempt: bool = False,
        client_ref: str | None = None,
    ) -> Any:
        """Keep cards for one tenant, for ``"owner"`` or for nobody (``None``). Needs an admin key.

        Returns the override with its ``id``, or something false. **Do not depend on it**: a script
        that lends cards goes on pausing its own work whatever this answered.
        """
        body: dict[str, Any] = {
            "kind": "reserve_devices",
            "devices": [int(d) for d in devices],
            "tenant": for_tenant,
            "until": float(until),
            "preempt": bool(preempt),
        }
        if client_ref:
            body["client_ref"] = client_ref
        headers = {"Idempotency-Key": f'"{client_ref or uuid.uuid4()}"'}
        return self._call("POST", "/api/broker/v1/overrides", body=body, headers=headers)

    def clear_reservation(self, override_id: str) -> bool:
        """Clear exactly that one. ``True`` also when it is already gone."""
        answer = self._call("DELETE", f"/api/broker/v1/overrides/{override_id}")
        return isinstance(answer, dict) or (isinstance(answer, Failed) and answer.status == 404)

    def set_tenant(self, name: str, **fields: Any) -> Any:
        """Change a tenant's policy (``default_priority``, ``priority_ceiling`` ...). Admin key."""
        return self._call("PATCH", f"/api/broker/v1/tenants/{name}", body=fields)

    # -- events ---------------------------------------------------------------------------

    def handle_event(self, event: Event) -> None:
        """Take a hint from the stream or a webhook: ask about the lease it names, now."""
        kind = str(event.get("type") or "").removeprefix(EVENT_PREFIX)
        if kind == "sync.required":
            with self._lock:
                leases = list(self._leases.values())
        else:
            lease_id = str(event.get("subject") or "").removeprefix("leases/")
            with self._lock:
                leases = [self._leases[lease_id]] if lease_id in self._leases else []
        for lease in leases:
            lease.renew_soon()

    def _track(self, lease: BrokerLease) -> None:
        with self._lock:
            self._leases[lease.id] = lease
            if self._want_events and self._events_thread is None and not lease.is_vt1:
                self._events_thread = threading.Thread(
                    target=self._listen, name="broker-events", daemon=True
                )
                self._events_thread.start()

    def _untrack(self, lease: BrokerLease) -> None:
        with self._lock:
            self._leases.pop(lease.id, None)

    def _listen(self) -> None:
        last = ""
        pause = 1.0
        while not self._closed.is_set():
            headers = {"Accept": "text/event-stream"}
            if last:
                headers["Last-Event-ID"] = last
            value = self.key.read()
            if value:
                headers["Authorization"] = f"Bearer {value}"
            try:
                timeout = httpx.Timeout(self._timeout, read=40.0)
                with self._http.stream(
                    "GET", "/api/broker/v1/events", headers=headers, timeout=timeout
                ) as response:
                    if response.is_success:
                        self.events_connected = True
                        pause = 1.0
                        for event in parse_sse(response.iter_lines()):
                            last = str(event.get("id") or last)
                            self.handle_event(event)
                            if self._closed.is_set():
                                return
            except (httpx.HTTPError, RuntimeError):
                pass
            finally:
                self.events_connected = False
            self._closed.wait(pause)
            pause = min(60.0, pause * 2)


class BrokerRequest:
    """A wish for cards. :meth:`wait` turns it into a :class:`BrokerLease`."""

    def __init__(
        self,
        session: BrokerSession,
        body: dict[str, Any],
        *,
        on_preempt: Callable[[BrokerLease, Notice], Any] | None,
        on_lost: Callable[[BrokerLease], Any] | None,
        pids: list[int],
        vt1_ttl_s: float | None,
        vt1_reason: str,
        ticket: str | None = None,
    ) -> None:
        self._session = session
        self._body = body
        self._on_preempt = on_preempt
        self._on_lost = on_lost
        self._pids = pids
        self._vt1_ttl_s = vt1_ttl_s
        self._vt1_reason = vt1_reason
        self._cancelled = threading.Event()
        self._idempotency = str(uuid.uuid4())
        #: The ticket's id while it waits in the server's queue.
        self.ticket = ticket

    def __repr__(self) -> str:
        return f"BrokerRequest(ticket={self.ticket!r})"

    def _successor(self, ticket: str) -> BrokerRequest:
        return BrokerRequest(
            self._session,
            self._body,
            on_preempt=self._on_preempt,
            on_lost=self._on_lost,
            pids=self._pids,
            vt1_ttl_s=self._vt1_ttl_s,
            vt1_reason=self._vt1_reason,
            ticket=ticket,
        )

    def cancel(self) -> None:
        """Leave the queue, from any thread. :meth:`wait` then returns ``cancelled``."""
        self._cancelled.set()
        self._drop_ticket()

    def _drop_ticket(self) -> None:
        ticket = self.ticket
        if ticket:
            with contextlib.suppress(_Down):
                self._session._send("DELETE", f"/api/broker/v1/requests/{ticket}")

    def set_priority(self, priority: int) -> bool:
        """Change the class, waiting or not yet sent. The server may lower it again."""
        self._body["priority"] = int(priority)
        ticket = self.ticket
        if not ticket:
            return True
        path = f"/api/broker/v1/requests/{ticket}"
        return isinstance(
            self._session._call("PATCH", path, body={"priority": int(priority)}), dict
        )

    def wait(
        self,
        *,
        cancel: threading.Event | None = None,
        on_update: Callable[[Waiting], Any] | None = None,
        give_up_when_down_for_s: float = 60.0,
    ) -> BrokerLease | NotGranted:
        """Block until the cards are there, or it is clear that they will not be.

        ``cancel`` is noticed within a few seconds; :meth:`cancel` at once. A server that stops
        answering is asked again for ``give_up_when_down_for_s`` before this returns ``down``; the
        place in the queue survives a restart of the server.
        """
        deadline = time.monotonic() + float(self._body["max_wait_s"])
        down_since: float | None = None
        down_why = ""

        def stopped() -> bool:
            return self._cancelled.is_set() or (cancel is not None and cancel.is_set())

        def pause(seconds: float) -> None:
            end = time.monotonic() + max(0.05, seconds)
            while not stopped() and (left := end - time.monotonic()) > 0:
                self._cancelled.wait(min(left, 0.25))

        while True:
            if stopped():
                self._drop_ticket()
                self.ticket = None
                return NotGranted("cancelled", "Cancelled.", "request_cancelled")
            if time.monotonic() >= deadline:
                self._drop_ticket()
                self.ticket = None
                return NotGranted("expired", "No card became free in time.", "request_expired")
            try:
                result = self._step(on_update)
                down_since = None
            except _Down as exc:
                down_why = str(exc)
                now = time.monotonic()
                down_since = down_since if down_since is not None else now
                if now - down_since >= give_up_when_down_for_s:
                    # The ticket is kept: calling wait() again goes on where it was.
                    return NotGranted(
                        "down",
                        f"StudioForge at {self._session.url} does not answer.",
                        details={"error": down_why},
                    )
                pause(min(2.0, max(0.1, give_up_when_down_for_s / 10)))
                continue
            if isinstance(result, float):
                pause(result)
            elif result is not None:
                return result

    # -- one step -----------------------------------------------------------------------

    def _step(self, on_update: Callable[[Waiting], Any] | None) -> BrokerLease | NotGranted | float:
        """Ask once. A number means: ask again after that many seconds."""
        if self.ticket:
            return self._poll(on_update)
        # Asked fresh each time: the owner may have switched the broker on or off while we waited.
        features = self._session.features(refresh=True)
        if features is None:
            response = self._session._send("GET", "/api/capabilities", vt1=True)
            problem = self._session._key_problem(response)
            if problem is not None:
                return _key_outcome(problem)
            raise _Down(f"http {response.status_code}")
        if QUEUE_FEATURE not in features:
            return self._vt1_step(on_update)
        return self._ask()

    def _ask(self) -> BrokerLease | NotGranted | float:
        headers = {
            "Prefer": "respond-async",
            "Idempotency-Key": f'"{self._idempotency}"',
        }
        response = self._session._send("POST", "/api/leases", body=self._body, headers=headers)
        data = _json(response)
        if response.status_code == 202:
            self.ticket = _ticket_id(data.get("name")) or _ticket_id(
                response.headers.get("location")
            )
            if not self.ticket:
                raise _Down("a ticket without a name")
            return 0.05
        if response.is_success:
            return self._granted(data)
        return self._refused(response, data)

    def _refused(self, response: httpx.Response, data: dict[str, Any]) -> NotGranted | float:
        problem = self._session._key_problem(response)
        if problem is not None:
            return _key_outcome(problem)
        found = _problem(data)
        if response.status_code in (429, 503) or found["code"] == "idempotency_in_progress":
            return _retry_after(response, data) or DEFAULT_RETRY_S
        return NotGranted("refused", found["message"], found["code"], details=found["details"])

    def _poll(self, on_update: Callable[[Waiting], Any] | None) -> BrokerLease | NotGranted | float:
        response = self._session._send(
            "GET",
            f"/api/broker/v1/requests/{self.ticket}",
            params={"wait": POLL_WAIT_S},
            timeout_s=POLL_WAIT_S + self._session._timeout,
        )
        data = _json(response)
        if response.status_code == 404:
            # Forgotten (the server's data was reset) or switched off: ask anew.
            self._start_over()
            return 0.05
        if not response.is_success:
            return self._refused(response, data)
        meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
        assert isinstance(meta, dict)
        if not data.get("done"):
            if on_update is not None:
                on_update(
                    Waiting(
                        phase=str(meta.get("phase") or "queued"),
                        position=meta.get("position"),
                        estimated_wait_s=meta.get("estimated_wait_s"),
                        blocked_by=list(meta.get("blocked_by") or []),
                        priority=meta.get("priority"),
                        raw=data,
                    )
                )
            return 0.05
        reply = data.get("response")
        lease = reply.get("lease") if isinstance(reply, dict) else None
        if isinstance(lease, dict):
            return self._claim(lease)
        code = str((data.get("error") or {}).get("code") or "request_expired")
        if code == "broker_disabled":
            self._start_over()
            return 0.05
        self.ticket = None
        if code == "request_cancelled":
            return NotGranted("cancelled", "The request was cancelled.", code)
        return NotGranted("expired", "No card became free in time.", code)

    def _start_over(self) -> None:
        self.ticket = None
        self._idempotency = str(uuid.uuid4())

    def _claim(self, lease: dict[str, Any]) -> BrokerLease | NotGranted | float:
        """The first renewal claims the cards. Too late? Then follow the successor ticket."""
        body: dict[str, Any] = {"renew_time": _utc_now_iso()}
        if self._pids:
            body["usage"] = {"pids": self._pids}
        response = self._session._send("PATCH", f"/api/leases/{lease.get('id')}", body=body)
        data = _json(response)
        if response.is_success:
            return self._granted(data)
        problem = self._session._key_problem(response)
        if problem is not None:
            return _key_outcome(problem)
        successor = _ticket_id(_problem(data)["details"].get("successor_request"))
        if successor:
            self.ticket = successor
        else:
            self._start_over()
        return 0.05

    def _granted(self, view: dict[str, Any]) -> BrokerLease:
        self.ticket = None
        lease = BrokerLease(self._session, self, view)
        lease._start()
        return lease

    # -- an older server ------------------------------------------------------------------

    def _vt1_body(self, wanted: Mapping[str, Any]) -> dict[str, Any]:
        """The same body TenantClient.acquire sends: nothing of vt.2 reaches an old server."""
        body: dict[str, Any] = {
            "holder": self._session.tenant,
            "reason": self._vt1_reason,
            "idle_ttl_s": self._vt1_ttl_s,
            "priority": int(self._body.get("priority") or PRIORITY_BACKGROUND),
            "force": False,
            "exclusive": True,
        }
        if wanted.get("devices") is not None:
            body["devices"] = list(wanted["devices"])
        else:
            body["devices"] = "auto"
            for name in ("min_free_gib", "prefer", "avoid"):
                if wanted.get(name):
                    body[name] = wanted[name]
            if int(wanted.get("count") or 1) > 1:
                body["count"] = int(wanted["count"])
        for name in ("model_ids", "instances"):
            if self._body.get(name):
                body[name] = self._body[name]
        return body

    def _vt1_step(
        self, on_update: Callable[[Waiting], Any] | None
    ) -> BrokerLease | NotGranted | float:
        claims: list[dict[str, Any]] = self._body["claims"]
        required = [c for c in claims if not c.get("optional")]
        taken: list[tuple[str, dict[str, Any]]] = []

        def give_back() -> None:
            for _, row in taken:
                with contextlib.suppress(_Down):
                    self._session._send("DELETE", f"/api/leases/{row.get('id')}", vt1=True)

        try:
            for wanted in required:
                response = self._session._send(
                    "POST", "/api/leases", body=self._vt1_body(wanted), vt1=True
                )
                data = _json(response)
                if response.is_success and data.get("id"):
                    taken.append((str(wanted["name"]), data))
                    continue
                give_back()
                return self._vt1_refused(response, data, on_update)
        except _Down:
            give_back()
            raise
        for wanted in claims:
            if not wanted.get("optional"):
                continue
            try:
                response = self._session._send(
                    "POST", "/api/leases", body=self._vt1_body(wanted), vt1=True
                )
            except _Down:
                break
            data = _json(response)
            if response.is_success and data.get("id"):
                taken.append((str(wanted["name"]), data))
        lease = BrokerLease(self._session, self, taken[0][1], vt1=taken)
        lease._start()
        return lease

    def _vt1_refused(
        self,
        response: httpx.Response,
        data: dict[str, Any],
        on_update: Callable[[Waiting], Any] | None,
    ) -> NotGranted | float:
        problem = self._session._key_problem(response)
        if problem is not None:
            return _key_outcome(problem)
        found = _problem(data)
        if response.status_code in (404, 405):
            return NotGranted("refused", "This server has no leases.", "unsupported")
        if response.status_code in (400, 403, 422):
            return NotGranted("refused", found["message"], found["code"], details=found["details"])
        if on_update is not None:
            on_update(Waiting("queued", None, None, [{"code": "held"}], None, data))
        return _retry_after(response, data) or DEFAULT_RETRY_S


def _key_outcome(problem: KeyProblem) -> NotGranted:
    return NotGranted("key", problem.message, problem.code, key_problem=problem)


class BrokerLease:
    """Cards you hold. Renewed by its own thread until :meth:`release`. Always true.

    ``ended`` is ``None`` while it stands, then ``released``, ``yielded``, ``preempted`` or
    ``lost``. After ``preempted`` (and after a yield), :attr:`successor` is the request that already
    waits in your place: ``lease.successor.wait()``.
    """

    def __init__(
        self,
        session: BrokerSession,
        request: BrokerRequest,
        view: dict[str, Any],
        *,
        vt1: list[tuple[str, dict[str, Any]]] | None = None,
    ) -> None:
        self._session = session
        self._request = request
        self._vt1 = vt1
        self.id = str(view.get("id") or "")
        self.view = view
        self.ended: str | None = None
        self.successor: BrokerRequest | None = None
        #: The notice in force, if any.
        self.notice: Notice | None = None
        self._pids = list(request._pids)
        self._seen: set[str] = set()
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._touch_only = False
        self._thread: threading.Thread | None = None

    def __repr__(self) -> str:
        return f"BrokerLease(id={self.id!r}, devices={self.devices}, ended={self.ended!r})"

    @property
    def is_vt1(self) -> bool:
        """Held on an older server: no queue place, no preemption, no guard."""
        return self._vt1 is not None

    @property
    def protocol(self) -> str:
        return PROTOCOL_VERSION if self.is_vt1 else BROKER_PROTOCOL

    @property
    def devices(self) -> list[int]:
        """Every card held now."""
        if self._vt1 is not None:
            return sorted({int(d) for _, row in self._vt1 for d in row.get("devices") or []})
        return [int(d) for d in self.view.get("devices") or []]

    def cards(self, name: str = "main") -> list[int]:
        """The cards of one claim; empty when an optional claim was not granted."""
        if self._vt1 is not None:
            return [int(d) for n, row in self._vt1 if n == name for d in row.get("devices") or []]
        placement = self.view.get("placement")
        rows = placement.get("claims") if isinstance(placement, dict) else None
        held = set(self.devices)
        for row in rows or []:
            if isinstance(row, dict) and row.get("name") == name:
                return [int(d) for d in row.get("devices") or [] if int(d) in held]
        return []

    # -- the renewal thread --------------------------------------------------------------

    def _start(self) -> None:
        self._session._track(self)
        self._absorb(self.view)
        self._thread = threading.Thread(
            target=self._run, name=f"broker-lease-{self.id}", daemon=True
        )
        self._thread.start()

    def _interval(self) -> float:
        ttl = self._request._vt1_ttl_s if self.is_vt1 else self.view.get("idle_ttl_s")
        quarter = float(ttl) / 4 if ttl else 60.0
        if self.is_vt1:
            return min(quarter, 60.0)
        if self._session.events_connected and self.notice is None:
            return max(1.0, quarter)
        return max(1.0, min(quarter, RENEW_AT_MOST_EVERY_S))

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(self._interval())
            self._wake.clear()
            if self._stop.is_set():
                return
            self.renew()

    def renew_soon(self) -> None:
        """Ask now instead of at the next interval (used for events)."""
        self._wake.set()

    def renew(self) -> bool:
        """Renew once. ``False``: the lease is over, or there was no answer (see ``ended``)."""
        if self._vt1 is not None:
            return self._renew_vt1()
        return self._patch({}) is not None

    def _renew_vt1(self) -> bool:
        assert self._vt1 is not None
        gone = []
        for name, row in list(self._vt1):
            path = f"/api/leases/{row.get('id')}"
            try:
                if not self._touch_only:
                    body = {"renew_time": _utc_now_iso()}
                    response = self._session._send("PATCH", path, body=body, vt1=True)
                    self._touch_only = response.status_code == 405
                if self._touch_only:
                    response = self._session._send("POST", f"{path}/touch", vt1=True)
            except _Down:
                return False
            if response.status_code == 404:
                gone.append((name, row))
        if gone:
            optional = {c["name"] for c in self._request._body["claims"] if c.get("optional")}
            self._vt1 = [pair for pair in self._vt1 if pair not in gone]
            if any(name not in optional for name, _ in gone):
                self._finish("lost")
                return False
        return True

    def _patch(self, fields: Mapping[str, Any]) -> dict[str, Any] | None:
        """PATCH and take in the reply. ``None`` when it was refused or did not arrive."""
        if self.ended or self._vt1 is not None:
            return None
        body: dict[str, Any] = {"renew_time": _utc_now_iso(), **fields}
        if self._pids:
            body["usage"] = {"pids": self._pids}
        try:
            response = self._session._send("PATCH", f"/api/leases/{self.id}", body=body)
        except _Down:
            return None
        data = _json(response)
        if response.is_success:
            self._absorb(data)
            return data
        found = _problem(data)
        if response.status_code == 503 and found["code"] == "preempted":
            self._finish("preempted", _ticket_id(found["details"].get("successor_request")))
        elif response.status_code == 404:
            self._finish("lost", _ticket_id(found["details"].get("successor_request")))
        else:
            log.warning("lease %s: %s (%s)", self.id, found["code"], response.status_code)
        return None

    def _absorb(self, view: dict[str, Any]) -> None:
        handler = self._request._on_preempt
        with self._lock:
            self.view = view
            row = view.get("preemption")
            if not isinstance(row, dict):
                self.notice = None
                return
            notice = Notice(
                id=str(row.get("id") or ""),
                reason_code=str(row.get("reason_code") or ""),
                resource=str(row.get("resource") or "gpu"),
                devices=[int(d) for d in row.get("devices") or []],
                by_priority=row.get("by_priority"),
                deadline_in_s=float(row.get("deadline_in_s") or 0.0),
                forced=row.get("at_deadline") == "forced",
                received_at=time.monotonic(),
            )
            self.notice = notice
            if notice.id in self._seen:
                return
            self._seen.add(notice.id)
        if handler is not None:
            self._in_thread(handler, self, notice)

    def _in_thread(self, call: Callable[..., Any], *args: Any) -> None:
        def run() -> None:
            try:
                call(*args)
            except Exception:  # the program's handler must not stop the renewals
                log.exception("the handler for lease %s failed", self.id)

        threading.Thread(target=run, name=f"broker-notice-{self.id}", daemon=True).start()

    def _finish(self, how: str, successor: str | None = None) -> None:
        with self._lock:
            if self.ended:
                return
            self.ended = how
            self.notice = None
            if successor:
                self.successor = self._request._successor(successor)
        self._stop.set()
        self._wake.set()
        self._session._untrack(self)
        if how in ("lost", "preempted") and self._request._on_lost is not None:
            self._in_thread(self._request._on_lost, self)

    # -- what you can do with it ------------------------------------------------------------

    def release(self, *, requeue: bool | None = None) -> BrokerRequest | None:
        """Give the cards back. **Free the memory first.**

        During a preemption notice the server queues a successor by itself; it is returned (and is
        :attr:`successor`). ``requeue=True`` does the same without a notice (yielding early),
        ``requeue=False`` never.
        """
        if self.ended:
            return self.successor
        if self._vt1 is not None:
            for _, row in self._vt1:
                with contextlib.suppress(_Down):
                    self._session._send("DELETE", f"/api/leases/{row.get('id')}", vt1=True)
            self._finish("released")
            return None
        noticed = self.notice is not None
        params = {} if requeue is None else {"requeue": json.dumps(requeue)}
        successor = None
        try:
            response = self._session._send("DELETE", f"/api/leases/{self.id}", params=params)
            data = _json(response)
            successor = _ticket_id(data.get("successor_request")) or _ticket_id(
                _problem(data)["details"].get("successor_request")
            )
        except _Down:
            log.warning("lease %s: release did not arrive; its time limit will end it", self.id)
        if requeue is False:
            successor = None
        how = "released"
        if successor:
            how = "preempted" if noticed else "yielded"
        with self._lock:
            # Our own doing: on_lost must not fire for it.
            if not self.ended:
                self.ended = how
                self.notice = None
                if successor:
                    self.successor = self._request._successor(successor)
        self._stop.set()
        self._wake.set()
        self._session._untrack(self)
        return self.successor

    def guard(self, minutes: float) -> bool:
        """Ask not to be preempted for so long (class 2, at most 75 min, then a checkpoint)."""
        return self._patch({"no_preempt_for_s": float(minutes) * 60}) is not None

    def checkpoint(self) -> bool:
        """Stopping here is cheap. A waiting preemption shows in :attr:`notice` right after."""
        return self._patch({"checkpoint": True}) is not None

    def shrink(self, devices: Sequence[int]) -> bool:
        """Give back only these cards (free them first) and go on with the rest."""
        if self._vt1 is not None:
            return False
        return self._patch({"release_devices": [int(d) for d in devices]}) is not None

    def set_priority(self, priority: int) -> bool:
        """Change the class of work in progress. The server may lower it."""
        self._request._body["priority"] = int(priority)
        return self._patch({"priority": int(priority)}) is not None

    def set_remaining(self, seconds: float | None) -> bool:
        """Say how much longer this will take; the queue's estimates use it."""
        return self._patch({"expected_remaining_s": seconds}) is not None

    def set_pids(self, pids: Sequence[int]) -> bool:
        """The processes that use the cards, so that the server does not take them for strangers."""
        self._pids = [int(p) for p in pids]
        self._request._pids = list(self._pids)
        return self._patch({}) is not None


async def wait_async(
    request: BrokerRequest,
    *,
    on_update: Callable[[Waiting], Any] | None = None,
    give_up_when_down_for_s: float = 60.0,
) -> BrokerLease | NotGranted:
    """:meth:`BrokerRequest.wait` for asyncio. Cancelling the task leaves the queue."""
    loop = asyncio.get_running_loop()

    def update(waiting: Waiting) -> None:
        if on_update is not None:
            loop.call_soon_threadsafe(on_update, waiting)

    work = asyncio.ensure_future(
        asyncio.to_thread(
            request.wait, on_update=update, give_up_when_down_for_s=give_up_when_down_for_s
        )
    )
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:

        def tidy() -> None:
            request.cancel()

        await asyncio.to_thread(tidy)
        late = await work
        if isinstance(late, BrokerLease):  # granted in the same instant: do not keep the cards
            await asyncio.to_thread(late.release, requeue=False)
        raise
