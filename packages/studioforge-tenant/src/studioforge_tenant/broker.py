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

**An older server** (no ``lease_queue`` in its capabilities) gets ``vt.1`` calls only: the same
acquire body as :class:`~studioforge_tenant.client.TenantClient`, and by default its rule on what to
ask again (``vt1_retry="today"``: a card that is simply held ends the wait at once). Not quite the
same is a request with **several** claims, which ``vt.1`` cannot express: they are taken one after
the other, and all given back if a required one is missing.

Nothing but the standard library is needed.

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

from studioforge_tenant._wire import (
    PROTOCOL_VERSION,
    RETRYABLE,
    Down,
    Response,
    Transport,
    Unreachable,
    Unsupported,
    read_details,
    read_error,
    read_json,
    read_retry_after,
    send,
    utc_now_iso,
    with_query,
)
from studioforge_tenant._wire import lines as stream_lines
from studioforge_tenant.events import EVENT_PREFIX, Event, parse_sse
from studioforge_tenant.keys import KeyProblem, KeySource

log = logging.getLogger("studioforge_tenant")

BROKER_PROTOCOL = "vt.2"
PRIORITY_BACKGROUND = 3
QUEUE_FEATURE = "lease_queue"
RENEW_AT_MOST_EVERY_S = 20.0
#: How long one poll may hang. Also how long ``cancel`` may take to be noticed.
POLL_WAIT_S = 5.0
DEFAULT_RETRY_S = 15.0
#: A ``vt.1`` acquire may unload and load models before it answers.
VT1_ACQUIRE_TIMEOUT_S = 900.0
#: The longest silence of an event stream; the server sends a comment every 15 s.
STREAM_SILENCE_S = 40.0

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
    #: Rises when the same notice got worse.
    seq: int = 1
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

    ``reason``: ``cancelled``, ``expired``, ``refused`` (see ``code``; ``retry_after_s`` when the
    server says that asking later may help), ``down`` (no answer from the server) or ``key`` (see
    ``key_problem``). ``down`` with the code ``reply_lost`` means that an older server may have
    granted a lease whose answer never came: ``details["leases"]`` names the candidates.
    """

    reason: str
    message: str
    code: str = ""
    key_problem: KeyProblem | None = None
    retry_after_s: float | None = None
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


def _problem(body: dict[str, Any]) -> dict[str, Any]:
    """code, message and extras from either error shape."""
    err = read_error(body)
    details = dict(read_details(body))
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
        transport: Transport | None = None,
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
        if not tenant.isascii() or not tenant.isprintable() or not tenant.strip():
            raise ValueError("tenant must be a plain name")
        self._transport: Transport = transport or send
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
        thread = self._events_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(0.2)  # it may sit in a silent stream; it is a daemon and ends by itself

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
        job: str | None = None,
    ) -> Response:
        """One call. Raises :class:`Down` when nothing sensible came back."""
        sent = {"Accept": "application/json" if vt1 else f"application/json, {_PROBLEM}"}
        sent |= {"X-SF-Client": self.tenant, **(headers or {})}
        if not vt1:
            sent["X-SF-Protocol"] = BROKER_PROTOCOL
            if job:
                sent["X-SF-Job"] = job
        value = self.key.read()
        if value:
            sent["Authorization"] = f"Bearer {value}"
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            sent["Content-Type"] = "application/json"
        url = self.url + with_query(path, params)
        response = self._transport(method, url, sent, data, timeout_s or self._timeout)
        if response.status_code >= 500 and not _problem(read_json(response))["code"]:
            raise Down(f"http {response.status_code}")
        return response

    def _key_problem(self, response: Response) -> KeyProblem | None:
        found = _problem(read_json(response))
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
        except Down as exc:
            return self._down(str(exc))
        data = read_json(response)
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
        except Down:
            return None
        if response.status_code in (401, 403):
            return None
        implemented = read_json(response).get("implemented") if response.is_success else None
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
        except Down as exc:
            return self._down(str(exc))
        problem = self._key_problem(response)
        if problem is not None:
            return problem
        data = read_json(response)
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
            raw=read_json(response),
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
        keepalive_s: float | None = None,
        holder: str | None = None,
        job_id: str | None = None,
        label: str | None = None,
        on_behalf_of: str | None = None,
        model_ids: Sequence[str] = (),
        instances: Sequence[Mapping[str, Any]] = (),
        exact: bool = False,
        pids: Sequence[int] = (),
        callback: Mapping[str, str] | None = None,
        vacate_url: str | None = None,
        vacate_token: str | None = None,
        acquire_timeout_s: float | None = None,
        vt1_retry: str = "today",
        vt1_ttl_s: float | None = 3600.0,
        vt1_reason: str = "",
        vt1_force: bool = False,
    ) -> BrokerRequest:
        """Describe what is needed. Nothing is sent before :meth:`BrokerRequest.wait`.

        ``on_preempt(lease, notice)`` runs in its own thread when the cards are wanted back. Giving
        it is what makes the lease preemptible; leave it out and the lease is never cut.
        It runs **again** when a notice gets worse: one that only asked may be followed by one that
        is ``forced``. ``on_lost(lease)`` runs when the lease ended without you. ``job_id`` must be
        a random id. ``holder`` is the name the lease is known by (default: the tenant).

        The ``vt1_*`` arguments count on an older server only. ``vt1_retry``: ``"today"`` asks again
        where :class:`TenantClient` calls a refusal retryable (a model is busy, a holder is
        leaving) and gives up on a card that is simply held; ``"always"`` keeps asking until
        ``max_wait_s``; ``"never"`` asks once. ``acquire_timeout_s`` is 900 s there, because an
        acquire may load models before it answers.
        """
        if vt1_retry not in ("today", "always", "never"):
            raise ValueError("vt1_retry is 'today', 'always' or 'never'")
        if vacate_url and not vacate_token:
            raise ValueError("a vacate_url needs a vacate_token to be trusted at the other end")
        wanted = [dict(c) for c in (claims or [claim()])]
        names = [str(c.setdefault("name", f"claim{i}")) for i, c in enumerate(wanted)]
        if len(set(names)) != len(names):
            raise ValueError("every claim needs its own name")
        if all(c.get("optional") for c in wanted):
            raise ValueError("at least one claim must be required")
        body: dict[str, Any] = {
            "holder": holder or self.tenant,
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
            "keepalive_s": keepalive_s,
            "vacate_url": vacate_url,
            "vacate_token": vacate_token if vacate_url else None,
        }
        body.update({k: v for k, v in optional.items() if v is not None})
        return BrokerRequest(
            self,
            body,
            on_preempt=on_preempt,
            on_lost=on_lost,
            pids=list(pids),
            vt1=_Vt1(vt1_retry, vt1_ttl_s, vt1_reason, vt1_force),
            acquire_timeout_s=acquire_timeout_s,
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

    def plan(self) -> Any:
        """Card by card, who has it until when and who is next (``plan.schema.json``)."""
        return self._call("GET", "/api/broker/v1/plan")

    def reserve(
        self,
        devices: Sequence[int],
        *,
        for_tenant: str | None,
        for_s: float | None = None,
        until: float | None = None,
        preempt: bool = False,
        client_ref: str | None = None,
    ) -> Any:
        """Keep cards for one tenant, for ``"owner"`` (the person at the machine) or for nobody.

        Needs an admin key. ``for_s`` counts on the server's clock; ``until`` is Unix time. Returns
        the override with its ``id``, or something false. To lend the cards of your own lanes use
        :meth:`pause`: a reservation for the owner shuts out the owner's other programs too.
        """
        body: dict[str, Any] = {
            "kind": "reserve_devices",
            "devices": [int(d) for d in devices],
            "tenant": for_tenant,
            "preempt": bool(preempt),
        }
        return self._override(body, for_s, until, client_ref)

    def pause(
        self,
        tenants: Sequence[str],
        *,
        devices: Sequence[int] | None = None,
        for_s: float | None = None,
        until: float | None = None,
        preempt: bool = False,
        client_ref: str | None = None,
    ) -> Any:
        """Keep these tenants off these cards (or off all); everybody else may use them.

        An ``inference`` key may do this for its own tenants. **Do not depend on it**: a script that
        lends cards goes on pausing its own work whatever this answered.
        """
        body: dict[str, Any] = {
            "kind": "pause_tenant",
            "target": {"tenants": list(tenants)},
            "preempt": bool(preempt),
        }
        if devices is not None:
            body["devices"] = [int(d) for d in devices]
        return self._override(body, for_s, until, client_ref)

    def _override(
        self, body: dict[str, Any], for_s: float | None, until: float | None, ref: str | None
    ) -> Any:
        body |= _end(for_s, until)
        if ref:
            body["client_ref"] = ref
        headers = {"Idempotency-Key": f'"{uuid.uuid4()}"'}
        answer = self._call("POST", "/api/broker/v1/overrides", body=body, headers=headers)
        if isinstance(answer, ServerDown):  # the key makes a second try harmless
            answer = self._call("POST", "/api/broker/v1/overrides", body=body, headers=headers)
        return answer

    def extend(
        self, override_id: str, *, for_s: float | None = None, until: float | None = None
    ) -> Any:
        """Move the end of a reservation or pause, without a gap."""
        path = f"/api/broker/v1/overrides/{override_id}"
        return self._call("PATCH", path, body=_end(for_s, until))

    def clear_reservation(self, override_id: str) -> bool:
        """Clear exactly that reservation or pause. ``True`` also when it is already gone."""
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
            url = f"{self.url}/api/broker/v1/events"
            headers["X-SF-Client"] = self.tenant
            try:
                with stream_lines(url, headers, STREAM_SILENCE_S) as found:
                    self.events_connected = True
                    pause = 1.0
                    for event in parse_sse(found):
                        last = str(event.get("id") or last)
                        self.handle_event(event)
                        if self._closed.is_set():
                            return
            except Down:
                pass
            finally:
                self.events_connected = False
            self._closed.wait(pause)
            pause = min(60.0, pause * 2)


def _end(for_s: float | None, until: float | None) -> dict[str, float]:
    if (for_s is None) == (until is None):
        raise ValueError("give for_s or until")
    return {"until": float(until)} if until is not None else {"for_s": float(for_s or 0.0)}


@dataclass(frozen=True)
class _Vt1:
    """How to talk to an older server."""

    retry: str = "today"
    ttl_s: float | None = 3600.0
    reason: str = ""
    force: bool = False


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
        vt1: _Vt1,
        acquire_timeout_s: float | None = None,
        ticket: str | None = None,
    ) -> None:
        self._session = session
        self._body = body
        self._on_preempt = on_preempt
        self._on_lost = on_lost
        self._pids = pids
        self._vt1 = vt1
        self._acquire_timeout_s = acquire_timeout_s
        self._once = False
        self._deadline = float("inf")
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
            vt1=self._vt1,
            acquire_timeout_s=self._acquire_timeout_s,
            ticket=ticket,
        )

    @property
    def _job(self) -> str | None:
        job = self._body.get("job_id")
        return str(job) if job else None

    def cancel(self) -> None:
        """Leave the queue, from any thread. :meth:`wait` then returns ``cancelled``."""
        self._cancelled.set()
        self._drop_ticket()

    def _drop_ticket(self) -> None:
        ticket = self.ticket
        if ticket:
            with contextlib.suppress(Down):
                path = f"/api/broker/v1/requests/{ticket}"
                self._session._send("DELETE", path, job=self._job)

    def set_priority(self, priority: int) -> bool:
        """Change the class, waiting or not yet sent. The server may lower it again."""
        self._body["priority"] = int(priority)
        ticket = self.ticket
        if not ticket:
            return True
        path = f"/api/broker/v1/requests/{ticket}"
        return isinstance(
            self._session._call("PATCH", path, body={"priority": int(priority)}, job=self._job),
            dict,
        )

    def wait(
        self,
        *,
        mode: str = "wait",
        cancel: threading.Event | None = None,
        on_update: Callable[[Waiting], Any] | None = None,
        give_up_when_down_for_s: float = 60.0,
    ) -> BrokerLease | NotGranted:
        """Block until the cards are there, or it is clear that they will not be.

        ``cancel`` is noticed within a few seconds; :meth:`cancel` at once. A server that stops
        answering is asked again for ``give_up_when_down_for_s`` before this returns ``down``; the
        place in the queue survives a restart of the server.

        ``mode="once"``: now or not at all. Asks one time, does not queue, and returns
        ``refused`` with ``retry_after_s`` when the cards are not free.
        """
        if mode not in ("wait", "once"):
            raise ValueError("mode is 'wait' or 'once'")
        self._once = mode == "once"
        deadline = self._deadline = time.monotonic() + float(self._body["max_wait_s"])
        down_since: float | None = None
        down_why = ""

        def stopped() -> bool:
            return self._cancelled.is_set() or (cancel is not None and cancel.is_set())

        def pause(seconds: float) -> None:
            # Never past the deadline: whoever has 5 s must not sleep the 300 s the server advises.
            end = min(deadline, time.monotonic() + max(0.05, seconds))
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
            except Down as exc:
                down_why = str(exc)
                if self._once:
                    return NotGranted(
                        "down",
                        f"StudioForge at {self._session.url} does not answer.",
                        details={"error": down_why},
                    )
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
            raise Down(f"http {response.status_code}")
        if QUEUE_FEATURE not in features:
            return self._vt1_step(on_update)
        return self._ask()

    def _ask(self) -> BrokerLease | NotGranted | float:
        headers = {"Idempotency-Key": f'"{self._idempotency}"'}
        if not self._once:
            headers["Prefer"] = "respond-async"
        # A lost answer does no harm here: the same key asks what became of the first try.
        response = self._session._send(
            "POST",
            "/api/leases",
            body=self._body,
            headers=headers,
            timeout_s=self._acquire_timeout_s,
            job=self._job,
        )
        data = read_json(response)
        if response.status_code == 202:
            self.ticket = _ticket_id(data.get("name")) or _ticket_id(
                response.headers.get("location")
            )
            if not self.ticket:
                raise Down("a ticket without a name")
            return 0.05
        if response.is_success:
            return self._granted(data)
        return self._refused(response, data)

    def _refused(self, response: Response, data: dict[str, Any]) -> NotGranted | float:
        problem = self._session._key_problem(response)
        if problem is not None:
            return _key_outcome(problem)
        found = _problem(data)
        code = found["code"]
        if code == "idempotency_ended":
            # The first try was granted or queued, and that has ended while we could not hear.
            self._start_over()
            self.ticket = _ticket_id(found["details"].get("successor_request"))
            return 0.05
        if code == "broker_disabled":
            self._start_over()
            return DEFAULT_RETRY_S if not self._once else _refusal(response, data)
        if not self._once and (
            response.status_code in (429, 503) or code == "idempotency_in_progress"
        ):
            return read_retry_after(response, data) or DEFAULT_RETRY_S
        return _refusal(response, data)

    def _poll(self, on_update: Callable[[Waiting], Any] | None) -> BrokerLease | NotGranted | float:
        wait_s = min(POLL_WAIT_S, max(0.0, self._deadline - time.monotonic()))
        response = self._session._send(
            "GET",
            f"/api/broker/v1/requests/{self.ticket}",
            params={"wait": round(wait_s, 1)},
            timeout_s=wait_s + self._session._timeout,
            job=self._job,
        )
        data = read_json(response)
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
        if code != "request_expired":
            return NotGranted("refused", str((data.get("error") or {}).get("message") or ""), code)
        return NotGranted("expired", "No card became free in time.", code)

    def _start_over(self) -> None:
        self.ticket = None
        self._idempotency = str(uuid.uuid4())

    def _claim(self, lease: dict[str, Any]) -> BrokerLease | NotGranted | float:
        """The first renewal claims the cards. Too late? Then follow the successor ticket."""
        body: dict[str, Any] = {"renew_time": utc_now_iso()}
        if self._pids:
            body["usage"] = {"pids": self._pids}
        path = f"/api/leases/{lease.get('id')}"
        response = self._session._send("PATCH", path, body=body, job=self._job)
        data = read_json(response)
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
            "holder": self._body["holder"],
            "reason": self._vt1.reason,
            "idle_ttl_s": self._vt1.ttl_s,
            "priority": int(self._body.get("priority") or PRIORITY_BACKGROUND),
            "force": self._vt1.force,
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
        for name in ("model_ids", "instances", "vacate_url", "vacate_token"):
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
                with contextlib.suppress(Down):
                    self._session._send("DELETE", f"/api/leases/{row.get('id')}", vt1=True)

        for wanted in [*required, *(c for c in claims if c.get("optional"))]:
            try:
                response = self._session._send(
                    "POST",
                    "/api/leases",
                    body=self._vt1_body(wanted),
                    timeout_s=self._acquire_timeout_s or VT1_ACQUIRE_TIMEOUT_S,
                    vt1=True,
                )
            except Down as exc:
                if wanted.get("optional") and not exc.sent:
                    break
                give_back()
                if not exc.sent:
                    raise
                return self._reply_lost(str(exc))
            data = read_json(response)
            if response.is_success and data.get("id"):
                taken.append((str(wanted["name"]), data))
            elif not wanted.get("optional"):
                give_back()
                return self._vt1_refused(response, data, on_update)
        lease = BrokerLease(self._session, self, taken[0][1], vt1=taken)
        lease._start()
        return lease

    def _reply_lost(self, why: str) -> NotGranted:
        """``vt.1`` cannot say what became of a call whose answer was lost.

        Asking again could be refused by our own lease for as long as that lasts, and taking over
        whatever lease stands in our name could take a sibling's. So it is told, not guessed.
        """
        known = set(self._session._leases)
        found = []
        with contextlib.suppress(Down):
            rows = read_json(self._session._send("GET", "/api/leases", vt1=True)).get("leases")
            for row in rows or []:
                if isinstance(row, dict) and row.get("holder") == self._body["holder"]:
                    found.append(str(row.get("id")))
        return NotGranted(
            "down",
            "StudioForge did not answer in time. It may have granted a lease all the same; look "
            "at the leases under this program's name before asking again.",
            "reply_lost",
            details={"error": why, "leases": [x for x in found if x not in known]},
        )

    def _vt1_refused(
        self,
        response: Response,
        data: dict[str, Any],
        on_update: Callable[[Waiting], Any] | None,
    ) -> NotGranted | float:
        problem = self._session._key_problem(response)
        if problem is not None:
            return _key_outcome(problem)
        found = _problem(data)
        if response.status_code in (404, 405):
            return NotGranted("refused", "This server has no leases.", "unsupported")
        retry = self._vt1.retry
        waits = retry == "always" or (retry == "today" and found["code"] in RETRYABLE)
        if self._once or not waits or response.status_code in (400, 403, 422):
            return _refusal(response, data)
        if on_update is not None:
            on_update(Waiting("queued", None, None, [{"code": "held"}], None, data))
        return read_retry_after(response, data) or DEFAULT_RETRY_S


def _refusal(response: Response, data: dict[str, Any]) -> NotGranted:
    found = _problem(data)
    return NotGranted(
        "refused",
        found["message"],
        found["code"] or f"http_{response.status_code}",
        retry_after_s=read_retry_after(response, data),
        details=found["details"],
    )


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
        self._seen: set[tuple[str, int]] = set()
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._touch_only = False
        self._checkpoints = 0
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
        if self.is_vt1:
            ttl = self._request._vt1.ttl_s
            return min(ttl / 4 if ttl else 60.0, 60.0)
        within = self.view.get("renew_within_s")
        if within is None:
            ttl = self.view.get("idle_ttl_s")
            within = min(float(ttl) / 4 if ttl else RENEW_AT_MOST_EVERY_S, RENEW_AT_MOST_EVERY_S)
        # A little early, so that one slow answer does not make us late.
        return max(0.5, float(within) * 0.8)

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
                    body = {"renew_time": utc_now_iso()}
                    response = self._session._send("PATCH", path, body=body, vt1=True)
                    self._touch_only = response.status_code == 405
                if self._touch_only:
                    response = self._session._send("POST", f"{path}/touch", vt1=True)
            except Down:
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
        body: dict[str, Any] = {"renew_time": utc_now_iso(), **fields}
        if self._pids:
            body["usage"] = {"pids": self._pids}
        # A plain renewal is harmless to repeat; anything else gets a key and one more try.
        headers = {"Idempotency-Key": f'"{uuid.uuid4()}"'} if fields else {}
        path = f"/api/leases/{self.id}"
        for last in (not fields, True):
            try:
                response = self._session._send(
                    "PATCH", path, body=body, headers=headers, job=self._request._job
                )
                break
            except Down:
                if last:
                    return None
        data = read_json(response)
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
                seq=int(row.get("seq") or 1),
                received_at=time.monotonic(),
            )
            self.notice = notice
            if (notice.id, notice.seq) in self._seen:
                return
            self._seen.add((notice.id, notice.seq))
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
                with contextlib.suppress(Down):
                    self._session._send("DELETE", f"/api/leases/{row.get('id')}", vt1=True)
            self._finish("released")
            return None
        noticed = self.notice is not None
        params = {} if requeue is None else {"requeue": json.dumps(requeue)}
        successor = None
        path = f"/api/leases/{self.id}"
        job = self._request._job
        try:
            try:
                response = self._session._send("DELETE", path, params=params, job=job)
            except Down:  # a repeated release answers with the same successor
                response = self._session._send("DELETE", path, params=params, job=job)
            data = read_json(response)
            successor = _ticket_id(data.get("successor_request")) or _ticket_id(
                _problem(data)["details"].get("successor_request")
            )
        except Down:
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
        """Ask not to be preempted for so long. ``False`` also on an older server (``is_vt1``).

        Class 2: at most 75 min. Class 3: at most 20 min, and class 1 passes. Then a checkpoint is
        needed before the next one.
        """
        return self._patch({"no_preempt_for_s": float(minutes) * 60}) is not None

    def checkpoint(self) -> bool:
        """Stopping here is cheap. A waiting preemption shows in :attr:`notice` right after."""
        with self._lock:
            self._checkpoints += 1
            body = {"checkpoint": True, "checkpoint_seq": self._checkpoints}
        return self._patch(body) is not None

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
