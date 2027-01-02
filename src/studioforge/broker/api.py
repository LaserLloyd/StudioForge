# SPDX-License-Identifier: MIT-0
"""The endpoints of ``docs/contracts/broker/openapi.yaml``, without a web framework.

:meth:`BrokerApi.handle` takes a :class:`Call` and answers a :class:`Reply`; it never blocks.
When the caller asked to wait (``?wait=30``), the reply has a :class:`Hold`: the transport waits
on ``service.changed`` until ``hold.done()`` or ``hold.seconds`` are over, then sends
``hold.finish()`` instead.

Authentication is the server's: a :class:`Call` arrives with its :class:`Caller` established.
``POST /api/leases`` without any opt-in belongs to the existing route (:func:`opted_in` tells),
and so does everything about a lease the broker does not know (:meth:`BrokerApi.knows`).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any
from urllib.parse import urlsplit

from studioforge.broker import errors, wire
from studioforge.broker.events import sse_frame, visible
from studioforge.broker.keyhook import KeyDirectory
from studioforge.broker.model import BrokerRefusal, Caller, Lease, Preemption, Request
from studioforge.broker.policy import read_tenant
from studioforge.broker.service import BrokerService
from studioforge.broker.store import StoreError
from studioforge.broker.views import Views, etag

BASE = "/api/broker/v1"
LEASES = "/api/leases"
JSON = "application/json"
PROBLEM = "application/problem+json"
POLL_AGAIN_S = 15
MAX_POLL_S = 60.0
MAX_FOR_S = 31_536_000.0
KEEPALIVE_BY_STREAM_S = 60.0
CREDENTIAL_NAMES = frozenset(
    {"key", "api_key", "apikey", "token", "access_token", "authorization", "secret"}
)
_SCOPE_RANK = {"read": 0, "inference": 1, "models": 2, "admin": 3}
_REF = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


@dataclass(frozen=True)
class Call:
    method: str
    path: str
    caller: Caller
    query: Mapping[str, str] = field(default_factory=dict)
    #: Lower-case names.
    headers: Mapping[str, str] = field(default_factory=dict)
    body: Any = None
    #: ``loopback``, ``tailnet``, ``lan-tls``, or ``lan`` for anything unprotected.
    network: str = "loopback"


@dataclass(frozen=True)
class Reply:
    status: int
    body: Any = None
    headers: dict[str, str] = field(default_factory=dict)
    content_type: str = JSON
    hold: Hold | None = None


@dataclass(frozen=True)
class Hold:
    """Wait for ``done`` (at most ``seconds``) on ``service.changed``, then send ``finish()``."""

    seconds: float
    done: Callable[[], bool]
    finish: Callable[[], Reply]


def opted_in(body: Any, prefer: str | None) -> bool:
    """Did this ``POST /api/leases`` use anything of ``vt.2``? If not, answer it as ever."""
    if not isinstance(body, dict):
        return False
    return (
        wire.read_prefer(prefer)[0]
        or body.get("queue") is True
        or body.get("protocol") == "vt.2"
        or any(body.get(name) is not None for name in wire.VT2_FIELDS)
    )


class BrokerApi:
    """``lease_base`` gives the ``vt.1`` record of a lease, ``release_extras`` the lists of the
    ``vt.1`` release reply."""

    def __init__(
        self,
        service: BrokerService,
        *,
        mode: str = "enforce",
        keys: KeyDirectory | None = None,
        lease_base: Callable[[Lease], Mapping[str, Any]] | None = None,
        release_extras: Callable[[Lease], Mapping[str, Any]] | None = None,
        rehearse: Callable[[], Mapping[str, Any]] | None = None,
        held_back: Callable[[], str | None] = lambda: None,
        lease_table: Callable[[], str] = lambda: "ok",
        version: str = "",
    ) -> None:
        self._service = service
        self._keys = keys
        self._lease_base = lease_base or (lambda _lease: {})
        self._release_extras = release_extras or (lambda _lease: {})
        self._rehearse = rehearse
        self._held_back = held_back
        self._mode = mode
        self._version = version
        #: Actor -> open streams.
        self._streams: dict[str, int] = {}
        self.views = Views(
            service.broker,
            service.policy,
            service.clock,
            mode,
            kind_of=lambda lease: str(self._lease_base(lease).get("kind") or "other"),
            listens=lambda actor: actor in self._streams,
            unmatched=lambda: list(service.unmatched_labels),
            lease_table=lease_table,
            lease_base=self._lease_base,
        )

    @property
    def mode(self) -> str:
        return self._mode

    def use_mode(self, mode: str) -> None:
        """Between two calls: ``observe`` takes no requests, ``enforce`` does."""
        with self._service.locked():
            self._mode = mode
            self.views.use_mode(mode)

    def knows(self, lease_id: str) -> bool:
        """Is this lease the broker's own (standing or ended), not one of the ``vt.1`` book?"""
        lease = self._service.broker.leases.get(lease_id)
        return lease is not None and not lease.foreign

    def list_row(
        self, caller: Caller, headers: Mapping[str, str], lease_id: str, row: Mapping[str, Any]
    ) -> dict[str, Any]:
        """One row of ``GET /api/leases``, ``row`` being today's.

        An old caller gets it as it is. One that sends ``X-SF-Protocol: vt.2`` gets other holders'
        leases filtered.
        """
        lease = self._service.broker.leases.get(lease_id)
        if lease is None or caller.is_admin or self.views.owns(caller, lease.actor):
            return dict(row)
        if headers.get("x-sf-protocol", "").strip().lower() == "vt.2":
            return self.views.filtered(caller, row, lease.tenant)
        # Every vt.1 field as ever; what vt.2 added for the holder alone is not for others.
        private = ("job_id", "successor_request", "predecessor_lease")
        return {k: None if k in private else v for k, v in row.items()}

    # -- dispatch ----------------------------------------------------------------------------

    def handle(self, call: Call) -> Reply:
        """Never raises for anything a client can cause."""
        try:
            with self._service.locked():
                self._check_transport(call)
                job = call.headers.get("x-sf-job")
                if job:
                    call = replace(call, caller=replace(call.caller, job=job))
                self._service.note_label(call.caller)
                self._service.look()
                return self._route(call)
        except BrokerRefusal as refusal:
            return self._refused(call, refusal)
        except (OverflowError, RecursionError):  # numbers and nesting beyond all reason
            return self._refused(call, wire.wrong("body", "has a value out of range"))
        except StoreError:  # also while the server ends
            closed = BrokerRefusal(
                "broker_not_ready", "The broker's database does not answer.", retry_after_s=30.0
            )
            return self._refused(call, closed)

    def _refused(self, call: Call, refusal: BrokerRefusal) -> Reply:
        notice = refusal.details.get("preemption")
        if isinstance(notice, Preemption):
            refusal.details["preemption"] = self.views.preemption(notice)
        wait = errors.retry_after(refusal)
        headers = {} if wait is None else {"Retry-After": str(wait)}
        wants = PROBLEM in call.headers.get("accept", "")
        if call.path.startswith(BASE) or wants:
            return Reply(errors.status_of(refusal), errors.problem(refusal), headers, PROBLEM)
        return Reply(errors.status_of(refusal), errors.envelope(refusal), headers)

    def _check_transport(self, call: Call) -> None:
        if any(name.lower() in CREDENTIAL_NAMES for name in call.query):
            raise BrokerRefusal(
                "credential_in_query",
                "A credential does not belong in the URL. Send it in the Authorization header, "
                "and replace the one that was just sent this way.",
            )
        row = self._service.policy.key(call.caller.key_id)
        allowed = row.networks if row is not None else None
        if call.network == "lan" or (allowed is not None and call.network not in allowed):
            raise BrokerRefusal(
                "insecure_transport",
                "This key may not be used from here. The broker answers this machine, a private "
                "overlay network, or TLS.",
            )

    def _route(self, call: Call) -> Reply:
        method = "GET" if call.method == "HEAD" else call.method
        path = call.path.rstrip("/")
        for verb, pattern, scope, name in _ROUTES:
            found = pattern.fullmatch(path)
            if found is None or verb != method:
                continue
            if _SCOPE_RANK[call.caller.scope] < _SCOPE_RANK[scope]:
                raise BrokerRefusal(
                    "permission_denied",
                    f"This key has the scope {call.caller.scope}; this needs {scope}.",
                    scope=call.caller.scope,
                    needed=scope,
                )
            reply: Reply = getattr(self, name)(call, *found.groups())
            return reply
        raise BrokerRefusal("request_not_found", f"There is nothing at {method} {path}.")

    @staticmethod
    def _body(call: Call) -> dict[str, Any]:
        if not isinstance(call.body, dict):
            raise BrokerRefusal("invalid_request_error", "The body must be a JSON object.")
        return call.body

    def _local(self, call: Call) -> bool:
        return call.network == "loopback"

    # -- leases --------------------------------------------------------------------------------

    def _lease_body(self, caller: Caller, lease: Lease) -> dict[str, Any]:
        return self.views.lease(caller, lease, self._lease_base(lease))

    def check_call(
        self, caller: Caller, *, lease_id: str | None = None, loads: bool = False
    ) -> Reply | None:
        """Ask this before an inference call, or a load (``loads``), is carried out.

        ``None``: go on. Otherwise the refusal to send: the call is made under a lease that was
        preempted, or it would load during a forced notice. Then nothing may be loaded.
        """
        try:
            with self._service.locked():
                broker = self._service.broker
                named = broker.leases.get(lease_id or "")
                if named is not None and not broker.may_act(caller, named):
                    raise BrokerRefusal("not_your_lease", "This lease is another holder's.")
                broker.check_call(caller, lease_id=lease_id, loads=loads)
                return None
        except BrokerRefusal as refusal:
            return self._refused(Call("POST", "", caller), refusal)

    def _once(self, call: Call, body: Any, work: Callable[[], Any]) -> tuple[Any, bool]:
        key = call.headers.get("idempotency-key")
        return self._service.once(call.caller, f"{call.method} {call.path}", key, body, work)

    def _acquire(self, call: Call) -> Reply:
        body = self._body(call)
        if self._mode != "enforce":
            raise BrokerRefusal(
                "broker_disabled", f"The broker takes no requests; its mode is {self._mode}."
            )
        limits = self._service.policy.limits
        read = wire.read_acquire(body, call.headers.get("prefer"), limits, local=self._local(call))
        self._check_callback(call.caller, read.spec.holder, read.spec.passthrough)

        def work() -> tuple[str, str]:
            found = self._service.submit(call.caller, read.spec, queue=read.queue)
            return ("lease" if isinstance(found, Lease) else "request"), found.id

        (kind, found_id), repeat = self._once(call, body, work)
        broker = self._service.broker
        if kind == "lease":
            lease = broker.leases.get(found_id)
            if lease is None or not lease.standing:
                raise _ended("lease_id", found_id, lease)
            return self._granted(call.caller, lease, read)
        request = broker.requests.get(found_id)
        if repeat:
            granted = broker.leases.get(request.lease_id or "") if request is not None else None
            over = granted is not None and not granted.standing
            if request is None or over or (granted is None and not request.waiting):
                raise _ended("request_id", found_id, granted if over else request)
        assert request is not None
        reply = self._queued(call.caller, request, read)
        if read.prefer_wait_s and request.waiting:

            def finish() -> Reply:
                with self._service.locked():
                    lease = broker.leases.get(request.lease_id or "")
                    if request.phase == "granted" and lease is not None and lease.standing:
                        # Nobody saw the ticket: asking and claiming are this one call.
                        renewed = self._service.call(lambda b: b.renew(call.caller, lease.id))
                        return self._granted(call.caller, renewed, read)
                    return self._queued(call.caller, request, read)

            hold = Hold(read.prefer_wait_s, lambda: not request.waiting, finish)
            return Reply(reply.status, reply.body, reply.headers, reply.content_type, hold)
        return reply

    def _granted(self, caller: Caller, lease: Lease, read: wire.AcquireCall) -> Reply:
        view = self._lease_body(caller, lease)
        body = {**view, "lease": view}
        if read.warnings:
            body["warnings"] = list(read.warnings)
        headers = {"Preference-Applied": "respond-async"} if read.queue else {}
        return Reply(200, body, headers)

    def _queued(self, caller: Caller, request: Request, read: wire.AcquireCall) -> Reply:
        ticket = self.views.ticket(caller, request)
        if read.warnings:
            ticket["metadata"]["warnings"] = list(read.warnings)
        headers = {
            "Location": f"{BASE}/requests/{request.id}",
            "Retry-After": str(POLL_AGAIN_S),
            "Preference-Applied": "respond-async",
        }
        return Reply(202, ticket, headers)

    def _check_callback(
        self, caller: Caller, holder: str | None, passthrough: Mapping[str, Any]
    ) -> None:
        callback = passthrough.get("callback")
        if callback is None:
            return
        tenant = self._service.policy.tenant(self._service.policy.identify(caller, holder))
        if (urlsplit(callback["url"]).hostname or "") not in tenant.callback_hosts:
            raise BrokerRefusal(
                "callback_refused",
                f"The callback's host is not on the list of tenant {tenant.name}.",
                param="callback.url",
            )

    def _get_lease(self, call: Call, lease_id: str) -> Reply:
        lease = self._service.broker.get_lease(lease_id)
        return Reply(200, self._lease_body(call.caller, lease))

    def _renew(self, call: Call, lease_id: str) -> Reply:
        body = self._body(call)
        read = wire.read_renew(body, local=self._local(call))

        def work() -> str:
            self._service.call(
                lambda broker: broker.renew(
                    call.caller,
                    lease_id,
                    priority=read.priority,
                    checkpoint=read.checkpoint,
                    checkpoint_seq=read.checkpoint_seq,
                    no_preempt_for_s=read.no_preempt_for_s,
                    expected_remaining_s=read.expected_remaining_s,
                    release_devices=read.release_devices,
                    pids=read.pids,
                )
            )
            return lease_id

        _, repeat = self._once(call, body, work)
        if repeat:  # what it changed stays changed; the call still says that the holder is alive
            self._service.call(lambda broker: broker.renew(call.caller, lease_id))
        return Reply(200, self._lease_body(call.caller, self._service.broker.get_lease(lease_id)))

    def _touch(self, call: Call, lease_id: str) -> Reply:
        lease = self._service.call(lambda broker: broker.renew(call.caller, lease_id))
        return Reply(200, self._lease_body(call.caller, lease))

    def _release(self, call: Call, lease_id: str) -> Reply:
        text = call.query.get("requeue")
        if text is not None and text.lower() not in ("true", "false"):
            raise wire.wrong("requeue", "must be true or false")
        requeue = None if text is None else text.lower() == "true"

        def work() -> str:
            release = lambda b: b.release(call.caller, lease_id, requeue=requeue)  # noqa: E731
            return str(self._service.call(release).id)

        self._once(call, text, work)
        lease = self._service.broker.get_lease(lease_id)
        body = {
            "released": self._lease_body(call.caller, lease),
            "successor_request": lease.successor_request,
            # The vt.1 reply's lists. What the end of the lease unloads is told by the hook.
            **{"unloaded": [], "kept": [], "instances_ended": []},
            **self._release_extras(lease),
        }
        return Reply(200, body)

    # -- tickets -------------------------------------------------------------------------------

    def _ticket(self, call: Call, request: Request) -> Reply:
        headers = {"Retry-After": str(POLL_AGAIN_S)} if request.waiting else {}
        return Reply(200, self.views.ticket(call.caller, request), headers)

    def _list_requests(self, call: Call) -> Reply:
        rows = [self.views.ticket(call.caller, r) for r in self._service.broker.queue()]
        return Reply(200, {"requests": rows, "count": len(rows)})

    def _get_request(self, call: Call, request_id: str) -> Reply:
        text = call.query.get("wait", "0")
        try:
            seconds = float(text)
            if not 0 <= seconds <= MAX_POLL_S:
                raise ValueError
        except ValueError:
            raise wire.wrong("wait", f"must be 0 to {MAX_POLL_S:g} seconds") from None
        broker = self._service.broker
        request = broker.get_request(request_id)
        own = self.views.owns(call.caller, request.actor)
        broker.get_request(request_id, asked=own)
        reply = self._ticket(call, request)
        if not seconds or not request.waiting:
            return reply

        def picture() -> Any:
            place = [r.id for r in broker.queue()].index(request.id) if request.waiting else None
            blocked = [(b.get("code"), b.get("devices")) for b in request.blocked_by]
            return request.phase, request.priority, place, blocked

        before = picture()

        def finish() -> Reply:
            with self._service.locked():
                broker.get_request(request_id, asked=own)
                return self._ticket(call, request)

        return Reply(
            reply.status,
            reply.body,
            reply.headers,
            reply.content_type,
            Hold(seconds, lambda: picture() != before, finish),
        )

    def _patch_request(self, call: Call, request_id: str) -> Reply:
        body = self._body(call)
        priority = wire.priority_of(body)
        extra = sorted(set(body) - {"priority"})
        if extra or priority is None:
            raise wire.wrong(extra[0] if extra else "priority", "only priority can be changed")

        def work() -> str:
            self._service.call(lambda b: b.patch_request(call.caller, request_id, priority))
            return request_id

        self._once(call, body, work)
        return self._ticket(call, self._service.broker.get_request(request_id))

    def _cancel_request(self, call: Call, request_id: str) -> Reply:
        return self._ticket(
            call, self._service.call(lambda broker: broker.cancel(call.caller, request_id))
        )

    # -- the picture -----------------------------------------------------------------------------

    def _whoami(self, call: Call) -> Reply:
        key_id = call.caller.key_id
        info = self._keys.key_info(key_id) if self._keys is not None and key_id else None
        return Reply(200, self.views.whoami(call.caller, info, version=self._version))

    def _state(self, call: Call) -> Reply:
        state = self.views.state(call.caller)
        tag = etag(state)
        seen = [t.strip() for t in call.headers.get("if-none-match", "").split(",")]
        if tag in seen:
            return Reply(304, None, {"ETag": tag})
        return Reply(200, state, {"ETag": tag})

    def _plan(self, call: Call) -> Reply:
        return Reply(200, self.views.plan(call.caller))

    def _put_presence(self, call: Call) -> Reply:
        body = self._body(call)
        extra = sorted(set(body) - {"present", "ttl_s"})
        if extra:
            raise wire.wrong(extra[0], "is not part of a presence report")
        if "present" not in body:
            raise wire.wrong("present", "is needed")
        present = wire.flag(body, "present")
        ttl_s = wire.number(body, "ttl_s", low=10, high=300) or 90.0
        tenant = self._service.call(lambda b: b.presence(call.caller, present, ttl_s))
        expires = ttl_s if present else 0.0
        return Reply(200, {"tenant": tenant, "present": present, "expires_in_s": expires})

    def open_stream(self, caller: Caller, last_event_id: str | None) -> Stream:
        """One event stream. Close it. Raises :class:`BrokerRefusal` (``stream_limit``)."""
        with self._service.locked():
            if sum(self._streams.values()) >= self._service.policy.limits.event_streams:
                raise BrokerRefusal(
                    "stream_limit", "Too many event streams are open.", retry_after_s=30.0
                )
            self._streams[caller.actor] = self._streams.get(caller.actor, 0) + 1
            return Stream(self, self._service, caller, last_event_id)

    def _stream_closed(self, caller: Caller) -> None:
        self._streams[caller.actor] -= 1
        if not self._streams[caller.actor]:
            del self._streams[caller.actor]

    # -- the owner's side ------------------------------------------------------------------------

    def _list_tenants(self, call: Call) -> Reply:
        rows = [tenant.document() for tenant in self._service.policy.tenants.values()]
        if not call.caller.is_admin:
            for row in rows:
                row.pop("callback_hosts", None)
                row.pop("labels", None)
        return Reply(200, {"tenants": rows, "count": len(rows)})

    def _patch_tenant(self, call: Call, name: str) -> Reply:
        body = self._body(call)
        tenant = self._service.change_policy(
            call.caller, f"tenants/{name}", lambda policy: policy.patch_tenant(name, body)
        )
        return Reply(200, tenant.document())

    def _get_policy(self, call: Call) -> Reply:
        return Reply(200, self._service.policy.document())

    def _put_policy(self, call: Call) -> Reply:
        body = self._body(call)
        self._service.change_policy(call.caller, "policy", lambda policy: policy.replace(body))
        return Reply(200, self._service.policy.document())

    def _need_key(self, key_id: str) -> None:
        if self._keys is not None and self._keys.key_info(key_id) is None:
            raise BrokerRefusal("key_not_found", f"There is no key {key_id}.")

    def _get_key_policy(self, call: Call, key_id: str) -> Reply:
        self._need_key(key_id)
        policy = self._service.policy
        row = policy.key_document(key_id)
        if row is None:
            as_key = Caller(f"key:{key_id}", "read")
            names = policy.tenants_of(as_key)
            row = {"key_id": key_id, "tenants": names, "default_tenant": policy.identify(as_key)}
        return Reply(200, row)

    def _put_key_policy(self, call: Call, key_id: str) -> Reply:
        self._need_key(key_id)
        body = self._body(call)
        if body.get("key_id") not in (None, key_id):
            raise wire.wrong("key_id", "differs from the one in the path")
        self._service.change_policy(
            call.caller, f"keys/{key_id}", lambda policy: policy.set_key(key_id, body)
        )
        return Reply(200, self._service.policy.key_document(key_id))

    def _list_overrides(self, call: Call) -> Reply:
        found = self._service.broker.overrides.values()
        rows = [self.views.override(call.caller, o) for o in found]
        return Reply(200, {"overrides": rows, "count": len(rows)})

    def _create_override(self, call: Call) -> Reply:
        body = self._body(call)
        fields = _override_fields(body)

        def work() -> str:
            made = self._service.keep(
                lambda broker: broker.add_override(call.caller, body["kind"], **fields)
            )
            self._service.tick()  # with preempt, the notices go out now
            return str(made.id)

        made_id, _ = self._once(call, body, work)
        override = self._service.broker.overrides.get(made_id)
        if override is None:
            raise _ended("override_id", made_id, None)
        headers = {"Location": f"{BASE}/overrides/{made_id}"}
        return Reply(201, self.views.override(call.caller, override), headers)

    def _patch_override(self, call: Call, override_id: str) -> Reply:
        body = self._body(call)
        extra = sorted(set(body) - {"until", "for_s", "devices", "preempt"})
        if extra or not body:
            raise wire.wrong(extra[0] if extra else "until", "only the end, devices and preempt")
        changes: dict[str, Any] = {"for_s": wire.number(body, "for_s", low=0.001)}
        if "until" in body:
            changes["until_wall"] = wire.number(body, "until")
        if "devices" in body:
            changes["devices"] = wire.cards(body["devices"], "devices")
        if "preempt" in body:
            changes["preempt"] = wire.flag(body, "preempt")

        def work() -> str:
            self._service.keep(lambda b: b.patch_override(call.caller, override_id, **changes))
            self._service.tick()
            return override_id

        self._once(call, body, work)
        override = self._service.broker.overrides.get(override_id)
        if override is None:
            raise _ended("override_id", override_id, None)
        return Reply(200, self.views.override(call.caller, override))

    def _delete_override(self, call: Call, override_id: str) -> Reply:
        def work(broker: Any) -> Any:
            gone = broker.clear_override(call.caller, override_id)
            broker.tick()
            return gone

        return Reply(200, self.views.override(call.caller, self._service.keep(work)))

    def _preempt(self, call: Call) -> Reply:
        body = self._body(call)
        extra = sorted(set(body) - {"lease_id", "force_uncuttable"})
        if extra or not isinstance(body.get("lease_id"), str):
            raise wire.wrong(extra[0] if extra else "lease_id", "send the lease_id to preempt")
        force = wire.flag(body, "force_uncuttable")
        lease_id = body["lease_id"]

        def work() -> str:
            self._service.call(
                lambda b: b.preempt_by_hand(call.caller, lease_id, force_uncuttable=force)
            )
            return str(lease_id)

        self._once(call, body, work)
        lease = self._service.broker.get_lease(lease_id)
        return Reply(202, self._lease_body(call.caller, lease))

    # -- why ---------------------------------------------------------------------------------

    def _get_decisions(self, call: Call) -> Reply:
        """The last decisions, newest first. Below ``admin``: those about the caller's tenants."""
        limit = _limit_of(call)
        before = call.query.get("before")
        if before is not None and not (before.isascii() and before.isdigit()):
            raise wire.wrong("before", "must be the id of a decision")
        rows = self._service.decision_lines(limit, before=int(before) if before else None)
        following = rows[-1]["id"] if len(rows) == limit else None
        if not call.caller.is_admin:
            mine = set(self._service.policy.tenants_of(call.caller))
            if self._service.policy.key(call.caller.key_id) is None:
                mine = {self._service.policy.identify(call.caller)}
            rows = [seen for row in rows if (seen := _own_decision(row, mine)) is not None]
        return Reply(
            200,
            {
                "mode": self._mode,
                "held_back": self._held_back(),
                "saved": self._service.saved,
                "counters": self._service.counters.document(),
                "decisions": rows,
                "count": len(rows),
                "next_before": following,
            },
        )

    def _get_rehearsal(self, call: Call) -> Reply:
        """What a broker that decides would do right now. Nothing is done."""
        if self._rehearse is None:
            raise BrokerRefusal("request_not_found", "This server has no rehearsal.")
        return Reply(200, dict(self._rehearse()))

    def _get_audit(self, call: Call) -> Reply:
        limit = _limit_of(call)
        cursor = call.query.get("cursor")
        if cursor is not None and not (cursor.isascii() and cursor.isdigit()):
            raise wire.wrong("cursor", "must be the next_cursor of the page before")
        try:
            since = float(call.query["since"]) if "since" in call.query else None
        except ValueError:
            raise wire.wrong("since", "must be Unix seconds") from None
        caller, policy = call.caller, self._service.policy
        tenants = None
        if not caller.is_admin:
            row = policy.key(caller.key_id)
            tenants = list(row.tenants) if row is not None else []
        rows, following = self._service.audit_lines(
            limit, since=since, cursor=int(cursor) if cursor else None, tenants=tenants
        )
        if not caller.is_admin:
            for line in rows:
                line.pop("actor", None)
        return Reply(200, {"entries": rows, "count": len(rows), "next_cursor": following})


class Stream:
    """``take()`` gives the frames that are due; call it whenever ``service.changed`` fires.

    Send a comment line (``: keep\\n\\n``) every 15 s without frames.
    """

    def __init__(
        self, api: BrokerApi, service: BrokerService, caller: Caller, last_event_id: str | None
    ) -> None:
        self._api = api
        self._service = service
        self._caller = caller
        text = (last_event_id or "").strip()
        self._last = int(text) if text.isascii() and text.isdigit() else service.events.last_id
        self._opening = True
        self._asked_at = float("-inf")
        self._open = True

    def take(self) -> list[str]:
        with self._service.locked():
            out = []
            if self._opening:
                self._opening = False
                out.append(": connected\n\n")
            events, gap = self._service.events.after(self._last)
            if gap:
                wall = self._service.clock.wall()
                out.append(sse_frame(self._service.events.sync_required(wall)))
                events = []  # the resources say it all, and older than these
                self._last = self._service.events.last_id
            for event_id, tenant, event in events:
                own = self._caller.is_admin or tenant in (
                    None,
                    self._service.policy.identify(self._caller),
                )
                called = partial(self._api.views.tenant_name, self._caller, mine=False)
                out.append(sse_frame(visible(event, own=own, tenant_name=called)))
                self._note_delivery(event)
                self._last = event_id
            self._keep_tickets()
            return out

    def _note_delivery(self, event: dict[str, Any]) -> None:
        """A notice its own holder reads here has arrived: the grace runs from now."""
        if not event["type"].endswith("lease.preempt_notice"):
            return
        lease = self._service.broker.leases.get(event["data"].get("lease_id", ""))
        if lease is not None and self._api.views.owns(self._caller, lease.actor):
            self._service.broker.mark_delivered(lease.id)

    def _keep_tickets(self) -> None:
        """A ticket lives while its owner listens."""
        now = self._service.clock.now()
        if now - self._asked_at < KEEPALIVE_BY_STREAM_S:
            return
        self._asked_at = now
        for request in list(self._service.broker.requests.values()):
            if request.waiting and self._api.views.owns(self._caller, request.actor):
                self._service.broker.get_request(request.id, asked=True)

    def close(self) -> None:
        with self._service.locked():
            if self._open:
                self._open = False
                self._api._stream_closed(self._caller)


def _limit_of(call: Call) -> int:
    text = call.query.get("limit", "100")
    if not text.isascii() or not text.isdigit() or not 1 <= int(text) <= 1000:
        raise wire.wrong("limit", "must be 1 to 1000")
    return int(text)


def _own_decision(row: dict[str, Any], mine: set[str]) -> dict[str, Any] | None:
    """What it says about these tenants; ``None``: nothing. Others are "other" in it."""
    hit = [d for d in row.get("displaced", ()) if d.get("tenant") in mine]
    if row.get("tenant") not in mine and not hit:
        return None
    out = dict(row)
    if out.get("tenant") not in mine:
        out["tenant"] = "other"
        out.pop("request_id", None)
        out.pop("lease_id", None)
    if "displaced" in out:
        hidden = {"tenant": "other", "lease_id": None}
        out["displaced"] = [
            d if d in hit else {k: v for k, v in {**d, **hidden}.items() if v is not None}
            for d in out["displaced"]
        ]
    return out


def _override_fields(body: Mapping[str, Any]) -> dict[str, Any]:
    """The arguments of :meth:`Broker.add_override`; what belongs together is the core's check."""
    known = {
        *("kind", "devices", "tenant", "target", "priority", "preempt", "from", "until"),
        *("for_s", "client_ref", "starts_in_s", "count", "class_keys", "min_free_gib"),
        "host_memory_gib",
    }
    extra = sorted(set(body) - known)
    if extra:
        raise wire.wrong(extra[0], "is not part of an override")
    kind = body.get("kind")
    if kind not in ("reserve_devices", "priority", "outrank_all", "pause_tenant"):
        raise wire.wrong("kind", "is not a known kind of override")
    if kind == "reserve_devices" and "tenant" not in body:
        raise wire.wrong("tenant", "says who the cards are for: a tenant, 'owner', or null")
    tenant, target, ref = body.get("tenant"), body.get("target"), body.get("client_ref")
    if tenant is not None and tenant != "owner":
        read_name(tenant, "tenant")
    paused: tuple[str, ...] = ()
    if target is not None:
        ok = isinstance(target, dict) and len(target) == 1
        if not ok or not set(target) <= {"tenant", "tenants", "request_id", "lease_id"}:
            raise wire.wrong("target", "names one tenant, tenants, request_id or lease_id")
        if "tenants" in target:
            names = wire.texts(target, "tenants")
            paused = tuple(dict.fromkeys(read_name(n, "target.tenants") for n in names))
        elif not isinstance(next(iter(target.values())), str):
            raise wire.wrong("target", "must be a text")
        elif kind == "pause_tenant" and "tenant" in target:
            paused = (read_name(target["tenant"], "target.tenant"),)
        if "tenants" in target and (kind != "pause_tenant" or not paused):
            raise wire.wrong("target.tenants", "is a list of tenants to pause")
    if kind == "pause_tenant" and not paused:
        raise wire.wrong("target", "says which tenants to pause")
    if body.get("until") is not None and body.get("for_s") is not None:
        raise wire.wrong("for_s", "cannot stand beside until")
    if ref is not None and not (isinstance(ref, str) and _REF.fullmatch(ref)):
        raise wire.wrong("client_ref", "must be an opaque id of at most 40 characters")
    if body.get("count") is None:
        for name in ("class_keys", "min_free_gib"):
            if body.get(name) is not None:
                raise wire.wrong(name, "goes with count; devices names the cards")
    return {
        "devices": wire.cards(body.get("devices"), "devices"),
        "tenant": tenant,
        "target": None if paused else target,
        "target_tenants": paused,
        "for_s": wire.number(body, "for_s", low=0.001, high=MAX_FOR_S),
        "priority": wire.priority_of(body),
        "preempt": wire.flag(body, "preempt"),
        "from_wall": wire.number(body, "from"),
        "until_wall": wire.number(body, "until"),
        "client_ref": ref,
        "starts_in_s": wire.number(body, "starts_in_s", high=MAX_FOR_S),
        "count": None if body.get("count") is None else wire.count_of(body["count"], "count"),
        "class_keys": wire.texts(body, "class_keys"),
        "min_free_gib": wire.number(body, "min_free_gib") or 0.0,
        "host_memory_gib": wire.number(body, "host_memory_gib"),
    }


def _ended(what: str, item_id: str, item: Lease | Request | None) -> BrokerRefusal:
    """The answer to a repeated call whose lease, ticket or override has ended since."""
    return BrokerRefusal(
        "idempotency_ended",
        "This call was carried out before, and what it made has ended since.",
        phase=item.phase if item is not None else None,
        successor_request=item.successor_request if item is not None else None,
        lease_id=item_id if what == "lease_id" else None,
        request_id=item_id if what == "request_id" else None,
        override_id=item_id if what == "override_id" else None,
    )


def read_name(value: Any, param: str) -> str:
    try:
        return read_tenant({"name": value}, param).name
    except ValueError:
        raise wire.wrong(param, "must be a tenant name") from None


def _routes() -> list[tuple[str, re.Pattern[str], str, str]]:
    one = "([^/]+)"
    rows = [
        ("POST", LEASES, "inference", "_acquire"),
        ("GET", f"{LEASES}/{one}", "read", "_get_lease"),
        ("PATCH", f"{LEASES}/{one}", "inference", "_renew"),
        ("DELETE", f"{LEASES}/{one}", "inference", "_release"),
        ("POST", f"{LEASES}/{one}/touch", "inference", "_touch"),
        ("GET", f"{BASE}/whoami", "read", "_whoami"),
        ("GET", f"{BASE}/state", "read", "_state"),
        ("GET", f"{BASE}/plan", "read", "_plan"),
        ("GET", f"{BASE}/requests", "read", "_list_requests"),
        ("GET", f"{BASE}/requests/{one}", "read", "_get_request"),
        ("PATCH", f"{BASE}/requests/{one}", "inference", "_patch_request"),
        ("DELETE", f"{BASE}/requests/{one}", "inference", "_cancel_request"),
        ("PUT", f"{BASE}/presence", "inference", "_put_presence"),
        ("GET", f"{BASE}/tenants", "read", "_list_tenants"),
        ("PATCH", f"{BASE}/tenants/{one}", "admin", "_patch_tenant"),
        ("GET", f"{BASE}/policy", "admin", "_get_policy"),
        ("PUT", f"{BASE}/policy", "admin", "_put_policy"),
        ("GET", f"{BASE}/keys/{one}/policy", "admin", "_get_key_policy"),
        ("PUT", f"{BASE}/keys/{one}/policy", "admin", "_put_key_policy"),
        ("GET", f"{BASE}/overrides", "read", "_list_overrides"),
        ("POST", f"{BASE}/overrides", "inference", "_create_override"),
        ("PATCH", f"{BASE}/overrides/{one}", "inference", "_patch_override"),
        ("DELETE", f"{BASE}/overrides/{one}", "inference", "_delete_override"),
        ("POST", f"{BASE}/preemptions", "admin", "_preempt"),
        ("GET", f"{BASE}/audit", "inference", "_get_audit"),
        ("GET", f"{BASE}/decisions", "read", "_get_decisions"),
        ("GET", f"{BASE}/rehearsal", "admin", "_get_rehearsal"),
    ]
    return [(verb, re.compile(path), scope, name) for verb, path, scope, name in rows]


#: Every endpoint but the event stream, which is :meth:`BrokerApi.open_stream`.
_ROUTES = _routes()


def as_json(body: Any) -> bytes:
    return json.dumps(body, separators=(",", ":")).encode()
