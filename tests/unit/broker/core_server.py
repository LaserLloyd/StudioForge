# SPDX-License-Identifier: MIT-0
"""The real broker core behind a small HTTP server, for tests only.

Standard library, loopback, no cards: a pretend machine whose readings show exactly what the
broker was told is there. It plays the part the live server will have: it authenticates, keeps a
lease book, answers ``vt.1`` callers from it and hands everything else to :class:`BrokerApi`.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from studioforge.broker import errors, wire
from studioforge.broker.api import BASE, LEASES, PROBLEM, BrokerApi, Call, Reply, opted_in
from studioforge.broker.model import (
    AuditNote,
    BrokerRefusal,
    Caller,
    Card,
    Clock,
    Effect,
    EndLease,
    GrantLease,
    Lease,
    Reading,
    ShrinkLease,
)
from studioforge.broker.policy import PolicyBook
from studioforge.broker.service import BrokerService
from studioforge.broker.store import BrokerStore
from studioforge.core.leases import LEASE_DEPRECATED_FIELDS, lease_view
from studioforge.types import GpuLease

CARDS = (
    (0, "sm_120-32g", 32.0),
    (1, "sm_120-32g", 32.0),
    (2, "sm_86-24g", 24.0),
    (3, "sm_86-24g", 24.0),
)

VT1_EXTRAS = {
    "evicted": [],
    "adopted": [],
    "deprecated_fields": list(LEASE_DEPRECATED_FIELDS),
}


@dataclass
class World:
    """The hands of the broker on a machine that does what it is told, at once."""

    book: dict[str, GrantLease] = field(default_factory=dict)
    done: list[Effect] = field(default_factory=list)
    lines: list[AuditNote] = field(default_factory=list)
    refuse_grants: bool = False

    def grant(self, effect: GrantLease) -> None:
        if self.refuse_grants:
            raise RuntimeError("the lease book said no")
        held = {d for other in self.book.values() for d in other.devices}
        assert not held & set(effect.devices), "a card was given out twice"
        self.book[effect.lease_id] = effect

    def act(self, effect: Effect) -> None:
        self.done.append(effect)
        if isinstance(effect, EndLease):
            self.book.pop(effect.lease_id, None)
        elif isinstance(effect, ShrinkLease):
            self.book[effect.lease_id] = replace(self.book[effect.lease_id], devices=effect.devices)

    def audit(self, note: AuditNote) -> None:
        self.lines.append(note)

    def published(self, event: dict[str, Any], tenant: str | None) -> None:
        pass

    def decided(self, decision: Any) -> None:
        pass

    def settled(self, broker: Any) -> None:
        pass

    def reading(self) -> Reading:
        cards = tuple(Card(i, key, total, total) for i, key, total in CARDS)
        return Reading(cards, commit_limit_gib=192.0, commit_free_gib=128.0)


class Keys:
    def __init__(self, keys: Mapping[str, tuple[str, str]]) -> None:
        self.by_token = dict(keys)

    def key_info(self, key_id: str) -> Mapping[str, Any] | None:
        for found, scope in self.by_token.values():
            if found == key_id:
                return {"name": key_id, "scope": scope, "active": True}
        return None


class CoreServer:
    """``keys``: ``{token: (key id, scope)}``. ``speed`` makes the broker's clock run faster."""

    def __init__(
        self,
        keys: Mapping[str, tuple[str, str]],
        *,
        port: int = 0,
        speed: float = 1.0,
        store: BrokerStore | None = None,
    ) -> None:
        self.world = World()
        self.keys = Keys(keys)
        self.speed = speed
        start_wall, start = time.time(), time.monotonic()

        def mono() -> float:
            return start + (time.monotonic() - start) * speed

        def clock(at: float) -> Clock:
            return Clock(mono, lambda: start_wall + mono() - start, start=at)

        if store is None:
            store = BrokerStore(sqlite3.connect(":memory:", check_same_thread=False))
            store.create()
        self.service = BrokerService(PolicyBook(), clock, self.world, store)
        self.api = BrokerApi(self.service, keys=self.keys, lease_base=self.base)
        #: Every model somebody had loaded, to show what was NOT loaded.
        self.loaded: list[str] = []
        #: The vt.1 ``reason`` of a lease; the lease book keeps it, the broker never sees it.
        self.reasons: dict[str, str] = {}
        self._stop = threading.Event()
        self.failures: list[str] = []
        handler = type("Handler", (_Handler,), {"rig": self})
        self._http = ThreadingHTTPServer(("127.0.0.1", port), handler)
        self._http.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._http.server_address[1]}"

    def __enter__(self) -> CoreServer:
        self.round()
        for target in (self._http.serve_forever, self._rounds):
            threading.Thread(target=target, daemon=True).start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._http.shutdown()
        self._http.server_close()

    def round(self) -> None:
        with self.service.changed:
            self.service.tick(self.world.reading())

    def _rounds(self) -> None:
        while not self._stop.wait(max(0.01, 1.0 / self.speed)):
            self.round()

    def base(self, lease: Lease) -> Mapping[str, Any]:
        """The ``vt.1`` record, from the server's own view function."""
        clock = self.service.clock
        return lease_view(
            GpuLease(
                id=lease.id,
                devices=list(lease.devices),
                holder=lease.spec.holder or lease.tenant,
                created_at=clock.to_wall(lease.created_at),
                last_activity_at=clock.to_wall(lease.renewed_at),
                idle_ttl_s=lease.spec.ttl_s,
                priority=lease.priority,
                model_ids=list(lease.spec.model_ids),
                reason=self.reasons.get(lease.id, ""),
            ),
            now=clock.wall(),
        )

    # -- what the server's own routes do -----------------------------------------------------

    def vt1_acquire(self, call: Call) -> Reply:
        limits = self.service.policy.limits
        read = wire.read_acquire(call.body or {}, None, limits, local=True)
        broker = self.service.broker
        lease_id, _ = self.service.once(
            call.caller,
            "POST /api/leases",
            call.headers.get("idempotency-key"),
            call.body,
            lambda: self.service.submit(call.caller, read.spec, queue=False).id,
        )
        self.reasons[lease_id] = str((call.body or {}).get("reason") or "")
        lease = broker.leases[lease_id]
        if not lease.standing:
            raise BrokerRefusal("idempotency_ended", "It ended.", lease_id=lease_id)
        view = self.api.views.lease(call.caller, lease, self.base(lease))
        return Reply(200, {**view, "lease": view, **VT1_EXTRAS})

    def answer(self, call: Call) -> Reply:
        if call.path == "/api/capabilities":
            features = ["lease_vacate", "broker_v1", "lease_queue", "lease_preempt"]
            return Reply(200, {"implemented": {"features": features}})
        load = call.path.startswith("/api/models/") and call.path.endswith("/load")
        if load or call.path == "/v1/chat/completions":
            named = call.headers.get("x-sf-lease")
            refused = self.api.check_call(call.caller, lease_id=named, loads=load)
            if refused is not None:
                return refused
            model = call.path.split("/")[3] if load else str((call.body or {}).get("model"))
            self.loaded.append(model)
            return Reply(200, {"model": model, "choices": []})
        if call.path == LEASES and call.method == "GET":
            standing = [x for x in self.service.broker.leases.values() if x.standing]
            admin = Caller("local", "admin")
            rows = [
                self.api.list_row(
                    call.caller, call.headers, x.id, self.api.views.lease(admin, x, self.base(x))
                )
                for x in standing
            ]
            return Reply(200, {"leases": rows, "count": len(rows)})
        if call.path == LEASES and not opted_in(call.body, call.headers.get("prefer")):
            try:
                if any(name in call.query for name in ("key", "token", "api_key")):
                    return self.api.handle(call)
                return self.vt1_acquire(call)
            except BrokerRefusal as refusal:
                standing = self.service.broker.leases
                ids = refusal.details.get("leases") or []
                refusal.details["leases"] = [self.base(standing[i]) for i in ids if i in standing]
                wait = errors.retry_after(refusal)
                headers = {} if wait is None else {"Retry-After": str(wait)}
                if PROBLEM in call.headers.get("accept", ""):
                    body = errors.problem(refusal)
                    return Reply(errors.status_of(refusal), body, headers, PROBLEM)
                return Reply(errors.status_of(refusal), errors.envelope(refusal), headers)
        return self.api.handle(call)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    rig: CoreServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def _caller(self) -> Caller | BrokerRefusal:
        token = (self.headers.get("Authorization") or "").removeprefix("Bearer ").strip()
        if not token:
            return BrokerRefusal("missing_api_key", "This server needs a key.")
        found = self.rig.keys.by_token.get(token)
        if found is None:
            return BrokerRefusal("invalid_api_key", "This key is unknown, revoked or expired.")
        return Caller(f"key:{found[0]}", found[1], self.headers.get("X-SF-Client"))  # type: ignore[arg-type]

    def _go(self) -> None:
        try:
            self._answer()
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except Exception as exc:
            self.rig.failures.append(f"{self.command} {self.path}: {exc!r}")
            raise

    def _answer(self) -> None:
        parts = urlsplit(self.path)
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw) if raw else None
        except ValueError:
            body = None
        headers = {k.lower(): v for k, v in self.headers.items()}
        caller = self._caller()
        if isinstance(caller, BrokerRefusal):
            if parts.path == "/api/capabilities":
                caller = Caller("local", "read")
            else:
                kind = errors.problem(caller), PROBLEM
                if not parts.path.startswith(BASE):
                    kind = errors.envelope(caller), "application/json"
                self._send(Reply(401, kind[0], {}, kind[1]))
                return
        query = dict(parse_qsl(parts.query, keep_blank_values=True))
        call = Call(self.command, parts.path, caller, query, headers, body)
        if parts.path == f"{BASE}/events" and not query:
            self._stream(call)
            return
        reply = self.rig.answer(call)
        if call.method != "GET":
            self.rig.round()  # what was carried out is measured at once, not at the next tick
        if reply.hold is not None:
            hold, changed = reply.hold, self.rig.service.changed
            with changed:
                changed.wait_for(hold.done, hold.seconds / self.rig.speed)
            reply = hold.finish()
        self._send(reply)

    do_GET = do_POST = do_PATCH = do_PUT = do_DELETE = _go

    def _send(self, reply: Reply) -> None:
        data = b"" if reply.body is None else json.dumps(reply.body).encode()
        self.send_response(reply.status)
        for name, value in reply.headers.items():
            self.send_header(name, value)
        self.send_header("Content-Type", reply.content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _stream(self, call: Call) -> None:
        service = self.rig.service
        stream = self.rig.api.open_stream(call.caller, call.headers.get("last-event-id"))
        self.close_connection = True
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            while not self.rig._stop.is_set():
                for frame in stream.take() or [": keep\n\n"]:
                    self.wfile.write(frame.encode())
                self.wfile.flush()
                with service.changed:
                    service.changed.wait(0.1)  # write often: that is how a gone client is noticed
        finally:
            stream.close()
