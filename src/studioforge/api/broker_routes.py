# SPDX-License-Identifier: MIT-0
"""``/api/broker/v1``: the broker's own routes (docs/BROKER.md), mounted when it is switched on.

A thin shell around :class:`~studioforge.broker.api.BrokerApi`, which knows every endpoint, checks
scopes beyond ``read``/``inference`` and words every refusal.

The broker's calls run in a small pool of their own (:func:`_off_loop`): however many there are and
however long they wait, no other route of the server runs out of worker threads.
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

import anyio
import anyio.to_thread
from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.routing import APIRoute

from studioforge.api.auth import principal_of
from studioforge.broker.api import (
    BASE,
    CREDENTIAL_NAMES,
    LEASES,
    PROBLEM,
    Call,
    Reply,
    as_json,
    opted_in,
)
from studioforge.broker.classic import Judgement
from studioforge.broker.errors import envelope, problem, retry_after, status_of
from studioforge.broker.model import BrokerRefusal, Caller
from studioforge.broker.wire import read_prefer
from studioforge.core.attribution import client_label
from studioforge.core.broker_gate import CURRENT_CALL, CallNote
from studioforge.core.leases import LEASE_DEPRECATED_FIELDS
from studioforge.errors import LeaseConflictError, StudioForgeError

router = APIRouter()
_TAILNET = ipaddress.ip_network("100.64.0.0/10")
_MAX_BODY = 16 * 1024
_MAX_POLICY = 256 * 1024  # an admin's; everything else is small, and some of it is kept
_COMMENT_EVERY_S = 15.0
_POLL_EVERY_S = 0.25
_THREADS = 4
_pool = anyio.CapacityLimiter(_THREADS)


async def _off_loop[T](work: Callable[..., T], *args: Any) -> T:
    return await anyio.to_thread.run_sync(work, *args, limiter=_pool)


def network_of(request: Request) -> str:
    """How the caller got here: ``loopback``, ``tailnet``, ``lan-tls`` or ``lan``."""
    host = request.client.host if request.client else ""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return "lan"
    address = getattr(address, "ipv4_mapped", None) or address
    if address.is_loopback:
        return "loopback"
    if address.version == 4 and address in _TAILNET:
        return "tailnet"
    return "lan-tls" if request.url.scheme == "https" else "lan"


def broker_caller(request: Request) -> Caller:
    """The authenticated caller in the broker's words."""
    found = principal_of(request)
    label = client_label(request.headers.get("x-sf-client"))
    if found is None:
        return Caller("local", "read", label)
    actor = found.actor if found.kind == "key" and found.id else "local"
    if found.kind == "owner":
        actor = "owner"
    return Caller(actor, found.scope, label)  # type: ignore[arg-type]


def _send(reply: Reply) -> Response:
    content = b"" if reply.body is None else as_json(reply.body)
    return Response(content, reply.status, reply.headers, reply.content_type)


def _stopped() -> Response:
    refusal = BrokerRefusal("broker_not_ready", "The broker has stopped; see the log.")
    return _send(Reply(503, problem(refusal), {"Retry-After": "60"}, PROBLEM))


async def _body(request: Request, most: int = _MAX_BODY) -> Any:
    raw = await request.body()
    if not raw:
        return None
    if len(raw) > most:
        raise BrokerRefusal("invalid_request_error", "The body is too large.")
    try:
        return json.loads(raw)
    except (ValueError, RecursionError):
        raise BrokerRefusal("invalid_request_error", "The body is not JSON.") from None


def _call_of(request: Request, body: Any) -> Call:
    return Call(
        request.method,
        request.url.path,
        broker_caller(request),
        dict(request.query_params),
        {name.lower(): value for name, value in request.headers.items()},
        body,
        network_of(request),
    )


async def _answer(runtime: Any, call: Call) -> Response:
    """Ask the broker; when the caller wanted to wait, wait off its lock and off its threads."""
    reply: Reply = await _off_loop(runtime.api.handle, call)
    if reply.hold is not None:
        hold, locked = reply.hold, runtime.service.locked
        end = time.monotonic() + hold.seconds

        def done() -> bool:
            with locked():
                return bool(hold.done())

        try:
            while time.monotonic() < end and not await _off_loop(done):  # noqa: ASYNC110 - a poll
                await asyncio.sleep(_POLL_EVERY_S)
            reply = await _off_loop(hold.finish)
        except BrokerRefusal as refusal:
            return _refused(refusal)
    return _send(reply)


class LeaseRoute(APIRoute):
    """The lease routes while a broker decides: its own leases and tickets are its business.

    Everything else, and everything while it does not decide, goes to today's route unread.
    """

    def get_route_handler(self) -> Callable[[Request], Any]:
        today = super().get_route_handler()

        async def handler(request: Request) -> Response:
            runtime = getattr(request.app.state, "broker", None)
            if runtime is None or runtime.mode != "enforce":
                return await today(request)
            answer = await _brokers_own(request, runtime)
            if answer is not None:
                return answer
            reply: Response = await today(request)
            asks = request.headers.get("x-sf-protocol", "").strip().lower()
            if request.method == "GET" and asks == "vt.2":
                return await _without_others(request, runtime, reply)
            return reply

        return handler


@router.get(LEASES + "/{lease_id}", include_in_schema=False)
async def one_lease(lease_id: str, request: Request) -> Response:
    """New with an enforcing broker, for every lease; without one it does not exist."""
    runtime = request.app.state.broker
    if runtime.mode != "enforce":
        return JSONResponse({"detail": "Method Not Allowed"}, 405, {"Allow": "DELETE"})
    return await _answer(runtime, _call_of(request, None))


async def _without_others(request: Request, runtime: Any, reply: Response) -> Response:
    """``GET /api/leases`` for a caller that knows how to read a filtered list."""
    document = json.loads(bytes(reply.body))
    caller = broker_caller(request)
    headers = {"x-sf-protocol": "vt.2"}

    def rows() -> list[Any]:
        with runtime.service.locked():
            runtime.service.look()
            now = {"server_time": round(time.time(), 3)}
            return [
                {**runtime.api.list_row(caller, headers, row["id"], row), **now}
                for row in document["leases"]
            ]

    try:
        document["leases"] = await _off_loop(rows)
    except BrokerRefusal as refusal:
        return _refused(refusal)
    return JSONResponse(document)


async def _brokers_own(request: Request, runtime: Any) -> Response | None:
    """The broker's answer to a call about leases, or ``None``: it is not about the broker."""
    lease_id = request.path_params.get("lease_id")
    try:
        body = await _body(request)
    except BrokerRefusal:
        return None  # today's route says what is wrong with it
    if lease_id is None:
        if request.method != "POST" or not opted_in(body, request.headers.get("prefer")):
            return None
        body = await runtime.prepare(body, admin=broker_caller(request).is_admin)
        await runtime.measured()
        call = _call_of(request, body)
    elif runtime.api.knows(lease_id):
        call = _call_of(request, body)
    else:
        return None
    reply = await _answer(runtime, call)
    if lease_id is not None and request.method != "DELETE" and reply.status_code == 200:
        runtime.renewed(lease_id)
    return reply


class Beside:
    """The broker next to one acquire of an old client: before, and after today's code."""

    def __init__(self, avoid: tuple[int, ...] = (), priority: int | None = None) -> None:
        #: Cards that an automatic placement must leave alone.
        self.avoid = avoid
        #: The class of an acquire that states none; ``None``: as ever.
        self.priority = priority

    def granted(self, lease_id: str) -> None:
        pass

    def refused(self, error: StudioForgeError) -> None:
        pass

    def abandoned(self) -> None:
        """Neither: the client is gone, or something broke."""


class _Watching(Beside):
    def __init__(self, runtime: Any, body: dict[str, Any], caller: Caller) -> None:
        super().__init__()
        self._runtime, self._body, self._caller = runtime, body, caller

    def granted(self, lease_id: str) -> None:
        self._runtime.note_acquire(self._body, self._caller, "granted")

    def refused(self, error: StudioForgeError) -> None:
        wait = (error.details or {}).get("retry_after_s")
        self._runtime.note_acquire(
            self._body, self._caller, error.code or "refused", error.status_code, wait
        )


class _Deciding(Beside):
    def __init__(
        self,
        runtime: Any,
        body: dict[str, Any],
        caller: Caller,
        holder: str,
        judged: Judgement,
    ) -> None:
        super().__init__(judged.avoid, judged.priority)
        self._runtime, self._body, self._caller, self._holder = runtime, body, caller, holder
        #: Under which this call is remembered, when it had an ``Idempotency-Key``.
        self.once: Any = None

    def granted(self, lease_id: str) -> None:
        self._runtime.kick()
        if self.once is not None:
            self._runtime.end_once(self.once, lease_id)

    def refused(self, error: StudioForgeError) -> None:
        if self.once is not None:
            self._runtime.end_once(self.once, None)
        wait = (error.details or {}).get("retry_after_s")
        self._runtime.note_refused(self._body, self._caller, self._holder, error.status_code, wait)

    def abandoned(self) -> None:
        if self.once is not None:
            self._runtime.end_once(self.once, None)


async def acquire_beside(request: Request, runtime: Any, holder: str) -> Response | Beside:
    """For ``POST /api/leases`` of an old client. Raises only the refusals of a deciding broker."""
    try:
        body = await _body(request)
        caller = broker_caller(request)
        if not isinstance(body, dict):
            return Beside()
        if runtime.mode != "enforce":
            if read_prefer(request.headers.get("prefer"))[0] or body.get("queue") is True:
                return _send(await _off_loop(runtime.api.handle, _call_of(request, body)))
            return _Watching(runtime, body, caller)
    except Exception:  # noqa: BLE001 - today's code answers, whatever is wrong beside it
        return Beside()
    once = None
    key = request.headers.get("idempotency-key")
    if key:
        try:
            once, made = await runtime.begin_once(caller, key, body)
        except BrokerRefusal as refusal:
            return _refused(refusal)
        if made is not None:
            return _made_before(runtime, str(made))
    judged = await runtime.judge(body, caller, holder)
    if judged.case is not None:
        if once is not None:
            runtime.end_once(once, None)
        raise _refusal(judged, holder)
    beside = _Deciding(runtime, body, caller, holder, judged)
    beside.once = once
    return beside


def _refused(refusal: BrokerRefusal) -> Response:
    wait = retry_after(refusal)
    headers = {} if wait is None else {"Retry-After": str(wait)}
    return _send(Reply(status_of(refusal), envelope(refusal), headers))


def _made_before(runtime: Any, lease_id: str) -> Response:
    """A repeated acquire: the present state of what the first one made."""
    view = runtime.today_view(lease_id)
    if view is None:
        return _refused(
            BrokerRefusal(
                "idempotency_ended",
                "This call was carried out before, and what it made has ended since.",
                lease_id=lease_id,
            )
        )
    again = {"evicted": [], "adopted": [], "deprecated_fields": list(LEASE_DEPRECATED_FIELDS)}
    return JSONResponse({**view, "lease": view, **again})


def _refusal(judged: Judgement, holder: str) -> LeaseConflictError:
    """The ``409`` an old client knows, with a case of docs/BROKER.md section 2 or 18."""
    wait = max(1, round(judged.retry_after_s))
    if judged.making_room:
        left = judged.deadline_in_s
        return LeaseConflictError(
            f"Host memory is being freed for this lease: work of a lower priority has been asked "
            f"to make room. Re-ask in {wait}s.",
            code="lease_vacating",
            details={
                "code": "host_memory",
                "leases": [],
                "vacate": {
                    "state": "vacating",
                    "leases": [],
                    "requested": [],
                    "requester": holder,
                    "deadline": None if left is None else round(time.time() + left, 3),
                },
                "retry_after_s": wait,
            },
        )
    return LeaseConflictError(
        f"CUDA {list(judged.devices)} is kept for somebody else for now ({judged.case}). "
        f"Re-ask in {wait}s, or lease other cards.",
        param="devices",
        details={"code": judged.case, "leases": [], "retry_after_s": wait},
    )


async def check_inference(request: Request, path: str) -> Response | None:
    """Before an inference or load call: is it made under a lease that was cut? ``None``: go on.

    Called by the auth middleware for every call while a broker decides; costs a look at one flag
    unless somebody was cut.
    """
    runtime = request.app.state.broker
    lease_id = (request.headers.get("x-sf-lease") or "").strip() or None
    caller = broker_caller(request)
    CURRENT_CALL.set(CallNote(caller, lease_id))
    if request.method != "POST" or not runtime.gate.needs_check(caller, lease_id):
        return None
    loads = path.startswith("/api/") and "/load" in path
    if not loads and not path.startswith(("/v1/", "/api/v0/")):
        return None
    reply = await runtime.check_call(caller, lease_id, loads)
    return None if reply is None else _send(reply)


def credential_in_url(request: Request, path: str) -> Response | None:
    """A key in the URL of a broker route is refused before anybody looks at it."""
    if not path.startswith(BASE) or not CREDENTIAL_NAMES & {
        k.lower() for k in request.query_params
    }:
        return None
    refusal = BrokerRefusal(
        "credential_in_query",
        "A credential does not belong in the URL. Send it in the Authorization header, and replace "
        "the one that was just sent this way.",
    )
    return _send(Reply(400, problem(refusal), {}, PROBLEM))


@router.get(f"{BASE}/events", include_in_schema=False)
async def events(request: Request) -> Response:
    """Server-sent events. The stream is polled once a second and never blocks a thread."""
    runtime = request.app.state.broker
    if runtime.stopped_because is not None:
        return _stopped()
    call = Call("GET", f"{BASE}/state", broker_caller(request), network=network_of(request))
    allowed = await _off_loop(runtime.api.handle, call)
    if allowed.status != 200:  # the same rules on where from and what in the URL
        return _send(allowed)
    try:
        last = request.headers.get("last-event-id")
        stream = await _off_loop(runtime.api.open_stream, call.caller, last)
    except BrokerRefusal as refusal:
        return _send(Reply(429, problem(refusal), {"Retry-After": "30"}, PROBLEM))

    async def frames() -> AsyncIterator[str]:
        try:
            quiet_since = time.monotonic()
            while runtime.stopped_because is None and not await request.is_disconnected():
                try:
                    found = await _off_loop(stream.take)
                except BrokerRefusal:
                    found = []  # it does not answer just now
                for frame in found:
                    yield frame
                if found:
                    quiet_since = time.monotonic()
                elif time.monotonic() - quiet_since >= _COMMENT_EVERY_S:
                    quiet_since = time.monotonic()
                    yield ": keep\n\n"
                await asyncio.sleep(1.0)
        finally:
            # It waits for the broker's lock: off the loop, also when this task is cancelled.
            with anyio.CancelScope(shield=True):
                with contextlib.suppress(BrokerRefusal):
                    await _off_loop(stream.close)

    return StreamingResponse(frames(), media_type="text/event-stream")


@router.api_route(
    BASE + "/{rest:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    include_in_schema=False,
)
async def broker_route(rest: str, request: Request) -> Response:
    runtime = request.app.state.broker
    if runtime.stopped_because is not None:
        return _stopped()
    caller = broker_caller(request)
    try:
        body = await _body(request, _MAX_POLICY if caller.is_admin else _MAX_BODY)
    except BrokerRefusal as refusal:
        return _send(Reply(400, problem(refusal), {}, PROBLEM))
    return await _answer(runtime, _call_of(request, body))
