# SPDX-License-Identifier: MIT-0
"""``/api/broker/v1``: the broker's own routes (docs/BROKER.md), mounted when it is switched on.

A thin shell around :class:`~studioforge.broker.api.BrokerApi`, which knows every endpoint, checks
scopes beyond ``read``/``inference`` and words every refusal.

The broker's calls run in a small pool of their own (:func:`_off_loop`): however many there are and
however long they wait, no other route of the server runs out of worker threads.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

import anyio
import anyio.to_thread
from fastapi import APIRouter, Request, Response
from fastapi.responses import StreamingResponse

from studioforge.api.auth import principal_of
from studioforge.broker.api import BASE, LEASES, PROBLEM, Call, Reply, as_json
from studioforge.broker.errors import problem
from studioforge.broker.model import BrokerRefusal, Caller
from studioforge.broker.wire import read_prefer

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
    label = request.headers.get("x-sf-client")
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


async def acquire_beside(request: Request, runtime: Any) -> Response | Callable[[str], None]:
    """For ``POST /api/leases``: see ``mgmt_routes._broker_beside``. Never raises."""
    try:
        body = await _body(request)
        caller = broker_caller(request)
        prefer = request.headers.get("prefer")
        if not isinstance(body, dict):
            return lambda _outcome: None
        if read_prefer(prefer)[0] or body.get("queue") is True:
            headers = {name.lower(): value for name, value in request.headers.items()}
            call = Call("POST", LEASES, caller, {}, headers, body, network_of(request))
            return _send(await _off_loop(runtime.api.handle, call))
    except Exception:  # noqa: BLE001 - today's code answers, whatever is wrong beside it
        return lambda _outcome: None
    return lambda outcome: runtime.note_acquire(body, caller, outcome)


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
                found = await _off_loop(stream.take)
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
    call = Call(
        request.method,
        request.url.path,
        caller,
        dict(request.query_params),
        {name.lower(): value for name, value in request.headers.items()},
        body,
        network_of(request),
    )
    reply: Reply = await _off_loop(runtime.api.handle, call)
    if reply.hold is not None:
        hold, changed = reply.hold, runtime.service.changed
        end = time.monotonic() + hold.seconds

        def done() -> bool:
            with changed:
                return bool(hold.done())

        while time.monotonic() < end and not await _off_loop(done):  # noqa: ASYNC110 - a poll
            await asyncio.sleep(_POLL_EVERY_S)
        reply = await _off_loop(hold.finish)
    return _send(reply)
