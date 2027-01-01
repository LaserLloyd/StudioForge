"""Socket facts about listening ports: who answers, and binding exclusively.

A leaf module (stdlib and psutil only) so that the watchdog, which may not
import the app machinery, asks the same questions as the gateway.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import logging
import os
import selectors
import socket
import sys
import time
from collections.abc import Callable
from typing import Any

import psutil

log = logging.getLogger(__name__)


def _local_addresses() -> list[str]:
    """Loopback first, then every address of every local interface."""
    addresses = ["127.0.0.1", "::1"]
    try:
        interfaces = psutil.net_if_addrs()
    except (psutil.Error, OSError, RuntimeError) as exc:
        log.debug("interface lookup failed: %s", exc)
        return addresses
    for entries in interfaces.values():
        for entry in entries:
            if entry.family in (socket.AF_INET, socket.AF_INET6):
                addresses.append(entry.address)
    return list(dict.fromkeys(addresses))


def port_listener_address(port: int, timeout_s: float = 0.4) -> str | None:
    """A local address on which something accepts connections to ``port``.

    A bind cannot answer this on Windows: a listener on ``0.0.0.0`` leaves
    ``127.0.0.1`` bindable and vice versa, and the newcomer on the specific
    address then takes that traffic silently. So connect to loopback and to each
    interface address, all at once, and give them one short shared deadline
    (Windows takes about two seconds to report a refused connection).
    """
    if not 0 < port < 65536:
        return None
    addresses = _local_addresses()
    answered: set[str] = set()
    opened: list[socket.socket] = []
    with selectors.DefaultSelector() as selector:
        try:
            for address in addresses:
                try:
                    family, kind, proto, _, target = socket.getaddrinfo(
                        address, port, type=socket.SOCK_STREAM, flags=socket.AI_NUMERICHOST
                    )[0]
                    sock = socket.socket(family, kind, proto)
                    opened.append(sock)
                    sock.setblocking(False)
                    sock.connect_ex(target)
                    selector.register(sock, selectors.EVENT_WRITE, address)
                except OSError:
                    continue
            deadline = time.monotonic() + timeout_s
            # Stop early only on the first choice; a wildcard listener answers on all.
            while selector.get_map() and addresses[0] not in answered:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                for key, _ in selector.select(remaining):
                    sock = key.fileobj  # type: ignore[assignment]
                    selector.unregister(sock)
                    with contextlib.suppress(OSError):
                        # Connected, and not to itself (a TCP self-connect).
                        if sock.getpeername() != sock.getsockname():
                            answered.add(str(key.data))
        finally:
            for sock in opened:
                sock.close()
    return next((address for address in addresses if address in answered), None)


def is_address_in_use(exc: OSError) -> bool:
    """Whether a bind failed because the port is taken (or held exclusively)."""
    codes = {errno.EADDRINUSE, errno.EACCES, 10048, 10013}
    return exc.errno in codes or getattr(exc, "winerror", None) in codes


def bind_listeners(host: str, port: int) -> list[socket.socket]:
    """Bind the sockets a server will listen on, exclusively on Windows.

    Handed to uvicorn, which otherwise binds without ``SO_EXCLUSIVEADDRUSE`` and
    so lets a later process bind a more specific address on the same port. The
    options otherwise match ``asyncio.create_server``. Raises ``OSError``.
    """
    infos = socket.getaddrinfo(host or None, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)
    sockets: list[socket.socket] = []
    try:
        for family, kind, proto, _, address in dict.fromkeys(infos):
            try:
                sock = socket.socket(family, kind, proto)
            except OSError:  # an address family this box does not support
                continue
            sockets.append(sock)
            if os.name == "nt":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if family == socket.AF_INET6:
                sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            sock.bind(address)
        if not sockets:
            raise OSError(f"could not create a socket for {host!r}")
    except OSError:
        for sock in sockets:
            sock.close()
        raise
    return sockets


class KeepAccepting:
    """Mixed into asyncio's Windows proactor: a failed accept is tried again.

    A client that connects and is gone in the same instant makes ``AcceptEx`` fail (WinError 64
    and others). asyncio then closes the LISTENING socket and goes on: the process lives, its
    other ports answer, and this one is gone until a restart (D117).
    """

    _loop: Any

    def accept(self, listener: socket.socket) -> asyncio.Future[Any]:
        loop, start = self._loop, super().accept  # type: ignore[misc]
        answer: asyncio.Future[Any] = loop.create_future()
        pending: asyncio.Future[Any] | None = None
        failures = 0

        def arm() -> None:
            nonlocal pending
            if answer.done():
                return
            try:
                pending = start(listener)
            except OSError as exc:
                answer.set_exception(exc)
                return
            pending.add_done_callback(done)

        def done(accepted: asyncio.Future[Any]) -> None:
            nonlocal failures
            error = None if accepted.cancelled() else accepted.exception()
            if answer.done():
                return
            if accepted.cancelled():
                answer.cancel()
            elif error is None:
                answer.set_result(accepted.result())
            elif isinstance(error, OSError) and listener.fileno() != -1:
                failures += 1
                log.warning("a connection failed while it was accepted; still listening: %s", error)
                loop.call_later(min(1.0, 0.01 * 2**failures), arm)
            else:
                answer.set_exception(error)

        def given_up(_answer: asyncio.Future[Any]) -> None:
            if answer.cancelled() and pending is not None:
                pending.cancel()

        answer.add_done_callback(given_up)
        arm()
        return answer


def server_loop_factory() -> Callable[[], asyncio.AbstractEventLoop] | None:
    """``loop_factory`` of ``asyncio.run`` for a process that listens; ``None``: the usual one."""
    if sys.platform != "win32":
        return None
    from asyncio import IocpProactor

    class Proactor(KeepAccepting, IocpProactor):
        pass

    def make() -> asyncio.AbstractEventLoop:
        loop = asyncio.ProactorEventLoop(Proactor())
        asyncio.set_event_loop(loop)  # as asyncio.run does for a loop of its own making
        return loop

    return make
