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
from dataclasses import dataclass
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


#: What an accept says when the client, not the listener, is the trouble: it was gone again
#: (WinError 64), it reset or aborted (10054, 10053), or it is not connected any more (10057).
CLIENT_GONE = frozenset({64, 10053, 10054, 10057, errno.ECONNRESET, errno.ECONNABORTED})
#: Before an accept that Windows refused to start for any other reason is tried again.
ACCEPT_AGAIN_S = 1.0
#: So many failures in a row are made good at once: more clients than a listener's queue holds
#: (uvicorn's: 2048), so a full queue of vanished ones is emptied without a pause.
FAILURES_AT_ONCE = 4096
#: After that it is no burst of clients but a fault that lasts: a pause each time.
LASTING_PAUSE_S = 0.01


@dataclass(frozen=True)
class _Failed:
    """The result of an accept that failed (:meth:`KeepAccepting._register`)."""

    error: OSError


class KeepAccepting:
    """Mixed into asyncio's Windows proactor: a failed accept is made again.

    A client that connects and is gone in the same instant makes ``AcceptEx`` fail, later or at
    once. asyncio then closes the LISTENING socket and goes on: the process lives, its other
    ports answer, and this one is gone until a restart (D117).

    It is made again without a pause. Every failure takes one such client out of the listener's
    queue, and while nobody accepts, a full queue makes Windows refuse whoever comes next. Only a
    fault that does not end gets pauses, so that it does not take a processor for itself.
    """

    _loop: Any
    #: While asyncio starts an accept: what it registers then is that accept.
    _starting = False

    def _register(self, ov: Any, obj: Any, callback: Callable[..., Any]) -> Any:
        """A failed accept becomes a result: asyncio awaits it in a task of its own as well, and
        that one would log every exception as never retrieved."""
        if not self._starting:
            return super()._register(ov, obj, callback)  # type: ignore[misc]

        def finish_accept(*args: Any) -> Any:
            try:
                return callback(*args)
            except OSError as exc:
                return _Failed(exc)

        return super()._register(ov, obj, finish_accept)  # type: ignore[misc]

    def accept(self, listener: socket.socket) -> asyncio.Future[Any]:
        loop, start = self._loop, super().accept  # type: ignore[misc]
        answer: asyncio.Future[Any] = loop.create_future()
        pending: asyncio.Future[Any] | None = None
        failures = 0

        def failed(error: BaseException, pause_s: float = 0.0) -> None:
            nonlocal failures
            if listener.fileno() == -1:
                if isinstance(error, OSError):
                    answer.set_exception(error)
                else:
                    answer.cancel()
                return
            failures += 1
            if failures == 1:  # a burst of them is one line
                log.warning("a connection failed while it was accepted; still listening: %s", error)
            if failures > FAILURES_AT_ONCE:
                pause_s = max(pause_s, LASTING_PAUSE_S)
            loop.call_later(pause_s, arm)

        def arm() -> None:
            nonlocal pending
            if answer.done():
                return
            self._starting = True
            try:
                pending = start(listener)
            except Exception as exc:  # noqa: BLE001 - whatever it is, somebody has to accept
                code = getattr(exc, "winerror", None) or getattr(exc, "errno", None)
                failed(exc, 0.0 if code in CLIENT_GONE else ACCEPT_AGAIN_S)
                return
            finally:
                self._starting = False
            pending.add_done_callback(done)

        def done(accepted: asyncio.Future[Any]) -> None:
            error = None if accepted.cancelled() else accepted.exception()
            if answer.done():
                return
            if accepted.cancelled():
                answer.cancel()
            elif error is not None:
                failed(error)
            elif isinstance(accepted.result(), _Failed):
                failed(accepted.result().error)
            else:
                answer.set_result(accepted.result())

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
