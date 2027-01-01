# SPDX-License-Identifier: MIT-0
"""One connection that fails while it is accepted must not close the port (D117)."""

from __future__ import annotations

import asyncio
import os
import socket
import struct
from asyncio import proactor_events
from types import SimpleNamespace
from typing import Any

import pytest

from studioforge.netports import KeepAccepting, bind_listeners, server_loop_factory

GONE = OSError(64, "The specified network name is no longer available")


class Accepts:
    """The part of a proactor that accepts: these outcomes, then it waits."""

    def __init__(self, loop: Any, outcomes: list[Any]) -> None:
        self._loop = loop
        self.outcomes = outcomes
        self.last: asyncio.Future[Any] | None = None

    def accept(self, _listener: Any) -> asyncio.Future[Any]:
        self.last = self._loop.create_future()
        if self.outcomes:
            outcome = self.outcomes.pop(0)
            if isinstance(outcome, OSError):
                self.last.set_exception(outcome)
            else:
                self.last.set_result(outcome)
        return self.last


class Patient(KeepAccepting, Accepts):
    pass


@pytest.mark.parametrize("kind", [Accepts, Patient])
async def test_asyncio_closes_the_port_after_a_failed_accept_and_we_do_not(kind: Any) -> None:
    """asyncio's own accept loop, on a proactor with and without the change."""
    listener = socket.socket()
    client = (object(), ("192.0.2.1", 1))
    proactor = kind(asyncio.get_running_loop(), [GONE, GONE, client])
    served: list[Any] = []
    loop = SimpleNamespace(
        _proactor=proactor,
        _debug=False,
        _accept_futures={},
        call_soon=lambda work: work(),
        call_exception_handler=lambda _context: None,
        is_closed=lambda: False,
        _make_socket_transport=lambda conn, *_a, **_k: served.append(conn),
    )
    proactor_events.BaseProactorEventLoop._start_serving(loop, lambda: None, listener)  # type: ignore[arg-type]
    await asyncio.sleep(0.2)
    if kind is Accepts:
        assert listener.fileno() == -1, "asyncio changed: KeepAccepting may go"
        return
    assert listener.fileno() != -1
    assert served == [client[0]]
    # Stopping still reaches the accept that waits.
    (waiting,) = loop._accept_futures.values()
    waiting.cancel()
    await asyncio.sleep(0)
    assert proactor.last is not None and proactor.last.cancelled()
    listener.close()


async def test_a_listener_that_was_closed_ends_it() -> None:
    listener = socket.socket()
    proactor = Patient(asyncio.get_running_loop(), [])
    answer = proactor.accept(listener)
    listener.close()
    assert proactor.last is not None
    proactor.last.set_exception(GONE)
    with pytest.raises(OSError):
        await answer


@pytest.mark.skipif(os.name != "nt", reason="Windows' own loop")
def test_both_real_ports_outlive_failed_accepts_and_clients_that_vanish() -> None:
    """The API's and the panel's listener, on the loop the server runs on."""
    factory = server_loop_factory()
    assert factory is not None

    async def answers(port: int) -> bytes:
        reader, writer = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port), 5)
        data = await asyncio.wait_for(reader.read(2), 5)
        writer.close()
        return data

    async def work() -> None:
        async def hello(_reader: Any, writer: asyncio.StreamWriter) -> None:
            writer.write(b"ok")
            writer.close()

        loop: Any = asyncio.get_running_loop()
        real = loop._proactor._register
        failed: list[int] = []

        def register(ov: Any, obj: Any, callback: Any) -> Any:
            """The first two accepts of each listener fail the way Windows makes them fail."""
            if callback.__name__ == "finish_accept":
                port = obj.getsockname()[1]

                def first_fail(*args: Any) -> Any:
                    if failed.count(port) < 2:
                        failed.append(port)
                        raise GONE
                    return callback(*args)

                return real(ov, obj, first_fail)
            return real(ov, obj, callback)

        loop._proactor._register = register
        listeners = [*bind_listeners("127.0.0.1", 0), *bind_listeners("127.0.0.1", 0)]
        servers = [await asyncio.start_server(hello, sock=sock) for sock in listeners]
        ports = [sock.getsockname()[1] for sock in listeners]
        for port in ports:
            for _ in range(2):  # the two that fail
                with socket.create_connection(("127.0.0.1", port), 5):
                    await asyncio.sleep(0.2)
            assert failed.count(port) == 2
            assert await answers(port) == b"ok"
            for _ in range(200):  # connected and reset at once
                gone = socket.create_connection(("127.0.0.1", port), 5)
                gone.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("hh", 1, 0))
                gone.close()
                await asyncio.sleep(0)
            assert await answers(port) == b"ok"
        for server in servers:
            server.close()

    asyncio.run(work(), loop_factory=factory)


@pytest.mark.skipif(os.name == "nt", reason="POSIX keeps its own loop")
def test_other_systems_keep_their_loop() -> None:
    assert server_loop_factory() is None
