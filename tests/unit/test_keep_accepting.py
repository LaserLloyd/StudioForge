# SPDX-License-Identifier: MIT-0
"""One connection that fails while it is accepted must not close the port (D117)."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import os
import socket
import struct
from asyncio import proactor_events
from collections import Counter
from types import SimpleNamespace
from typing import Any

import pytest

from studioforge import netports
from studioforge.netports import KeepAccepting, bind_listeners, server_loop_factory

GONE = OSError(64, "The specified network name is no longer available")


class Accepts:
    """The part of a proactor that accepts: these outcomes, then it waits. An error in a tuple is
    raised by the call itself."""

    def __init__(self, loop: Any, outcomes: list[Any]) -> None:
        self._loop = loop
        self.outcomes = outcomes
        self.last: asyncio.Future[Any] | None = None

    def accept(self, _listener: Any) -> asyncio.Future[Any]:
        outcome = self.outcomes.pop(0) if self.outcomes else None
        if isinstance(outcome, tuple) and isinstance(outcome[0], Exception):
            raise outcome[0]
        self.last = self._loop.create_future()
        if outcome is not None:
            if isinstance(outcome, OSError):
                self.last.set_exception(outcome)
            else:
                self.last.set_result(outcome)
        return self.last


class Patient(KeepAccepting, Accepts):
    pass


@pytest.mark.parametrize("failure", [GONE, (GONE,)], ids=["later", "at once"])
@pytest.mark.parametrize("kind", [Accepts, Patient])
async def test_asyncio_closes_the_port_after_a_failed_accept_and_we_do_not(
    kind: Any, failure: Any
) -> None:
    """asyncio's own accept loop, on a proactor with and without the change."""
    listener = socket.socket()
    client = (object(), ("192.0.2.1", 1))
    proactor = kind(asyncio.get_running_loop(), [failure] * 300 + [client])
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


@pytest.mark.parametrize("failure", [GONE, (GONE,)], ids=["later", "at once"])
async def test_a_fault_that_lasts_gets_pauses_and_a_full_queue_does_not(
    failure: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop = asyncio.get_running_loop()
    with socket.socket() as listener:
        burst = Patient(loop, [failure] * 2048 + ["a client"])
        begun = loop.time()
        assert await asyncio.wait_for(burst.accept(listener), 10) == "a client"
        assert loop.time() - begun < 2, "no pause while vanished clients are taken out"

        monkeypatch.setattr(netports, "FAILURES_AT_ONCE", 100)
        fault = Patient(loop, [failure] * 100_000)
        answer = fault.accept(listener)
        await asyncio.sleep(0.5)
        tried = 100_000 - len(fault.outcomes)
        assert 100 < tried < 200, "100 at once, then 100 a second at most"
        fault.outcomes[:] = ["a client"]
        assert await asyncio.wait_for(answer, 5) == "a client", "and it ends by itself"


async def test_an_error_of_any_other_kind_does_not_leave_the_port_to_nobody(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(netports, "ACCEPT_AGAIN_S", 0.05)
    proactor = Patient(asyncio.get_running_loop(), [GONE, (ValueError("odd"),), "a client"])
    with socket.socket() as listener:
        assert await asyncio.wait_for(proactor.accept(listener), 5) == "a client"


class LikeAsyncio:
    """An accept as asyncio makes it: the same future awaited by a task of its own as well."""

    def __init__(self, loop: Any, outcomes: list[Any]) -> None:
        self._loop = loop
        self.outcomes = outcomes

    def _register(self, _ov: Any, _obj: Any, callback: Any) -> Any:
        future = self._loop.create_future()

        def poll() -> None:
            try:
                future.set_result(callback())
            except OSError as exc:
                future.set_exception(exc)

        self._loop.call_soon(poll)
        return future

    def accept(self, _listener: Any) -> Any:
        outcome = self.outcomes.pop(0)

        def finish_accept() -> Any:
            if isinstance(outcome, OSError):
                raise outcome
            return outcome

        async def accept_coro(future: Any) -> None:
            await future

        future = self._register(None, None, finish_accept)
        self._loop.create_task(accept_coro(future))
        return future


class QuietAccepts(KeepAccepting, LikeAsyncio):
    pass


async def test_clients_that_vanish_do_not_fill_the_log() -> None:
    loop = asyncio.get_running_loop()
    told: list[Any] = []
    loop.set_exception_handler(lambda _loop, context: told.append(context["message"]))
    with socket.socket() as listener:
        with contextlib.suppress(OSError):
            await LikeAsyncio(loop, [GONE]).accept(listener)
        gc.collect()
        assert told == ["Task exception was never retrieved"], "as asyncio does it"
        told.clear()
        gone = [OSError(64, "gone") for _ in range(20)]
        assert await QuietAccepts(loop, [*gone, "a client"]).accept(listener) == "a client"
        del gone
        await asyncio.sleep(0)
        gc.collect()
    assert told == []


async def test_windows_refusing_to_accept_for_a_while_does_not_close_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(netports, "ACCEPT_AGAIN_S", 0.05)
    full = OSError(10055, "no buffer space available")
    proactor = Patient(asyncio.get_running_loop(), [(full,), (full,), "a client"])
    with socket.socket() as listener:
        assert await asyncio.wait_for(proactor.accept(listener), 5) == "a client"


# -- on Windows' own sockets -------------------------------------------------------------------


class Watched:
    """A server on ``listener`` that answers ``ok``, and what its accepts came to."""

    def __init__(self, listener: socket.socket) -> None:
        self.listener = listener
        self.port = listener.getsockname()[1]
        self.seen: list[str] = []
        #: So many accepts from now on fail as Windows makes them fail.
        self.to_fail = 0

    async def start(self) -> None:
        async def hello(_reader: Any, writer: asyncio.StreamWriter) -> None:
            writer.write(b"ok")
            writer.close()

        loop: Any = asyncio.get_running_loop()
        real = loop._proactor._register

        def register(ov: Any, obj: Any, callback: Any) -> Any:
            if obj is not self.listener or callback.__name__ != "finish_accept":
                return real(ov, obj, callback)

            def finish_accept(*args: Any) -> Any:
                if self.to_fail:
                    self.to_fail -= 1
                    self.seen.append("made to fail")
                    raise GONE
                try:
                    found = callback(*args)
                except OSError as exc:
                    self.seen.append(str(exc))
                    raise
                self.seen.append("accepted")
                return found

            return real(ov, obj, finish_accept)

        loop._proactor._register = register
        self.server = await asyncio.start_server(hello, sock=self.listener)

    async def answers(self) -> bytes:
        opened = asyncio.open_connection("127.0.0.1", self.port)
        reader, writer = await asyncio.wait_for(opened, 10)
        data = await asyncio.wait_for(reader.read(2), 10)
        writer.close()
        return data

    def vanish(self) -> None:
        """Connect and reset at once."""
        gone = socket.create_connection(("127.0.0.1", self.port), 5)
        gone.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("hh", 1, 0))
        gone.close()

    def story(self) -> str:
        return (
            f"port {self.port}: fileno {self.listener.fileno()}, {len(self.seen)} accepts ended: "
            f"{dict(Counter(self.seen))}, the last ones {self.seen[-5:]}"
        )


@pytest.mark.skipif(os.name != "nt", reason="Windows' own loop")
def test_both_real_ports_outlive_failed_accepts_and_clients_that_vanish() -> None:
    """The API's and the panel's listener, on the loop the server runs on."""
    factory = server_loop_factory()
    assert factory is not None
    ports: list[Watched] = []
    told: list[str] = []

    async def work() -> None:
        handler = lambda _loop, context: told.append(str(context["message"]))  # noqa: E731
        asyncio.get_running_loop().set_exception_handler(handler)
        for _ in range(2):
            ports.extend(Watched(sock) for sock in bind_listeners("127.0.0.1", 0))
        for port in ports:
            await port.start()
        for port in ports:
            port.to_fail = 2
            for _ in range(2):
                port.vanish()
                await asyncio.sleep(0.1)
            assert port.to_fail == 0
            assert await port.answers() == b"ok"
            for _ in range(4):
                for _ in range(50):  # while nobody accepts; asyncio's queue holds 100
                    port.vanish()
                assert await port.answers() == b"ok"
        gc.collect()
        assert told == [], "a vanished client is no error to log"
        for port in ports:
            port.server.close()

    try:
        asyncio.run(work(), loop_factory=factory)
    except BaseException as exc:
        for port in ports:
            exc.add_note(port.story())
        raise
    print(*(port.story() for port in ports), sep="\n")


@pytest.mark.skipif(os.name != "nt", reason="Windows' own loop")
def test_windows_own_loop_still_closes_the_port() -> None:
    """Without the change. When this fails, Python has changed and ``KeepAccepting`` may go."""

    async def work() -> int:
        (listener,) = bind_listeners("127.0.0.1", 0)
        port = Watched(listener)
        await port.start()
        for _ in range(50):
            port.vanish()
        await asyncio.sleep(1)
        print(port.story())
        return listener.fileno()

    assert asyncio.run(work()) == -1


@pytest.mark.skipif(os.name == "nt", reason="POSIX keeps its own loop")
def test_other_systems_keep_their_loop() -> None:
    assert server_loop_factory() is None
