# SPDX-License-Identifier: MIT-0
"""Runs a coroutine so that the same seed gives the same run, on any machine under any load.

Three things make a test with a server in it differ from run to run: real time, worker threads and
random ids. Here time is the loop's own and jumps to the next timer when nothing is left to do,
work for threads is done on the spot, and ids come from the seed.
"""

from __future__ import annotations

import asyncio
import contextvars
import random
import secrets
import threading
import uuid
from collections.abc import Callable, Coroutine
from typing import Any

import anyio.to_thread
import pytest


class _JumpingSelector:
    """Asks the real one without waiting; the time it would have waited has passed at once."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.passed = 0.0

    def select(self, timeout: float | None = None) -> Any:
        found = self._inner.select(0)
        if timeout is None and not found:
            raise RuntimeError("nothing is left that could go on")
        if timeout and not found:
            self.passed += timeout
        return found

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class ReplayLoop(asyncio.SelectorEventLoop):
    def __init__(self) -> None:
        super().__init__()
        self._selector = _JumpingSelector(self._selector)

    def time(self) -> float:
        return 1000.0 + self._selector.passed

    def run_in_executor(self, executor: Any, func: Any, *args: Any) -> Any:
        future = self.create_future()
        try:
            future.set_result(func(*args))
        except BaseException as exc:  # noqa: BLE001 - handed to whoever awaits it
            future.set_exception(exc)
        return future


async def _on_the_spot(func: Callable[..., Any], *args: Any, **_how: Any) -> Any:
    await asyncio.sleep(0)
    return contextvars.copy_context().run(func, *args)


async def _to_thread(func: Callable[..., Any], /, *args: Any, **more: Any) -> Any:
    await asyncio.sleep(0)
    return contextvars.copy_context().run(func, *args, **more)


class _Now(threading.Thread):
    """A thread that has done its work when ``start`` returns."""

    def start(self) -> None:
        self.run()

    def join(self, timeout: float | None = None) -> None:
        pass

    def is_alive(self) -> bool:
        return False


def replay[T](seed: int, work: Callable[[], Coroutine[Any, Any, T]]) -> T:
    dice = random.Random(f"ids-{seed}")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(anyio.to_thread, "run_sync", _on_the_spot)
        patch.setattr(asyncio, "to_thread", _to_thread)
        patch.setattr(threading, "Thread", _Now)
        patch.setattr(secrets, "token_hex", lambda n=16: dice.randbytes(n).hex())
        patch.setattr(uuid, "uuid4", lambda: uuid.UUID(bytes=dice.randbytes(16), version=4))
        with asyncio.Runner(loop_factory=ReplayLoop) as runner:
            return runner.run(work())
