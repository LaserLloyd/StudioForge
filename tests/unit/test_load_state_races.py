"""Orders of events that broke the load state machine and the request accounting.

Each test here is one interleaving a review reproduced: a request, a load, an unload
or a cancellation arriving in the gap between two steps that each looked fine alone.
The children are the stub llama-server unless a test only needs the bookkeeping.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
import httpx
import psutil
import pytest

from studioforge.api import native_routes, openai_routes
from studioforge.config import Config
from studioforge.core import supervisor as supervisor_module
from studioforge.core.manager import ModelManager
from studioforge.core.supervisor import Supervisor
from studioforge.errors import ModelBusyError, ModelLoadError
from studioforge.types import InstanceInfo, LoadPlan, ModelRecord, ModelSettings
from tests.unit.test_load_retry import (
    OOM_STDERR,
    StubPlanner,
    StubRegistry,
    StubSupervisor,
    resident,
)
from tests.unit.test_load_retry import make_record as bare_record
from tests.unit.test_supervisor import (  # noqa: F401 - the fixtures
    config,
    fake_binary,
    fake_sup,
    make_plan,
    make_record,
    wait_for,
)


@pytest.fixture(autouse=True)
def _own_ports(config: Config) -> None:  # noqa: F811
    config.gateway.child_port_start = 31_000 + (os.getpid() % 1000) * 10
    config.gateway.child_port_end = config.gateway.child_port_start + 9


@pytest.fixture(autouse=True)
def _short_settle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(supervisor_module, "VRAM_SETTLE_S", 0.05)


def managed(
    cfg: Config, supervisor: Any, *records: ModelRecord, planner: Any = None
) -> ModelManager:
    return ModelManager(
        cfg,
        registry=StubRegistry({r.id: r for r in records}),  # type: ignore[arg-type]
        planner=planner or StubPlanner(),  # type: ignore[arg-type]
        supervisor=supervisor,
        db=None,  # type: ignore[arg-type]
    )


class EvictingPlanner(StubPlanner):
    """One model fits at a time: every plan evicts whatever else is ready and idle."""

    def plan_load(self, record: ModelRecord, **kwargs: Any) -> Any:
        super().plan_load(record, **kwargs)
        victims = [
            i.model_id
            for i in kwargs["loaded"]
            if i.model_id != record.id and i.state == "ready" and i.active_requests == 0
        ]
        return LoadPlan(model_id=record.id, devices=[0], ctx_size=8192, evict_model_ids=victims)


# ---------------------------------------------------------------------------
# The count of requests in flight
# ---------------------------------------------------------------------------


async def test_a_request_of_the_previous_child_is_not_counted_out_of_the_new_one(
    config: Config,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
) -> None:
    """A slow reader of a cut stream finishes after the reload: it took the new child's
    request off the count, and a model that is answering read as idle and evictable."""
    supervisor = fake_sup(config, fake_binary)
    record = make_record(tmp_path)
    try:
        await supervisor.start(record, make_plan())
        old = supervisor.mark_request_start(record.id, client="slow")
        await supervisor.stop(record.id)
        info = await supervisor.start(record, make_plan())
        new = supervisor.mark_request_start(record.id, client="current")
        supervisor.mark_request_end(record.id, request_id=old)
        assert info.active_requests == 1
        assert [entry.client for entry in info.in_flight] == ["current"]
        supervisor.mark_request_end(record.id, request_id=new)
        supervisor.mark_request_end(record.id, request_id=new)
        assert info.active_requests == 0
    finally:
        await supervisor.aclose()


def _stream_state(cfg: Config, manager: ModelManager, client: httpx.AsyncClient) -> Any:
    return SimpleNamespace(
        config=cfg, manager=manager, supervisor=manager.supervisor, client=client
    )


async def test_a_model_loaded_for_a_stream_is_not_evicted_before_the_stream_starts(
    config: Config,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
) -> None:
    """The load behind it at the gate runs before the stream that waited for this one
    does, saw an idle model and stopped it: the request went to a dead child."""
    supervisor = fake_sup(config, fake_binary)
    first, second = make_record(tmp_path, "first"), make_record(tmp_path, "second")
    manager = managed(config, supervisor, first, second, planner=EvictingPlanner())
    async with httpx.AsyncClient() as client:
        state = _stream_state(config, manager, client)

        async def ask(record: ModelRecord) -> bytes:
            payload = {
                "model": record.id,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            }
            chunks = openai_routes._stream_with_jit_load(state, record, payload, None)
            return b"".join([chunk async for chunk in chunks])

        try:
            answers = await asyncio.gather(ask(first), ask(second))
        finally:
            await supervisor.aclose()
    assert b'"error"' not in answers[0], answers[0]
    assert b'"delta"' in answers[0]


async def test_a_stream_given_up_during_the_load_leaves_no_request_counted(
    config: Config,  # noqa: F811
) -> None:
    """The load goes on without its client; nobody is left to count that request out."""
    release = asyncio.Event()

    class Slow(StubSupervisor):
        async def start(self, record: ModelRecord, plan: LoadPlan, **kwargs: Any) -> InstanceInfo:
            await release.wait()
            return await super().start(record, plan, **kwargs)

        def mark_request_start(self, model_id: str, *, client: str | None = None) -> str:
            self.instances[model_id].active_requests += 1
            return "r"

        def mark_request_end(self, model_id: str, **_kwargs: Any) -> None:
            self.instances[model_id].active_requests -= 1

    record = bare_record()
    config.gateway.stream_keepalive_interval_s = 0.01
    manager = managed(config, Slow(), record)
    state = _stream_state(config, manager, None)  # type: ignore[arg-type]
    stream: Any = openai_routes._stream_with_jit_load(state, record, {}, None)
    assert b"loading" in await stream.__anext__()
    await stream.aclose()
    release.set()
    assert await wait_for(lambda: manager.supervisor.get(record.id) is not None)
    await asyncio.sleep(0.05)
    instance = manager.supervisor.get(record.id)
    assert instance is not None and instance.active_requests == 0


class _HeldUpstream(httpx.AsyncBaseTransport):
    """Sends its headers when told to, and says when its body was closed."""

    def __init__(self) -> None:
        self.asked = asyncio.Event()
        self.answer = asyncio.Event()
        self.closed = asyncio.Event()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.asked.set()
        await self.answer.wait()
        outer = self

        class Body(httpx.AsyncByteStream):
            async def __aiter__(self) -> Any:
                yield b"data: {}\n\n"

            async def aclose(self) -> None:
                outer.closed.set()

        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Body())


def _counting_supervisor(model_id: str) -> tuple[Supervisor, InstanceInfo]:
    supervisor = Supervisor(Config(data_dir="/tmp/sf-races"), resolve_binary=lambda _t: Path("x"))
    info = resident(model_id)
    supervisor._instances[model_id] = supervisor_module._Instance(
        info=info,
        record=bare_record(model_id),
        plan=info.plan or LoadPlan(model_id=model_id, devices=[0]),
        port=1,
        engine_tag=None,
        draft=None,
        adapters=(),
        log_path=Path("unused.log"),
    )
    return supervisor, info


async def test_a_native_stream_is_in_flight_while_the_engine_reads_the_prompt() -> None:
    """The engine sends its headers after the prompt; until then the model read as idle
    and the idle sweep or another load could stop it."""
    supervisor, info = _counting_supervisor("m")
    upstream = _HeldUpstream()
    async with httpx.AsyncClient(transport=upstream) as client:
        state = SimpleNamespace(
            supervisor=supervisor, client=client, config=Config(data_dir="/tmp/sf-races")
        )
        opening = asyncio.create_task(
            native_routes._forward_stream(
                state, bare_record("m"), "http://child/completion", {"stream": True}, client="c"
            )
        )
        await upstream.asked.wait()
        assert info.active_requests == 1
        upstream.answer.set()
        response: Any = await opening
        assert info.active_requests == 1
        assert [chunk async for chunk in response.body_iterator] == [b"data: {}\n\n"]
        assert info.active_requests == 0


async def test_a_native_stream_whose_client_is_already_gone_ends_everything() -> None:
    """The first send fails, so the relay never runs: its clean-up has to happen anyway."""
    supervisor, info = _counting_supervisor("m")
    upstream = _HeldUpstream()
    upstream.answer.set()
    async with httpx.AsyncClient(transport=upstream) as client:
        state = SimpleNamespace(
            supervisor=supervisor, client=client, config=Config(data_dir="/tmp/sf-races")
        )
        response: Any = await native_routes._forward_stream(
            state, bare_record("m"), "http://child/completion", {"stream": True}, client="c"
        )

        async def receive() -> dict[str, Any]:
            await asyncio.sleep(3600)
            return {}

        async def send(_message: Any) -> None:
            raise OSError("client gone")

        scope = {"type": "http", "asgi": {"spec_version": "2.4"}, "method": "POST"}
        with contextlib.suppress(Exception):
            await response(scope, receive, send)
        assert info.active_requests == 0
        assert upstream.closed.is_set(), "the engine would go on generating for nobody"


# ---------------------------------------------------------------------------
# Cancelled by a framework that cancels again at every await (anyio)
# ---------------------------------------------------------------------------


async def _cancel_when(work: Callable[[], Any], ready: Callable[[], bool]) -> None:
    async with anyio.create_task_group() as group:

        async def run() -> None:
            await work()

        group.start_soon(run)
        assert await wait_for(ready)
        group.cancel_scope.cancel()


async def test_a_load_cancelled_by_its_client_leaves_nothing_behind(
    config: Config,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
) -> None:
    """An MCP client that cancels a load: every await of the clean-up was cancelled too,
    so the model stayed listed as failed with its port and its log file taken."""
    config.gateway.load_timeout_s = 60.0
    supervisor = fake_sup(config, fake_binary)
    record = make_record(tmp_path, settings=ModelSettings(extra_flags="--fake-unhealthy"))
    pids: set[int] = set()

    def started() -> bool:
        pids.update(supervisor.child_pids())
        return bool(pids)

    try:
        await _cancel_when(lambda: supervisor.start(record, make_plan()), started)
        assert await wait_for(lambda: not any(psutil.pid_exists(pid) for pid in pids))
        assert await wait_for(lambda: supervisor.list() == [], timeout=5)
        assert supervisor._ports_in_use == set()
        record.settings = ModelSettings()
        assert (await supervisor.start(record, make_plan())).state == "ready"
    finally:
        await supervisor.aclose()


async def test_an_unload_cancelled_by_its_client_still_finishes(
    config: Config,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same for a stop, an eviction's included: ``unloading`` for ever, port taken."""
    supervisor = fake_sup(config, fake_binary)
    record = make_record(tmp_path)
    try:
        info = await supervisor.start(record, make_plan())
        verify = supervisor._verify_unloaded

        async def slowly(*args: Any) -> Any:
            await asyncio.sleep(0.5)  # a killed process is gone before anybody can look
            return await verify(*args)

        monkeypatch.setattr(supervisor, "_verify_unloaded", slowly)
        await _cancel_when(lambda: supervisor.stop(record.id), lambda: info.state == "unloading")
        assert await wait_for(lambda: supervisor.list() == [], timeout=5)
        assert supervisor._ports_in_use == set()
    finally:
        await supervisor.aclose()


# ---------------------------------------------------------------------------
# An unload ends the load, whatever that load is waiting for
# ---------------------------------------------------------------------------


async def test_an_unload_while_a_failed_load_makes_room_is_final(config: Config) -> None:  # noqa: F811
    """The out-of-memory retry evicts, waits, and then started the model all the same."""
    stopping, go_on = asyncio.Event(), asyncio.Event()

    class Slow(StubSupervisor):
        async def stop(self, model_id: str, **kwargs: Any) -> None:
            stopping.set()
            await go_on.wait()
            await super().stop(model_id, **kwargs)

    supervisor = Slow(fail_times=1, stderr=OOM_STDERR)
    supervisor.instances["other"] = resident("other")
    record = bare_record()
    manager = managed(config, supervisor, record)
    load = asyncio.create_task(manager.load(record.id))
    await stopping.wait()
    assert await manager.unload(record.id) is True
    go_on.set()
    with pytest.raises(ModelLoadError, match="unloaded"):
        await load
    assert supervisor.starts == 1 and supervisor.get(record.id) is None


async def test_an_unload_while_a_crashed_child_is_cleared_away_is_final(
    config: Config,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """There was still a child to unload, so the unload said yes; the second try of the
    crashed load began when it was gone and brought the model up."""
    supervisor = fake_sup(config, fake_binary)
    record = make_record(
        tmp_path,
        settings=ModelSettings(
            extra_flags="--fake-exit-code 3221226505 --fake-exit-stderr 'GGML_ASSERT(x) failed' "
            f"--fake-exit-once {(tmp_path / 'once').as_posix()}"
        ),
    )
    manager = managed(config, supervisor, record)
    clearing, go_on = asyncio.Event(), asyncio.Event()
    confirm = supervisor._confirm_gone

    async def slowly(inst: Any) -> bool:
        clearing.set()
        await go_on.wait()
        return await confirm(inst)

    monkeypatch.setattr(supervisor, "_confirm_gone", slowly)
    try:
        load = asyncio.create_task(manager.load(record.id))
        await asyncio.wait_for(clearing.wait(), 20)
        unload = asyncio.create_task(manager.unload(record.id))
        await asyncio.sleep(0.05)
        go_on.set()
        assert await unload is True
        with pytest.raises(ModelLoadError, match="unloaded"):
            await load
        assert supervisor.list() == []
    finally:
        await supervisor.aclose()


async def test_an_explicit_load_queued_behind_the_same_model_ends_with_it(
    config: Config,  # noqa: F811
) -> None:
    """A request that queued there was ended; a load from the panel started it again."""
    release = asyncio.Event()

    class Slow(StubSupervisor):
        async def start(self, record: ModelRecord, plan: LoadPlan, **kwargs: Any) -> InstanceInfo:
            if self.starts == 0:
                self.starts += 1
                await release.wait()
                raise ModelLoadError("unloaded while loading", details={"cancelled": True})
            return await super().start(record, plan, **kwargs)

        async def stop_all(self, **_kwargs: Any) -> dict[str, Any]:
            return {}

    supervisor = Slow()
    record = bare_record()
    manager = managed(config, supervisor, record)
    first = asyncio.create_task(manager.load(record.id))
    assert await wait_for(lambda: supervisor.starts == 1)
    queued = asyncio.create_task(manager.load(record.id))
    assert await wait_for(lambda: manager._load_waiters.get(record.id) == 2)
    assert await manager.unload_all(force=True) == []
    release.set()
    for load in (first, queued):
        with pytest.raises(ModelLoadError, match="unloaded"):
            await load
    assert supervisor.get(record.id) is None


async def test_unload_all_also_holds_back_the_pinned_models_still_to_come(
    config: Config,  # noqa: F811
) -> None:
    """Pressed while the pinned models load one after the other: the next one loaded."""
    release = asyncio.Event()

    class Slow(StubSupervisor):
        async def start(self, record: ModelRecord, plan: LoadPlan, **kwargs: Any) -> InstanceInfo:
            await release.wait()
            return await super().start(record, plan, **kwargs)

        async def stop_all(self, **_kwargs: Any) -> dict[str, Any]:
            return {}

    supervisor = Slow()
    records = [bare_record("a"), bare_record("b")]
    for record in records:
        record.settings.pinned = True
    manager = managed(config, supervisor, *records)
    warming = asyncio.create_task(manager._autoload_pinned())
    assert await wait_for(lambda: "a" in manager._loading)
    await manager.unload_all(force=True)
    release.set()
    await warming
    assert supervisor.get("b") is None
    assert manager._pinned_needing_load() == []


async def test_a_move_does_not_bring_back_a_model_unloaded_during_it(
    config: Config,  # noqa: F811
) -> None:
    """The rebalancer read the ended load as a failed move and relaunched the old place."""

    class Unloaded(StubSupervisor):
        manager: ModelManager

        async def start(self, record: ModelRecord, plan: LoadPlan, **kwargs: Any) -> InstanceInfo:
            if kwargs.get("source") == "rebalance":
                assert await self.manager.unload(record.id) is True
                raise ModelLoadError("unloaded while loading", details={"cancelled": True})
            return await super().start(record, plan, **kwargs)

    supervisor = Unloaded()
    record = bare_record()
    supervisor.instances[record.id] = resident(record.id)
    manager = supervisor.manager = managed(config, supervisor, record)
    await manager._rebalance(record.id, LoadPlan(model_id=record.id, devices=[1]), "test")
    assert supervisor.get(record.id) is None


async def test_a_load_that_queued_before_a_shutdown_starts_nothing(
    config: Config,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
) -> None:
    """The drain stopped every child, and the load behind the gate then started one."""
    supervisor = fake_sup(config, fake_binary)
    slow = make_record(tmp_path, "slow", settings=ModelSettings(extra_flags="--fake-unhealthy"))
    config.gateway.load_timeout_s = 60.0
    waiting = make_record(tmp_path, "waiting")
    manager = managed(config, supervisor, slow, waiting)
    try:
        loads = [asyncio.create_task(manager.load(slow.id))]
        assert await wait_for(lambda: bool(supervisor.child_pids()))
        loads.append(asyncio.create_task(manager.load(waiting.id)))
        assert await wait_for(lambda: waiting.id in manager._loading)
        await manager.stop(drain_timeout_s=0.1)
        results = await asyncio.gather(*loads, return_exceptions=True)
        assert all(isinstance(r, ModelLoadError) for r in results), results
        assert supervisor.list() == []
        await manager.resume()
        assert (await manager.load(waiting.id)).state == "ready"
        await manager.stop(drain_timeout_s=0.1)
    finally:
        await supervisor.aclose()


async def test_unloading_names_nobody_knows_keeps_nothing(config: Config) -> None:  # noqa: F811
    manager = managed(config, StubSupervisor(), bare_record())
    for n in range(50):
        assert await manager.unload(f"nobody/{n}") is False
    assert manager._unload_marks == {}


async def test_a_burst_on_a_model_that_cannot_start_tries_it_once(config: Config) -> None:  # noqa: F811
    """Eight waiting requests were eight launches, one after the other, each of them
    minutes long and holding up every other model's load."""

    class Slow(StubSupervisor):
        async def start(self, record: ModelRecord, plan: LoadPlan, **kwargs: Any) -> InstanceInfo:
            await asyncio.sleep(0.01)
            return await super().start(record, plan, **kwargs)

    supervisor = Slow(fail_times=1, stderr=["error: bad flag"])
    record = bare_record()
    manager = managed(config, supervisor, record)
    burst = await asyncio.gather(
        *(manager.ensure_loaded(record.id) for _ in range(8)), return_exceptions=True
    )
    assert supervisor.starts == 1
    assert {str(e) for e in burst} == {str(burst[0])} and isinstance(burst[0], ModelLoadError)
    assert manager._shared_failures == {}
    _, instance = await manager.ensure_loaded(record.id)
    assert instance.state == "ready", "a later request is a new try"


# ---------------------------------------------------------------------------
# Making room
# ---------------------------------------------------------------------------


async def test_the_retry_does_not_cut_a_model_that_became_busy(config: Config) -> None:  # noqa: F811
    """The first plan re-checks each victim before stopping it; the retry's did not."""

    class Busy(StubSupervisor):
        async def stop(self, model_id: str, **kwargs: Any) -> None:
            await super().stop(model_id, **kwargs)
            if model_id == "two":
                self.instances["three"].active_requests = 1

    class Planner(StubPlanner):
        def plan_load(self, record: ModelRecord, **kwargs: Any) -> Any:
            plan = super().plan_load(record, **kwargs)
            if self.calls == 2:
                plan.evict_model_ids = ["two", "three"]
            return plan

    supervisor = Busy(fail_times=1, stderr=OOM_STDERR)
    for n, name in enumerate(("one", "two", "three")):
        supervisor.instances[name] = resident(name, last_used=float(n + 1))
    record = bare_record()
    manager = managed(config, supervisor, record, planner=Planner())
    with pytest.raises(ModelBusyError):
        await manager.load(record.id)
    assert supervisor.stopped == ["one", "two"]


async def test_a_reload_refused_for_a_busy_neighbour_leaves_the_model_serving(
    config: Config,  # noqa: F811
) -> None:
    """It was stopped first, and then the load was refused: a refusal became an outage."""

    class Busy(StubSupervisor):
        async def stop(self, model_id: str, **kwargs: Any) -> None:
            await super().stop(model_id, **kwargs)
            if "neighbour" in self.instances:
                self.instances["neighbour"].active_requests = 1

    record = bare_record()
    planner = StubPlanner(
        LoadPlan(model_id=record.id, devices=[0], evict_model_ids=["first", "neighbour"])
    )
    supervisor = Busy()
    for name in (record.id, "first", "neighbour"):
        supervisor.instances[name] = resident(name)
    manager = managed(config, supervisor, record, planner=planner)
    with pytest.raises(ModelBusyError):
        await manager.load(record.id, force=True, evict_busy=False)
    assert record.id not in supervisor.stopped


async def test_a_plan_waits_for_an_unload_that_is_still_giving_memory_back(
    config: Config,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A child on its way out is no eviction candidate and still holds its memory, so a
    plan made now refuses a load that fits a second later, or evicts somebody else."""
    monkeypatch.setattr(supervisor_module, "VRAM_SETTLE_S", 0.5)
    seen: list[list[str]] = []

    class Planner(StubPlanner):
        def plan_load(self, record: ModelRecord, **kwargs: Any) -> Any:
            seen.append([i.state for i in kwargs["loaded"]])
            return super().plan_load(record, **kwargs)

    supervisor = fake_sup(config, fake_binary)
    supervisor._probe = SimpleNamespace(list_gpus=list)  # type: ignore[assignment]
    leaving, record = make_record(tmp_path, "leaving"), make_record(tmp_path, "wanted")
    manager = managed(config, supervisor, leaving, record, planner=Planner())
    try:
        await manager.load(leaving.id)
        unload = asyncio.create_task(manager.unload(leaving.id))
        await asyncio.sleep(0)
        assert supervisor.get(leaving.id).state == "unloading"  # type: ignore[union-attr]
        await manager.ensure_loaded(record.id)
        assert seen == [[], []]
        await unload
    finally:
        await supervisor.aclose()


# ---------------------------------------------------------------------------
# The smoke test leaves things as it found them
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("busy", [False, True])
async def test_the_smoke_test_puts_things_back(
    config: Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    busy: bool,
) -> None:
    """A test whose request failed left its tiny one-slot load behind for everybody; one
    that worked cut a request that had joined the model meanwhile."""

    class Counting(StubSupervisor):
        def base_url(self, _model_id: str) -> str:
            return "http://child"

        def mark_request_start(self, model_id: str, **_kwargs: Any) -> str:
            self.instances[model_id].active_requests += 1
            return "r"

        def mark_request_end(self, model_id: str, **_kwargs: Any) -> None:
            self.instances[model_id].active_requests -= 1

    supervisor = Counting()
    record = bare_record()
    manager = managed(config, supervisor, record)

    def answer(_request: httpx.Request) -> httpx.Response:
        if busy:
            supervisor.instances[record.id].active_requests += 1
            return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})
        return httpx.Response(500, json={})

    real = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **_k: real(transport=httpx.MockTransport(answer))
    )
    if busy:
        result = await manager.test_model(record.id)
        assert result["unloaded_after"] is False and supervisor.stopped == []
    else:
        with pytest.raises(httpx.HTTPStatusError):
            await manager.test_model(record.id)
        assert supervisor.stopped == [record.id]


# ---------------------------------------------------------------------------
# What is said about a model that is not ready, or not its own
# ---------------------------------------------------------------------------


async def test_a_child_still_being_restarted_is_never_handed_out_as_ready(
    config: Config,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Past the wait for a relaunch, a "fresh" load evicted for it and then returned the
    same child, still loading: the request went to a port nobody listened on."""
    config.gateway.restart_backoff_s = 60.0
    supervisor = fake_sup(config, fake_binary)
    record = make_record(tmp_path)
    manager = managed(config, supervisor, record)
    try:
        await manager.load(record.id)
        psutil.Process(supervisor.get(record.id).pid).kill()  # type: ignore[union-attr]
        assert await wait_for(lambda: supervisor.get(record.id).state == "loading")  # type: ignore[union-attr]
        plans = manager.planner.calls  # type: ignore[attr-defined]
        config.gateway.load_timeout_s = 0.1
        clock = time.monotonic
        skipped = [0.0]
        monkeypatch.setattr(
            "studioforge.core.manager.time",
            SimpleNamespace(time=time.time, monotonic=lambda: clock() + skipped[0]),
        )

        async def later() -> None:
            await asyncio.sleep(0.3)
            skipped[0] = 60.0

        jump = asyncio.create_task(later())
        with pytest.raises(ModelBusyError, match="still being started"):
            await manager.ensure_loaded(record.id)
        await jump
        assert manager.planner.calls == plans  # type: ignore[attr-defined]
    finally:
        await supervisor.aclose()


async def test_unloading_a_persona_unloads_the_model_that_serves_it(config: Config) -> None:  # noqa: F811
    """Loading one loads its base; unloading it said "was not loaded" and the panel said
    it had been, while the base kept its memory."""
    base = bare_record("base")
    persona = bare_record("base:poet").model_copy(
        update={"is_virtual": True, "base_model_id": "base"}
    )
    supervisor = StubSupervisor()
    manager = managed(config, supervisor, base, persona)
    await manager.load(persona.id)
    assert supervisor.get("base") is not None
    assert manager.unload_target(persona.id, None) == "base"
    assert await manager.unload(persona.id) is True
    assert supervisor.get("base") is None
