"""Faults an independent review found in the crash and GPU recovery work (D99).

Each of these was live for a few hours on 2026-12-23. One test per finding, and the
finding is its first line.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from studioforge.api import app as app_module
from studioforge.config import Config
from studioforge.core import engine_library as library_module
from studioforge.core import gpu as gpu_mod
from studioforge.core import supervisor as supervisor_module
from studioforge.core.engine_library import EngineInUseError
from studioforge.core.gpu import NvmlGpuProbe
from studioforge.errors import ModelLoadError
from studioforge.types import ModelRecord, ModelSettings
from tests.unit.test_arch_preflight import k2, qwen
from tests.unit.test_crash_recovery import (  # noqa: F401 - the fixtures
    _own_ports,
    crashing,
    launches,
    managed,
)
from tests.unit.test_engine_library import install, library
from tests.unit.test_gpu import FakeNvml
from tests.unit.test_load_retry import StubRegistry
from tests.unit.test_supervisor import (  # noqa: F401 - the fixtures
    config,
    fake_binary,
    fake_sup,
    make_plan,
    make_record,
    wait_for,
)

# ---------------------------------------------------------------------------
# GPUs
# ---------------------------------------------------------------------------


class SessionNvml(FakeNvml):
    """NVML as it is: closing the session kills every handle, and card 1 is broken."""

    def __init__(self) -> None:
        super().__init__(count=2)
        self.session = 0
        self.open = False

    def nvmlInit(self) -> None:
        super().nvmlInit()
        self.session += 1
        self.open = True

    def nvmlShutdown(self) -> None:
        super().nvmlShutdown()
        self.open = False

    def nvmlDeviceGetHandleByIndex(self, index: int) -> Any:
        return (self.session, index)

    def nvmlDeviceGetMemoryInfo(self, handle: Any) -> Any:
        time.sleep(0.001)  # long enough for another thread to get in between
        if not self.open or handle[0] != self.session:
            raise RuntimeError("Uninitialized")
        if handle[1] == 1:
            raise RuntimeError("GPU is lost")
        return super().nvmlDeviceGetMemoryInfo(handle)


def test_reopening_nvml_for_a_lost_card_does_not_lose_the_healthy_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While one card was lost, a reader that met the reopening saw every card full."""
    nvml = SessionNvml()
    monkeypatch.setattr(gpu_mod, "_load_nvml", lambda: nvml)
    monkeypatch.setattr(gpu_mod, "GPU_RETRY_S", 0.0)  # reopen on every query
    probe = NvmlGpuProbe()
    seen: list[tuple[int, list[int]]] = []

    def read() -> None:
        for _ in range(25):
            free = next(g.free_bytes for g in probe.list_gpus() if g.index == 0)
            seen.append((free, probe.dead_devices))

    threads = [threading.Thread(target=read) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert len(seen) == 150 and nvml.init_calls > 10, "it was reopened under them"
    assert all(free > 0 for free, _ in seen)
    assert all(0 not in dead for _, dead in seen)


def test_a_changed_number_of_cards_is_logged_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """``gpu_count_changed`` came every minute for as long as a card was missing."""
    nvml = FakeNvml(count=2)
    monkeypatch.setattr(gpu_mod, "_load_nvml", lambda: nvml)
    monkeypatch.setattr(gpu_mod, "GPU_RETRY_S", 0.0)
    warned: list[tuple[str, Any]] = []
    quiet = lambda *_a, **_k: None  # noqa: E731
    monkeypatch.setattr(
        gpu_mod,
        "log",
        SimpleNamespace(
            warning=lambda event, **fields: warned.append((event, fields)), info=quiet, debug=quiet
        ),
    )
    probe = NvmlGpuProbe()
    assert len(probe.list_gpus()) == 2
    probe._lost = {1: "gone"}  # what makes it look again
    nvml.count = 1
    for _ in range(5):
        assert len(probe.list_gpus()) == 1
    assert "it listed 2 earlier" in " ".join(probe.problems), "said for as long as it is true"
    nvml.count = 2
    for _ in range(3):
        probe.list_gpus()
    assert warned == [
        ("gpu_count_changed", {"before": 2, "now": 1}),
        ("gpu_count_changed", {"before": 1, "now": 2}),
    ]
    assert probe.problems == []


@pytest.mark.parametrize(
    ("listed", "dead", "usable"),
    [([1], [0], 1), ([0, 1], [0], 1), ([0, 1], [], 2), ([0, 1], [0, 1], 0), ([], [0], 0)],
)
async def test_health_counts_the_cards_that_answer(
    listed: list[int], dead: list[int], usable: int
) -> None:
    """A card dead since boot is not listed, and was subtracted all the same: one healthy
    card of two read as none, and the server as unable to serve."""
    probe = SimpleNamespace(
        list_gpus=lambda: [SimpleNamespace(index=i) for i in listed],
        dead_devices=dead,
        problems=[f"CUDA {i} is not answering: lost." for i in dead],
    )
    state = SimpleNamespace(
        engine_status={"ok": True, "tag": "b1"},
        planner=SimpleNamespace(probe=probe),
        registry=SimpleNamespace(all=lambda: [object()]),
        boot=None,
    )
    body = await app_module._serving_readiness(state)
    assert (body["gpu_count"], body["can_serve"]) == (usable, usable > 0)


# ---------------------------------------------------------------------------
# Unloading what is not up yet
# ---------------------------------------------------------------------------


async def test_unload_all_ends_a_second_try_after_a_crash(
    config: Config,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """There is no child to list between the crash and the retry, so it came up ``ready``."""
    monkeypatch.setattr(supervisor_module, "VRAM_SETTLE_S", 1.0)
    supervisor = fake_sup(config, fake_binary)
    record = crashing(tmp_path, once=tmp_path / "crashed.marker")
    manager = managed(config, supervisor, record)
    try:
        load = asyncio.create_task(manager.load(record.id))
        assert await wait_for(lambda: manager.awaiting_retry() == [record.id])
        assert await manager.unload_all(force=True) == [record.id], "and it is named"
        with pytest.raises(ModelLoadError):
            await load
        assert supervisor.list() == [] and launches(supervisor, record.id) == 1
        assert record.id in manager._pin_suppressed
    finally:
        await supervisor.aclose()


async def test_an_unload_cancelled_in_the_last_health_check_leaves_no_unwatched_child(
    config: Config,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``stop()`` had flagged the load and was cancelled; the child became ``ready`` with
    nobody supervising it: no restart after a crash."""
    supervisor = fake_sup(config, fake_binary)
    record = make_record(tmp_path)
    confirm = supervisor._confirm_identity
    pids: list[int] = []

    async def confirm_while_stopping(inst: Any) -> bool:
        answer = await confirm(inst)
        pids.append(inst.info.pid)
        stopping = asyncio.create_task(supervisor.stop(record.id))
        await asyncio.sleep(0)
        stopping.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await stopping
        return answer

    monkeypatch.setattr(supervisor, "_confirm_identity", confirm_while_stopping)
    try:
        with pytest.raises(ModelLoadError, match="unloaded while it was still loading"):
            await supervisor.start(record, make_plan())
        assert supervisor.list() == [] and supervisor.child_pids() == set()
        assert len(pids) == 1 and supervisor.last_failure(record.id) is None
        monkeypatch.setattr(supervisor, "_confirm_identity", confirm)
        info = await supervisor.start(record, make_plan())
        assert info.state == "ready" and not supervisor._instances[record.id].watcher.done()  # type: ignore[union-attr]
    finally:
        await supervisor.aclose()


async def test_a_request_queued_before_an_unload_does_not_load_the_model_again(
    config: Config,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
) -> None:
    config.gateway.load_timeout_s = 120.0
    supervisor = fake_sup(config, fake_binary)
    record = make_record(tmp_path, settings=ModelSettings(extra_flags="--fake-unhealthy"))
    manager = managed(config, supervisor, record)
    try:
        first = asyncio.create_task(manager.ensure_loaded(record.id))
        assert await wait_for(lambda: bool(supervisor.child_pids()))
        queued = [asyncio.create_task(manager.ensure_loaded(record.id)) for _ in range(3)]
        assert await wait_for(lambda: manager._load_waiters.get(record.id) == 4)
        assert await manager.unload(record.id) is True
        with pytest.raises(ModelLoadError, match="while it was still loading"):
            await first
        for request in queued:
            with pytest.raises(ModelLoadError, match="Send the request again"):
                await request
        assert launches(supervisor, record.id) == 1 and supervisor.list() == []
        # One sent afterwards is a new wish and loads it.
        record.settings = ModelSettings()
        _, instance = await manager.ensure_loaded(record.id)
        assert instance.state == "ready"
        assert "last_load_failure" not in manager.load_support_fields(record)
    finally:
        await supervisor.aclose()


async def test_a_load_queued_behind_another_model_can_be_unloaded(
    config: Config,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
) -> None:
    """The neighbour of the finding above: no child and no lock to wait for, only the gate."""
    config.gateway.load_timeout_s = 120.0
    supervisor = fake_sup(config, fake_binary)
    slow = make_record(tmp_path, "slow", settings=ModelSettings(extra_flags="--fake-unhealthy"))
    waiting = make_record(tmp_path, "waiting")
    manager = managed(config, supervisor, slow)
    records: dict[str, ModelRecord] = {r.id: r for r in (slow, waiting)}
    manager.registry = StubRegistry(records)  # type: ignore[assignment]
    try:
        first = asyncio.create_task(manager.load(slow.id))
        assert await wait_for(lambda: bool(supervisor.child_pids()))
        second = asyncio.create_task(manager.load(waiting.id))
        assert await wait_for(lambda: waiting.id in manager._loading)
        assert await manager.unload(waiting.id) is True
        assert await manager.unload(slow.id) is True
        for load in (first, second):
            with pytest.raises(ModelLoadError, match="unloaded"):
                await load
        assert supervisor.list() == [] and launches(supervisor, waiting.id) == 0
        assert (await manager.load(waiting.id)).state == "ready"
    finally:
        await supervisor.aclose()


# ---------------------------------------------------------------------------
# Removing an engine
# ---------------------------------------------------------------------------


def _removal_that_meets(
    monkeypatch: pytest.MonkeyPatch, lib: Any, trouble: BaseException, *, locked_for: int
) -> list[str]:
    """The last check raises ``trouble``; moving the folder back fails ``locked_for`` times."""
    monkeypatch.setattr(library_module, "PUT_BACK_WAIT_S", 0.0)
    refuse, rename = lib._refuse_removal, Path.rename
    tries: list[str] = []

    def check(tag: str, *, gone: bool = False) -> None:
        if gone:
            lib.choose(k2())  # a listing meanwhile, which finds the build missing
            raise trouble
        refuse(tag, gone=gone)

    def held(self: Path, target: Any) -> Path:
        if ".removed-" in self.name:
            tries.append(self.name)
            if len(tries) <= locked_for:
                raise PermissionError(13, "used by another process")
        return rename(self, target)

    monkeypatch.setattr(lib, "_refuse_removal", check)
    monkeypatch.setattr(Path, "rename", held)
    return tries


@pytest.mark.parametrize("trouble", [EngineInUseError("pinned just now"), RuntimeError("db gone")])
def test_any_trouble_in_the_last_check_puts_the_engine_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trouble: Exception
) -> None:
    """Only one kind of refusal put the folder back, once, and the choices made while it
    was away were kept."""
    lib = library(tmp_path)
    install(lib, "b200", "k2-horizon")
    tries = _removal_that_meets(monkeypatch, lib, trouble, locked_for=3)
    with pytest.raises(type(trouble), match=str(trouble)):
        lib.remove("b200")
    assert len(tries) == 4
    assert {i.tag for i in lib.engines.installed()} == {"b100", "b200"}
    assert lib.choose(k2()).tag == "b200", "the model has its engine again"


def test_an_engine_that_cannot_be_put_back_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = library(tmp_path)
    install(lib, "b200", "k2-horizon")
    _removal_that_meets(monkeypatch, lib, RuntimeError("db gone"), locked_for=1000)
    with pytest.raises(EngineInUseError) as refused:
        lib.remove("b200")
    left = refused.value.details["leftovers"]
    assert left in refused.value.message and "db gone" in refused.value.message
    assert (lib.engines.engines_dir / left / "llama.dll").is_file(), "nothing was deleted"


def test_a_listing_reads_the_rules_once_for_all_its_refused_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each model that cannot be loaded read the rules file again: 90 ms while it was locked."""
    lib = library(tmp_path)
    reads: list[int] = []
    rules = lib.rules
    monkeypatch.setattr(lib, "rules", lambda: reads.append(1) or rules())
    memo: dict[Any, Any] = {}
    for _ in range(5):
        assert lib.suggestion(k2(), memo=memo) is not None
        assert lib.suggestion(qwen(), memo=memo) is None
    assert len(reads) == 1
