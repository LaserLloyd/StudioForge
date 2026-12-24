"""Somebody who was not there can find out why a model failed (D99).

The panel, ``GET /api/logs/models/{id}`` and ``sfctl logs`` show the same
remembered failure; a client cut off by a crash is told it was one; ``/health``
stops calling a crashed model loaded and an installed engine missing; and a
server that came up without a usable GPU finds it when it appears.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from studioforge.api import app as app_module
from studioforge.api import openai_routes
from studioforge.core import gpu as gpu_mod
from studioforge.core.doctor import DoctorReport, _check_gpu
from studioforge.core.gpu import AutoGpuProbe, NvmlGpuProbe
from studioforge.core.load_failure import LoadFailure
from studioforge.types import GB, GpuInfo, InstanceInfo
from tests.unit.test_gpu import FakeNvml
from tests.unit.test_supervisor import (  # noqa: F401 - the fixtures
    config,
    fake_binary,
    fake_sup,
    make_plan,
    make_record,
    wait_for,
)

OUTPUT = r"C:\Users\operator\src\ggml-backend.cpp:2518: GGML_ASSERT(x) failed"  # scrub-ok: fixture


@pytest.fixture(autouse=True)
def _own_ports(config: Any) -> None:  # noqa: F811
    """A port range per test process: the stubs of a second checkout's run answer to
    the same alias, and a slow child would be taken for healthy on their word."""
    config.gateway.child_port_start = 20_000 + (os.getpid() % 1000) * 10
    config.gateway.child_port_end = config.gateway.child_port_start + 9


def failure(model_id: str = "vendor/m", **kwargs: Any) -> LoadFailure:
    values: dict[str, Any] = {
        "model_id": model_id,
        "what": "exited with code 3221226505 during startup",
        "phase": "startup",
        "exit_code": 3221226505,
        "tail": ["0.00.1 I srv  init", OUTPUT],
        **kwargs,
    }
    return LoadFailure(**values)


# ---------------------------------------------------------------------------
# The model log route, the panel and sfctl
# ---------------------------------------------------------------------------


@pytest.fixture()
def api(config: Any) -> Any:  # noqa: F811
    config.gui.enabled = False
    config.watchdog.enabled = False
    state = app_module.build_state(config)
    return app_module.create_app(config, state=state, start_background=False)


def test_the_model_log_route_carries_the_last_failure_under_the_same_path_rule(api: Any) -> None:
    api.state.supervisor._failures["vendor/m"] = failure()
    admin = TestClient(api, client=("127.0.0.1", 5000))
    body = admin.get("/api/logs/models/vendor/m").json()
    assert body["last_failure"]["output"] == [OUTPUT]
    assert "aborted itself" in body["last_failure"]["summary"]
    assert body["last_failure"]["next_step"]

    stranger = TestClient(api, client=("192.168.1.50", 5000))
    body = stranger.get("/api/logs/models/vendor/m").json()
    assert body["redacted"] is True
    assert "operator" not in json.dumps(body)
    assert "GGML_ASSERT(x) failed" in body["last_failure"]["output"][0]

    assert admin.get("/api/logs/models/vendor/other").json()["last_failure"] is None


def test_the_panel_lists_failures_with_the_engines_own_words() -> None:
    from studioforge.gui.tabs import logs

    old = failure("vendor/old", at=1.0, recovered_at=2.0)
    new = failure("vendor/new", at=3.0)
    supervisor = SimpleNamespace(
        failures=lambda: [new, old], last_failure=lambda m: old if m == "vendor/old" else None
    )
    assert logs.failures_for(supervisor, None) == [new, old]
    assert logs.failures_for(supervisor, "vendor/old") == [old]
    assert logs.failures_for(supervisor, "vendor/none") == []
    assert logs.failures_for(None, None) == []
    text = logs.failure_text(old)
    assert "vendor/old" in text and OUTPUT in text and "A later start worked" in text


def test_sfctl_prints_the_failure_as_one_paragraph(monkeypatch: pytest.MonkeyPatch) -> None:
    # A separate distribution, tested from its source like test_companion.py does.
    source = Path(__file__).resolve().parents[2] / "packages" / "studioforge-companion" / "src"
    monkeypatch.syspath_prepend(str(source))
    from studioforge_companion.cli import _failure_line

    line = _failure_line(failure().to_dict())
    assert "last failure:" in line and "aborted itself" in line and OUTPUT in line


# ---------------------------------------------------------------------------
# A request whose model crashed under it
# ---------------------------------------------------------------------------


async def test_a_stream_cut_by_a_crash_says_so_and_when_to_come_back(
    config: Any,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
) -> None:
    supervisor = fake_sup(config, fake_binary)
    record = make_record(tmp_path)
    try:
        info = await supervisor.start(record, make_plan())

        class Dies:
            status_code = 200

            async def __aenter__(self) -> Dies:
                return self

            async def __aexit__(self, *_exc: object) -> None:
                return None

            async def aiter_raw(self) -> Any:
                yield b'data: {"delta":1}\n\n'
                supervisor._instances[record.id].proc.kill()  # type: ignore[union-attr]
                raise httpx.ReadError("")

        state = SimpleNamespace(
            supervisor=supervisor,
            config=config,
            client=SimpleNamespace(stream=lambda *_a, **_k: Dies()),
        )
        frames = [
            chunk
            async for chunk in openai_routes._stream_upstream(state, record, "http://x", {}, 0.0)
        ]
        error = json.loads(frames[-2].decode().removeprefix("data: "))["error"]
        assert "crashed and this answer is lost" in error["message"]
        assert error["studioforge"]["retry_after_s"] > 0
        assert frames[-1] == b"data: [DONE]\n\n"
        assert await wait_for(lambda: info.state == "ready" and info.restarts == 1)
        assert await supervisor.interruption(record.id, within_s=0.0) is None
    finally:
        await supervisor.aclose()
    assert await supervisor.interruption(record.id) == "unloaded"


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------


def test_a_model_that_crashed_for_good_is_not_reported_as_loaded() -> None:
    rows = [InstanceInfo(model_id=s, state=s) for s in ("ready", "loading", "failed")]
    assert app_module._resident_ids(rows) == ["ready", "loading"]


async def test_an_engine_installed_after_boot_is_noticed_without_a_restart() -> None:
    installed: list[Any] = []
    state = SimpleNamespace(
        engine_status={"ok": False, "tag": None, "error": "download failed"},
        engine_manager=SimpleNamespace(active=lambda: installed[0] if installed else None),
        planner=SimpleNamespace(probe=SimpleNamespace(list_gpus=lambda: [object()])),
        registry=SimpleNamespace(all=lambda: [object()]),
        boot=None,
    )
    before = await app_module._serving_readiness(state)
    assert before["can_serve"] is False and "download failed" in before["cannot_serve_reason"]
    installed.append(SimpleNamespace(tag="b1", variant="cuda", smoke_tested=True))
    after = await app_module._serving_readiness(state)
    assert after["can_serve"] is True and after["engine"]["tag"] == "b1"


async def test_health_names_a_card_that_stopped_answering() -> None:
    probe = SimpleNamespace(
        list_gpus=lambda: [SimpleNamespace(index=0)],
        dead_devices=[0],
        problems=["CUDA 0 is not answering: lost."],
    )
    state = SimpleNamespace(
        engine_status={"ok": True, "tag": "b1"},
        planner=SimpleNamespace(probe=probe),
        registry=SimpleNamespace(all=lambda: [object()]),
        boot=None,
    )
    body = await app_module._serving_readiness(state)
    assert body["can_serve"] is False and body["gpu_count"] == 0
    assert "CUDA 0 is not answering" in body["cannot_serve_reason"]
    assert body["gpu_problems"] == ["CUDA 0 is not answering: lost."]


# ---------------------------------------------------------------------------
# GPUs that come and go
# ---------------------------------------------------------------------------


@pytest.fixture()
def nvml(monkeypatch: pytest.MonkeyPatch) -> FakeNvml:
    fake = FakeNvml()
    monkeypatch.setattr(gpu_mod, "_load_nvml", lambda: fake)
    return fake


def _fail(*_args: Any) -> Any:
    raise RuntimeError("GPU is lost")


def test_a_driver_that_loads_after_the_server_is_found(
    nvml: FakeNvml, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_init = nvml.nvmlInit
    nvml.nvmlInit = _fail  # type: ignore[method-assign]
    probe = NvmlGpuProbe()
    assert probe.list_gpus() == []
    nvml.nvmlInit = real_init  # type: ignore[method-assign]
    assert probe.list_gpus() == [], "not on every call: only after the retry interval"
    monkeypatch.setattr(gpu_mod, "GPU_RETRY_S", 0.0)
    probe._retry_at = 0.0
    assert len(probe.list_gpus()) == 2


def test_auto_detection_looks_again_without_making_a_caller_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gpu_mod, "GPU_RETRY_S", 0.0)
    release = threading.Event()

    class Late:
        backend = "vulkan"
        calls = 0

        def list_gpus(self) -> list[GpuInfo]:
            self.calls += 1
            if self.calls == 1:
                return []
            release.wait(10)
            return [GpuInfo(index=0, name="card", total_bytes=GB, free_bytes=GB, used_bytes=0)]

        def shutdown(self) -> None:
            return None

    probe = AutoGpuProbe([Late()])  # type: ignore[list-item]
    assert probe.list_gpus() == []
    started = time.monotonic()
    assert probe.list_gpus() == [], "the second look runs behind this answer"
    assert time.monotonic() - started < 5.0
    release.set()
    deadline = time.monotonic() + 10
    while not probe.list_gpus() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert [g.name for g in probe.list_gpus()] == ["card"]


def test_a_card_that_stops_answering_is_listed_as_full_and_named_by_the_doctor(
    nvml: FakeNvml, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    probe = NvmlGpuProbe()
    healthy = probe.list_gpus()
    real_read = nvml.nvmlDeviceGetMemoryInfo
    nvml.nvmlDeviceGetMemoryInfo = (  # type: ignore[method-assign]
        lambda handle: _fail() if handle == 1 else real_read(handle)
    )
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            rows = probe.list_gpus()
    assert [r.name for r in rows] == [r.name for r in healthy]
    assert rows[1].free_bytes == 0 and rows[1].total_bytes == healthy[1].total_bytes
    assert rows[0].free_bytes == healthy[0].free_bytes, "the other card is untouched"
    assert probe.dead_devices == [1]

    report = DoctorReport()
    _check_gpu(report, probe)
    [finding] = [f for f in report.findings if f.check_id == "gpu.not_answering"]
    assert "CUDA 1" in finding.message and "GPU is lost" in finding.message and finding.fix

    nvml.nvmlDeviceGetMemoryInfo = real_read  # type: ignore[method-assign]
    monkeypatch.setattr(gpu_mod, "GPU_RETRY_S", 0.0)
    probe._retry_at = 0.0
    assert probe.list_gpus()[1].free_bytes > 0
    assert probe.problems == []


def test_one_dead_card_at_start_does_not_hide_the_others(nvml: FakeNvml) -> None:
    nvml.nvmlDeviceGetHandleByIndex = (  # type: ignore[method-assign]
        lambda index: _fail() if index == 0 else index
    )
    probe = NvmlGpuProbe()
    assert [g.index for g in probe.list_gpus()] == [1], "and keeps its CUDA number"
    assert probe.dead_devices == [0]


def test_a_card_that_vanishes_from_the_driver_is_reported(
    nvml: FakeNvml, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe = NvmlGpuProbe()
    assert len(probe.list_gpus()) == 2
    monkeypatch.setattr(gpu_mod, "GPU_RETRY_S", 0.0)
    nvml.count = 1
    real_read = nvml.nvmlDeviceGetMemoryInfo
    nvml.nvmlDeviceGetMemoryInfo = _fail  # type: ignore[method-assign]
    probe.list_gpus()
    nvml.nvmlDeviceGetMemoryInfo = real_read  # type: ignore[method-assign]
    probe._retry_at = 0.0
    assert len(probe.list_gpus()) == 1
    assert "it listed 2 earlier" in " ".join(probe.problems)


async def test_the_reprobe_button_really_looks_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """It repainted the remembered answer and said "re-probed"."""
    from studioforge.gui.tabs import setup

    calls: list[str] = []
    notes: list[str] = []
    probe = SimpleNamespace(
        shutdown=lambda: calls.append("shutdown"),
        list_gpus=lambda: calls.append("list") or [object()],
    )
    monkeypatch.setattr(setup.ui, "notify", lambda text, **_kw: notes.append(text))
    assert await setup._reprobe_gpus(SimpleNamespace(probe=probe)) == 1  # type: ignore[arg-type]
    assert calls == ["shutdown", "list"]
    assert notes == ["Found 1 graphics card"]
