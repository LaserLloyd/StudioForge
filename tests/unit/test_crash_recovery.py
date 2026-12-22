"""A model server that crashes comes back by itself, or says plainly why not (D99).

Incident, 2026-12-22: a child died loading with ``0xC0000409`` on
``GGML_ASSERT(sched->context_buffer != NULL)`` -- the engine could not get system
memory -- and the caller got a 502 whose only explanation was "exited with code
3221226505" above fourteen lines of start-up banner. "ggml_assert" is a transient
marker, so the failure reached the eviction retry, found nothing to evict on its
card and was given up on. The caller's own next request loaded the model.

The children here are the stub llama-server exiting with a chosen code.
"""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path

import psutil
import pytest

from studioforge.config import Config
from studioforge.core import supervisor as supervisor_module
from studioforge.core.load_failure import (
    exit_code_words,
    is_crash_exit,
    relevant_lines,
    short_failure_text,
)
from studioforge.core.manager import ModelManager, startup_crash
from studioforge.core.supervisor import Supervisor, tail_lines
from studioforge.errors import ModelLoadError
from studioforge.types import ModelRecord, ModelSettings
from tests.unit.test_load_retry import StubPlanner, StubRegistry
from tests.unit.test_supervisor import (  # noqa: F401 - the fixtures
    config,
    fake_binary,
    fake_sup,
    make_plan,
    make_record,
    wait_for,
)

ABORT = 0xC0000409 if os.name == "nt" else -6
ASSERT_LINE = "ggml-backend.cpp:2518: GGML_ASSERT(sched->context_buffer != NULL) failed"

INCIDENT_TAIL = [
    "0.00.217.854 I srv  llama_server: initializing ...",
    "0.00.817.702 W load: control-looking token:     50 '<|x|>' was not control-type; "
    "this is probably a bug in the model. its type will be overridden",
    "0.13.869.914 I cmn          init: llama threadpool init, n_threads = 12",
    "D:/a/llama.cpp/ggml/src/ggml-backend.cpp:2518: "
    "GGML_ASSERT(sched->context_buffer != NULL) failed",
]


@pytest.fixture(autouse=True)
def _own_ports(config: Config) -> None:  # noqa: F811
    """A port range per test process: the stubs of a second checkout's run answer to
    the same alias, and a slow child would be taken for healthy on their word."""
    config.gateway.child_port_start = 20_000 + (os.getpid() % 1000) * 10
    config.gateway.child_port_end = config.gateway.child_port_start + 9


@pytest.fixture(autouse=True)
def _short_settle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(supervisor_module, "VRAM_SETTLE_S", 0.05)


def crashing(
    tmp_path: Path,
    *,
    code: int = ABORT,
    stderr: str = ASSERT_LINE,
    once: Path | None = None,
) -> ModelRecord:
    flags = f"--fake-exit-code {code} --fake-exit-stderr '{stderr}'"
    if once is not None:
        flags += f" --fake-exit-once {once.as_posix()}"
    return make_record(tmp_path, settings=ModelSettings(extra_flags=flags))


def managed(cfg: Config, supervisor: Supervisor, record: ModelRecord) -> ModelManager:
    return ModelManager(
        cfg,
        registry=StubRegistry({record.id: record}),  # type: ignore[arg-type]
        planner=StubPlanner(),  # type: ignore[arg-type]
        supervisor=supervisor,
        db=None,  # type: ignore[arg-type]
    )


def launches(supervisor: Supervisor, model_id: str) -> int:
    lines = supervisor.tail_log(model_id, 2000)
    return sum(line.startswith("=== studioforge launch:") for line in lines)


# ---------------------------------------------------------------------------
# The crash while loading
# ---------------------------------------------------------------------------


async def test_a_crash_while_loading_is_retried_once_and_the_caller_never_knows(
    config: Config,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
) -> None:
    """The incident: the same load, tried again by the server instead of by the caller."""
    supervisor = fake_sup(config, fake_binary)
    record = crashing(tmp_path, once=tmp_path / "crashed.marker")
    manager = managed(config, supervisor, record)
    try:
        instance = await manager.load(record.id)
        assert instance.state == "ready"
        assert launches(supervisor, record.id) == 2
        assert manager.planner.calls == 1, "the same plan, not a new one"  # type: ignore[attr-defined]
        failure = supervisor.last_failure(record.id)
        assert failure is not None and failure.exit_code == ABORT
        assert failure.recovered_at is not None
        assert "last_load_failure" not in manager.load_support_fields(record)
    finally:
        await supervisor.aclose()


async def test_a_second_crash_is_final_and_the_message_says_everything(
    config: Config,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
) -> None:
    supervisor = fake_sup(config, fake_binary)
    record = crashing(tmp_path)
    manager = managed(config, supervisor, record)
    try:
        with pytest.raises(ModelLoadError) as excinfo:
            await manager.load(record.id)
        assert launches(supervisor, record.id) == 2, "one retry, never a loop"
    finally:
        await supervisor.aclose()

    first_line = excinfo.value.message.splitlines()[0]
    assert f"exited with code {ABORT} during startup" in first_line
    assert "aborted itself" in first_line
    assert "tried twice" in first_line
    assert "ran short of memory" in first_line, "the assertion names a failed system allocation"
    assert "load it again" in first_line, "and what to do next"
    details = excinfo.value.details
    assert details["retried"] is True
    assert details["relevant_output"] == [ASSERT_LINE]

    listed = manager.load_support_fields(record)["last_load_failure"]
    assert listed["exit_code"] == ABORT
    assert listed["retried"] is True
    assert "GGML_ASSERT" not in str(listed), "engine output stays off the open listing (D66)"
    # Nothing is left behind: not the instance, not its port.
    assert supervisor.list() == []
    assert supervisor._ports_in_use == set()


@pytest.mark.parametrize(
    ("code", "stderr"),
    [
        (1, "error: failed to load model"),
        (ABORT, "error: unknown argument: --bogus"),
        (ABORT, "llama_model_load: unknown model architecture: 'nonsense'"),
        (ABORT, "cudaMalloc failed: out of memory|GGML_ASSERT(buffer) failed"),
        (1, "GGML_ASSERT: unknown argument"),
    ],
)
async def test_what_would_fail_the_same_way_again_is_not_retried(
    config: Config,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
    code: int,
    stderr: str,
) -> None:
    supervisor = fake_sup(config, fake_binary)
    record = crashing(tmp_path, code=code, stderr=stderr)
    manager = managed(config, supervisor, record)
    try:
        with pytest.raises(Exception) as excinfo:  # noqa: B017, PT011 - 400 or 502, by cause
            await manager.load(record.id)
        assert launches(supervisor, record.id) == 1
        assert "tried twice" not in str(excinfo.value)
    finally:
        await supervisor.aclose()


async def test_an_unload_during_the_pause_before_the_second_try_cancels_it(
    config: Config,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(supervisor_module, "VRAM_SETTLE_S", 1.0)
    supervisor = fake_sup(config, fake_binary)
    record = crashing(tmp_path)
    manager = managed(config, supervisor, record)
    try:
        load = asyncio.create_task(manager.load(record.id))
        assert await wait_for(lambda: record.id in manager._crash_retries)
        assert await manager.unload(record.id) is True
        with pytest.raises(ModelLoadError):
            await load
        assert launches(supervisor, record.id) == 1
    finally:
        await supervisor.aclose()


# ---------------------------------------------------------------------------
# The crash while serving
# ---------------------------------------------------------------------------


async def test_a_model_given_up_on_keeps_its_reason_and_the_next_request_brings_it_back(
    config: Config,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
) -> None:
    config.gateway.max_restarts = 0
    supervisor = fake_sup(config, fake_binary)
    once = tmp_path / "crashed.marker"
    record = make_record(
        tmp_path,
        settings=ModelSettings(
            extra_flags=f"--fake-crash-after 1.0 --fake-crash-once {once.as_posix()}"
        ),
    )
    manager = managed(config, supervisor, record)
    try:
        await manager.load(record.id)
        assert await wait_for(lambda: supervisor.list()[0].state == "failed")

        down = supervisor.list()[0]
        assert "while it was serving" in (down.last_error or "")
        assert supervisor._ports_in_use == set(), "a dead model holds no port"
        assert supervisor.child_pids() == set(), "its pid may be somebody else's by now"
        listed = manager.load_support_fields(record)["last_load_failure"]
        assert listed["exit_code"] == 9
        assert "while it was serving" in listed["message"]

        _record, instance = await manager.ensure_loaded(record.id)
        assert instance.state == "ready"
        assert instance.port == config.gateway.child_port_start
        assert supervisor._ports_in_use == {instance.port}
        assert "last_load_failure" not in manager.load_support_fields(record)
    finally:
        await supervisor.aclose()


async def test_a_crash_after_a_stable_run_does_not_count_towards_giving_up(
    config: Config,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """max_restarts stops a loop; it is not a lifetime allowance for a pinned model."""
    monkeypatch.setattr(supervisor_module, "STABLE_RUN_S", 0.0)
    config.gateway.max_restarts = 1
    supervisor = fake_sup(config, fake_binary)
    record = make_record(tmp_path, settings=ModelSettings(extra_flags="--fake-crash-after 0.8"))
    try:
        info = await supervisor.start(record, make_plan())
        assert await wait_for(lambda: info.restarts >= 3, timeout=30.0)
        assert info.state != "failed"
    finally:
        await supervisor.aclose()


# ---------------------------------------------------------------------------
# Unload and shutdown while a load is in progress
# ---------------------------------------------------------------------------


async def test_an_unload_does_not_wait_out_a_load_in_progress(
    config: Config,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
) -> None:
    """A child that never becomes healthy held its unload for gateway.load_timeout_s."""
    config.gateway.load_timeout_s = 120.0
    supervisor = fake_sup(config, fake_binary)
    record = make_record(tmp_path, settings=ModelSettings(extra_flags="--fake-unhealthy"))
    manager = managed(config, supervisor, record)
    try:
        load = asyncio.create_task(manager.load(record.id))
        assert await wait_for(
            lambda: any(i.pid is not None and i.state == "loading" for i in supervisor.list())
        )
        pid = supervisor.list()[0].pid
        assert pid is not None
        started = time.monotonic()
        assert await manager.unload(record.id) is True
        assert time.monotonic() - started < 30.0
        with pytest.raises(ModelLoadError, match="unloaded while it was still loading"):
            await load
        assert not psutil.pid_exists(pid)
        assert supervisor.list() == []
        assert "last_load_failure" not in manager.load_support_fields(record), "nothing failed"
    finally:
        await supervisor.aclose()


async def test_nothing_starts_once_the_supervisor_is_closing(
    config: Config,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
) -> None:
    """A load queued behind another one must not start a child into a shutdown."""
    supervisor = fake_sup(config, fake_binary)
    record = make_record(tmp_path)
    await supervisor.aclose()
    with pytest.raises(ModelLoadError, match="shutting down"):
        await supervisor.start(record, make_plan())
    assert supervisor.list() == []


async def test_a_failed_start_whose_child_will_not_die_is_not_forgotten(
    config: Config,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config.gateway.load_timeout_s = 0.5
    monkeypatch.setattr(supervisor_module, "UNLOAD_SETTLE_S", 0.2)
    supervisor = fake_sup(config, fake_binary)
    record = make_record(tmp_path, settings=ModelSettings(extra_flags="--fake-unhealthy"))
    real_kill = supervisor_module.kill_process_tree
    monkeypatch.setattr(supervisor_module, "kill_process_tree", lambda *_a, **_k: None)
    try:
        with pytest.raises(ModelLoadError):
            await supervisor.start(record, make_plan())
        [survivor] = supervisor.list()
        assert survivor.state == "failed"
        assert "still running" in (survivor.last_error or "")
        assert survivor.pid in supervisor.child_pids()
        with pytest.raises(ModelLoadError, match="still running"):
            await supervisor.start(record, make_plan())

        monkeypatch.setattr(supervisor_module, "kill_process_tree", real_kill)
        await supervisor.stop(record.id)
        assert supervisor.list() == []
    finally:
        monkeypatch.setattr(supervisor_module, "kill_process_tree", real_kill)
        await supervisor.aclose()


# ---------------------------------------------------------------------------
# The words
# ---------------------------------------------------------------------------


def test_exit_codes_are_said_in_words() -> None:
    assert exit_code_words(3221226505) == (
        "0xC0000409: the engine aborted itself, usually after a failed internal check"
    )
    assert "DLL" in str(exit_code_words(0xC0000135))
    assert exit_code_words(0xC0DEDEAD) == "0xC0DEDEAD: the engine crashed"
    assert str(exit_code_words(-11)).startswith("SIGSEGV: ")
    assert exit_code_words(1) is None


@pytest.mark.parametrize(
    ("code", "crash"),
    [
        (0xC0000409, True),
        (0xC0000005, True),
        (0xC0000135, False),  # a missing DLL is missing the second time too
        (0xC000013A, False),  # Ctrl+C
        (-11, True),
        (-9, False),  # the out-of-memory killer, or a person
        (-15, False),
        (1, False),
        (0, False),
        (None, False),
    ],
)
def test_which_exits_are_crashes(code: int | None, crash: bool) -> None:
    assert is_crash_exit(code) is crash


def test_a_plain_exit_code_with_a_failed_assertion_is_a_crash() -> None:
    assert is_crash_exit(3, ["GGML_ASSERT(x) failed"])
    assert startup_crash({"exit_code": 3221226505, "stderr": INCIDENT_TAIL})
    assert not startup_crash({"stderr": INCIDENT_TAIL}), "no exit code: it never exited"


def test_the_line_that_matters_is_found_among_the_banner() -> None:
    assert relevant_lines(INCIDENT_TAIL) == [INCIDENT_TAIL[-1]]
    assert relevant_lines(["loading", "still loading", ""]) == ["still loading"]
    many = [f"error {i}" for i in range(9)]
    assert relevant_lines(many) == ["error 0", "error 6", "error 7", "error 8"]


def test_a_card_shows_the_reason_and_not_the_banner() -> None:
    message = "llama-server for 'm' crashed. Last output:\n" + "\n".join(INCIDENT_TAIL)
    assert short_failure_text(message) == f"llama-server for 'm' crashed.\n{INCIDENT_TAIL[-1]}"
    assert short_failure_text("plain") == "plain"
    assert short_failure_text(None) == ""


# ---------------------------------------------------------------------------
# The model's own log
# ---------------------------------------------------------------------------


async def test_the_models_log_says_when_it_started_and_how_it_ended(
    config: Config,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
) -> None:
    supervisor = fake_sup(config, fake_binary)
    record = crashing(tmp_path)
    try:
        with pytest.raises(ModelLoadError):
            await supervisor.start(record, make_plan())
        lines = supervisor.tail_log(record.id)
    finally:
        await supervisor.aclose()
    assert any(line.startswith("=== studioforge started pid ") for line in lines)
    assert f"code {ABORT}" in lines[-1] and "aborted itself" in lines[-1]


async def test_a_large_model_log_is_rotated_before_the_next_start(
    config: Config,  # noqa: F811
    tmp_path: Path,
    fake_binary: Path,  # noqa: F811
) -> None:
    """Model logs were never rotated: one had reached 275 MB."""
    config.logging.file_max_mb = 1
    config.logging.file_backups = 1
    supervisor = fake_sup(config, fake_binary)
    record = make_record(tmp_path)
    path = supervisor._log_path_for(record.id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"old line\n" * 150_000)
    try:
        await supervisor.start(record, make_plan())
        assert "old line" not in path.read_text(encoding="utf-8")
        assert supervisor.tail_log(record.id, 200)[0] == "old line", "the tail reaches back"
        assert len(list(path.parent.glob(f"{path.stem}.*{path.suffix}"))) == 1
    finally:
        await supervisor.aclose()


@pytest.mark.parametrize("n", [1, 3, 5000])
@pytest.mark.parametrize("ending", ["\n", ""])
def test_a_tail_read_from_the_end_is_the_same_tail(tmp_path: Path, n: int, ending: str) -> None:
    lines = [f"line {i} \u00e9\u6f22" * (i % 7 + 1) for i in range(12_000)]
    path = tmp_path / "big.log"
    path.write_bytes(("\n".join(lines) + ending).encode("utf-8"))
    assert tail_lines(path, n) == lines[-n:]


def test_the_tail_of_an_empty_file_is_empty(tmp_path: Path) -> None:
    path = tmp_path / "empty.log"
    path.write_bytes(b"")
    assert tail_lines(path, 10) == []
