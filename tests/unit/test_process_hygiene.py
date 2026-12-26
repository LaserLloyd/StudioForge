"""Processes StudioForge starts and stops, and the Windows corners around them.

Every process here is a small Python program started by the test itself, and every
kill path is given a process table that holds nothing but those (or a fake one).
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import psutil
import pytest

from studioforge import secure_files
from studioforge.config import Config, find_config_path
from studioforge.core import ports, vram_holders
from studioforge.core import supervisor as supervisor_module
from studioforge.core.supervisor import Supervisor, process_is_alive
from studioforge.testing import stub_llama_server
from studioforge.types import LoadPlan, ModelRecord, ModelSettings

windows_only = pytest.mark.skipif(os.name != "nt", reason="Windows behaviour")

#: One process per ``Popen``: a venv's ``python.exe`` runs the real one as its child.
PYTHON = getattr(sys, "_base_executable", None) or sys.executable
STUB = Path(stub_llama_server.__file__).resolve()


@pytest.fixture
def config(tmp_path: Path) -> Config:
    cfg = Config(data_dir=tmp_path / "data")
    cfg.gateway.child_port_start = 19470
    cfg.gateway.child_port_end = 19490
    cfg.gateway.load_timeout_s = 20.0
    cfg.gateway.health_poll_interval_s = 0.05
    cfg.gateway.max_restarts = 1
    cfg.gateway.restart_backoff_s = 0.05
    cfg.ensure_dirs()
    return cfg


@pytest.fixture
def sleeper() -> Iterator[Callable[[], subprocess.Popen[bytes]]]:
    """Starts processes that stand for "somebody else's program"; ends them afterwards."""
    started: list[subprocess.Popen[bytes]] = []

    def start(*argv: str) -> subprocess.Popen[bytes]:
        proc = subprocess.Popen(
            [PYTHON, "-c", "import sys; sys.stdin.read()", *argv],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        started.append(proc)
        return proc

    yield start
    for proc in started:
        proc.kill()
        proc.wait(10)


def child_script(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "engine" / "fake_llama_server.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


def supervisor_for(config: Config, script: Path) -> Supervisor:
    return Supervisor(config, resolve_binary=lambda _tag: script, launch_prefix=[PYTHON, "-u"])


def record_for(tmp_path: Path, model_id: str = "m") -> ModelRecord:
    path = tmp_path / "models" / "m.gguf"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF")
    return ModelRecord(id=model_id, name=model_id, path=path, settings=ModelSettings())


def plan_for(model_id: str = "m") -> LoadPlan:
    return LoadPlan(model_id=model_id, devices=[0], ctx_size=2048)


RUN_STUB = f"import runpy\nrunpy.run_path({str(STUB)!r}, run_name='__main__')\n"


async def until(predicate: Callable[[], bool], timeout: float = 20.0) -> bool:  # noqa: ASYNC109
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.05)
    return predicate()


# ---------------------------------------------------------------------------
# The supervisor
# ---------------------------------------------------------------------------


async def test_a_model_whose_log_cannot_be_opened_still_loads(
    config: Config, tmp_path: Path
) -> None:
    supervisor = supervisor_for(config, child_script(tmp_path, RUN_STUB))
    record = record_for(tmp_path)
    # A folder where the file belongs fails the same way a full disk or a file held
    # by another program does: an OSError out of open().
    supervisor._log_path_for(record.id).mkdir(parents=True)  # noqa: SLF001
    try:
        info = await supervisor.start(record, plan_for())
        assert info.state == "ready"
    finally:
        await supervisor.aclose()


async def test_the_pid_of_a_child_that_ended_unidentified_is_never_killed(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sleeper: Callable[[], subprocess.Popen[bytes]],
) -> None:
    """Its number may belong to another program by the time somebody presses Unload."""
    monkeypatch.setattr(supervisor_module, "process_create_time", lambda _pid: None)
    supervisor = supervisor_for(config, child_script(tmp_path, RUN_STUB))
    config.gateway.max_restarts = 0
    record = record_for(tmp_path)
    stranger = sleeper()
    try:
        info = await supervisor.start(record, plan_for())
        assert info.pid is not None
        psutil.Process(info.pid).kill()
        assert await until(lambda: info.state == "failed")
        info.pid = stranger.pid  # the number was handed out again
        await supervisor.stop(record.id)
        assert stranger.poll() is None, "an unrelated process was killed"
    finally:
        await supervisor.aclose()


@windows_only
async def test_a_child_is_identified_before_it_may_run(
    config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []
    real_time, real_resume = supervisor_module.process_create_time, Supervisor._resume

    def created(pid: int) -> float | None:
        order.append("identified")
        return real_time(pid)

    def resume(inst: Any, proc: Any) -> None:
        order.append("resumed")
        real_resume(inst, proc)

    monkeypatch.setattr(supervisor_module, "process_create_time", created)
    monkeypatch.setattr(Supervisor, "_resume", staticmethod(resume))
    supervisor = supervisor_for(config, child_script(tmp_path, RUN_STUB))
    if supervisor._job is None:  # noqa: SLF001
        pytest.skip("no job object here, so nothing is started suspended")
    try:
        await supervisor.start(record_for(tmp_path), plan_for())
        assert order == ["identified", "resumed"]
    finally:
        await supervisor.aclose()


def test_the_exit_sweep_spares_a_pid_that_changed_hands(
    monkeypatch: pytest.MonkeyPatch, sleeper: Callable[[], subprocess.Popen[bytes]]
) -> None:
    stranger, ours = sleeper(), sleeper()
    created = psutil.Process(ours.pid).create_time()
    monkeypatch.setattr(
        supervisor_module,
        "_TRACKED_PIDS",
        {stranger.pid: created - 3600.0, ours.pid: created},
    )
    supervisor_module._kill_tracked_pids()  # noqa: SLF001
    assert ours.wait(10) is not None
    assert stranger.poll() is None


@windows_only
async def test_a_model_never_opens_a_console_window(config: Config, tmp_path: Path) -> None:
    """Closing a window it shares or owns would end the model."""
    out = tmp_path / "console.json"
    script = child_script(
        tmp_path,
        "import ctypes, json\n"
        "k = ctypes.windll.kernel32\n"
        "pids = (ctypes.c_uint * 64)()\n"
        "n = k.GetConsoleProcessList(pids, 64)\n"
        f"open({str(out)!r}, 'w').write(json.dumps([k.GetConsoleWindow(), pids[:n]]))\n" + RUN_STUB,
    )
    supervisor = supervisor_for(config, script)
    try:
        await supervisor.start(record_for(tmp_path), plan_for())
        window, attached = json.loads(out.read_text(encoding="utf-8"))
        assert window == 0
        assert os.getpid() not in attached, "it shares the server's console"
    finally:
        await supervisor.aclose()


# ---------------------------------------------------------------------------
# icacls and the console's code page
# ---------------------------------------------------------------------------


@windows_only
def test_a_private_file_can_be_saved_below_a_folder_with_an_umlaut(tmp_path: Path) -> None:
    """0x81 (u-umlaut in code page 437 and 850) is unassigned in 1252, the ANSI one."""
    folder = tmp_path / "M\u00fcller \u00c9\u00c5"
    folder.mkdir()
    secure_files.write_private(folder / "config.yaml", "x: 1\n")
    assert (folder / "config.yaml").read_text(encoding="utf-8") == "x: 1\n"
    assert secure_files.is_owner_only(folder / "config.yaml") is not False


@windows_only
def test_an_account_name_with_an_umlaut_is_recognised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "\u65e5\u672c \u00fc.txt"
    target.write_text("x", encoding="utf-8")
    # What the tool prints for a character its code page lacks is a question mark.
    shown = str(target).encode("oem", "replace")
    line = shown + " HOST\\M\u00fcller:(F)\r\n\r\n".encode("oem")
    monkeypatch.setattr(secure_files.getpass, "getuser", lambda: "M\u00fcller")

    def fake_run(*_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(returncode=0, stdout=line)

    monkeypatch.setattr(secure_files.subprocess, "run", fake_run)
    assert secure_files.is_owner_only(target) is True


# ---------------------------------------------------------------------------
# Whose process is it
# ---------------------------------------------------------------------------


def test_a_model_whose_parent_cannot_be_looked_at_is_not_an_orphan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def denied(pid: int) -> Any:
        raise psutil.AccessDenied(pid)

    monkeypatch.setattr(vram_holders.psutil, "Process", denied)
    assert vram_holders._parent_state(222, 50.0).alive is True  # noqa: SLF001


def test_a_relative_config_is_read_from_the_folder_its_process_was_started_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two installs laid out alike both say ``data/config.yaml``; Stop ends only ours."""
    ours, other = tmp_path / "ours", tmp_path / "other"
    for root in (ours, other):
        (root / "data").mkdir(parents=True)
        (root / "data" / "config.yaml").write_text("{}\n", encoding="utf-8")

    class Fake:
        def __init__(self, pid: int, cwd: Path) -> None:
            argv = ["python", "-m", "studioforge.watchdog", "--config", "data/config.yaml"]
            self.info = {"pid": pid, "cmdline": argv}
            self._cwd = cwd

        def cwd(self) -> str:
            return str(self._cwd)

    monkeypatch.setattr(ports.psutil, "process_iter", lambda _a: [Fake(11, ours), Fake(12, other)])
    monkeypatch.chdir(ours)
    config = Config(data_dir=ours / "data")
    assert ports.find_watchdog_pids(config) == [11]


def test_a_config_named_by_a_relative_path_is_handed_on_as_a_full_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert find_config_path("data/config.yaml") == tmp_path / "data" / "config.yaml"


# ---------------------------------------------------------------------------
# The tray
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "answer",
    [b'HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n{"loaded": [', b"SSH-2.0-OpenSSH_9.5\r\n"],
    ids=["ended in the middle", "not a web server"],
)
def test_a_broken_answer_is_an_answer_the_tray_survives(config: Config, answer: bytes) -> None:
    """It ended the thread that watches the server, so a restart was the last one."""
    pytest.importorskip("pystray")
    from studioforge.tray.tray_app import HttpApiClient

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        config.server.host = "127.0.0.1"
        config.server.port = listener.getsockname()[1]

        def serve() -> None:
            connection, _peer = listener.accept()
            with connection:
                connection.recv(4096)
                connection.sendall(answer)

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        result = HttpApiClient(config).get("/api/status", timeout=5.0)
        thread.join(5.0)
    assert result.ok is False


def test_one_failing_step_does_not_end_the_trays_supervision(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("pystray")
    from studioforge.tray import tray_app

    monkeypatch.setattr(tray_app, "POLL_INTERVAL", 0.01)
    app = tray_app.TrayApp(config, create_icon=False)
    steps: list[int] = []

    def step() -> bool:
        steps.append(1)
        if len(steps) > 1:
            app._stop_event.set()  # noqa: SLF001
        raise RuntimeError("a surprise")

    monkeypatch.setattr(app, "_poll_unowned_locked", step)
    thread = threading.Thread(target=app._supervise, daemon=True)  # noqa: SLF001
    thread.start()
    thread.join(10.0)
    assert len(steps) == 2 and not thread.is_alive()


def test_a_watchdog_that_answers_slowly_while_the_server_is_down_is_adopted(
    config: Config,
) -> None:
    """After a crash the next start gave up on it and died on its port."""
    body = json.dumps({"watchdog_uptime_s": 5.0, "config_path": str(config.config_path)}).encode()

    class Slow(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            time.sleep(4.0)
            self.send_response(503)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    config.watchdog.port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        presence = ports.inspect_running_watchdog(config)
    finally:
        server.shutdown()
        server.server_close()
    assert presence.adoptable is True, presence.reason


@windows_only
def test_a_port_nobody_holds_is_explained_as_reserved() -> None:
    """Hyper-V takes ranges of ports; "quit whatever owns the port" had no answer to that."""
    conflict = ports.PortConflict(role="server", port=1234, host="0.0.0.0", setting="server.port")
    assert "excludedportrange" in conflict.message()


@windows_only
async def test_a_crash_is_noticed_and_cleaned_up_when_a_helper_outlives_it(
    config: Config, tmp_path: Path
) -> None:
    """The helper held the output pipe open, so the dead model stayed "ready" with it."""
    said = tmp_path / "helper.txt"
    helper = "import os, sys, time; open(sys.argv[1], 'a').write(f'{os.getpid()} '); time.sleep(90)"
    script = child_script(
        tmp_path,
        "import subprocess, sys\n"
        f"subprocess.Popen([{PYTHON!r}, '-c', {helper!r}, {str(said)!r}])\n" + RUN_STUB,
    )
    supervisor = supervisor_for(config, script)
    if supervisor._job is None:  # noqa: SLF001
        pytest.skip("no job object here")
    first: int | None = None
    try:
        info = await supervisor.start(record_for(tmp_path), plan_for())
        assert await until(lambda: said.is_file() and bool(said.read_text(encoding="utf-8")))
        first = int(said.read_text(encoding="utf-8").split()[0])
        crashed = info.pid
        assert crashed is not None
        psutil.Process(crashed).kill()
        assert await until(lambda: info.state == "ready" and info.pid != crashed)
        assert not process_is_alive(first), "the crashed model's helper is still there"
    finally:
        await supervisor.aclose()
        if first is not None and psutil.pid_exists(first):
            psutil.Process(first).kill()
