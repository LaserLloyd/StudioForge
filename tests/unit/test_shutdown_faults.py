"""A stop or a restart that is asked for has to end, and end cleanly.

Each fault here was reproduced with a real ``studioforge serve`` first; these are
the parts of it that a unit test can hold on to.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import psutil
import pytest
from typer.testing import CliRunner

from studioforge import __main__ as entry
from studioforge import server_control
from studioforge.cli_client import CliError
from studioforge.config import Config
from studioforge.core import ports
from studioforge.core.instance_lock import InstanceLock


def config_at(tmp_path: Path, **server: Any) -> Config:
    return Config(
        data_dir=tmp_path / "data",
        server={"host": "127.0.0.1", "port": 1, **server},
        gui={"enabled": False},
        watchdog={"enabled": False},
    )


# --- the replacement of a self-restart ---------------------------------------


def test_a_replacement_waits_for_the_data_directory_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The old process closes its ports, then drains with the lock still held. The new
    one started in between and ran as a secondary for good: no idle unload, no
    downloads, no pinned models."""
    monkeypatch.setenv(ports.ENV_RESPAWN_PARENT_PID, str(os.getpid()))
    monkeypatch.setenv(ports.ENV_RESPAWN_WAIT_S, "20")
    monkeypatch.setattr(ports, "check_startup_ports", lambda _config: [])
    config = config_at(tmp_path)
    old = InstanceLock(config.data_dir)
    assert old.acquire()
    releaser = threading.Timer(0.6, old.release)
    releaser.start()
    try:
        started = time.monotonic()
        entry._preflight_ports(config)
        assert time.monotonic() - started >= 0.5
        mine = InstanceLock(config.data_dir)
        assert mine.acquire(), "it was free again, and is not kept by the check"
        mine.release()
    finally:
        releaser.join()


def test_an_ordinary_start_does_not_wait_for_the_data_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ports.ENV_RESPAWN_PARENT_PID, raising=False)
    monkeypatch.setattr(ports, "check_startup_ports", lambda _config: [])
    config = config_at(tmp_path)
    owner = InstanceLock(config.data_dir)
    assert owner.acquire()
    try:
        started = time.monotonic()
        entry._preflight_ports(config)
        assert time.monotonic() - started < 2.0
    finally:
        owner.release()


# --- the end of the process --------------------------------------------------

SERVE_WITH_A_STUCK_THREAD = """
import asyncio, sys, time
from studioforge import __main__ as entry

async def serve(config, *, open_gui=False):
    asyncio.get_running_loop().run_in_executor(None, time.sleep, float(sys.argv[1]))
    await asyncio.sleep(0.1)
    return 75

entry._serve = serve
entry.THREAD_GRACE_S = 0.5
sys.exit(asyncio.run(entry._serve_and_leave(None, open_gui=False)))
"""


@pytest.mark.parametrize("busy_s", [0.0, 60.0])
def test_a_busy_worker_thread_does_not_hold_the_exit(busy_s: float) -> None:
    """A tray that asked for a restart waits for this exit and reads its code."""
    done = subprocess.run(  # noqa: S603 - our own interpreter and script
        [sys.executable, "-c", SERVE_WITH_A_STUCK_THREAD, str(busy_s)],
        timeout=45,
        capture_output=True,
        check=False,
    )
    assert done.returncode == ports.EXIT_RESTART_REQUESTED, done.stderr.decode()


# --- ``studioforge server stop`` ---------------------------------------------


class Process:
    """A server that is still draining: every wait on it runs out."""

    def __init__(self, *, survives: bool = False) -> None:
        self.waits: list[float] = []
        self.terminated = False
        self.survives = survives

    def wait(self, timeout: float) -> None:
        self.waits.append(timeout)
        if not self.terminated or self.survives:
            raise psutil.TimeoutExpired(timeout)

    def terminate(self) -> None:
        self.terminated = True

    def is_running(self) -> bool:
        return self.survives or not self.terminated


@pytest.fixture()
def draining(monkeypatch: pytest.MonkeyPatch) -> Process:
    process = Process()
    status = server_control.ServerStatus(True, "http://127.0.0.1:1", 4242)
    monkeypatch.setattr(server_control, "server_status", lambda _config, **_kw: status)
    monkeypatch.setattr(psutil, "pid_exists", lambda _pid: True)
    monkeypatch.setattr(psutil, "Process", lambda _pid: process)
    return process


def test_a_stop_waits_as_long_as_the_server_drains(tmp_path: Path, draining: Process) -> None:
    """Both were 30 s, so a server with one long answer was always ended by force: its
    last usage numbers were lost and its watchdog stayed behind on its port."""
    config = config_at(tmp_path, drain_timeout_s=50)
    assert server_control.stop_server(config) is True
    assert draining.waits[0] == 50 + server_control.STOP_MARGIN_S


def test_a_stop_with_a_time_of_its_own_keeps_to_it(tmp_path: Path, draining: Process) -> None:
    assert server_control.stop_server(config_at(tmp_path), wait_s=2.0) is True
    assert draining.waits[0] == 2.0


def test_a_server_that_cannot_be_ended_is_not_reported_stopped(
    tmp_path: Path, draining: Process
) -> None:
    draining.survives = True
    with pytest.raises(CliError, match="is still running"):
        server_control.stop_server(config_at(tmp_path), wait_s=1.0)


@pytest.mark.parametrize(("args", "wanted"), [([], None), (["--wait", "30"], 30.0)])
def test_the_command_leaves_the_time_to_the_server_unless_it_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: list[str], wanted: float | None
) -> None:
    asked: list[Any] = []

    def stop(_config: Config, *, wait_s: float | None, client: Any) -> bool:
        asked.append(wait_s)
        return True

    monkeypatch.setattr(server_control, "stop_server", stop)
    monkeypatch.setenv("SF_DATA_DIR", str(tmp_path / "data"))
    path = tmp_path / "config.yaml"
    path.write_text("server: {port: 1}\n", encoding="utf-8")
    result = CliRunner().invoke(entry.app, ["server", "stop", "--config", str(path), *args])
    assert result.exit_code == 0, result.output
    assert asked == [wanted]
