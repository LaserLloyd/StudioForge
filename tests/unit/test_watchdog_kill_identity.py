"""What the watchdog may kill, and what it may overwrite.

The fake processes and the port range that keeps them apart from everything else on
the machine come from ``test_watchdog``.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psutil
import pytest
import yaml

from studioforge.watchdog import server as wd_module
from studioforge.watchdog.server import ChildProcess, Watchdog

from .test_watchdog import PYTHON, Harness, build_mcp, call

LISTENER = """
import socket, sys
sock = socket.socket()
sock.bind(("127.0.0.1", int(sys.argv[1])))
sock.listen(5)
print("up", flush=True)
sys.stdin.read()
"""


@pytest.fixture(autouse=True)
def _no_sf_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("SF_"):
            monkeypatch.delenv(key, raising=False)


@pytest.fixture()
def harness(tmp_path: Path) -> Iterator[Harness]:
    instance = Harness(tmp_path)
    try:
        yield instance
    finally:
        instance.cleanup()


def start(harness: Harness, script: Path, *argv: str) -> subprocess.Popen[bytes]:
    proc = subprocess.Popen(
        [PYTHON, str(script), *argv],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    harness.children.append(proc)
    return proc


async def test_a_restart_never_kills_another_program_that_has_the_port(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1234 is LM Studio's default port too."""
    script = tmp_path / "other_llm_app.py"
    script.write_text(LISTENER, encoding="utf-8")
    stranger = start(harness, script, str(harness.server_port))
    assert stranger.stdout is not None and stranger.stdout.readline().strip() == b"up"

    monkeypatch.setattr(wd_module, "find_llama_children", lambda config: [])
    monkeypatch.setattr(Watchdog, "_spawn_main", lambda self, config: (None, [], "not in a test"))
    result = await Watchdog(harness.config_path).restart_server(confirm=True, timeout_s=1.0)

    assert stranger.poll() is None, "another program was killed"
    assert result["ok"] is False
    assert result["error"]["code"] == "port_in_use"
    assert str(stranger.pid) in result["error"]["message"]


async def test_a_child_whose_pid_changed_hands_is_left_alone(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Children are found together and killed one by one, up to 15 s each."""
    pid = harness.start_child("a-model", wd_module_port(harness))
    created = psutil.Process(pid).create_time()
    stale = ChildProcess(
        pid=pid, name="llama-server.exe", alias="gone", port=1, create_time=created - 60.0
    )
    monkeypatch.setattr(wd_module, "find_llama_children", lambda config: [stale])
    result = await Watchdog(harness.config_path).nuke_all_models(confirm=True)
    assert psutil.pid_exists(pid), "a process nobody meant was killed"
    assert result["killed"][0]["gone"] is True, "the one that was meant is gone"


def wd_module_port(harness: Harness) -> int:
    return harness.config.gateway.child_port_start + 1


def test_a_parent_that_cannot_be_looked_at_is_not_a_missing_parent(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server may run elevated or as a service; its models are not orphans."""
    binary = harness.config.engines_dir / "b1" / "llama-server.exe"
    child = ChildProcess(
        pid=111, name="llama-server.exe", alias="m", port=1, create_time=50.0, cmdline=[str(binary)]
    )

    class Fake:
        def __init__(self, pid: int) -> None:
            if pid != 111:
                raise psutil.AccessDenied(pid)

        def ppid(self) -> int:
            return 222

    monkeypatch.setattr(wd_module.psutil, "Process", Fake)
    root = os.path.normcase(os.path.normpath(str(harness.config.engines_dir.resolve())))
    state = wd_module.engine_orphan_state(child, root)
    assert state["under_engines_dir"] is True
    assert state["orphan"] is False


@pytest.mark.skipif(os.name != "nt", reason="Windows consoles")
def test_the_respawned_server_has_no_window(harness: Harness, tmp_path: Path) -> None:
    """Under a venv the real interpreter is the grandchild, so that is what is asked.

    With ``DETACHED_PROCESS`` it got a new console, on screen; closing it ended the
    server and every model.
    """
    out = tmp_path / "window.json"
    script = tmp_path / "ask.py"
    script.write_text(
        "import ctypes, json, subprocess, sys\n"
        "if len(sys.argv) == 2:\n"
        "    sys.exit(subprocess.call([sys.executable, __file__, sys.argv[1], 'child']))\n"
        "window = ctypes.windll.kernel32.GetConsoleWindow()\n"
        "open(sys.argv[1], 'w').write(json.dumps(window))\n",
        encoding="utf-8",
    )
    watchdog = Watchdog(harness.config_path, restart_command=[PYTHON, str(script), str(out)])
    pid, _argv, error = watchdog._spawn_main(harness.config)  # noqa: SLF001
    assert error is None and pid is not None
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline and not (out.is_file() and out.stat().st_size):
        time.sleep(0.05)
    assert json.loads(out.read_text(encoding="utf-8")) == 0


# ---------------------------------------------------------------------------
# config.yaml
# ---------------------------------------------------------------------------


async def test_a_config_that_is_not_utf8_is_reported_and_the_poll_survives(
    harness: Harness,
) -> None:
    text = harness.config_path.read_text(encoding="utf-8") + "\n# caf\u00e9\n"
    harness.config_path.write_bytes(text.encode("cp1252"))
    config, error = Watchdog(harness.config_path).load_config()
    assert error is not None and "UTF-8" in error
    assert config.source_path == harness.config_path


async def test_a_config_out_of_reach_is_never_replaced_by_defaults(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = yaml.safe_load(harness.config_path.read_text(encoding="utf-8"))
    raw["models"]["default_ttl_s"] = 4242
    harness.config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    before = harness.config_path.read_bytes()
    watchdog = harness.watchdog()
    server = build_mcp(watchdog)
    real = Path.read_text

    def held(self: Path, *args: Any, **kwargs: Any) -> str:
        if self == harness.config_path:
            raise PermissionError(13, "The process cannot access the file", str(self), 32)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", held)
    result = await call(server, "set_config", updates={"planner.headroom_fraction": 0.1})
    assert harness.config_path.read_bytes() == before
    assert result["ok"] is False


async def test_a_damaged_config_is_kept_when_a_new_one_is_written(harness: Harness) -> None:
    damaged = b"models: [unclosed\nserver: {port: 1\n"
    harness.config_path.write_bytes(damaged)
    server = build_mcp(harness.watchdog())
    result = await call(server, "set_config", updates={"planner.headroom_fraction": 0.1})
    assert result["ok"] is True
    kept = harness.config_path.with_name("config.yaml.broken")
    assert kept.read_bytes() == damaged


@pytest.mark.skipif(os.name != "nt", reason="Windows sharing rules")
async def test_a_reader_holding_the_config_for_a_moment_does_not_fail_the_write(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    handle = harness.config_path.open("rb")
    timer = threading.Timer(0.1, handle.close)
    real = wd_module.write_private

    def write_then_let_go(*args: Any) -> None:
        real(*args)
        timer.start()

    monkeypatch.setattr(wd_module, "write_private", write_then_let_go)
    monkeypatch.setattr(wd_module, "_keep_previous", lambda _target: None, raising=False)
    server = build_mcp(harness.watchdog())
    result = await call(server, "set_config", updates={"planner.headroom_fraction": 0.1})
    timer.join()
    assert result["ok"] is True, result


# ---------------------------------------------------------------------------
# The command that brings the server back
# ---------------------------------------------------------------------------


@pytest.mark.skipif(os.name != "nt", reason="the Windows split")
def test_a_restart_command_in_quotes_is_a_path(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SF_WATCHDOG_RESTART_CMD", r'"C:\Program Files\sf\run.exe" serve "a b"')
    argv = Watchdog(harness.config_path).restart_command(harness.config)
    assert argv == [r"C:\Program Files\sf\run.exe", "serve", "a b"]


async def test_nothing_is_killed_when_the_server_could_not_be_started_again(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = harness.start_app()

    async def no_systemctl(self: Watchdog, unit: str) -> tuple[bool, str]:
        return False, "not in a test"

    monkeypatch.setattr(Watchdog, "_systemctl_restart", no_systemctl)
    watchdog = Watchdog(harness.config_path, restart_command=["no-such-program", "serve"])
    result = await watchdog.restart_server(confirm=True, timeout_s=1.0)
    assert result["ok"] is False and "no-such-program" in result["error"]["message"]
    assert app.proc.poll() is None, "the running server was stopped for nothing"


async def test_the_models_of_another_install_on_this_machine_are_left_alone(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both have the default port range, and "Stop all models" of one ended the other's."""
    config = harness.config
    port = config.gateway.child_port_start + 1
    ours = str(config.engines_dir / "b1" / "llama-server.exe")
    theirs = str(harness.tmp_path / "other" / "engines" / "b1" / "llama-server.exe")
    table = [
        {"pid": 11, "name": "llama-server.exe", "create_time": 1.0, "cmdline": [ours]},
        {"pid": 12, "name": "llama-server.exe", "create_time": 1.0, "cmdline": [theirs]},
    ]
    for row in table:
        row["cmdline"] += ["--alias", "same-model", "--port", str(port)]  # type: ignore[operator]
    monkeypatch.setattr(wd_module, "_iter_processes", lambda: iter(table))
    monkeypatch.setattr(wd_module, "VRAM_SETTLE_S", 0.0)
    killed: list[int] = []
    monkeypatch.setattr(
        wd_module, "kill_process_tree", lambda pid, **_kw: (killed.append(pid), [pid])[1]
    )
    watchdog = Watchdog(harness.config_path)
    result = await watchdog.nuke_all_models(confirm=True)
    assert killed == [11]
    assert [row["pid"] for row in result["spared"]] == [12]
    killed.clear()
    await watchdog.kill_model("same-model")
    assert killed == [11]
