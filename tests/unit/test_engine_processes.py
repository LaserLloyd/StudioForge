"""Programs the engine manager runs, and the folders it moves about.

The "engines" are small Python programs behind a batch file (a shell script on
POSIX), because what is under test is a process that writes, hangs or is given up on.
"""

from __future__ import annotations

import asyncio
import errno
import os
import subprocess
import sys
import threading
import time
import zipfile
import zlib
from pathlib import Path
from typing import Any

import psutil
import pytest

from studioforge import server_control
from studioforge.config import Config
from studioforge.core import backend_bench, updater
from studioforge.core import engine as engine_module
from studioforge.core.engine import BIN_NAME, EngineError, EngineManager

windows_only = pytest.mark.skipif(os.name != "nt", reason="Windows behaviour")
PYTHON = getattr(sys, "_base_executable", None) or sys.executable
TAG = "b10425"


class NoGpus:
    def gpus(self) -> list[Any]:
        return []

    def cuda_driver_version(self) -> None:
        return None


@pytest.fixture
def manager(tmp_path: Path) -> EngineManager:
    config = Config(data_dir=tmp_path / "data")
    config.engine.smoke_test_timeout_s = 20
    config.models.dir = tmp_path / "models"
    config.ensure_dirs()
    return EngineManager(config, probe=NoGpus())


def program(tmp_path: Path, body: str) -> Path:
    """A file that can be started like an engine and runs ``body`` with its arguments."""
    script = tmp_path / "program.py"
    script.write_text(body, encoding="utf-8")
    if os.name == "nt":
        launcher = tmp_path / "program.bat"
        launcher.write_text(f'@"{PYTHON}" -u "{script}" %*\r\n', encoding="utf-8")
    else:
        launcher = tmp_path / "program.sh"
        launcher.write_text(f'#!/bin/sh\nexec "{PYTHON}" -u "{script}" "$@"\n', encoding="utf-8")
        launcher.chmod(0o755)
    return launcher


def installed(manager: EngineManager, tag: str) -> Path:
    folder = manager.engines_dir / tag
    folder.mkdir(parents=True)
    (folder / BIN_NAME).write_bytes(b"old " + tag.encode())
    return folder


SAY_PID = "import os, sys, time\nopen(sys.argv[-1], 'w').write(str(os.getpid()))\n"


def pid_in(path: Path) -> int | None:
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    return int(text) if text else None


async def pid_from(path: Path) -> int:
    for _ in range(400):
        pid = pid_in(path)
        if pid is not None:
            return pid
        await asyncio.sleep(0.05)
    raise AssertionError("the program did not start")


def gone(pid: int, within_s: float = 10.0) -> bool:
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        try:
            # Killed, but not yet collected by the event loop this wait is blocking (POSIX).
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                return True
        except psutil.NoSuchProcess:
            return True
        time.sleep(0.05)
    return False


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


async def test_an_engine_that_prints_a_very_long_line_passes_its_smoke_test(
    manager: EngineManager, tmp_path: Path
) -> None:
    """Nobody read on after 64 KiB without a line end, so it stopped at its next write."""
    binary = program(
        tmp_path,
        "import sys\n"
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        "sys.stderr.write('.' * 1_000_000); sys.stderr.flush()\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        self.send_response(200); self.end_headers()\n"
        '        self.wfile.write(b\'{"status": "ok"}\')\n'
        "    def log_message(self, *a): pass\n"
        "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
        "HTTPServer(('127.0.0.1', port), H).serve_forever()\n",
    )
    manager.config.engine.smoke_test_timeout_s = 10
    ok, detail = await manager._micro_load(binary, tmp_path / "m.gguf")  # noqa: SLF001
    assert ok, detail


async def test_a_build_survives_a_very_long_line(manager: EngineManager, tmp_path: Path) -> None:
    binary = program(tmp_path, "print('x' * 200_000)\nprint('[ 50%] done')\n")
    log_path = tmp_path / "build.log"
    code = await manager._run_logged(  # noqa: SLF001
        [str(binary)], cwd=None, log_path=log_path, phase="build", progress=None
    )
    assert code == 0
    assert "[ 50%] done" in log_path.read_text(encoding="utf-8")


async def test_a_missing_build_tool_is_named(manager: EngineManager, tmp_path: Path) -> None:
    with pytest.raises(EngineError, match="no-such-cmake"):
        await manager._run_logged(  # noqa: SLF001
            ["no-such-cmake"], cwd=None, log_path=tmp_path / "b.log", phase="build", progress=None
        )


async def test_a_build_step_never_waits_for_an_answer(
    manager: EngineManager, tmp_path: Path
) -> None:
    """git asks for a password when a repository does not exist."""
    binary = program(
        tmp_path,
        "import os, sys\nprint('asked', os.environ.get('GIT_TERMINAL_PROMPT'), sys.stdin.read())\n",
    )
    log_path = tmp_path / "b.log"
    async with asyncio.timeout(20):
        await manager._run_logged(  # noqa: SLF001
            [str(binary)], cwd=None, log_path=log_path, phase="clone", progress=None
        )
    assert "asked 0" in log_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Given up on
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("what", ["build", "capture", "bench"])
async def test_a_program_nobody_waits_for_any_more_is_ended(
    manager: EngineManager, tmp_path: Path, what: str
) -> None:
    binary = program(tmp_path, SAY_PID + "time.sleep(60)\n")
    said = tmp_path / "pid.txt"
    if what == "build":
        run = manager._run_logged(  # noqa: SLF001
            [str(binary), str(said)],
            cwd=None,
            log_path=tmp_path / "b.log",
            phase="build",
            progress=None,
        )
    elif what == "capture":
        run = manager._capture(binary, [str(said)])  # type: ignore[assignment]  # noqa: SLF001
    else:
        # Run without the batch file: a benchmark has no children of its own.
        run = backend_bench._spawn(  # type: ignore[assignment]  # noqa: SLF001
            [PYTHON, str(tmp_path / "program.py"), str(said)], 60.0
        )
    task = asyncio.ensure_future(run)
    pid = await pid_from(said)
    task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await task
        assert gone(pid), "it was left running"
    finally:
        if psutil.pid_exists(pid):
            psutil.Process(pid).kill()


@windows_only
def test_a_smoke_test_child_ends_with_a_server_that_is_killed(tmp_path: Path) -> None:
    """Killed from Task Manager in mid-test, it left a llama-server on the graphics card."""
    child = tmp_path / "child.py"
    child.write_text(SAY_PID + "time.sleep(60)\n", encoding="utf-8")
    said = tmp_path / "pid.txt"
    server = tmp_path / "server.py"
    server.write_text(
        "import site, subprocess, sys, time\n"
        # The base interpreter, so that the kill hits the server and not a venv's launcher. It
        # finds packages through PYTHONPATH, which runs no .pth file, and pywin32's is what makes
        # its DLLs loadable. A server in a venv has run it.
        "for folder in list(sys.path):\n"
        "    site.addsitedir(folder)\n"
        "from studioforge.core.engine import end_with_this_process\n"
        f"p = subprocess.Popen([{PYTHON!r}, {str(child)!r}, {str(said)!r}])\n"
        "end_with_this_process(p.pid)\n"
        "print('tied', flush=True)\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    proc = subprocess.Popen(
        [PYTHON, str(server)],
        stdout=subprocess.PIPE,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)},
    )
    assert proc.stdout is not None
    assert proc.stdout.readline().strip() == b"tied"
    pid = asyncio.run(pid_from(said))
    proc.kill()
    proc.wait(10)
    try:
        assert gone(pid), "the child outlived the server"
    finally:
        if psutil.pid_exists(pid):
            psutil.Process(pid).kill()


async def test_the_smoke_test_ties_its_child_to_the_server(
    manager: EngineManager, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tied: list[int] = []
    monkeypatch.setattr(engine_module, "end_with_this_process", tied.append)
    binary = program(tmp_path, "raise SystemExit(3)\n")
    ok, _detail = await manager._micro_load(binary, tmp_path / "m.gguf")  # noqa: SLF001
    assert not ok and len(tied) == 1


# ---------------------------------------------------------------------------
# Archives and folders
# ---------------------------------------------------------------------------


def damaged_zip(path: Path) -> Path:
    """Opens, and one member's compressed bytes are not a deflate stream."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(BIN_NAME, os.urandom(64) * 200)
    raw = bytearray(path.read_bytes())
    start = 30 + len(BIN_NAME)
    raw[start : start + 40] = b"\xff" * 40
    path.write_bytes(bytes(raw))
    with zipfile.ZipFile(path) as archive, pytest.raises(zlib.error):
        archive.testzip()
    return path


def test_a_damaged_archive_is_an_engine_error_and_is_not_kept(tmp_path: Path) -> None:
    """It is neither ``BadZipFile`` nor ``OSError``, so the kept copy failed every retry."""
    path = damaged_zip(tmp_path / "engine.zip")
    with pytest.raises(EngineError, match="engine.zip"):
        engine_module._verify_archive(path)  # noqa: SLF001
    size = path.stat().st_size
    assert engine_module._reuse_completed_download(path, size) is False  # noqa: SLF001
    assert not path.exists()


@windows_only
def test_a_scanner_in_the_new_files_does_not_fail_the_install(tmp_path: Path) -> None:
    staged = tmp_path / f"_{TAG}.new"
    staged.mkdir()
    (staged / BIN_NAME).write_bytes(b"new")
    held = (staged / BIN_NAME).open("rb")
    timer = threading.Timer(0.5, held.close)
    timer.start()
    try:
        engine_module._swap_engine_dir(staged, tmp_path / TAG)  # noqa: SLF001
    finally:
        timer.join()
    assert (tmp_path / TAG / BIN_NAME).read_bytes() == b"new"


async def test_a_large_archive_is_not_unpacked_on_the_event_loop(
    manager: EngineManager, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ten seconds of unpacking there were ten seconds without a token for anybody."""
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as out:
        out.writestr(BIN_NAME, b"new")
    packed = archive.read_bytes()
    on: dict[str, bool] = {}
    for name in ("_verify_archive", "extract_engine_archive", "_swap_engine_dir"):
        real = getattr(engine_module, name)

        def spy(*args: Any, _real: Any = real, _name: str = name) -> Any:
            on[_name] = threading.current_thread() is threading.main_thread()
            return _real(*args)

        monkeypatch.setattr(engine_module, name, spy)

    asset = engine_module.EngineAsset(
        tag=TAG,
        name="a.zip",
        url="https://example.invalid/a.zip",
        size_bytes=0,
        os_token="win",
        arch="x64",
        variant="cpu",
        needs_cudart=False,
        cudart_url=None,
    )

    async def assets(_tag: str) -> list[Any]:
        return [asset]

    async def download(_url: str, target: Path, *_args: Any, **_kwargs: Any) -> Path:
        await asyncio.to_thread(target.write_bytes, packed)
        return target

    async def smoke(_tag: str, _model: Any) -> Any:
        return engine_module._SmokeResult(True, "ok", version_ok=True)  # noqa: SLF001

    async def warm(_tag: str) -> None:
        return None

    monkeypatch.setattr(manager, "list_assets", assets)
    monkeypatch.setattr(manager, "select_asset", lambda *_a, **_k: asset)
    monkeypatch.setattr(manager, "_download", download)
    monkeypatch.setattr(manager, "_smoke", smoke)
    monkeypatch.setattr(manager, "_warm_flag_cache", warm)
    await manager.install(TAG)
    assert on == {
        "_verify_archive": False,
        "extract_engine_archive": False,
        "_swap_engine_dir": False,
    }


# ---------------------------------------------------------------------------
# The default build
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("failures", [2, 1000])
def test_a_default_that_cannot_be_read_just_now_is_still_the_default(
    manager: EngineManager, monkeypatch: pytest.MonkeyPatch, failures: int
) -> None:
    """Read as "none", the next load ran on the newest build instead."""
    for tag in ("b100", "b200"):
        installed(manager, tag)
    manager.set_active("b100")
    assert manager.active().tag == "b100"  # type: ignore[union-attr]
    real = Path.read_text
    left = [failures]

    def held(self: Path, *args: Any, **kwargs: Any) -> str:
        if self.name == "active.json" and left[0] > 0:
            left[0] -= 1
            raise PermissionError(errno.EACCES, "used by another process", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", held)
    found = manager.active()
    assert found is not None and found.tag == "b100"


@windows_only
def test_the_default_can_be_changed_while_somebody_reads_it(manager: EngineManager) -> None:
    installed(manager, "b100")
    installed(manager, "b200")
    manager.set_active("b100")
    held = (manager.engines_dir / "active.json").open("rb")
    timer = threading.Timer(0.1, held.close)
    timer.start()
    try:
        manager.set_active("b200")
    finally:
        timer.join()
    assert manager.active().tag == "b200"  # type: ignore[union-attr]


def test_a_library_drive_that_went_away_does_not_fail_the_smoke_test(
    manager: EngineManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    def away(self: Path) -> bool:
        raise OSError(errno.EINVAL, "A device which does not exist was specified", str(self))

    monkeypatch.setattr(Path, "is_file", away)
    monkeypatch.setattr(Path, "is_dir", away)
    assert manager.find_tiny_model() is None


# ---------------------------------------------------------------------------
# Source builds
# ---------------------------------------------------------------------------


def test_a_rebuild_replaces_the_folder_and_not_the_files_in_it(
    manager: EngineManager, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Written over in place, a running model's libraries changed under it."""
    dest = installed(manager, f"{TAG}-local")
    (dest / "libllama.so").write_bytes(b"old library")
    out = tmp_path / "build" / "bin"
    out.mkdir(parents=True)
    (out / BIN_NAME).write_bytes(b"new")
    (out / "libllama.so").write_bytes(b"new library")
    real = engine_module.shutil.copy2
    copied: list[Path] = []

    def full_disk(source: Path, target: Path) -> None:
        if copied:
            raise OSError(errno.ENOSPC, "no space left on device")
        copied.append(target)
        real(source, target)

    monkeypatch.setattr(engine_module.shutil, "copy2", full_disk)
    with pytest.raises(OSError, match="no space"):
        manager._install_built_binaries(tmp_path / "build", dest)  # noqa: SLF001
    assert (dest / BIN_NAME).read_bytes().startswith(b"old")
    assert (dest / "libllama.so").read_bytes() == b"old library"
    assert [p.name for p in manager.engines_dir.iterdir()] == [dest.name]

    monkeypatch.setattr(engine_module.shutil, "copy2", real)
    binary = manager._install_built_binaries(tmp_path / "build", dest)  # noqa: SLF001
    assert binary.read_bytes() == b"new"


async def test_a_rebuild_is_refused_while_a_model_runs_on_it(
    manager: EngineManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def must_not_run(*_args: Any, **_kwargs: Any) -> int:  # pragma: no cover
        raise AssertionError("a build was started")

    monkeypatch.setattr(manager, "_run_logged", must_not_run)
    manager.tag_in_use = lambda tag: ["vendor/Model"] if tag == f"{TAG}-local" else []
    with pytest.raises(EngineError, match="vendor/Model"):
        await manager.build_from_source(TAG, arches=["86"], backend="cuda")


# ---------------------------------------------------------------------------
# Replacing the server itself
# ---------------------------------------------------------------------------


def test_an_update_that_cannot_be_unpacked_leaves_no_release_behind(tmp_path: Path) -> None:
    """A half-empty folder was the newest release, so the rollback went to it."""
    config = Config(data_dir=tmp_path / "data")
    config.ensure_dirs()
    releases = config.data_dir / "releases"
    (releases / "1.0.0").mkdir(parents=True)
    archive = damaged_zip(tmp_path / "r.zip")
    with pytest.raises(zlib.error):
        updater._extract(archive, releases / "2.0.0")  # noqa: SLF001
    (releases / ".3.0.0.staging").mkdir()  # and what a crash in the middle leaves
    assert updater.Updater(config).installed_releases() == ["1.0.0"]


@windows_only
@pytest.mark.parametrize("how", ["restart", "start"])
def test_a_server_started_in_the_background_gets_no_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """DETACHED_PROCESS cancels CREATE_NO_WINDOW and gives the real interpreter below a
    venv's launcher a console on screen (seen; ``test_watchdog_kill_identity`` asks one)."""
    flags: list[int] = []

    def popen(_argv: Any, **kwargs: Any) -> Any:
        flags.append(kwargs["creationflags"])
        raise OSError("not in a test")

    monkeypatch.setattr(subprocess, "Popen", popen)
    config = Config(data_dir=tmp_path / "data")
    config.ensure_dirs()
    if how == "restart":
        assert updater.Updater(config)._respawn_detached() is False  # noqa: SLF001
    else:
        down = server_control.ServerStatus(False, "http://127.0.0.1:1")
        monkeypatch.setattr(server_control, "server_status", lambda *_a, **_k: down)
        with pytest.raises(server_control.CliError):
            server_control.start_server(config)
    assert len(flags) == 1
    assert flags[0] & subprocess.CREATE_NO_WINDOW
    assert not flags[0] & subprocess.DETACHED_PROCESS


@pytest.mark.parametrize("refusal", [psutil.AccessDenied(1), psutil.TimeoutExpired(1)])
def test_a_server_that_would_not_end_is_not_reported_as_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refusal: Exception
) -> None:
    class Stubborn:
        def __init__(self, _pid: int) -> None: ...

        def wait(self, timeout: float) -> None:
            raise psutil.TimeoutExpired(timeout)

        def terminate(self) -> None:
            raise refusal

    monkeypatch.setattr(psutil, "Process", Stubborn)
    monkeypatch.setattr(psutil, "pid_exists", lambda _pid: True)
    up = server_control.ServerStatus(True, "http://127.0.0.1:1", pid=4242)
    monkeypatch.setattr(server_control, "server_status", lambda *_a, **_k: up)
    with pytest.raises(server_control.CliError, match="still running"):
        server_control.stop_server(Config(data_dir=tmp_path), wait_s=0.0)


async def test_a_program_that_never_stops_printing_does_not_fill_the_memory(
    manager: EngineManager, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(engine_module, "CAPTURE_MAX_BYTES", 1000, raising=False)
    binary = program(tmp_path, "print('version: 1')\nfor _ in range(40): print('x' * 65536)\n")
    code, text = await manager._capture(binary, ["--version"])  # noqa: SLF001
    assert code == 0 and text.startswith("version: 1")
    assert len(text) == 1000


@pytest.mark.parametrize("back_up", [False, True])
def test_stopping_the_server_also_ends_a_watchdog_it_had_only_taken_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, back_up: bool
) -> None:
    """After a crash or a restart by the watchdog, ``server stop`` left it running."""
    ended: list[int] = []
    monkeypatch.setattr("studioforge.core.ports.find_watchdog_pids", lambda _config: [777])
    monkeypatch.setattr(engine_module, "kill_process_tree", ended.append)
    monkeypatch.setattr(psutil, "pid_exists", lambda _pid: False)
    answers = iter([True, False, back_up])

    def status(*_args: Any, **_kwargs: Any) -> server_control.ServerStatus:
        return server_control.ServerStatus(next(answers), "http://127.0.0.1:1", pid=4242)

    monkeypatch.setattr(server_control, "server_status", status)
    assert server_control.stop_server(Config(data_dir=tmp_path), wait_s=5.0) is True
    # A tray that brought the server back needs the watchdog again.
    assert ended == ([] if back_up else [777])


@windows_only
def test_an_engine_without_its_libraries_says_so_at_once(
    manager: EngineManager, tmp_path: Path
) -> None:
    """Started from the desktop, Windows put up a message box and the engine waited for
    somebody to click it: two minutes for ``--version``, ten for a load."""
    import ctypes

    # A real program whose DLL is not beside it, under a server started the ordinary way.
    binary = tmp_path / "alone" / BIN_NAME
    binary.parent.mkdir()
    binary.write_bytes(Path(PYTHON).read_bytes())
    system = os.environ["SYSTEMROOT"]
    env = {"SystemRoot": system, "PATH": rf"{system}\System32"}
    kernel32 = ctypes.windll.kernel32
    before = kernel32.SetErrorMode(0)
    try:
        EngineManager(manager.config, probe=NoGpus())
        proc = subprocess.Popen([str(binary), "--version"], env=env, cwd=binary.parent)
        try:
            assert proc.wait(10) & 0xFFFFFFFF == 0xC0000135  # STATUS_DLL_NOT_FOUND
        finally:
            proc.kill()
            proc.wait(10)
    finally:
        kernel32.SetErrorMode(before)
