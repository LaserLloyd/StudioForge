"""Stopping a server while something is still in the database must not end the process hard.

2026-12-23: a test process died with an access violation. The shutdown closed every thread's SQLite
connection while the start-up scan was inside one. SQLite runs without the interpreter lock, so
that frees memory in use. The two programs below run outside this process, where such a death is
an exit code and not the end of the test run.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from studioforge import db as db_module
from studioforge.config import Config
from studioforge.core.registry import Registry, ScanStoppedError
from studioforge.db import Database
from studioforge.types import GgufMeta

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("program", "rounds"), [("db_close_race.py", 25), ("stop_during_scan.py", 8)]
)
def test_a_close_never_pulls_the_database_from_under_a_call(
    tmp_path: Path, program: str, rounds: int
) -> None:
    target = tmp_path / ("race.db" if program == "db_close_race.py" else "server")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    done = subprocess.run(
        [sys.executable, "-X", "faulthandler", str(ROOT / "tests/fixtures" / program)]
        + [str(target), str(rounds)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=240,
        check=False,
    )
    assert done.returncode == 0, (done.stdout + done.stderr)[-3000:]
    assert "ok:" in done.stdout


def test_a_call_that_does_not_end_keeps_its_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(db_module, "CLOSE_WAIT_S", 0.2)
    db = Database(tmp_path / "r.db")
    db.migrate()
    conn = db.connect()
    entered, leave = threading.Event(), threading.Event()

    def hold() -> None:
        with conn.busy:  # what a call into SQLite does for as long as it takes
            entered.set()
            leave.wait(10)

    thread = threading.Thread(target=hold)
    thread.start()
    assert entered.wait(5)
    db.close()
    leave.set()
    thread.join(5)
    assert conn.execute("SELECT 1").fetchone()[0] == 1, "it was closed under the call"
    conn.close()
    assert db.schema_version() > 0, "the database does not open again"


def test_a_close_waits_for_the_rows_too(tmp_path: Path) -> None:
    """``conn.execute(...)`` answered a plain cursor: its fetches held no lock."""
    db = Database(tmp_path / "r.db")
    db.migrate()
    conn = db.connect()
    conn.execute("CREATE TEMP TABLE t (n INTEGER)")
    for cursor in (
        conn.execute("SELECT 1"),
        conn.executemany("INSERT INTO temp.t VALUES (?)", [(1,), (2,)]),
        conn.executescript("SELECT 1;"),
        conn.cursor(),
    ):
        assert type(cursor) is db_module._Cursor
    fetching, rows = threading.Event(), []

    def slow(n: int) -> int:
        if n >= 2:  # ``execute`` computes the first row; the others are the fetch's work
            fetching.set()
        time.sleep(0.002)
        return n

    conn.create_function("slow", 1, slow)
    many = "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM c WHERE n < 200) "

    def read() -> None:
        rows.extend(conn.execute(many + "SELECT slow(n) FROM c").fetchall())

    thread = threading.Thread(target=read)
    thread.start()
    assert fetching.wait(5)
    db.close()
    thread.join(10)
    assert len(rows) == 200, "the read was cut off by the close"


@pytest.mark.parametrize("fails", [False, True])
def test_a_with_block_ends_under_the_lock(tmp_path: Path, fails: bool) -> None:
    """``with conn:`` commits or rolls back in C and calls no overridden method."""
    db = Database(tmp_path / "r.db")
    db.migrate()
    conn = db.connect()
    conn.execute("CREATE TABLE t (n INTEGER)")
    conn.isolation_level = "DEFERRED"
    held, leave, done = threading.Event(), threading.Event(), threading.Event()

    def hold() -> None:
        assert done.wait(5)
        with conn.busy:
            held.set()
            leave.wait(5)

    thread = threading.Thread(target=hold)
    thread.start()
    timer = threading.Timer(0.3, leave.set)
    started = 0.0
    try:
        with conn:
            conn.execute("INSERT INTO t VALUES (1)")
            done.set()
            assert held.wait(5)
            timer.start()
            started = time.monotonic()
            if fails:
                raise KeyError("x")
    except KeyError:
        pass
    assert time.monotonic() - started > 0.2, "it did not wait for the lock"
    thread.join(5)
    assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == (0 if fails else 1)
    db.close()


def test_a_stopped_scan_keeps_what_the_last_one_found(tmp_path: Path) -> None:
    library = tmp_path / "models"
    for index in range(20):
        file = library / "pub" / f"m{index}" / f"m{index}-Q4_K_M.gguf"
        file.parent.mkdir(parents=True)
        file.write_bytes(b"\0" * 64)
    config = Config(data_dir=tmp_path / "data")
    config.models.dir = library
    config.ensure_dirs()
    db = Database(config.db_path)
    db.migrate()
    reading, go_on = threading.Event(), threading.Event()
    go_on.set()

    def reader(path: Path, shards: Any = None) -> GgufMeta:
        reading.set()
        go_on.wait(10)
        return GgufMeta(architecture="llama", n_layer=1, n_embd=8, tensor_bytes=64)

    registry = Registry(config, db, meta_reader=reader)
    registry.scan()
    assert len(registry.all()) == 20
    reading.clear()
    go_on.clear()
    outcome: list[BaseException | None] = []

    def rescan() -> None:
        try:
            registry.scan(force=True)
            outcome.append(None)
        except BaseException as exc:  # noqa: BLE001 - looked at below
            outcome.append(exc)

    thread = threading.Thread(target=rescan)
    thread.start()
    assert reading.wait(5)
    stopper: list[bool] = []
    stop = threading.Thread(target=lambda: stopper.append(registry.stop_scan(timeout_s=10)))
    stop.start()
    while not registry._stop_scan.is_set():
        pass
    go_on.set()
    thread.join(10)
    stop.join(10)
    assert isinstance(outcome[0], ScanStoppedError) and stopper == [True]
    assert len(registry.all()) == 20
    registry.scan()
    assert len(registry.all()) == 20, "a later scan does not run normally"
    db.close()
