# SPDX-License-Identifier: MIT-0
"""Stop the broker while its measuring loop and its API are writing, many times.

Run as a program by ``tests/unit/test_broker_observe.py``: the fault it looks for is an access
violation that takes the whole process with it, so it must not be the test process.
"""

from __future__ import annotations

import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Any

from tests.unit.test_broker_observe import POLICY, make_app

from studioforge.broker.api import BASE, Call
from studioforge.broker.model import Caller
from studioforge.broker.store import BrokerStore, StoreError
from studioforge.core.broker_runtime import DB_FILE, BrokerRuntime

OWNER = Caller("local", "admin")


def slow_down(save_takes_s: float) -> None:
    """Every save takes this long, as on a busy disk."""
    save = BrokerStore.save

    def slowly(self: BrokerStore, snapshot: Any) -> None:
        save(self, snapshot)
        time.sleep(save_takes_s)

    BrokerStore.save = slowly  # type: ignore[method-assign]


def main(folder: Path, rounds: int, save_takes_s: float) -> int:
    app = make_app(folder, policy=POLICY)
    unexpected: list[str] = []
    writes = 0
    for number in range(rounds):
        runtime = BrokerRuntime(app.state, reader=app.state.broker._reader)
        runtime._pause_s = lambda: 0.0  # type: ignore[method-assign]
        stop = threading.Event()

        def use(
            work: int,
            number: int = number,
            runtime: BrokerRuntime = runtime,
            stop: threading.Event = stop,
        ) -> None:
            nonlocal writes
            while not stop.is_set():
                body = {"present": True} if work else {"default_priority": 1 + number % 2}
                path = f"{BASE}/presence" if work else f"{BASE}/tenants/bench"
                try:
                    reply = runtime.api.handle(
                        Call("PUT" if work else "PATCH", path, OWNER, {}, {}, body, "loopback")
                    )
                    runtime.service.audit_lines(5)
                    writes += reply.status == 200
                except StoreError:
                    pass  # "closed": what a late caller may be told
                except Exception as exc:  # noqa: BLE001 - reported below
                    unexpected.append(f"{type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=use, args=(n % 2,), daemon=True) for n in range(4)]
        runtime.start()
        for thread in threads:
            thread.start()
        time.sleep(0.01 + 0.001 * (number % 17) + 5 * save_takes_s)
        runtime._stop()  # under full load, as a server that ends does it
        try:
            runtime._db.execute("SELECT 1")
            unexpected.append("the database is still open")
        except sqlite3.ProgrammingError:
            pass
        stop.set()
        for thread in threads:
            thread.join(20)
            if thread.is_alive():
                print("a thread hangs")
                return 3
    check = sqlite3.connect(folder / "data" / DB_FILE)
    intact = check.execute("PRAGMA integrity_check").fetchone()[0]
    if unexpected or intact != "ok" or not writes:
        print("unexpected:", sorted(set(unexpected))[:5], intact, writes)
        return 2
    print(f"ok: {rounds} rounds, {writes} writes")
    return 0


if __name__ == "__main__":
    slow_down(float(sys.argv[3]))
    sys.exit(main(Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])))
