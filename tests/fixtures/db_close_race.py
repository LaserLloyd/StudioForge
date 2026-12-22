"""Close the database while other threads are inside it, many times.

Run as a program by ``tests/unit/test_db_close_race.py``: the fault it looks for is an access
violation that takes the whole process with it, so it must not be the test process.
"""

from __future__ import annotations

import sqlite3
import sys
import threading
import time
from pathlib import Path

from studioforge.db import Database


def main(path: Path, rounds: int) -> int:
    db = Database(path)
    db.migrate()
    for index in range(400):
        db.save_model_settings(f"pub/model-{index}", {"ctx_size": index, "notes": "x" * 400})
    unexpected: list[str] = []
    for _ in range(rounds):
        stop = threading.Event()

        def use(work: int, stop: threading.Event = stop) -> None:
            while not stop.is_set():
                try:
                    if work == 0:
                        db.all_model_settings()
                    elif work == 1:
                        db.put_cached_meta(f"/m/{time.monotonic_ns()}", 1.0, 1, {"a": 1})
                    elif work == 2:
                        db.query("SELECT * FROM model_settings ORDER BY settings_json")
                    else:
                        with db.transaction() as conn:
                            conn.execute("DELETE FROM gguf_cache")
                except sqlite3.ProgrammingError:
                    pass  # "closed": what a caller may be told
                except Exception as exc:  # noqa: BLE001 - reported below
                    unexpected.append(f"{type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=use, args=(n % 4,), daemon=True) for n in range(8)]
        for thread in threads:
            thread.start()
        for _ in range(5):
            time.sleep(0.004)
            db.close()
        stop.set()
        for thread in threads:
            thread.join(20)
            if thread.is_alive():
                print("a thread hangs")
                return 3
        db.close()
    if unexpected:
        print("unexpected:", sorted(set(unexpected))[:5])
        return 2
    rows = Database(path).all_model_settings()
    print(f"ok: {rounds} rounds, {len(rows)} rows left")
    return 0 if len(rows) == 400 else 4


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), int(sys.argv[2])))
