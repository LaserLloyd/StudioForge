"""Start a server on a library that takes a while to scan, and stop it at once, many times.

Run as a program by ``tests/unit/test_db_close_race.py``, like ``db_close_race.py``: what it looks
for ends the process.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

#: Enough that the scan outlasts the whole shutdown, which closes the database last. The
#: scan asks the database about every file, so it is nearly always inside a call.
FILES = 4000


def main(root: Path, rounds: int) -> int:
    os.environ["SF_SECRETS_BACKEND"] = "file"
    os.environ["SF_NO_INSTALL_DISCOVERY"] = "1"
    os.environ["SF_FAKE_GPUS"] = '[{"index":0,"name":"fake","total_bytes":25769803776}]'
    from fastapi.testclient import TestClient

    from studioforge.api.app import build_state, create_app
    from studioforge.config import Config
    from studioforge.types import GgufMeta

    library = root / "models"
    for index in range(FILES):
        file = library / "pub" / f"m{index}-GGUF" / f"m{index}-Q4_K_M.gguf"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"\0" * 64)

    def reader(path: Path, shards: object = None) -> GgufMeta:
        return GgufMeta(architecture="llama", n_layer=1, n_embd=8, tensor_bytes=64)

    cut_short = 0
    scanning: list[bool] = []
    for index in range(rounds):
        config = Config(data_dir=root / "data")
        config.models.dir = library
        config.gpu.backend = "fake"
        config.engine.stub = True
        config.watchdog.enabled = False
        config.ensure_dirs()
        state = build_state(config)
        state.registry._meta_reader = reader
        close = state.db.close

        def watched_close(state: Any = state, close: Any = close) -> None:
            # A crash needs the close to fall into the microseconds of one call. That a
            # scan is still running at that moment is the fault itself, and is certain.
            scanning.append(state.registry._scan_lock.locked())
            close()

        state.db.close = watched_close
        app = create_app(config, state=state, start_background=True)
        started = time.monotonic()
        with TestClient(app, client=("127.0.0.1", 50000)) as client:
            client.get("/health")
            time.sleep(0.05 * (index % 4))
            cut_short += not app.state.boot.ready
        if time.monotonic() - started > 30:
            print("the stop took over 30 s")
            return 3
    if not cut_short:
        print("no round stopped the server during its scan")
        return 5
    if any(scanning) or len(scanning) != rounds:
        print(f"the database was closed under a running scan in {sum(scanning)} stops")
        return 6
    print(f"ok: {rounds} stops, {cut_short} of them during the boot")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), int(sys.argv[2])))
