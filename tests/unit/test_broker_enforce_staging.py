# SPDX-License-Identifier: MIT-0
"""The enforcing broker with everything real but the cards and the engine (D112, D85).

The whole boot, the real planner and supervisor, stub ``llama-server`` children as processes of
their own, and the broker's own thread on real time. Nothing touches a GPU or a live port.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psutil
from fastapi.testclient import TestClient

from tests.unit.test_lease_instances_staging import (
    LOOPBACK,
    MESSAGES,
    MODEL,
    _app,
    _booted,
    _config,
    staging_dir,
)

__all__ = ["staging_dir"]
BASE = "/api/broker/v1"
POLICY = {
    "schema": "studioforge.broker.policy/v1",
    "tenants": [
        {"name": "video", "default_priority": 1, "priority_ceiling": 1},
        {"name": "painter", "default_priority": 3, "priority_ceiling": 3},
    ],
    "settings": {
        "tick_s": 1,
        "settling_s": 0,
        "grace_default_s": 5,
        "resident_min_stay_s": 0,
        "restore_cooldown_s": 1,
        "reacquire_hold_s": 0,
    },
}


def until(done: Callable[[], Any], what: str, seconds: float = 30.0) -> Any:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        found = done()
        if found:
            return found
        time.sleep(0.1)
    raise AssertionError(f"{what} did not happen within {seconds:g} s")


def enforcing(folder: Path) -> tuple[Any, Any]:
    cfg = _config(folder)
    cfg.broker.mode = "enforce"
    cfg.broker.policy_file = folder / "policy.json"
    cfg.broker.policy_file.write_text(json.dumps(POLICY), "utf-8")
    app, _ = _app(cfg)
    state = app.state

    def counters() -> dict[int, dict[int, int]]:
        rows: dict[int, dict[int, int]] = {4: {0: 1}}
        for process in state.probe.compute_processes():
            rows.setdefault(process.pid, {})[process.gpu_index] = process.used_bytes
        return rows

    state.broker._reader._gpu_processes = counters
    return app, state


def test_background_work_makes_room_for_a_person_and_comes_back(staging_dir: Path) -> None:
    app, state = enforcing(staging_dir)
    video, painter = {"X-SF-Client": "video"}, {"X-SF-Client": "painter"}
    chat = {"model": MODEL, "messages": MESSAGES, "max_tokens": 4}
    everything = {"devices": [0, 1, 2, 3], "holder": "video", "priority": 1}
    with TestClient(app, client=LOOPBACK) as http:
        _booted(state)
        assert state.broker.mode == "enforce"
        assert http.post("/v1/chat/completions", json=chat, headers=painter).status_code == 200
        child = state.supervisor.get(MODEL)
        pid, shape = child.pid, child.plan.ctx_per_slot
        long_answer = state.supervisor.mark_request_start(MODEL, client="painter")
        until(lambda: state.broker.service.broker.reading.residents, "a measurement")

        refused = http.post("/api/leases", json=everything, headers=video)
        assert (refused.status_code, refused.json()["error"]["code"]) == (503, "model_busy")
        held_off = until(
            lambda: (
                (r := http.post("/v1/chat/completions", json=chat, headers=painter)).status_code
                == 503
                and r
            ),
            "the drain",
            5,
        )
        assert held_off.json()["error"]["code"] == "priority_hold"
        assert psutil.pid_exists(pid), "inside its grace"

        def ask_again() -> Any:
            reply = http.post("/api/leases", json=everything, headers=video)
            return reply if reply.status_code == 200 else time.sleep(0.4)

        taken = until(ask_again, "the grant")
        assert not psutil.pid_exists(pid) and state.supervisor.get(MODEL) is None
        assert long_answer is not None
        http.delete(f"/api/leases/{taken.json()['id']}", headers=video)

        back = until(
            lambda: (i := state.supervisor.get(MODEL)) and i.state == "ready" and i, "the restore"
        )
        assert back.pid != pid and back.plan.ctx_per_slot == shape, "as it was"
        kinds = [d["kind"] for d in http.get(f"{BASE}/decisions").json()["decisions"]]
        assert {"queue", "drain", "unload", "ready", "grant", "restore"} <= set(kinds)

        ticket = http.post(
            "/api/leases", json={"claims": [{"count": 9}]}, headers={"Prefer": "respond-async"}
        )
        assert ticket.status_code == 422, "nine cards are not here"
        kept = http.post("/api/leases", json={"devices": [3], "holder": "painter"}, headers=painter)
        assert kept.status_code == 200

    again, state = enforcing(staging_dir)
    with TestClient(again, client=LOOPBACK) as http:
        first = http.get("/api/leases")
        if first.status_code == 503:
            assert first.json()["error"]["code"] == "server_starting"
        else:
            assert [x["id"] for x in first.json()["leases"]] == [kept.json()["id"]]
        _booted(state)
        assert (state.broker.mode, state.broker.held_back) == ("enforce", None), "a clean stop"
        off = http.patch("/api/config", json={"broker.mode": "observe"})
        assert off.status_code == 200 and off.json()["restart_required"] == []
        assert state.manager.broker_gate is None
        assert [x["id"] for x in http.get("/api/leases").json()["leases"]] == [kept.json()["id"]]
