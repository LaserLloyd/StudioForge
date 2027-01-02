# SPDX-License-Identifier: MIT-0
"""The broker beside the live server, in ``observe`` mode (D110).

What must hold: old clients cannot tell whether it runs; it sees the real lease book, cards and
models; it says what it would have done; and nothing that goes wrong in it reaches a client.
No GPU, no engine, no port.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from studioforge.api.app import build_state, create_app
from studioforge.broker.model import AuditNote, Clock, Reading
from studioforge.broker.store import BrokerStore
from studioforge.config import Config
from studioforge.core import broker_reading, broker_runtime
from studioforge.core.broker_reading import BrokerReader, commit_charge
from studioforge.core.broker_runtime import DB_FILE, MAX_FAILURES, BrokerRuntime, build_broker
from studioforge.core.gpu import NvmlGpuProbe, _as_lost
from studioforge.core.vram_holders import SeparateCounters
from studioforge.types import GpuInfo
from tests.unit.test_catalog_routes import FakeRegistry, make_record

GIB = 1024**3
BASE = "/api/broker/v1"
LOOPBACK = ("127.0.0.1", 50000)
ROOT = Path(__file__).resolve().parents[2]
SCHEMAS = ROOT / "docs" / "contracts" / "broker" / "schemas"
POLICY = {
    "schema": "studioforge.broker.policy/v1",
    "tenants": [
        {"name": "bench", "labels": ["bench-*"], "role": "benchmark", "priority_ceiling": 2},
        {"name": "chat-app", "role": "interactive_chat", "priority_ceiling": 1},
    ],
}
RESERVE = {"kind": "reserve_devices", "devices": [3], "tenant": "owner", "for_s": 600}


class Cards:
    """Four quiet cards."""

    def __init__(self) -> None:
        self.free = {0: 31.0, 1: 31.0, 2: 23.0, 3: 23.0}
        self.broken = False

    def list_gpus(self) -> list[GpuInfo]:
        if self.broken:
            raise RuntimeError("no driver")
        return [
            GpuInfo(
                index=i,
                name="card",
                total_bytes=(32 if i < 2 else 24) * GIB,
                free_bytes=int(free * GIB),
                used_bytes=int(((32 if i < 2 else 24) - free) * GIB),
                compute_capability=(12, 0) if i < 2 else (8, 6),
            )
            for i, free in self.free.items()
        ]

    def processes(self) -> list[Any]:
        return []


def make_app(tmp_path: Path, mode: str = "observe", policy: Any = None) -> Any:
    tmp_path.mkdir(parents=True, exist_ok=True)
    file = None
    if policy is not None:
        file = tmp_path / "policy.json"
        file.write_text(policy if isinstance(policy, str) else json.dumps(policy), "utf-8")
    config = Config(
        data_dir=tmp_path / "data",
        server={"host": "127.0.0.1", "port": 1234},
        models={"dir": tmp_path / "models"},
        gui={"enabled": False},
        watchdog={"enabled": False},
        logging={"level": "ERROR"},
        broker={"mode": mode, "policy_file": file},
    )
    state = build_state(config)
    assert state.broker is None, "only the process that owns the data directory has one"
    state.broker = build_broker(state)  # as create_app does there
    built = create_app(config, state=state, start_background=False)
    cards = Cards()
    built.state.registry = FakeRegistry([make_record()])
    built.state.manager.registry = built.state.registry
    built.state.probe = built.state.planner.probe = cards
    runtime = built.state.broker
    if runtime is not None:
        runtime._reader._probe = cards
        runtime._reader._gpu_processes = lambda: {4: {0: 1}}  # counters work, nobody is there
        runtime.round()
    return built


@pytest.fixture
def app(tmp_path: Path) -> Any:
    return make_app(tmp_path, policy=POLICY)


@pytest.fixture
def http(app: Any) -> Iterator[TestClient]:
    with TestClient(app, client=LOOPBACK) as client:
        yield client


@pytest.fixture
def said(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    lines: list[tuple[str, dict[str, Any]]] = []

    class Log:
        def __getattr__(self, _level: str) -> Any:
            return lambda text, **fields: lines.append((text, fields))

    monkeypatch.setattr(broker_runtime, "log", Log())
    return lines


def lease(http: TestClient, devices: list[int], holder: str = "bench-one", **body: Any) -> Any:
    return http.post("/api/leases", json={"devices": devices, "holder": holder, **body})


def valid(name: str, document: Any) -> list[str]:
    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource

    docs = {p.name: json.loads(p.read_text("utf-8")) for p in SCHEMAS.glob("*.json")}
    registry: Registry[Any] = Registry().with_resources(
        [(n, Resource.from_contents(d)) for n, d in docs.items()]
    )
    check = Draft202012Validator(docs[f"{name}.schema.json"], registry=registry)
    return [f"{e.json_path}: {e.message}" for e in check.iter_errors(document)]


# -- off, and old clients ----------------------------------------------------------------------


def test_off_means_that_it_does_not_exist(tmp_path: Path) -> None:
    app = make_app(tmp_path, mode="off")
    assert app.state.broker is None
    with TestClient(app, client=LOOPBACK) as http:
        assert http.get(f"{BASE}/state").status_code == 404
        features = http.get("/api/capabilities").json()["implemented"]["features"]
        assert not {"broker_v1", "lease_queue"} & set(features)


def _old_client(http: TestClient) -> list[tuple[int, Any]]:
    """Every call an old client makes around a lease, with what differs per run taken out."""
    ids: dict[str, str] = {}
    out: list[tuple[int, Any]] = []

    def clean(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                k: clean(v)
                for k, v in value.items()
                if not k.endswith(("_at", "_time")) and k not in ("idle_s", "expires_in_s")
            }
        if isinstance(value, list):
            return [clean(v) for v in value]
        for name, lease_id in ids.items():
            if isinstance(value, str):
                value = value.replace(lease_id, name)
        return value

    def call(method: str, path: str, **kw: Any) -> Any:
        reply = http.request(method, path, **kw)
        body = reply.json()
        if method == "POST" and reply.status_code == 200 and "id" in body:
            ids[f"lease-{len(ids)}"] = body["id"]
        kept = {k: v for k, v in reply.headers.items() if k in ("retry-after", "content-type")}
        out.append((reply.status_code, clean(body), kept))  # type: ignore[arg-type]
        return body

    a, b = {"X-SF-Client": "bench-one"}, {"X-SF-Client": "somebody"}
    body = {"devices": [0, 1], "holder": "bench-one", "priority": 2, "reason": "run", "force": True}
    first = call("POST", "/api/leases", json=body, headers=a)["id"]
    call("POST", "/api/leases", json={"devices": [1], "holder": "somebody"}, headers=b)
    call("POST", "/api/leases", json={"devices": [1], "priority": 1, "force": True}, headers=b)
    call("POST", "/api/leases", json={"devices": "auto", "count": 2, "min_free_gib": 8}, headers=b)
    call("POST", "/api/leases", json={"devices": "auto", "count": 2}, headers=b)
    call("POST", "/api/leases", json={"devices": [9]}, headers=b)
    call("POST", "/api/leases", json={"devices": [3], "exclusive": False}, headers=b)
    call("PATCH", f"/api/leases/{first}", json={"renew_time": "now"}, headers=a)
    call("PATCH", f"/api/leases/{first}", json={"priority": 1}, headers=a)
    call("POST", f"/api/leases/{first}/touch", headers=a)
    call("GET", "/api/leases")
    call("DELETE", f"/api/leases/{first}", headers=a)
    call("DELETE", f"/api/leases/{first}", headers=a)
    call("GET", "/api/leases")
    return out


def test_an_old_client_gets_the_same_answers_with_and_without_the_broker(tmp_path: Path) -> None:
    with TestClient(make_app(tmp_path / "a", mode="off"), client=LOOPBACK) as http:
        without = _old_client(http)
    with TestClient(make_app(tmp_path / "b", policy=POLICY), client=LOOPBACK) as http:
        beside = _old_client(http)
    assert [row[0] for row in without][:3] == [200, 409, 409]
    assert beside == without


def test_who_asks_for_a_queue_is_told_that_there_is_none(http: TestClient, app: Any) -> None:
    for kw in ({"headers": {"Prefer": "respond-async"}}, {}):
        body = {"devices": [0], **({} if kw else {"queue": True})}
        reply = http.post("/api/leases", json=body, **kw)
        assert (reply.status_code, reply.json()["error"]["code"]) == (409, "broker_disabled")
    assert len(app.state.leases) == 0


# -- what it sees ------------------------------------------------------------------------------


def test_the_features_say_that_it_watches_and_no_more(http: TestClient) -> None:
    features = http.get("/api/capabilities").json()["implemented"]["features"]
    assert "broker_v1" in features
    assert not {"lease_queue", "lease_preempt"} & set(features)


def test_the_state_shows_the_real_lease_book(http: TestClient, app: Any) -> None:
    held = lease(http, [0, 1]).json()["id"]
    app.state.broker.round()
    state = http.get(f"{BASE}/state").json()
    assert valid("state", state) == []
    assert (state["mode"], state["ready"]) == ("observe", True)
    assert [d["status"] for d in state["devices"]] == ["leased", "leased", "free", "free"]
    (row,) = state["leases"]
    assert (row["id"], row["tenant"], row["protocol"], row["kind"]) == (
        held,
        "bench",
        "vt.1",
        "benchmark",
    )
    http.delete(f"/api/leases/{held}")
    app.state.broker.round()
    assert http.get(f"{BASE}/state").json()["leases"] == []


def test_whoami_and_the_owners_pages_answer(http: TestClient) -> None:
    who = http.get(f"{BASE}/whoami", headers={"X-SF-Client": "bench-7"}).json()
    assert valid("whoami", who) == []
    assert (who["tenant"], who["tenant_matched_by"], who["server"]["mode"]) == (
        "bench",
        "label",
        "observe",
    )
    assert http.get(f"{BASE}/tenants").json()["count"] == 2
    assert http.get(f"{BASE}/requests").json() == {"requests": [], "count": 0}
    assert http.get(f"{BASE}/nothing").status_code == 404
    made = http.post(f"{BASE}/overrides", json=RESERVE)
    assert made.status_code == 201 and made.json()["enforced"] is False
    assert lease(http, [3]).status_code == 200, "it is noted, and keeps nobody off the card"


@pytest.mark.parametrize("address", ["192.168.1.5", "203.0.113.9"])
def test_an_unprotected_way_in_gets_nothing(app: Any, address: str) -> None:
    with TestClient(app, client=(address, 5)) as http:
        assert http.get(f"{BASE}/state").status_code in (401, 403)
        assert http.get(f"{BASE}/events").status_code in (401, 403)


def test_a_reader_from_the_overlay_network_may_look_and_not_change(app: Any) -> None:
    with TestClient(app, client=("100.64.0.9", 5)) as http:
        assert http.get(f"{BASE}/state").status_code == 200
        assert http.put(f"{BASE}/policy", json=POLICY).status_code in (401, 403)


def test_the_policy_file_is_imported_once_and_then_changed_over_the_api(tmp_path: Path) -> None:
    app = make_app(tmp_path, policy=POLICY)
    with TestClient(app, client=LOOPBACK) as http:
        change = {"default_priority": 2}
        assert http.patch(f"{BASE}/tenants/bench", json=change).status_code == 200
    again = make_app(tmp_path, policy=POLICY)
    assert again.state.broker.policy.tenant("bench").default_priority == 2


@pytest.mark.parametrize("broken", ["not json", '{"schema": "x"}', {**POLICY, "tenants": [{}]}])
def test_a_broken_policy_file_is_told_and_the_server_starts(
    tmp_path: Path, broken: Any, said: list[Any]
) -> None:
    app = make_app(tmp_path, policy=broken)
    assert app.state.broker.policy.tenants == {}
    assert "broker policy file not used" in [text for text, _ in said]


# -- what it would do --------------------------------------------------------------------------


def test_it_writes_down_what_it_would_have_answered(
    http: TestClient, app: Any, said: list[tuple[str, dict[str, Any]]]
) -> None:
    runtime: BrokerRuntime = app.state.broker
    http.post(f"{BASE}/overrides", json=RESERVE)
    lease(http, [0]), lease(http, [3], "other"), lease(http, [0], "other")

    def compared() -> list[dict[str, Any]]:
        return [fields for text, fields in said if text == "broker observe: acquire"]

    assert compared() == [], "nothing is compared while the caller waits"
    runtime.compare_noted()
    found = {(f["today"], f["broker"], tuple(f["cases"])) for f in compared()}
    assert found == {
        ("granted", "would_refuse", ("reserved",)),
        ("lease_conflict", "same_refusal", ()),
    }
    assert runtime._seen["acquire:same"] == 1
    text = json.dumps(said, default=str)
    assert "reason" not in {k for f in compared() for k in f} and "bench-one" not in text


def test_it_would_unload_an_idle_chat_model_and_does_not(
    app: Any, said: list[tuple[str, dict[str, Any]]]
) -> None:
    now = time.time()
    runtime: BrokerRuntime = app.state.broker

    class Instance:
        model_id, state, pid, ttl_s = "chat-model", "ready", None, None
        active_requests, priority, loaded_by_client = 0, 1, "chat-app"
        started_at, last_activity_at = now - 7200, now - 1900

        class plan:  # noqa: N801 - a stand-in for LoadPlan
            devices = (2,)
            per_gpu_bytes = {2: 8 * GIB}

    runtime._reader._instances = lambda: [Instance()]
    runtime.round()
    runtime.round()
    told = [fields for text, fields in said if "would unload" in text]
    if said:
        assert [f["model_id"] for f in told] == ["chat-model"]
    (row,) = runtime.api.views.state(runtime_admin())["residents"]
    assert (row["tenant"], row["priority"], row["devices"]) == ("chat-app", 1, [2])


def runtime_admin() -> Any:
    from studioforge.broker.model import Caller

    return Caller("local", "admin")


# -- when something is wrong with it -------------------------------------------------------------


def test_a_broker_that_fails_stops_itself_and_the_server_goes_on(
    http: TestClient, app: Any, said: list[Any]
) -> None:
    runtime: BrokerRuntime = app.state.broker

    def broken(*_: Any) -> Reading:
        raise RuntimeError("a bug")

    runtime._reader.read = broken  # type: ignore[method-assign]
    for _ in range(MAX_FAILURES):
        runtime.round()
    assert runtime.stopped_because == "RuntimeError"
    assert http.get(f"{BASE}/state").status_code == 503
    assert lease(http, [0]).status_code == 200
    assert lease(http, [0], "other").status_code == 409


def test_a_failing_comparison_never_reaches_the_caller(
    http: TestClient, app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: Any, **__: Any) -> Any:
        raise RuntimeError("a bug")

    monkeypatch.setattr(app.state.broker.service.broker, "vt1_bars", broken)
    assert lease(http, [0]).status_code == 200
    monkeypatch.setattr("studioforge.api.broker_routes.broker_caller", broken)
    assert lease(http, [1]).status_code == 200


@pytest.mark.parametrize("damage", ["no database", "a folder", "state from the future"])
def test_a_damaged_database_is_set_aside_and_it_starts_afresh(tmp_path: Path, damage: str) -> None:
    file = tmp_path / "data" / DB_FILE
    file.parent.mkdir(parents=True)
    if damage == "a folder":
        file.mkdir()
    elif damage == "no database":
        file.write_bytes(b"this is no database, but it is long enough to be looked at" * 20)
    else:
        db = sqlite3.connect(file)
        BrokerStore(db).create()
        db.execute("INSERT INTO broker_items VALUES ('meta', 'version', '\"x\"')")
        db.commit()
        db.close()
    app = make_app(tmp_path)
    assert app.state.broker is not None and app.state.broker.mode == "observe"
    assert len(list(file.parent.glob(f"{DB_FILE}.damaged-*"))) >= 1, "nothing is deleted"
    with TestClient(app, client=LOOPBACK) as http:
        assert lease(http, [0]).status_code == 200
        assert http.get(f"{BASE}/state").status_code == 200


def test_when_not_even_a_new_database_can_be_made_the_server_has_no_broker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def never(*_: Any, **__: Any) -> Any:
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(broker_runtime.sqlite3, "connect", never)
    runtime = build_broker_of(tmp_path)
    assert runtime is None


def build_broker_of(tmp_path: Path) -> Any:
    from types import SimpleNamespace

    config = SimpleNamespace(
        data_dir=tmp_path, broker=SimpleNamespace(mode="observe", policy_file=None)
    )
    return build_broker(SimpleNamespace(config=config, leases=None, version="0"))


def test_a_broken_probe_is_shown_as_unknown_cards(http: TestClient, app: Any) -> None:
    app.state.probe.broken = True
    app.state.broker.round()
    state = http.get(f"{BASE}/state").json()
    assert (state["ready"], state["not_ready_reason"]) == (False, "probe_unhealthy")
    assert app.state.broker.stopped_because is None, "a sick driver is no bug of the broker"


async def test_it_runs_by_itself_and_stops_with_the_server(app: Any) -> None:
    import asyncio

    runtime: BrokerRuntime = app.state.broker
    before = runtime.service.version
    runtime._pause_s = lambda: 0.01  # type: ignore[method-assign]
    runtime.start()
    runtime.start()
    await asyncio.sleep(0.5)
    assert runtime.service.version > before + 2
    await runtime.stop()
    after = runtime.service.version
    await asyncio.sleep(0.1)
    assert runtime.service.version == after


# -- measuring ---------------------------------------------------------------------------------


def reader(cards: Any, processes: Any) -> BrokerReader:
    return BrokerReader(
        cards,
        list,
        list,
        whose=lambda _i: (None, 3),
        data_dir=ROOT,
        models_dir=lambda: ROOT / "there-is-no-such-drive-or-folder",
        gpu_processes=processes,
    )


def test_a_card_that_stopped_answering_is_unknown_not_full() -> None:
    cards = Cards()
    cards.free = {0: 31.0, 1: 31.0}
    rows = cards.list_gpus()
    rows[1] = _as_lost(rows[1])  # the row that the real probe makes of it
    cards.list_gpus = lambda: rows  # type: ignore[method-assign]
    found = reader(cards, dict).read(Clock(), time.time())
    assert [c.free_gib for c in found.cards] == [31.0, None]
    assert found.processes is None, "no counters is not the same as no processes"
    assert found.disk_free_gib and found.model_disk_free_gib is None


def test_a_process_is_named_with_its_start_and_parents() -> None:
    found = reader(Cards(), lambda: {os.getpid(): {0: 2 * GIB, -1: GIB}, 0: {1: 1}}).read(
        Clock(), time.time()
    )
    (process,) = found.processes or ()
    assert (process.pid, process.device, process.gib, process.kind) == (
        os.getpid(),
        0,
        2.0,
        "other",
    )
    assert process.started > 0 and os.getppid() in process.parents


def test_the_commit_charge_is_plausible_or_unknown() -> None:
    limit, free = commit_charge()
    assert (limit is None) == (free is None)
    if limit is not None and free is not None:
        assert 0 <= free < limit < 65536
    if broker_reading.os.name == "nt":
        assert limit is not None, "Windows always has one"


def test_a_dead_card_that_still_shows_figures_is_unknown() -> None:
    cards = Cards()
    cards.dead_devices = [2]  # type: ignore[attr-defined]
    found = reader(cards, dict).read(Clock(), time.time())
    assert [c.free_gib for c in found.cards] == [31.0, 31.0, None, 23.0]
    cards.stuck = True  # type: ignore[attr-defined]
    assert reader(cards, dict).read(Clock(), time.time()).probe_ok is False, "old figures"


def test_the_counters_take_the_buses_from_the_cards_and_ask_the_driver_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from studioforge.core import vram_holders

    def never() -> Any:
        raise AssertionError("NVML belongs to the probe")

    monkeypatch.setattr(vram_holders, "_load_nvml", never)
    monkeypatch.setattr(vram_holders, "os", type("Os", (), {"name": "nt"}))
    monkeypatch.setattr(vram_holders, "_pdh_sample", lambda: {7: {(0, 5): GIB, (0, 6): 3}})
    monkeypatch.setattr(vram_holders, "_luid_pci_buses", lambda _luids: {(0, 5): 0xC1})
    look = reader(Cards(), None)
    look._gpus = [Cards().list_gpus()[2].model_copy(update={"pci_bus_id": "00000000:C1:00.0"})]
    assert isinstance(look._gpu_processes, SeparateCounters)
    assert look._gpu_processes() == {7: {2: GIB, -1: 3}}


def test_the_probe_says_when_the_driver_hangs() -> None:
    probe = NvmlGpuProbe()
    assert probe.stuck is False
    probe._stuck_since = time.monotonic()
    assert probe.stuck is True


# -- what it may never cost the server ------------------------------------------------------------


def test_a_driver_call_that_never_returns_stalls_nobody(app: Any) -> None:
    runtime: BrokerRuntime = app.state.broker
    entered, release = threading.Event(), threading.Event()

    def hangs(*_: Any) -> Reading:
        entered.set()
        release.wait(60)
        raise RuntimeError("at last")

    runtime._reader.read = hangs  # type: ignore[method-assign]
    try:
        with TestClient(app, client=LOOPBACK) as http:
            runtime.start()
            assert entered.wait(5)
            began = time.monotonic()
            assert lease(http, [0]).status_code == 200
            assert lease(http, [0], "other").status_code == 409
            assert http.get(f"{BASE}/state").status_code == 200, "what it knew before"
            assert time.monotonic() - began < 5
            began = time.monotonic()
        assert time.monotonic() - began < broker_runtime.STOP_WAIT_S + 5, "the server can end"
        assert runtime._thread is not None and runtime._thread.daemon
    finally:
        release.set()


@pytest.mark.parametrize(("rounds", "save_takes_s"), [(60, 0.0), (5, 0.1)], ids=["", "slow disk"])
def test_stopping_while_it_writes_never_crashes(
    tmp_path: Path, rounds: int, save_takes_s: float
) -> None:
    """In a process of its own: the fault would be an access violation, not an exception."""
    program = ROOT / "tests" / "fixtures" / "broker_stop_race.py"
    done = subprocess.run(
        [sys.executable, str(program), str(tmp_path), str(rounds), str(save_takes_s)],
        capture_output=True,
        text=True,
        timeout=240,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)])},
    )
    said = done.stdout.splitlines()[-1:]  # first, or a long log hides it
    assert done.returncode == 0, (done.returncode, said, done.stderr[-2000:])
    assert said and said[0].startswith(f"ok: {rounds} rounds"), said


def test_a_call_that_keeps_the_database_does_not_keep_the_server(app: Any) -> None:
    runtime: BrokerRuntime = app.state.broker
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        with runtime.service.changed:
            held.set()
            release.wait(30)

    threading.Thread(target=hold, daemon=True).start()
    assert held.wait(5)
    began = time.monotonic()
    runtime._stop()
    assert time.monotonic() - began < broker_runtime.CLOSE_WAIT_S + 2
    release.set()
    assert runtime._db.execute("SELECT 1").fetchone() == (1,), "left open, not closed under it"


def test_an_acquire_does_not_wait_for_the_brokers_lock(http: TestClient, app: Any) -> None:
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        with app.state.broker.service.changed:
            held.set()
            release.wait(60)

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    try:
        assert held.wait(5)
        assert lease(http, [0]).status_code == 200
    finally:
        release.set()
        thread.join(5)


def test_the_registry_is_never_touched(http: TestClient, app: Any) -> None:
    lease(http, [0])
    app.state.broker.round()
    rows = app.state.db.query("SELECT name FROM sqlite_master WHERE name LIKE 'broker%'")
    assert list(rows) == []
    assert (Path(app.state.config.data_dir) / DB_FILE).is_file()


def test_what_a_client_can_pile_up_is_bounded(http: TestClient, app: Any) -> None:
    runtime: BrokerRuntime = app.state.broker
    for n in range(80):
        reply = http.put(
            f"{BASE}/presence", json={"present": True}, headers={"X-SF-Client": f"nobody-{n}"}
        )
        assert reply.status_code == 200, reply.text
    assert len(runtime.service.broker._presence) == 50
    assert runtime.service.broker.present("nobody-79") is True

    lease(http, [0], holder="x" * 100_000)
    runtime.round()
    (kept,) = runtime.service.broker.leases.values()
    assert len(kept.spec.holder or "") == broker_runtime.MAX_TEXT

    for body in ('{"from": ' + "9" * 400 + ', "kind": "priority"}', "[" * 9000):
        sent = {"content": body, "headers": {"content-type": "application/json"}}
        assert http.post(f"{BASE}/overrides", **sent).status_code == 400
    assert http.get(f"{BASE}/audit?cursor=" + "9" * 40).status_code == 400


def test_ended_leases_are_forgotten(app: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("studioforge.broker.core.MAX_ENDED_FOREIGN", 3)
    runtime: BrokerRuntime = app.state.broker
    with TestClient(app, client=LOOPBACK) as http:
        for _ in range(8):
            made = lease(http, [0]).json()["id"]
            runtime.round()
            http.delete(f"/api/leases/{made}")
            runtime.round()
    assert len(runtime.service.broker.leases) <= 4


@pytest.mark.parametrize("tick", [0, 0.5, 61, float("inf"), float("nan")])
def test_no_policy_can_make_it_spin_or_sleep_for_ever(app: Any, tick: float) -> None:
    with pytest.raises(ValueError, match="tick_s"):
        app.state.broker.policy.replace({**POLICY, "settings": {"tick_s": tick}})


def test_the_thread_never_ends_silently(app: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime: BrokerRuntime = app.state.broker
    monkeypatch.setattr(runtime, "_pause_s", lambda: 1 / 0)
    runtime.start()
    assert runtime._thread is not None
    runtime._thread.join(5)
    assert runtime.stopped_because == "ZeroDivisionError"
    with TestClient(app, client=LOOPBACK) as http:
        assert http.get(f"{BASE}/events").status_code == 503
        features = http.get("/api/capabilities").json()["implemented"]["features"]
        assert "broker_v1" not in features


async def test_a_closing_stream_does_not_hold_the_loop(app: Any) -> None:
    import asyncio

    from studioforge.api import broker_routes

    runtime: BrokerRuntime = app.state.broker
    stream = runtime.api.open_stream(runtime_admin(), None)
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        with runtime.service.changed:
            held.set()
            release.wait(30)

    threading.Thread(target=hold, daemon=True).start()
    assert held.wait(5)
    closing = asyncio.create_task(broker_routes._off_loop(stream.close))
    began = time.monotonic()
    await asyncio.sleep(0.05)
    assert time.monotonic() - began < 1 and not closing.done()
    release.set()
    await closing


def test_a_name_nobody_mapped_is_not_shown_to_others(http: TestClient, app: Any) -> None:
    from studioforge.broker.model import Caller

    lease(http, [0], holder="private-name")
    app.state.broker.round()
    views = app.state.broker.api.views
    (row,) = views.state(Caller("key:other", "read"))["leases"]
    assert row["tenant"] == "other"
    assert "private-name" not in json.dumps(views.state(Caller("key:other", "read")))
    (row,) = views.state(runtime_admin())["leases"]
    assert row["tenant"] == "private-name"

    def told(who: Any) -> str:
        stream = app.state.broker.api.open_stream(who, "0")
        try:
            return "".join(stream.take())
        finally:
            stream.close()

    assert "private-name" in told(runtime_admin())
    seen = told(Caller("key:other", "read"))
    assert "lease.granted" in seen and "private-name" not in seen


@pytest.mark.parametrize("silent", [True, False])
def test_an_event_never_says_that_something_was_done(app: Any, silent: bool) -> None:
    service = app.state.broker.service
    if not silent:  # the core does say it: this is what is kept back
        service._unsaid = frozenset()
    test_it_would_unload_an_idle_chat_model_and_does_not(app, [])
    types = {str(e["type"]) for _, _, _, e in service.events._events}
    assert silent is not any(t.endswith(tuple(broker_runtime.NOT_DONE)) for t in types)


def test_a_call_after_the_database_closed_is_told_so(app: Any) -> None:
    runtime: BrokerRuntime = app.state.broker
    runtime._stop()
    with TestClient(app, client=LOOPBACK) as http:
        reply = http.get(f"{BASE}/audit")
        assert (reply.status_code, reply.json()["code"]) == (503, "broker_not_ready")
        assert reply.headers["retry-after"]


def test_notes_and_disk_use_stay_small(app: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime: BrokerRuntime = app.state.broker
    for _ in range(1000):
        runtime.note_acquire({"devices": [0]}, runtime_admin(), "granted")
    assert len(runtime._notes) == broker_runtime.MAX_NOTES
    for _ in range(300):
        runtime.round()
    rows = runtime._db.execute("SELECT COUNT(*), SUM(LENGTH(body)) FROM broker_items").fetchone()
    assert rows[0] < 40 and rows[1] < 20_000
    monkeypatch.setattr("studioforge.broker.store.AUDIT_KEEP_LINES", 5)
    for n in range(12):
        BrokerStore(runtime._db).add_audit([AuditNote("local", "test", str(n))], time.time())
    assert runtime._db.execute("SELECT COUNT(*) FROM broker_audit").fetchone()[0] <= 5
