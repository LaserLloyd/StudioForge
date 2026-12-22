# SPDX-License-Identifier: MIT-0
"""The core with a disk and hands: saving, grants that fail, events, idempotency, privacy."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from studioforge.broker import service, wire
from studioforge.broker.api import BASE, LEASES, BrokerApi, Call, Reply, opted_in
from studioforge.broker.events import EventLog, signature_headers, visible
from studioforge.broker.model import (
    BrokerRefusal,
    Caller,
    Card,
    Clock,
    EventNote,
    Limits,
    Process,
    Reading,
    Request,
    Resident,
    Spec,
)
from studioforge.broker.policy import PolicyBook
from studioforge.broker.service import BrokerService
from studioforge.broker.store import BrokerStore, StoreError
from tests.unit.broker.core_server import World
from tests.unit.test_tenant_sdk import SDK_SRC  # noqa: F401 - puts the client package on the path

SCHEMAS = Path(__file__).resolve().parents[3] / "docs" / "contracts" / "broker" / "schemas"
ADMIN = Caller("key:k-admin", "admin")
ANN = Caller("key:k-ann", label="tenant-a")
BOB = Caller("key:k-bob", label="tenant-b")
POLICY = {
    "schema": "studioforge.broker.policy/v1",
    "tenants": [
        {"name": "tenant-a", "default_priority": 2, "priority_ceiling": 1},
        {"name": "tenant-b", "default_priority": 3, "priority_ceiling": 1},
    ],
}


def _validators() -> Callable[[str, Any], list[str]]:
    docs = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in SCHEMAS.glob("*.json")}
    registry: Registry[Any] = Registry().with_resources(
        [(name, Resource.from_contents(doc)) for name, doc in docs.items()]
    )

    def errors(name: str, document: Any) -> list[str]:
        check = Draft202012Validator(docs[f"{name}.schema.json"], registry=registry)
        return [f"{e.json_path}: {e.message}" for e in check.iter_errors(document)]

    return errors


schema_errors = _validators()


class Rig:
    """One service on a clock that the test moves."""

    def __init__(self, path: Path | None = None, policy: dict[str, Any] = POLICY) -> None:
        self.seconds = 1000.0
        self.world = World()
        self.path = path
        self.store = None
        if path is not None:
            self.store = BrokerStore(sqlite3.connect(path))
            self.store.create()
        self.service = BrokerService(
            PolicyBook(policy),
            lambda at: Clock(lambda: self.seconds, lambda: self.seconds + 1.7e9, start=at),
            self.world,
            self.store,
        )
        self.api = BrokerApi(self.service)
        self.pass_time(0)

    def pass_time(self, seconds: float, reading: Reading | None = None) -> None:
        left = seconds
        while True:
            step = min(left, 5.0)
            self.seconds += step
            left -= step
            self.service.tick(reading or self.world.reading())
            if left <= 0:
                return

    def send(self, caller: Caller, method: str, path: str, body: Any = None, **more: Any) -> Reply:
        reply = self.api.handle(Call(method, path, caller, body=body, **more))
        self.service.tick(self.world.reading())
        return reply

    def ask(self, caller: Caller, devices: list[int], **body: Any) -> Reply:
        full = {"queue": True, "claims": [{"devices": devices}], **body}
        return self.send(caller, "POST", LEASES, full)


@pytest.fixture
def rig() -> Rig:
    return Rig()


# -- the disk ------------------------------------------------------------------------------


def test_a_restart_keeps_leases_places_overrides_and_event_ids(tmp_path: Path) -> None:
    first = Rig(tmp_path / "state.sqlite3")
    lease = first.ask(ANN, [0]).body["id"]
    ticket = first.ask(BOB, [0]).body["name"].split("/")[1]
    reserve = {"kind": "reserve_devices", "devices": [3], "tenant": "owner", "for_s": 6e5}
    override = first.send(ADMIN, "POST", f"{BASE}/overrides", reserve).body["id"]
    last_event = first.service.events.last_id
    assert last_event > 0

    second = Rig(tmp_path / "state.sqlite3")
    broker = second.service.broker
    assert broker.epoch == 2
    assert broker.leases[lease].standing and broker.requests[ticket].waiting
    assert override in broker.overrides
    assert second.service.events.last_id > last_event
    second.send(ANN, "DELETE", f"{LEASES}/{lease}")
    second.pass_time(5)
    assert broker.requests[ticket].phase == "granted"


def test_a_place_that_cannot_be_saved_is_not_promised(tmp_path: Path) -> None:
    rig = Rig(tmp_path / "state.sqlite3")
    lease = rig.ask(ANN, [0]).body["id"]
    assert rig.store is not None
    rig.store._db.execute("DROP TABLE broker_items")
    refused = rig.ask(BOB, [0])
    assert (refused.status, refused.body["error"]["code"]) == (503, "queue_unavailable")
    assert "Retry-After" in refused.headers
    assert not rig.service.broker.queue()
    assert rig.send(ANN, "PATCH", f"{LEASES}/{lease}", {"renew_time": "now"}).status == 200
    rig.store.create()
    assert rig.ask(BOB, [0]).status == 202, "and it works again by itself"


def test_only_what_changed_is_written(tmp_path: Path) -> None:
    db = sqlite3.connect(tmp_path / "s.sqlite3")
    store = BrokerStore(db)
    store.create()
    row = {"id": "a", "n": 1}
    base = {"version": 1, "leases": [row, {"id": "b"}], "requests": [], "overrides": []}
    store.save(base)
    before = db.total_changes
    store.save({**base, "leases": [{"id": "a", "n": 2}]})
    assert db.total_changes - before == 2, "one row changed, one gone"
    assert BrokerStore(db).load() == {**base, "leases": [{"id": "a", "n": 2}]}


def test_a_state_that_cannot_be_read_is_an_error_not_an_empty_start(tmp_path: Path) -> None:
    """Starting empty would give cards away that somebody still holds."""
    db = sqlite3.connect(tmp_path / "s.sqlite3")
    store = BrokerStore(db)
    store.create()
    db.execute("INSERT INTO broker_items VALUES ('lease', 'a', 'not json')")
    with pytest.raises(StoreError):
        store.load()


def test_a_policy_change_is_saved_audited_and_undone_when_it_cannot_be(tmp_path: Path) -> None:
    rig = Rig(tmp_path / "state.sqlite3")
    path = f"{BASE}/tenants/tenant-b"
    assert rig.send(ADMIN, "PATCH", path, {"priority_ceiling": 3}).status == 200
    note = rig.world.lines[-1]
    assert (note.actor, note.action, note.target) == (
        "key:k-admin",
        "broker.policy_changed",
        "tenants/tenant-b",
    )
    assert note.old["tenants/tenant-b"]["priority_ceiling"] == 1
    assert note.new["tenants/tenant-b"]["priority_ceiling"] == 3
    assert rig.store is not None
    saved = rig.store.load_policy()
    assert saved is not None and saved[0] == rig.service.policy.document()
    rig.store._db.execute("DROP TABLE broker_policy")
    assert rig.send(ADMIN, "PATCH", path, {"priority_ceiling": 1}).status == 503
    assert rig.service.policy.tenant("tenant-b").priority_ceiling == 3


# -- grants, idempotency -------------------------------------------------------------------


def test_a_grant_the_lease_book_refuses_goes_back_to_the_queue(rig: Rig) -> None:
    rig.world.refuse_grants = True
    reply = rig.ask(ANN, [0])
    assert reply.status == 202 and reply.body["done"] is False
    rig.world.refuse_grants = False
    rig.pass_time(120)
    ticket = rig.send(ANN, "GET", f"{BASE}/requests/{reply.body['name'].split('/')[1]}")
    assert ticket.body["done"] is True


def once(rig: Rig, who: Caller, key: str, method: str, path: str, body: Any = None) -> Reply:
    return rig.send(who, method, path, body, headers={"idempotency-key": key})


def acquire(devices: list[int]) -> dict[str, Any]:
    return {"queue": True, "claims": [{"devices": devices}]}


def test_the_same_key_and_body_give_the_same_lease_and_another_body_is_refused(rig: Rig) -> None:
    first = once(rig, ANN, '"k1"', "POST", LEASES, acquire([0]))
    again = once(rig, ANN, '"k1"', "POST", LEASES, acquire([0]))
    assert first.status == again.status == 200 and first.body["id"] == again.body["id"]
    assert once(rig, ANN, '"k1"', "POST", LEASES, acquire([1])).status == 422
    assert once(rig, BOB, '"k1"', "POST", LEASES, acquire([1])).status == 200, "per caller"
    rig.pass_time(86401)
    assert once(rig, ANN, '"k1"', "POST", LEASES, acquire([2])).status == 200, "and for a day"


def test_programs_that_share_a_key_do_not_share_their_idempotency_keys(rig: Rig) -> None:
    """(review B5)"""
    other = Caller(ANN.actor, label="tenant-b")
    first = once(rig, ANN, '"k1"', "POST", LEASES, acquire([0]))
    second = once(rig, other, '"k1"', "POST", LEASES, acquire([1]))
    assert first.body["id"] != second.body["id"]


def test_a_repeat_tells_what_is_true_now_not_what_was_said_then(rig: Rig) -> None:
    """(review B1) rc1 answered 200 "active" for a lease that was long gone."""
    lease = once(rig, ANN, '"k1"', "POST", LEASES, acquire([0])).body["id"]
    rig.send(ANN, "DELETE", f"{LEASES}/{lease}")
    again = once(rig, ANN, '"k1"', "POST", LEASES, acquire([0]))
    assert (again.status, again.body["error"]["code"]) == (409, "idempotency_ended")
    details = again.body["error"]["studioforge"]
    assert (details["lease_id"], details["phase"]) == (lease, "released")


def test_a_repeated_guard_with_its_key_is_not_a_second_guard(rig: Rig) -> None:
    """(review B2)"""
    lease = f"{LEASES}/{rig.ask(ANN, [0]).body['id']}"
    guard = {"no_preempt_for_s": 600}
    first = once(rig, ANN, '"g"', "PATCH", lease, guard)
    again = once(rig, ANN, '"g"', "PATCH", lease, guard)
    assert first.status == again.status == 200
    assert again.body["no_preempt_until"] == pytest.approx(first.body["no_preempt_until"], abs=1)
    assert rig.send(ANN, "PATCH", lease, guard).status == 400, "without the key it is a new one"


# -- lending -------------------------------------------------------------------------------


def lending_rig(tmp_path: Path) -> Rig:
    rig = Rig(tmp_path / "state.sqlite3")
    row = {"tenants": ["tenant-a"], "default_tenant": "tenant-a"}
    rig.send(ADMIN, "PUT", f"{BASE}/keys/k-ann/policy", row)
    return rig


def pause(**more: Any) -> dict[str, Any]:
    return {"kind": "pause_tenant", "target": {"tenants": ["tenant-a"]}, "for_s": 600, **more}


def test_a_key_lends_the_cards_of_its_own_lanes_and_everybody_else_may_use_them(
    tmp_path: Path,
) -> None:
    """(review A1, A2)"""
    rig = lending_rig(tmp_path)
    made = rig.send(ANN, "POST", f"{BASE}/overrides", pause(devices=[0, 1]))
    assert made.status == 201 and schema_errors("override", made.body) == []
    assert rig.ask(ANN, [0]).status == 202, "the lanes wait"
    assert rig.ask(BOB, [0]).status == 200, "the owner's other programs do not"
    refused = rig.send(BOB, "POST", f"{BASE}/overrides", pause())
    assert refused.status == 403, "a key without a stored row, for a tenant not its own"
    reserve = {"kind": "reserve_devices", "devices": [2], "tenant": "owner", "for_s": 60}
    assert rig.send(ANN, "POST", f"{BASE}/overrides", reserve).status == 403


def test_a_pause_is_extended_in_place(tmp_path: Path) -> None:
    """(review A3)"""
    rig = lending_rig(tmp_path)
    made = rig.send(ANN, "POST", f"{BASE}/overrides", pause()).body
    ticket = rig.ask(ANN, [0])
    path = f"{BASE}/overrides/{made['id']}"
    longer = rig.send(ANN, "PATCH", path, {"for_s": 3600})
    assert longer.status == 200 and longer.body["id"] == made["id"]
    assert longer.body["until_in_s"] == pytest.approx(3600, abs=1)
    rig.pass_time(700)
    name = ticket.body["name"]
    assert rig.send(ANN, "GET", f"{BASE}/{name}").body["done"] is False
    assert rig.send(BOB, "PATCH", path, {"for_s": 1}).status == 403
    assert rig.world.lines[-1].action == "broker.override_changed"


@pytest.mark.parametrize("end", [{"until": 1.0}, {"for_s": 700_000}, {}])
def test_a_key_must_give_an_end_that_makes_sense(tmp_path: Path, end: dict[str, float]) -> None:
    """(review A4) rc1 answered 201 to an end in the past, and nothing was held."""
    body = {k: v for k, v in pause().items() if k != "for_s"} | end
    reply = lending_rig(tmp_path).send(ANN, "POST", f"{BASE}/overrides", body)
    assert (reply.status, reply.body["param"]) == (400, "until")


# -- the audit log -------------------------------------------------------------------------


def test_a_cut_is_in_the_audit_log_and_its_tenant_can_read_it(tmp_path: Path) -> None:
    """(review E1 to E3) "Why was my run cut last night?" """
    rig = lending_rig(tmp_path)
    able = {"client_capabilities": ["preempt_notice"], "idle_ttl_s": 6000}
    rig.ask(ANN, [0], priority=3, job_id="job-ann", holder="secret holder text", **able)
    rig.pass_time(700)
    rig.ask(BOB, [0], priority=1)
    rig.pass_time(90)
    whole = rig.send(ADMIN, "GET", f"{BASE}/audit").body
    assert [schema_errors("audit-entry", line) for line in whole["entries"]] == [
        [] for _ in whole["entries"]
    ]
    assert "secret" not in json.dumps(whole) and "job-ann" not in json.dumps(whole)
    mine = rig.send(ANN, "GET", f"{BASE}/audit").body["entries"]
    cuts = [line for line in mine if line["action"] == "broker.preempted"]
    assert len(cuts) == 1 and cuts[0]["new"]["by_priority"] == 1
    assert all(line["tenant"] == "tenant-a" and "actor" not in line for line in mine)
    assert rig.send(BOB, "GET", f"{BASE}/audit").body["entries"] == [], "no stored row"


def test_the_audit_log_is_read_page_by_page(tmp_path: Path) -> None:
    rig = lending_rig(tmp_path)
    for n in range(1, 4):
        rig.send(ADMIN, "PATCH", f"{BASE}/tenants/t{n}", {"default_priority": 3})
    first = rig.send(ADMIN, "GET", f"{BASE}/audit", query={"limit": "2"}).body
    rest = rig.send(
        ADMIN, "GET", f"{BASE}/audit", query={"limit": "9", "cursor": str(first["next_cursor"])}
    ).body
    ids = [line["id"] for line in first["entries"] + rest["entries"]]
    assert ids == sorted(ids, reverse=True) and len(ids) == 4 and rest["next_cursor"] is None


# -- calls after a cut ---------------------------------------------------------------------


def cut_rig() -> tuple[Rig, str]:
    rig = Rig()
    able = {"client_capabilities": ["preempt_notice"], "idle_ttl_s": 6000}
    lease = rig.ask(ANN, [0], priority=3, **able).body["id"]
    rig.pass_time(130)
    rig.ask(BOB, [0], priority=1)
    return rig, lease


def code(reply: Reply | None) -> str | None:
    return None if reply is None else reply.body["error"]["code"]


def test_after_a_cut_a_plain_call_of_that_holder_loads_nothing() -> None:
    """(review A11) It would come back outside any lease, with other settings, on the same card."""
    rig, lease = cut_rig()
    assert code(rig.api.check_call(ANN)) is None, "the notice runs; answering goes on"
    rig.pass_time(90)
    assert code(rig.api.check_call(ANN)) == "preempted"
    assert code(rig.api.check_call(ANN, lease_id=lease, loads=True)) == "preempted"
    assert code(rig.api.check_call(BOB)) is None
    assert code(rig.api.check_call(Caller(ANN.actor))) is None, "without a label nobody is meant"
    assert code(rig.api.check_call(Caller(ANN.actor, label="other-program"))) is None
    rig.ask(ANN, [1], job_id="next")
    assert code(rig.api.check_call(ANN)) is None, "a newer lease ends it"


def test_a_holder_that_left_for_good_may_call_like_anybody() -> None:
    """``?requeue=false`` says that the job is done; what comes later is not that job."""
    rig, lease = cut_rig()
    left = rig.send(ANN, "DELETE", f"{LEASES}/{lease}", query={"requeue": "false"})
    assert left.body["released"]["phase"] == "preempted"
    assert left.body["successor_request"] is None
    assert code(rig.api.check_call(ANN)) is None


def test_no_load_starts_while_a_forced_notice_runs() -> None:
    """(review A12) A load cannot be broken off and would eat the grace."""
    rig, lease = cut_rig()
    refused = rig.api.check_call(ANN, lease_id=lease, loads=True)
    assert refused is not None and refused.status == 503 and code(refused) == "preempting"
    notice = refused.body["error"]["studioforge"]["preemption"]
    assert notice["at_deadline"] == "forced" and notice["devices"] == [0]
    assert code(rig.api.check_call(BOB, lease_id=lease)) == "not_your_lease"


# -- events --------------------------------------------------------------------------------


def test_every_event_the_core_makes_fits_the_contract(rig: Rig) -> None:
    rig.ask(ANN, [0], priority=3, idle_ttl_s=600, client_capabilities=["preempt_notice"])
    rig.pass_time(130)
    rig.ask(BOB, [0], priority=1)
    rig.pass_time(90)
    rig.send(ADMIN, "PATCH", f"{BASE}/tenants/new-one", {"default_priority": 2})
    events = [e for _, _, e in rig.service.events.after(0)[0]]
    kinds = {e["type"].rsplit("studioforge.", 1)[1] for e in events}
    assert kinds >= {
        *("lease.granted", "request.queued", "request.updated", "lease.preempt_notice"),
        *("lease.preempted", "policy.changed"),
    }
    assert [schema_errors("event", e) for e in events] == [[] for _ in events]
    assert [int(e["id"]) for e in events] == sorted(int(e["id"]) for e in events)


def test_a_stream_resumes_or_says_that_it_cannot(rig: Rig) -> None:
    rig.ask(ANN, [0])
    first = rig.service.events.last_id
    rig.ask(ANN, [1])
    resumed = rig.api.open_stream(ANN, str(first)).take()
    assert resumed[0].startswith(":") and len(resumed) > 1
    assert all(int(f.split("\n")[0].removeprefix("id: ")) > first for f in resumed[1:])
    lost = rig.api.open_stream(ANN, "999999").take()
    assert "sync.required" in lost[1] and len(lost) == 2


def test_old_events_are_forgotten_and_the_gap_is_told() -> None:
    log = EventLog(keep_s=100, keep_count=3)
    for n in range(5):
        log.append(EventNote("device.free", f"devices/{n}", None, {}), float(n))
    assert [i for i, _, _ in log.after(3)[0]] == [4, 5] and not log.after(3)[1]
    assert log.after(1)[1] and not log.after(2)[1]
    log.append(EventNote("device.free", "devices/9", None, {}), 200.0)
    assert log.after(4)[1], "five was too old by then"


def test_others_events_carry_no_ids_of_what_follows() -> None:
    event = {"data": {"tenant": "a", "devices": [1], "successor_request": "rq_1", "label": "x"}}
    assert visible(event, own=True) is event
    assert visible(event, own=False)["data"] == {"tenant": "a", "devices": [1]}


def test_the_number_of_streams_is_limited() -> None:
    rig = Rig(policy={**POLICY, "settings": {"event_streams": 1}})
    one = rig.api.open_stream(ANN, None)
    with pytest.raises(BrokerRefusal, match="Too many"):
        rig.api.open_stream(BOB, None)
    one.close()
    one.close()
    rig.api.open_stream(BOB, None)


def test_a_listening_owner_keeps_its_ticket_alive(rig: Rig) -> None:
    rig.ask(BOB, [0], idle_ttl_s=100000)
    rig.ask(ANN, [0])
    stream = rig.api.open_stream(ANN, None)
    for _ in range(40):
        rig.pass_time(60)
        stream.take()
    assert len(rig.service.broker.queue()) == 1
    stream.close()
    rig.pass_time(1000)
    assert not rig.service.broker.queue()


def test_webhook_headers_are_those_the_client_library_checks() -> None:
    from studioforge_tenant import WebhookVerifier, new_webhook_secret

    secret = new_webhook_secret()
    headers = signature_headers(secret, "7", 1000, b"{}")
    assert WebhookVerifier(secret, clock=lambda: 1000.0).verify(headers, b"{}") == "ok"


# -- what whom may see ---------------------------------------------------------------------


def busy_rig(rig: Rig) -> None:
    rig.ask(ANN, [0], job_id="job-ann", label="label-ann")
    rig.ask(ANN, [0], job_id="job-ann-2", label="label-ann")
    model = Resident("secret/model-name", (2,), {2: 8.0}, "tenant-a", 3, ready_at=0.0)
    stranger = Process(3, 77, 1.0, 5.0, name="secret.exe")
    cards = (*rig.world.reading().cards[:2], Card(2, "x", 24.0, 16.0), Card(3, "x", 24.0, 19.0))
    reading = Reading(
        cards, (Process(2, 5, 1.0, 8.0, "server"), stranger), (model,), commit_free_gib=100.0
    )
    rig.pass_time(15, reading)


def test_the_state_fits_the_contract_for_everybody(rig: Rig) -> None:
    busy_rig(rig)
    for caller in (ADMIN, ANN, BOB):
        state = rig.api.handle(Call("GET", f"{BASE}/state", caller)).body
        assert schema_errors("state", state) == []


def test_memory_no_lease_explains_is_a_state_of_its_own(rig: Rig) -> None:
    busy_rig(rig)
    state = rig.api.handle(Call("GET", f"{BASE}/state", BOB)).body
    assert [d["status"] for d in state["devices"]] == ["leased", "free", "resident", "occupied"]
    found = state["devices"][3]["occupied"]
    assert (found["by"], found["gib"], found["attributed"]) == ("outside_broker", 5.0, True)
    assert "processes" not in found


def test_others_see_tenant_class_and_cards_and_no_more(rig: Rig) -> None:
    busy_rig(rig)
    seen = {
        who: json.dumps(rig.api.handle(Call("GET", f"{BASE}/state", caller)).body)
        for who, caller in (("admin", ADMIN), ("ann", ANN), ("bob", BOB))
    }
    for private in ("job-ann", "label-ann"):
        assert private in seen["admin"] and private in seen["ann"] and private not in seen["bob"]
    for private in ("secret/model-name", "secret.exe"):
        assert private in seen["admin"]
        assert private not in seen["ann"] and private not in seen["bob"]
    tickets = json.dumps(rig.api.handle(Call("GET", f"{BASE}/requests", BOB)).body)
    assert "job-ann" not in tickets


def test_an_old_caller_sees_others_leases_as_ever_and_a_new_one_filtered(rig: Rig) -> None:
    """An emptied ``model_ids`` would tell an old client that nothing may be loaded there."""
    lease = rig.ask(ANN, [0], job_id="job-ann").body["id"]
    today = {"id": lease, "holder": "bench-main", "model_ids": ["m"], "reason": "r", "job_id": "j"}
    new = {"x-sf-protocol": "vt.2"}
    assert rig.api.list_row(BOB, {}, lease, today) == {**today, "job_id": None}
    assert rig.api.list_row(ANN, new, lease, today) == today
    assert rig.api.list_row(BOB, {}, "unknown", today) == today, "not the broker's business"
    cut = rig.api.list_row(BOB, new, lease, today)
    assert cut == {"id": lease, "holder": "tenant-a", "holder_family": "tenant", "filtered": True}


def test_labels_nobody_mapped_are_warned_about_once_and_again_at_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warned: list[str] = []
    # Not caplog: other tests of the suite configure logging, and then nothing reaches the root.
    monkeypatch.setattr(service.log, "warning", lambda text, *args: warned.append(text % args))
    rig = Rig(tmp_path / "state.sqlite3")
    stranger = Caller("key:k-x", label="Some Program 7")
    rig.ask(stranger, [0], idle_ttl_s=900)
    rig.ask(stranger, [1], job_id="second")
    assert len(warned) == 1 and "'Some Program 7' matches no tenant" in warned[0]
    state = rig.api.handle(Call("GET", f"{BASE}/state", ADMIN)).body
    assert state["unmatched_labels"] == ["Some Program 7"]
    Rig(tmp_path / "state.sqlite3")
    assert len(warned) == 2, "from the lease that stands"


def test_an_override_in_observe_mode_says_that_it_does_nothing(rig: Rig) -> None:
    rig.api = BrokerApi(rig.service, mode="observe")
    body = {**pause(), "target": {"tenant": "tenant-b"}}
    made = rig.send(ADMIN, "POST", f"{BASE}/overrides", body)
    assert made.status == 201 and made.body["enforced"] is False
    refused = rig.ask(ANN, [0])
    assert (refused.status, refused.body["error"]["code"]) == (409, "broker_disabled")


def test_secrets_are_never_shown(rig: Rig) -> None:
    secret = "whsec_" + "QUJD" * 11  # scrub-ok: test fixture
    policy = {**POLICY, "tenants": [{"name": "tenant-a", "callback_hosts": ["127.0.0.1"]}]}
    rig = Rig(policy=policy)
    callback = {"url": "http://127.0.0.1:9/hook", "secret": secret}
    reply = rig.ask(ANN, [0], callback=callback, vacate_token="tok-very-secret")
    assert reply.status == 200
    shown = [reply.body, *(rig.api.handle(Call("GET", f"{BASE}/state", ADMIN)).body,)]
    shown += [e for _, _, e in rig.service.events.after(0)[0]]
    text = json.dumps(shown) + repr(rig.service.broker.leases)
    assert secret not in text and "tok-very-secret" not in text
    lent = next(iter(rig.service.broker.leases.values())).spec.passthrough
    assert lent["callback"]["secret"] == secret, "the integration still gets it"


def test_a_callback_outside_the_allow_list_is_refused(rig: Rig) -> None:
    callback = {"url": "http://192.0.2.1/x", "secret": "whsec_" + "QUJD" * 11}
    reply = rig.ask(ANN, [0], callback=callback)
    assert (reply.status, reply.body["error"]["code"]) == (400, "callback_refused")


def test_an_etag_changes_with_the_picture_not_with_the_clock(rig: Rig) -> None:
    first = rig.api.handle(Call("GET", f"{BASE}/state", BOB))
    rig.pass_time(10)
    seen = {"if-none-match": first.headers["ETag"]}
    assert rig.api.handle(Call("GET", f"{BASE}/state", BOB, headers=seen)).status == 304
    rig.ask(ANN, [0])
    assert rig.api.handle(Call("GET", f"{BASE}/state", BOB, headers=seen)).status == 200


def test_only_protected_ways_in_are_answered(rig: Rig) -> None:
    reply = rig.api.handle(Call("GET", f"{BASE}/state", BOB, network="lan"))
    assert (reply.status, reply.body["code"]) == (403, "insecure_transport")
    row = {"tenants": ["tenant-b"], "default_tenant": "tenant-b", "networks": ["tailnet"]}
    rig.send(ADMIN, "PUT", f"{BASE}/keys/k-bob/policy", row)
    assert rig.api.handle(Call("GET", f"{BASE}/whoami", BOB)).status == 403
    assert rig.api.handle(Call("GET", f"{BASE}/whoami", BOB, network="tailnet")).status == 200


# -- reading requests ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "param"),
    [
        ({"claims": []}, "claims"),
        ({"claims": [{}], "devices": [0]}, "devices"),
        ({"claims": [{"mode": "shared"}]}, "claims[0].vram_gib"),
        ({"claims": [{"colour": 1}]}, "claims[0].colour"),
        ({"devices": [0, 0]}, "devices"),
        ({"devices": [True]}, "devices"),
        ({"devices": [0], "prefer": [1]}, "prefer"),
        ({"devices": "all"}, "devices"),
        ({"priority": True}, "priority"),
        ({"priority": 0}, "priority"),
        ({"job_id": "My holiday video"}, "job_id"),
        ({"label": "x" * 41}, "label"),
        ({"label": "two words"}, "label"),
        ({"keepalive_s": 1000, "priority": 2}, "keepalive_s"),
        ({"keepalive_s": 7201}, "keepalive_s"),
        ({"termination_grace_period_seconds": 181}, "termination_grace_period_seconds"),
        ({"host_memory_gib": "50"}, "host_memory_gib"),
        ({"host_memory_gib": float("nan")}, "host_memory_gib"),
        ({"max_wait_s": 604801}, "max_wait_s"),
        ({"client_capabilities": ["fly"]}, "client_capabilities"),
        ({"callback": {"url": "http://127.0.0.1/", "secret": "whsec_short"}}, "callback.secret"),
        ({"usage": {"pids": ["1"]}}, "usage"),
        ({"protocol": "vt.3"}, "protocol"),
        ({"queue": 1}, "queue"),
    ],
)
def test_a_wrong_field_is_named(body: dict[str, Any], param: str) -> None:
    with pytest.raises(BrokerRefusal) as caught:
        wire.read_acquire(body, None, Limits(), local=True)
    assert caught.value.code == "invalid_request_error" and caught.value.param == param


def test_the_documented_request_is_read_as_meant() -> None:
    body = {
        "holder": "video-pipeline",
        "protocol": "vt.2",
        "priority": 2,
        "job_id": "k3v9",
        "claims": [
            {"name": "render", "count": 1, "min_free_gib": 30, "prefer": [1, 0]},
            {"name": "helper", "count": 1, "min_free_gib": 20, "prefer": [2, 3], "optional": True},
        ],
        "host_memory_gib": 50,
        "expected_duration_s": 5400,
        "termination_grace_period_seconds": 90,
        "idle_ttl_s": 90,
        "max_wait_s": 86400,
        "new_field": 1,
        "reason": "private words",
    }
    read = wire.read_acquire(body, "respond-async, wait=5", Limits(), local=True)
    assert read.queue and read.prefer_wait_s == 5
    assert [c.prefer for c in read.spec.claims] == [(1, 0), (2, 3)]
    assert (read.spec.host_memory_gib, read.spec.grace_s, read.spec.ttl_s) == (50.0, 90.0, 90.0)
    assert not read.spec.accepts_preemption, "queueing does not make anybody preemptible"
    assert read.warnings == ("unknown field ignored: new_field",)
    assert "private words" not in repr(read.spec)


@pytest.mark.parametrize(
    ("body", "prefer", "is_new"),
    [
        ({"devices": [0], "holder": "x", "priority": 1, "force": True}, None, False),
        ({"devices": "auto", "vacate_url": "http://127.0.0.1/", "queue": False}, None, False),
        ({"devices": [0]}, "respond-async", True),
        ({"devices": [0], "queue": True}, None, True),
        ({"devices": [0], "client_capabilities": []}, None, True),
        ({"devices": [0]}, "wait=10", False),
        ("nonsense", "respond-async", False),
    ],
)
def test_only_an_opt_in_reaches_the_broker(body: Any, prefer: str | None, is_new: bool) -> None:
    assert opted_in(body, prefer) is is_new


def test_process_ids_count_only_from_this_machine() -> None:
    body = {"usage": {"pids": [12]}}
    assert wire.read_acquire(body, None, Limits(), local=True).spec.pids == (12,)
    assert wire.read_acquire(body, None, Limits(), local=False).spec.pids == ()


def test_the_service_answers_a_plain_refusal_when_a_direct_grant_fails(rig: Rig) -> None:
    rig.world.refuse_grants = True
    with pytest.raises(BrokerRefusal) as caught:
        rig.service.submit(ANN, Spec(vt2=False), queue=False)
    assert caught.value.code in ("broker_not_ready", "lease_conflict")
    assert not any(x.standing for x in rig.service.broker.leases.values())
    assert not any(isinstance(r, Request) and r.waiting for r in rig.service.broker.queue())
