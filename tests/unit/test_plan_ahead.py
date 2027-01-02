# SPDX-License-Identifier: MIT-0
"""Needs instead of card numbers, bookings with a start, one plan, and where to move to (D116)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from studioforge.core import broker_reading
from studioforge.core.leases import lease_from_row, lease_row
from studioforge.gui import broker_view as bv
from tests.unit.test_broker_observe import BASE, LOOPBACK, make_app, valid
from tests.unit.test_lease_vacate import Recorder
from tests.unit.test_tenant_sdk import SDK_SRC  # noqa: F401 - puts the client package on the path

#: What both disks have free.
FREE = {"gib": 500.0}
BIG, SMALL = "sm_120-32g", "sm_86-24g"
POLICY = {
    "schema": "studioforge.broker.policy/v1",
    "tenants": [
        {"name": "video", "priority_ceiling": 1},
        {"name": "images", "priority_ceiling": 2},
        {"name": "translate"},
    ],
}
IMAGES = {"holder": "images", "priority": 2, "vacate_url": "http://127.0.0.1:8123/vacate"}


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(broker_reading, "disk", lambda _path: (1000.0, FREE["gib"]))
    monkeypatch.setitem(FREE, "gib", 500.0)
    built = make_app(tmp_path, policy=POLICY)
    built.state.manager._vacate_sender = Recorder()
    return built


@pytest.fixture
def http(app: Any) -> Iterator[TestClient]:
    with TestClient(app, client=LOOPBACK) as client:
        app.state.broker.start()
        yield client


def take(http: TestClient, **body: Any) -> Any:
    reply = http.post("/api/leases", json=body)
    assert reply.status_code == 200, reply.text
    return reply.json()


def book(http: TestClient, tenant: str | None, **body: Any) -> Any:
    body = {"kind": "reserve_devices", "tenant": tenant, **body}
    return http.post(f"{BASE}/overrides", json=body)


def plan(http: TestClient, app: Any) -> Any:
    app.state.broker.round()
    document = http.get(f"{BASE}/plan").json()
    assert valid("plan", document) == []
    return document


def asked(http: TestClient, app: Any, devices: list[int]) -> dict[str, Any]:
    """The vacate request that a better class on ``devices`` causes."""
    reply = http.post("/api/leases", json={"devices": devices, "holder": "video", "priority": 1})
    assert reply.status_code == 409
    assert reply.json()["error"]["code"] == "lease_vacating"
    http.get("/health")  # one more turn of the loop: the request is sent beside the answer
    body: dict[str, Any] = app.state.manager._vacate_sender.calls[-1][1]
    return body


# -- what a lease needs ------------------------------------------------------------------------


def test_a_request_names_a_class_and_gets_a_card_of_it(http: TestClient) -> None:
    got = take(http, holder="translate", class_keys=[SMALL], min_free_gib=10)
    assert got["devices"] == [2]
    assert got["needs"]["class_keys"] == [SMALL]
    refused = http.post("/api/leases", json={"devices": "auto", "class_keys": ["sm_999-1g"]})
    assert refused.status_code == 400
    assert "sm_999-1g" in refused.json()["error"]["message"]


def test_a_lease_that_says_nothing_looks_as_before(http: TestClient) -> None:
    got = take(http, holder="translate", devices=[2])
    assert "needs" not in got and "vacate_move_to" not in got


def test_what_it_needs_survives_a_restart(http: TestClient, app: Any) -> None:
    got = take(http, holder="video", host_memory_gib=85, expected_duration_s=3600)
    stored = {row["id"]: row for row in app.state.db.list_leases()}[got["id"]]
    again = lease_from_row(stored)
    assert again.needs is not None and again.needs.host_memory_gib == 85
    assert lease_row(again)["needs"] == got["needs"]


def test_the_holder_may_say_anew_how_long_it_takes(http: TestClient, app: Any) -> None:
    got = take(http, holder="video", devices=[1], expected_duration_s=60)
    path = f"/api/leases/{got['id']}"
    later = http.patch(path, json={"renew_time": "now", "expected_remaining_s": 7200}).json()
    assert later["needs"]["expected_end_at"] == pytest.approx(time.time() + 7200, abs=5)
    assert plan(http, app)["cards"][1]["now"]["until_in_s"] == pytest.approx(7200, abs=5)


# -- bookings and the plan ---------------------------------------------------------------------


def test_the_plan_says_who_has_a_card_until_when_and_who_is_next(
    http: TestClient, app: Any
) -> None:
    take(http, devices=[1], holder="video", expected_duration_s=3600, host_memory_gib=85)
    made = book(http, "images", devices=[1], starts_in_s=3600, for_s=1800, host_memory_gib=10)
    assert made.status_code == 201, made.text
    assert valid("override", made.json()) == []
    pause = {"kind": "pause_tenant", "target": {"tenants": ["translate"]}, "for_s": 600}
    http.post(f"{BASE}/overrides", json={**pause, "devices": [0]})

    document = plan(http, app)
    zero, one, *_ = document["cards"]
    assert one["now"]["tenant"] == "video"
    assert one["now"]["until_in_s"] == pytest.approx(3600, abs=5)
    (next_one,) = one["bookings"]
    assert next_one["tenant"] == "images"
    assert next_one["from_in_s"] == pytest.approx(3600, abs=5)
    assert next_one["until_in_s"] == pytest.approx(5400, abs=5)
    assert zero["now"] is None and zero["kept_off"][0]["tenants"] == ["translate"]
    promised = {
        row["tenant"]: row["host_memory_gib"] for row in document["host_memory"]["promised"]
    }
    assert promised == {"video": 85, "images": 10}


def test_a_lease_without_an_end_says_so(http: TestClient, app: Any) -> None:
    take(http, devices=[0], holder="images")
    now = plan(http, app)["cards"][0]["now"]
    assert now["until"] is None and now["renew_by_in_s"] > 3000


def test_a_booking_by_number_takes_cards_that_are_free_by_then(http: TestClient, app: Any) -> None:
    app.state.broker.round()
    take(http, devices=[0], holder="images")  # says no end
    assert book(http, "video", count=1, class_keys=[BIG], for_s=600).json()["devices"] == [1]
    second = book(http, "translate", count=1, class_keys=[BIG], for_s=600)
    assert second.json()["devices"] == [0], "the other one is booked; this one has a holder"
    third = book(http, "video", count=1, class_keys=[BIG], for_s=600)
    assert third.json()["code"] == "override_conflict"
    later = book(http, "video", count=2, class_keys=[BIG], starts_in_s=700, for_s=600)
    assert later.json()["devices"] == [0, 1]
    assert book(http, "video", count=1, for_s=600).json()["devices"] == [2], "the smallest"
    assert book(http, "video", count=3, for_s=600).status_code == 400


# -- leases.plan_ahead -------------------------------------------------------------------------


def test_off_changes_no_placement_and_no_vacate_request(http: TestClient, app: Any) -> None:
    book(http, "video", devices=[0], starts_in_s=600, for_s=600)
    assert take(http, holder="images-x")["devices"] == [0], "as before"
    take(http, devices=[1], **IMAGES)
    assert "move_to" not in asked(http, app, [1])


def test_a_card_nobody_has_booked_comes_first(http: TestClient, app: Any) -> None:
    app.state.config.leases.plan_ahead = True
    book(http, "video", devices=[0], starts_in_s=3600, for_s=600)
    short = take(http, holder="translate", class_keys=[BIG], expected_duration_s=600)
    assert short["devices"] == [0], "done before the booking begins"
    http.delete(f"/api/leases/{short['id']}")
    assert take(http, holder="translate", class_keys=[BIG])["devices"] == [1]
    last = take(http, holder="translate", class_keys=[BIG])
    assert last["devices"] == [0], "a booking only orders the cards; nothing is refused"
    http.delete(f"/api/leases/{last['id']}")
    assert take(http, holder="video")["devices"] == [0], "its own booking comes first"


def test_a_holder_that_must_leave_is_told_where_to(http: TestClient, app: Any) -> None:
    app.state.config.leases.plan_ahead = True
    got = take(http, devices=[1], **IMAGES)
    before = time.time()
    request = asked(http, app, [1])
    assert request["move_to"] == [{"index": 0, "class_key": BIG, "free_gib": 31.0}]
    assert request["deadline_s"] == 180
    assert request["deadline_at"] == pytest.approx(before + 180, abs=5)
    now = plan(http, app)["cards"][1]["now"]
    assert now["asked_to_leave"] and now["move_to"] == [0]
    # It moves as it was told, and the one that asked gets the card.
    take(http, devices=[0], **IMAGES)
    http.delete(f"/api/leases/{got['id']}")
    assert take(http, devices=[1], holder="video", priority=1)["devices"] == [1]


def test_it_is_told_only_of_cards_that_fit(http: TestClient, app: Any) -> None:
    app.state.config.leases.plan_ahead = True
    take(http, devices=[0], holder="translate")
    take(http, devices=[1], **IMAGES)
    assert "move_to" not in asked(http, app, [1]), "it said nothing, so only its own class counts"


def test_it_may_say_that_a_smaller_card_will_do(http: TestClient, app: Any) -> None:
    app.state.config.leases.plan_ahead = True
    take(http, devices=[0], holder="translate")
    take(http, devices=[1], class_keys=[BIG, SMALL], **IMAGES)
    assert [card["index"] for card in asked(http, app, [1])["move_to"]] == [2]


def test_two_that_must_leave_are_not_sent_to_one_card(http: TestClient, app: Any) -> None:
    app.state.config.leases.plan_ahead = True
    for card in (0, 1):
        take(http, devices=[card], class_keys=[BIG, SMALL], **IMAGES)
    asked(http, app, [0, 1])
    told = [
        [c["index"] for c in body["move_to"]]
        for _, body, _ in app.state.manager._vacate_sender.calls
    ]
    assert told == [[2], [3]]


@pytest.mark.parametrize(
    ("needs", "starts_in_s", "offered"),
    [
        ({"expected_duration_s": 600}, 3600, True),
        ({"expected_duration_s": 7200}, 3600, False),
        ({}, 3600, False),
    ],
)
def test_it_is_not_sent_to_a_card_booked_within_its_time(
    http: TestClient, app: Any, needs: dict[str, Any], starts_in_s: int, offered: bool
) -> None:
    app.state.config.leases.plan_ahead = True
    take(http, devices=[1], **IMAGES, **needs)
    book(http, "translate", devices=[0], starts_in_s=starts_in_s, for_s=600)
    assert ("move_to" in asked(http, app, [1])) is offered


def test_the_client_package_reads_where_to_move() -> None:
    from studioforge_tenant.vacate import VacateRequest

    cards = [{"index": 0, "class_key": BIG, "free_gib": 31.0}]
    body = {"lease_id": "a", "devices": [1], "move_to": cards}
    assert VacateRequest.from_body(body, header_lease_id=None).move_to == cards
    assert VacateRequest.from_body({"devices": [1]}, header_lease_id=None).move_to == []


# -- a disk that is almost full ----------------------------------------------------------------


def test_a_low_disk_is_told_to_everybody_and_stops_nobody(http: TestClient, app: Any) -> None:
    runtime = app.state.broker

    def told() -> list[tuple[str, str]]:
        events, _ = runtime.service.events.after(0)
        found = [e for _, _, e in events if e["type"].endswith("disk.low")]
        assert all(valid("event", e) == [] for e in found)
        return [(e["data"]["resource"], e["data"]["level"]) for e in found]

    got = take(http, holder="images", devices=[0])
    path = f"/api/leases/{got['id']}"
    assert "disk_low" not in got and told() == []

    FREE["gib"] = 12.0
    runtime.round()
    runtime.round()
    assert told() == [("system_disk", "low"), ("model_disk", "low")], "once, not every round"
    row = {"disk": "system_disk", "free_gib": 12.0, "level": "low"}
    assert row in http.patch(path, json={"renew_time": "now"}).json()["disk_low"]
    assert row in http.post(f"{path}/touch").json()["disk_low"]
    assert row in take(http, holder="video", devices=[1])["disk_low"]
    assert plan(http, app)["model_disk"]["level"] == "low"

    for free, events in ((21.0, 2), (19.0, 2), (4.0, 4), (30.0, 4), (19.0, 6)):
        FREE["gib"] = free
        runtime.round()
        assert len(told()) == events, free
    FREE["gib"] = 500.0
    runtime.round()
    assert "disk_low" not in http.patch(path, json={"renew_time": "now"}).json()


# -- for agents, and for a person --------------------------------------------------------------


async def test_an_agent_reads_the_same_plan(app: Any) -> None:
    from studioforge.mcp.management import build_management_mcp
    from tests.unit.test_mcp import call

    await app.state.manager.grant_lease([1], holder="images", expected_duration_s=600)
    app.state.broker.round()
    document = await call(build_management_mcp(app.state), "gpu_plan")
    assert document.pop("ok") is True
    assert valid("plan", document) == []
    assert document["cards"][1]["now"]["holder"] == "images"

    app.state.broker = None
    refused = await call(build_management_mcp(app.state), "gpu_plan")
    assert refused["ok"] is False and "switched off" in str(refused)


def test_the_panel_says_it_in_words(http: TestClient, app: Any) -> None:
    app.state.config.leases.plan_ahead = True
    FREE["gib"] = 12.0
    take(http, devices=[1], expected_duration_s=5400, host_memory_gib=12, **IMAGES)
    asked(http, app, [1])
    book(http, "video", devices=[1], starts_in_s=3600, for_s=7200)
    rows = bv.plan_rows(plan(http, app))
    assert rows[0].title == "Card 0: free" and rows[0].lines == ["Nobody has booked it"]
    assert rows[1].title == "Card 1: images, requested"
    until, leave, then = rows[1].lines
    assert until.startswith("Until ") and until.endswith(("1h 29m left", "1h 30m left"))
    assert leave == "Asked to leave; it can move to card 0"
    assert then.startswith("Next: video from ")
    facts = {name: (text, warn) for name, text, warn in bv.plan_facts(plan(http, app))}
    assert facts["Waiting"] == ("Nobody", False)
    assert "images uses up to 12 GiB" in facts["System memory"][0]
    assert facts["Model disk"] == ("12 GiB free, almost full", True)


# -- found in a review -------------------------------------------------------------------------


def test_a_pause_that_names_no_cards_is_for_all_of_them(http: TestClient, app: Any) -> None:
    app.state.config.leases.plan_ahead = True
    app.state.broker.round()
    pause = {"kind": "pause_tenant", "target": {"tenants": ["images"]}, "for_s": 600}
    assert http.post(f"{BASE}/overrides", json=pause).status_code == 201
    assert app.state.broker.bookings("images", None, None, None) == {0: 1, 1: 1, 2: 1, 3: 1}
    assert app.state.broker.bookings("video", None, None, None) == {}
    take(http, devices=[1], **IMAGES)
    assert "move_to" not in asked(http, app, [1])


@pytest.mark.parametrize("value", ["1e999", "NaN", "-1", "true", "1" + "0" * 400])
def test_a_number_that_no_reply_can_carry_is_refused(http: TestClient, value: str) -> None:
    got = take(http, holder="video", devices=[1])
    path, json_body = f"/api/leases/{got['id']}", {"content-type": "application/json"}
    body = f'{{"renew_time": "now", "expected_remaining_s": {value}}}'
    assert http.patch(path, content=body, headers=json_body).status_code == 400
    for name in ("expected_duration_s", "host_memory_gib"):
        if value == "true":
            continue  # the route's own reading of a flag as 1 is older than this
        body = f'{{"devices": [2], "holder": "translate", "{name}": {value}}}'
        assert http.post("/api/leases", content=body, headers=json_body).status_code in (400, 422)
    body = f'{{"kind": "reserve_devices", "tenant": null, "devices": [3], "for_s": {value}}}'
    reply = http.post(f"{BASE}/overrides", content=body, headers=json_body)
    assert reply.status_code == 400
    again = http.post("/api/leases", json={"devices": [1], "holder": "translate"})
    assert again.status_code == 409, "the next caller gets its own answer"


def test_a_stored_infinity_does_not_come_back() -> None:
    row = {"id": "a", "devices": [0], "holder": "x", "created_at": 1.0, "last_activity_at": 1.0}
    assert lease_from_row({**row, "needs": {"expected_end_at": float("inf")}}).needs is None


def test_nothing_needed_may_be_said_as_zero(http: TestClient) -> None:
    got = take(http, devices=[1], holder="video", host_memory_gib=0, expected_duration_s=0)
    assert "needs" not in got


def test_a_booking_to_come_is_extended_from_its_start(http: TestClient, app: Any) -> None:
    app.state.broker.round()
    made = book(http, "video", devices=[1], starts_in_s=3600, for_s=1800).json()
    path = f"{BASE}/overrides/{made['id']}"
    longer = http.patch(path, json={"for_s": 3600}).json()
    assert longer["until"] - longer["from"] == pytest.approx(3600, abs=5)
    running = book(http, "video", devices=[2], for_s=600).json()
    path = f"{BASE}/overrides/{running['id']}"
    assert http.patch(path, json={"for_s": 900}).json()["until_in_s"] == pytest.approx(900, abs=5)


@pytest.mark.parametrize("wish", [{"class_keys": [BIG]}, {"min_free_gib": 30}])
def test_a_booking_of_named_cards_takes_no_wishes(http: TestClient, wish: dict[str, Any]) -> None:
    refused = book(http, "video", devices=[2], for_s=600, **wish)
    assert refused.status_code == 400 and refused.json()["param"] in wish
