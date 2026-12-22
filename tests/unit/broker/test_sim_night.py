# SPDX-License-Identifier: MIT-0
"""Lending, broken readings, old clients, ceilings and the night window (scenarios 11-18)."""

from __future__ import annotations

import json
from pathlib import Path

from studioforge.broker import simulator as s
from studioforge.broker.model import (
    BrokerRefusal,
    Card,
    GrantLease,
    RestoreResident,
    Spec,
)

H = 3600.0
EXAMPLES = Path(__file__).parents[3] / "docs" / "contracts" / "broker" / "examples"
LONG = {"poll_s": 30.0, "ttl_s": 240.0}


def _bench_lanes(sim: s.Sim, cards: range) -> list[s.Job]:
    return [sim.job("bench", devices=(d,), item_s=300) for d in cards]


def _cards_of(sim: s.Sim, since: float, until: float) -> set[int]:
    return {d for t, g in sim.did(GrantLease) if since <= t <= until for d in g.devices}


def test_lent_cards_go_to_nobody_and_nothing_is_restored_onto_them():
    """``owner`` until a time: lanes leave, the queue gets nothing, a displaced model stays out,
    and ``unfree`` clears only what the script itself set."""
    sim = s.Sim()
    sim.load_model("example/embed-small", (2,), "embedder", 3, gib=4)
    lanes = _bench_lanes(sim, range(4))
    script = sim.add(s.LendScript(lanes[2:]))
    panel = sim.call(
        "add_override",
        s.OWNER,
        "reserve_devices",
        devices=(1,),
        tenant="video-pipeline",
    )
    sim.run(300)
    assert script.free((2, 3), 2 * H) == "reserved"
    start = sim.t
    sim.run(60)
    assert not [p for p in sim.world.processes.values() if {2, 3} & set(p.gib)]
    person = sim.job("voice-server", devices=(2,), priority=1)
    sim.run(H)
    assert not person.grants
    assert sim.broker.requests[person.request_id].blocked_by[0]["code"] == "reserved"
    assert not {2, 3} & _cards_of(sim, start, sim.t)
    assert not sim.did(RestoreResident) and "example/embed-small" not in sim.world.models
    refused = sim.call("clear_override", script.caller, panel.id)
    assert isinstance(refused, BrokerRefusal) and refused.code == "not_your_override"
    person.quit()
    script.unfree()
    assert list(sim.broker.overrides) == [panel.id]
    sim.run_until(lambda: all(lane.running for lane in lanes[2:]), 120)


def test_lending_works_when_the_broker_refuses_or_is_down():
    """The script asks first and then pauses its own work whatever the answer was."""
    sim = s.Sim()
    lanes = _bench_lanes(sim, range(4))
    script = sim.add(s.LendScript(lanes[2:]))
    sim.restart(down_s=900)
    assert script.free((2, 3), H) == "down"
    assert not [p for p in sim.world.processes.values() if {2, 3} & set(p.gib)]
    sim.run(1200)
    assert sim.restarts == 1 and script.mine == []
    script.unfree()
    sim.run_until(lambda: all(lane.running for lane in lanes[2:]), 300)
    sim.call("add_override", s.OWNER, "reserve_devices", devices=(2,), tenant="owner")
    assert script.free((2, 3), H) == "override_conflict"
    sim.run(60)
    assert not [p for p in sim.world.processes.values() if {2, 3} & set(p.gib)]


def test_with_0_bytes_on_every_card_nothing_is_granted_and_the_queue_stays():
    """A broken reading stops everything and changes nothing; it goes on afterwards."""
    sim = s.Sim()
    holders = [sim.job("video-pipeline", devices=(d,), work_s=600) for d in range(4)]
    waiting = [sim.job("translator", devices=(d,), work_s=300) for d in range(4)]
    sim.run(300)
    sim.world.zero_cards = {0, 1, 2, 3}
    sim.run(20 * 60)
    assert all(h.finished for h in holders), "work in progress goes on and ends"
    assert [w.state for w in waiting] == ["waiting"] * 4 and not any(w.grants for w in waiting)
    assert sim.broker.ready() == (False, "probe_unhealthy")
    ticket = sim.broker.requests[waiting[0].request_id]
    assert ticket.blocked_by[0]["code"] == "probe_unhealthy"
    sim.world.zero_cards = {3}
    sim.run(120)
    assert not any(w.grants for w in waiting), "one card at 0 bytes: the whole reading is wrong"
    sim.world.zero_cards = set()
    sim.run_until(lambda: all(w.grants for w in waiting), 60)


def test_a_vt1_bench_lane_is_never_cut_whatever_class_asks():
    """It is asked and no more, for 20 h, by class 2, class 1, the owner and a reservation."""
    sim = s.Sim()
    lane = sim.job(
        "bench", devices=(0,), vt2=False, vacate=True, program="model", ignore=True, ttl_s=240
    )
    two = sim.job("video-pipeline", devices=(0,), **LONG)
    one = sim.job("voice-server", devices=(0,), priority=1, **LONG)
    sim.run(4 * H)
    sim.call("add_override", s.OWNER, "outrank_all", target={"tenant": "voice-server"})
    sim.run(4 * H)
    sim.call("add_override", s.OWNER, "reserve_devices", devices=(0,), preempt=True)
    sim.run(12 * H)
    lease = sim.lease(lane.lease_id)
    assert lease.standing and lease.preempt_mode == "ask" and lane.running
    assert not one.grants and not two.grants and not sim.forced()
    assert sim.broker.requests[one.request_id].blocked_by[0]["code"] in ("held", "reserved")


def test_the_same_bench_lane_is_cut_once_it_opts_in():
    """``preempt_notice`` is the whole difference."""
    sim = s.Sim()
    lane = sim.job("bench", devices=(0,), vacate=True, program="model", ignore=True, ttl_s=240)
    sim.run(300)
    one = sim.job("voice-server", devices=(0,), priority=1, **LONG)
    sim.run_until(lambda: one.grants, 120)
    assert 45 <= one.grants[0].waited_s <= 65
    assert [a.tenant for _, a in sim.forced()] == ["bench"]
    assert lane.preempted and not lane.failures


def test_old_clients_keep_their_answers_lease_conflict_and_no_tickets():
    """A call without queueing is answered as ``vt.1`` answered it: a lease at once or
    ``lease_conflict`` with the reason beside it; the class it sent is the class it has."""
    sim = s.Sim(s.policy_document(settings={"vt1_refuse_occupied": True}))
    sim.job("bench", devices=(0,))
    sim.world.stray[1] = 8.0
    sim.call("add_override", s.OWNER, "reserve_devices", devices=(2,), tenant="owner")
    sim.run(30)
    words = {}
    for card in (0, 1, 2):
        old = sim.job("translator", devices=(card,), vt2=False, priority=1, retry_s=10 * H)
        ((_, code, details),) = old.refusals
        assert code == "lease_conflict"
        words[card] = details["studioforge_code"]
    assert words == {0: "lease_conflict", 1: "occupied", 2: "reserved"}
    free = sim.job("translator", devices=(3,), vt2=False, priority=1)
    lease = sim.lease(free.lease_id)
    assert (lease.phase, lease.priority, lease.priority_requested) == ("active", 1, 1)
    assert not [r for r in sim.broker.requests.values() if r.waiting], "no ticket for vt.1"
    sim.run(2 * H)
    assert lease.standing and lease.preemption is None


#: Who calls: label, key under the split policy, key under the shared one, model id.
CALLERS = [
    ("bench", "k-bench", "k-general", None),
    ("bench-judge", "k-bench", "k-general", None),
    ("translator", "k-translator", "k-general", "example/translate-7b"),
    ("chat-fallback", "k-interactive", "k-general", "example/chat-fallback"),
    ("doc-assistant", "k-interactive", "k-general", "example/doc-reader"),
    ("embedder", "k-interactive", "k-general", "example/embed-small"),
]


def _policy(name: str) -> dict:
    return json.loads((EXAMPLES / f"policy.{name}.json").read_text(encoding="utf-8"))


def _classes(policy: str, asked: int | None) -> dict[str, int]:
    """Lanes by a lease, the others by an inference call with their model."""
    sim = s.Sim(_policy(policy))
    out = {}
    for label, split, shared, model in CALLERS:
        key = split if policy == "split-keys" else shared
        if model is None:
            job = sim.job(label, key=key, priority=asked, program="none")
            out[label] = sim.lease(job.lease_id).priority
            job.quit()
            sim.run(10)
        else:
            caller = s.Job(label, key=key).caller
            out[label] = sim.policy.identify_call(caller, model, asked).effective.priority
    return out


def test_the_split_key_and_the_shared_key_policy_give_every_caller_the_same_class():
    """Without asking: 3, 3, 3, 1, 2, 3. Asking for class 1: the ceilings are 2 (the lanes, by
    tenant and general key), 3 (translator) and 1 (who a model rule recognises)."""
    for asked in (None, 1):
        split, shared = _classes("split-keys", asked), _classes("shared-key", asked)
        assert split == shared, asked
    assert _classes("shared-key", None) == {
        "bench": 3,
        "bench-judge": 3,
        "translator": 3,
        "chat-fallback": 1,
        "doc-assistant": 2,
        "embedder": 3,
    }
    assert _classes("shared-key", 1) == {
        "bench": 2,
        "bench-judge": 2,
        "translator": 3,
        "chat-fallback": 1,
        "doc-assistant": 1,
        "embedder": 1,
    }


def test_a_model_rule_never_raises_a_lease_so_the_general_key_caps_it_at_2():
    """Model rules are not used for lease requests; only there do the two policies differ."""
    got = {}
    for name, key in (("split-keys", "k-interactive"), ("shared-key", "k-general")):
        sim = s.Sim(_policy(name))
        job = sim.job("chat-fallback", key=key, priority=1, program="none")
        got[name] = sim.lease(job.lease_id).priority
    assert got == {"split-keys": 1, "shared-key": 2}


def _night() -> tuple[s.Sim, list[s.Job], s.Job]:
    """A class 2 job from midnight on card 0, four lanes from 00:30."""
    sim = s.Sim(start="00:00")
    early = sim.job("video-pipeline", devices=(0,), **LONG)
    sim.run_to(sim.clock_t("00:30"))
    lanes = [
        sim.job(name, work_s=2400, repeat=True, **LONG)
        for name in ("bench", "bench", "bench-judge", "bench-judge")
    ]
    return sim, lanes, early


def test_in_the_night_window_the_lanes_come_first_although_class_2_work_waits():
    """01:00-06:00: a lane takes every card that frees, a class 2 job asked at 01:05 waits for
    the window to end, and a class 2 lease that already ran keeps its card until its term: at
    04:00 it is asked to hand over to the lane that waits."""
    sim, lanes, early = _night()
    sim.run_to(sim.clock_t("01:05"))
    video = sim.job("video-pipeline", **LONG)
    sim.run_to(sim.clock_t("03:59"))
    assert not video.grants and not early.notices
    assert sum(lane.running for lane in lanes) == 3, "the fourth waits for the early job's card"
    assert early.running
    sim.run_to(sim.clock_t("04:05"))
    assert [reason for _, reason, _ in early.notices] == ["term_ended"]
    assert sum(lane.running for lane in lanes) == 4 and not video.grants
    sim.run_to(sim.clock_t("06:10"))
    assert video.grants
    assert sim.clock_t("06:00") <= video.grants[0].at <= sim.clock_t("06:05")
    lane_h = sum(sim.metrics.card_s[t][0] for t in ("bench", "bench-judge")) / H
    assert lane_h >= 3 * 5 - 0.5, lane_h


def test_in_the_window_a_persons_benchmark_and_class_1_still_get_in():
    """A class 2 benchmark at 03:00 cuts a window lane of its own tenants; class 1 at 03:50
    cuts one too."""
    sim, lanes, _ = _night()
    sim.run_to(sim.clock_t("03:00"))
    person = sim.job("bench", priority=2, work_s=900, **LONG)
    sim.run_until(lambda: person.grants, 300)
    assert person.grants[0].waited_s <= 180
    sim.run_to(sim.clock_t("03:50"))
    voice = sim.job("voice-server", priority=1, work_s=600, **LONG)
    sim.run_until(lambda: voice.grants, 300)
    assert voice.grants[0].waited_s <= 120
    assert sum(len(lane.preempted) for lane in lanes) >= 2 and not sim.forced()


def _one_small_card() -> s.Sim:
    return s.Sim(cards=[Card(2, s.SMALL, 24.0, 24.0)], start="00:00")


def _slots(sim: s.Sim) -> list[s.Job]:
    return [
        sim.add(
            s.Job("translator", class_key=s.SMALL, work_s=1200, **LONG),
            sim.clock_t(f"{hour:02d}:45"),
        )
        for hour in range(10)
    ]


def test_hourly_translator_slots_alternate_with_the_small_model_lane_and_none_starves():
    """Ten slots 00:45-09:45 on one 24 GiB card beside a lane with 30 min models: every slot
    starts within two lane runs (61 min)."""
    sim = _one_small_card()
    lane = sim.job("bench-judge", class_key=s.SMALL, work_s=1800, repeat=True, **LONG)
    slots = _slots(sim)
    sim.run_to(sim.clock_t("11:30"))
    waits = [slot.grants[0].waited_s for slot in slots]
    assert all(slot.finished for slot in slots)
    assert max(waits) <= 61 * 60, [round(w / 60) for w in waits]
    night = [g.tenant for t, g in sim.did(GrantLease) if sim.clock_t("01:00") < t < 6 * H]
    assert {"translator", "bench-judge"} <= set(night)
    assert "translator,translator" not in ",".join(night)
    assert lane.finished >= 10


def test_a_lane_that_keeps_one_lease_all_night_still_takes_turns_with_the_translator():
    """``turn_s`` is 2 h; a slot at 01:45 should not wait for the window to end."""
    sim = _one_small_card()
    sim.run_to(sim.clock_t("01:00"))
    sim.job("bench-judge", class_key=s.SMALL, **LONG)
    sim.run_to(sim.clock_t("01:45"))
    slot = sim.job("translator", class_key=s.SMALL, work_s=1200, **LONG)
    sim.run_to(sim.clock_t("06:00"))
    assert slot.grants


def test_a_turn_counts_only_on_the_card_it_is_due():
    """Turn on the small card only; the big card that frees belongs to the waiting class 2."""
    cards = [Card(0, s.BIG, 32.0, 32.0), Card(1, s.SMALL, 24.0, 24.0)]
    sim = s.Sim(cards=cards, start="02:00")
    on_big = sim.job("video-pipeline", devices=(0,), **LONG)
    on_small = sim.job("video-pipeline", devices=(1,), **LONG)
    third = sim.job("translator", work_s=600, **LONG)
    sim.run(30)
    sim.job("bench-judge", class_key=s.SMALL, **LONG)
    on_small.quit()
    sim.run(60)
    sim.job("bench-judge", class_key=s.SMALL, **LONG)
    second = sim.job("doc-assistant", work_s=600, **LONG)
    on_big.quit()
    sim.run(60)
    assert second.grants and not third.grants


def test_outside_the_window_the_lanes_run_whenever_nothing_better_wants_the_cards():
    """All four cards all afternoon but for one two-card job; the lanes come straight back."""
    sim = s.Sim(start="12:00")
    lanes = [sim.job("bench", work_s=3000, repeat=True, **LONG) for _ in range(4)]
    sim.run(H)
    video = sim.job("video-pipeline", cards=2, work_s=H, **LONG)
    sim.run(5 * H)
    assert video.finished == 1 and video.grants[0].waited_s <= 90
    assert all(lane.running for lane in lanes)
    used = sum(sum(v) for v in sim.metrics.card_s.values()) / (4 * sim.t)
    assert used >= 0.97, used


def test_a_lease_request_without_a_key_row_is_no_better_than_an_unknown_tenant():
    """A label alone raises nothing: an unknown tenant is class 3."""
    sim = s.Sim()
    sim.run(0)
    got = sim.call("submit", s.Job("made-up").caller, Spec(priority=1), queue=False)
    assert got.priority == 3
