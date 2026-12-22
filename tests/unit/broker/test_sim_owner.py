# SPDX-License-Identifier: MIT-0
"""The owner's decisions about loaded models (scenarios 19-23 and 27)."""

from __future__ import annotations

import pytest

from studioforge.broker import simulator as s
from studioforge.broker.model import DrainResident, UnloadResident

H = 3600.0
LONG = {"poll_s": 30.0, "ttl_s": 240.0}
CHAT = "example/chat"


def _chat(sim: s.Sim) -> None:
    """A chat model on card 0, used once now."""
    sim.load_model(CHAT, (0,), "chat-app", 1, gib=18)


def _fill(sim: s.Sim, *devices: int, tenant: str = "video-pipeline", **more) -> list[s.Job]:
    return [sim.job(tenant, devices=(d,), item_s=10 * H, **LONG, **more) for d in devices]


def _unloads(sim: s.Sim, model: str = CHAT) -> list[tuple[float, UnloadResident]]:
    return [(t, e) for t, e in sim.did(UnloadResident) if e.resident_id == model]


def test_a_chat_model_idle_29_minutes_stays_while_others_wait_and_goes_by_timer_at_30():
    """Class 2, class 3 and another class 1 all want its card; at 30 min the timer unloads it."""
    sim = s.Sim()
    _fill(sim, 1, 2, 3)
    _chat(sim)
    waiting = [
        sim.job(name, devices=(0,), priority=level, work_s=300, **LONG)
        for name, level in (("video-pipeline", 2), ("translator", 3), ("voice-server", 1))
    ]
    sim.run_to(29 * 60)
    assert CHAT in sim.world.models and not _unloads(sim) and not sim.did(DrainResident)
    assert not any(job.grants for job in waiting)
    sim.run_until(lambda: waiting[2].grants, 180)
    ((at, unload),) = _unloads(sim)
    assert 30 * 60 <= at <= 30 * 60 + 70 and not unload.forced
    assert not waiting[0].grants and not waiting[1].grants, "class 1 first"


def test_the_idle_timer_unloads_a_chat_model_with_nobody_waiting():
    """No request at all: still gone at 30 minutes, and it comes back only when asked for."""
    sim = s.Sim()
    _chat(sim)
    sim.run_to(29 * 60)
    assert CHAT in sim.world.models
    sim.run_to(32 * 60)
    assert CHAT not in sim.world.models and _unloads(sim)[0][1].reason == "timer"
    sim.run(2 * H)
    assert CHAT not in sim.world.models and sim.metrics.restores == 0


def test_use_starts_the_idle_time_again():
    """A turn at minute 25 moves the end to minute 55."""
    sim = s.Sim()
    _chat(sim)
    sim.run_to(25 * 60)
    sim.use_model(CHAT, busy=True)
    sim.run(20)
    sim.use_model(CHAT, busy=False)
    sim.run_to(54 * 60)
    assert CHAT in sim.world.models
    sim.run_to(58 * 60)
    assert CHAT not in sim.world.models
    assert 55 * 60 <= _unloads(sim)[0][0] <= 55 * 60 + 100


def _person_until(sim: s.Sim, minute: int) -> None:
    person = s.Job("chat-app").caller
    while sim.t < minute * 60:
        sim.call("presence", person, True, 90.0)
        sim.run(30)


def test_the_presence_of_a_person_keeps_the_model_past_its_idle_time():
    """No turn for 50 minutes, but somebody is at the page: it stays."""
    sim = s.Sim()
    _chat(sim)
    _person_until(sim, 50)
    assert CHAT in sim.world.models and not _unloads(sim)


def test_the_idle_time_runs_from_the_last_sign_of_a_person():
    """ "Presence of a person counts as use": the last sign at minute 50 is a use at minute 50."""
    sim = s.Sim(check=False)
    _chat(sim)
    _person_until(sim, 50)
    sim.run_to(70 * 60)
    assert CHAT in sim.world.models


@pytest.mark.parametrize(("idle_priority", "served_after"), [(3, (0, 90)), (None, (1650, 1800))])
def test_with_idle_priority_set_an_idle_chat_model_gives_way_to_class_2_at_once(
    idle_priority, served_after
):
    """Without it the model is class 1 until its timer ends; with it, class 3 while idle."""
    changes = {"chat-app": {"idle_priority": idle_priority}} if idle_priority else {}
    sim = s.Sim(s.policy_document(tenants=changes))
    _fill(sim, 1, 2, 3)
    _chat(sim)
    sim.run(120)
    asker = sim.job("video-pipeline", devices=(0,), work_s=300, **LONG)
    sim.run_until(lambda: asker.grants, H)
    low, high = served_after
    assert low <= asker.grants[0].waited_s <= high


def test_a_busy_class_3_model_in_class_1s_way_gets_notice_grace_and_one_audited_unload():
    """45 s of grace with no new requests routed to it, then unloaded, written down once."""
    sim = s.Sim()
    _fill(sim, 1, 2, 3, tenant="voice-server", priority=1)
    sim.load_model("example/translate", (0,), "translator", 3, gib=8, busy=True)
    sim.run(300)
    asked = sim.t
    person = sim.job("voice-server", devices=(0,), priority=1, **LONG)
    ((at, drain),) = sim.did(DrainResident)
    assert at == asked and drain.deadline_s == 45 and "example/translate" in sim.drained
    assert [e.data["by_priority"] for _, e in sim.told("resident.evict_notice")] == [1]
    sim.run(40)
    assert "example/translate" in sim.world.models and not person.grants
    sim.run_until(lambda: person.grants, 60)
    ((gone, unload),) = _unloads(sim, "example/translate")
    assert unload.forced and 45 <= gone - asked <= 51
    ((_, note),) = sim.forced()
    assert note.target == "devices/0" and note.new["forced"]
    assert sim.metrics.forced_ends == 1 and person.grants[0].waited_s <= 60


@pytest.mark.parametrize(("model_class", "asker_class"), [(1, 1), (1, 2), (2, 2), (2, 3), (3, 3)])
def test_an_equal_or_better_class_is_never_forced_out(model_class, asker_class):
    """A busy model and a running lease of the asker's class or better stay for two hours."""
    sim = s.Sim()
    _fill(sim, 2, 3, tenant="voice-server", priority=1)
    held = sim.job("voice-server", devices=(1,), priority=model_class, **LONG)
    sim.load_model("example/busy", (0,), "doc-assistant", model_class, busy=True)
    askers = [sim.job("voice-server", devices=(d,), priority=asker_class, **LONG) for d in (0, 1)]
    sim.run(2 * H)
    assert not sim.did(DrainResident) and not sim.forced() and not held.notices
    assert held.running and "example/busy" in sim.world.models
    assert not any(a.grants for a in askers)
    codes = {b["code"] for b in sim.broker.requests[askers[0].request_id].blocked_by}
    assert codes == {"resident_busy"}


def test_an_active_chat_session_is_never_forced_by_any_request_timer_or_shortage():
    """Three hours of turns and presence against every class, an aged request and a machine out
    of memory: the model is never drained and never unloaded."""
    never = {"aged_after_s": 600, "reserved_after_s": 1200}
    sim = s.Sim(s.policy_document(settings=never))
    sim.add(s.ModelUser("chat-app", CHAT, device=0, sessions=[(0, 3 * H)], presence=True))
    sim.run(5)
    _fill(sim, 1, 2, 3, tenant="voice-server", priority=1)
    for name, level in (("translator", 3), ("video-pipeline", 2), ("voice-server", 1)):
        sim.job(name, devices=(0,), priority=level, host_memory_gib=0, **LONG)
    sim.run(H)
    sim.world.other_commit = sim.world.commit_free_base - 20.0
    sim.run(H)
    assert sim.broker.memory.level == "critical"
    sim.run_to(3 * H)
    assert CHAT in sim.world.models and not _unloads(sim) and not sim.did(DrainResident)


def test_only_the_owners_own_reservation_drains_an_active_chat_session():
    """The exception to the test above: "an owner override ranks above every class"."""
    sim = s.Sim()
    sim.add(s.ModelUser("chat-app", CHAT, device=0, presence=True, busy_s=60, every_s=60))
    sim.run(300)
    sim.call("add_override", s.OWNER, "reserve_devices", devices=(0,), preempt=True)
    sim.run_until(lambda: _unloads(sim), 120)
    assert _unloads(sim)[0][1].reason == "reservation"


def test_a_pinned_resident_never_yields_to_a_request():
    """Class 1 waits two hours beside an idle pinned model; only a reservation moves it."""
    sim = s.Sim()
    _fill(sim, 1, 2, 3, tenant="voice-server", priority=1)
    sim.load_model("example/doc-reader", (0,), "doc-assistant", 2, pinned=True)
    asker = sim.job("voice-server", devices=(0,), priority=1, **LONG)
    sim.run(2 * H)
    assert not asker.grants and "example/doc-reader" in sim.world.models
    assert sim.broker.requests[asker.request_id].blocked_by[0]["code"] == "resident_pinned"
    sim.call(
        "add_override",
        s.OWNER,
        "reserve_devices",
        devices=(0,),
        preempt=True,
        tenant="voice-server",
    )
    sim.run_until(lambda: asker.grants, 180)


def test_a_pinned_resident_yields_when_the_policy_gives_pinned_models_an_idle_time():
    """``pinned_idle_evict_after_s`` is the one setting that moves it for being idle."""
    sim = s.Sim(s.policy_document(settings={"pinned_idle_evict_after_s": 600}))
    _fill(sim, 1, 2, 3, tenant="voice-server", priority=1)
    sim.load_model("example/doc-reader", (0,), "doc-assistant", 2, pinned=True)
    asker = sim.job("voice-server", devices=(0,), priority=1, **LONG)
    sim.run_until(lambda: asker.grants, H)
    assert 600 <= asker.grants[0].waited_s <= 700
