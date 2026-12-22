# SPDX-License-Identifier: MIT-0
"""Models of this server that nobody holds a lease for (docs/BROKER.md section 6)."""

from __future__ import annotations

import pytest

from studioforge.broker.model import (
    DrainResident,
    RestoreResident,
    UndrainResident,
    UnloadResident,
)
from tests.unit.broker.test_core_rig import OWNER, Rig, as_tenant


def test_an_idle_model_gives_way_to_a_better_class_at_once_but_only_when_measured_gone():
    rig = Rig(1)
    rig.load("m", 0)
    rig.run(60)
    ticket = rig.wait("video-pipeline")
    assert [(e.resident_id, e.forced) for e in rig.done(UnloadResident)] == [("m", False)]
    assert ticket.phase == "preparing"
    rig.step()
    assert rig.lease_of(ticket).devices == (0,)


def test_a_model_keeps_its_card_for_a_minute_after_it_became_ready_unless_class_1_asks():
    rig = Rig(2)
    rig.load("a", 0)
    rig.load("b", 1)
    ticket = rig.wait("video-pipeline", 0)
    assert ticket.blocked_by[0]["code"] == "resident_not_idle"
    assert ticket.blocked_by[0]["until_in_s"] == pytest.approx(60)
    rig.wait("chat-app", 1)
    assert [e.resident_id for e in rig.done(UnloadResident)] == ["b"]


@pytest.mark.parametrize(("priority", "idle_s"), [(3, 30), (2, 120), (1, 1800)])
def test_a_model_idle_long_enough_gives_way_to_any_class(priority, idle_s):
    rig = Rig(1, request_keepalive_s=1e9)
    rig.load("m", 0, priority=priority, ready_at=-1000.0, last_used_at=0.0)
    rig.wait("translator")
    rig.run(idle_s - 5)
    assert not rig.done(UnloadResident)
    rig.run(10)
    assert rig.done(UnloadResident)


def test_a_busy_model_is_drained_for_a_better_class_and_unloaded_after_the_grace():
    rig = Rig(1)
    rig.load("m", 0, busy=True)
    rig.run(60)
    ticket = rig.wait("video-pipeline")
    assert rig.done(DrainResident)[0].deadline_s == 45
    assert rig.codes(ticket) == {"resident_busy"}
    rig.run(40)
    assert not rig.done(UnloadResident)
    rig.run(10)
    assert [e.forced for e in rig.done(UnloadResident)] == [True]
    assert rig.lease_of(ticket).standing
    (note,) = rig.audit
    assert note.action == "broker.forced_unload" and note.new["for_request"] == ticket.id


def test_a_draining_model_that_becomes_idle_goes_at_once_and_unforced():
    rig = Rig(1)
    rig.load("m", 0, busy=True)
    rig.wait("chat-app")
    rig.use("m", busy=False)
    rig.step()
    assert [e.forced for e in rig.done(UnloadResident)] == [False]


def test_a_drain_nobody_needs_any_more_is_called_off():
    rig = Rig(1)
    rig.load("m", 0, busy=True)
    ticket = rig.wait("chat-app")
    rig.broker.cancel(as_tenant("chat-app"), ticket.id)
    rig.drain()
    assert rig.done(UndrainResident) == [UndrainResident("m")]
    rig.run(120)
    assert not rig.done(UnloadResident)


def test_a_busy_model_of_an_equal_class_stays():
    rig = Rig(1)
    rig.load("m", 0, busy=True, priority=2)
    ticket = rig.wait("video-pipeline")
    rig.run(600)
    assert ticket.waiting and rig.codes(ticket) == {"resident_busy"}
    assert not rig.done(DrainResident)


def test_an_idle_chat_model_keeps_its_card_until_its_timer_ends_then_goes_even_unwanted():
    rig = Rig(1, request_keepalive_s=1e9)
    rig.load("chat", 0, tenant="chat-app", priority=1)
    ticket = rig.wait("chat-app")
    rig.run(1790)
    assert ticket.waiting and "chat" in rig.residents
    rig.broker.cancel(as_tenant("chat-app"), ticket.id)
    rig.run(15)
    assert [e.reason for e in rig.done(UnloadResident)] == ["timer"]
    rig.run(600)
    assert not rig.done(RestoreResident), "it comes back with its next request"


def test_a_person_who_is_there_counts_as_use():
    rig = Rig(1)
    rig.load("chat", 0, tenant="chat-app", priority=1)
    for _ in range(80):
        rig.broker.presence(as_tenant("chat-app"), True)
        rig.run(30)
    assert "chat" in rig.residents


def test_the_idle_time_runs_from_the_last_sign_of_a_person():
    """Found by the simulator: after an hour of reading the model went 5 min after the person."""
    rig = Rig(1)
    rig.load("chat", 0, tenant="chat-app", priority=1)
    for _ in range(100):
        rig.broker.presence(as_tenant("chat-app"), True)
        rig.run(30)
    left = rig.now
    rig.run(1700, every=50)
    assert "chat" in rig.residents
    ((_, yields_at, _),) = rig.broker.model_times()
    assert yields_at == pytest.approx(left - 30 + 1800)
    rig.run(150)
    assert "chat" not in rig.residents


def test_model_times_say_when_a_model_yields_and_until_when_it_drains():
    rig = Rig(4)
    lease = rig.hold("video-pipeline", 3)
    rig.load("busy", 0, busy=True)
    rig.load("idle", 1)
    rig.load("pinned", 2, pinned=True)
    rig.load("under", 3, lease_id=lease.id)
    rig.wait("chat-app", 0)
    times = {r.id: (yields, drain) for r, yields, drain in rig.broker.model_times()}
    assert times["busy"][1] == 45
    assert times["idle"] == (30, None)
    assert times["pinned"] == times["under"] == (None, None)


def test_what_the_owner_put_above_everything_moves_a_busy_chat_model():
    rig = Rig(1)
    rig.load("chat", 0, tenant="chat-app", priority=1, busy=True)
    rig.broker.add_override(OWNER, "outrank_all", target={"tenant": "translator"})
    ticket = rig.wait("translator")
    rig.run(55)
    assert rig.lease_of(ticket).standing


def test_a_pinned_model_never_yields_unless_the_policy_says_when():
    rig = Rig(1)
    rig.load("p", 0, pinned=True)
    ticket = rig.wait("chat-app")
    rig.run(600)
    assert ticket.waiting and rig.codes(ticket) == {"resident_pinned"}
    rig = Rig(1, pinned_idle_evict_after_s=300)
    rig.load("p", 0, pinned=True)
    rig.wait("translator")
    rig.run(310)
    assert rig.done(UnloadResident)


def test_models_that_share_a_card_go_one_by_one_for_a_request_that_waits_only_for_them():
    """Found by the simulator: never idle at the same moment, they kept three empty cards for
    hours from the first request in the queue."""
    rig = Rig(2)
    rig.load("a", 0, gib=5.0)
    rig.load("b", 0, gib=5.0)
    ticket = rig.wait("translator", cards=2)
    for n in range(20):
        busy = "ab"[n % 2]
        for id in sorted(rig.residents):
            rig.use(id, busy=id == busy, **({"last_used_at": rig.now} if id == busy else {}))
        rig.run(60)
        if ticket.phase == "granted":
            break
    assert rig.lease_of(ticket).devices == (0, 1)
    assert not rig.done(DrainResident)


def test_an_idle_model_stays_while_a_lease_is_in_the_way_as_well():
    rig = Rig(2)
    rig.hold("bench", 0)
    rig.load("m", 1)
    rig.wait("translator", cards=2)
    rig.run(600)
    assert "m" in rig.residents


def test_no_card_is_collected_for_a_request_that_waits_for_a_pinned_model():
    rig = Rig(2)
    rig.load("p", 0, pinned=True)
    assert rig.wait("chat-app", cards=2).set_aside == ()
    assert rig.hold("translator").devices == (1,)


def test_a_model_that_gave_way_comes_back_once_when_its_card_is_free_again():
    rig = Rig(1)
    rig.load("m", 0, priority=2)
    rig.run(60)
    ticket = rig.wait("chat-app")
    rig.step()
    rig.release(rig.lease_of(ticket))
    rig.run(150)
    assert not rig.done(RestoreResident)
    rig.run(40)
    assert rig.done(RestoreResident) == [RestoreResident("m", (0,))]
    rig.run(600)
    assert len(rig.done(RestoreResident)) == 1


def test_a_card_is_kept_a_moment_for_the_model_that_is_coming_back():
    rig = Rig(1)
    rig.load("m", 0, priority=2)
    rig.run(60)
    ticket = rig.wait("chat-app")
    rig.step()
    rig.release(rig.lease_of(ticket))
    rig.run(190)
    assert rig.done(RestoreResident)
    waiting = rig.wait("translator")
    assert rig.codes(waiting) == {"resident_busy"}
    rig.run(70)
    assert rig.lease_of(waiting).standing, "the load did not happen; the card is free again"


def test_background_models_do_not_come_back_after_making_room_for_something_better():
    rig = Rig(1)
    rig.load("m", 0, priority=3)
    rig.run(60)
    ticket = rig.wait("chat-app")
    rig.step()
    rig.release(rig.lease_of(ticket))
    rig.run(600)
    assert not rig.done(RestoreResident)


def test_a_model_loaded_under_a_lease_goes_with_that_lease_and_not_before():
    rig = Rig(1)
    lease = rig.hold("video-pipeline")
    rig.load("m", 0, lease_id=lease.id)
    rig.run(300)
    assert "m" in rig.residents
    rig.release(lease)
    assert "m" not in rig.residents


def test_a_caller_that_does_not_queue_finds_the_idle_model_gone_on_its_next_try():
    rig = Rig(1)
    rig.load("m", 0)
    rig.run(60)
    rig.refused(rig.ask, "chat-app", 0, queue=False, vt2=False, priority=1)
    rig.step()
    assert rig.hold("chat-app", 0, queue=False, vt2=False, priority=1).devices == (0,)
