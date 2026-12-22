# SPDX-License-Identifier: MIT-0
"""Terms, aging, windows and turns: everybody's work gets done (docs/BROKER.md 2 and 3)."""

from __future__ import annotations

import pytest

from tests.unit.broker.test_core_rig import NOON, Rig, as_tenant, policy

H = 3600.0
ONE_AM = NOON + 13 * H
WINDOW = {"from": "01:00", "to": "06:00", "tenants": ["bench"], "turn_s": 7200}


def night(cards: int = 1, **settings) -> Rig:
    settings.setdefault("request_keepalive_s", 1e9)
    settings.setdefault("notice_delivery_s", 0)
    return Rig(cards, policy=policy(windows=[WINDOW], settings=settings), wall=ONE_AM)


def day(cards: int = 1) -> Rig:
    return Rig(cards, request_keepalive_s=1e9)


# -- terms ---------------------------------------------------------------------------------


def test_a_class_3_lease_past_its_term_is_asked_to_hand_over_but_never_cut():
    rig = day()
    lease = rig.hold("translator", notice=True)
    ticket = rig.wait("bench", max_wait_s=1e9)
    rig.run(12 * H - 60, every=50)
    assert lease.preemption is None
    rig.run(120)
    assert lease.preemption.reason_code == "term_ended" and not lease.preemption.forced
    rig.run(1 * H, every=50)
    assert lease.phase == "preempting" and ticket.waiting


def test_nobody_is_asked_while_nobody_waits():
    rig = day()
    lease = rig.hold("translator", notice=True)
    rig.run(13 * H, every=50)
    assert lease.phase == "active"


def test_the_term_notice_goes_away_with_the_request_it_was_for():
    rig = day()
    lease = rig.hold("translator", notice=True)
    ticket = rig.wait("bench", max_wait_s=12 * H + 300)
    rig.run(12 * H + 100, every=50)
    assert lease.preemption is not None
    rig.run(400, every=50)
    assert ticket.phase == "expired" and lease.phase == "active"


def test_two_old_jobs_do_not_hand_the_card_to_each_other_for_ever():
    """With only the original time to go by, the successor of the oldest job would always win."""
    rig = day()
    first = rig.hold("translator", notice=True, job_id="1")
    others = [rig.wait(t, notice=True, max_wait_s=1e9) for t in ("bench", "voice-server")]
    order = [first.tenant]
    for _ in range(2):
        rig.run(12 * H + 60, every=55)
        (holder,) = rig.standing()
        assert holder.preemption.reason_code == "term_ended"
        rig.release(holder)
        assert rig.successor(holder).term_used_s == 0
        rig.run(10)
        order.append(rig.standing()[0].tenant)
    assert order == ["translator", "bench", "voice-server"]
    assert all(r.phase == "granted" for r in others)


def test_time_held_before_a_preemption_counts_towards_the_term():
    rig = day()
    lease = rig.hold("translator", notice=True, grace_s=5)
    rig.run(1000)
    asker = rig.wait("chat-app")
    rig.run(20)
    again = rig.successor(lease)
    assert again.term_used_s == pytest.approx(1005)
    rig.release(rig.lease_of(asker))
    rig.step()
    assert rig.lease_of(again).term_used_s == pytest.approx(1005)


def test_class_2_past_its_term_is_asked_only_for_a_request_that_waited_twelve_hours():
    rig = day()
    lease = rig.hold("video-pipeline", notice=True)
    rig.wait("translator", max_wait_s=1e9)
    rig.run(12 * H - 60, every=50)
    assert lease.preemption is None, "eight hours past its term, and nobody is reserved yet"
    rig.run(120)
    assert lease.preemption.reason_code == "term_ended"


def test_a_reserved_class_3_request_is_not_starved_by_a_stream_of_class_2():
    rig = day()
    rig.hold("video-pipeline", notice=True, job_id="j")
    old = rig.wait("translator", max_wait_s=1e9)
    for n in range(40):
        rig.run(1 * H, every=50)
        if old.phase == "granted":
            break
        (holder,) = rig.standing()
        if n % 3 == 2 or holder.preemption is not None:
            rig.release(holder, requeue=False)
        rig.ask("video-pipeline", job_id=f"j{n}", notice=True, max_wait_s=1e9)
    assert old.phase == "granted"
    assert rig.now < 17 * H


def test_a_class_1_request_still_takes_a_card_set_aside_for_a_reserved_one():
    rig = day(2)
    first = rig.hold("chat-app", 0, job_id="a")
    rig.hold("chat-app", 1, job_id="b")
    big = rig.wait("translator", cards=2, max_wait_s=1e9)
    rig.run(12 * H + 60, every=55)
    assert rig.broker.aging(big.id) == "reserved"
    rig.release(first)
    rig.step()
    assert big.set_aside == (0,)
    assert rig.wait("video-pipeline", job_id="c").waiting
    assert rig.hold("chat-app", job_id="d").devices == (0,)


# -- windows -------------------------------------------------------------------------------


def test_inside_its_window_background_work_cuts_other_background_work():
    rig = night()
    lease = rig.hold("translator", notice=True)
    rig.run(150)
    rig.wait("bench")
    assert lease.preemption.forced and lease.preemption.by_priority == 2


def test_outside_its_window_it_is_ordinary_background_work():
    rig = day()
    lease = rig.hold("translator", notice=True)
    rig.run(150)
    rig.wait("bench")
    assert lease.preemption is None


def test_a_notice_given_for_a_window_ends_with_the_window():
    rig = night(cards=1)
    rig.wall0 = ONE_AM + 5 * H - 170
    lease = rig.hold("translator", notice=True, grace_s=60)
    rig.run(150)
    rig.wait("bench")
    assert lease.preemption is not None
    rig.run(100)
    assert lease.phase == "active"


def test_a_window_does_not_touch_class_2_that_runs_and_not_its_own_tenants():
    rig = night(2)
    running = rig.hold("video-pipeline", 0, notice=True)
    own = rig.hold("bench", 1, notice=True, job_id="a")
    rig.run(300)
    rig.wait("bench", job_id="b")
    assert running.preemption is None and own.preemption is None


def test_window_work_goes_ahead_of_other_class_2_and_behind_class_1():
    rig = night()
    rig.hold("chat-app", job_id="x")
    requested, window = rig.wait("video-pipeline"), rig.wait("bench")
    person = rig.wait("chat-app", job_id="y")
    assert rig.broker.queue() == [person, window, requested]


def test_class_2_does_not_cut_window_work_but_the_windows_own_class_2_does():
    rig = night()
    lease = rig.hold("bench", notice=True, job_id="a")
    rig.run(610)
    rig.wait("video-pipeline")
    assert lease.preemption is None
    asked_for = rig.wait("bench", job_id="b", priority=2)
    assert lease.preemption.forced
    rig.run(60)
    assert asked_for.phase == "granted", "and it, not the successor, gets the card"


def test_other_background_work_that_waited_gets_a_turn_and_keeps_it():
    rig = night()
    blocker = rig.hold("chat-app")
    other = rig.wait("translator", notice=True)
    window = rig.wait("bench", notice=True, job_id="a")
    rig.release(blocker)
    rig.step()
    held = rig.lease_of(window)
    rig.wait("bench", notice=True, job_id="b")
    rig.run(7000, every=50)
    assert held.preemption is None
    rig.run(300)
    assert held.preemption.reason_code == "term_ended"
    rig.release(held, requeue=False)
    rig.step()
    turn = rig.lease_of(other)
    rig.run(3600, every=50)
    assert turn.phase == "active", "two minutes would not be a turn"
    rig.run(3700, every=50)
    assert turn.phase == "preempted"
    assert [x.tenant for x in rig.standing()] == ["bench"], "and now it is the window's turn"


def test_an_old_job_cut_for_class_2_does_not_take_the_card_straight_back():
    """Its successor keeps its original time, which must not make it ``aged`` on the spot."""
    rig = day()
    lease = rig.hold("translator", notice=True)
    rig.run(5 * H, every=50)
    asker = rig.wait("video-pipeline")
    rig.run(60)
    assert lease.phase == "preempted"
    assert asker.phase == "granted" and rig.successor(lease).waiting


def test_background_work_that_came_after_the_windows_last_grant_waits_for_the_next():
    rig = night()
    rig.hold("bench", notice=True, job_id="a")
    rig.step()
    late, window = rig.wait("translator"), rig.wait("bench", job_id="b")
    assert rig.broker.queue() == [window, late]


def test_a_turn_counts_only_on_the_card_it_is_due():
    """Found by the simulator: a turn on one card lifted the request on every card."""
    rig = night(2)
    on_0, on_1 = rig.hold("video-pipeline", 0, job_id="a"), rig.hold("voice-server", 1)
    third = rig.wait("translator")
    window = rig.wait("bench", 1, job_id="b")
    rig.release(on_1)
    rig.step()
    assert window.phase == "granted", "now the translator's turn is due on card 1"
    more = rig.wait("bench", 1, job_id="c")
    second = rig.wait("video-pipeline", job_id="d")
    rig.release(on_0)
    rig.step()
    assert rig.lease_of(second).devices == (0,), "class before turn, where no turn is due"
    rig.release(rig.lease_of(window), requeue=False)
    rig.step()
    assert rig.lease_of(third).devices == (1,) and more.waiting


def test_a_turn_is_due_beside_a_window_lease_that_stays_and_outlasts_that_lease():
    """The request came after the window's grant, so only the time held gives it its turn."""
    rig = night()
    held = rig.hold("bench", notice=True, job_id="a")
    rig.run(600, every=50)
    other = rig.wait("translator", notice=True)
    window = rig.wait("bench", job_id="b")
    rig.run(6500, every=50)
    assert held.preemption is None
    rig.run(200, every=50)
    assert held.preemption.reason_code == "term_ended"
    rig.release(held)
    rig.run(10)
    assert rig.lease_of(other).turn_until is not None and window.waiting
    rig.run(7300, every=50)
    assert rig.lease_of(other).phase == "preempted", "a turn lasts at most turn_s"


def test_one_poll_of_an_old_client_of_the_window_gives_nobody_a_turn():
    """It does not stand in the queue, so there is no window work to go before."""
    rig = night()
    blocker = rig.hold("chat-app")
    waited = rig.wait("translator")
    rig.release(blocker)
    rig.broker._class3_grants[0] = {"bench": rig.now + 1}
    rig.measure()
    requested = rig.ask("video-pipeline")
    rig.refused(rig.ask, "bench", 0, queue=False, vt2=False)
    assert requested.phase in ("active", "granted") and waited.waiting


def test_a_class_2_lease_past_its_term_is_asked_for_a_waiting_window_request():
    """The window is a guaranteed minimum: its work need not wait twelve hours first."""
    rig = night(term_class2_s=1800)
    held = rig.hold("video-pipeline", notice=True)
    window, other = rig.wait("bench"), rig.wait("translator")
    rig.run(1750, every=50)
    assert held.preemption is None
    rig.run(100)
    assert held.preemption.reason_code == "term_ended" and not held.preemption.forced
    assert held.preemption.for_request == window.id
    rig.release(held)
    rig.step()
    assert window.phase == "granted" and other.waiting


def test_outside_a_window_class_2_past_its_term_is_not_asked_for_a_fresh_class_3():
    rig = Rig(1, term_class2_s=600, request_keepalive_s=1e9)
    held = rig.hold("video-pipeline", notice=True)
    rig.wait("bench")
    rig.run(3600, every=50)
    assert held.preemption is None


# -- the edges of a window -----------------------------------------------------------------


def until_dawn(rig: Rig) -> None:
    rig.run(ONE_AM + 5 * H - rig.wall0 - rig.t, every=50)


def test_a_lease_granted_in_the_window_keeps_class_2_for_an_hour_after_it():
    rig = night()
    lease = rig.hold("bench", notice=True, job_id="a")
    until_dawn(rig)
    requested = rig.wait("video-pipeline")
    rig.run(3500, every=50)
    assert lease.preemption is None and requested.waiting
    rig.run(200)
    assert lease.phase == "preempted" and requested.phase == "granted"


def test_the_first_checkpoint_after_the_window_ends_its_tail():
    rig = night()
    lease = rig.hold("bench", notice=True)
    rig.run(600)
    rig.renew(lease, checkpoint=True)
    until_dawn(rig)
    rig.run(60)
    rig.wait("video-pipeline")
    assert lease.preemption is None, "a checkpoint inside the window changes nothing"
    rig.renew(lease, checkpoint=True)
    assert lease.preemption is not None


def test_a_lease_from_before_the_window_counts_as_class_2_in_it_and_has_no_tail():
    rig = night()
    rig.wall0 = ONE_AM - 700
    lease = rig.hold("bench", notice=True)
    rig.run(650)
    asker = rig.wait("video-pipeline")
    assert lease.preemption is not None
    rig.broker.cancel(as_tenant("video-pipeline"), asker.id)
    rig.run(100)
    rig.wait("video-pipeline")
    assert lease.preemption is None
    until_dawn(rig)
    rig.run(10)
    assert lease.preemption is not None


@pytest.mark.parametrize("can_shrink", [False, True])
def test_a_lease_over_two_cards_is_asked_for_a_turn_only_if_it_can_give_one_back(can_shrink):
    rig = night(2)
    lease = rig.hold("bench", cards=2, notice=True, can_shrink=can_shrink)
    short = rig.wait("translator", 1)
    rig.run(7300, every=50)
    if can_shrink:
        assert lease.preemption.reason_code == "term_ended" and lease.preemption.devices == (1,)
    else:
        assert lease.preemption is None and rig.codes(short) == {"held"}
