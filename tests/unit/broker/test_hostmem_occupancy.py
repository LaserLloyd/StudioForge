# SPDX-License-Identifier: MIT-0
"""What is really there: host memory and strangers on the cards."""

from __future__ import annotations

import pytest

from studioforge.broker import hostmem
from studioforge.broker.model import Card, Lease, Limits, Process, Reading, Resident, Spec
from studioforge.broker.occupancy import Occupancy, OccupancyTracker, match_processes

#: A machine on which 16 GiB are kept free.
LIMITS = Limits(host_reserve_gib=16, host_low_gib=24, host_short_gib=16, host_critical_gib=8)


def lease(pids: tuple[int, ...] = (), device: int = 0, lease_id: str = "a") -> Lease:
    return Lease(
        id=lease_id,
        spec=Spec(),
        actor="key:k",
        tenant=f"tenant-{lease_id}",
        priority_requested=2,
        priority=2,
        clamped_by=None,
        placement={"main": (device,)},
        created_at=0.0,
        renewed_at=0.0,
        requested_at=0.0,
        phase="active",
        pids=pids,
        processes=tuple((p, 1.0) for p in pids),
    )


def reading(*processes: Process, free: float | None = 24.0, **more: object) -> Reading:
    return Reading((Card(0, "x-24g", 24.0, free),), tuple(processes), **more)  # type: ignore[arg-type]


def twice(tracker: OccupancyTracker, found: Reading, *leases: Lease) -> Occupancy:
    tracker.assess(found, leases, LIMITS, 0.0)
    return tracker.assess(found, leases, LIMITS, 10.0)


# -- host memory --------------------------------------------------------------------------------


def test_what_was_declared_and_not_yet_used_is_not_free() -> None:
    memory = hostmem.assess(LIMITS, 77.4, [(50.0, 10.0), (5.0, 9.0)])
    assert memory.available_gib == pytest.approx(77.4 - 40 - 16)
    assert hostmem.admits(LIMITS, memory, 3, 21.0)
    assert not hostmem.admits(LIMITS, memory, 3, 22.0)


@pytest.mark.parametrize(
    ("free", "level", "admitted"),
    [(30, "ok", (1, 2, 3)), (20, "low", (1, 2)), (12, "short", (1,)), (7, "critical", ())],
)
def test_each_level_stops_one_class_more(free: float, level: str, admitted: tuple[int]) -> None:
    memory = hostmem.assess(LIMITS, free, [])
    assert memory.level == level
    assert tuple(p for p in (1, 2, 3) if hostmem.admits(LIMITS, memory, p, None)) == admitted


def test_a_request_that_needs_no_memory_never_waits_for_it() -> None:
    assert hostmem.admits(LIMITS, hostmem.assess(LIMITS, 1.0, []), 3, 0)


def test_a_system_without_the_number_is_not_blocked_by_it() -> None:
    memory = hostmem.assess(LIMITS, None, [(50, 0)])
    assert memory.level == "unknown" and memory.available_gib is None
    assert hostmem.admits(LIMITS, memory, 3, 100)


# -- strangers ---------------------------------------------------------------------------------


def test_a_stranger_blocks_at_first_sight_and_is_reported_when_seen_twice() -> None:
    tracker = OccupancyTracker()
    seen = reading(Process(0, 7, 1.0, 4.2, name="other.exe"), free=19.8)
    first = tracker.assess(seen, [], LIMITS, 0.0)
    assert first.blocks(0) and not first.occupied
    second = tracker.assess(seen, [], LIMITS, 10.0)
    found = second.occupied[0]
    assert (found.gib, found.attributed, found.processes) == (4.2, True, ("other.exe",))
    assert second.blocks(0) and not second.blocks(0, pids=[7]), "its own request may have it"


def test_small_and_desktop_programs_are_ignored() -> None:
    small = Process(0, 7, 1.0, 0.4)
    desktop = Process(0, 8, 1.0, 2.0, kind="desktop")
    found = twice(OccupancyTracker(), reading(small, desktop, free=21.6))
    assert not found.occupied and not found.blocks(0)


def test_memory_no_process_explains_occupies_the_card() -> None:
    found = twice(OccupancyTracker(), reading(free=22.0))
    assert not found.occupied[0].attributed
    assert found.blocks(0, pids=[7]), "nobody can claim it as their own"


def test_a_lease_explains_its_card_and_what_its_children_use() -> None:
    child = Process(0, 9, 5.0, 8.0, parents=(7, 1))
    found = twice(OccupancyTracker(), reading(child, free=16.0), lease(pids=(7,)))
    assert not found.occupied and not found.mismatched


def test_a_process_the_lease_did_not_name_is_a_mismatch() -> None:
    found = twice(OccupancyTracker(), reading(Process(0, 9, 5.0, 8.0), free=16.0), lease((7,)))
    assert found.mismatched == {"a"} and 0 in found.occupied


def test_a_holder_that_names_no_process_is_taken_at_its_word() -> None:
    found = twice(OccupancyTracker(), reading(Process(0, 9, 5.0, 8.0), free=16.0), lease())
    assert not found.mismatched and not found.occupied


def test_a_reused_process_number_does_not_count() -> None:
    held = lease(pids=(7,))
    assert match_processes([7], reading(Process(0, 7, 1.0, 1.0))) == ((7, 1.0),)
    found = twice(OccupancyTracker(), reading(Process(0, 7, 99.0, 8.0), free=16.0), held)
    assert found.mismatched == {"a"}


@pytest.mark.parametrize(
    "broken",
    [
        Reading(()),
        Reading((Card(0, "x", 24.0, 24.0),), probe_ok=False),
        Reading((Card(0, "x", 24.0, 24.0), Card(1, "x", 0.0, 0.0))),
    ],
)
def test_a_broken_reading_blocks_every_card(broken: Reading) -> None:
    found = OccupancyTracker().assess(broken, [], LIMITS, 0.0)
    assert not found.healthy and found.blocks(0)


def test_a_card_that_cannot_be_read_blocks_only_itself() -> None:
    cards = (Card(0, "x", 24.0, None), Card(1, "x", 24.0, 24.0))
    found = OccupancyTracker().assess(Reading(cards), [], LIMITS, 0.0)
    assert found.healthy and found.blocks(0) and not found.blocks(1)


def test_without_per_process_numbers_the_totals_decide() -> None:
    model = Resident("m", (0,), {0: 6.0})
    cards = (Card(0, "x-24g", 24.0, 17.5),)
    explained = Reading(cards, None, (model,))
    assert not twice(OccupancyTracker(), explained).occupied
    assert twice(OccupancyTracker(), Reading(cards, None)).occupied


def test_an_old_holder_may_keep_the_leftover_and_no_more() -> None:
    held = lease(pids=(7,))
    tracker = OccupancyTracker()
    tracker.lease_ended(held, overdue=True)
    held.phase = "preempted"
    small = twice(tracker, reading(Process(0, 7, 1.0, 1.2), free=22.8), held)
    assert not small.blocks(0) and not small.unreleased
    big = twice(tracker, reading(Process(0, 7, 1.0, 6.0), free=18.0), held)
    assert big.blocks(0) and big.unreleased == {0: "tenant-a"}
    gone = tracker.assess(reading(), [], LIMITS, 30.0)
    assert not gone.blocks(0) and not gone.unreleased
