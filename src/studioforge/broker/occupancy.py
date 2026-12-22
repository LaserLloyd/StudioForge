# SPDX-License-Identifier: MIT-0
"""What is really on the cards, against what the leases explain (docs/BROKER.md section 7).

Fails closed: a card that cannot be read, or that has memory nobody accounts for, blocks grants.
The broker never touches the process it finds; it only declines to hand out the card.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from studioforge.broker.model import Lease, Limits, Process, Reading

MIB_PER_GIB = 1024.0


@dataclass(frozen=True)
class Occupied:
    """Memory on a card that no lease explains."""

    gib: float
    #: ``False``: not even a process explains it.
    attributed: bool
    since: float
    processes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Occupancy:
    """The verdict of one reading."""

    healthy: bool
    #: Cards that cannot be read (all of them when not ``healthy``).
    unknown: frozenset[int] = frozenset()
    #: Confirmed.
    occupied: Mapping[int, Occupied] = field(default_factory=dict)
    #: Seen once, not confirmed yet: no grant, no alarm.
    suspect: frozenset[int] = frozenset()
    #: The unexplained processes per card.
    strangers: Mapping[int, tuple[Process, ...]] = field(default_factory=dict)
    #: Leases whose card also has a process they did not name.
    mismatched: frozenset[str] = frozenset()
    #: Tenants whose ended lease's processes still hold more than the leftover, per card.
    unreleased: Mapping[int, str] = field(default_factory=dict)

    def blocks(self, device: int, pids: Iterable[int] = ()) -> bool:
        """Is this card out of the question for a request that names ``pids`` as its own?"""
        if not self.healthy or device in self.unknown:
            return True
        if device in self.unreleased:
            return True
        if device not in self.occupied and device not in self.suspect:
            return False
        found = self.occupied.get(device)
        if found is not None and not found.attributed:
            return True
        own = set(pids)
        return not own or any(
            p.pid not in own and not own.intersection(p.parents)
            for p in self.strangers.get(device, ())
        )


def match_processes(pids: Iterable[int], reading: Reading) -> tuple[tuple[int, float], ...]:
    """``(pid, started)`` for each of ``pids`` that is on a card now.

    Kept with the lease, so that a number the system gave to another program later does not count.
    """
    wanted = set(pids)
    found = {(p.pid, p.started) for p in reading.processes or () if p.pid in wanted}
    return tuple(sorted(found))


def _covers(lease: Lease, process: Process) -> bool:
    if (process.pid, process.started) in lease.processes:
        return True
    known = {pid for pid, _ in lease.processes}
    if process.pid in known:
        return False  # the number was reused
    return process.pid in lease.pids or any(parent in lease.pids for parent in process.parents)


class OccupancyTracker:
    """Remembers what it saw last time, for "twice, ten seconds apart"."""

    def __init__(self) -> None:
        self._first_seen: dict[tuple[int, int, float], float] = {}
        self._first_unexplained: dict[int, float] = {}
        #: Processes of ended leases: ``(pid, started) -> tenant``.
        self._former: dict[tuple[int, float], str] = {}
        #: Those of leases that ended because the holder did not leave in time.
        self._overdue: set[tuple[int, float]] = set()

    def lease_ended(self, lease: Lease, *, overdue: bool) -> None:
        """Its processes may keep the leftover; ``overdue`` ones hold their tenant back."""
        for key in lease.processes:
            self._former[key] = lease.tenant
            if overdue:
                self._overdue.add(key)

    def assess(
        self, reading: Reading, leases: Iterable[Lease], limits: Limits, now: float
    ) -> Occupancy:
        cards = reading.cards
        # One card without any memory is not a card without memory: the reading is broken.
        if not reading.probe_ok or not cards or any(c.total_gib <= 0 for c in cards):
            return Occupancy(healthy=False, unknown=frozenset(c.index for c in cards))
        unknown = frozenset(c.index for c in cards if c.free_gib is None)
        standing: dict[int, list[Lease]] = {}
        for lease in leases:
            if lease.standing:
                for device in lease.devices:
                    standing.setdefault(device, []).append(lease)

        occupied: dict[int, Occupied] = {}
        suspect: set[int] = set()
        strangers: dict[int, tuple[Process, ...]] = {}
        mismatched: set[str] = set()
        unreleased: dict[int, str] = {}
        seen: set[tuple[int, int, float]] = set()
        processes = reading.processes
        live = {(p.pid, p.started) for p in processes or ()}
        if processes is not None:
            self._former = {k: v for k, v in self._former.items() if k in live}
            self._overdue &= live

        for card in cards:
            device = card.index
            if device in unknown:
                continue
            here = [p for p in processes or () if p.device == device]
            holders = standing.get(device, [])
            # A holder that names no process is taken at its word: its lease explains the card.
            named = [h for h in holders if h.pids or h.processes]
            open_holder = len(named) < len(holders)

            leftovers = [
                p
                for p in here
                if (p.pid, p.started) in self._former and not any(_covers(h, p) for h in named)
            ]
            too_much = sum(p.gib for p in leftovers) * MIB_PER_GIB > limits.leftover_mib
            foreign = []
            for process in here:
                if process.kind != "other" or any(_covers(h, process) for h in named):
                    continue
                if process in leftovers:
                    if too_much and not open_holder:
                        foreign.append(process)
                    continue
                if process.gib * MIB_PER_GIB >= limits.occupied_process_mib and not open_holder:
                    foreign.append(process)
            if too_much:
                for process in leftovers:
                    key = (process.pid, process.started)
                    if key in self._overdue:
                        unreleased[device] = self._former[key]

            confirmed_since: float | None = None
            for process in foreign:
                key3 = (device, process.pid, process.started)
                seen.add(key3)
                first = self._first_seen.setdefault(key3, now)
                if now - first >= limits.occupied_confirm_s:
                    confirmed_since = min(first, confirmed_since or first)
            if foreign:
                strangers[device] = tuple(foreign)
                mismatched.update(h.id for h in named)

            used = card.total_gib - (card.free_gib or 0.0)
            if processes is None:
                explained = sum(r.gib.get(device, 0.0) for r in reading.residents)
            else:
                explained = sum(p.gib for p in here)
            loose = 0.0 if holders else max(0.0, used - explained)
            if loose * MIB_PER_GIB > limits.occupied_unattributed_mib:
                first = self._first_unexplained.setdefault(device, now)
                if now - first >= limits.occupied_confirm_s:
                    occupied[device] = Occupied(round(loose, 2), False, first)
                else:
                    suspect.add(device)
            else:
                self._first_unexplained.pop(device, None)
            if confirmed_since is not None:
                occupied[device] = Occupied(
                    round(sum(p.gib for p in foreign), 2),
                    True,
                    confirmed_since,
                    tuple(sorted({p.name for p in foreign if p.name})),
                )
            elif foreign:
                suspect.add(device)
        self._first_seen = {k: v for k, v in self._first_seen.items() if k in seen}
        return Occupancy(
            healthy=True,
            unknown=unknown,
            occupied=occupied,
            suspect=frozenset(suspect - occupied.keys()),
            strangers=strangers,
            mismatched=frozenset(mismatched),
            unreleased=unreleased,
        )
