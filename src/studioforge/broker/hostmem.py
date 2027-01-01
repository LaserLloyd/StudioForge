# SPDX-License-Identifier: MIT-0
"""Host memory, counted as commit charge (docs/BROKER.md section 7). Pure functions."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from studioforge.broker.model import BACKGROUND, REQUESTED, Limits

Level = Literal["ok", "low", "short", "critical", "unknown"]


@dataclass(frozen=True)
class Memory:
    """``unused_gib``: what standing leases declared and have not taken yet."""

    level: Level
    commit_free_gib: float | None
    unused_gib: float
    reserve_gib: float

    @property
    def available_gib(self) -> float | None:
        if self.commit_free_gib is None:
            return None
        return self.commit_free_gib - self.unused_gib - self.reserve_gib


def assess(
    limits: Limits,
    commit_free_gib: float | None,
    declared_and_used: Iterable[tuple[float, float]],
) -> Memory:
    """``declared_and_used``: one ``(declared, measured)`` pair per standing lease, in GiB."""
    unused = sum(max(0.0, declared - used) for declared, used in declared_and_used)
    level: Level
    if commit_free_gib is None:
        level = "unknown"
    elif commit_free_gib < limits.host_critical_gib:
        level = "critical"
    elif commit_free_gib < limits.host_short_gib:
        level = "short"
    elif commit_free_gib < limits.host_low_gib:
        level = "low"
    else:
        level = "ok"
    return Memory(level, commit_free_gib, unused, limits.host_reserve_gib)


def disk_level(limits: Limits, free_gib: float | None) -> str:
    """``ok``, ``low`` or ``critical``. It is told to everybody and decides nothing."""
    if free_gib is None:
        return "unknown"
    if free_gib < limits.disk_critical_gib:
        return "critical"
    return "low" if free_gib < limits.disk_low_gib else "ok"


def admits(limits: Limits, memory: Memory, priority: int, need_gib: float | None) -> bool:
    """May a request of this class that needs ``need_gib`` start now?

    * Class 3 waits from ``low`` on, class 2 from ``short`` on, unless the request says it needs
      nothing (``0``). One that does not say counts as needing some.
    * What is declared must fit above the reserve, for every class: a load that would go below it
      is refused anyway, so a place made for it would be made for nothing.
    * An unreadable commit charge decides nothing: some systems have no such number.
    """
    if need_gib == 0 or memory.commit_free_gib is None:
        return True
    waits_from = {REQUESTED: ("short", "critical"), BACKGROUND: ("low", "short", "critical")}
    if memory.level in waits_from.get(priority, ("critical",)):
        return False
    return need_gib is None or need_gib <= (memory.available_gib or 0.0)
