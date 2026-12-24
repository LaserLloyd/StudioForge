# SPDX-License-Identifier: MIT-0
"""Counts of what the broker decided since the server started. No I/O, no clock."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any

from studioforge.broker.model import CLASS_NAMES, Decision

#: Upper bounds of the waiting times that are counted, in seconds.
WAITS_S = (1.0, 10.0, 60.0, 300.0, 1800.0, 7200.0)


class Counters:
    """Fed with every decision; read by ``GET /api/broker/v1/decisions`` and the panel."""

    def __init__(self) -> None:
        self._kinds: Counter[str] = Counter()
        self._refusals: Counter[str] = Counter()
        self._cuts: Counter[str] = Counter()
        self._waits: dict[int, Counter[str]] = {c: Counter() for c in CLASS_NAMES}
        self._longest: dict[int, float] = dict.fromkeys(CLASS_NAMES, 0.0)

    def note(self, decisions: Iterable[Decision]) -> None:
        for decision in decisions:
            self._kinds[decision.kind] += 1
            if decision.kind == "refuse":
                self._refusals[decision.rule] += 1
            elif decision.kind == "end" and decision.rule == "preempted":
                self._cuts[str(decision.detail.get("because") or "unknown")] += 1
            elif decision.kind == "grant" and decision.priority in self._waits:
                waited = float(decision.detail.get("waited_s") or 0.0)
                slot = next((f"le_{b:g}s" for b in WAITS_S if waited <= b), "longer")
                self._waits[decision.priority][slot] += 1
                self._longest[decision.priority] = max(self._longest[decision.priority], waited)

    def document(self) -> dict[str, Any]:
        kinds = self._kinds
        return {
            "grants": kinds["grant"],
            "queued": kinds["queue"],
            "refusals": dict(sorted(self._refusals.items())),
            "notices": kinds["notice"],
            "withdrawn": kinds["withdraw"],
            "preemptions": dict(sorted(self._cuts.items())),
            "drains": kinds["drain"],
            "undrains": kinds["undrain"],
            "unloads": kinds["unload"],
            "restores": kinds["restore"],
            "expired": kinds["expired"],
            "wait_s": {
                CLASS_NAMES[c]: {**dict(sorted(slots.items())), "longest": self._longest[c]}
                for c, slots in self._waits.items()
            },
        }
