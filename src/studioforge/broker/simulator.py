# SPDX-License-Identifier: MIT-0
"""A deterministic simulator of the broker: a fake machine, scripted tenants, a checker.

Nothing here touches a GPU, a port or real time. :class:`Sim` plays everything around
:class:`~studioforge.broker.core.Broker`: cards, processes, models, commit memory, two clocks and
the tenants; it carries out the core's effects with delays and gives it honest readings, or lies
when told to. An event loop jumps from event to event, so days run in seconds, and the same seed
gives the same run.

:class:`Checker` is written from ``docs/BROKER.md`` alone and uses nothing of the scheduler. It
judges every effect by the last reading the broker was given and by what it wrote down itself.

Traces are JSON Lines, one ``{"t", "op", "tenant", "cards", "class"}`` per line (a line with
only ``$comment`` is skipped); see :func:`reduce_log` and :func:`replay`.
"""

from __future__ import annotations

import ast
import heapq
import itertools
import json
import random
import re
import statistics
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, Literal

from studioforge.broker.core import Broker
from studioforge.broker.model import (
    AskToVacate,
    AuditNote,
    BrokerRefusal,
    Caller,
    Card,
    Claim,
    Clock,
    DrainResident,
    Effect,
    EndLease,
    EventNote,
    GrantLease,
    Lease,
    Override,
    Process,
    Reading,
    Request,
    Resident,
    RestoreResident,
    Spec,
    UndrainResident,
    UnloadResident,
)
from studioforge.broker.policy import SCHEMA, PolicyBook

#: 2026-12-15 00:00 at UTC+9, a Tuesday.
DAY_START = 1_797_260_400.0
UTC_OFFSET_MIN = 540
BIG = "sm_120-32g"
SMALL = "sm_86-24g"
#: The longest the broker is left alone beyond its own round: a longer gap reads to its clock as
#: a sleeping machine.
QUIET_S = 55.0

#: The audit lines about somebody who was made to go.
FORCED = ("broker.preempted", "broker.forced_unload")
OWNER = Caller("owner", "admin")
ADMIN = Caller("key:k-admin", "admin")


def default_cards() -> list[Card]:
    """Two big cards and two small ones."""
    return [
        Card(0, BIG, 32.0, 32.0),
        Card(1, BIG, 32.0, 32.0),
        Card(2, SMALL, 24.0, 24.0),
        Card(3, SMALL, 24.0, 24.0),
    ]


# -- the policy --------------------------------------------------------------------------

TENANT_ROWS: tuple[dict[str, Any], ...] = (
    {"name": "chat-app", "role": "interactive_chat", "default_priority": 1, "priority_ceiling": 1},
    {"name": "voice-server", "default_priority": 3, "priority_ceiling": 1},
    {"name": "video-pipeline", "default_priority": 2, "priority_ceiling": 1},
    {
        "name": "image-frontend",
        "default_priority": 3,
        "priority_ceiling": 1,
        "presence_rule": True,
    },
    {"name": "bench", "role": "benchmark", "default_priority": 3, "priority_ceiling": 2},
    {"name": "bench-judge", "role": "benchmark", "default_priority": 3, "priority_ceiling": 2},
    {"name": "translator", "default_priority": 3, "priority_ceiling": 3},
    {"name": "chat-fallback", "default_priority": 1, "priority_ceiling": 1},
    {"name": "doc-assistant", "default_priority": 2, "priority_ceiling": 1},
    {"name": "embedder", "default_priority": 3, "priority_ceiling": 1},
)

#: Tenant -> the key it uses under the split policy; others have a key of their own name.
SPLIT_KEY_OF = {
    "bench": "k-bench",
    "bench-judge": "k-bench",
    "translator": "k-translator",
    "chat-fallback": "k-interactive",
    "doc-assistant": "k-interactive",
    "embedder": "k-interactive",
}

SPLIT_KEYS: tuple[dict[str, Any], ...] = (
    {
        "key_id": "k-bench",
        "tenants": ["bench", "bench-judge"],
        "default_tenant": "bench",
        "priority_ceiling": 2,
    },
    {
        "key_id": "k-translator",
        "tenants": ["translator"],
        "default_tenant": "translator",
        "priority_ceiling": 3,
    },
    {
        "key_id": "k-interactive",
        "tenants": ["chat-fallback", "doc-assistant", "embedder"],
        "default_tenant": "chat-fallback",
        "priority_ceiling": 1,
    },
)

NIGHT = {
    "days": "daily",
    "from": "01:00",
    "to": "06:00",
    "utc_offset_minutes": UTC_OFFSET_MIN,
    "tenants": ["bench", "bench-judge"],
    "turn_s": 7200,
}


def policy_document(
    *,
    tenants: Mapping[str, Mapping[str, Any]] | None = None,
    windows: Sequence[Mapping[str, Any]] = (NIGHT,),
    settings: Mapping[str, Any] | None = None,
    keys: Sequence[Mapping[str, Any]] = SPLIT_KEYS,
) -> dict[str, Any]:
    """The usual generic tenants; ``tenants`` changes or adds rows by name."""
    rows = {row["name"]: dict(row) for row in TENANT_ROWS}
    for name, changes in (tenants or {}).items():
        rows[name] = {**rows.get(name, {"name": name}), **changes}
    document: dict[str, Any] = {
        "schema": SCHEMA,
        "tenants": list(rows.values()),
        "keys": [dict(k) for k in keys],
        "windows": [dict(w) for w in windows],
    }
    # A machine with a lot of memory: 16 GiB are kept free.
    marks = {"host_reserve_gib": 16, "host_low_gib": 24}
    marks |= {"host_short_gib": 16, "host_critical_gib": 8}
    document["settings"] = {**marks, **(settings or {})}
    return document


# -- the machine -------------------------------------------------------------------------


@dataclass
class SimProcess:
    """A program that is not a model of the server."""

    pid: int
    owner: str
    gib: dict[int, float]
    commit_gib: float
    started: float


@dataclass
class SimModel:
    """A loaded model of the server."""

    id: str
    devices: tuple[int, ...]
    gib: dict[int, float]
    tenant: str
    priority: int
    ready_at: float
    last_used_at: float
    busy: bool = False
    pinned: bool = False
    lease_id: str | None = None
    commit_gib: float = 4.0


class World:
    """What is really there. The lies are switches: the reading is made from both."""

    def __init__(self, cards: Sequence[Card]) -> None:
        self.cards: dict[int, Card] = {c.index: c for c in cards}
        self.processes: dict[int, SimProcess] = {}
        self.models: dict[str, SimModel] = {}
        #: Memory on a card that no process explains, in GiB.
        self.stray: dict[int, float] = {}
        self.commit_free_base = 220.0
        #: Commit charge of programs that hold no card.
        self.other_commit = 0.0
        self.probe_ok = True
        self.zero_cards: set[int] = set()
        self.unreadable: set[int] = set()
        self.no_process_list = False
        self.next_pid = 1000

    def commit_free(self) -> float:
        used = sum(p.commit_gib for p in self.processes.values())
        used += sum(m.commit_gib for m in self.models.values())
        return max(0.0, self.commit_free_base - self.other_commit - used)

    def used(self, device: int) -> float:
        used = sum(p.gib.get(device, 0.0) for p in self.processes.values())
        used += sum(m.gib.get(device, 0.0) for m in self.models.values())
        return used + self.stray.get(device, 0.0)

    def reading(self) -> Reading:
        cards = []
        for d, card in sorted(self.cards.items()):
            if d in self.zero_cards:
                cards.append(Card(d, card.class_key, 0.0, 0.0))
            elif d in self.unreadable:
                cards.append(Card(d, card.class_key, card.total_gib, None))
            else:
                free = max(0.0, card.total_gib - self.used(d))
                cards.append(Card(d, card.class_key, card.total_gib, free))
        processes: tuple[Process, ...] | None = None
        if not self.no_process_list:
            found = [
                Process(d, p.pid, p.started, gib, "other", p.owner)
                for p in self.processes.values()
                for d, gib in p.gib.items()
            ]
            for n, m in enumerate(self.models.values()):
                found += [
                    Process(d, 900_000 + n * 16 + d, 0.0, gib, "server") for d, gib in m.gib.items()
                ]
            processes = tuple(found)
        residents = tuple(
            Resident(
                m.id,
                m.devices,
                dict(m.gib),
                m.tenant,
                m.priority,
                busy=m.busy,
                pinned=m.pinned,
                ready_at=m.ready_at,
                last_used_at=m.last_used_at,
                lease_id=m.lease_id,
                commit_gib=m.commit_gib,
            )
            for m in self.models.values()
        )
        return Reading(
            cards=tuple(cards),
            processes=processes,
            residents=residents,
            probe_ok=self.probe_ok,
            commit_limit_gib=256.0,
            commit_free_gib=self.commit_free(),
            process_commit_gib={p.pid: p.commit_gib for p in self.processes.values()},
        )


# -- numbers -----------------------------------------------------------------------------


def _percentile(values: Sequence[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(share * (len(ordered) - 1))))]


@dataclass
class Metrics:
    """What a run did. Waits are per class, in seconds, as the tenant saw them: from when it
    first asked (or had to leave) to the grant it learnt of."""

    waits: dict[int, list[float]] = field(default_factory=lambda: {1: [], 2: [], 3: []})
    hours: float = 0.0
    grants: int = 0
    preemptions: int = 0
    forced_ends: int = 0
    evictions: int = 0
    restores: int = 0
    refusals: int = 0
    #: Jobs that never got a card; models that found no free card to load onto.
    unserved: int = 0
    no_room: int = 0
    #: Tenant -> ``[card seconds inside its window, outside it]``.
    card_s: dict[str, list[float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        waits = {}
        for level, values in self.waits.items():
            waits[str(level)] = (
                {"n": 0, "median_s": None, "p95_s": None, "max_s": None}
                if not values
                else {
                    "n": len(values),
                    "median_s": round(statistics.median(values), 1),
                    "p95_s": round(_percentile(values, 0.95), 1),
                    "max_s": round(max(values), 1),
                }
            )
        total = sum(sum(v) for v in self.card_s.values())
        tenants = {
            name: {
                "in_window_h": round(inside / 3600.0, 2),
                "outside_h": round(outside / 3600.0, 2),
                "share": round((inside + outside) / total, 3) if total else 0.0,
            }
            for name, (inside, outside) in sorted(self.card_s.items())
        }
        return {
            "hours": round(self.hours, 2),
            "grants": self.grants,
            "wait_s": waits,
            "preemptions": self.preemptions,
            "preemptions_per_hour": round(self.preemptions / self.hours, 3) if self.hours else 0.0,
            "forced_ends": self.forced_ends,
            "evictions": self.evictions,
            "restores": self.restores,
            "refusals": self.refusals,
            "unserved": self.unserved,
            "no_room": self.no_room,
            "card_hours": round(total / 3600.0, 2),
            "tenants": tenants,
        }

    def table(self) -> str:
        return table_of({"run": self.to_dict()})


def table_of(columns: Mapping[str, Mapping[str, Any]]) -> str:
    """Metrics of one or more runs side by side, as plain text."""
    names = list(columns)
    rows: list[tuple[str, list[str]]] = []

    def row(label: str, get: Callable[..., Any]) -> None:
        values = [get(columns[n]) for n in names]
        rows.append((label, ["-" if v is None else str(v) for v in values]))

    for key in ("hours", "grants", "preemptions", "preemptions_per_hour", "forced_ends"):
        row(key, lambda m, k=key: m[k])
    for key in ("evictions", "restores", "refusals", "unserved", "no_room", "card_hours"):
        row(key, lambda m, k=key: m[k])
    for level in ("1", "2", "3"):
        for stat in ("n", "median_s", "p95_s", "max_s"):
            row(f"class {level} wait {stat}", lambda m, i=level, s=stat: m["wait_s"][i][s])
    for tenant in sorted({t for m in columns.values() for t in m["tenants"]}):
        for key, word in (("in_window_h", "card h in window"), ("outside_h", "card h outside")):
            row(f"{tenant} {word}", lambda m, t=tenant, k=key: m["tenants"].get(t, {}).get(k))
    width = max(len(label) for label, _ in rows)
    cell = max(10, *(len(n) for n in names), *(len(v) for _, vs in rows for v in vs))
    out = [" " * width + "".join(f"  {n:>{cell}}" for n in names)]
    out += [f"{label:<{width}}" + "".join(f"  {v:>{cell}}" for v in vs) for label, vs in rows]
    return "\n".join(out)


# -- the checker -------------------------------------------------------------------------


class Checker:
    """What must hold after every single call (docs/BROKER.md, judged from outside)."""

    #: Readings and sleeping make the bound of a wait fuzzy by this much.
    WAIT_SLACK_S = 900.0

    def __init__(self, sim: Sim) -> None:
        self.sim = sim
        self.reading: Reading | None = None
        self.reading_no = 0
        #: Card -> number of the reading in hand when its last user was told to go.
        self.left: dict[int, int] = {}
        #: Ids of the notices that were about host memory.
        self.memory_notices: set[str] = set()
        #: Notice id -> (cards, broker time from which its grace runs).
        self.notices: dict[str, tuple[frozenset[int], float]] = {}
        self.drains: dict[str, float] = {}
        #: Lease -> end of its guard, from what its holder was answered.
        #: With whether it holds against class 1 too.
        self.guards: dict[str, tuple[float, bool]] = {}
        #: Notice id -> when its holder was shown it, in the reply to a renewal.
        self.shown: dict[str, float] = {}
        #: Lease granted in a window -> broker time until which it counts as class 2.
        self.tails: dict[str, float] = {}
        #: Successor -> (the request its predecessor was cut for, until when it stays behind).
        self.yields: dict[str, tuple[str, float]] = {}
        #: Card -> (key, holder family, until) for :meth:`keep`.
        self.kept: dict[int, tuple[str, str, float]] = {}
        #: Before the call: lease -> (notice id, whether it was forced).
        self.before: dict[str, tuple[str | None, bool]] = {}
        self.forced_by_owner: set[str] = set()
        #: Tenant -> broker time until which a person counts as there.
        self.present_until: dict[str, float] = {}
        #: Request -> since when nothing but its turn has kept it waiting.
        self.room_since: dict[str, float] = {}
        self.longest_clean_wait = 0.0
        self.counts = {"grants": 0, "cuts": 0, "drained": 0, "notices": 0}
        #: Tenant -> the last sign of a person.
        self.last_sign: dict[str, float] = {}
        #: Leases granted in the round being judged: their requests stood in the queue for it.
        self.granted_now: list[Lease] = []
        #: Number of the reading in hand when a host-memory victim last left.
        self.memory_left = -1
        #: Card -> broker time of the last class 3 grant to a tenant of an open window, or of the
        #: end of such a lease that had held it for longer than a turn.
        self.window_grant: dict[int, float] = {}

    @property
    def broker(self) -> Broker:
        return self.sim.broker

    def fail(self, message: str) -> None:
        tail = "\n".join(list(self.sim.log)[-50:])
        raise AssertionError(f"t={self.sim.t:.0f} ({self.sim.hhmm()}): {message}\n{tail}")

    def need(self, ok: object, message: str) -> None:
        if not ok:
            self.fail(message)

    # -- what it is told ---------------------------------------------------------------------

    def saw(self, reading: Reading) -> None:
        self.reading = reading
        self.reading_no += 1

    def restarted(self) -> None:
        now = self.sim.now()
        self.notices = {i: (cards, now) for i, (cards, _) in self.notices.items()}
        self.shown.clear()
        self.drains.clear()
        self.reading = None

    def called(self, name: str, args: tuple[Any, ...], more: dict[str, Any], result: Any) -> None:
        if isinstance(result, BrokerRefusal):
            return
        if name == "renew":
            lease_id = args[1]
            if more.get("checkpoint") or more.get("no_preempt_for_s") == 0:
                self.guards.pop(lease_id, None)
            if more.get("checkpoint") and self.window_tenants(result.tenant) is None:
                self.tails.pop(lease_id, None)
            if result.preemption is not None:
                self.shown.setdefault(result.preemption.id, self.sim.now())
            seconds = more.get("no_preempt_for_s")
            if seconds and result.preemption is None:
                strong = self.counts_as(result.tenant, result.priority, "", lease_id) <= 2
                self.guards[lease_id] = (self.sim.now() + seconds, strong)
        elif name == "preempt_by_hand" and more.get("force_uncuttable"):
            self.forced_by_owner.add(args[1])
        elif name == "presence":
            present, ttl = args[1], (args[2] if len(args) > 2 else more.get("ttl_s", 90.0))
            if present:
                away = self.broker._policy.limits.presence_away_after_s
                self.present_until[result] = self.sim.now() + max(ttl, away)
                self.last_sign[result] = self.sim.now()

    # -- the policy, read by itself ----------------------------------------------------------

    def present(self, tenant: str) -> bool:
        return self.sim.now() < self.present_until.get(tenant, -1.0)

    def window_tenants(self, tenant: str) -> frozenset[str] | None:
        """The tenants of the window that is open for this tenant."""
        for window in self.sim.windows:
            if tenant not in window["tenants"]:
                continue
            offset = window.get("utc_offset_minutes", 0)
            minute = (int(self.sim.wall() // 60) + offset) % 1440
            start, end = (int(window[k][:2]) * 60 + int(window[k][3:]) for k in ("from", "to"))
            inside = start <= minute < end if start < end else minute >= start or minute < end
            if inside:
                return frozenset(window["tenants"])
        return None

    def overrides(self, kind: str) -> list[Override]:
        wall = self.sim.wall()
        return [o for o in self.broker.overrides.values() if o.kind == kind and o.active(wall)]

    def outranks(self, tenant: str) -> bool:
        return any(o.target.get("tenant") == tenant for o in self.overrides("outrank_all"))

    def follow_windows(self, now: float) -> None:
        """The hour after the window is counted from the window's end."""
        for lease_id in list(self.tails):
            tenant = self.broker.leases[lease_id].tenant if lease_id in self.broker.leases else ""
            if self.window_tenants(tenant) is not None:
                self.tails[lease_id] = now + self.tail_s(tenant)

    def tail_s(self, tenant: str) -> float:
        rows = [w for w in self.sim.windows if tenant in w["tenants"]]
        return float(rows[0].get("tail_s", 3600)) if rows else 0.0

    def counts_as(
        self, tenant: str, priority: int, against: str, lease_id: str | None = None
    ) -> int:
        if self.outranks(tenant):
            return 0
        window = self.window_tenants(tenant)
        if window is None and self.sim.now() < self.tails.get(lease_id or "", 0.0):
            rows = [w["tenants"] for w in self.sim.windows if tenant in w["tenants"]]
            window = frozenset(rows[0])
        if priority == 3 and window is not None and against not in window:
            return 2
        return priority

    def reserved_against(self, device: int, tenant: str) -> bool:
        return any(
            device in o.devices and o.tenant != tenant for o in self.overrides("reserve_devices")
        )

    # -- after every call --------------------------------------------------------------------

    def check(self, effects: list[Effect], audit: list[AuditNote]) -> None:
        now = self.sim.now()
        self.follow_windows(now)
        cut = {
            a.target: a.new
            for a in audit
            if a.action == "broker.preempted" and a.new is not None and a.new["forced"]
        }
        moved = [a for a in audit if a.action == "broker.forced_unload"]
        self.granted_now = [
            self.broker.leases[e.lease_id] for e in effects if isinstance(e, GrantLease)
        ]
        for effect in effects:
            if isinstance(effect, GrantLease):
                self.grant(effect)
            elif isinstance(effect, EndLease):
                if effect.reason == "preempted":
                    self.may_be_cut(effect.lease_id)
                if self.before.get(effect.lease_id, (None,))[0] in self.memory_notices:
                    self.memory_left = self.reading_no
                said = cut.get(f"leases/{effect.lease_id}")
                if said is not None:
                    self.cut(effect.lease_id, said, now)
                self.leave(effect.devices)
                self.keep(effect, now)
                self.owes_a_turn(effect.lease_id, now)
            elif isinstance(effect, DrainResident):
                self.drains[effect.resident_id] = now
            elif isinstance(effect, UndrainResident):
                self.drains.pop(effect.resident_id, None)
            elif isinstance(effect, UnloadResident):
                target = f"devices/{effect.devices[0]}" if effect.devices else ""
                said = next((a.new for a in moved if a.target == target), None)
                self.unload(effect, said, now)
                self.leave(effect.devices)
        self.leases(now)
        self.waiting(now)
        self.remember()

    def owes_a_turn(self, lease_id: str, now: float) -> None:
        lease = self.broker.leases[lease_id]
        if lease.priority == 3 and self.stayed_too_long(lease, now):
            for d in lease.devices:
                self.window_grant[d] = now

    def stayed_too_long(self, lease: Lease, now: float) -> bool:
        """A window lease that has held its cards for longer than ``turn_s``."""
        turns = [w.get("turn_s", 7200) for w in self.sim.windows if lease.tenant in w["tenants"]]
        turn_s = turns[0] if turns else None
        inside = self.window_tenants(lease.tenant) is not None
        return inside and turn_s is not None and now - lease.created_at > turn_s

    def leave(self, devices: Iterable[int]) -> None:
        for d in devices:
            self.left[d] = self.reading_no

    def grant(self, effect: GrantLease) -> None:
        self.counts["grants"] += 1
        reading = self.reading
        if reading is None:
            self.fail("a grant without a reading")
            return
        self.need(reading.probe_ok, "a grant although the probe is broken")
        self.need(all(c.total_gib > 0 for c in reading.cards), "a grant on a broken reading")
        cards = {c.index: c for c in reading.cards}
        lease = self.broker.leases[effect.lease_id]
        self.all_required(lease, cards)
        for d in effect.devices:
            self.free_card(lease, cards[d], reading)
        if lease.spec.vt2:  # an old client was never refused for host memory
            self.host_memory(lease, reading)
        self.rank(lease, cards)
        for d in effect.devices:
            free_for = self.kept_for(lease, d) is not False
            passes = lease.priority == 1 or self.outranks(lease.tenant)
            self.need(free_for or passes, f"card {d} is kept for its last holder")
            self.kept.pop(d, None)
        if lease.priority == 3 and self.window_tenants(lease.tenant) is not None:
            self.tails[lease.id] = self.sim.now() + self.tail_s(lease.tenant)
            for d in lease.devices:
                self.window_grant[d] = self.sim.now()

    def all_required(self, lease: Lease, cards: Mapping[int, Card]) -> None:
        for claim in lease.spec.claims:
            got = lease.placement.get(claim.name)
            if got is None:
                self.need(claim.optional, f"partial grant: {claim.name} is missing")
                continue
            if claim.devices is not None:
                self.need(set(got) == set(claim.devices), f"asked {claim.devices}, got {got}")
                continue
            self.need(len(got) == claim.count, f"asked {claim.count} cards, got {got}")
            self.need(len({cards[d].class_key for d in got}) == 1, "cards of two classes")
            self.need(claim.class_key in (None, cards[got[0]].class_key), "another card class")
            self.need(not set(got) & set(claim.avoid), "a card it wanted to avoid")
        everything = [d for got in lease.placement.values() for d in got]
        self.need(len(everything) == len(set(everything)), "one card for two claims")

    def free_card(self, lease: Lease, card: Card, reading: Reading) -> None:
        d = card.index
        self.need(card.free_gib is not None, f"card {d} cannot be read")
        self.need(not self.reserved_against(d, lease.tenant), f"card {d} is reserved")
        self.need(not self.paused_on(lease.tenant, d), f"{lease.tenant} is paused on card {d}")
        if not lease.spec.vt2 and not self.broker._policy.limits.vt1_refuse_occupied:
            return  # an old client gets a card that nobody leases, whatever is on it
        self.need(self.left.get(d, -1) < self.reading_no, f"card {d} was not measured since")
        self.need(not any(d in r.devices for r in reading.residents), f"a model is on card {d}")
        explained = 0.0
        for p in reading.processes or ():
            if p.device != d:
                continue
            explained += p.gib
            if p.kind == "other" and p.gib >= 0.5:
                self.need(p.pid in lease.spec.pids, f"card {d} is occupied by pid {p.pid}")
        if reading.processes is not None and card.free_gib is not None:
            loose = card.total_gib - card.free_gib - explained
            self.need(loose <= 1.5 + 1e-6, f"card {d} holds {loose:.1f} GiB nobody explains")

    def paused_on(self, tenant: str, device: int) -> bool:
        return any(
            tenant in o.target_tenants and (not o.devices or device in o.devices)
            for o in self.overrides("pause_tenant")
        )

    def host_memory(self, lease: Lease, reading: Reading) -> None:
        declared = lease.spec.host_memory_gib
        if not declared or reading.commit_free_gib is None:
            return
        unused = 0.0
        for other in self.broker.leases.values():
            if not other.standing or not other.spec.host_memory_gib:
                continue
            pids = {*other.pids, *(pid for pid, _ in other.processes)}
            used = sum(reading.process_commit_gib.get(pid, 0.0) for pid in pids)
            used += sum(r.commit_gib for r in reading.residents if r.lease_id == other.id)
            unused += max(0.0, other.spec.host_memory_gib - used)
        limits = self.broker._policy.limits
        keep = limits.host_reserve_gib
        left = reading.commit_free_gib - unused
        self.need(left >= keep - 1e-6, f"the grant leaves {left:.1f} GiB commit, keeps {keep}")

    def rank(self, lease: Lease, cards: Mapping[int, Card]) -> None:
        """Nobody who is clearly ahead, and could use exactly these cards, was passed over."""
        reading = self.reading
        if reading is None or (reading.commit_free_gib or 0.0) < 64.0:
            return
        got = lease.devices
        mine = self.broker.requests.get(lease.request_id or "")
        expected = lease.spec.expected_duration_s
        aside = {d for r in self.broker.requests.values() if r.waiting for d in r.set_aside}
        if expected is not None and aside.intersection(got):
            return  # it borrows a card that is set aside: allowed for a job that ends in time
        now = self.sim.now()
        limits = self.broker._policy.limits
        place = now if mine is None else _place(mine)
        waited = 0.0 if mine is None else mine.waited_before_s + now - mine.queued_at
        aged = waited >= limits.aged_after_s
        for other in self.broker.requests.values():
            if not other.waiting or other.id == lease.request_id:
                continue
            if other.retry_at is not None and now < other.retry_at:
                continue  # its last grant could not be written; it lets others by for a moment
            if not lease.spec.vt2 and self.enough_without(other, got, cards):
                continue  # an old client on a card that is not free: nobody else could have it
            if other.dormant or any(self.paused_on(other.tenant, d) for d in got):
                continue
            if other.tenant in self.broker.occupancy.unreleased.values():
                continue
            if mine is not None and other.id in self.yields:
                continue  # it has to let somebody go first
            if other.priority > 1 and any(self.kept_for(other, d) is False for d in got):
                continue
            if other.priority > 1 and all(self.kept_for(lease, d) for d in got):
                continue
            if self.outranks(lease.tenant):
                continue
            if not self.ahead(other, lease, place, aged):
                continue
            if any(self.reserved_against(d, other.tenant) for d in got):
                continue
            claims = [c for c in other.spec.claims if not c.optional]
            if _fits_on(claims, [cards[d] for d in got]):
                if mine is not None and self.its_turn(mine, got, cards):
                    continue
                self.fail(
                    f"queue rank: {lease.tenant} (class {lease.priority}) got {got} although "
                    f"{other.id} of {other.tenant} (class {other.priority}) is ahead and fits"
                )

    def keep(self, effect: EndLease, now: float) -> None:
        """After a plain release of an old client its cards wait a moment for it."""
        lease = self.broker.leases[effect.lease_id]
        noticed = self.before.get(lease.id, (None, False))[0] is not None
        if effect.reason != "released" or lease.spec.vt2 or noticed:
            return
        row = self.sim.tenant_rows.get(lease.tenant, {})
        usual = 300.0 if row.get("role") == "benchmark" else 60.0
        until = now + row.get("reacquire_hold_s", usual)
        for d in effect.devices:
            self.kept[d] = (lease.actor, _family(lease), until)

    def kept_for(self, item: Lease | Request, device: int) -> bool | None:
        """``None``: this card is kept for nobody."""
        actor, family, until = self.kept.get(device, ("", "", 0.0))
        if self.sim.now() >= until:
            return None
        return (item.actor, _family(item)) == (actor, family)

    def enough_without(self, other: Request, got: Sequence[int], cards: Mapping[int, Card]) -> bool:
        """Is what this request waits for still there, on cards that no lease has?"""
        leased = {d for x in self.broker.leases.values() if x.standing for d in x.devices}
        rest = [c for d, c in cards.items() if d not in leased and d not in got]
        empty = [replace(c, free_gib=c.total_gib) for c in rest]
        return _fits_on([c for c in other.spec.claims if not c.optional], empty)

    def its_turn(self, mine: Request, got: Sequence[int], cards: Mapping[int, Card]) -> bool:
        """May this class 3 request rank before one of a better class (BROKER.md section 3)?

        Only when its turn is due on every card it got, and a window request wants them.
        """
        if mine.priority != 3 or self.window_tenants(mine.tenant) is not None:
            return False
        due = {d for d, at in self.window_grant.items() if mine.queued_at < at}
        wants = [
            (r.tenant, r.spec)
            for r in self.broker.requests.values()
            if r.waiting and r.priority == 3
        ]
        wants += [(x.tenant, x.spec) for x in self.granted_now if x.priority == 3]
        contested = {
            d
            for tenant, spec in wants
            if self.window_tenants(tenant) is not None
            for d, card in cards.items()
            if any(_fits_on([c], [card]) or c.count > 1 for c in spec.claims)
        }
        return set(got) <= due & contested

    def ahead(self, other: Request, lease: Lease, place: float, aged: bool) -> bool:
        if self.outranks(other.tenant):
            return True
        earlier = _place(other) < place - 1e-6
        windows = self.window_tenants(other.tenant) or self.window_tenants(lease.tenant)
        if other.priority == 1:
            return lease.priority > 1 or earlier
        if windows or lease.priority == 1:
            return False
        if other.priority == 2:
            return (lease.priority == 3 and not aged) or (lease.priority == 2 and earlier)
        any_window = any(self.window_tenants(t) for w in self.sim.windows for t in w["tenants"])
        return lease.priority == 3 and not aged and not any_window and earlier

    def may_be_cut(self, lease_id: str) -> None:
        """An uncuttable lease is never cut."""
        lease = self.broker.leases[lease_id]
        if lease.spec.accepts_preemption or lease_id in self.forced_by_owner:
            return
        opt_in_only = self.broker._policy.tenant(lease.tenant).opt_in_only
        ours = bool(lease.spec.vacate_url and lease.spec.model_ids)
        self.need(lease.tenant in self.sim.tenant_rows, f"{lease.tenant} was only guessed")
        self.need(ours and not opt_in_only, f"{lease.tenant} was cut although it never opted in")

    def grace(self, lease: Lease) -> float:
        limits = self.broker._policy.limits
        if lease.spec.accepts_preemption or not lease.spec.vacate_url:
            asked = lease.spec.grace_s if lease.spec.grace_s is not None else 45.0
            return min(max(asked, limits.grace_min_s), limits.grace_max_s)
        return limits.grace_max_s

    def cut(self, lease_id: str, said: Mapping[str, Any], now: float) -> None:
        """A forced end: with notice, grace over, and by somebody entitled to it."""
        self.counts["cuts"] += 1
        notice, forced = self.before.get(lease_id, (None, False))
        if notice is None or not forced:
            self.fail(f"{lease_id} was cut without a forced notice")
            return
        cards, since = self.notices[notice]
        lease = self.broker.leases[lease_id]
        limits = self.broker._policy.limits
        grace = self.grace(lease)
        by_letter = bool(lease.spec.vacate_url) and not lease.spec.accepts_preemption
        earliest = since + grace + (0.0 if by_letter else limits.notice_delivery_s)
        if notice in self.shown:
            earliest = min(earliest, self.shown[notice] + grace)
        self.need(cards and now >= earliest - 1e-6, f"cut {earliest - now:.0f} s too early")
        reason = said["reason_code"]
        if reason in ("manual", "reservation"):
            return  # the owner's own action
        if reason == "owner_override" and said["for_request"] is None:
            return  # a pause
        if reason == "host_memory":
            self.need(lease.priority > 1, "class 1 was cut for host memory")
            return
        request = self.broker.requests[said["for_request"]]
        asker = self.counts_as(request.tenant, request.priority, lease.tenant)
        holder = self.counts_as(lease.tenant, lease.priority, request.tenant, lease.id)
        self.need(asker < holder, f"class {holder} was cut by class {asker}")
        row = self.sim.tenant_rows.get(lease.tenant, {})
        least = 600.0 if row.get("role") == "benchmark" else limits.min_runtime_s
        if asker >= 2:
            self.need(now - lease.created_at >= row.get("min_runtime_s", least), "cut too young")
        if lease.successor_request is not None:
            self.yields[lease.successor_request] = (request.id, now + limits.cut_yield_s)

    def idle_limit(self, tenant: str, priority: int, pinned: bool) -> float | None:
        """Docs/BROKER.md section 6; ``None``: never for being idle."""
        limits = self.broker._policy.limits
        if pinned:
            return limits.pinned_idle_evict_after_s
        row = self.sim.tenant_rows.get(tenant, {})
        if "idle_evict_after" in row:
            return row["idle_evict_after"]
        if row.get("role") == "interactive_chat":
            return 1800.0
        return {
            1: limits.idle_yield_class1_s,
            2: limits.idle_yield_class2_s,
            3: limits.idle_yield_class3_s,
        }[priority]

    def unload(self, effect: UnloadResident, said: Mapping[str, Any] | None, now: float) -> None:
        reading = self.reading
        if reading is None:
            self.fail("an unload without a reading")
            return
        model = next(r for r in reading.residents if r.id == effect.resident_id)
        drain = self.drains.pop(model.id, None)
        grace = self.broker._policy.limits.grace_default_s
        if effect.forced:
            self.counts["drained"] += 1
            self.need(drain is not None and now - drain >= grace - 1e-6, "unloaded in its grace")
        else:
            self.need(not model.busy, f"busy model {model.id} was unloaded without notice")
        if effect.reason == "reservation":
            mine = any(self.reserved_against(d, model.tenant or "") for d in model.devices)
            self.need(mine, "unloaded for a reservation that does not cover it")
            return
        tenant = model.tenant or "studioforge"
        present = self.present(tenant)
        row = self.sim.tenant_rows.get(tenant, {})
        priority = model.priority
        if "idle_priority" in row and not (model.busy or present):
            priority = row["idle_priority"]
        limit = self.idle_limit(tenant, priority, model.pinned)
        used = now if present else max(model.last_used_at, model.ready_at)
        timed_out = not model.busy and limit is not None and now - used >= limit - 1e-6
        if effect.reason == "host_memory":
            chat = "idle_evict_after" in row or row.get("role") == "interactive_chat"
            self.need(not model.pinned and (not chat or timed_out), "chat unloaded for memory")
        elif timed_out:
            since = max(used, self.last_sign.get(tenant, used))
            said_so = said is not None or limit is None or now - since >= limit - 1e-6
            self.need(said_so, f"{model.id} unloaded soon after a person left")
        else:
            self.need(not model.pinned, f"pinned model {model.id} was unloaded")
            if said is None:
                self.fail(f"{model.id} unloaded with idle time left and no better class asking")
                return
            by = said["by_priority"]
            owners = bool(self.overrides("outrank_all"))
            self.need(by < priority or owners, f"class {priority} model forced by class {by}")

    def leases(self, now: float) -> None:
        holder: dict[int, str] = {}
        for lease in self.broker.leases.values():
            self.need(
                (lease.phase == "preempting") == (lease.preemption is not None),
                f"{lease.id} phase {lease.phase} does not match its notice",
            )
            if not lease.standing:
                continue
            for d in lease.devices:
                self.need(d not in holder, f"card {d} has two holders")
                holder[d] = lease.id
            notice = lease.preemption
            if notice is None:
                continue
            told_before = self.before.get(lease.id, (None,))[0] in self.memory_notices
            if (
                notice.resource == "host_memory"
                and notice.id not in self.notices
                and not told_before  # after a restart the same notice has a new id
            ):
                self.need(
                    self.memory_left < self.reading_no,
                    f"{lease.id} is told to end before the last victim's memory was measured",
                )
            self.need(set(notice.devices) <= set(lease.devices), "a notice for a stranger's card")
            if notice.for_request is not None:
                asker = self.broker.requests.get(notice.for_request)
                self.need(asker is not None and asker.waiting, "a notice for nobody")
            known = self.notices.get(notice.id)
            if known is None:
                self.counts["notices"] += 1
                if notice.resource == "host_memory":
                    self.memory_notices.add(notice.id)
                self.notices[notice.id] = (frozenset(notice.devices), now)
                owners = notice.reason_code in ("manual", "reservation", "owner_override")
                until, strong = self.guards.get(lease.id, (0.0, True))
                asker = self.broker.requests.get(notice.for_request or "")
                by = 9 if asker is None else self.counts_as(asker.tenant, asker.priority, "")
                passes = owners or by == 0 or (by == 1 and not strong)
                guarded = now < until - 1e-6
                self.need(passes or not guarded, f"a notice inside the guard of {lease.id}")
            else:
                self.need(set(notice.devices) <= known[0], "more cards under an old deadline")

    def waiting(self, now: float) -> None:
        waiting = [r for r in self.broker.requests.values() if r.waiting]
        for request in waiting:
            self.need(request.lease_id is None, f"{request.id} waits and has a lease")
            self.need(request.blocked_by, f"{request.id} waits without a reason")
        self.stays_behind(now)
        self.class3_bound(waiting, now)

    def stays_behind(self, now: float) -> None:
        """A cut is never in vain: the successor lets the one it was cut for go first."""
        if not self.yields:
            return
        place = {r.id: n for n, r in enumerate(self.broker.queue())}
        for successor, (asker, until) in list(self.yields.items()):
            if successor not in place or asker not in place or now >= until:
                del self.yields[successor]
            else:
                self.need(place[asker] < place[successor], f"{successor} passed {asker}")

    def class3_bound(self, waiting: list[Request], now: float) -> None:
        """A class 3 request waits under 12 h plus one term when class 1 leaves room."""
        limits = self.broker._policy.limits
        bound = limits.reserved_after_s + max(limits.term_class2_s, limits.term_class3_s)
        clean: dict[str, float] = {}
        awake = [r for r in waiting if r.priority == 3 and not r.dormant]
        oldest = min(awake, key=lambda r: (_place(r), r.id), default=None)
        if oldest is not None and self.nothing_in_the_way(oldest, waiting):
            since = self.room_since.get(oldest.id, now)
            clean[oldest.id] = since
            self.longest_clean_wait = max(self.longest_clean_wait, now - since)
            self.need(
                now - since <= bound + self.WAIT_SLACK_S,
                f"{oldest.id} of {oldest.tenant} has waited {now - since:.0f} s with room",
            )
        self.room_since = clean

    def nothing_in_the_way(self, request: Request, waiting: list[Request]) -> bool:
        reading = self.reading
        if reading is None or not reading.probe_ok or (reading.commit_free_gib or 99.0) < 64.0:
            return False
        if any(c.total_gib <= 0 or c.free_gib is None for c in reading.cards):
            return False
        if self.overrides("reserve_devices") or self.overrides("pause_tenant"):
            return False
        if self.overrides("outrank_all") or self.broker.occupancy.occupied:
            return False
        if self.broker.occupancy.unreleased or any(r.priority == 1 for r in waiting):
            return False
        if any(r.priority == 1 or r.pinned for r in reading.residents):
            return False
        for lease in self.broker.leases.values():
            if lease.standing and (lease.priority == 1 or lease.preempt_mode == "ask"):
                return False
        return _fits_on([c for c in request.spec.claims if not c.optional], reading.cards)

    def remember(self) -> None:
        self.before = {
            x.id: (x.preemption.id, x.preemption.forced) if x.preemption else (None, False)
            for x in self.broker.leases.values()
            if x.standing
        }


def _family(item: Lease | Request) -> str:
    return (item.spec.holder or item.tenant).replace(":", "-").split("-")[0].lower()


def _place(request: Request) -> float:
    return request.created_at if request.place_at is None else request.place_at


def _fits_on(claims: Sequence[Claim], cards: Sequence[Card]) -> bool:
    """By brute force: could these cards, empty, meet all of these claims?"""
    if not claims:
        return True
    first, rest = claims[0], claims[1:]
    free = [c for c in cards if (c.free_gib or 0.0) >= first.min_free_gib]
    if first.devices is not None:
        picks = [tuple(c for c in free if c.index in first.devices)]
        picks = [p for p in picks if len(p) == len(first.devices)]
    else:
        free = [c for c in free if c.index not in first.avoid]
        free = [c for c in free if first.class_key in (None, c.class_key)]
        picks = list(itertools.combinations(free, first.count))
        picks = [p for p in picks if len({c.class_key for c in p}) == 1]
    for pick in picks:
        used = {c.index for c in pick}
        if _fits_on(rest, [c for c in cards if c.index not in used]):
            return True
    return False


# -- tenants -----------------------------------------------------------------------------


class Behaviour:
    """Something that acts now and then. ``wake_in`` sets the one timer it has."""

    tenant = ""

    def __init__(self) -> None:
        self.sim: Sim
        self._timer = 0
        self._due: float | None = None

    def start(self, sim: Sim) -> None:
        self.sim = sim
        self.wake_in(0.0)

    def wake_in(self, seconds: float) -> None:
        """Wake after ``seconds`` at the latest; an earlier timer stays."""
        at = self.sim.t + max(0.0, seconds)
        if self._due is not None and self._due <= at + 1e-9:
            return
        self._timer += 1
        self._due = at
        mine = self._timer
        self.sim.at(at, lambda: self._fire(mine))

    def _fire(self, timer: int) -> None:
        if timer == self._timer:
            self._due = None
            self.wake()

    def wake(self) -> None:
        raise NotImplementedError

    def on_event(self, name: str, data: Mapping[str, Any]) -> None:
        """A hint from the event stream."""

    def on_vacate(self, lease_id: str, deadline_s: float) -> None:
        """The vt.1 vacate request."""


@dataclass
class Grant:
    at: float
    lease_id: str
    devices: tuple[int, ...]
    waited_s: float


class Job(Behaviour):
    """A tenant that wants cards, works in items with a checkpoint after each, and leaves.

    With the defaults it is a cooperative ``vt.2`` lane. ``vt2=False`` is an old client that only
    knows acquire, renew and release and asks again when refused. ``ignore=True`` never leaves on a
    notice. ``program``: ``process`` runs a program of its own, ``model`` loads models of the
    server under the lease, ``none`` names nothing.
    """

    def __init__(
        self,
        tenant: str,
        *,
        cards: int = 1,
        devices: Sequence[int] | None = None,
        class_key: str | None = None,
        min_free_gib: float = 0.0,
        claims: Sequence[Claim] | None = None,
        priority: int | None = None,
        work_s: float = float("inf"),
        item_s: float = 300.0,
        vt2: bool = True,
        notice: bool = True,
        shrink: bool = False,
        ignore: bool = False,
        grace_s: float | None = None,
        stop_s: float = 5.0,
        program: Literal["process", "model", "none"] = "process",
        gib: float = 12.0,
        commit_gib: float = 4.0,
        host_memory_gib: float | None = None,
        vacate: bool = False,
        expected: bool = False,
        guard_s: float | None = None,
        claim: bool = True,
        ttl_s: float | None = 90.0,
        poll_s: float = 10.0,
        retry_s: float = 30.0,
        repeat: bool = False,
        gap_s: float = 0.0,
        hang_s: float | None = None,
        job_id: str | None = "auto",
        key: str | None = None,
    ) -> None:
        super().__init__()
        self.tenant = tenant
        self.key = key or SPLIT_KEY_OF.get(tenant, tenant)
        if claims is None:
            if devices is not None:
                claims = (Claim(devices=tuple(devices), min_free_gib=min_free_gib),)
            else:
                claims = (Claim(count=cards, class_key=class_key, min_free_gib=min_free_gib),)
        self.claims = tuple(claims)
        self.priority = priority
        self.work_s = work_s
        self.item_s = item_s
        self.vt2 = vt2
        self.notice = notice and vt2
        self.shrink = shrink
        self.ignore = ignore
        self.grace_s = grace_s
        self.stop_s = stop_s
        self.program = program
        self.gib = gib
        self.commit_gib = commit_gib
        self.host_memory_gib = host_memory_gib
        self.vacate = vacate
        self.expected = expected
        self.guard_s = guard_s
        self.claim = claim
        self.ttl_s = ttl_s
        self.poll_s = poll_s
        self.retry_s = retry_s
        self.repeat = repeat
        self.gap_s = gap_s
        self.hang_s = hang_s
        #: ``auto``: every Job is a job of its own; ``None``: it says nothing.
        self.job_id = job_id

        self.state = "new"
        self.request_id: str | None = None
        self.lease_id: str | None = None
        self.pids: list[int] = []
        self.wanted_since: float | None = None
        self.progress = 0.0
        self.checkpoints = 0
        self._last = 0.0
        self._renewed = 0.0
        self.stop_at = 0.0
        self.paused = False
        # what happened
        self.grants: list[Grant] = []
        self.notices: list[tuple[float, str, float]] = []
        self.preempted: list[tuple[float, str]] = []
        self.refusals: list[tuple[float, str, Mapping[str, Any]]] = []
        self.lost_s = 0.0
        self.failures = 0
        self.finished = 0
        self.last_notice: str | None = None

    def start(self, sim: Sim) -> None:
        if self.job_id == "auto":
            self.job_id = sim._new_id("job-")
        super().start(sim)

    @property
    def caller(self) -> Caller:
        return Caller(f"key:{self.key}", "inference", self.tenant)

    @property
    def running(self) -> bool:
        return self.state == "running"

    @property
    def first_grant(self) -> Grant | None:
        return self.grants[0] if self.grants else None

    def spec(self) -> Spec:
        expected = None
        if self.expected and self.work_s != float("inf"):
            expected = max(0.0, self.work_s - self.progress)
        return Spec(
            claims=self.claims,
            priority=self.priority,
            host_memory_gib=self.host_memory_gib,
            expected_duration_s=expected,
            grace_s=self.grace_s,
            ttl_s=self.ttl_s,
            accepts_preemption=self.notice,
            can_shrink=self.shrink,
            vt2=self.vt2,
            job_id=self.job_id,
            model_ids=(f"example/{self.tenant}-model",) if self.program == "model" else (),
            vacate_url="http://example.invalid/vacate" if self.vacate else None,
        )

    def wake(self) -> None:
        if self.state == "new" and not self.paused:
            self._ask()
        elif self.state == "waiting":
            self._poll()
        elif self.state in ("running", "unclaimed"):
            self._work()
        elif self.state == "stopping":
            if self.sim.t >= self.stop_at - 1e-9:
                self._leave()
            else:
                self._renew_quietly()

    def on_event(self, name: str, data: Mapping[str, Any]) -> None:
        mine = name == "lease.granted" and self.request_id is not None
        if mine and data.get("request_id") == self.request_id:
            self.wake_in(1.0)
        news = name in ("lease.preempt_notice", "lease.preempted", "lease.expired")
        if news and self.lease_id is not None and data.get("lease_id") == self.lease_id:
            self.wake_in(1.0)

    def on_vacate(self, lease_id: str, deadline_s: float) -> None:
        if lease_id != self.lease_id or self.ignore or self.state != "running":
            return
        self.notices.append((self.sim.t, "vacate", deadline_s))
        self._stop_soon()

    # -- asking ------------------------------------------------------------------------------

    def _ask(self) -> None:
        if self.wanted_since is None:
            self.wanted_since = self.sim.t
        got = self.sim.submit(self, self.spec(), queue=self.vt2)
        if isinstance(got, Lease):
            self._granted(got)
        elif isinstance(got, Request):
            self.state, self.request_id = "waiting", got.id
            self.wake_in(self.poll_s)
        else:
            if got is not None:
                self.refusals.append((self.sim.t, got.code, got.details))
                self.sim.metrics.refusals += 1
            self.wake_in(self.retry_s)

    def _poll(self) -> None:
        got = self.sim.call("get_request", self.request_id, asked=True)
        if got is None:
            self.wake_in(self.poll_s)
        elif isinstance(got, BrokerRefusal) or got.phase in ("cancelled", "expired"):
            self.state, self.request_id = "new", None
            self.wake_in(self.retry_s)
        elif got.phase == "granted" and got.lease_id in self.sim.written:
            lease = self.sim.broker.leases[got.lease_id]
            if lease.standing:
                self._granted(lease)
            elif lease.successor_request:
                self.request_id = lease.successor_request
                self.wake_in(1.0)
            else:
                self.state, self.request_id = "new", None
                self.wake_in(self.retry_s)
        else:
            self.wake_in(self.poll_s)

    def _granted(self, lease: Lease) -> None:
        waited = 0.0 if self.wanted_since is None else self.sim.t - self.wanted_since
        self.wanted_since = None
        self.lease_id, self.request_id = lease.id, None
        self.grants.append(Grant(self.sim.t, lease.id, lease.devices, waited))
        self.sim.metrics.waits[lease.priority].append(waited)
        self._last = self._renewed = self.sim.t
        if not self.claim:
            self.state = "unclaimed"
            self.wake_in(self.poll_s)
            return
        self.state = "running"
        if self.vt2:
            got = self._renew()
            if isinstance(got, BrokerRefusal):
                self._gone(got)
                return
        self._start_program(lease)
        self.wake_in(1.0 if self.guard_s else self._next_wake())
        if self.guard_s and self.vt2:
            self._renew(no_preempt_for_s=self.guard_s)

    def _start_program(self, lease: Lease) -> None:
        if self.program == "process":
            pid = self.sim.spawn(self.tenant, lease.devices, self.gib, self.commit_gib)
            self.pids.append(pid)
            self._renew(pids=(pid,))
        elif self.program == "model":
            self.sim.load_model(
                f"m-{lease.id}",
                lease.devices,
                self.tenant,
                lease.priority,
                gib=self.gib,
                busy=True,
                lease_id=lease.id,
            )

    def stop_program(self) -> None:
        for pid in self.pids:
            self.sim.kill(pid)
        self.pids = []
        for model in [m for m in self.sim.world.models.values() if m.lease_id == self.lease_id]:
            self.sim.remove_model(model.id)

    # -- working -----------------------------------------------------------------------------

    def _renew(self, **more: Any) -> Any:
        self._renewed = self.sim.t
        return self.sim.call("renew", self.caller, self.lease_id, **more)

    def _renew_quietly(self) -> None:
        got = self._renew()
        if isinstance(got, BrokerRefusal):
            self._gone(got)
        else:
            self.wake_in(min(self.poll_s, self.stop_at - self.sim.t))

    def _next_wake(self) -> float:
        to_item = self.item_s - (self.progress % self.item_s)
        return max(1.0, min(self.poll_s, to_item, self.work_s - self.progress))

    def _work(self) -> None:
        if self.state == "unclaimed":
            self._watch_unclaimed()
            return
        self.progress += self.sim.t - self._last
        self._last = self.sim.t
        if self.progress >= self.work_s - 1e-6:
            self._finish()
            return
        more: dict[str, Any] = {}
        items = int(self.progress // self.item_s + 1e-9)
        if items > self.checkpoints and self.vt2:
            self.checkpoints = items
            more["checkpoint"] = True
            if self.guard_s:
                more["no_preempt_for_s"] = self.guard_s
        if self.expected and self.work_s != float("inf") and self.vt2:
            more["expected_remaining_s"] = self.work_s - self.progress
        got = self._renew(**more)
        if got is None:  # the broker is down: the work goes on
            self.wake_in(self._next_wake())
        elif isinstance(got, BrokerRefusal):
            self._gone(got)
        elif got.preemption is not None and self.vt2 and not self.ignore and self.notice:
            self.last_notice = got.preemption.reason_code
            left = got.preemption.deadline_at - self.sim.now()
            self.notices.append((self.sim.t, got.preemption.reason_code, left))
            part = got.preemption.devices
            if self.shrink and got.preemption.resource == "gpu" and len(part) < len(got.devices):
                self._give_back(got, part)
            else:
                self._stop_soon()
        else:
            if got.preemption is not None and got.preemption.id != self.last_notice:
                self.last_notice = got.preemption.id
                left = got.preemption.deadline_at - self.sim.now()
                self.notices.append((self.sim.t, got.preemption.reason_code, left))
            if self.shrink and got.devices and self.pids:
                self._follow_growth(got)
            self.wake_in(self._next_wake())

    def _watch_unclaimed(self) -> None:
        """A tenant that never claims still reads its ticket: one successor, then nothing."""
        lease = self.sim.broker.leases.get(self.lease_id or "")
        if lease is None or not lease.standing:
            successor = None if lease is None else lease.successor_request
            self.state = "waiting" if successor else "done"
            self.request_id, self.lease_id = successor, None
        self.wake_in(self.poll_s)

    def _give_back(self, lease: Lease, devices: tuple[int, ...]) -> None:
        """Free the named cards, keep the rest and go on (BROKER.md section 4)."""
        keep = tuple(d for d in lease.devices if d not in devices)
        for pid in self.pids:
            program = self.sim.world.processes.get(pid)
            if program is not None:
                program.gib = dict.fromkeys(keep, self.gib)
        for model in self.sim.world.models.values():
            if model.lease_id == lease.id:
                model.devices, model.gib = keep, dict.fromkeys(keep, self.gib)
        self.sim.stir()
        got = self._renew(release_devices=devices)
        if isinstance(got, BrokerRefusal):
            self._gone(got)
        else:
            self.wake_in(self._next_wake())

    def _follow_growth(self, lease: Lease) -> None:
        program = self.sim.world.processes.get(self.pids[0])
        if program is not None:
            program.gib = dict.fromkeys(lease.devices, self.gib)

    def _stop_soon(self) -> None:
        self.state = "stopping"
        self.stop_at = self.sim.t + self.stop_s
        done = int(self.progress // self.item_s + 1e-9) * self.item_s
        self.lost_s += self.progress - done
        self.progress = done
        self.wake_in(self.stop_s)

    def _finish(self) -> None:
        self.stop_program()
        got = self.sim.call("release", self.caller, self.lease_id)
        if got is None:
            self.wake_in(self.poll_s)
            return
        self.finished += 1
        self.lease_id = None
        self.progress, self.checkpoints = 0.0, 0
        if self.repeat:
            self.state = "new"
            self.wake_in(self.gap_s)
        else:
            self.state = "done"

    def _leave(self) -> None:
        """Stop, save, free the memory, then give the lease back."""
        self.stop_program()
        got = self.sim.call("release", self.caller, self.lease_id)
        if got is None:
            self.wake_in(self.poll_s)
        elif isinstance(got, BrokerRefusal):
            self._gone(got)
        elif got.successor_request:
            self.preempted.append((self.sim.t, got.id))
            self.state, self.request_id, self.lease_id = "waiting", got.successor_request, None
            self.wanted_since = self.sim.t
            self.wake_in(self.poll_s)
        else:
            if got.phase == "preempted":
                self.preempted.append((self.sim.t, got.id))
            self.state, self.lease_id = "new", None
            self.wake_in(self.retry_s)

    def _gone(self, refusal: BrokerRefusal) -> None:
        """The lease ended without this tenant doing it."""
        lease_id = self.lease_id or ""
        self.refusals.append((self.sim.t, refusal.code, refusal.details))
        successor = refusal.details.get("successor_request")
        if refusal.code == "preempted" or refusal.details.get("phase") == "preempted":
            self.preempted.append((self.sim.t, lease_id))
        else:
            self.failures += 1
        if not self.ignore:
            self.stop_program()
        elif self.hang_s is not None:
            self.sim.after(self.hang_s, self.stop_program)
        self.lease_id = None
        self.wanted_since = self.sim.t
        if successor:
            self.state, self.request_id = "waiting", successor
            self.wake_in(self.poll_s)
        else:
            self.state = "new"
            self.wake_in(self.retry_s)

    # -- from outside ------------------------------------------------------------------------

    def die(self) -> None:
        """The program is gone and says nothing."""
        self.state = "dead"
        for pid in self.pids:
            self.sim.kill(pid)
        self.pids = []

    def pause(self) -> None:
        """Its own script stops it: programs end, the lease is released if anybody answers."""
        self.paused = True
        if self.state in ("running", "stopping", "unclaimed"):
            self.stop_program()
            self.sim.call("release", self.caller, self.lease_id, requeue=False)
            self.lease_id = None
        elif self.state == "waiting":
            self.sim.call("cancel", self.caller, self.request_id)
        if self.state != "dead":
            self.state = "new"

    def resume(self) -> None:
        self.paused = False
        self.wake_in(0.0)

    def quit(self) -> None:
        self.pause()
        self.state = "done"


class ModelUser(Behaviour):
    """Calls that are not made under a lease: a model of the server, used now and then.

    ``sessions`` are ``(start, end)`` in sim seconds; ``presence=True`` says a person is there
    during them. Without sessions it is used for ever. The model is loaded on demand on
    ``device``, or on any card without a lease, a model or a reservation.
    """

    def __init__(
        self,
        tenant: str,
        model: str,
        *,
        device: int | None = None,
        gib: float = 10.0,
        priority: int | None = None,
        sessions: Sequence[tuple[float, float]] | None = None,
        every_s: float = 120.0,
        busy_s: float = 20.0,
        presence: bool = False,
        pinned: bool = False,
        key: str | None = None,
    ) -> None:
        super().__init__()
        self.tenant = tenant
        self.model = model
        self.device = device
        self.gib = gib
        self.priority = priority
        self.sessions = sessions
        self.every_s = every_s
        self.busy_s = busy_s
        self.presence = presence
        self.pinned = pinned
        self.key = key or SPLIT_KEY_OF.get(tenant, tenant)
        self.turns = 0
        self.blocked = 0
        self._next_turn = 0.0
        self._done_at: float | None = None

    @property
    def caller(self) -> Caller:
        return Caller(f"key:{self.key}", "inference", self.tenant)

    def _session(self) -> tuple[bool, float]:
        """Is one on, and in how many seconds does that change?"""
        if self.sessions is None:
            return True, float("inf")
        t = self.sim.t
        for start, end in self.sessions:
            if t < start:
                return False, start - t
            if t < end:
                return True, end - t
        return False, float("inf")

    def wake(self) -> None:
        on, change = self._session()
        model = self.sim.world.models.get(self.model)
        if self._done_at is not None and self.sim.t >= self._done_at - 1e-9:
            self._done_at = None
            if model is not None:
                self.sim.use_model(self.model, busy=False)
        if on and self.presence:
            self.sim.call("presence", self.caller, True, 90.0)
        if on and self.sim.t >= self._next_turn - 1e-9:
            self._turn()
        waits = [change]
        if on:
            waits.append(max(1.0, self._next_turn - self.sim.t))
            if self.presence:
                waits.append(30.0)
        if self._done_at is not None:
            waits.append(max(1.0, self._done_at - self.sim.t))
        if min(waits) != float("inf"):
            self.wake_in(min(waits))

    def _turn(self) -> None:
        self._next_turn = self.sim.t + self.every_s
        if self.model not in self.sim.world.models and not self._load():
            self.blocked += 1
            self._next_turn = self.sim.t + min(self.every_s, 30.0)
            return
        if self.model in self.sim.drained:
            return  # no new requests are routed to it
        self.turns += 1
        self.sim.use_model(self.model, busy=True)
        self._done_at = self.sim.t + self.busy_s

    def _load(self) -> bool:
        identity = self.sim.policy.identify_call(self.caller, self.model, self.priority)
        card = self.sim.free_card(identity.tenant, self.gib, self.device)
        if card is None:
            return False
        self.sim.load_model(
            self.model,
            (card,),
            identity.tenant,
            identity.effective.priority,
            gib=self.gib,
            pinned=self.pinned,
        )
        return True


class LendScript(Behaviour):
    """Lends cards to the person at the machine, and takes them back (docs/BROKER.md 11).

    It asks for a reservation (or, with ``lanes``, for a pause of those tenants on the cards, so
    that everybody else may use them) and then pauses its own work whatever the answer was.
    ``free`` and ``unfree`` are what the script's user types.
    """

    tenant = "lend-script"

    def __init__(
        self, jobs: Sequence[Job] = (), *, lanes: Sequence[str] = (), caller: Caller | None = None
    ) -> None:
        super().__init__()
        self.jobs = list(jobs)
        self.lanes = tuple(lanes)
        self.mine: list[str] = []
        self.answers: list[str] = []
        self.caller = caller or Caller("key:k-lend", "admin", "lend-script")

    def start(self, sim: Sim) -> None:
        self.sim = sim

    def wake(self) -> None:
        pass

    def free(self, devices: Sequence[int], for_s: float) -> str:
        whom: dict[str, Any] = {"tenant": "owner"}
        if self.lanes:
            whom = {"target": {"tenants": list(self.lanes)}}
        got = self.sim.call(
            "add_override",
            self.caller,
            "pause_tenant" if self.lanes else "reserve_devices",
            devices=tuple(devices),
            preempt=True,
            for_s=for_s,
            client_ref=f"lend-{len(self.answers) + 1}",
            **whom,
        )
        if isinstance(got, Override):
            self.mine.append(got.id)
            answer = "paused" if self.lanes else "reserved"
        else:
            answer = "down" if got is None else got.code
        self.answers.append(answer)
        for job in self.jobs:
            job.pause()
        return answer

    def extend(self, for_s: float) -> None:
        """Until later, without a moment in which the cards are anybody's."""
        for override_id in self.mine:
            self.sim.call("patch_override", self.caller, override_id, for_s=for_s)

    def unfree(self) -> None:
        for override_id in self.mine:
            self.sim.call("clear_override", self.caller, override_id)
        self.mine = []
        for job in self.jobs:
            job.resume()


# -- the simulation ----------------------------------------------------------------------


class Sim:
    """One machine, one broker, any number of tenants, one seed."""

    def __init__(
        self,
        policy: Mapping[str, Any] | None = None,
        *,
        cards: Sequence[Card] | None = None,
        start: str = "12:00",
        seed: int = 0,
        unload_s: float = 3.0,
        load_s: float = 10.0,
        write_s: float = 0.0,
        hot_s: float = 200.0,
        check: bool = True,
    ) -> None:
        document = dict(policy) if policy is not None else policy_document()
        self.policy = PolicyBook(document)
        self.tenant_rows = {row["name"]: row for row in document.get("tenants", [])}
        self.windows = list(document.get("windows", []))
        self.world = World(cards or default_cards())
        self.rng = random.Random(seed)
        self.t = 0.0
        hours, minutes = start.split(":")
        self.start_s = int(hours) * 3600 + int(minutes) * 60
        self.wall_offset = 0.0
        self.unload_s = unload_s
        self.load_s = load_s
        self.write_s = write_s
        self.hot_s = hot_s
        self.log: deque[str] = deque(maxlen=200)
        self.metrics = Metrics()
        self.events: list[tuple[float, EventNote]] = []
        self.audit: list[tuple[float, AuditNote]] = []
        self.effects: list[tuple[float, Effect]] = []
        self.keep_history = True
        #: Leases whose grant has been written into the lease book.
        self.written: set[str] = set()
        self.drained: set[str] = set()
        self.catalogue: dict[str, SimModel] = {}
        self.behaviours: list[Behaviour] = []
        #: The next this many grants cannot be written.
        self.fail_grants = 0
        self.down = False
        self.restarts = 0
        self._snapshot: dict[str, Any] | None = None
        self._heap: list[tuple[float, int, Callable[[], object]]] = []
        self._seq = itertools.count()
        self._ids = itertools.count(1)
        self._tick_no = 0
        self._tick_at = 0.0
        self._hot_until = 0.0
        self._counted = 0.0
        self.clock = self._clock(0.0)
        self.broker = Broker(self.policy, self.clock, new_id=self._new_id)
        self.checker = Checker(self) if check else None
        self._set_tick(0.0)

    # -- time ----------------------------------------------------------------------------------

    def _new_id(self, prefix: str) -> str:
        return f"{prefix}{next(self._ids):06d}"

    def _clock(self, start: float) -> Clock:
        return Clock(lambda: self.t, self.wall, start=start)

    def wall(self) -> float:
        return DAY_START + self.start_s + self.t + self.wall_offset

    def now(self) -> float:
        """Broker time."""
        return self.clock.now()

    def hhmm(self, t: float | None = None) -> str:
        at = self.start_s + (self.t if t is None else t)
        return f"d{int(at // 86400)} {int(at % 86400 // 3600):02d}:{int(at % 3600 // 60):02d}"

    def clock_t(self, hhmm: str, day: int = 0) -> float:
        """The sim second at which the clock on the wall says ``hhmm`` on that day."""
        hours, minutes = hhmm.split(":")
        return day * 86400.0 + int(hours) * 3600 + int(minutes) * 60 - self.start_s

    def at(self, t: float, action: Callable[[], object]) -> None:
        heapq.heappush(self._heap, (max(t, self.t), next(self._seq), action))

    def after(self, seconds: float, action: Callable[[], object]) -> None:
        self.at(self.t + max(0.0, seconds), action)

    def run_to(self, t: float) -> None:
        while self._heap and self._heap[0][0] <= t:
            at, _, action = heapq.heappop(self._heap)
            self.t = max(self.t, at)
            action()
        self.t = max(self.t, t)

    def run(self, seconds: float) -> None:
        self.run_to(self.t + seconds)

    def run_until(self, done: Callable[[], object], limit_s: float, step_s: float = 5.0) -> float:
        """Run until ``done()``; returns the seconds it took. Raises after ``limit_s``."""
        start = self.t
        while not done():
            if self.t - start >= limit_s:
                tail = "\n".join(list(self.log)[-50:])
                raise AssertionError(f"not within {limit_s:g} s:\n{tail}")
            self.run(step_s)
        return self.t - start

    def note(self, text: str) -> None:
        self.log.append(f"{self.t:9.0f} {self.hhmm()} {text}")

    # -- the broker's rounds -------------------------------------------------------------------

    def _set_tick(self, at: float) -> None:
        self._tick_no += 1
        self._tick_at = at
        mine = self._tick_no
        self.at(at, lambda: self._periodic(mine))

    def _periodic(self, number: int) -> None:
        if number != self._tick_no:
            return
        self.tick()
        step = self.policy.limits.tick_s
        if self.t >= self._hot_until:
            step += QUIET_S
        self._set_tick(self.t + step)

    def stir(self) -> None:
        """Something changed: measure again soon and often for a while."""
        self._hot_until = self.t + self.hot_s
        soon = self.t + self.policy.limits.tick_s
        if self._tick_at > soon:
            self._set_tick(soon)

    def tick(self) -> None:
        """One round: measure, then decide."""
        if self.down:
            return
        self._count()
        reading = self.world.reading()
        if self.checker is not None:
            self.checker.saw(reading)
        self.broker.observe(reading)
        self._drain()
        self.broker.tick()
        self._drain()

    def _count(self) -> None:
        """Card time since the last round, by tenant and window."""
        passed = self.t - self._counted
        self._counted = self.t
        self.metrics.hours = self.t / 3600.0
        held: dict[str, int] = {}
        for lease in self.broker.leases.values():
            if lease.standing:
                held[lease.tenant] = held.get(lease.tenant, 0) + len(lease.devices)
        for model in self.world.models.values():
            if model.lease_id is None:
                held[model.tenant] = held.get(model.tenant, 0) + len(model.devices)
        wall = self.wall()
        for tenant, cards in held.items():
            row = self.metrics.card_s.setdefault(tenant, [0.0, 0.0])
            row[0 if self.policy.window(tenant, wall) else 1] += passed * cards

    def call(self, name: str, *args: Any, **more: Any) -> Any:
        """One call to the broker: its answer, its refusal, or ``None`` while it is down."""
        if self.down:
            return None
        try:
            result = getattr(self.broker, name)(*args, **more)
        except BrokerRefusal as refusal:
            result = refusal
        if self.checker is not None:
            self.checker.called(name, args, more, result)
        self._drain()
        return result

    def submit(self, who: Job, spec: Spec, *, queue: bool) -> Any:
        got = self.call("submit", who.caller, spec, queue=queue)
        if isinstance(got, Lease) and not got.standing:
            return BrokerRefusal("broker_not_ready", "The grant could not be written.")
        kind = type(got).__name__ if got is not None else "down"
        detail = f"{got.code} {got.details.get('studioforge_code', '')}" if kind[0] == "B" else ""
        self.note(f"submit {who.tenant} p={spec.priority} queue={queue} -> {kind} {detail}")
        return got

    def _drain(self) -> None:
        effects = self.broker.take_effects()
        events = self.broker.take_events()
        audit = self.broker.take_audit()
        for event in events:
            self._event(event)
        for entry in audit:
            self.note(f"audit {entry.actor} {entry.action} {entry.target}")
            forced = entry.new is not None and entry.new.get("forced")
            if entry.action in FORCED and forced:
                self.metrics.forced_ends += 1
            if self.keep_history:
                self.audit.append((self.t, entry))
        for effect in effects:
            self.note(f"effect {_short(effect)}")
            if self.keep_history:
                self.effects.append((self.t, effect))
        if self.checker is not None:
            self.checker.check(effects, audit)
        failed = [e.lease_id for e in effects if isinstance(e, GrantLease) and self._failing()]
        for effect in effects:
            self._carry_out(effect, failed)
        for event in events:
            if event.type in ("lease.preempt_notice", "resident.evict_notice"):
                self.after(event.data["deadline_in_s"] + 0.01, self.tick)
        if effects or events:
            self.stir()
        for lease_id in failed:
            self.broker.grant_failed(lease_id, "the simulator could not write it")
            self._drain()

    def _failing(self) -> bool:
        if self.fail_grants <= 0:
            return False
        self.fail_grants -= 1
        return True

    def _event(self, event: EventNote) -> None:
        data = " ".join(f"{k}={v}" for k, v in event.data.items() if k != "tenant")
        self.note(f"event {event.type} {event.subject} {event.tenant or ''} {data}")
        if self.keep_history:
            self.events.append((self.t, event))
        if event.type == "lease.preempted":
            self.metrics.preemptions += 1
        elif event.type == "resident.evicted":
            self.metrics.evictions += 1
            if event.data.get("forced"):
                self.metrics.preemptions += 1
        elif event.type == "lease.granted":
            self.metrics.grants += 1
        for behaviour in self.behaviours:
            if behaviour.tenant == event.tenant:
                behaviour.on_event(event.type, event.data)

    def _carry_out(self, effect: Effect, failed: list[str]) -> None:
        if isinstance(effect, GrantLease):
            if effect.lease_id in failed:
                return
            if self.write_s:
                self.after(self.write_s, lambda: self.written.add(effect.lease_id))
            else:
                self.written.add(effect.lease_id)
        elif isinstance(effect, EndLease):
            if effect.unload:
                for m in self.world.models.values():
                    if m.lease_id == effect.lease_id:
                        self.after(self.unload_s, self._remover(m.id, m))
        elif isinstance(effect, AskToVacate):
            for behaviour in self.behaviours:
                self.after(1.0, _vacater(behaviour, effect))
        elif isinstance(effect, DrainResident):
            self.drained.add(effect.resident_id)
            self.after(effect.deadline_s + 0.01, self.tick)
        elif isinstance(effect, UndrainResident):
            self.drained.discard(effect.resident_id)
        elif isinstance(effect, UnloadResident):
            self.drained.discard(effect.resident_id)
            model = self.world.models.get(effect.resident_id)
            if model is not None:
                self.after(self.unload_s, self._remover(model.id, model))
        elif isinstance(effect, RestoreResident):
            old = self.catalogue.get(effect.resident_id)
            if old is None:
                return
            self.metrics.restores += 1
            gib = dict.fromkeys(effect.devices, max(old.gib.values()))
            now = self.now()
            model = SimModel(
                old.id, effect.devices, gib, old.tenant, old.priority, now, now, busy=True
            )
            self.world.models[old.id] = model
            self.after(0.0, self.tick)  # "observe at once when this server starts to load"
            self.after(self.load_s, lambda: self._loaded(model))

    def _loaded(self, model: SimModel) -> None:
        if self.world.models.get(model.id) is model:
            model.busy = False
            model.ready_at = model.last_used_at = self.now()
            self.stir()

    def _remover(self, model_id: str, model: SimModel) -> Callable[[], None]:
        def remove() -> None:
            if self.world.models.get(model_id) is model:
                self.remove_model(model_id)

        return remove

    # -- the world, as the tenants change it ---------------------------------------------------

    def add(self, behaviour: Behaviour, at: float | None = None) -> Any:
        """A tenant joins, now or at sim second ``at``."""
        self.behaviours.append(behaviour)
        behaviour.sim = self
        if at is None or at <= self.t:
            behaviour.start(self)
        else:
            self.at(at, lambda: behaviour.start(self))
        return behaviour

    def job(self, tenant: str, at: float | None = None, **more: Any) -> Job:
        job: Job = self.add(Job(tenant, **more), at)
        self.run_to(self.t)
        return job

    def spawn(self, owner: str, devices: Iterable[int], gib: float, commit_gib: float = 4.0) -> int:
        pid = self.world.next_pid
        self.world.next_pid += 1
        held = dict.fromkeys(devices, gib)
        self.world.processes[pid] = SimProcess(pid, owner, held, commit_gib, self.t)
        self.stir()
        return pid

    def kill(self, pid: int) -> None:
        if self.world.processes.pop(pid, None) is not None:
            self.stir()

    def load_model(
        self,
        model_id: str,
        devices: Iterable[int],
        tenant: str,
        priority: int,
        *,
        gib: float = 10.0,
        busy: bool = False,
        pinned: bool = False,
        lease_id: str | None = None,
        commit_gib: float = 4.0,
    ) -> SimModel:
        """The server has a model there; the broker is told at once, as the integration must."""
        cards = tuple(sorted(devices))
        now = self.now()
        model = SimModel(
            model_id,
            cards,
            dict.fromkeys(cards, gib),
            tenant,
            priority,
            now,
            now,
            busy,
            pinned,
            lease_id,
            commit_gib,
        )
        self.world.models[model_id] = model
        if lease_id is None:
            self.catalogue[model_id] = model
        self.note(f"load {model_id} on {cards} for {tenant} p={priority}")
        self.stir()
        self.tick()
        return model

    def use_model(self, model_id: str, *, busy: bool) -> None:
        model = self.world.models.get(model_id)
        if model is not None:
            model.busy = busy
            model.last_used_at = self.now()
            self.stir()

    def remove_model(self, model_id: str) -> None:
        if self.world.models.pop(model_id, None) is not None:
            self.drained.discard(model_id)
            self.note(f"gone {model_id}")
            self.stir()

    def free_card(self, tenant: str, gib: float, wanted: int | None = None) -> int | None:
        """Where the server may put a model: no lease, no reservation, enough free memory."""
        wall = self.wall()
        leased = {d for x in self.broker.leases.values() if x.standing for d in x.devices}
        for o in self.broker.overrides.values():
            if o.kind == "reserve_devices" and o.active(wall) and o.tenant != tenant:
                leased.update(o.devices)
        for d, card in sorted(self.world.cards.items()):
            if wanted is not None and d != wanted:
                continue
            if d not in leased and card.total_gib - self.world.used(d) >= gib:
                return d
        return None

    # -- trouble -------------------------------------------------------------------------------

    def restart(self, down_s: float = 5.0) -> None:
        """The server stops and comes back from its snapshot, ``down_s`` later."""
        if self.down:
            return
        self._snapshot = json.loads(json.dumps(self.broker.snapshot()))
        self.down = True
        self.note(f"server stops for {down_s:g} s")
        if down_s <= 0:
            self._come_back()
        else:
            self.after(down_s, self._come_back)

    def _come_back(self) -> None:
        assert self._snapshot is not None

        def factory(start: float) -> Clock:
            self.clock = self._clock(start)
            return self.clock

        self.broker = Broker.restore(self._snapshot, self.policy, factory, new_id=self._new_id)
        self.down = False
        self.restarts += 1
        if self.checker is not None:
            self.checker.restarted()
        self.note("server is back")
        self.stir()
        self._drain()
        self.tick()

    def sleep(self, seconds: float) -> None:
        """The machine sleeps: nothing runs, and both clocks have moved when it wakes."""
        self.note(f"the machine sleeps {seconds:g} s")
        self.t += seconds
        self._heap = [(at + seconds, n, action) for at, n, action in self._heap]
        heapq.heapify(self._heap)
        self._tick_at += seconds
        self._hot_until += seconds
        for behaviour in self.behaviours:
            if behaviour._due is not None:
                behaviour._due += seconds
            if isinstance(behaviour, Job):
                behaviour._last += seconds
                behaviour.stop_at += seconds

    def jump_wall(self, seconds: float) -> None:
        self.wall_offset += seconds
        self.note(f"the wall clock jumps by {seconds:g} s")

    # -- looking -------------------------------------------------------------------------------

    def lease(self, lease_id: str | None) -> Lease:
        assert lease_id is not None, "no lease"
        return self.broker.leases[lease_id]

    def holder_of(self, device: int) -> str | None:
        for lease in self.broker.leases.values():
            if lease.standing and device in lease.devices:
                return lease.tenant
        return None

    def told(self, name: str) -> list[tuple[float, EventNote]]:
        return [(t, e) for t, e in self.events if e.type == name]

    def did(self, kind: type) -> list[tuple[float, Any]]:
        return [(t, e) for t, e in self.effects if isinstance(e, kind)]

    def forced(self) -> list[tuple[float, AuditNote]]:
        """Leases cut at a deadline, and models moved for a better class."""
        return [
            (t, a) for t, a in self.audit if a.action in FORCED and a.new and a.new.get("forced")
        ]


def _vacater(behaviour: Behaviour, effect: AskToVacate) -> Callable[[], None]:
    return lambda: behaviour.on_vacate(effect.lease_id, effect.deadline_s)


def _short(effect: Effect) -> str:
    if isinstance(effect, GrantLease):
        return f"GrantLease {effect.lease_id} {effect.tenant} {effect.devices} p={effect.priority}"
    return repr(effect)


# -- random traffic ----------------------------------------------------------------------

#: Short terms and aging, so that three simulated days go through them many times.
RANDOM_SETTINGS = {
    "tick_s": 30,
    "aged_after_s": 3600,
    "reserved_after_s": 10800,
    "term_class2_s": 5400,
    "term_class3_s": 10800,
    "ended_lease_keep_s": 3600,
    "ended_request_keep_s": 3600,
}


def random_traffic(seed: int, days: float = 3.0, *, faults: bool = True) -> Sim:
    """A few days of everybody at once, with trouble. The checker runs all the time."""
    sim = Sim(
        policy_document(settings=RANDOM_SETTINGS),
        start="00:00",
        seed=seed,
        hot_s=60.0,
    )
    sim.keep_history = False
    rng = sim.rng
    end = days * 86400.0
    slow: dict[str, Any] = {"poll_s": 240.0, "ttl_s": 900.0, "retry_s": 300.0}
    lanes = [
        sim.add(
            Job(
                name,
                cards=1,
                class_key=cls,
                work_s=rng.uniform(1800, 14400),
                item_s=900,
                repeat=True,
                gap_s=rng.uniform(60, 3600),
                program=program,  # type: ignore[arg-type]
                notice=notice,
                vt2=vt2,
                vacate=vacate,
                grace_s=rng.choice([None, 30, 90]),
                stop_s=rng.choice([5.0, 20.0, 60.0]),
                host_memory_gib=rng.choice([None, 0, 8]),
                **slow,
            )
        )
        for name, cls, program, notice, vt2, vacate in (
            ("bench", BIG, "process", True, True, False),
            ("bench", None, "process", True, True, False),
            ("bench-judge", SMALL, "model", True, True, False),
            ("bench-judge", None, "process", False, False, rng.random() < 0.5),
        )
    ]
    for hour in range(int(days * 24)):
        base = hour * 3600.0
        if base % 86400 in range(2700, 36000, 3600) or hour % 24 == 0:
            translator = Job("translator", class_key=SMALL, work_s=1500, item_s=300, **slow)
            sim.add(translator, base + 2700)
        for _ in range(rng.choice([0, 0, 1])):
            count = rng.choice([1, 1, 2, 2, 4])
            claims = None
            if count == 4:
                claims = (Claim("big", count=2, class_key=BIG), Claim("small", count=2))
            video = Job(
                "video-pipeline",
                cards=count,
                claims=claims,
                priority=rng.choice([2, 2, 3]),
                work_s=rng.uniform(600, 5400),
                expected=rng.random() < 0.6,
                shrink=rng.random() < 0.3,
                ignore=rng.random() < 0.05,
                hang_s=600.0,
                **slow,
            )
            sim.add(video, base + rng.uniform(0, 3600))
        if rng.random() < 0.3:
            voice = Job("voice-server", priority=1, work_s=rng.uniform(300, 2400), **slow)
            sim.add(voice, base + rng.uniform(0, 3600))
        if rng.random() < 0.25:
            image = Job("image-frontend", priority=rng.choice([1, 2]), work_s=900, **slow)
            sim.add(image, base + rng.uniform(0, 3600))
    sessions = []
    at = rng.uniform(0, 7200)
    while at < end:
        length = rng.uniform(600, 3600)
        sessions.append((at, at + length))
        at += length + rng.uniform(1800, 6 * 3600)
    chat: dict[str, Any] = {
        "sessions": sessions,
        "presence": True,
        "every_s": 300.0,
        "busy_s": 60.0,
    }
    sim.add(ModelUser("chat-app", "example/chat", gib=18.0, **chat))
    batch: dict[str, Any] = {
        "every_s": rng.uniform(900, 3600),
        "busy_s": rng.uniform(300, 1800),
        "gib": 6.0,
    }
    sim.add(ModelUser("translator", "example/translate", **batch))
    embed: dict[str, Any] = {"every_s": rng.uniform(600, 3600), "busy_s": 30.0, "gib": 4.0}
    sim.add(ModelUser("embedder", "example/embed-small", **embed))
    if rng.random() < 0.3:
        pinned: dict[str, Any] = {"pinned": True, "device": 3, "every_s": 1800.0, "gib": 5.0}
        sim.add(ModelUser("doc-assistant", "example/doc-reader", **pinned))
    if faults:
        for _ in range(int(days * 10)):
            sim.at(rng.uniform(600, end), _trouble(sim, lanes))
    sim.run_to(end)
    return sim


def _trouble(sim: Sim, lanes: list[Job]) -> Callable[[], None]:
    rng = sim.rng

    def happen() -> None:
        world = sim.world
        roll = rng.choice(
            (
                "probe",
                "zero",
                "stray",
                "restart",
                "wall",
                "sleep",
                "reserve",
                "override",
                "dies",
                "grant",
                "memory",
                "unreadable",
                "by_hand",
                "load_failed",
            )
        )
        sim.note(f"trouble: {roll}")
        heal = rng.uniform(30, 900)
        if roll == "probe":
            world.probe_ok = False
            sim.after(heal, lambda: setattr(world, "probe_ok", True))
        elif roll in ("zero", "unreadable"):
            broken = world.zero_cards if roll == "zero" else world.unreadable
            d = rng.randrange(4)
            broken.add(d)
            sim.after(heal, lambda: broken.discard(d))
        elif roll == "stray":
            d = rng.randrange(4)
            if rng.random() < 0.5:
                world.stray[d] = 6.0
                sim.after(heal, lambda: world.stray.pop(d, None))
            else:
                pid = sim.spawn("outside-program", (d,), 6.0)
                sim.after(heal, lambda: sim.kill(pid))
        elif roll == "restart":
            sim.restart(rng.choice([0.0, 5.0, 120.0]))
        elif roll == "wall":
            sim.jump_wall(rng.choice([-7200.0, -600.0, 600.0, 10800.0]))
        elif roll == "sleep":
            sim.sleep(rng.uniform(300, 10800))
        elif roll == "reserve":
            sim.call(
                "add_override",
                OWNER,
                "reserve_devices",
                devices=(rng.randrange(4),),
                tenant=rng.choice(["owner", None, "video-pipeline"]),
                preempt=rng.random() < 0.5,
                until_wall=sim.wall() + rng.uniform(600, 5400),
            )
        elif roll == "override":
            kind = rng.choice(["outrank_all", "pause_tenant"])
            target = {"tenant": rng.choice(["video-pipeline", "translator", "bench-judge"])}
            got = sim.call("add_override", OWNER, kind, target=target)
            if isinstance(got, Override):
                sim.after(heal * 4, lambda: sim.call("clear_override", OWNER, got.id))
        elif roll == "dies":
            lane = rng.choice(lanes)
            if lane.running:
                lane.die()
                sim.after(1800.0, lambda: _revive(lane))
        elif roll == "grant":
            sim.fail_grants += 1
        elif roll in ("by_hand", "load_failed"):
            standing = sorted(x.id for x in sim.broker.leases.values() if x.standing)
            if standing and roll == "by_hand":
                force = rng.random() < 0.3
                sim.call("preempt_by_hand", OWNER, rng.choice(standing), force_uncuttable=force)
            elif standing:
                sim.call("load_failed", rng.choice(standing))
        elif roll == "memory":
            world.other_commit = world.commit_free_base - rng.choice([5.0, 12.0, 20.0, 40.0])
            sim.after(heal, lambda: setattr(world, "other_commit", 0.0))
        sim.stir()

    return happen


def _revive(job: Job) -> None:
    job.state, job.lease_id, job.request_id = "new", None, None
    job.progress, job.checkpoints = 0.0, 0
    job.wake_in(0.0)


# -- traces ------------------------------------------------------------------------------

OPS = ("acquire", "release", "vacate", "load", "unload")

_LOG_EVENTS = {
    "gpu lease acquired": "acquire",
    "gpu lease released": "release",
    "gpu lease released by the system: idle past its ttl": "release",
    "gpu lease vacate requested": "vacate",
}
_CONSOLE = re.compile(
    r"(?P<at>\d{4}-\d\d-\d\dT[\d:.]+Z) \[\w+\s*\] "
    r"(?P<event>gpu lease (?:acquired|released by the system: idle past its ttl|released"
    r"|vacate requested))\s+(?:\[[\w.]+\]\s*)?(?P<rest>.*)$"
)
_FIELD = re.compile(
    r"(?<![\w'\"])(?P<key>lease_id|devices|holder|priority|requester_priority)="
    r"(?P<value>\[[^\]]*\]|'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"|\S+)"
)


def _log_record(line: str) -> dict[str, Any] | None:
    """The fields of one of the three lease lines, in the JSON or the console format."""
    brace = line.find("{")
    if brace >= 0:
        try:
            data = json.loads(line[brace:])
        except ValueError:
            data = None
        if isinstance(data, dict) and data.get("event") in _LOG_EVENTS:
            return data
    found = _CONSOLE.search(line)
    if found is None:
        return None
    record: dict[str, Any] = {"event": found["event"], "timestamp": found["at"]}
    for match in _FIELD.finditer(found["rest"]):
        text = match["value"]
        try:
            value = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            value = text
        record.setdefault(match["key"], value)
    return record


def reduce_log(lines: Iterable[str], *, keep_names: bool = False) -> list[dict[str, Any]]:
    """Lease lines of the server's log as a trace: tenant, cards, times and class only.

    Reasons, model ids, lease ids and addresses are dropped. Tenants become ``t1``, ``t2`` ... in
    the order of appearance unless ``keep_names``. Every other line is skipped.
    """
    rows: list[dict[str, Any]] = []
    names: dict[str, str] = {}
    classes: dict[str, int] = {}
    zero: float | None = None
    for line in lines:
        record = _log_record(line)
        if record is None:
            continue
        try:
            stamp = str(record["timestamp"]).replace("Z", "+00:00")
            at = datetime.fromisoformat(stamp).astimezone(UTC).timestamp()
            cards = sorted(int(d) for d in record["devices"])
            holder = str(record["holder"])
        except (KeyError, TypeError, ValueError):
            continue
        zero = at if zero is None else zero
        op = _LOG_EVENTS[record["event"]]
        lease = str(record.get("lease_id"))
        level = record.get("requester_priority" if op == "vacate" else "priority")
        if op == "acquire" and level in (1, 2, 3):
            classes[lease] = level
        level = level if level in (1, 2, 3) else classes.get(lease, 3)
        if holder not in names:
            names[holder] = holder if keep_names else f"t{len(names) + 1}"
        rows.append(
            {
                "t": round(at - zero, 3),
                "op": op,
                "tenant": names[holder],
                "cards": cards,
                "class": level,
            }
        )
    return rows


def read_trace(lines: Iterable[str]) -> list[dict[str, Any]]:
    """Check and sort the lines of a trace. ``ValueError`` names a wrong line."""
    rows = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if "$comment" in row and "op" not in row:
                continue
            if row["op"] not in OPS:
                raise ValueError(f"unknown op {row['op']!r}")
            clean = {
                "t": float(row["t"]),
                "op": row["op"],
                "tenant": str(row["tenant"]),
                "cards": [int(d) for d in row.get("cards", [])],
                "class": int(row.get("class", 3)),
            }
            if clean["class"] not in (1, 2, 3) or not clean["cards"]:
                raise ValueError("class must be 1, 2 or 3 and cards not empty")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"line {number}: {error}") from error
        rows.append(clean)
    return sorted(rows, key=lambda r: r["t"])


def _holds(rows: list[dict[str, Any]], start: str, stop: str) -> list[tuple[dict[str, Any], float]]:
    """Pairs of ``start`` rows and the seconds until the matching ``stop`` row."""
    open_rows: dict[tuple[str, tuple[int, ...]], list[int]] = {}
    out: list[tuple[dict[str, Any], float]] = []
    last = max((r["t"] for r in rows), default=0.0)
    for row in rows:
        key = (row["tenant"], tuple(row["cards"]))
        if row["op"] == start:
            open_rows.setdefault(key, []).append(len(out))
            out.append((row, max(60.0, last - row["t"])))
        elif row["op"] == stop and open_rows.get(key):
            index = open_rows[key].pop(0)
            out[index] = (out[index][0], max(1.0, row["t"] - out[index][0]["t"]))
    return out


def replay(
    rows: list[dict[str, Any]],
    *,
    mode: Literal["broker", "vt1"] = "broker",
    exact: bool = False,
    cards: Sequence[Card] | None = None,
    start: str = "00:00",
    check: bool = True,
    drain_s: float = 86400.0,
) -> Sim:
    """Run a trace's demand. Each acquire wants cards and, once it has them, works as long as it
    held them in the trace.

    ``mode="broker"``: every client queues and takes notices. ``mode="vt1"``: the same demand from
    old clients, which ask again every 30 s and are never cut. ``exact``: the cards of the trace,
    else as many of the same kind. ``vacate`` rows are history and are not replayed.
    """
    best: dict[str, int] = {}
    for row in rows:
        best[row["tenant"]] = min(row["class"], best.get(row["tenant"], 3))
    tenants = {
        name: {"name": name, "default_priority": 3, "priority_ceiling": level}
        for name, level in best.items()
    }
    machine = list(cards or default_cards())
    kinds = {c.index: c.class_key for c in machine}
    sim = Sim(
        policy_document(tenants=tenants, windows=(), keys=()),
        cards=machine,
        start=start,
        check=check,
    )
    jobs: list[Job] = []
    for row, seconds in _holds(rows, "acquire", "release"):
        wanted = [d for d in row["cards"] if d in kinds] or [machine[0].index]
        claims = None
        if not exact:
            per_kind: dict[str, int] = {}
            for d in wanted:
                per_kind[kinds[d]] = per_kind.get(kinds[d], 0) + 1
            claims = tuple(
                Claim(f"c{n}", count=count, class_key=kind)
                for n, (kind, count) in enumerate(sorted(per_kind.items()))
            )
        job = Job(
            row["tenant"],
            devices=wanted if exact else None,
            claims=claims,
            priority=row["class"],
            work_s=seconds,
            item_s=300.0,
            vt2=mode == "broker",
            gib=8.0,
            expected=mode == "broker",
            ttl_s=240.0,
            poll_s=60.0,
            retry_s=60.0,
        )
        jobs.append(job)
        sim.add(job, row["t"])
    for number, (row, seconds) in enumerate(_holds(rows, "load", "unload")):
        sim.at(row["t"], _load_row(sim, f"trace-model-{number}", row, seconds))
    end = max((r["t"] for r in rows), default=0.0)
    sim.run_to(end)
    while any(j.state not in ("done", "new") or j.finished == 0 for j in jobs):
        if sim.t >= end + drain_s:
            break
        sim.run(600.0)
    sim.metrics.unserved = sum(not j.grants for j in jobs)
    return sim


def _load_row(sim: Sim, name: str, row: Mapping[str, Any], seconds: float) -> Callable[[], None]:
    def load() -> None:
        card = sim.free_card(row["tenant"], 8.0, row["cards"][0])
        if card is None:
            card = sim.free_card(row["tenant"], 8.0)
        if card is None:
            sim.note(f"no room for {name}")
            sim.metrics.no_room += 1
            return
        sim.load_model(name, (card,), row["tenant"], row["class"], gib=8.0)
        sim.after(seconds, unload)

    def unload() -> None:
        sim.catalogue.pop(name, None)  # unloaded for good: nothing restores it
        sim.remove_model(name)

    return load


def compare(rows: list[dict[str, Any]], **more: Any) -> dict[str, dict[str, Any]]:
    """The same demand through the broker and through ``vt.1``."""
    return {
        "broker": replay(rows, mode="broker", **more).metrics.to_dict(),
        "vt1": replay(rows, mode="vt1", **more).metrics.to_dict(),
    }


def synthetic_day(seed: int = 1) -> list[dict[str, Any]]:
    """A busy made-up day: night lanes, translator slots, chats, video and image work."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []

    def job(t: float, tenant: str, cards: list[int], level: int, seconds: float) -> None:
        base = {"tenant": tenant, "cards": cards, "class": level}
        rows.append({"t": round(t), "op": "acquire", **base})
        rows.append({"t": round(t + seconds), "op": "release", **base})

    for card, until in ((0, 72_000), (1, 21_600), (2, 72_000), (3, 72_000)):
        t = rng.uniform(0, 1800)
        while t < until:
            length = rng.uniform(2400, 7200)
            job(t, "lane-a" if card < 2 else "lane-b", [card], 3, length)
            t += length + rng.uniform(60, 600)
    for slot in range(10):
        job(2700 + slot * 3600, "translator", [2], 3, rng.uniform(1200, 2100))
    for _ in range(8):
        cards = rng.choice([[0], [1], [0, 1], [2, 3]])
        job(rng.uniform(32_400, 75_600), "video", cards, 2, rng.uniform(1200, 4800))
    for _ in range(12):
        job(rng.uniform(32_400, 82_800), "voice", [rng.randrange(4)], 1, rng.uniform(120, 900))
    for _ in range(5):
        job(rng.uniform(36_000, 79_200), "images", [rng.randrange(4)], 2, rng.uniform(600, 1800))
    for start in (30_600, 45_000, 68_400):
        base = {"tenant": "chat", "cards": [1], "class": 1}
        rows.append({"t": start, "op": "load", **base})
        rows.append({"t": start + 5400, "op": "unload", **base})
    return sorted(rows, key=lambda r: (r["t"], r["op"], r["tenant"]))


def dump_trace(rows: Iterable[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(dict(row)) + "\n" for row in rows)


# -- named runs for the command line -----------------------------------------------------


def _night() -> Sim:
    """One day from 23:00: bench lanes, the night window, translator slots and some video work."""
    sim = Sim(start="23:00")
    slow: dict[str, Any] = {"poll_s": 60.0, "ttl_s": 300.0}
    for name in ("bench", "bench", "bench-judge", "bench-judge"):
        sim.add(Job(name, work_s=3000, repeat=True, gap_s=120, **slow))
    for hour in range(0, 10):
        slot = Job("translator", class_key=SMALL, work_s=1500, **slow)
        sim.add(slot, sim.clock_t(f"{hour:02d}:45", 1))
    sim.add(Job("video-pipeline", cards=2, work_s=5400, **slow), sim.clock_t("10:00", 1))
    sim.run(86400.0)
    return sim


def _chat() -> Sim:
    """A chat session that keeps its model while batch work waits, then times out."""
    sim = Sim(start="12:00")
    sim.add(ModelUser("chat-app", "example/chat", device=0, sessions=[(0, 1200)], presence=True))
    for card in (1, 2, 3):
        sim.add(Job("video-pipeline", devices=(card,), work_s=7200), 10)
    sim.add(Job("translator", devices=(0,), work_s=600), 60)
    sim.run(2 * 3600.0)
    return sim


def _lend() -> Sim:
    """The owner borrows the two small cards for an hour and gives them back."""
    sim = Sim(start="14:00")
    lanes = [sim.add(Job("bench", devices=(d,), work_s=1800, repeat=True)) for d in range(4)]
    script = sim.add(LendScript(lanes[2:]))
    sim.at(1800.0, lambda: script.free((2, 3), 3600.0))
    sim.at(5400.0, script.unfree)
    sim.run(3 * 3600.0)
    return sim


SCENARIOS: dict[str, Callable[[], Sim]] = {"night": _night, "chat": _chat, "lend": _lend}
