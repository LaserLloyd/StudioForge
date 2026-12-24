# SPDX-License-Identifier: MIT-0
"""Random calls, readings, crashes and restarts against the safety rules of the broker.

:class:`Checker` is written from docs/BROKER.md alone. It uses nothing of the scheduler: it judges
every effect by the last reading the broker was given and by what it wrote down itself. After the
storm everybody behaves, and the queue has to empty itself: that is the liveness half.

Old clients that are refused get a stand-in (section 18) and ask again later; the server's lease
book, which is played here, takes the cards then. Now and then the broker is switched off and on.
"""

from __future__ import annotations

import itertools
import json
import random
import re
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any

import pytest

from studioforge.broker.core import Broker, stand_in_key
from studioforge.broker.model import (
    BrokerRefusal,
    Caller,
    Card,
    Claim,
    Decision,
    DrainResident,
    EndLease,
    GrantLease,
    Lease,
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
from tests.unit.broker.test_core_rig import ADMIN, NOON, OWNER, Rig, as_tenant
from tests.unit.broker.test_core_rig import TENANTS as RIG_TENANTS

CODES = {
    "held",
    "guarded",
    "occupied",
    "reserved",
    "set_aside",
    "host_memory",
    "probe_unhealthy",
    "settling",
    "tenant_paused",
    "tenant_not_released",
    "resident_busy",
    "resident_not_idle",
    "resident_protected",
    "resident_pinned",
    "memory_not_free",
    "ahead_in_queue",
    "preempt_limit",
    "no_fit",
    "reacquire_hold",
    "dormant",
}
TENANTS = ["chat-app", "voice-server", "video-pipeline", "image-frontend", "translator", "bench"]
#: One whose programs need much host memory, and one that is never better than background work.
TENANTS += ["loader", "batch"]
#: Window work is what most of the special rules are about.
ASKERS = [*TENANTS, "bench", "bench", "video-pipeline"]
SETTINGS = {
    "aged_after_s": 300,
    "reserved_after_s": 700,
    "term_class2_s": 400,
    "term_class3_s": 600,
    "min_runtime_s": 40,
    "guard_max_s": 200,
    "guard_class3_max_s": 100,
    "cut_yield_s": 120,
    "reacquire_hold_s": 40,
    "request_keepalive_s": 1500,
    "settling_s": 40,
}
MIN_RUNTIME_S = {"bench": 70}
DELIVERY_S = 20.0
CUT_YIELD_S = 120.0
TAIL_S = 900.0
WINDOW = {"from": "12:00", "to": "12:40", "tenants": ["bench"], "turn_s": 300, "tail_s": TAIL_S}
ROWS = [
    {**row, "min_runtime_s": 70, "reacquire_hold_s": 60} if row["name"] == "bench" else row
    for row in RIG_TENANTS
]
ROWS += [
    {"name": "loader", "default_priority": 1, "priority_ceiling": 1, "host_memory_gib": 30},
    {"name": "batch", "default_priority": 3, "priority_ceiling": 3},
]
CEILING = {row["name"]: row.get("priority_ceiling", 3) for row in ROWS}


def family(lease: Lease) -> str:
    """Of the holder's name (docs/TENANTS.md)."""
    return re.split(r"[-:]", (lease.spec.holder or lease.tenant).lower())[0]


@dataclass(eq=False)
class OldClient:
    """A ``vt.1`` program that was refused and will ask again."""

    caller: Caller
    spec: Spec
    keep_s: float


class Checker:
    """What must hold after every single call."""

    def __init__(self, world: World) -> None:
        self.world = world
        self.reading: Reading | None = None
        self.reading_no = 0
        #: Card -> number of the reading in hand when its last user was told to go.
        self.left: dict[int, int] = {}
        #: Notice id -> (cards, broker time from which its grace runs).
        self.notices: dict[str, tuple[frozenset[int], float]] = {}
        self.drains: dict[str, float] = {}
        #: Number of the reading in hand when a lease last ended.
        self.memory_left = -1
        #: Lease id -> end of its guard. A ledger of our own: only the holder may end one early.
        #: With whether it holds against class 1 too.
        self.guards: dict[str, tuple[float, bool]] = {}
        #: Notice id -> when its holder was shown it.
        self.shown: dict[str, float] = {}
        #: Lease id -> (notice id, seq, cards, deadline) as last seen.
        self.said: dict[str, tuple[str, int, frozenset[int], float]] = {}
        #: Lease granted in the window -> until when it counts as class 2 at the latest.
        self.tails: dict[str, float] = {}
        #: Card -> (key, holder family, until) after a plain release of an old client.
        self.kept: dict[int, tuple[str, str, float]] = {}
        self.dormant: set[str] = set()
        #: Successor -> (request its predecessor was cut for, until when it stays behind).
        self.yields: dict[str, tuple[str, float]] = {}
        #: Before the call: lease id -> what its notice said.
        self.before: dict[str, dict[str, Any]] = {}
        self.by_owner: set[str] = set()
        #: Request -> number of the reading in hand when something last went for its memory.
        self.memory_moved: dict[str, int] = {}
        self.counts = {"grants": 0, "cuts": 0, "drained": 0, "notices": 0, "memory": 0}
        self.counts |= {"places": 0, "booked": 0, "switched": 0, "memory_moves": 0}

    @property
    def broker(self) -> Broker:
        return self.world.broker

    def saw(self, reading: Reading) -> None:
        self.reading = reading
        self.reading_no += 1

    def restarted(self) -> None:
        now = self.world.now
        self.notices = {i: (cards, now) for i, (cards, _) in self.notices.items()}
        self.shown.clear()
        self.drains.clear()
        self.memory_moved.clear()
        self.reading = None

    # -- after every call ------------------------------------------------------------------

    def check(self, effects: list[Any], audit: list[Any], decisions: list[Decision]) -> None:
        now = self.world.now
        cut = {a.target: a.new for a in audit if a.action == "broker.preempted"}
        cut = {target: new for target, new in cut.items() if new["forced"]}
        for effect in effects:
            if isinstance(effect, GrantLease):
                self.grant(effect)
            elif isinstance(effect, EndLease):
                if f"leases/{effect.lease_id}" in cut:
                    self.cut(effect, cut[f"leases/{effect.lease_id}"], now)
                self.leave(effect.devices)
                self.memory_left = self.reading_no
                self.keep(effect, now)
            elif isinstance(effect, DrainResident):
                self.drains[effect.resident_id] = now
            elif isinstance(effect, UndrainResident):
                self.drains.pop(effect.resident_id, None)
            elif isinstance(effect, UnloadResident):
                self.unload(effect, audit, now)
                self.leave(effect.devices)
        self.leases(now)
        self.requests()
        for decision in decisions:
            self.counts["places"] += (decision.kind, decision.rule) == ("queue", "stand_in")
            self.within_its_ceiling(decision)
        self.one_thing_at_a_time(decisions)
        self.remember(now)

    def within_its_ceiling(self, decision: Decision) -> None:
        """A model gives way for a strictly better class, and nobody is better than its ceiling."""
        if decision.kind in ("drain", "unload") and decision.rule != "reservation":
            for row in decision.displaced:
                mine = row["tenant"] != "bench" or decision.tenant == "bench"
                assert mine, f"a benchmark's model went without consent: {decision}"
        if decision.kind not in ("drain", "unload") or decision.rule != "higher_priority":
            return
        request = self.broker.requests.get(decision.request_id or "")
        if request is None or self.outranks(request.tenant):
            return  # a caller that does not queue, or the owner's own decision
        by = decision.detail["by_priority"]
        assert by >= CEILING.get(request.tenant, 3), f"{request.tenant} moved a model as {by}"
        for row in decision.displaced:
            assert by < row["priority"], f"class {row['priority']} moved by class {by}"

    def one_thing_at_a_time(self, decisions: list[Decision]) -> None:
        """Section 19: for host memory one thing goes, and memory is measured before the next.

        What has to leave the request's own cards anyway is not counted.
        """
        waiting = {r.id: r for r in self.broker.requests.values() if r.waiting}
        moved: set[str] = set()
        for decision in decisions:
            if decision.kind not in ("drain", "unload", "notice"):
                continue
            if decision.kind == "unload" and decision.detail["forced"]:
                continue  # the end of a drain that was counted when it began
            request = waiting.get(decision.request_id or "")
            if request is None or "host_memory" not in {b["code"] for b in request.blocked_by}:
                continue
            planned = {d for cards in (request.plan or {}).values() for d in cards}
            if planned & {d for row in decision.displaced for d in row["devices"]}:
                continue
            assert request.priority <= 2, "background work moved somebody for memory"
            assert request.id not in moved, "two things at once for one request"
            last = self.memory_moved.get(request.id, -1)
            assert last < self.reading_no, "a second one before memory was measured again"
            if decision.kind != "unload":
                assert request.priority == 1, "class 2 moved somebody busy"
                for row in decision.displaced:
                    worse = row["priority"] > request.priority
                    assert worse or self.outranks(request.tenant), "moved for no better class"
            moved.add(request.id)
            self.memory_moved[request.id] = self.reading_no
            self.counts["memory_moves"] += 1

    def book(self, lease: Lease, own: set[str], klass: int) -> None:
        """The lease book is about to take cards for an old client that came back.

        ``own``: its stand-ins. ``klass``: the class it asks as.
        """
        self.counts["booked"] += 1
        healthy = self.broker.ready()[1] in (None, "settling")
        wall = self.world.wall0 + self.world.t
        for d in lease.devices:
            actor, kept_for, until = self.kept.pop(d, ("", "", 0.0))
            if not healthy:
                continue  # without a reading nothing is barred: the server does as ever
            if self.world.now < until and klass > 1 and not self.outranks(lease.tenant):
                same = (lease.actor, family(lease)) == (actor, kept_for)
                assert same, f"card {d} is kept for {kept_for}"
            for o in self.broker.overrides.values():
                if o.kind == "reserve_devices" and o.active(wall) and d in o.devices:
                    assert o.tenant == lease.tenant, f"card {d} is reserved"
                if o.kind == "pause_tenant" and lease.tenant in o.target_tenants and o.active(wall):
                    assert o.devices and d not in o.devices, f"{lease.tenant} is paused on {d}"
            mine = 0 if self.outranks(lease.tenant) else klass
            for other in self.broker.requests.values():
                held = other.stand_in is not None and other.waiting and other.ready
                if held and other.id not in own and d in other.set_aside:
                    theirs = 0 if self.outranks(other.tenant) else other.priority
                    assert mine < theirs, f"card {d} is held for a class {theirs} caller"

    def leave(self, devices: tuple[int, ...]) -> None:
        for d in devices:
            self.left[d] = self.reading_no

    def keep(self, effect: EndLease, now: float) -> None:
        lease = self.broker.leases[effect.lease_id]
        notice = self.before.get(lease.id, {}).get("notice")
        if effect.reason == "released" and not lease.spec.vt2 and notice is None:
            hold_s = 60 if lease.tenant == "bench" else 40
            for d in effect.devices:
                self.kept[d] = (lease.actor, family(lease), now + hold_s)

    def grant(self, effect: GrantLease) -> None:
        self.counts["grants"] += 1
        reading = self.reading
        assert reading is not None and reading.probe_ok, "a grant without a reading"
        assert all(c.total_gib > 0 for c in reading.cards), "a grant on a broken reading"
        cards = {c.index: c for c in reading.cards}
        lease = self.broker.leases[effect.lease_id]
        self.all_required(lease, cards)
        for d in effect.devices:
            self.free_card(lease, d, cards)
        assert lease.request_id not in self.dormant, "a sleeping ticket was granted"
        asked = self.broker.requests.get(lease.request_id or "")
        assert asked is None or asked.stand_in is None, "a stand-in became a lease"
        if lease.priority == 3 and lease.tenant == "bench" and self.world.window_open:
            ends_in = 40 * 60 - (self.world.wall0 + self.world.t - NOON)
            self.tails[lease.id] = self.world.t + ends_in + TAIL_S
        for other in self.broker.requests.values():
            held = other.stand_in is not None and other.waiting and other.ready
            if held and set(other.set_aside) & set(effect.devices):
                theirs, mine = self.classes(other, lease)
                assert mine < theirs, f"class {mine} got cards held for a class {theirs} caller"

    def all_required(self, lease: Lease, cards: dict[int, Card]) -> None:
        for claim in lease.spec.claims:
            got = lease.placement.get(claim.name)
            if got is None:
                assert claim.optional, f"required claim {claim.name} is missing"
                continue
            if claim.devices is not None:
                assert set(got) == set(claim.devices), "other cards than the ones named"
                continue
            assert len(got) == claim.count
            assert len({cards[d].class_key for d in got}) == 1, "cards of two classes"
            assert claim.class_key in (None, cards[got[0]].class_key)
            assert not set(got) & set(claim.avoid)
        everything = [d for got in lease.placement.values() for d in got]
        assert len(everything) == len(set(everything)), "one card for two claims"

    def free_card(self, lease: Lease, d: int, cards: dict[int, Card]) -> None:
        reading = self.reading
        assert reading is not None
        assert cards[d].free_gib is not None, f"card {d} cannot be read"
        # An old client gets a card nobody leases, whatever is on it, unless the owner says no.
        old_ways = not lease.spec.vt2 and not self.world.refuse_occupied
        assert old_ways or self.left.get(d, -1) < self.reading_no, (
            f"card {d} was not measured since"
        )
        for r in reading.residents:
            counts_as = min(lease.priority, 2) if self.in_window(lease.tenant) else lease.priority
            named = r.id in lease.spec.model_ids and r.priority >= counts_as
            assert d not in r.devices or named or self.outranks(lease.tenant), f"a model is on {d}"
        own = set(lease.spec.pids)
        for p in () if old_ways else reading.processes or ():
            if p.device == d and p.kind == "other" and p.gib >= 0.5:
                assert p.pid in own, f"a stranger is on card {d}"
        wall = self.world.wall0 + self.world.t
        for o in self.broker.overrides.values():
            if o.kind == "reserve_devices" and o.active(wall) and d in o.devices:
                assert o.tenant == lease.tenant, f"card {d} is reserved"
            if o.kind == "pause_tenant" and lease.tenant in o.target_tenants and o.active(wall):
                assert o.devices and d not in o.devices, f"{lease.tenant} is paused on card {d}"
        actor, kept_for, until = self.kept.pop(d, ("", "", 0.0))
        if self.world.now < until and lease.priority > 1 and not self.outranks(lease.tenant):
            same = (lease.actor, family(lease)) == (actor, kept_for)
            assert same, f"card {d} is kept for {kept_for}"

    def cut(self, effect: EndLease, said: dict[str, Any], now: float) -> None:
        """A forced end: with notice, grace over, no guard, and by somebody entitled to it."""
        self.counts["cuts"] += 1
        was = self.before[effect.lease_id]
        notice = was["notice"]
        assert notice is not None and was["forced"], "cut without a forced notice"
        cards, since = self.notices[notice]
        lease = self.broker.leases[effect.lease_id]
        grace = self.grace(lease)
        by_letter = not lease.spec.accepts_preemption and lease.spec.vacate_url
        earliest = since + grace + (0 if by_letter else DELIVERY_S)
        if notice in self.shown:
            earliest = min(earliest, self.shown[notice] + grace)
        assert cards and now >= earliest - 1e-6, "cut inside its grace"
        # A notice may pass to another request in the very round of its deadline; the audit line
        # says for whom the lease was cut in the end.
        reason = said["reason_code"]
        if reason == "manual":
            assert lease.preempt_mode != "ask" or lease.id in self.by_owner
            return
        assert lease.preempt_mode != "ask", "cut although its client never opted in"
        if lease.tenant == "bench":
            assert lease.spec.accepts_preemption, "a benchmark was cut"
        if reason == "reservation" or (reason == "owner_override" and not said["for_request"]):
            return
        if reason == "host_memory":
            assert lease.priority > 1
            if said["for_request"] is not None:
                asker, holder = self.classes(self.broker.requests[said["for_request"]], lease)
                assert asker <= 1 < holder, f"class {asker} moved class {holder} for memory"
            return
        request = self.broker.requests[said["for_request"]]
        asker, holder = self.classes(request, lease)
        assert asker < holder, f"class {holder} was cut by class {asker}"
        if asker >= 2:
            least = MIN_RUNTIME_S.get(lease.tenant, 40)
            assert now - lease.created_at >= least, "cut before it ran"
        successor = self.broker.requests.get(lease.successor_request or "")
        if successor and successor.waiting and request.waiting:
            order = [r.id for r in self.broker.queue()]
            ahead = order.index(request.id) < order.index(successor.id)
            assert ahead, "cut in vain: its successor is first in line for the card"
            self.yields[successor.id] = (request.id, now + CUT_YIELD_S)

    def grace(self, lease: Lease) -> float:
        if lease.spec.accepts_preemption or not lease.spec.vacate_url:
            return min(max(lease.spec.grace_s or 45.0, 5.0), 180.0)
        return 180.0

    def outranks(self, tenant: str) -> bool:
        return any(
            o.kind == "outrank_all" and o.target.get("tenant") == tenant
            for o in self.broker.overrides.values()
        )

    def in_window(self, tenant: str, lease_id: str | None = None) -> bool:
        """Window work, or a lease granted in the window that still has its tail."""
        in_tail = self.world.t < self.tails.get(lease_id or "", 0.0)
        return tenant == "bench" and (self.world.window_open or in_tail)

    def classes(self, request: Request, lease: Lease) -> tuple[int, int]:
        """Docs/BROKER.md sections 2 and 3: window work counts as 2, but not among its own."""

        def counts(tenant: str, priority: int, other: str, lease_id: str | None) -> int:
            if self.outranks(tenant):
                return 0
            inside = self.in_window(tenant, lease_id) and other != "bench"
            return 2 if priority == 3 and inside else priority

        return (
            counts(request.tenant, request.priority, lease.tenant, None),
            counts(lease.tenant, lease.priority, request.tenant, lease.id),
        )

    def unload(self, effect: UnloadResident, audit: list[Any], now: float) -> None:
        assert self.reading is not None
        model = next(r for r in self.reading.residents if r.id == effect.resident_id)
        reserved = effect.reason == "reservation"
        if effect.reason == "force":
            assert self.world.forcing, "nobody forced it"
            assert not effect.forced and not model.busy, "force touched a busy model"
            assert self.broker.present(model.tenant or "") is not True, "a person is there"
            return
        assert reserved or not model.pinned, "a pinned model was unloaded"
        if effect.forced:
            self.counts["drained"] += 1
            assert now - self.drains[model.id] >= 45 - 1e-6, "unloaded inside its grace"
        else:
            assert not model.busy, "a busy model was unloaded without notice"
        self.drains.pop(model.id, None)
        if reserved:
            return
        timed_out = (
            not model.busy and now - model.last_used_at >= {1: 1800, 2: 120, 3: 30}[model.priority]
        )
        if effect.reason == "host_memory":
            assert model.priority > 1 or timed_out
        elif not timed_out:
            target = f"devices/{model.devices[0]}"
            (note,) = [a for a in audit if a.action.endswith("unload") and a.target == target]
            asker = note.new["for_request"]
            assert note.new["by_priority"] < model.priority or self.owner_wants(asker)

    def owner_wants(self, request_id: str) -> bool:
        """A caller that does not queue leaves no ticket to look up."""
        item = self.broker.requests.get(request_id) or self.broker.leases.get(request_id)
        return any(
            o.kind == "outrank_all" and (item is None or o.target.get("tenant") == item.tenant)
            for o in self.broker.overrides.values()
        )

    def leases(self, now: float) -> None:
        holder: dict[int, str] = {}
        for lease in self.broker.leases.values():
            assert (lease.phase == "preempting") == (lease.preemption is not None)
            if not lease.standing:
                continue
            for d in lease.devices:
                assert d not in holder, f"card {d} has two holders: {holder[d]} and {lease.id}"
                holder[d] = lease.id
            notice = lease.preemption
            self.told_well(lease)
            if notice is None:
                continue
            assert set(notice.devices) <= set(lease.devices)
            if notice.for_request is not None:
                assert self.broker.requests[notice.for_request].waiting, "a notice for nobody"
            known = self.notices.get(notice.id)
            if known is None:
                self.counts["notices"] += 1
                self.notices[notice.id] = (frozenset(notice.devices), now)
                asker = self.broker.requests.get(notice.for_request or "")
                best = self.classes(asker, lease)[0] if asker is not None else 9
                until, strong = self.guards.get(lease.id, (0.0, True))
                passes = best == 0 or (best == 1 and not strong)
                owners = notice.reason_code in ("manual", "reservation", "owner_override")
                guarded = now < until and not passes
                assert owners or not guarded, "a notice inside a guard"
                if notice.forced and asker is not None:
                    by, holds = self.classes(asker, lease)
                    assert by < holds, f"class {holds} got a forced notice from class {by}"
                if notice.resource == "host_memory":
                    self.counts["memory"] += 1
                    # After a restart the same notice has a new id; nobody new was chosen.
                    told_before = self.before.get(lease.id, {}).get("memory", False)
                    fresh = self.memory_left < self.reading_no
                    assert told_before or fresh, "condemned on an old reading"
                    told = [x.preemption for x in self.broker.leases.values() if x.preemption]
                    assert sum(n.resource == "host_memory" for n in told) == 1, "two at a time"
            else:
                assert set(notice.devices) <= known[0], "more cards under an old deadline"

    def told_well(self, lease: Lease) -> None:
        """A client that looks at ``id`` and ``seq`` misses nothing that gets worse."""
        notice = lease.preemption
        if notice is None:
            return
        now_said = (notice.id, notice.seq, frozenset(notice.devices), notice.deadline_at)
        id, seq, cards, deadline = self.said.get(lease.id, ("", 0, frozenset(), 0.0))
        self.said[lease.id] = now_said
        if notice.id != id:
            assert notice.seq > seq, "a new notice with an old number"
            return
        assert notice.deadline_at <= deadline + 1e-6, "later than announced"
        worse = cards != now_said[2] or notice.deadline_at < deadline - 1e-6
        assert (notice.seq > seq) == worse, "a change without a new number, or the reverse"

    def requests(self) -> None:
        for request in self.broker.requests.values():
            if request.stand_in is not None and request.phase == "granted":
                lease = self.broker.leases.get(request.lease_id or "")
                assert lease is None or lease.foreign, "a stand-in became a lease of the broker"
            if request.waiting:
                if request.stand_in is not None or request.spec.vt2:
                    ceiling = CEILING.get(request.tenant, 3)
                    assert request.priority >= ceiling, f"{request.tenant} is above its ceiling"
                assert request.lease_id is None and request.blocked_by, "waits without a reason"
                assert {b["code"] for b in request.blocked_by} <= CODES
            elif request.phase == "granted":
                assert request.lease_id in self.broker.leases

    def remember(self, now: float) -> None:
        for lease in self.broker.leases.values():
            known = self.guards.get(lease.id, (0.0, True))[0]
            if lease.standing and lease.guard_until is not None and lease.guard_until != known:
                strong = lease.priority == 2 or self.in_window(lease.tenant, lease.id)
                assert lease.guard_until - now <= (200 if strong else 100) + 1e-6
                self.guards[lease.id] = (lease.guard_until, strong)
        self.dormant = {r.id for r in self.broker.requests.values() if r.waiting and r.dormant}
        if self.reading is not None and any(r.waiting for r in self.broker.requests.values()):
            self.order(now)
        self.before = {
            x.id: {
                "notice": x.preemption.id if x.preemption else None,
                "forced": bool(x.preemption and x.preemption.forced),
                "memory": bool(x.preemption and x.preemption.resource == "host_memory"),
            }
            for x in self.broker.leases.values()
            if x.standing
        }

    def order(self, now: float) -> None:
        """A successor stays behind the request it was cut for while that one waits."""
        place = {r.id: n for n, r in enumerate(self.broker.queue())}
        for successor, (asker, until) in list(self.yields.items()):
            if successor not in place or asker not in place or now >= until:
                del self.yields[successor]
            else:
                assert place[asker] < place[successor], "it passed the request it was cut for"


class World(Rig):
    """The rig, driven by dice."""

    def __init__(self, seed: int) -> None:
        self.dice = random.Random(seed)
        self.checker = Checker(self)
        small = self.dice.randint(0, 2)
        cards = [Card(i, "small-16g", 16.0, 16.0) for i in range(small)]
        big = self.dice.randint(1, 4)
        cards += [Card(small + i, "big-32g", 32.0, 32.0) for i in range(big)]
        #: Both worlds: old clients as ever, and the owner's stricter setting.
        self.refuse_occupied = seed % 2 == 0
        settings = {**SETTINGS, "vt1_refuse_occupied": self.refuse_occupied}
        rows = {"schema": SCHEMA, "tenants": ROWS, "windows": [WINDOW], "settings": settings}
        book = PolicyBook(rows)
        self.names = 0
        #: Jobs whose client is gone: they claim nothing and renew nothing.
        self.deaf: set[str | None] = set()
        self.forcing = False
        #: Old clients that will ask again.
        self.old: list[OldClient] = []
        #: Unloads that take a while: resident id -> when it is really gone.
        self.leaving: dict[str, float] = {}
        super().__init__(cards, policy=book, wall=NOON + self.dice.choice([0, -600, 1500, -7200]))

    @property
    def window_open(self) -> bool:
        return 0 <= self.wall0 + self.t - NOON < 40 * 60

    def drain(self) -> list[Any]:
        """Every call ends here, so every call is checked."""
        fresh = self.broker.take_effects()
        audit = self.broker.take_audit()
        self.broker.take_events()
        self.checker.check(fresh, audit, self.broker.take_decisions())
        for effect in fresh:
            if isinstance(effect, UnloadResident):
                self.leaving[effect.resident_id] = self.t + self.dice.choice([0, 0, 8, 30])
            elif isinstance(effect, EndLease) and effect.unload:
                for r in self.residents.values():
                    if r.lease_id == effect.lease_id:
                        self.leaving[r.id] = self.t
            elif isinstance(effect, RestoreResident) and self.dice.random() < 0.7:
                # Seen by the next reading only, as a load that has just begun.
                gib = dict.fromkeys(effect.devices, 10.0)
                now = self.now
                self.residents[effect.resident_id] = Resident(
                    effect.resident_id, effect.devices, gib, busy=True, ready_at=now
                )
        return fresh

    def measure(self) -> None:
        for id in [i for i, at in self.leaving.items() if at <= self.t]:
            self.residents.pop(id, None)
            del self.leaving[id]
        reading = self.reading()
        self.checker.saw(reading)
        self.broker.observe(reading)
        self.drain()

    def renew(self, lease: Lease, **more: Any) -> Lease:
        """The holder says something, and is shown any notice in the reply."""
        if lease.spec.job_id in self.deaf:
            return lease
        found = self.attempt(self.broker.renew, Caller(lease.actor), lease.id, **more)
        if found is not None and lease.preemption is not None:
            self.checker.shown.setdefault(lease.preemption.id, self.now)
        return lease

    def attempt(self, call: Any, *args: Any, **more: Any) -> Any:
        try:
            return call(*args, **more)
        except BrokerRefusal:
            return None
        finally:
            self.drain()

    def name(self, prefix: str) -> str:
        self.names += 1
        return f"{prefix}{self.names}"

    # -- one thing that happens ------------------------------------------------------------

    def happen(self) -> None:
        acts = [
            (30, self.time_passes),
            (22, self.somebody_asks),
            (18, self.a_holder_says_something),
            (6, self.a_holder_leaves),
            (3, self.a_ticket_changes),
            (6, self.a_model_changes),
            (3, self.a_stranger_comes_or_goes),
            (3, self.the_owner_does_something),
            (2, self.somebody_comes_or_goes),
            (1, self.the_reading_breaks_or_heals),
            (3, self.memory_changes),
            (1, self.the_server_restarts),
            (1, self.something_fails),
            (6, self.an_old_client_is_refused),
            (8, self.an_old_client_comes_back),
            (1, self.the_broker_is_switched_off_and_on),
            (3, self.memory_runs_short_for_somebody),
        ]
        weights, calls = zip(*acts, strict=True)
        self.dice.choices(calls, weights)[0]()

    def time_passes(self) -> None:
        self.t += self.dice.choice([1, 5, 5, 5, 10, 30, 50, 400 if self.dice.random() < 0.1 else 5])
        if self.dice.random() < 0.2:  # trouble passes, or the rest of the storm would be idle
            self.probe_ok = True
            self.commit_free = 200.0
        for lease in self.standing():
            if self.dice.random() < 0.9:
                self.renew(lease)
        if self.dice.random() < 0.9:
            self.measure()
        self.broker.tick()
        self.drain()

    def somebody_asks(self) -> None:
        dice = self.dice
        tenant = dice.choice(ASKERS)
        cards = list(self.cards)
        claims = []
        for n in range(dice.choice([1, 1, 1, 2, 3])):
            optional = n > 0 and dice.random() < 0.5
            if dice.random() < 0.4:
                some = tuple(dice.sample(cards, dice.randint(1, min(2, len(cards)))))
                claims.append(Claim(f"c{n}", devices=some, optional=optional))
            else:
                claims.append(
                    Claim(
                        f"c{n}",
                        count=dice.choice([1, 1, 2, 3]),
                        class_key=dice.choice([None, None, "big-32g"]),
                        min_free_gib=dice.choice([0, 8, 20]),
                        prefer=tuple(dice.sample(cards, 1)),
                        avoid=tuple(dice.sample(cards, 1)) if dice.random() < 0.2 else (),
                        optional=optional,
                    )
                )
        vt2 = dice.random() < 0.85
        spec = Spec(
            claims=tuple(claims),
            priority=dice.choice([None, 1, 2, 3]),
            host_memory_gib=dice.choice([None, 0, 5, 30]),
            expected_duration_s=dice.choice([None, 20, 300]),
            grace_s=dice.choice([None, 5, 20, 90]),
            ttl_s=dice.choice([None, 90, 200]),
            max_wait_s=dice.choice([200, 86400]),
            accepts_preemption=vt2 and dice.random() < 0.7,
            can_shrink=dice.random() < 0.4,
            vt2=vt2,
            force=dice.random() < 0.3,
            job_id=dice.choice([None, self.name("job")]),
            model_ids=dice.choice([(), ("m",), tuple(sorted(self.residents)[:1])]),
            vacate_url=dice.choice([None, "http://127.0.0.1/x"]),
        )
        queue = vt2 and dice.random() < 0.9
        if spec.job_id is not None and dice.random() < 0.12:
            self.deaf.add(spec.job_id)
        barred = {} if vt2 else self.broker.vt1_bars(as_tenant(tenant), spec)
        self.forcing = spec.force and not vt2
        got = self.attempt(self.broker.submit, as_tenant(tenant), spec, queue=queue)
        self.forcing = False
        if isinstance(got, Lease) and not vt2:
            assert not set(got.devices) & set(barred), "submit and vt1_bars disagree"
        if isinstance(got, Lease) and dice.random() < 0.6:
            self.start_program(got)

    def start_program(self, lease: Lease) -> None:
        pid = 1000 + self.names
        self.names += 1
        d = self.dice.choice(lease.devices)
        self.processes.append(Process(d, pid, self.t, 6.0))
        self.commit[pid] = self.dice.choice([4.0, 30.0])
        self.renew(lease, pids=(pid,))

    def a_holder(self) -> Lease | None:
        standing = [x for x in self.standing() if x.standing]
        return self.dice.choice(standing) if standing else None

    def a_holder_says_something(self) -> None:
        for lease in self.standing():
            if self.dice.random() < 0.8:
                self.renew(lease)
        lease = self.a_holder()
        if lease is None:
            return
        more: dict[str, Any] = {}
        roll = self.dice.random()
        if roll < 0.3:
            more["no_preempt_for_s"] = self.dice.choice([0, 30, 95, 95, 150])
        elif roll < 0.4:
            more["checkpoint"] = True
        elif roll < 0.5:
            more["priority"] = self.dice.choice([1, 2, 3])
        elif roll < 0.7 and len(lease.devices) > 1:
            notice = lease.preemption
            more["release_devices"] = notice.devices if notice else lease.devices[:1]
        elif roll < 0.8:
            more["expected_remaining_s"] = self.dice.choice([None, 10, 500])
        if more.get("checkpoint") or more.get("no_preempt_for_s") == 0:
            self.checker.guards.pop(lease.id, None)
        if more.get("checkpoint") and not self.window_open:
            self.checker.tails.pop(lease.id, None)
        self.renew(lease, **more)
        if self.dice.random() < 0.2:
            self.broker.mark_delivered(lease.id)
            if lease.preemption is not None:
                self.checker.shown.setdefault(lease.preemption.id, self.now)
            self.drain()

    def a_holder_leaves(self) -> None:
        lease = self.a_holder()
        if lease is not None and lease.foreign and self.dice.random() < 0.5:
            self.broker.foreign_lease_gone(lease.id)
            self.drain()
        elif lease is not None:
            self.stop_programs(lease, sure=self.dice.random() < 0.9)
            requeue = self.dice.choice([None, None, True, False])
            self.attempt(self.broker.release, Caller(lease.actor), lease.id, requeue=requeue)

    def stop_programs(self, lease: Lease, *, sure: bool = True) -> None:
        if sure:
            self.processes = [p for p in self.processes if p.pid not in lease.pids]
            for pid in lease.pids:
                self.commit.pop(pid, None)

    def a_ticket_changes(self) -> None:
        waiting = [r for r in self.broker.requests.values() if r.waiting]
        if not waiting:
            return
        request = self.dice.choice(waiting)
        if self.dice.random() < 0.4:
            self.broker.get_request(request.id, asked=True)
            self.drain()
        elif self.dice.random() < 0.4:
            self.attempt(self.broker.cancel, ADMIN, request.id)
        else:
            priority = self.dice.choice([1, 2, 3])
            self.attempt(self.broker.patch_request, ADMIN, request.id, priority)

    def a_model_changes(self) -> None:
        dice = self.dice
        if self.residents and dice.random() < 0.6:
            id = dice.choice(sorted(self.residents))
            self.use(id, busy=dice.random() < 0.5, last_used_at=self.now)
            return
        held = {d for x in self.standing() for d in x.devices}
        used = held | {d for r in self.residents.values() for d in r.devices}
        used |= {p.device for p in self.processes}
        free = [d for d in self.cards if d not in used]
        if free:
            some = dice.sample(free, 1)
            self.load(
                self.name("model"),
                *some,
                tenant=dice.choice(TENANTS[1:]),
                priority=dice.choice([1, 2, 3]),
                busy=dice.random() < 0.4,
                pinned=dice.random() < 0.1,
                commit_gib=dice.choice([6.0, 30.0]),
            )

    def a_stranger_comes_or_goes(self) -> None:
        strangers = [p for p in self.processes if p.pid < 1000]
        if strangers:
            self.processes.remove(self.dice.choice(strangers))
        else:
            d = self.dice.choice(list(self.cards))
            self.names += 1
            self.processes.append(Process(d, self.names, self.t, self.dice.choice([0.2, 3.0])))
        self.measure()

    def the_owner_does_something(self) -> None:
        dice = self.dice
        overrides = sorted(self.broker.overrides)
        if overrides and dice.random() < 0.6:
            self.attempt(self.broker.clear_override, OWNER, dice.choice(overrides))
            return
        roll = dice.random()
        if roll < 0.4:
            self.attempt(
                self.broker.add_override,
                OWNER,
                "reserve_devices",
                devices=dice.sample(list(self.cards), 1),
                tenant=dice.choice(["owner", None, *TENANTS]),
                preempt=dice.random() < 0.5,
                until_wall=self.wall0 + self.t + dice.choice([60, 600]),
            )
        elif roll < 0.7:
            tenant = dice.choice(TENANTS)
            add = self.broker.add_override
            if dice.random() < 0.4:
                self.attempt(add, OWNER, "outrank_all", target={"tenant": tenant})
            else:
                more: dict[str, Any] = {"for_s": dice.choice([60, 600])}
                more["devices"] = dice.sample(list(self.cards), dice.choice([0, 1]))
                more["preempt"] = dice.random() < 0.5
                target = {"tenants": [tenant, "bench"]}
                self.attempt(add, OWNER, "pause_tenant", target=target, **more)
        elif overrides and roll < 0.8:
            change = {"for_s": 120, "devices": dice.sample(list(self.cards), 1)}
            self.attempt(self.broker.patch_override, OWNER, dice.choice(overrides), **change)
        elif (lease := self.a_holder()) is not None:
            force = dice.random() < 0.3
            if force:
                self.checker.by_owner.add(lease.id)
            by_hand = self.broker.preempt_by_hand
            self.attempt(by_hand, OWNER, lease.id, force_uncuttable=force)

    def somebody_comes_or_goes(self) -> None:
        caller = as_tenant(self.dice.choice(["image-frontend", "chat-app"]))
        self.attempt(self.broker.presence, caller, self.dice.random() < 0.5)

    def the_reading_breaks_or_heals(self) -> None:
        self.probe_ok = not self.probe_ok or self.dice.random() < 0.3
        self.measure()

    def memory_changes(self) -> None:
        self.commit_free = self.dice.choice([5.0, 5.0, 12.0, 20.0, 30.0, 60.0, None])
        self.measure()

    def memory_runs_short_for_somebody(self) -> None:
        """Cards there may be, and host memory for the one who needs much of it only if moved."""
        self.commit_free = 30.0
        self.measure()
        tenant = self.dice.choice(["loader", "loader", "video-pipeline"])
        spec = Spec(
            claims=(Claim(),),
            priority=self.dice.choice([1, 1, 2]),
            host_memory_gib=None if tenant == "loader" else 30,
            accepts_preemption=True,
        )
        self.attempt(self.broker.submit, as_tenant(tenant), spec, queue=True)

    def the_server_restarts(self) -> None:
        data = json.loads(json.dumps(self.broker.snapshot()))
        self.t += self.dice.choice([5, 300])
        self.broker = Broker.restore(data, self.policy, self.clock, new_id=self.new_id)
        self.checker.restarted()
        self.drain()

    def something_fails(self) -> None:
        lease = self.a_holder()
        if lease is None:
            return
        if lease.phase == "pending_claim":
            self.checker.leave(lease.devices)
            self.attempt(self.broker.grant_failed, lease.id, "conflict")
            assert lease.id not in self.broker.leases
        else:
            self.attempt(self.broker.load_failed, lease.id)

    # -- old clients and the switch --------------------------------------------------------

    def an_old_client_is_refused(self) -> None:
        dice = self.dice
        cards = list(self.cards)
        some = dice.sample(cards, dice.choice([1, 1, 1, min(2, len(cards))]))
        spec = Spec(
            claims=(Claim(devices=tuple(sorted(some))),),
            vt2=False,
            priority=dice.choice([None, 1, 1, 2]),
            holder=self.name("slot-"),
            vacate_url=dice.choice([None, "http://127.0.0.1/x"]),
            model_ids=dice.choice([(), ("m",)]),
        )
        old = OldClient(as_tenant(dice.choice(ASKERS)), spec, dice.choice([60, 240]))
        if self.attempt(self.broker.submit, old.caller, spec, queue=False) is None:
            self.attempt(self.broker.stand_in, old.caller, spec, keep_s=old.keep_s)
            self.old = [*self.old[-5:], old]

    def an_old_client_comes_back(self) -> None:
        if self.old:
            self.ask_again(self.dice.choice(self.old))

    def ask_again(self, old: OldClient) -> None:
        """As the server does it: the broker's bars first, then the lease book."""
        self.broker.tick()
        self.drain()
        caller, spec = old.caller, old.spec
        wanted = set(spec.claims[0].devices or ())
        mine = [
            r
            for r in self.broker.requests.values()
            if r.waiting and r.stand_in == stand_in_key(spec) and r.owner_label == caller.label
        ]
        leased = {d for x in self.standing() for d in x.devices}
        barred = self.broker.vt1_bars(caller, spec)
        if any(r.ready and set(r.set_aside) == wanted for r in mine) and not wanted & leased:
            assert not wanted & set(barred), f"held for it, and asking again fails: {barred}"
        if wanted & (leased | set(barred)):
            self.attempt(self.broker.stand_in, caller, spec, keep_s=old.keep_s)
            return
        lease = Lease(
            id=self.name("book-"),
            spec=spec,
            actor=caller.actor,
            tenant=caller.label or "",
            priority_requested=spec.priority or 3,
            priority=spec.priority or 3,
            clamped_by=None,
            placement={"main": tuple(sorted(wanted))},
            created_at=self.now,
            renewed_at=self.now,
            requested_at=self.now,
            owner_label=caller.label,
        )
        self.checker.book(
            lease, {r.id for r in mine}, min([lease.priority, *(r.priority for r in mine)])
        )
        self.old.remove(old)
        self.broker.observe_foreign_lease(lease)
        self.drain()

    def the_broker_is_switched_off_and_on(self) -> None:
        """Section 17, rule 7: nothing ends and nothing is unloaded by switching off."""
        self.checker.counts["switched"] += 1
        standing = {x.id for x in self.standing()}
        seen = self.checker.reading
        drained = (
            set(self.checker.drains) & {r.id for r in seen.residents if seen} if seen else set()
        )
        self.broker.step_down()
        said = self.drain()
        assert not any(r.waiting for r in self.broker.requests.values()), "somebody still waits"
        assert not any(x.preemption for x in self.standing()), "a notice still stands"
        assert {x.id for x in self.standing()} == standing, "a lease ended by switching off"
        assert all(x.foreign for x in self.standing())
        assert all(isinstance(e, UndrainResident) for e in said), said
        assert drained <= {e.resident_id for e in said}, "a model stays drained"
        self.checker.kept.clear()
        self.checker.memory_moved.clear()
        self.broker.step_up()
        self.drain()

    # -- after the storm -------------------------------------------------------------------

    def can_be(self, request: Request) -> bool:
        """By brute force: could this machine, empty, meet the required claims?

        An impossible request is refused at once, but not while there is no reading to compare it
        with. It then waits for its time to run out, and says ``no_fit``.
        """
        claims = [c for c in request.spec.claims if not c.optional]
        return self.fits(claims, frozenset())

    def fits(self, claims: list[Claim], used: frozenset[int]) -> bool:
        if not claims:
            return True
        first, rest = claims[0], claims[1:]
        free = [c for c in self.cards.values() if c.index not in used]
        free = [c for c in free if c.total_gib >= first.min_free_gib]
        if first.devices is not None:
            picks = [tuple(c for c in free if c.index in first.devices)]
            picks = [p for p in picks if len(p) == len(first.devices)]
        else:
            free = [c for c in free if c.index not in first.avoid]
            free = [c for c in free if first.class_key in (None, c.class_key)]
            picks = list(itertools.combinations(free, first.count))
        return any(
            len({c.class_key for c in pick}) == 1 or first.devices is not None
            for pick in picks
            if self.fits(rest, used | {c.index for c in pick})
        )

    def calm_down(self) -> None:
        """No new work, no trouble, and every holder works for two minutes and leaves."""
        self.probe_ok, self.commit_free = True, 200.0
        self.deaf = set()
        self.processes, self.residents, self.commit, self.leaving = [], {}, {}, {}
        for id in list(self.broker.overrides):
            self.attempt(self.broker.clear_override, OWNER, id)
        for round_no in range(1000):
            waiting = [r for r in self.broker.requests.values() if r.waiting and self.can_be(r)]
            if not waiting and not self.standing():
                self.residents = {}
                for _ in range(20):
                    self.step()
                for request in (r for r in self.broker.requests.values() if r.waiting):
                    # Or a model that came back in the meantime.
                    codes = self.codes(request) - {"resident_busy", "resident_not_idle"}
                    assert codes <= {"no_fit"}, "impossible, and does not say so"
                return
            for request in waiting:
                if request.stand_in is None:  # nobody was given a stand-in's id
                    self.broker.get_request(request.id, asked=True)
            self.drain()
            if round_no % 6 == 0:  # half a minute: what a Retry-After would ask of them
                for old in list(self.old):
                    self.ask_again(old)
            self.t += 5
            for id, model in self.residents.items():
                self.residents[id] = replace(model, busy=False)  # one that came back is done
            for lease in self.standing():
                self.renew(lease)
                if self.now - lease.created_at >= 120 or lease.preemption is not None:
                    self.attempt(self.broker.release, Caller(lease.actor), lease.id, requeue=False)
            self.measure()
            self.broker.tick()
            self.drain()
        left = [(r.id, r.tenant, r.phase, r.blocked_by) for r in waiting]
        raise AssertionError(f"the queue does not empty: {left}")


def storm(seed: int, steps: int = 300) -> World:
    world = World(seed)
    for step in range(steps):
        try:
            world.happen()
        except Exception as error:
            raise AssertionError(f"seed {seed}, step {step}: {error!r}") from error
    try:
        world.calm_down()
    except Exception as error:
        raise AssertionError(f"seed {seed}, after the storm: {error!r}") from error
    return world


@pytest.mark.parametrize("seed", range(40))
def test_the_safety_rules_hold_and_the_queue_empties_for_any_sequence_of_calls(seed):
    storm(seed)


def test_the_storm_reaches_the_paths_it_is_meant_to_check():
    """A random test that never cuts anybody would pass for the wrong reason."""
    total: Counter[str] = Counter()
    for seed in range(100, 115):
        total.update(storm(seed).checker.counts)
    assert total["grants"] > 200
    assert total["cuts"] > 10 and total["notices"] > 40 and total["drained"] > 0, total
    assert total["memory"] > 0 and total["memory_moves"] > 0, total
    assert total["places"] > 20 and total["booked"] > 20 and total["switched"] > 0, total


def test_a_long_soak_of_many_short_storms_keeps_the_rules():
    """Five thousand steps over many machines. A failure says which seed and step."""
    for seed in range(1000, 1050):
        storm(seed, steps=100)
