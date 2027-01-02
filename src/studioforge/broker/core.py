# SPDX-License-Identifier: MIT-0
"""The broker's state machine: requests, leases, notices, terms, restarts (docs/BROKER.md).

:class:`Broker` keeps the state and applies what :func:`studioforge.broker.scheduler.decide` says.
It does nothing itself: every action is an effect that the caller drains with
:meth:`Broker.take_effects` after each call and carries out.

**Single-threaded by contract.** There is no lock in here; the caller serialises every call,
the reading ones included.

**Notices are reconciled, not remembered.** Every round computes afresh who has to leave and for
what. A notice that no waiting request needs any more is withdrawn in that same round, and a plan
that falls through leaves nothing behind: its request is still in the queue at its old place.

**A card is free when it was measured free.** Whatever leaves a card marks it, and nothing is
granted there before a later :class:`~studioforge.broker.model.Reading` shows it empty.
"""

from __future__ import annotations

import copy
import re
import secrets
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Literal

from studioforge.broker import hostmem, scheduler
from studioforge.broker.hostmem import Memory
from studioforge.broker.model import (
    BACKGROUND,
    INTERACTIVE,
    OWNER,
    REQUESTED,
    SERVER_TENANT,
    AskToVacate,
    AuditNote,
    BrokerRefusal,
    Caller,
    Card,
    Claim,
    Clock,
    Decision,
    DrainResident,
    Effect,
    EndLease,
    EventNote,
    GrantLease,
    Lease,
    LeasePhase,
    Limits,
    Override,
    Preemption,
    PreemptMode,
    Process,
    Reading,
    Request,
    RequestPhase,
    Resident,
    RestoreResident,
    ShrinkLease,
    Spec,
    UndrainResident,
    UnloadResident,
)
from studioforge.broker.occupancy import Occupancy, OccupancyTracker, match_processes
from studioforge.broker.policy import UNSET, PolicyBook, Window, _Unset, clean_label
from studioforge.broker.scheduler import Block, LeaseDemand, ModelDemand, Round, Verdict, View

#: A reading older than this is no reading.
READING_STALE_S = 60.0
#: How long memory of our own that no model explains may take to go away.
CLEARING_S = 60.0
#: After this an unload that did not happen may be ordered again.
UNLOAD_RETRY_S = 60.0
#: How long a card is kept for a model that is coming back.
RESTORE_LOAD_S = 60.0
#: Two readings at least this far apart must agree that a holder is gone.
HOLDER_GONE_S = 5.0
#: A client that keeps asking and never claims is granted less and less often, from the third
#: grant missed in a row on: it would hold the card for ``claim_s`` every time.
MISSED_CLAIMS_S = (120.0, 3600.0)
#: After a grant that could not be carried out: doubled each time, up to the second number.
GRANT_RETRY_S = (5.0, 60.0)
HOUR_S = 3600.0
RETRY_AFTER_S = 5.0
QUEUE_RETRY_AFTER_S = 30.0
#: A disk that was low is news again after it had this many times ``disk_low_gib`` free.
DISK_AGAIN = 1.1
#: Standing overrides of everybody together: far more than anyone needs, and a bound on the state.
MAX_OVERRIDES = 200
#: Tenants that no policy describes: how many may have a presence.
MAX_GUESSED = 50
#: Ended leases of the ``vt.1`` book that are remembered.
MAX_ENDED_FOREIGN = 200
#: Stand-ins of one tenant at a time (docs/BROKER.md section 18).
MAX_STAND_INS = 4
#: How long one may last altogether; and how long after one that was ready and not used (its caller
#: failed for a reason that room does not cure, or never came) the same caller gets no other.
STAND_IN_MAX_S = 900.0
STAND_IN_REST_S = 900.0
#: The rest doubles each time in a row, up to this.
STAND_IN_REST_MAX_S = 14400.0
#: Class 1 work that asks at least this often counts as waiting all the time in between.
BEHIND_GAP_S = 300.0
#: Reasons of the scheduler as the cases of ``lease_conflict`` (``errors.json``), first ones first.
VT1_CASES = {
    "reserved": "reserved",
    "tenant_paused": "tenant_paused",
    "reacquire_hold": "reacquire_hold",
    "ahead_in_queue": "queued_ahead",
    "set_aside": "set_aside",
    "occupied": "occupied",
    "resident_pinned": "resident_pinned",
}
MAX_CLAIMS = 8
#: A machine must have been unable to meet a request for this long before the request fails: a
#: card may be missing from a few readings while its driver restarts.
IMPOSSIBLE_S = 60.0
#: Exact loads that may fail in a row before the queue stops trying.
MAX_LOAD_FAILURES = 2
#: Rounds of scheduling in one tick. A forced end can only ever make one more useful.
MAX_ROUNDS = 3
#: What the subject of a policy event may name (``event.schema.json``); else it has none.
PUBLIC_SUBJECTS = ("tenants/", "overrides/")

SNAPSHOT_VERSION = 1


def _random_id(prefix: str) -> str:
    return prefix + secrets.token_hex(8)


@dataclass
class _Presence:
    """The last sign of a person at one tenant; ``None``: there never was one."""

    last_sign_at: float | None
    ttl_s: float


@dataclass
class _Drain:
    deadline_at: float
    demand: ModelDemand


@dataclass
class _Displaced:
    """A model that gave way on demand; it comes back once."""

    gib: dict[int, float]
    priority: int
    commit_gib: float
    evicted_at: float
    tenant: str | None = None


@dataclass
class _Kept:
    """A card that a vt.1 holder has just given back, and may want again."""

    actor: str
    family: str
    until: float


@dataclass(frozen=True)
class CardNote:
    """What the broker says about one card to those who place models by themselves."""

    #: ``(for whom, until)``: a tenant, or ``None`` for no program at all.
    reserved: tuple[str | None, float | None] | None = None
    #: Tenants that stay off it.
    paused: frozenset[str] = frozenset()
    #: ``(request, tenant, class, stand-in key)`` it is spoken for.
    hold: tuple[str, str, int, str | None] | None = None
    kept_until: float | None = None
    occupied: bool = False


@dataclass(frozen=True)
class Keep:
    """A model that stays. ``moves_for``: only these tenants may have it replaced, while it is idle;
    ``None``: only a class better than ``priority`` may."""

    priority: int
    moves_for: frozenset[str] | None = None


@dataclass(frozen=True)
class CutHolder:
    lease_id: str
    #: Labels it is known by, in lower case.
    labels: frozenset[str]


@dataclass(frozen=True)
class Outlook:
    """The broker's standing decisions, for whoever must not wait for its lock. Broker time."""

    at: float
    healthy: bool
    cards: Mapping[int, CardNote]
    #: Draining model -> class it makes room for: only that class or a better one may use it.
    draining: Mapping[str, int]
    #: Models that ``force`` does not move either (:func:`scheduler.protection`).
    kept: Mapping[str, Keep]
    #: Models the broker has taken down, or is bringing back itself.
    away: frozenset[str]
    #: Leases that end soon: nothing is loaded under them.
    closing: frozenset[str]
    #: Holders whose calls are refused because their lease was cut: ask :meth:`Broker.check_call`.
    cut: tuple[CutHolder, ...]
    refuse_occupied: bool
    #: When the cards were last measured.
    read_at: float = 0.0
    #: Standing leases that the broker ends, not the server's own sweep.
    own_leases: frozenset[str] = frozenset()


class Broker:
    """See the module's docstring, and ``docs/BROKER.md`` for every rule named here."""

    def __init__(
        self, policy: PolicyBook, clock: Clock, *, new_id: Callable[[str], str] | None = None
    ) -> None:
        self.leases: dict[str, Lease] = {}
        self.requests: dict[str, Request] = {}
        self.overrides: dict[str, Override] = {}
        #: The level last told per disk, while it is low.
        self._disks_told: dict[str, str] = {}
        self.reading: Reading | None = None
        self.occupancy = Occupancy(healthy=False)
        self.epoch = 1

        self._policy = policy
        self._clock = clock
        self._new_id = new_id or _random_id
        self._effects: list[Effect] = []
        self._events: list[EventNote] = []
        self._audit: list[AuditNote] = []

        self._tracker = OccupancyTracker()
        self._observed_at = 0.0
        self._reading_no = 0
        #: Card -> (number of the reading that was in hand, time) when its last user left.
        self._touched: dict[int, tuple[int, float]] = {}
        #: Number of the reading that was in hand when somebody last left and freed host memory.
        self._memory_touched = -1
        #: Lease told to end for host memory -> the most it was measured using since.
        self._memory_use: dict[str, float] = {}
        #: Request -> since when this machine, empty, cannot meet it; ``None``: it can. For the
        #: cards in ``_possible_on``.
        self._possible: dict[str, float | None] = {}
        self._possible_on: tuple[tuple[int, str, float], ...] = ()
        #: What each card offered when nothing was on it.
        self._bare_gib: dict[int, float] = {}
        self._gone_since: dict[str, float] = {}

        self._presence: dict[str, _Presence] = {}
        self._drains: dict[str, _Drain] = {}
        self._unloading: dict[str, float] = {}
        self._displaced: dict[str, _Displaced] = {}
        self._restoring: dict[str, tuple[tuple[int, ...], float]] = {}
        #: Tenant -> notice -> when class 2 cut it (``preempt_limit_per_hour``).
        self._cuts: dict[str, dict[str, float]] = {}
        #: Lease -> not before this is its holder asked again.
        self._ask_again_at: dict[str, float] = {}
        #: Card -> tenant -> when it last got the card as class 3. A window lease that stayed
        #: longer than a turn counts as a grant once more when it leaves: the card owes a turn.
        self._class3_grants: dict[int, dict[str, float]] = {}
        self._kept: dict[int, _Kept] = {}
        self._settling_until: float | None = None
        self._last_view: View | None = None
        self._last_holds: Mapping[int, scheduler.Hold] = {}
        self._decisions: list[Decision] = []
        #: Request -> the reasons it waits for, as last put on record.
        self._why: dict[str, tuple[str, ...]] = {}
        #: ``(owner, label, key)`` of stand-ins that were ready and not used -> until when to rest.
        #: With the length of that rest.
        self._resting: dict[tuple[str, str, str], tuple[float, float]] = {}
        #: ``(tenant, "model" | "lease", id)`` that class 1 work waits behind and that only consent
        #: moves -> ``(since, last seen)``.
        self._behind: dict[tuple[str, str, str], tuple[float, float]] = {}
        #: The request that is being decided and does not queue, for the record.
        self._asking: Request | None = None
        #: The view that this order of the queue belongs to, and the order.
        self._order: tuple[View, list[str]] | None = None
        self._arrivals = 0
        self.memory: Memory = hostmem.assess(policy.limits, None, ())

    @property
    def policy(self) -> PolicyBook:
        return self._policy

    def now(self) -> float:
        """Broker time."""
        return self._clock.now()

    # -- outputs ---------------------------------------------------------------------------

    def take_effects(self) -> list[Effect]:
        out, self._effects = self._effects, []
        return out

    def take_events(self) -> list[EventNote]:
        out, self._events = self._events, []
        return out

    def take_audit(self) -> list[AuditNote]:
        out, self._audit = self._audit, []
        return out

    def take_decisions(self) -> list[Decision]:
        out, self._decisions = self._decisions, []
        return out

    # -- inputs from the world -------------------------------------------------------------

    def observe(self, reading: Reading) -> None:
        """Take in a measurement. It MUST have been made after the last effects were carried out.

        Changes no grant by itself; the next :meth:`tick` acts on it.
        """
        now = self._begin()
        self.reading = reading
        self._reading_no += 1
        self._observed_at = now
        self._forget_departed_models(reading, now)
        for lease in self._standing_leases():
            self._match_processes(lease, reading)
        before = self.occupancy
        self.occupancy = self._tracker.assess(reading, self._standing_leases(), self._limits, now)
        self._note_occupancy(before)
        self._note_bare_cards(reading)
        self._assess_memory(tell=True)
        self._tell_disks(reading)
        for lease in self._standing_leases():
            if lease.preemption is not None and lease.preemption.resource == "host_memory":
                self._note_memory_use(lease)
        self._end_dead_holders(reading, now)

    def observe_foreign_lease(self, lease: Lease) -> None:
        """A standing ``vt.1`` lease of the lease book. Upsert by id."""
        now = self._begin()
        known = self.leases.get(lease.id)
        if known is not None and known.standing and not known.foreign:
            known.unconfirmed = False  # our own, as the book shows it
            return
        fresh = replace(lease, foreign=True, unconfirmed=False)
        fresh.claimed_at = lease.claimed_at if lease.claimed_at is not None else lease.created_at
        fresh.phase = "active"
        fresh.arrival = known.arrival if known is not None else self._next_arrival()
        if known is not None and known.standing:
            # What the broker itself keeps about it.
            fresh.preemption = known.preemption
            fresh.phase = known.phase
            fresh.notice_seq = known.notice_seq
            fresh.processes = known.processes
            fresh.usage_mismatch = known.usage_mismatch
            self._touch(set(known.devices) - set(fresh.devices), now)
        self.leases[fresh.id] = fresh
        self._unkeep(fresh.devices)
        self._reclass_lease(fresh)
        if known is None or not known.standing:
            self._lease_event("lease.granted", fresh)
            waited = self._serve_stand_ins(fresh, now)
            self._decide("grant", "lease_book", fresh, fresh.devices, waited_s=waited)

    def foreign_lease_gone(self, lease_id: str) -> None:
        """The book no longer has it."""
        now = self._begin()
        lease = self.leases.get(lease_id)
        if lease is not None and lease.standing:
            self._end_lease(lease, "released", "released", now, in_book=False)

    def tick(self) -> None:
        """One scheduler round: every ``limits.tick_s`` and after every change."""
        now = self._begin()
        self._expire_overrides()
        self._reclass_all()
        self._expire_requests(now)
        self._expire_leases(now)
        self._fail_impossible(now)
        self._kept = {d: k for d, k in self._kept.items() if now < k.until}
        for _ in range(MAX_ROUNDS):
            self._schedule()
            if not self._enforce_deadlines(now):
                break
        self._prune(now)

    def grant_failed(self, lease_id: str, reason: str) -> None:
        """The :class:`GrantLease` could not be carried out: back to the old place in the queue.

        MUST be called before anybody was told of the grant: the lease is dropped as if it had
        never been, its events with it. ``reason`` is for the caller's log; the contract has no
        place for it. The next attempt waits, longer each time.
        """
        now = self._begin()
        lease = self.leases.get(lease_id)
        if lease is None or not lease.standing:
            return
        direct = lease.claimed_at is not None
        for d in lease.devices:
            self._class3_grants.get(d, {}).pop(lease.tenant, None)
        self._end_lease(lease, "expired", "grant_failed", now, in_book=False)
        del self.leases[lease.id]
        about_it = f"leases/{lease.id}"
        self._events = [e for e in self._events if e.subject != about_it]
        request = self.requests.get(lease.request_id or "")
        if request is not None and request.lease_id == lease.id:
            first, longest = GRANT_RETRY_S
            request.phase = "queued"
            request.lease_id = None
            request.ended_at = None
            request.last_asked_at = now
            request.retry_at = now + min(longest, first * 2.0**request.grant_failures)
            request.grant_failures += 1
            self._request_event("request.queued" if direct else "request.updated", request)
            self._decide("grant_failed", "lease_book", request, lease.devices)
        self._schedule()

    def load_failed(
        self,
        lease_id: str,
        code: Literal["load_failed", "exact_load_unavailable"] = "load_failed",
    ) -> None:
        """An exact load under the lease failed: the lease ends, and the job is tried once more.

        The second time in a row, and at once when this machine cannot do it at all, the ticket
        that follows is there only to say so: phase ``failed`` with the code.
        """
        now = self._begin()
        lease = self.leases.get(lease_id)
        if lease is None or not lease.standing:
            return
        lease.load_failures += 1
        self._end_lease(lease, "released", "grant_failed", now, requeue=lease.spec.vt2)
        final = lease.load_failures >= MAX_LOAD_FAILURES or code == "exact_load_unavailable"
        successor = self.requests.get(lease.successor_request or "")
        if final and successor is not None:
            self._end_request(successor, "failed", code, now)
        self._schedule()

    # -- requests --------------------------------------------------------------------------

    def submit(self, caller: Caller, spec: Spec, *, queue: bool) -> Lease | Request:
        """A lease when cards are free now, else (with ``queue``) the waiting request."""
        now = self._begin()
        _check_claims(spec)
        request = self._new_request(caller, spec, now)
        if not queue:
            return self._grant_now_or_refuse(request, may_nudge=True, refusal=None)
        self._check_satisfiable(spec)
        refusal = self._refuse_a_place(request)
        if refusal is not None:
            return self._grant_now_or_refuse(request, may_nudge=False, refusal=refusal)
        self._decide("queue", "asked", request)
        self.requests[request.id] = request
        self._schedule(arriving=request)
        if request.lease_id is not None:
            return self.leases[request.lease_id]
        self._request_event("request.queued", request)
        return request

    def vt1_bars(self, caller: Caller, spec: Spec) -> dict[int, tuple[str, float | None]]:
        """Cards the broker keeps from this ``vt.1`` acquire: ``{card: (case, until)}``.

        The same rules as :meth:`submit` applies; leases and models are left to the lease book.
        Changes nothing. Without a usable reading nothing is barred: the server does as ever.
        """
        now = self._clock.now()
        if self.reading is None or not self._healthy(now):
            return {}
        request = self._make_request(caller, spec, now, "rq_asking", self._arrivals + 1)
        own = self._stand_ins_of(caller, stand_in_key(spec))
        for mine in own:
            # It has waited: its own place is not in its way, and it is asked for from there.
            request.priority = min(request.priority, mine.priority)
            request.created_at = min(request.created_at, mine.created_at)
            request.arrival = min(request.arrival, mine.arrival)
        found = scheduler.decide(self._view(now, request, without={r.id for r in own}))
        cards = {d: found.bars[d] for d in sorted(found.bars)}
        if self._paused_everywhere(request):
            everywhere = Block("tenant_paused")
            cards |= {c.index: everywhere for c in self.reading.cards if c.index not in cards}
        return {d: (VT1_CASES[b.code], b.until) for d, b in cards.items()}

    # -- callers that cannot queue (docs/BROKER.md section 18) -------------------------------

    def stand_in(
        self, caller: Caller, spec: Spec, *, keep_s: float, key: str | None = None
    ) -> Request | None:
        """Make room for a refused caller that will ask again. ``None``: nobody may be moved.

        The same caller asking for the same again keeps its place. ``key`` tells the programs that
        share a key apart; the default is the lease's holder.
        """
        now = self._begin()
        if not self._limits.vt1_preempts or not self._healthy(now):
            return None
        key = key or stand_in_key(spec)
        spec = replace(spec, vt2=False, force=False, keepalive_s=keep_s)
        mine = self._stand_ins_of(caller, key)
        request = next((r for r in mine if r.spec.claims == spec.claims), None)
        if request is not None and request.was_ready:
            # Its cards were free and it was refused all the same: once more may be bad luck.
            if request.ready_refused:
                return request
            request.ready_refused = True
        if request is None and now < self._resting.get(self._rest_key(caller, key), (now, 0.0))[0]:
            return None
        if request is None:
            request = self._new_stand_in(caller, spec, key, now)
            if request is None:
                return None
        else:
            request.spec = replace(request.spec, keepalive_s=keep_s)
            request.last_asked_at = now
        self._schedule()
        return request

    def _new_stand_in(self, caller: Caller, spec: Spec, key: str, now: float) -> Request | None:
        request = self._make_request(
            caller, spec, now, self._new_id("rq_"), self._next_arrival(), stand_in=key
        )
        waiting = self._waiting()
        theirs = sum(r.stand_in is not None and r.tenant == request.tenant for r in waiting)
        if theirs >= MAX_STAND_INS or len(waiting) >= self._limits.queue_total:
            return None
        # Only for somebody who is really going to leave: a place in the queue is not for sale to
        # a caller that has never heard of it.
        self.requests[request.id] = request
        verdict = scheduler.decide(self._view(now)).verdicts[request.id]
        if verdict.outcome != "prepare":
            self._note_behind(request, verdict, now)
            del self.requests[request.id]
            self._possible.pop(request.id, None)
            return None
        self._request_event("request.queued", request)
        self._decide("queue", "stand_in", request)
        return request

    def _stand_ins_of(self, caller: Caller, key: str) -> list[Request]:
        return [
            r
            for r in self._waiting()
            if r.stand_in == key
            and r.owner_label == caller.label
            and self._policy.same_owner(r.actor, caller.actor)
        ]

    def _rest_key(self, caller: Caller, key: str) -> tuple[str, str, str]:
        return self._policy.owner_of(caller.actor), (caller.label or "").lower(), key

    def _serve_stand_ins(self, lease: Lease, now: float) -> float | None:
        """The caller has its cards: its places are done. Returns how long it waited."""
        caller = Caller(lease.actor, label=lease.owner_label)
        waited = None
        for request in self._stand_ins_of(caller, stand_in_key(lease.spec)):
            waited = max(waited or 0.0, now - request.created_at)
            request.lease_id = lease.id
            self._end_request(request, "granted", "", now)
        return waited

    def end_stand_ins(self, caller: Caller, key: str) -> None:
        """The caller has what it wanted, or gave up."""
        now = self._begin()
        for request in self._stand_ins_of(caller, key):
            self._end_request(request, "cancelled", "request_cancelled", now)

    def _hold_ready(self, request: Request, verdict: Verdict, now: float) -> None:
        """A stand-in's cards are free: its own until the caller asks or its time is up."""
        if not request.ready:
            request.ready = request.was_ready = True
            self._decide("ready", "stand_in", request, _cards_of(verdict.placement))
            self._request_event("request.updated", request)
        request.phase = "preparing"
        request.plan = dict(verdict.placement)
        request.set_aside = _cards_of(verdict.placement)
        # In the contract's words: it keeps its place and is passed over until its owner asks.
        request.blocked_by = [{"code": "dormant"}]

    def note_refusal(self, case: str, caller: Caller, spec: Spec, devices: Iterable[int]) -> None:
        """A ``vt.1`` caller was kept off cards that the lease book would have given it."""
        request = self._make_request(caller, spec, self._clock.now(), "rq_asking", 0)
        self._decide("refuse", case, replace(request, id=""), devices)

    def room_in_s(self, request: Request) -> float | None:
        """When those who make room for this request have to be gone, at the latest."""
        notices = [x.preemption for x in self._standing_leases() if x.preemption is not None]
        ends = [n.deadline_at for n in notices if n.for_request == request.id]
        ends += [d.deadline_at for d in self._drains.values() if d.demand.for_request == request.id]
        return max(0.0, max(ends) - self._clock.now()) if ends else None

    def is_ready(self, request_id: str) -> bool | None:
        """``None``: there is no such place any more."""
        request = self.requests.get(request_id)
        return request.ready if request is not None and request.waiting else None

    # -- switching (docs/BROKER.md section 17, 7 and 8) ----------------------------------------

    def step_up(self) -> None:
        """From watching to deciding: as after a restart, nobody is told to go at once."""
        now = self._begin()
        self._forget_the_undone()
        for lease in self._standing_leases():
            if lease.preemption is not None:  # its holder was told nothing
                self._withdraw(lease, now, cool_down=False)
        self._settling_until = now + self._limits.settling_s
        self._decide("switch", "enforce", None)

    def _forget_the_undone(self) -> None:
        """What a watching broker "did" to models it did to nobody."""
        self._unloading, self._drains, self._displaced, self._restoring = {}, {}, {}, {}

    def step_down(self) -> None:
        """From deciding to watching. Nothing is unloaded and no lease ends by it."""
        now = self._begin()
        for request in self._waiting():
            self._end_request(request, "failed", "broker_disabled", now)
        for lease in self._standing_leases():
            if lease.preemption is not None:
                self._withdraw(lease, now, cool_down=False)
            if lease.claimed_at is None:
                lease.claimed_at, lease.phase = now, "active"
            lease.foreign, lease.unconfirmed = True, False
        for resident_id in sorted(self._drains):
            self._effects.append(UndrainResident(resident_id))
        self._drains, self._unloading, self._restoring, self._displaced = {}, {}, {}, {}
        self._kept, self._settling_until = {}, None
        self._last_holds = {}
        self._decide("switch", "observe", None)

    def pretend_to_enforce(self, vacate_urls: Mapping[str, str]) -> None:
        """Only on a :meth:`twin`: decide, as some time after the switch to ``enforce``."""
        self._settling_until = None
        self._forget_the_undone()
        for lease in self._standing_leases():
            if lease.id in vacate_urls:
                lease.spec = replace(lease.spec, vacate_url=vacate_urls[lease.id])
        self._reclass_all()

    def twin(self) -> Broker:
        """The same moment in a broker of its own, to try things on. It shares no state."""
        clock = copy.copy(self._clock)
        shared = (self._policy, self.reading, self._new_id, self._last_view)
        memo: dict[int, Any] = {id(x): x for x in shared}
        memo[id(self._clock)] = clock
        return copy.deepcopy(self, memo)

    def outlook(self) -> Outlook:
        """What stands right now, for the parts of the server that place models by themselves."""
        now = self._clock.now()
        reserved = self._reservations()
        keys = {r.id: r.stand_in for r in self._waiting()}
        pauses = self._pauses()
        indexes = {c.index for c in self.reading.cards} if self.reading is not None else set()
        cards = {}
        for d in sorted(indexes):
            mine, hold, kept = reserved.get(d), self._last_holds.get(d), self._kept.get(d)
            # One that was granted is a lease by now, and the lease book says so.
            speaks = hold is not None and (hold.kind != "granted" or hold.request_id in keys)
            cards[d] = CardNote(
                reserved=None if mine is None else (mine.tenant, mine.until),
                paused=frozenset(
                    t for p in pauses if not p.devices or d in p.devices for t in p.tenants
                ),
                hold=(hold.request_id, hold.tenant, hold.priority, keys.get(hold.request_id))
                if hold is not None and speaks
                else None,
                kept_until=kept.until if kept is not None and now < kept.until else None,
                occupied=d in self.occupancy.occupied or d in self.occupancy.unknown,
            )
        models = [self._model(r, now) for r in self._loose_residents()]
        return Outlook(
            at=now,
            healthy=self._healthy(now),
            cards=cards,
            draining={i: x.demand.by_priority or INTERACTIVE for i, x in self._drains.items()},
            kept={
                m.id: Keep(m.priority, m.moves_for)
                for m in models
                if m.moves_for is not None
                or m.present
                or (m.own_time_until is not None and now < m.own_time_until)
            },
            away=frozenset({*self._displaced, *self._unloading, *self._restoring}),
            closing=frozenset(
                x.id for x in self._standing_leases() if x.preemption and x.preemption.forced
            ),
            cut=self._cut_holders(),
            read_at=self._observed_at,
            refuse_occupied=self._limits.vt1_refuse_occupied,
            own_leases=frozenset(x.id for x in self._standing_leases() if not x.foreign),
        )

    def _cut_holders(self) -> tuple[CutHolder, ...]:
        """Those whose plain calls :meth:`check_call` would refuse; it has the last word."""
        out = []
        for lease in self.leases.values():
            if lease.phase != "preempted":
                continue
            if lease.preempt_mode != "requeue" and not self._cards_still_taken(lease):
                continue
            holder = _holder_name(lease)
            names = {holder, _family(holder), (lease.owner_label or "").lower()} - {""}
            out.append(CutHolder(lease.id, frozenset(names)))
        return tuple(out)

    def has_news(self) -> bool:
        """Is there anything to carry out, publish or put on record?"""
        return bool(self._effects or self._events or self._audit or self._decisions)

    # -- tickets ---------------------------------------------------------------------------

    def get_request(self, request_id: str, *, asked: bool = False) -> Request:
        """A ticket. ``asked``: its owner did, which keeps it alive."""
        request = self.requests.get(request_id)
        if request is None:
            raise BrokerRefusal("request_not_found", f"There is no request {request_id}.")
        if asked and request.waiting:
            now = request.last_asked_at = self._begin()
            if request.dormant_until is None or now >= request.dormant_until:
                request.dormant = False
        return request

    def patch_request(self, caller: Caller, request_id: str, priority: int) -> Request:
        request = self._own_request(caller, request_id)
        if request.waiting:
            request.last_asked_at = self._begin()
            request.spec = replace(request.spec, priority=priority)
            self._reclass_request(request)
            self._schedule()
        return request

    def cancel(self, caller: Caller, request_id: str) -> Request:
        """Cancel a waiting request; an ended one is answered unchanged."""
        request = self._own_request(caller, request_id)
        if request.waiting:
            self._cancel(request, caller.actor, self._begin())
            self._schedule()
        return request

    # -- leases ----------------------------------------------------------------------------

    def renew(
        self,
        caller: Caller,
        lease_id: str,
        *,
        priority: int | None = None,
        checkpoint: bool = False,
        checkpoint_seq: int | None = None,
        no_preempt_for_s: float | None = None,
        expected_remaining_s: float | None | _Unset = UNSET,
        release_devices: Iterable[int] = (),
        pids: Iterable[int] | None = None,
    ) -> Lease:
        """Everything a holder says about its lease. The first call claims it."""
        now = self._begin()
        lease = self._own_standing_lease(caller, lease_id)
        given_back = tuple(sorted(set(release_devices)))
        self._check_given_back(lease, given_back)
        if checkpoint and checkpoint_seq is not None:
            # One that was overtaken by a later one says nothing about now.
            checkpoint = lease.checkpoint_seq is None or checkpoint_seq > lease.checkpoint_seq
        if no_preempt_for_s:
            self._check_guard(caller, lease, no_preempt_for_s, priority, checkpoint)

        self._note_alive(lease, now, expected_remaining_s)
        if pids is not None:
            self._name_processes(lease, tuple(pids))
        if priority is not None:
            lease.spec = replace(lease.spec, priority=priority)
            self._reclass_lease(lease)
        if checkpoint:
            lease.checkpoint_at = now
            if checkpoint_seq is not None:
                lease.checkpoint_seq = checkpoint_seq
            if self._policy.window(lease.tenant, self._clock.wall()) is None:
                lease.window_until = None  # the first checkpoint after the window ends its tail
            lease.guard_until = None
            lease.guard_spent = False
        if no_preempt_for_s == 0:
            lease.guard_until = None
        if given_back:
            self._give_back(lease, given_back, now)
        if checkpoint or given_back or priority is not None or no_preempt_for_s == 0:
            # A preemption that waited for this takes effect now, in this same reply.
            self._schedule()
        if no_preempt_for_s and lease.preemption is None:
            # Once a notice runs it is too late for a guard; the reply shows the notice instead.
            lease.guard_until = now + no_preempt_for_s
            lease.guard_spent = True
            lease.guard_strong = self._counts_as_2(lease)
        self._deliver(lease, now)  # this reply shows it
        return lease

    def release(self, caller: Caller, lease_id: str, *, requeue: bool | None = None) -> Lease:
        """The holder leaves ("Leaving in time", docs/BROKER.md section 4)."""
        now = self._begin()
        lease = self._own_standing_lease(caller, lease_id, releasing=True)
        if lease.preemption is not None and lease.preempt_mode == "requeue":
            # Only the holder itself knows without being asked that the job goes on.
            again = requeue is True or (requeue is None and self._is_holder(caller, lease))
            self._end_lease(lease, "preempted", "preempted", now, requeue=again)
        elif requeue and lease.spec.vt2:
            self._end_lease(lease, "released", "yielded", now, requeue=True)
        else:
            self._end_lease(lease, "released", "released", now)
        self._schedule()
        return lease

    def get_lease(self, lease_id: str) -> Lease:
        lease = self.leases.get(lease_id)
        if lease is None:
            raise BrokerRefusal("lease_not_found", f"There is no lease {lease_id}.")
        return lease

    def check_call(self, caller: Caller, *, lease_id: str | None = None, loads: bool) -> None:
        """May this inference or load call go on? Changes nothing (docs/BROKER.md section 4).

        Raises ``preempted`` for a call under a lease that was cut, named or recognised by its
        label, and ``preempting`` for a load while a forced notice runs. A call without a label
        and without a lease is never refused here.
        """
        lease = self.leases.get(lease_id) if lease_id is not None else self._cut_holder(caller)
        if lease is None:
            return
        if lease.phase == "preempted":
            raise self._gone(lease, releasing=False)
        notice = lease.preemption
        if loads and notice is not None and notice.forced:
            raise BrokerRefusal(
                "preempting",
                "This lease is about to end; nothing was loaded.",
                retry_after_s=RETRY_AFTER_S,
                lease_id=lease.id,
                preemption=notice,
            )

    def _cut_holder(self, caller: Caller) -> Lease | None:
        """The cut lease whose holder this caller is, as long as it has nothing newer."""
        if caller.label is None:
            return None
        mine = [
            x
            for x in self.leases.values()
            if self._policy.same_owner(x.actor, caller.actor) and self._vouches(caller.label, x)
        ]
        latest = max(mine, key=lambda x: (x.created_at, x.arrival), default=None)
        if latest is None or latest.phase != "preempted":
            return None
        if latest.preempt_mode == "requeue" and latest.successor_request is None:
            return None  # the holder left and said that the job is done; what follows is new
        if latest.preempt_mode != "requeue" and not self._cards_still_taken(latest):
            return None  # it never heard of tickets: once the reason has gone it may come back
        successor = self.requests.get(latest.successor_request or "")
        over = successor is not None and successor.phase in ("cancelled", "expired", "failed")
        return None if over else latest

    def _cards_still_taken(self, lease: Lease) -> bool:
        """Does whoever it was cut for wait still, or work there? At most ``cut_yield_s``."""
        asker = self.requests.get(lease.cut_for or "")
        if asker is None or self._clock.now() - (lease.ended_at or 0.0) >= self._limits.cut_yield_s:
            return False
        granted = self.leases.get(asker.lease_id or "")
        return asker.waiting or (granted is not None and granted.standing)

    def mark_delivered(self, lease_id: str) -> None:
        """The holder's open event stream has shown it the notice."""
        now = self._begin()
        lease = self.leases.get(lease_id)
        if lease is not None and lease.standing:
            self._deliver(lease, now)

    def preempt_by_hand(
        self, caller: Caller, lease_id: str, *, force_uncuttable: bool = False
    ) -> Lease:
        """An admin's decision, with the normal notice. The owner alone may force ``ask`` leases."""
        now = self._begin()
        self._need_admin(caller)
        if force_uncuttable and not caller.is_owner:
            raise BrokerRefusal(
                "owner_session_required", "Only the owner, at the panel, can force that."
            )
        lease = self.get_lease(lease_id)
        if not lease.standing:
            raise self._gone(lease, releasing=True)
        if lease.preempt_mode == "ask" and not force_uncuttable:
            raise BrokerRefusal("not_preemptible", "This lease's client did not opt in.")
        target = f"leases/{lease.id}"
        self._note(caller.actor, "broker.preempted_by_hand", target, tenant=lease.tenant)
        demand = LeaseDemand("manual", frozenset(lease.devices), True)
        self._apply_demand(lease, demand, now)
        self._schedule()
        return lease

    # -- presence, overrides, policy -------------------------------------------------------

    def presence(self, caller: Caller, present: bool, ttl_s: float = 90.0) -> str:
        now = self._begin()
        tenant = self._policy.identify(caller)
        known = self._presence.get(tenant)
        guessed = [t for t in self._presence if not self._policy.has_row(t)]
        if known is None and not self._policy.has_row(tenant) and len(guessed) >= MAX_GUESSED:
            del self._presence[guessed[0]]  # the oldest
        if present:
            self._presence[tenant] = _Presence(now, ttl_s)
        elif known is None:
            self._presence[tenant] = _Presence(None, 0.0)
        else:
            known.ttl_s = 0.0
        self._reclass_all()
        self._schedule()
        return tenant

    def present(self, tenant: str) -> bool | None:
        """``None``: the tenant never reported. Away only some minutes after the last sign."""
        known = self._presence.get(tenant)
        if known is None:
            return None
        if known.last_sign_at is None:
            return False
        lasts = max(known.ttl_s, self._limits.presence_away_after_s)
        return self._clock.now() < known.last_sign_at + lasts

    def _last_sign_at(self, tenant: str) -> float:
        """The last sign of a person is a use of the tenant's models, also after they left."""
        known = self._presence.get(tenant)
        never = float("-inf")
        return never if known is None or known.last_sign_at is None else known.last_sign_at

    def add_override(
        self,
        caller: Caller,
        kind: Literal["reserve_devices", "priority", "outrank_all", "pause_tenant"],
        *,
        devices: Iterable[int] = (),
        tenant: str | None = None,
        target: Mapping[str, Any] | None = None,
        target_tenants: Iterable[str] = (),
        priority: int | None = None,
        preempt: bool = False,
        from_wall: float | None = None,
        until_wall: float | None = None,
        for_s: float | None = None,
        client_ref: str | None = None,
        starts_in_s: float | None = None,
        count: int | None = None,
        class_keys: tuple[str, ...] = (),
        min_free_gib: float = 0.0,
        host_memory_gib: float | None = None,
    ) -> Override:
        """``target`` as in the contract; ``target["tenants"]`` goes to ``target_tenants``.

        ``count``, ``class_keys`` and ``min_free_gib`` instead of ``devices``: the cards are chosen
        here. With ``starts_in_s``, ``for_s`` runs from that start and not from now.
        """
        self._begin()
        self._expire_overrides()  # one that is over conflicts with nothing
        named = dict(target or {})
        tenants = tuple(named.pop("tenants", ())) or tuple(target_tenants)
        if kind == "pause_tenant" and "tenant" in named:
            tenants = (named.pop("tenant"),)
        self._may_override(caller, kind, tenants)
        if starts_in_s is not None:
            if from_wall is not None:
                raise _wrong("starts_in_s", "Give starts_in_s or from, not both.")
            from_wall = self._clock.wall() + starts_in_s
        until_wall = self._end_of(until_wall, for_s)
        if for_s is not None and starts_in_s is not None:
            until_wall = self._clock.wall() + starts_in_s + for_s
        if count is not None:
            if kind != "reserve_devices" or devices:
                raise _wrong("count", "is for a reservation that names no devices.")
            span = (from_wall or self._clock.wall(), until_wall)
            devices = self._cards_to_book(count, class_keys, min_free_gib, tenant, span)
        override = Override(
            id=self._new_id("ov_"),
            kind=kind,
            origin="panel" if caller.is_owner else "key",
            set_by=caller.actor,
            created_wall=self._clock.wall(),
            devices=tuple(sorted(set(devices))),
            tenant=tenant,
            target=named,
            target_tenants=tuple(dict.fromkeys(tenants)),
            priority=priority,
            preempt=preempt,
            from_wall=from_wall,
            until_wall=until_wall,
            client_ref=client_ref,
            host_memory_gib=host_memory_gib,
        )
        self._check_end(override)
        self._check_override(override)
        if len(self.overrides) >= MAX_OVERRIDES:
            raise BrokerRefusal(
                "queue_limit",
                f"{MAX_OVERRIDES} reservations and pauses stand already. End one first.",
                retry_after_s=QUEUE_RETRY_AFTER_S,
            )
        self.overrides[override.id] = override
        self._note_override(
            caller, "broker.override_set", override, None, _override_words(override)
        )
        self._override_changed(override)
        return override

    def patch_override(
        self,
        caller: Caller,
        override_id: str,
        *,
        until_wall: float | None | _Unset = UNSET,
        for_s: float | None = None,
        devices: Iterable[int] | None = None,
        preempt: bool | None = None,
    ) -> Override:
        """Change it in place: there is no moment in which somebody else could take the cards."""
        self._begin()
        self._expire_overrides()
        override = self._own_override(caller, override_id)
        after = replace(override)
        if for_s is not None or not isinstance(until_wall, _Unset):
            given = None if isinstance(until_wall, _Unset) else until_wall
            after.until_wall = self._end_of(given, for_s)
            if for_s is not None and after.until_wall is not None:
                # One that has not begun: from its start, as when it was made.
                after.until_wall += max(0.0, (after.from_wall or 0.0) - self._clock.wall())
            self._check_end(after)
        if devices is not None:
            after.devices = tuple(sorted(set(devices)))
        if preempt is not None:
            after.preempt = preempt
        self._check_override(after)
        old = _override_words(override)
        self.overrides[override_id] = after
        self._note_override(caller, "broker.override_changed", after, old, _override_words(after))
        self._override_changed(after)
        return after

    def clear_override(self, caller: Caller, override_id: str) -> Override:
        self._begin()
        override = self._own_override(caller, override_id)
        del self.overrides[override_id]
        old = _override_words(override)
        self._note_override(caller, "broker.override_cleared", override, old, None)
        self._override_changed(override)
        return override

    def policy_changed(self, caller: Caller, target: str, old: Any, new: Any) -> None:
        """The policy book was changed: classes of what stands and waits follow at once."""
        self._begin()
        action = "broker.policy_changed"
        if target.startswith("keys/"):
            action = "broker.key_policy_changed"
        whose = target.removeprefix("tenants/") if target.startswith("tenants/") else None
        self._note(caller.actor, action, target, old, new, tenant=whose)
        # Everybody reads this event: only what the contract lets a subject name goes in, and a
        # key's id is not part of that. The audit entry has the whole target.
        subject = target if target.startswith(PUBLIC_SUBJECTS) else ""
        self._events.append(EventNote("policy.changed", subject, None, {}))
        self._reclass_all()
        self._schedule()

    def key_revoked(self, actor: str) -> None:
        """Its waiting requests are cancelled; its leases stay until they end by themselves."""
        now = self._begin()
        for request in self._waiting():
            if request.actor == actor:
                self._cancel(request, "broker", now, "failed", "key_revoked")
        self._schedule()

    # -- for views -------------------------------------------------------------------------

    def may_act(self, caller: Caller, item: Lease | Request) -> bool:
        """May this caller renew, change, release or cancel it? (docs/BROKER.md section 10)"""
        return caller.is_admin or caller.is_owner or self._is_holder(caller, item)

    def waited_total_s(self, request_id: str) -> float:
        """Waiting of this ticket and of those it continues; aging runs on it."""
        return self._waited(self.get_request(request_id))

    def _waited(self, request: Request) -> float:
        until = self._clock.now() if request.ended_at is None else request.ended_at
        return request.waited_before_s + max(0.0, until - request.queued_at)

    def ready(self) -> tuple[bool, str | None]:
        """``settling`` does not stop grants on free, unclaimed cards."""
        if self.reading is None:
            return False, "starting"
        if not self._healthy(self._clock.now()):
            return False, "probe_unhealthy"
        if self._settling(self._clock.now()) is not None:
            return False, "settling"
        return True, None

    def queue(self) -> list[Request]:
        """Waiting requests, best rank first."""
        waiting = {r.id for r in self._waiting()}
        view = self._last_view
        if view is None or {w.id for w in view.wants if w.queued} != waiting:
            view = self._view(self._clock.now())
        if self._order is None or self._order[0] is not view:
            self._order = (view, [w.id for w in scheduler.ranked(view) if w.queued])
        return [self.requests[request_id] for request_id in self._order[1]]

    def model_times(self) -> list[tuple[Resident, float | None, float | None]]:
        """Per model of the last reading: ``(model, yields for being idle at, drained by)``.

        Broker time; ``None``: never, or no notice runs. A model under a lease goes with its lease.
        """
        now = self._clock.now()
        loose = {r.id for r in self._loose_residents()}
        rows: list[tuple[Resident, float | None, float | None]] = []
        for resident in sorted(self.reading.residents if self.reading else (), key=lambda r: r.id):
            model = self._model(resident, now)
            yields_at = model.yields_at if resident.id in loose else None
            rows.append((resident, yields_at, model.drain_until))
        return rows

    def aging(self, request_id: str) -> Literal["aged", "reserved"] | None:
        """What waiting has done for this request."""
        request = self.get_request(request_id)
        return scheduler.aging(self._limits, request.priority, self._waited(request))

    def estimate(self, request_id: str) -> tuple[float | None, str | None]:
        """``(seconds, quality)`` as of the last round. ``(None, None)``: nobody can say."""
        request = self.get_request(request_id)
        view = self._last_view
        want = next((w for w in view.wants if w.id == request_id), None) if view else None
        if view is None or want is None or not request.waiting or not view.healthy or want.paused:
            return None, None
        start = scheduler.estimate(view, want)
        if start is None:
            return None, None
        quality = "low"  # others are ahead, and they are not in this number
        if request.phase == "preparing":
            quality = "high"
        elif request.set_aside or self.queue()[0] is request:
            quality = "medium"
        return max(0.0, start - self._clock.now()), quality

    # -- time ------------------------------------------------------------------------------

    @property
    def _limits(self) -> Limits:
        return self._policy.limits

    def _begin(self) -> float:
        """Every call starts here, so that a gap is taken out before any time is compared."""
        self._clock.tick(self._limits.tick_s)
        return self._clock.now()

    def _settling(self, now: float) -> float | None:
        until = self._settling_until
        return until if until is not None and now < until else None

    def _healthy(self, now: float) -> bool:
        """Is there a reading to trust? In doubt nothing is granted."""
        return self._fresh(now) and self.occupancy.healthy

    def _fresh(self, now: float) -> bool:
        age = now - self._observed_at
        return self.reading is not None and age <= max(READING_STALE_S, 3 * self._limits.tick_s)

    # -- taking in a reading ---------------------------------------------------------------

    def _match_processes(self, lease: Lease, reading: Reading) -> None:
        """Pin each named pid to the program that has it now, once."""
        known = {pid for pid, _ in lease.processes}
        new = match_processes((p for p in lease.pids if p not in known), reading)
        lease.processes = tuple(sorted({*lease.processes, *new}))

    def _note_occupancy(self, before: Occupancy) -> None:
        for lease in self._standing_leases():
            mismatch = lease.id in self.occupancy.mismatched
            if mismatch and not lease.usage_mismatch:
                self._lease_event("lease.usage_mismatch", lease)
            lease.usage_mismatch = mismatch
        if not self.occupancy.healthy:
            return
        for d in sorted(set(self.occupancy.occupied) - set(before.occupied)):
            found = self.occupancy.occupied[d]
            data = {"devices": [d], "gib": found.gib}
            self._events.append(EventNote("device.occupied", f"devices/{d}", None, data))
        for d in sorted(set(before.occupied) - set(self.occupancy.occupied)):
            self._events.append(EventNote("device.free", f"devices/{d}", None, {"devices": [d]}))

    def _note_bare_cards(self, reading: Reading) -> None:
        if not self.occupancy.healthy:
            return
        leased = {d for lease in self._standing_leases() for d in lease.devices}
        used = leased | {d for r in reading.residents for d in r.devices}
        used |= {p.device for p in reading.processes or () if p.kind == "server"}
        for card in reading.cards:
            empty = card.index not in used and not self.occupancy.blocks(card.index)
            if empty and card.free_gib is not None:
                self._bare_gib[card.index] = card.free_gib

    def _forget_departed_models(self, reading: Reading, now: float) -> None:
        there = {r.id: r for r in reading.residents}
        for resident_id, since in list(self._unloading.items()):
            if resident_id not in there or now - since >= UNLOAD_RETRY_S:
                del self._unloading[resident_id]
        for resident_id in [r for r in self._drains if r not in there]:
            del self._drains[resident_id]
        for resident_id, (_, until) in list(self._restoring.items()):
            loading = resident_id in there and there[resident_id].loading
            if not loading and (resident_id in there or now >= until):
                del self._restoring[resident_id]
        for resident_id in there.keys() & set(self._displaced):
            if resident_id not in self._unloading:
                del self._displaced[resident_id]  # somebody loaded it again

    def still_here(self, resident_id: str) -> None:
        """An unload was not carried out: somebody began to use the model in the last moment."""
        self._unloading.pop(resident_id, None)
        self._displaced.pop(resident_id, None)

    def not_back(self, resident_id: str) -> None:
        """A restore came to nothing: its cards are free for others."""
        self._restoring.pop(resident_id, None)

    def _end_dead_holders(self, reading: Reading, now: float) -> None:
        """End a lease whose programs are gone, seen twice (docs/BROKER.md section 14).

        A program that merely holds no GPU memory at the moment is not gone: a commit charge, or
        a renewal since, proves it alive.
        """
        if reading.processes is None or not self.occupancy.healthy:
            return
        with_models = {r.lease_id for r in reading.residents}
        for lease in self._standing_leases():
            pids = {*lease.pids, *(pid for pid, _ in lease.processes)}
            alive = any(_belongs(p, lease) for p in reading.processes) or any(
                pid in reading.process_commit_gib for pid in pids
            )
            if lease.foreign or not lease.processes or alive or lease.id in with_models:
                self._gone_since.pop(lease.id, None)
                continue
            since = self._gone_since.get(lease.id)
            if since is None or lease.renewed_at > since:
                self._gone_since[lease.id] = now
            elif now - since >= HOLDER_GONE_S:
                self._end_lease(lease, "expired", "holder_gone", now)

    def _commit_of(self, lease: Lease) -> float:
        """Measured commit charge of a lease's programs and of the models under it."""
        if self.reading is None:
            return 0.0
        pids = {*lease.pids, *(pid for pid, _ in lease.processes)}
        used = sum(self.reading.process_commit_gib.get(pid, 0.0) for pid in sorted(pids))
        return used + sum(r.commit_gib for r in self.reading.residents if r.lease_id == lease.id)

    def _assess_memory(self, *, tell: bool = False) -> None:
        free = self.reading.commit_free_gib if self.reading is not None else None
        pairs = [
            (_declared_memory(lease), self._commit_of(lease)) for lease in self._standing_leases()
        ]
        before = self.memory.level
        self.memory = hostmem.assess(self._limits, free, pairs)
        level = self.memory.level
        if tell and level != before and level in ("low", "short", "critical"):
            data = {"level": level, "resource": "host_memory", "gib": free}
            self._events.append(EventNote("host_memory.low", "", None, data))

    def _tell_disks(self, reading: Reading) -> None:
        """An event when a disk gets low, and another when it gets critical. The next ones come
        after it has been clearly above the mark again, not each time it crosses it."""
        for name, free in reading.disks().items():
            level = hostmem.disk_level(self._limits, free)
            told = self._disks_told.get(name)
            if level == "critical" and told != "critical" or level == "low" and told is None:
                self._disks_told[name] = level
                data = {"level": level, "resource": name, "gib": free}
                self._events.append(EventNote("disk.low", "", None, data))
            elif free is not None and free > self._limits.disk_low_gib * DISK_AGAIN:
                self._disks_told.pop(name, None)

    # -- classes ---------------------------------------------------------------------------

    def _reclass_all(self) -> None:
        for lease in self._standing_leases():
            self._reclass_lease(lease)
        for request in self._waiting():
            self._reclass_request(request)

    def _reclass_lease(self, lease: Lease) -> None:
        self._follow_window(lease)
        lease.preempt_mode = self._preempt_mode(lease.tenant, lease.spec)
        self._reclass(lease, request_id=lease.request_id, lease_id=lease.id)

    def _follow_window(self, lease: Lease) -> None:
        """The tail of a lease granted in a window is counted from the window's end."""
        if lease.window_until is None:
            return
        now = self._clock.now()
        window = self._policy.window(lease.tenant, self._clock.wall())
        if window is not None:
            lease.window_until = now + window.tail_s
        elif now >= lease.window_until:
            lease.window_until = None

    def _reclass_request(self, request: Request) -> None:
        if self._reclass(request, request_id=request.id, lease_id=None) and request.waiting:
            self._request_event("request.updated", request)

    def _reclass(
        self, item: Lease | Request, *, request_id: str | None, lease_id: str | None
    ) -> bool:
        """The effective class, steps 1 to 5 of docs/BROKER.md section 2. ``True``: it changed."""
        before = item.priority
        override = self._override_for("priority", item.tenant, request_id, lease_id)
        if isinstance(item, Lease) and item.foreign:
            # As it was sent, unless the owner wants ceilings for old callers too.
            sent = self._policy.effective(
                Caller(item.actor),
                item.tenant,
                item.priority_requested,
                present=self.present,
                vt2=False,
            )
            item.priority, item.clamped_by = sent.priority, sent.clamped_by
        else:
            effective = self._policy.effective(
                Caller(item.actor),
                item.tenant,
                item.spec.priority,
                on_behalf_of=item.spec.on_behalf_of,
                present=self.present,
                # Who makes others leave does so within its ceiling, however it asked.
                vt2=item.spec.vt2 or (isinstance(item, Request) and item.stand_in is not None),
            )
            item.priority_requested = effective.requested
            item.priority, item.clamped_by = effective.priority, effective.clamped_by
        if override is not None and override.priority is not None:
            item.priority, item.clamped_by = override.priority, None
        return item.priority != before

    def _preempt_mode(self, tenant: str, spec: Spec) -> PreemptMode:
        if spec.accepts_preemption:
            return "requeue"
        # A tenant that was only guessed from a label never said "notified".
        if self._policy.tenant(tenant).opt_in_only or not self._policy.has_row(tenant):
            return "ask"
        return "unload" if spec.vacate_url and spec.model_ids else "ask"

    def _window(self, tenant: str, priority: int) -> Window | None:
        """The open window in which this class 3 work counts as class 2."""
        if priority != BACKGROUND:
            return None
        return self._policy.window(tenant, self._clock.wall())

    def _override_for(
        self, kind: str, tenant: str, request_id: str | None, lease_id: str | None
    ) -> Override | None:
        """The newest active override of this kind that names the tenant, request or lease."""
        wall = self._clock.wall()
        names = {"tenant": tenant, "request_id": request_id, "lease_id": lease_id}
        found = [
            o
            for o in self.overrides.values()
            if o.kind == kind
            and o.active(wall)
            and any(names.get(what) == whom for what, whom in o.target.items())
        ]
        return max(found, key=lambda o: (o.created_wall, o.id), default=None)

    # -- the view for the scheduler --------------------------------------------------------

    def _view(
        self,
        now: float,
        arriving: Request | None = None,
        *,
        may_nudge: bool = True,
        without: Collection[str] = (),
    ) -> View:
        """The moment, in the scheduler's words."""
        self._assess_memory()
        healthy = self._healthy(now)
        if healthy:
            self._note_impossible()
        wants = [self._want(r) for r in self._waiting() if r.id not in without]
        if arriving is not None and arriving.id not in self.requests:
            wants.append(replace(self._want(arriving), queued=False, may_nudge=may_nudge))
        residents = self._loose_residents()
        wall = self._clock.wall()
        granted_to = {t for grants in self._class3_grants.values() for t in grants}
        windows = {w.tenants for t in granted_to if (w := self._policy.window(t, wall))}
        cooldown = self._limits.restore_cooldown_s
        return View(
            now=now,
            limits=self._limits,
            memory=self.memory,
            occupancy=self.occupancy,
            cards=self._card_views(now, residents),
            holders={x.id: self._holder(x, now) for x in self._standing_leases()},
            models={r.id: self._model(r, now) for r in residents},
            wants=tuple(wants),
            windows=tuple(scheduler.OpenWindow(t) for t in sorted(windows, key=sorted)),
            class3_grants=self._class3_grants,
            displaced=tuple(
                scheduler.Displaced(i, d.gib, d.priority, d.commit_gib, d.evicted_at + cooldown)
                for i, d in sorted(self._displaced.items())
            ),
            pauses=self._pauses(),
            restoring=bool(self._restoring),
            settling_until=self._settling(now),
            memory_measured=self._reading_no > self._memory_touched,
            healthy=healthy,
        )

    def _want(self, request: Request) -> scheduler.Want:
        window = self._policy.window(request.tenant, self._clock.wall())
        now = self._clock.now()
        behind = request.behind_until is not None and now < request.behind_until
        who = (request.tenant, request.id, None)
        return scheduler.Want(
            request.id,
            request.tenant,
            request.priority,
            _place_at(request),
            request.queued_at,
            self._waited(request),
            request.spec,
            outranks=self._override_for("outrank_all", *who) is not None,
            label=clean_label(request.owner_label),
            window=window.tenants if window else None,
            behind=request.behind if behind else None,
            kept=frozenset(d for d, kept in self._kept.items() if self._kept_for(request, kept)),
            paused=self._paused_everywhere(request),
            dormant=request.dormant,
            dormant_until=request.dormant_until,
            memory_floor_gib=request.memory_floor_gib,
            impossible=self._possible.get(request.id) is not None,
            retry_at=request.retry_at,
            arrival=request.arrival,
        )

    def _kept_for(self, request: Request, kept: _Kept) -> bool:
        same_family = _family(_holder_name(request)) == kept.family
        return same_family and self._policy.same_owner(kept.actor, request.actor)

    def _pauses(self) -> tuple[scheduler.Pause, ...]:
        wall, now = self._clock.wall(), self._clock.now()
        return tuple(
            scheduler.Pause(
                frozenset(o.target_tenants),
                frozenset(o.devices),
                o.preempt,
                None if o.until_wall is None else now + (o.until_wall - wall),
            )
            for o in sorted(self.overrides.values(), key=lambda o: o.id)
            if o.kind == "pause_tenant" and o.active(wall) and o.target_tenants
        )

    def _paused_everywhere(self, request: Request) -> bool:
        if self._override_for("pause_tenant", request.tenant, request.id, None) is not None:
            return True
        return any(request.tenant in p.tenants and not p.devices for p in self._pauses())

    def _note_impossible(self) -> None:
        """Check every waiting request against the machine, once per set of cards."""
        assert self.reading is not None
        now = self._clock.now()
        machine = tuple(sorted((c.index, c.class_key, c.total_gib) for c in self.reading.cards))
        since = self._possible
        if machine != self._possible_on:
            self._possible, self._possible_on = {}, machine
        for request in self._waiting():
            if request.id not in self._possible:
                claims = scheduler.required(request.spec)
                fits = scheduler.satisfiable(self.reading.cards, claims)
                self._possible[request.id] = None if fits else since.get(request.id) or now

    def _holder(self, lease: Lease, now: float) -> scheduler.Holder:
        window = self._window(lease.tenant, lease.priority)
        turn_s = window.turn_s if window else None
        limits = self._limits
        who = (lease.tenant, lease.request_id, lease.id)
        notice = lease.preemption
        return scheduler.Holder(
            id=lease.id,
            tenant=lease.tenant,
            priority=lease.priority,
            devices=lease.devices,
            mode=lease.preempt_mode,
            created_at=lease.created_at,
            leaves_at=notice.deadline_at if notice else self._would_leave_at(lease, now),
            outranks=self._override_for("outrank_all", *who) is not None,
            window=self._window_of(lease),
            notice=notice,
            can_shrink=lease.spec.can_shrink,
            can_ask=bool(lease.spec.vacate_url) and now >= self._ask_again_at.get(lease.id, now),
            guard_until=lease.guard_until,
            guard_strong=lease.guard_strong,
            min_runtime_s=self._policy.tenant(lease.tenant).min_runtime_s(limits),
            turn_until=lease.turn_until,
            limit_until=self._limit_until(lease.tenant, now),
            term_over=self._term_over(lease, now),
            turn_over=turn_s is not None and now - lease.created_at > turn_s,
            lost_s=now - (lease.checkpoint_at or lease.created_at),
            done_at=_done_at(lease),
            commit_gib=self._commit_of(lease),
            declared_gib=_declared_memory(lease),
            missing=_missing_claims(lease),
            pids=lease.pids,
            arrival=lease.arrival,
        )

    def _would_leave_at(self, lease: Lease, now: float) -> float:
        """If a notice started now."""
        asked_to_vacate = lease.spec.vacate_url and lease.preempt_mode != "requeue"
        wait = 0.0 if asked_to_vacate else self._limits.notice_delivery_s
        return now + wait + self._grace(lease)

    def _term_over(self, lease: Lease, now: float) -> bool:
        term = {
            REQUESTED: self._limits.term_class2_s,
            BACKGROUND: self._limits.term_class3_s,
        }.get(lease.priority)
        held = lease.term_used_s + now - lease.term_started_at
        return term is not None and lease.spec.vt2 and held >= term

    def _limit_until(self, tenant: str, now: float) -> float | None:
        """Until when class 2 may not cut this tenant again; ``None``: it may."""
        cuts = sorted(at for at in self._cuts.get(tenant, {}).values() if now - at < HOUR_S)
        limit = int(self._limits.preempt_limit_per_hour)
        if len(cuts) < limit:
            return None
        return (cuts[len(cuts) - limit] if limit else now) + HOUR_S

    def _loose_residents(self) -> list[Resident]:
        """Models that no standing lease covers on every card they are on."""
        out = []
        for resident in sorted(self.reading.residents if self.reading else (), key=lambda r: r.id):
            cards = set(resident.devices)
            covered = any(
                cards <= set(x.devices)
                and (x.id == resident.lease_id or resident.id in x.spec.model_ids)
                for x in self._standing_leases()
            )
            if not covered:
                out.append(resident)
        return out

    def _model(self, resident: Resident, now: float) -> scheduler.Model:
        """Docs/BROKER.md section 6: whose it is, how it counts, and when it yields."""
        limits = self._limits
        name = resident.tenant or SERVER_TENANT
        policy = self._policy.tenant(name)
        present = self.present(name) is True
        priority = resident.priority
        if policy.idle_priority is not None and not (resident.busy or present):
            priority = policy.idle_priority
        by_class = {
            INTERACTIVE: limits.idle_yield_class1_s,
            REQUESTED: limits.idle_yield_class2_s,
            BACKGROUND: limits.idle_yield_class3_s,
        }
        own_time = policy.evict_after_s
        after = by_class[priority] if isinstance(own_time, _Unset) else own_time
        if resident.pinned:
            after = limits.pinned_idle_evict_after_s
        last_used = max(resident.last_used_at, resident.ready_at, self._last_sign_at(name))
        if present:
            last_used = now
        drain = self._drains.get(resident.id)
        return scheduler.Model(
            id=resident.id,
            tenant=name,
            priority=priority,
            devices=resident.devices,
            ready_at=resident.ready_at,
            busy=resident.busy,
            present=present,
            pinned=resident.pinned,
            stay_until=resident.ready_at + limits.resident_min_stay_s,
            yields_at=None if after is None else last_used + after,
            by_timer=isinstance(own_time, int | float),
            own_time_until=last_used + own_time if isinstance(own_time, int | float) else None,
            keeps_its_time=priority == INTERACTIVE or not isinstance(own_time, _Unset),
            moves_for=self._moves_for(resident),
            protected_use=resident.protected_use,
            ends_at=last_used + resident.ttl_s if resident.ttl_s and not resident.busy else None,
            drain_until=drain.deadline_at if drain else None,
            unloading=resident.id in self._unloading,
            commit_gib=resident.commit_gib,
            gib=resident.gib,
        )

    def _moves_for(self, resident: Resident) -> frozenset[str] | None:
        """By who loaded it, or who uses it: either is enough."""
        by_loader = self._policy.movers_of(resident.loaded_for)
        return by_loader if by_loader is not None else self._policy.movers_of(resident.tenant)

    def _card_views(self, now: float, residents: list[Resident]) -> dict[int, scheduler.CardView]:
        reading = self.reading
        if reading is None:
            return {}
        reserved = self._reservations()
        restoring = {d: until for cards, until in self._restoring.values() for d in cards}
        out = {}
        for card in sorted(reading.cards, key=lambda c: c.index):
            d = card.index
            here = tuple(p for p in reading.processes or () if p.device == d)
            holders = tuple(x.id for x in self._standing_leases() if d in x.devices)
            models = tuple(r.id for r in residents if d in r.devices)
            reading_no, touched_at = self._touched.get(d, (-1, 0.0))
            unmeasured = reading_no >= self._reading_no
            # Memory of a model process that no model accounts for: it is still leaving, or it
            # is something we do not understand. Neither is a free card.
            ours = sum(p.gib for p in here if p.kind == "server") * 1024.0
            lingering = not models and ours > self._limits.leftover_mib
            recent = reading_no >= 0 and now - touched_at < CLEARING_S
            out[d] = scheduler.CardView(
                index=d,
                class_key=card.class_key,
                total_gib=card.total_gib,
                free_gib=card.free_gib,
                bare_gib=self._bare_gib.get(d, card.total_gib),
                holders=holders,
                models=models,
                processes=here,
                reservation=reserved.get(d),
                clearing=unmeasured or (lingering and recent),
                stuck=lingering and not recent and not unmeasured,
                restoring_until=restoring.get(d),
                kept_until=self._kept[d].until if d in self._kept and not holders else None,
            )
        return out

    def _reservations(self) -> dict[int, scheduler.Reservation]:
        wall, now = self._clock.wall(), self._clock.now()
        out = {}
        for o in sorted(self.overrides.values(), key=lambda o: o.id):
            if o.kind != "reserve_devices" or not o.active(wall):
                continue
            until = None if o.until_wall is None else now + (o.until_wall - wall)
            whose = None if o.tenant == OWNER else o.tenant
            for d in o.devices:
                by_owner = o.origin == "panel"
                out[d] = scheduler.Reservation(o.id, whose, o.preempt, until, by_owner)
        return out

    # -- one round -------------------------------------------------------------------------

    def _schedule(
        self, arriving: Request | None = None, *, may_nudge: bool = True
    ) -> Verdict | None:
        """Decide once and apply it. Returns the verdict on ``arriving``."""
        now = self._clock.now()
        self._asking = arriving
        view = self._view(now, arriving, may_nudge=may_nudge)
        found = scheduler.decide(view)
        self._last_view = view
        self._last_holds = dict(found.holds)
        if view.healthy:
            self._settle_notices(found, now)
            self._settle_models(found, now)
        else:
            self._drop_orphaned_notices()
        for want in view.wants:
            verdict = found.verdicts[want.id]
            request = arriving if arriving and arriving.id == want.id else self.requests[want.id]
            if verdict.outcome == "grant" and request.stand_in is not None:
                self._hold_ready(request, verdict, now)
            elif verdict.outcome == "grant":
                self._grant(request, verdict, now, direct=request is arriving)
            elif want.queued:
                self._note_waiting(request, verdict, healthy=view.healthy)
        for lease_id, placement in found.grown.items():
            self._grow(self.leases[lease_id], placement)
        for resident_id in found.restore:
            self._restore_model(resident_id, now)
        self._assess_memory()  # as it is with this round's grants, for whoever looks
        return found.verdicts[arriving.id] if arriving is not None else None

    def _note_waiting(self, request: Request, verdict: Verdict, *, healthy: bool) -> None:
        request.blocked_by = [self._block_words(b) for b in verdict.blocked]
        if not healthy:
            return  # a broken reading changes no plan; it only stops everything
        if verdict.outcome == "wait":
            self._note_behind(request, verdict, self._clock.now())
        request.ready = False
        why = tuple(sorted({b.code for b in verdict.blocked}))
        if self._why.get(request.id) != why:
            self._why[request.id] = why
            cards = {d for b in verdict.blocked for d in b.devices}
            self._decide("wait", why[0] if why else "unknown", request, cards, codes=list(why))
        preparing = verdict.outcome == "prepare"
        request.plan = dict(verdict.placement) if preparing else None
        request.set_aside = verdict.set_aside
        phase: RequestPhase = "preparing" if preparing else "queued"
        if request.phase != phase:
            request.phase = phase
            self._request_event("request.updated", request)

    def _note_behind(self, request: Request, verdict: Verdict, now: float) -> None:
        if request.priority != INTERACTIVE:
            return
        cards: dict[str, set[int]] = {}
        for block in verdict.blocked:
            cards.setdefault(block.code, set()).update(block.devices)
        behind = [
            ("model", r.id)
            for r in self._loose_residents()
            if set(r.devices) & cards.get("resident_protected", set())
        ] + [
            ("lease", x.id)
            for x in self._standing_leases()
            if x.preempt_mode == "ask" and set(x.devices) & cards.get("held", set())
        ]
        for kind, name in behind:
            key = (request.tenant, kind, name)
            since, last = self._behind.get(key, (now, now))
            self._behind[key] = (since if now - last <= BEHIND_GAP_S else now, now)

    def long_waits(self, at_least_s: float) -> list[tuple[str, str, str, float]]:
        """``(tenant, "model" | "lease", id, seconds)``: class 1 work that has waited this long for
        something nobody but its own program or the owner may move."""
        now = self._clock.now()
        return [
            (*key, now - since)
            for key, (since, last) in sorted(self._behind.items())
            if last - since >= at_least_s and now - last <= BEHIND_GAP_S
        ]

    def _block_words(self, block: Block) -> dict[str, Any]:
        """One entry of ``blocked_by`` in the contract's words."""
        out: dict[str, Any] = {"code": block.code}
        if block.devices:
            out["devices"] = list(block.devices)
        if block.tenant is not None:
            out["tenant"] = block.tenant
            out["priority"] = block.priority
        if block.until is not None:
            out["until"] = round(self._clock.to_wall(block.until), 3)
            out["until_in_s"] = round(max(0.0, block.until - self._clock.now()), 3)
        return out

    def _grant(self, request: Request, verdict: Verdict, now: float, *, direct: bool) -> None:
        spec = request.spec
        window = self._any_window(verdict) if verdict.in_turn else None
        turn_s = (window.turn_s if window else None) or self._limits.term_class3_s
        lease = Lease(
            id=self._new_id("ls_"),
            spec=spec,
            actor=request.actor,
            tenant=request.tenant,
            priority_requested=request.priority_requested,
            priority=request.priority,
            clamped_by=request.clamped_by,
            placement=dict(verdict.placement),
            created_at=now,
            renewed_at=now,
            requested_at=request.created_at,
            preempt_mode=self._preempt_mode(request.tenant, spec),
            phase="active" if direct else "pending_claim",
            pids=spec.pids,
            request_id=request.id if request.id in self.requests else None,
            predecessor_lease=request.predecessor_lease,
            term_used_s=request.term_used_s,
            term_started_at=now,
            claim_missed=request.claim_missed,
            claims_missed=request.claims_missed,
            claimed_at=now if direct else None,
            turn_until=now + turn_s if verdict.in_turn else None,
            load_failures=request.load_failures,
            memory_floor_gib=request.memory_floor_gib,
            arrival=request.arrival,
            owner_label=request.owner_label,
            matched_by=request.matched_by,
            waited_before_s=self._waited(request),
        )
        own_window = self._policy.window(lease.tenant, self._clock.wall())
        if own_window is not None and lease.priority == BACKGROUND:
            lease.window_tenants = tuple(sorted(own_window.tenants))
            lease.window_until = now + own_window.tail_s
        self._unkeep(lease.devices)
        if self.reading is not None:
            self._match_processes(lease, self.reading)
        self.leases[lease.id] = lease
        if lease.priority == BACKGROUND:
            for d in lease.devices:
                self._class3_grants.setdefault(d, {})[lease.tenant] = now
        request.phase = "granted"
        request.lease_id = lease.id
        request.ended_at = now
        request.plan = None
        request.set_aside = ()
        request.blocked_by = []
        self._effects.append(
            GrantLease(
                lease.id,
                lease.tenant,
                spec.holder or lease.tenant,
                lease.devices,
                lease.priority,
                spec.ttl_s,
                spec,
            )
        )
        rule = "turn" if verdict.in_turn else ("free" if direct else "in_order")
        self._why.pop(request.id, None)
        self._decide("grant", rule, lease, lease.devices, waited_s=self._waited(request))
        if direct:
            self._lease_event("lease.granted", lease)
        else:
            claim = {"request_id": request.id, "claim_in_s": self._limits.claim_s}
            self._lease_event("lease.granted", lease, **claim)

    def _any_window(self, verdict: Verdict) -> Window | None:
        """The open window whose tenants had these cards before."""
        wall = self._clock.wall()
        for d in sorted({d for cards in verdict.placement.values() for d in cards}):
            for tenant in sorted(self._class3_grants.get(d, {})):
                window = self._policy.window(tenant, wall)
                if window is not None:
                    return window
        return None

    def _grow(self, lease: Lease, placement: Mapping[str, tuple[int, ...]]) -> None:
        lease.placement.update(placement)
        self._effects.append(ShrinkLease(lease.id, lease.devices))
        self._lease_event("lease.grown", lease)

    # -- notices to leases -----------------------------------------------------------------

    def _settle_notices(self, found: Round, now: float) -> None:
        """Make the running notices match what this round needs."""
        for lease in self._standing_leases():
            demand, notice = found.leases.get(lease.id), lease.preemption
            if notice is not None and notice.reason_code == "manual":
                continue  # a person decided; no request can take that back
            if demand is not None:
                self._apply_demand(lease, demand, now)
            elif notice is not None and not _asked_for_no_ticket(notice):
                self._withdraw(lease, now)

    def _apply_demand(self, lease: Lease, demand: LeaseDemand, now: float) -> None:
        """Start a notice, or let the running one serve this demand too."""
        notice = lease.preemption
        if notice is not None:
            asks_more = demand.reason_code == "host_memory" and notice.resource == "gpu"
            covered = demand.devices <= set(notice.devices) and not asks_more
            if demand.forced == notice.forced and covered:
                self._update_notice(lease, notice, demand)
                return
            # Another kind of notice, or more to give: the holder gets its full grace for it.
            self._withdraw(lease, now, cool_down=False)
        self._start_notice(lease, demand, now)

    def _drop_orphaned_notices(self) -> None:
        """Without a reading no plan can be checked: keep notices whose request still waits."""
        now = self._clock.now()
        waiting = {r.id for r in self._waiting()}
        for lease in self._standing_leases():
            notice = lease.preemption
            if notice and notice.for_request is not None and notice.for_request not in waiting:
                self._withdraw(lease, now)
        for resident_id, drain in sorted(self._drains.items()):
            asker = drain.demand.for_request
            if asker is None or asker not in waiting:
                del self._drains[resident_id]
                self._effects.append(UndrainResident(resident_id))
                self._decide("undrain", "not_needed", None)

    def _grace(self, lease: Lease, demand: LeaseDemand | None = None) -> float:
        limits = self._limits
        asked = demand is not None and not demand.forced and demand.reason_code != "term_ended"
        if (lease.preempt_mode != "requeue" or asked) and lease.spec.vacate_url:
            return limits.grace_max_s  # the vt.1 vacate request and its full window
        wanted = lease.spec.grace_s if lease.spec.grace_s is not None else limits.grace_default_s
        return min(max(wanted, limits.grace_min_s), limits.grace_max_s)

    def _start_notice(self, lease: Lease, demand: LeaseDemand, now: float) -> None:
        grace = self._grace(lease, demand)
        by_request = bool(lease.spec.vacate_url) and (
            lease.preempt_mode != "requeue" or (not demand.forced and demand.for_request is None)
        )
        # The vacate request is the delivery; other holders have a moment to come and see it.
        wait = 0.0 if by_request else self._limits.notice_delivery_s
        lease.notice_seq += 1
        lease.preemption = notice = Preemption(
            id=self._new_id("pr_"),
            reason_code=demand.reason_code,
            resource="host_memory" if demand.reason_code == "host_memory" else "gpu",
            devices=tuple(sorted(demand.devices)),
            by_priority=demand.by_priority,
            for_request=demand.for_request,
            started_at=now,
            deadline_at=now + wait + grace,
            forced=demand.forced,
            seq=lease.notice_seq,
            delivered_at=now if by_request else None,
            grace_s=grace,
        )
        lease.phase = "preempting"
        # A guard stays, for whoever may not pass it: this notice may be withdrawn again.
        if notice.resource == "host_memory":
            self._note_memory_use(lease)
        self._count_cut(lease, notice)
        if by_request:
            self._send_vacate_request(lease, notice, grace)
        self._decide(
            "notice",
            notice.reason_code,
            self.requests.get(notice.for_request or ""),
            notice.devices,
            displaced=(_as_displaced(lease),),
            forced=notice.forced,
            by_priority=notice.by_priority,
            deadline_in_s=notice.deadline_at - now,
        )
        self._notice_event(lease, notice)

    def _send_vacate_request(self, lease: Lease, notice: Preemption, grace: float) -> None:
        if not lease.spec.vacate_url:
            return
        request = self.requests.get(notice.for_request or "")
        requester = request.tenant if request is not None else SERVER_TENANT
        by = notice.by_priority or INTERACTIVE
        self._effects.append(AskToVacate(lease.id, notice.devices, requester, by, grace))

    def _deliver(self, lease: Lease, now: float) -> None:
        """The holder knows: its grace runs from now, and never ends later than announced."""
        notice = lease.preemption
        if notice is None or notice.delivered_at is not None:
            return
        notice.delivered_at = now
        deadline = now + notice.grace_s
        if deadline < notice.deadline_at:
            notice.deadline_at = deadline
            self._worsen(lease, notice)

    def _worsen(self, lease: Lease, notice: Preemption) -> None:
        """Something the holder may have read already has changed: say it again."""
        lease.notice_seq += 1
        notice.seq = lease.notice_seq
        self._notice_event(lease, notice)

    def _notice_event(self, lease: Lease, notice: Preemption) -> None:
        self._lease_event(
            "lease.preempt_notice",
            lease,
            devices=list(notice.devices),
            resource=notice.resource,
            reason_code=notice.reason_code,
            by_priority=notice.by_priority,
            deadline_in_s=round(max(0.0, notice.deadline_at - self._clock.now()), 3),
            forced=notice.forced,
            seq=notice.seq,
        )

    def _update_notice(self, lease: Lease, notice: Preemption, demand: LeaseDemand) -> None:
        """The same notice, now for somebody else or for fewer cards. Its deadline stands."""
        fewer = set(demand.devices) != set(notice.devices)
        notice.reason_code = demand.reason_code
        notice.resource = "host_memory" if demand.reason_code == "host_memory" else "gpu"
        notice.devices = tuple(sorted(demand.devices))
        notice.by_priority = demand.by_priority
        notice.for_request = demand.for_request
        self._count_cut(lease, notice)
        if fewer:
            self._worsen(lease, notice)

    def _withdraw(self, lease: Lease, now: float, *, cool_down: bool = True) -> None:
        """Nobody needs the cards any more: the lease goes on as if nothing had been."""
        notice = lease.preemption
        if notice is None:
            return
        lease.preemption = None
        lease.phase = "active" if lease.claimed_at is not None else "pending_claim"
        self._decide("withdraw", notice.reason_code, None, displaced=(_as_displaced(lease),))
        self._cuts.get(lease.tenant, {}).pop(notice.id, None)
        self._memory_use.pop(lease.id, None)
        if cool_down and not notice.forced and notice.reason_code != "term_ended":
            self._ask_again_at[lease.id] = now + self._limits.grace_max_s

    def _note_memory_use(self, lease: Lease) -> None:
        """The most it uses while it is on its way out: what its successor will need again."""
        used = max(self._memory_use.get(lease.id, 0.0), self._commit_of(lease))
        self._memory_use[lease.id] = used

    def _count_cut(self, lease: Lease, notice: Preemption) -> None:
        """Class 2 may cut the same tenant only so often (``preempt_limit_per_hour``)."""
        cuts = self._cuts.setdefault(lease.tenant, {})
        by_class2 = notice.reason_code == "higher_priority" and notice.by_priority == REQUESTED
        if notice.forced and by_class2:
            cuts.setdefault(notice.id, notice.started_at)
        else:
            cuts.pop(notice.id, None)

    def _enforce_deadlines(self, now: float) -> bool:
        """Runs right after a round, so every notice still here is still needed."""
        ended = False
        for lease in self._standing_leases():
            notice = lease.preemption
            if notice is None or now < notice.deadline_at:
                continue
            if notice.forced:
                if self._may_force(lease, notice, now):
                    self._force_end(lease, now)
                    ended = True
            elif notice.reason_code != "term_ended":
                self._withdraw(lease, now)  # the vt.1 window is over; the lease goes on
        for resident_id, drain in sorted(self._drains.items()):
            if now >= drain.deadline_at and self._healthy(now):
                self._unload_model(resident_id, drain.demand, now, forced=True)
                ended = True
        return ended

    def _may_force(self, lease: Lease, notice: Preemption, now: float) -> bool:
        if lease.unconfirmed and self._settling(now) is not None:
            return False  # its holder may not know yet that the server is back
        by_owner = notice.reason_code == "owner_override" and notice.for_request is None
        if by_owner or notice.reason_code in ("manual", "reservation"):
            return True
        if notice.reason_code == "host_memory" and notice.for_request is None:
            return self._fresh(now) and self.memory.level == "critical"
        return self._healthy(now)

    def _force_end(self, lease: Lease, now: float) -> None:
        requeue = lease.preempt_mode == "requeue"
        self._end_lease(
            lease, "preempted", "preempted", now, requeue=requeue, forced=True, overdue=True
        )

    # -- models without a lease ------------------------------------------------------------

    def _settle_models(self, found: Round, now: float) -> None:
        residents = {r.id: r for r in self._loose_residents()}
        for resident_id, demand in sorted(found.models.items()):
            resident = residents[resident_id]
            if resident_id in self._unloading or self._settling(now) is not None:
                continue
            if not resident.busy:
                self._unload_model(resident_id, demand, now, forced=False)
            elif resident_id in self._drains:
                self._drains[resident_id].demand = demand
            else:
                self._drain_model(resident, demand, now)
        for resident_id in [r for r in sorted(self._drains) if r not in found.models]:
            del self._drains[resident_id]
            back = residents.get(resident_id)
            self._decide("undrain", "not_needed", None, displaced=_as_displaced_model(back))
            self._effects.append(UndrainResident(resident_id))

    def _drain_model(self, resident: Resident, demand: ModelDemand, now: float) -> None:
        grace = self._limits.grace_default_s
        self._drains[resident.id] = _Drain(now + grace, demand)
        self._effects.append(DrainResident(resident.id, grace))
        self._decide(
            "drain",
            demand.reason,
            self._asker(demand.for_request),
            resident.devices,
            displaced=_as_displaced_model(resident),
            by_priority=demand.by_priority,
            deadline_in_s=grace,
        )
        self._resident_event("resident.evict_notice", resident, demand, deadline_in_s=grace)

    def _unload_model(
        self, resident_id: str, demand: ModelDemand, now: float, *, forced: bool
    ) -> None:
        drained = self._drains.pop(resident_id, None) is not None
        residents = self.reading.residents if self.reading is not None else ()
        resident = next((r for r in residents if r.id == resident_id), None)
        if resident is None:
            return
        self._unloading[resident_id] = now
        self._touch(resident.devices, now)
        self._memory_touched = self._reading_no
        if demand.restore or drained:  # somebody was using it: it comes back as it was
            self._displaced[resident_id] = _Displaced(
                {d: resident.gib.get(d, 0.0) for d in resident.devices},
                resident.priority,
                resident.commit_gib,
                now,
                resident.tenant,
            )
        by, ref = demand.by_priority, self._new_id("dc_")
        self._effects.append(
            UnloadResident(resident_id, resident.devices, forced, demand.reason, by, ref)
        )
        self._decide(
            "unload",
            demand.reason,
            self._asker(demand.for_request),
            resident.devices,
            displaced=_as_displaced_model(resident),
            forced=forced,
            by_priority=demand.by_priority,
            ref=ref,
            comes_back=resident_id in self._displaced,
        )
        if demand.outranked or demand.reason == "force":
            # A closed set of fields: never the model's id.
            self._note(
                "broker",
                "broker.forced_unload",
                f"devices/{resident.devices[0]}",
                old={"priority": resident.priority, "devices": list(resident.devices)},
                new={
                    "reason_code": demand.reason,
                    "by_priority": demand.by_priority,
                    "for_request": demand.for_request,
                    "forced": forced,
                },
                tenant=resident.tenant,
            )
        self._resident_event("resident.evicted", resident, demand, forced=forced)

    def _restore_model(self, resident_id: str, now: float) -> None:
        """Once. If it fails, the model comes back with its next request."""
        gone = self._displaced.pop(resident_id)
        cards = tuple(sorted(gone.gib))
        back: dict[str, Any] = {"what": "model", "tenant": gone.tenant, "priority": gone.priority}
        back["devices"] = list(cards)
        self._decide("restore", "card_free", None, cards, displaced=(back,), priority=gone.priority)
        self._restoring[resident_id] = (cards, now + RESTORE_LOAD_S)
        self._effects.append(RestoreResident(resident_id, cards))

    # -- the ends of leases and requests ---------------------------------------------------

    def _end_lease(
        self,
        lease: Lease,
        phase: LeasePhase,
        reason: str,
        now: float,
        *,
        in_book: bool = True,
        requeue: bool = False,
        forced: bool = False,
        overdue: bool = False,
    ) -> None:
        """The one way a lease ends. ``in_book=False``: the lease book does not have it."""
        notice = lease.preemption
        lease.preemption = None
        lease.guard_until = None
        lease.phase = phase
        lease.end_reason = reason
        lease.ended_at = now
        lease.cut_for = notice.for_request if notice is not None else None
        ref = self._new_id("dc_") if in_book else None
        self._decide(
            "end",
            reason,
            lease,
            lease.devices,
            held_s=now - lease.created_at,
            forced=forced,
            because=notice.reason_code if notice is not None else None,
            for_request=notice.for_request if notice is not None else None,
            ref=ref,
        )
        self._touch(lease.devices, now)
        self._memory_touched = self._reading_no
        self._owe_a_turn(lease, now)
        if phase == "preempted" and notice is not None:
            self._note(
                "broker",
                "broker.preempted",
                f"leases/{lease.id}",
                old={"priority": lease.priority, "devices": list(lease.devices)},
                new={
                    "reason_code": notice.reason_code,
                    "by_priority": notice.by_priority,
                    "for_request": notice.for_request,
                    "forced": forced,
                },
                tenant=lease.tenant,
            )
        elif phase == "released" and reason == "released" and not lease.spec.vt2 and not notice:
            self._keep_for_holder(lease, now)
        # What programs of a holder that vanished keep, holds its tenant back.
        overdue = overdue or reason in ("ttl_expired", "claim_missed", "holder_gone")
        self._tracker.lease_ended(lease, overdue=overdue)
        self._ask_again_at.pop(lease.id, None)
        self._gone_since.pop(lease.id, None)
        if requeue:
            self._queue_successor(lease, notice, now)
        self._memory_use.pop(lease.id, None)
        if in_book:
            # A vt.1 lease that ends by itself leaves its models to the lease book, as ever.
            unload = lease.spec.vt2 or forced
            if unload and self.reading is not None:
                for resident in self.reading.residents:
                    if resident.lease_id == lease.id:
                        self._unloading[resident.id] = now
            self._effects.append(EndLease(lease.id, lease.devices, unload, reason, ref))
        name = {"preempted": "lease.preempted", "expired": "lease.expired"}.get(phase)
        extra: dict[str, Any] = {"end_reason": reason}
        if lease.successor_request is not None:
            extra["successor_request"] = lease.successor_request
        if phase == "preempted":
            extra["forced"] = forced
        self._lease_event(name or "lease.released", lease, **extra)

    def _keep_for_holder(self, lease: Lease, now: float) -> None:
        """A vt.1 program that gives its lease back between two steps finds its cards again.

        Not after a vacate request: then it left for somebody.
        """
        hold_s = self._policy.tenant(lease.tenant).reacquire_hold_s(self._limits)
        if hold_s > 0:
            for d in lease.devices:
                self._kept[d] = _Kept(lease.actor, _family(_holder_name(lease)), now + hold_s)

    def _unkeep(self, devices: Iterable[int]) -> None:
        for d in devices:
            self._kept.pop(d, None)

    def _owe_a_turn(self, lease: Lease, now: float) -> None:
        """Others who wait for the cards of a window lease that stayed too long go next there."""
        window = self._window(lease.tenant, lease.priority)
        if window and window.turn_s is not None and now - lease.created_at > window.turn_s:
            for d in lease.devices:
                self._class3_grants.setdefault(d, {})[lease.tenant] = now

    def _queue_successor(self, lease: Lease, notice: Preemption | None, now: float) -> None:
        """The same job again, with its original time."""
        old = self.requests.get(lease.request_id or "")
        missed = lease.end_reason == "claim_missed"
        term_ended = notice is not None and notice.reason_code == "term_ended"
        term_used = lease.term_used_s
        if term_ended:
            term_used = 0.0
        elif not missed:
            term_used += now - lease.term_started_at
        misses = lease.claims_missed + 1 if missed else 0
        first, longest = MISSED_CLAIMS_S
        asker = self.requests.get(notice.for_request or "") if notice is not None else None
        behind = asker.id if asker is not None and asker.waiting and not term_ended else None
        floor = lease.memory_floor_gib
        if notice is not None and notice.resource == "host_memory":
            # Else it would come back into the room it has just made, and be cut again.
            floor = max(floor or 0.0, self._memory_use.get(lease.id, 0.0)) or None
        request = Request(
            id=self._new_id("rq_"),
            # The old processes are no reason to call their memory "its own" next time.
            spec=replace(lease.spec, pids=()),
            actor=lease.actor,
            tenant=lease.tenant,
            priority_requested=lease.priority_requested,
            priority=lease.priority,
            clamped_by=lease.clamped_by,
            created_at=lease.requested_at,
            queued_at=now,
            last_asked_at=now,
            has_callback=_has_callback(lease.spec),
            predecessor_lease=lease.id,
            term_used_s=term_used,
            claim_missed=missed,
            dormant=missed and lease.claim_missed,
            claims_missed=misses,
            dormant_until=now + min(longest, first * 2.0 ** (misses - 3)) if misses > 2 else None,
            owner_label=lease.owner_label,
            matched_by=lease.matched_by,
            # A full term was its due; for aging it begins like everybody else.
            waited_before_s=0.0 if term_ended else lease.waited_before_s,
            behind=behind,
            behind_until=now + self._limits.cut_yield_s if behind else None,
            load_failures=lease.load_failures if lease.end_reason == "grant_failed" else 0,
            # After a full term it goes behind those that waited, or two old jobs would hand the
            # card to each other for ever.
            place_at=now if term_ended else (old.place_at if old is not None else None),
            memory_floor_gib=floor,
            # Behind whoever came in this same instant, too.
            arrival=self._next_arrival() if term_ended else lease.arrival,
        )
        self.requests[request.id] = request
        lease.successor_request = request.id
        if old is not None:
            old.successor_request = request.id
        self._reclass_request(request)
        self._request_event("request.queued", request)

    def _end_request(self, request: Request, phase: RequestPhase, error: str, now: float) -> None:
        request.phase = phase
        request.error = error
        request.ended_at = now
        request.plan = None
        request.set_aside = ()
        request.blocked_by = []
        self._why.pop(request.id, None)
        if phase != "granted":
            self._decide(phase, error, request, waited_s=now - request.queued_at)
        self._request_event("request.ended", request)

    def _cancel(
        self,
        request: Request,
        by: str,
        now: float,
        phase: RequestPhase = "cancelled",
        error: str = "request_cancelled",
    ) -> None:
        target = f"requests/{request.id}"
        self._note(by, "broker.request_cancelled", target, tenant=request.tenant)
        self._end_request(request, phase, error, now)

    def _fail_impossible(self, now: float) -> None:
        for request in self._waiting():
            since = self._possible.get(request.id)
            if since is not None and now - since >= IMPOSSIBLE_S and self._healthy(now):
                self._end_request(request, "failed", "unsatisfiable", now)

    def _expire_overrides(self) -> None:
        wall = self._clock.wall()
        for override in list(self.overrides.values()):
            if override.until_wall is not None and wall >= override.until_wall:
                del self.overrides[override.id]

    def _expire_requests(self, now: float) -> None:
        for request in self._waiting():
            keepalive_s = request.spec.keepalive_s or self._limits.request_keepalive_s
            unasked = now - request.last_asked_at >= keepalive_s
            too_long = now - request.queued_at >= request.spec.max_wait_s
            if request.stand_in is not None:
                too_long = now - request.queued_at >= STAND_IN_MAX_S
                if (unasked or too_long) and request.was_ready:
                    who = Caller(request.actor, label=request.owner_label)
                    self._rest(self._rest_key(who, request.stand_in), now)
                    self._end_request(request, "expired", "stand_in_unused", now)
                    continue
            if too_long or (unasked and not request.has_callback):
                self._end_request(request, "expired", "request_expired", now)

    def _rest(self, key: tuple[str, str, str], now: float) -> None:
        _, before = self._resting.get(key, (0.0, STAND_IN_REST_S / 2))
        rest = min(before * 2, STAND_IN_REST_MAX_S)
        self._resting[key] = (now + rest, rest)

    def _expire_leases(self, now: float) -> None:
        for lease in self._standing_leases():
            if lease.guard_until is not None and now >= lease.guard_until:
                lease.guard_until = None  # the next one needs a checkpoint first
            if lease.foreign:
                # The book watches over its own leases. One it lost over a restart is forgotten.
                if lease.unconfirmed and self._settling(now) is None:
                    self._end_lease(lease, "expired", "ttl_expired", now, in_book=False)
            elif lease.claimed_at is None:
                if now - lease.renewed_at >= self._limits.claim_s:
                    self._end_lease(lease, "expired", "claim_missed", now, requeue=True)
            elif lease.spec.ttl_s is not None:
                expires_at = lease.renewed_at + lease.spec.ttl_s
                notice = lease.preemption
                cut_first = notice and notice.forced and notice.deadline_at <= expires_at
                if now >= expires_at and not cut_first:
                    self._end_lease(lease, "expired", "ttl_expired", now)

    def _prune(self, now: float) -> None:
        for lease in list(self.leases.values()):
            if (
                lease.ended_at is not None
                and now - lease.ended_at > self._limits.ended_lease_keep_s
            ):
                del self.leases[lease.id]
        over = [x for x in self.leases.values() if x.foreign and x.ended_at is not None]
        for lease in sorted(over, key=lambda x: x.ended_at or 0.0)[:-MAX_ENDED_FOREIGN]:
            del self.leases[lease.id]
        self._resting = {k: x for k, x in self._resting.items() if now < x[0] + x[1]}
        self._behind = {k: x for k, x in self._behind.items() if now - x[1] <= BEHIND_GAP_S}
        waiting = {r.id for r in self._waiting()}
        self._possible = {i: ok for i, ok in self._possible.items() if i in waiting}
        for request in list(self.requests.values()):
            keep = self._limits.ended_request_keep_s
            if request.stand_in is not None:
                keep = HOUR_S  # nobody was given its id
            if request.ended_at is not None and now - request.ended_at > keep:
                del self.requests[request.id]
        for resident_id, gone in list(self._displaced.items()):
            if now - gone.evicted_at > self._limits.ended_lease_keep_s:
                del self._displaced[resident_id]
        for tenant, cuts in list(self._cuts.items()):
            kept = {i: at for i, at in cuts.items() if now - at < HOUR_S}
            if kept:
                self._cuts[tenant] = kept
            else:
                del self._cuts[tenant]

    # -- helpers for submit ----------------------------------------------------------------

    def _new_request(self, caller: Caller, spec: Spec, now: float) -> Request:
        return self._make_request(caller, spec, now, self._new_id("rq_"), self._next_arrival())

    def _make_request(
        self,
        caller: Caller,
        spec: Spec,
        now: float,
        request_id: str,
        arrival: int,
        *,
        stand_in: str | None = None,
    ) -> Request:
        tenant, matched_by = self._policy.match(caller, spec.holder)
        if spec.host_memory_gib is None and (spec.vt2 or stand_in is not None):
            spec = replace(spec, host_memory_gib=self._policy.tenant(tenant).host_memory_gib)
        request = Request(
            id=request_id,
            spec=spec,
            actor=caller.actor,
            tenant=tenant,
            priority_requested=spec.priority or BACKGROUND,
            priority=spec.priority or BACKGROUND,
            clamped_by=None,
            created_at=now,
            queued_at=now,
            last_asked_at=now,
            has_callback=_has_callback(spec),
            arrival=arrival,
            owner_label=caller.label,
            matched_by=matched_by,
            stand_in=stand_in,
        )
        self._reclass(request, request_id=request.id, lease_id=None)
        return request

    def _check_satisfiable(self, spec: Spec) -> None:
        now = self._clock.now()
        if not self._healthy(now):
            return  # nothing to compare with; it waits
        assert self.reading is not None
        if not scheduler.satisfiable(self.reading.cards, scheduler.required(spec)):
            raise BrokerRefusal(
                "unsatisfiable", "This machine can never meet these claims.", param="claims"
            )

    def _refuse_a_place(self, request: Request) -> BrokerRefusal | None:
        """Why this request may not wait. One that is granted at once needs no place."""
        waiting = self._waiting()
        mine = sum(r.tenant == request.tenant for r in waiting)
        same_key = sum(self._policy.same_owner(r.actor, request.actor) for r in waiting)
        limits = self._limits
        full = mine >= limits.queue_per_tenant or same_key >= limits.queue_per_key
        if full or len(waiting) >= limits.queue_total:
            return BrokerRefusal(
                "queue_limit", "Too many waiting requests.", retry_after_s=QUEUE_RETRY_AFTER_S
            )
        job = request.spec.job_id
        for lease in self._standing_leases():
            same_job = job is None or lease.spec.job_id == job
            if lease.tenant == request.tenant and lease.spec.vt2 and same_job:
                return BrokerRefusal(
                    "would_hold_and_wait",
                    f"{request.tenant} holds lease {lease.id}: release it before queueing.",
                    lease_id=lease.id,
                )
        return None

    def _grant_now_or_refuse(
        self, request: Request, *, may_nudge: bool, refusal: BrokerRefusal | None
    ) -> Lease:
        verdict = self._schedule(arriving=request, may_nudge=may_nudge)
        if request.lease_id is not None:
            return self.leases[request.lease_id]
        assert verdict is not None
        error = refusal or self._conflict(verdict)
        self._decide("refuse", str(error.details.get("studioforge_code") or error.code), request)
        raise error

    def _conflict(self, verdict: Verdict) -> BrokerRefusal:
        """No cards now, for a caller that does not queue."""
        codes = {b.code for b in verdict.blocked}
        if not self._healthy(self._clock.now()):
            return BrokerRefusal(
                "broker_not_ready", "The GPU reading is not usable.", retry_after_s=RETRY_AFTER_S
            )
        on_cards = {d for b in verdict.blocked for d in b.devices}
        clash = [x for x in self._standing_leases() if on_cards.intersection(x.devices)]
        word = "lease_conflict"
        if not codes & {"held", "guarded", "preempt_limit", "settling"}:
            word = next((VT1_CASES[c] for c in VT1_CASES if c in codes), word)
        return BrokerRefusal(
            "lease_conflict",
            "These cards are not free.",
            param="devices",
            retry_after_s=RETRY_AFTER_S,
            studioforge_code=word,
            blocked_by=[self._block_words(b) for b in verdict.blocked],
            leases=[x.id for x in clash],
            vacating=[x.id for x in clash if x.preemption is not None],
        )

    # -- helpers for renew and release -----------------------------------------------------

    def _is_holder(self, caller: Caller, item: Lease | Request) -> bool:
        """Is this the program that has it, not just another one with the same key?"""
        if not self._policy.same_owner(item.actor, caller.actor):
            return False
        if caller.label is None or (caller.job is not None and caller.job == item.spec.job_id):
            return True
        return self._vouches(caller.label, item)

    def _vouches(self, label: str, item: Lease | Request) -> bool:
        """Does this label name the holder? One that names another standing holder never does."""
        label = label.lower()
        holder = _holder_name(item)
        if label == holder:
            return True
        others = [x for x in self._standing_leases() if x.id != item.id]
        if any(_holder_name(x) == label for x in others):
            return False
        if label == (item.owner_label or "").lower():
            return True
        taken = any((x.owner_label or "").lower() == label for x in others)
        return label == _family(holder) and not taken

    def _need_admin(self, caller: Caller) -> None:
        if not (caller.is_admin or caller.is_owner):
            raise BrokerRefusal("permission_denied", "This needs the scope admin.")

    def _own_request(self, caller: Caller, request_id: str) -> Request:
        request = self.get_request(request_id)
        if not self.may_act(caller, request):
            raise BrokerRefusal("not_your_lease", "Another key made this request.")
        return request

    def _own_standing_lease(
        self, caller: Caller, lease_id: str, *, releasing: bool = False
    ) -> Lease:
        lease = self.get_lease(lease_id)
        if not self.may_act(caller, lease):
            code = "not_your_lease" if lease.spec.vt2 else "permission_denied"
            raise BrokerRefusal(code, "Another key holds this lease.")
        if not lease.standing:
            raise self._gone(lease, releasing=releasing)
        return lease

    def _gone(self, lease: Lease, *, releasing: bool) -> BrokerRefusal:
        details: dict[str, Any] = {
            "phase": lease.phase,
            "successor_request": lease.successor_request,
        }
        if lease.phase == "preempted" and not releasing and not lease.spec.vt2:
            # Its client never heard of preemption: a code that it has always known.
            return BrokerRefusal(
                "priority_hold",
                "The cards of this holder are in use by work of a higher priority. Retry shortly.",
            )
        if lease.phase == "preempted" and not releasing:
            message = f"Lease {lease.id} was preempted. This is not a fault."
            return BrokerRefusal("preempted", message, retry_after_s=RETRY_AFTER_S, **details)
        successor = self.requests.get(lease.successor_request or "")
        code = successor.error if successor is not None and successor.phase == "failed" else None
        if code in ("load_failed", "exact_load_unavailable") and not releasing:
            message = "The exact load under this lease did not work; it is not tried again."
            return BrokerRefusal(code, message, **details)
        return BrokerRefusal("lease_not_found", f"Lease {lease.id} has ended.", **details)

    def _check_given_back(self, lease: Lease, devices: tuple[int, ...]) -> None:
        if not devices:
            return
        if not lease.spec.can_shrink:
            raise BrokerRefusal(
                "invalid_request_error",
                "This lease did not declare the capability shrink.",
                param="release_devices",
            )
        if not set(devices) < set(lease.devices):
            raise BrokerRefusal(
                "invalid_request_error",
                "Name some, not all, of the lease's cards; release the lease to give back all.",
                param="release_devices",
            )

    def _check_guard(
        self,
        caller: Caller,
        lease: Lease,
        seconds: float,
        priority: int | None,
        checkpoint: bool,
    ) -> None:
        after = lease
        if priority is not None:
            # The class it will have once this same call has changed it.
            after = replace(lease, spec=replace(lease.spec, priority=priority))
            self._reclass(after, request_id=lease.request_id, lease_id=lease.id)
        if after.priority == INTERACTIVE:
            raise BrokerRefusal(
                "priority_not_allowed",
                "A lease of class 1 has nothing to be guarded against.",
                param="no_preempt_for_s",
            )
        limits = self._limits
        most = limits.guard_max_s if self._counts_as_2(after) else limits.guard_class3_max_s
        if seconds > most or (lease.guard_spent and not checkpoint):
            raise BrokerRefusal(
                "no_preempt_too_long",
                f"A guard of this lease lasts at most {most:g} s, "
                "and the next one needs a checkpoint first.",
                param="no_preempt_for_s",
            )

    def _counts_as_2(self, lease: Lease) -> bool:
        in_window = lease.priority == BACKGROUND and self._window_of(lease) is not None
        return lease.priority == REQUESTED or in_window

    def _window_of(self, lease: Lease) -> frozenset[str] | None:
        """The tenants of the window in which this class 3 lease counts as class 2, if any.

        One that was granted in a window goes on counting for a while after it.
        """
        window = self._window(lease.tenant, lease.priority)
        if window is not None:
            return window.tenants
        in_tail = lease.window_until is not None and self._clock.now() < lease.window_until
        return frozenset(lease.window_tenants) if in_tail and lease.priority == BACKGROUND else None

    def _note_alive(
        self, lease: Lease, now: float, expected_remaining_s: float | None | _Unset
    ) -> None:
        if not isinstance(expected_remaining_s, _Unset):
            lease.expected_remaining_s = expected_remaining_s
        elif lease.expected_remaining_s is not None:
            # Kept as "from the last renewal on".
            passed = now - lease.renewed_at
            lease.expected_remaining_s = max(0.0, lease.expected_remaining_s - passed)
        lease.renewed_at = now
        lease.unconfirmed = False
        if lease.claimed_at is None:
            lease.claimed_at = now
            if lease.phase == "pending_claim":
                lease.phase = "active"

    def _name_processes(self, lease: Lease, pids: tuple[int, ...]) -> None:
        lease.pids = tuple(sorted(set(pids)))
        lease.processes = tuple(p for p in lease.processes if p[0] in lease.pids)
        if self.reading is not None:
            self._match_processes(lease, self.reading)

    def _give_back(self, lease: Lease, devices: tuple[int, ...], now: float) -> None:
        # The name of an emptied claim stays, so that it is not taken for one still missing.
        lease.placement = {
            name: tuple(d for d in cards if d not in devices)
            for name, cards in lease.placement.items()
        }
        self._touch(devices, now)
        self._effects.append(ShrinkLease(lease.id, lease.devices))
        notice = lease.preemption
        if notice is None or notice.resource == "host_memory":
            return  # only ending the process helps there
        left = tuple(d for d in notice.devices if d not in devices)
        if left:
            notice.devices = left
            self._worsen(lease, notice)
        else:
            self._withdraw(lease, now)

    # -- helpers for overrides -------------------------------------------------------------

    def _cards_to_book(
        self,
        count: int,
        class_keys: tuple[str, ...],
        min_free_gib: float,
        tenant: str | None,
        span: tuple[float, float | None],
    ) -> tuple[int, ...]:
        """``count`` cards of one class that no other reservation has in ``span``.

        Cards whose present holder will be gone by then come first, then the class named first
        (none named: the smallest cards that are large enough), then the lowest number.
        """
        if self.reading is None:
            raise BrokerRefusal("broker_not_ready", "The cards have not been read yet.")
        start, end = span
        asked = Override("", "reserve_devices", "key", "", start, from_wall=start, until_wall=end)
        booked = {
            d
            for o in self.overrides.values()
            if o.kind == "reserve_devices" and _overlap(o, asked)
            for d in o.devices
        }
        held = set()
        for lease in self._standing_leases():
            done = _done_at(lease)
            if lease.tenant != tenant and (done is None or self._clock.to_wall(done) > start):
                held |= set(lease.devices)
        fits = [
            card
            for card in self.reading.cards
            if card.total_gib >= min_free_gib and (not class_keys or card.class_key in class_keys)
        ]
        by_class: dict[str, list[Card]] = {}
        for card in fits:
            by_class.setdefault(card.class_key, []).append(card)
        if not any(len(cards) >= count for cards in by_class.values()):
            raise _wrong("count", f"This machine has no {count} cards of one class like that.")

        def cost(cards: list[Card]) -> tuple[int, float]:
            kind = cards[0]
            rank = class_keys.index(kind.class_key) if class_keys else kind.total_gib
            return sum(c.index in held for c in cards), rank

        options = []
        for cards in by_class.values():
            open_ = [c for c in cards if c.index not in booked]
            open_.sort(key=lambda c: (c.index in held, c.index))
            if len(open_) >= count:
                options.append(open_[:count])
        if not options:
            raise BrokerRefusal(
                "override_conflict",
                "Other reservations have too many of these cards in that time.",
                param="count",
            )
        return tuple(sorted(c.index for c in min(options, key=cost)))

    def _may_override(self, caller: Caller, kind: str, tenants: tuple[str, ...]) -> None:
        """Keeping your own programs off cards needs no admin; everything else does."""
        own_pause = kind == "pause_tenant" and tenants
        if own_pause and all(self._policy.may_pause(caller, t) for t in tenants):
            return
        self._need_admin(caller)

    def _own_override(self, caller: Caller, override_id: str) -> Override:
        override = self.overrides.get(override_id)
        if override is None:
            raise BrokerRefusal("override_not_found", f"There is no override {override_id}.")
        own = override.origin == "key" and self._policy.same_owner(override.set_by, caller.actor)
        if not (caller.is_owner or own):
            raise BrokerRefusal(
                "not_your_override", "Another key, or a person at the panel, made this override."
            )
        return override

    def _end_of(self, until_wall: float | None, for_s: float | None) -> float | None:
        if for_s is None:
            return until_wall
        if until_wall is not None:
            raise _wrong("for_s", "Give for_s or until, not both.")
        if for_s <= 0:
            raise _wrong("for_s", "must be more than 0")
        return self._clock.wall() + for_s

    def _check_end(self, override: Override) -> None:
        until, now = override.until_wall, self._clock.wall()
        if until is not None and until <= max(now, override.from_wall or 0.0):
            raise _wrong("until", "It would be over before it starts.")
        if override.origin == "panel":
            return
        if until is None:
            raise _wrong("until", "A key must give an end: for_s, or until.")
        # A second of grace: "seven days from now" is a little less by the time it is read.
        if until > now + self._limits.override_max_s + 1.0:
            raise _wrong("until", f"A key may go at most {self._limits.override_max_s:g} s ahead.")

    def _check_override(self, override: Override) -> None:
        known = {c.index for c in self.reading.cards} if self.reading is not None else set()
        if known and not set(override.devices) <= known:
            raise _wrong("devices", "Name cards of this machine.")
        if override.kind != "reserve_devices":
            if len(override.target) + bool(override.target_tenants) != 1:
                raise _wrong("target", "Name whom it is for: tenants, a request or a lease.")
            if override.kind == "priority" and override.priority not in (1, 2, 3):
                raise _wrong("priority", "must be 1, 2 or 3")
            return
        if not override.devices:
            raise _wrong("devices", "Name the cards to reserve.")
        for other in self.overrides.values():
            if (
                other.kind == "reserve_devices"
                and other.id != override.id
                and set(other.devices) & set(override.devices)
                and _overlap(other, override)
            ):
                raise BrokerRefusal(
                    "override_conflict",
                    "Another reservation already covers one of these cards.",
                    param="devices",
                )

    def _note_override(
        self,
        caller: Caller,
        action: str,
        override: Override,
        old: dict[str, Any] | None,
        new: dict[str, Any] | None,
    ) -> None:
        """One line per tenant it is about: each may read its own lines of the audit log."""
        about: tuple[str | None, ...] = override.target_tenants or (None,)
        if override.kind == "reserve_devices" and override.tenant != OWNER:
            about = (override.tenant,)
        for tenant in about:
            self._note(caller.actor, action, f"overrides/{override.id}", old, new, tenant=tenant)

    def _override_changed(self, override: Override) -> None:
        subject = f"overrides/{override.id}"
        self._events.append(EventNote("policy.changed", subject, None, {}))
        self._reclass_all()
        self._schedule()

    # -- small things ----------------------------------------------------------------------

    def _standing_leases(self) -> list[Lease]:
        return sorted((x for x in self.leases.values() if x.standing), key=lambda x: x.id)

    def _waiting(self) -> list[Request]:
        return sorted((r for r in self.requests.values() if r.waiting), key=lambda r: r.id)

    def _next_arrival(self) -> int:
        self._arrivals += 1
        return self._arrivals

    def _asker(self, request_id: str | None) -> Request | None:
        asking = self._asking
        if asking is not None and asking.id == request_id:
            return asking
        return self.requests.get(request_id or "")

    def _decide(
        self,
        kind: str,
        rule: str,
        item: Lease | Request | None,
        devices: Iterable[int] = (),
        *,
        displaced: tuple[dict[str, Any], ...] = (),
        priority: int | None = None,
        **detail: Any,
    ) -> None:
        """Put one decision on record (docs/BROKER.md section 17, rule 9)."""
        self._decisions.append(
            Decision(
                kind,
                rule,
                item.tenant if item is not None else None,
                item.priority if item is not None else priority,
                item.id if isinstance(item, Request) else getattr(item, "request_id", None),
                item.id if isinstance(item, Lease) else None,
                tuple(sorted(devices)),
                displaced,
                {
                    k: round(v, 1) if isinstance(v, float) else v
                    for k, v in detail.items()
                    if v is not None
                },
            )
        )

    def _touch(self, devices: Iterable[int], now: float) -> None:
        for d in devices:
            self._touched[d] = (self._reading_no, now)

    def _note(
        self,
        actor: str,
        action: str,
        target: str,
        old: dict[str, Any] | None = None,
        new: dict[str, Any] | None = None,
        *,
        tenant: str | None = None,
    ) -> None:
        self._audit.append(AuditNote(actor, action, target, old, new, tenant))

    def _lease_event(self, name: str, lease: Lease, **extra: Any) -> None:
        data = {
            "lease_id": lease.id,
            "tenant": lease.tenant,
            "priority": lease.priority,
            "devices": list(lease.devices),
            "phase": lease.phase,
            **extra,
        }
        self._events.append(EventNote(name, f"leases/{lease.id}", lease.tenant, data))

    def _request_event(self, name: str, request: Request) -> None:
        data = {
            "request_id": request.id,
            "tenant": request.tenant,
            "priority": request.priority,
            "phase": request.phase,
        }
        self._events.append(EventNote(name, f"requests/{request.id}", request.tenant, data))

    def _resident_event(
        self, name: str, resident: Resident, demand: ModelDemand, **extra: Any
    ) -> None:
        data: dict[str, Any] = {
            "tenant": resident.tenant,
            "priority": resident.priority,
            "devices": list(resident.devices),
            **extra,
        }
        if demand.by_priority is not None:
            data["by_priority"] = demand.by_priority
        subject = f"devices/{resident.devices[0]}" if resident.devices else ""
        self._events.append(EventNote(name, subject, resident.tenant, data))

    # -- persistence -----------------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        """Everything that must survive a restart, as plain JSON data.

        ``spec.passthrough`` is in it as the integration gave it. What was measured is not: the
        first reading after the restart says what is there.
        """
        return {
            "version": SNAPSHOT_VERSION,
            "epoch": self.epoch,
            "now": self._clock.now(),
            "wall": self._clock.wall(),
            "leases": [_plain(asdict(x)) for x in self.leases.values()],
            "requests": [_plain(asdict(r)) for r in self.requests.values()],
            "overrides": [_plain(asdict(o)) for o in self.overrides.values()],
            "presence": {t: _plain(asdict(p)) for t, p in self._presence.items()},
            # Apart from the rows, whose fields an older build reads by name.
            "displaced": {
                i: {k: v for k, v in _plain(asdict(d)).items() if k != "tenant"}
                for i, d in self._displaced.items()
            },
            "displaced_tenants": {i: d.tenant for i, d in self._displaced.items()},
            "cuts": _plain(self._cuts),
            "ask_again_at": dict(self._ask_again_at),
            "kept": {str(d): _plain(asdict(k)) for d, k in self._kept.items()},
            "class3_grants": _plain(self._class3_grants),
            "arrivals": self._arrivals,
        }

    @classmethod
    def restore(
        cls,
        data: Mapping[str, Any],
        policy: PolicyBook,
        clock_factory: Callable[[float], Clock],
        *,
        new_id: Callable[[str], str] | None = None,
    ) -> Broker:
        """The broker after a restart (docs/BROKER.md section 14).

        ``clock_factory(start)`` makes a clock whose broker time begins at ``start``: broker time
        stands still while the server is down.
        """
        if data.get("version") != SNAPSHOT_VERSION:
            raise ValueError(f"not a snapshot of version {SNAPSHOT_VERSION}")
        broker = cls(policy, clock_factory(float(data["now"])), new_id=new_id)
        now = broker._clock.now()
        broker.epoch = int(data["epoch"]) + 1
        broker._settling_until = now + policy.limits.settling_s
        broker.leases = {row["id"]: _lease_from(row) for row in data["leases"]}
        broker.requests = {row["id"]: _request_from(row) for row in data["requests"]}
        broker.overrides = {row["id"]: _override_from(row) for row in data["overrides"]}
        broker._presence = {t: _Presence(**p) for t, p in data["presence"].items()}
        tenants = data.get("displaced_tenants") or {}
        broker._displaced = {
            i: _Displaced(**{**d, "gib": _int_keys(d["gib"]), "tenant": tenants.get(i)})
            for i, d in data["displaced"].items()
        }
        broker._cuts = {t: dict(cuts) for t, cuts in data["cuts"].items()}
        broker._ask_again_at = dict(data["ask_again_at"])
        broker._kept = {int(d): _Kept(**k) for d, k in data["kept"].items()}
        broker._class3_grants = _int_keys(data["class3_grants"])
        broker._arrivals = int(data["arrivals"])
        broker._come_back(now)
        return broker

    def _come_back(self, now: float) -> None:
        """What was running gets its full time again; nobody could be heard while we were down."""
        for lease in list(self.leases.values()):
            if not lease.standing:
                overdue = lease.end_reason not in ("released", "yielded", "grant_failed")
                self._tracker.lease_ended(lease, overdue=overdue)
                continue
            lease.renewed_at = now
            lease.unconfirmed = True
            notice = lease.preemption
            if notice is not None:
                # A new id, or a client that knows the old one would take it for old news.
                demand = LeaseDemand(
                    notice.reason_code,
                    frozenset(notice.devices),
                    notice.forced,
                    notice.by_priority,
                    notice.for_request,
                )
                self._cuts.get(lease.tenant, {}).pop(notice.id, None)
                self._start_notice(lease, demand, now)
        for request in self._waiting():
            request.last_asked_at = now


# -- pure helpers ------------------------------------------------------------------------------


def stand_in_key(spec: Spec) -> str:
    """Which of a key's programs a stand-in is for."""
    return f"lease:{(spec.holder or '').lower()}"


def _cards_of(placement: Mapping[str, Iterable[int]]) -> tuple[int, ...]:
    return tuple(sorted({d for cards in placement.values() for d in cards}))


def _as_displaced(lease: Lease) -> dict[str, Any]:
    return {
        "what": "lease",
        "lease_id": lease.id,
        "tenant": lease.tenant,
        "priority": lease.priority,
        "devices": list(lease.devices),
    }


def _as_displaced_model(resident: Resident | None) -> tuple[dict[str, Any], ...]:
    """Whose, and where. Which model it was is for the server's own eviction list."""
    if resident is None:
        return ()
    row = {"what": "model", "tenant": resident.tenant, "priority": resident.priority}
    return ({**row, "devices": list(resident.devices)},)


def _wrong(param: str, message: str) -> BrokerRefusal:
    return BrokerRefusal("invalid_request_error", message, param=param)


def _check_claims(spec: Spec) -> None:
    def wrong(message: str) -> BrokerRefusal:
        return BrokerRefusal("invalid_request_error", message, param="claims")

    if not 1 <= len(spec.claims) <= MAX_CLAIMS:
        raise wrong(f"A request has 1 to {MAX_CLAIMS} claims.")
    if len({c.name for c in spec.claims}) != len(spec.claims):
        raise wrong("Every claim needs a name of its own.")
    if not scheduler.required(spec):
        raise wrong("At least one claim must be required.")
    for claim in spec.claims:
        if claim.count < 1:
            raise wrong("count is at least 1.")
        if claim.devices is not None and (
            not claim.devices or len(set(claim.devices)) != len(claim.devices)
        ):
            raise wrong("devices names each card once, and at least one.")


def _holder_name(item: Lease | Request) -> str:
    return (item.spec.holder or item.tenant).lower()


def _family(holder: str) -> str:
    """Everything before the first ``-`` or ``:`` (docs/TENANTS.md)."""
    return re.split(r"[-:]", holder, maxsplit=1)[0].lower()


def _place_at(request: Request) -> float:
    return request.created_at if request.place_at is None else request.place_at


def _declared_memory(lease: Lease) -> float:
    return max(lease.spec.host_memory_gib or 0.0, lease.memory_floor_gib or 0.0)


def _done_at(lease: Lease) -> float | None:
    """When the holder said it will be done."""
    if lease.expected_remaining_s is not None:
        return lease.renewed_at + lease.expected_remaining_s
    if lease.spec.expected_duration_s is not None:
        return lease.created_at + lease.spec.expected_duration_s
    return None


def _missing_claims(lease: Lease) -> tuple[Claim, ...]:
    """Optional claims that may still be filled. Not while the lease is on its way out."""
    if lease.foreign or not lease.spec.vt2 or lease.phase != "active":
        return ()
    return tuple(c for c in lease.spec.claims if c.optional and c.name not in lease.placement)


def _asked_for_no_ticket(notice: Preemption) -> bool:
    """A vt.1 caller asked and went away: the notice lasts its window, nobody can call it off."""
    return (
        not notice.forced and notice.for_request is None and notice.reason_code == "higher_priority"
    )


def _belongs(process: Process, lease: Lease) -> bool:
    if (process.pid, process.started) in lease.processes:
        return True
    named = {*lease.pids, *(pid for pid, _ in lease.processes)}
    return any(parent in named for parent in process.parents)


def _has_callback(spec: Spec) -> bool:
    """Only *that* there is one matters here: such a ticket needs no polling to live."""
    return bool(spec.passthrough.get("callback"))


def _overlap(a: Override, b: Override) -> bool:
    def starts(o: Override) -> float:
        return o.from_wall if o.from_wall is not None else float("-inf")

    def ends(o: Override) -> float:
        return o.until_wall if o.until_wall is not None else float("inf")

    return starts(a) < ends(b) and starts(b) < ends(a)


def _override_words(override: Override) -> dict[str, Any]:
    """The override in the words of ``override.schema.json``."""
    out: dict[str, Any] = {"kind": override.kind, "preempt": override.preempt}
    out |= {"devices": list(override.devices), "from": override.from_wall}
    out |= {"until": override.until_wall, "origin": override.origin}
    if override.kind == "reserve_devices":
        out["tenant"] = override.tenant
    else:
        names = {"tenants": list(override.target_tenants)} if override.target_tenants else {}
        out["target"] = {**override.target, **names}
    if override.priority is not None:
        out["priority"] = override.priority
    return out


def _plain(value: Any) -> Any:
    """The same data with JSON's types only."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [_plain(v) for v in value]
    return value


def _int_keys(value: Mapping[str, Any]) -> dict[int, Any]:
    return {int(k): dict(v) if isinstance(v, Mapping) else v for k, v in value.items()}


def _with_tuples(kind: type, row: Mapping[str, Any]) -> dict[str, Any]:
    """The known fields of a dataclass, its lists as the tuples they were."""
    known = {f.name for f in fields(kind)}
    return {k: tuple(v) if isinstance(v, list) else v for k, v in row.items() if k in known}


def _spec_from(row: Mapping[str, Any]) -> Spec:
    values = _with_tuples(Spec, row)
    values["claims"] = tuple(Claim(**_with_tuples(Claim, c)) for c in row["claims"])
    return Spec(**values)


def _placement_from(row: Mapping[str, Any] | None) -> dict[str, tuple[int, ...]] | None:
    return None if row is None else {name: tuple(cards) for name, cards in row.items()}


def _lease_from(row: Mapping[str, Any]) -> Lease:
    values = _with_tuples(Lease, row)
    values["spec"] = _spec_from(row["spec"])
    values["placement"] = _placement_from(row["placement"])
    values["processes"] = tuple((int(pid), float(at)) for pid, at in row["processes"])
    if row["preemption"] is not None:
        values["preemption"] = Preemption(**_with_tuples(Preemption, row["preemption"]))
    return Lease(**values)


def _request_from(row: Mapping[str, Any]) -> Request:
    values = _with_tuples(Request, row)
    values["spec"] = _spec_from(row["spec"])
    values["plan"] = _placement_from(row["plan"])
    values["blocked_by"] = [dict(b) for b in row["blocked_by"]]
    return Request(**values)


def _override_from(row: Mapping[str, Any]) -> Override:
    return Override(**_with_tuples(Override, row))
