# SPDX-License-Identifier: MIT-0
"""One scheduling decision: who gets which cards, and who has to leave (docs/BROKER.md 2 to 7).

Pure functions. The core describes the moment in a :class:`View`; :func:`decide` answers with a
:class:`Round`. Nothing here reads a clock, keeps state or changes what it was given, so the same
view always gives the same answer.

A round goes through the waiting requests once, best rank first. For each it tries, in this order:

1. cards that are free now: a **grant**;
2. cards that will certainly come free (idle models, holders already leaving, holders that may be
   cut): a **plan**; the cards are held for it while the others leave;
3. cards whose holders can only be asked: they are asked, and the request goes on waiting;
4. for the first request of its class: the free cards it could use are **set aside**.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import IntEnum
from typing import Literal, Protocol

from studioforge.broker import hostmem
from studioforge.broker.hostmem import Memory
from studioforge.broker.model import (
    BACKGROUND,
    INTERACTIVE,
    REQUESTED,
    Card,
    Claim,
    Limits,
    Preemption,
    PreemptMode,
    Process,
    Spec,
)
from studioforge.broker.occupancy import Occupancy

#: The class of whatever the owner put above everything (``outrank_all``).
OUTRANKS = 0

# Tiers of the queue, best first (docs/BROKER.md sections 2 and 3).
TIER_INTERACTIVE = 10
TIER_KEPT = 11
TIER_WINDOW_REQUESTED = 18
TIER_TURN = 19
TIER_WINDOW = 20
TIER_RESERVED = 21
TIER_REQUESTED = 22
TIER_BACKGROUND = 30

#: Steps of the search for one request before the best placement so far is taken.
SEARCH_BUDGET = 3000

Placement = dict[str, tuple[int, ...]]
#: Less than this a program outside is not worth counting; the empty card was measured with it.
STRANGER_GIB = 0.5


# -- the moment --------------------------------------------------------------------------


@dataclass(frozen=True)
class Reservation:
    """``tenant is None``: for no program at all (the owner's, or nobody's)."""

    override_id: str
    tenant: str | None
    preempt: bool
    until: float | None
    #: Made by the owner at the panel, not with a key.
    by_owner: bool = False


@dataclass(frozen=True)
class Pause:
    """``pause_tenant``: these tenants stay off ``devices`` (off every card when empty)."""

    tenants: frozenset[str]
    devices: frozenset[int]
    preempt: bool
    until: float | None = None

    def covers(self, tenant: str, device: int) -> bool:
        return tenant in self.tenants and (not self.devices or device in self.devices)


@dataclass(frozen=True)
class CardView:
    index: int
    class_key: str
    total_gib: float
    free_gib: float | None
    #: What it offers with nothing on it, as last measured.
    bare_gib: float
    holders: tuple[str, ...] = ()
    models: tuple[str, ...] = ()
    processes: tuple[Process, ...] = ()
    reservation: Reservation | None = None
    #: Its last user has gone, and no measurement has shown the memory free yet.
    clearing: bool = False
    #: Memory of this server's own processes that no model explains and that does not go away.
    stuck: bool = False
    #: A displaced model is coming back to it.
    restoring_until: float | None = None
    #: A vt.1 holder has just released it and may want it back (``Want.kept``).
    kept_until: float | None = None


@dataclass(frozen=True)
class Want:
    """A request, as the scheduler sees it."""

    id: str
    tenant: str
    priority: int
    #: Its place among its equals: the original time of the job.
    place_at: float
    #: Since when *this* ticket waits; turns count from here.
    waits_since: float
    #: The waiting of this ticket and of those it continues; aging counts that.
    waited_s: float
    spec: Spec
    outranks: bool = False
    #: The label it came with, as a tenant's name: whose models it may move (``Model.moves_for``).
    label: str | None = None
    #: The tenants of the window that is open for its tenant.
    window: frozenset[str] | None = None
    #: The request its predecessor was cut for, which still waits: it never ranks before that
    #: one, or the cut would have been in vain.
    behind: str | None = None
    #: Cards that are kept for this holder.
    kept: frozenset[int] = frozenset()
    #: Everywhere; a pause on some cards is found per card.
    paused: bool = False
    dormant: bool = False
    dormant_until: float | None = None
    #: ``False``: now or never. Such a request is not in the queue.
    queued: bool = True
    #: ``False``: it may not even move an idle model.
    may_nudge: bool = True
    #: At least this much host memory, whatever it declared.
    memory_floor_gib: float | None = None
    #: This machine can never meet it (it was queued while there was no reading to tell).
    impossible: bool = False
    #: The last grant could not be carried out; not before this is it tried again.
    retry_at: float | None = None
    arrival: int = 0

    @property
    def memory_need_gib(self) -> float | None:
        """``None``: it did not say, and nobody knows better."""
        declared, floor = self.spec.host_memory_gib, self.memory_floor_gib
        return declared if floor is None else max(declared or 0.0, floor)


@dataclass(frozen=True)
class Holder:
    """A standing lease."""

    id: str
    tenant: str
    priority: int
    devices: tuple[int, ...]
    mode: PreemptMode
    created_at: float
    #: The end of the notice that runs, or of one that would start now.
    leaves_at: float
    outranks: bool = False
    window: frozenset[str] | None = None
    notice: Preemption | None = None
    can_shrink: bool = False
    #: There is a ``vacate_url``, and it was not asked in vain a moment ago.
    can_ask: bool = False
    guard_until: float | None = None
    #: The guard of a class 3 lease holds against class 2 only.
    guard_strong: bool = True
    min_runtime_s: float = 120.0
    turn_until: float | None = None
    #: Its tenant was preempted by class 2 too often; until when.
    limit_until: float | None = None
    term_over: bool = False
    turn_over: bool = False
    #: Seconds of work since the last checkpoint.
    lost_s: float = 0.0
    #: When it said it will be done.
    done_at: float | None = None
    #: Host memory as measured, and as declared.
    commit_gib: float = 0.0
    declared_gib: float = 0.0
    #: Optional claims it did not get yet.
    missing: tuple[Claim, ...] = ()
    pids: tuple[int, ...] = ()
    arrival: int = 0

    @property
    def leaving(self) -> bool:
        return self.notice is not None and self.notice.forced

    @property
    def leaves_anyway(self) -> bool:
        """It is leaving for a reason that no request can take back."""
        if self.notice is None or not self.notice.forced:
            return False
        by_a_pause = self.notice.reason_code == "owner_override" and not self.notice.for_request
        return by_a_pause or self.notice.reason_code in ("manual", "reservation", "host_memory")


@dataclass(frozen=True)
class Model:
    """A model of this server that is loaded without a standing lease."""

    id: str
    tenant: str
    priority: int
    devices: tuple[int, ...]
    ready_at: float
    busy: bool = False
    #: A person of its tenant is there, which counts as use.
    present: bool = False
    pinned: bool = False
    stay_until: float = 0.0
    #: Idle long enough for anybody from then on; ``None``: never for being idle.
    yields_at: float | None = None
    #: Unloaded when that time is up even if nobody waits.
    by_timer: bool = False
    #: Its idle time is a promise (chat models), which a memory shortage respects too.
    keeps_its_time: bool = False
    #: Its tenant is ``opt_in``: only these tenants' own requests move it, and only while it is
    #: idle. ``None``: the ordinary rules.
    moves_for: frozenset[str] | None = None
    #: A request of somebody like that is running on it.
    protected_use: bool = False
    #: When its own ``ttl_s`` ends it, unless it is used again.
    ends_at: float | None = None
    drain_until: float | None = None
    unloading: bool = False
    commit_gib: float = 0.0
    #: Its tenant's own idle time (``idle_evict_after``) runs until then, pinned or not. Before that
    #: only a strictly better class moves it, ``force`` included.
    own_time_until: float | None = None
    gib: Mapping[int, float] = field(default_factory=dict)
    outranks: bool = False
    window: frozenset[str] | None = None


@dataclass(frozen=True)
class OpenWindow:
    tenants: frozenset[str]


@dataclass(frozen=True)
class Displaced:
    """A model that gave way on demand and comes back once."""

    id: str
    gib: Mapping[int, float]
    priority: int
    commit_gib: float
    not_before: float


@dataclass(frozen=True)
class View:
    now: float
    limits: Limits
    memory: Memory
    occupancy: Occupancy
    cards: Mapping[int, CardView] = field(default_factory=dict)
    holders: Mapping[str, Holder] = field(default_factory=dict)
    models: Mapping[str, Model] = field(default_factory=dict)
    wants: tuple[Want, ...] = ()
    windows: tuple[OpenWindow, ...] = ()
    #: ``{card: {tenant: when it last got the card as class 3}}``, for taking turns.
    class3_grants: Mapping[int, Mapping[str, float]] = field(default_factory=dict)
    displaced: tuple[Displaced, ...] = ()
    pauses: tuple[Pause, ...] = ()
    #: A displaced model is on its way back.
    restoring: bool = False
    #: Shortly after a restart nobody gets a new notice.
    settling_until: float | None = None
    #: ``False``: somebody left since the last reading, so nobody knows yet what that gave.
    memory_measured: bool = True
    #: ``False``: there is no reading to trust. Nothing is granted, nothing is moved.
    healthy: bool = True


# -- the answer --------------------------------------------------------------------------


@dataclass(frozen=True)
class Block:
    """One reason why a request waits (``blocked_by``). ``until`` is broker time."""

    code: str
    devices: tuple[int, ...] = ()
    tenant: str | None = None
    priority: int | None = None
    until: float | None = None


@dataclass(frozen=True)
class Verdict:
    outcome: Literal["grant", "prepare", "wait"]
    placement: Placement = field(default_factory=dict)
    set_aside: tuple[int, ...] = ()
    blocked: tuple[Block, ...] = ()
    #: Granted because it was its turn in another tenant's window.
    in_turn: bool = False


@dataclass(frozen=True)
class Hold:
    """A card that is spoken for in this round."""

    request_id: str
    tenant: str
    priority: int
    kind: Literal["granted", "plan", "set_aside"]
    #: ``set_aside``: the earliest moment its request could start, when that is known.
    starts_at: float | None = None


@dataclass(frozen=True)
class LeaseDemand:
    """Somebody needs cards of this lease."""

    reason_code: str
    devices: frozenset[int]
    #: ``True``: it is cut at the deadline. ``False``: it is asked.
    forced: bool
    by_priority: int | None = None
    for_request: str | None = None


@dataclass(frozen=True)
class ModelDemand:
    """This model has to go: at once when idle, else after a grace."""

    reason: str
    by_priority: int | None = None
    for_request: str | None = None
    #: A strictly better class (or the owner) wants the card; it was not just idle too long.
    outranked: bool = False
    restore: bool = False


@dataclass(frozen=True)
class Round:
    verdicts: Mapping[str, Verdict] = field(default_factory=dict)
    leases: Mapping[str, LeaseDemand] = field(default_factory=dict)
    models: Mapping[str, ModelDemand] = field(default_factory=dict)
    holds: Mapping[int, Hold] = field(default_factory=dict)
    #: Optional claims that can be filled now: ``{lease: placement}``.
    grown: Mapping[str, Placement] = field(default_factory=dict)
    restore: tuple[str, ...] = ()
    #: Cards that are barred for the request that does not queue, and why (:func:`bar`).
    bars: Mapping[int, Block] = field(default_factory=dict)


# -- classes and ranks -------------------------------------------------------------------


class _Party(Protocol):
    @property
    def tenant(self) -> str: ...
    @property
    def priority(self) -> int: ...
    @property
    def outranks(self) -> bool: ...
    @property
    def window(self) -> frozenset[str] | None: ...


def class_against(party: _Party, other: _Party) -> int:
    """The class that decides who may cut whom.

    Class 3 inside its own window counts as class 2, but not against the window's own tenants.
    Aging never counts here.
    """
    if party.outranks:
        return OUTRANKS
    in_window = party.priority == BACKGROUND and party.window is not None
    if in_window and party.window is not None and other.tenant not in party.window:
        return REQUESTED
    return party.priority


def strictly_better(party: _Party, other: _Party) -> bool:
    return class_against(party, other) < class_against(other, party)


def aging(limits: Limits, priority: int, waited_s: float) -> Literal["aged", "reserved"] | None:
    """What waiting has done for a class 3 request."""
    if priority != BACKGROUND:
        return None
    if waited_s >= limits.reserved_after_s:
        return "reserved"
    return "aged" if waited_s >= limits.aged_after_s else None


def tier(view: View, want: Want) -> int:
    """The part of the queue a request stands in, turns left out."""
    if want.priority == INTERACTIVE:
        return TIER_INTERACTIVE
    if want.priority == REQUESTED:
        # It may cut its own tenants' window work, so it must also rank before it.
        return TIER_REQUESTED if want.window is None else TIER_WINDOW_REQUESTED
    if want.window is not None:
        return TIER_WINDOW
    aged = aging(view.limits, want.priority, want.waited_s)
    return {"reserved": TIER_RESERVED, "aged": TIER_REQUESTED, None: TIER_BACKGROUND}[aged]


def usable_cards(view: View, claims: Iterable[Claim]) -> frozenset[int]:
    """Every card that one of these claims could take if nobody were on it."""
    out: set[int] = set()
    for claim in claims:
        if len(out) == len(view.cards):
            break
        out.update(card.index for card in view.cards.values() if _could_take(claim, card))
    return frozenset(out)


def required(spec: Spec) -> tuple[Claim, ...]:
    return tuple(claim for claim in spec.claims if not claim.optional)


def _could_take(claim: Claim, card: CardView) -> bool:
    if card.total_gib < claim.min_free_gib:
        return False
    if claim.devices is not None:
        return card.index in claim.devices
    if claim.class_keys and card.class_key not in claim.class_keys:
        return False
    return claim.class_key in (None, card.class_key) and card.index not in claim.avoid


def turn_cards(view: View, want: Want) -> frozenset[int]:
    """Cards on which it is this request's turn (docs/BROKER.md section 3).

    For a class 3 request of a tenant outside the window: where it waited since before the window
    tenants' last grant, or where a window lease has been longer than ``turn_s``.
    """
    if want.priority != BACKGROUND or want.window is not None or not view.windows:
        return frozenset()
    due = set()
    for device in usable_cards(view, required(want.spec)):
        if any(view.holders[id].turn_over for id in view.cards[device].holders):
            due.add(device)
        grants = view.class3_grants.get(device, {})
        for window in view.windows:
            last = max((grants[t] for t in window.tenants if t in grants), default=None)
            if last is not None and want.waits_since < last:
                due.add(device)
    return frozenset(due)


Rank = tuple[bool, int, float, int, str]
#: A rank, how many places behind it, and the own rank among those that follow the same one.
Place = tuple[Rank, int, Rank]


def ranked(view: View) -> list[Want]:
    """The queue, best rank first. Turns are not in it: they count on single cards only."""
    places = _places(view)
    return sorted(view.wants, key=lambda w: places[w.id])


def _rank(want: Want, place: int) -> Rank:
    return (not want.outranks, place, want.place_at, want.arrival, want.id)


def _places(view: View) -> dict[str, Place]:
    wants = {w.id: w for w in view.wants}
    places: dict[str, Place] = {}

    def place(want: Want, seen: frozenset[str]) -> Place:
        if want.id not in places:
            own = _rank(want, tier(view, want))
            places[want.id] = (own, 0, own)
            before = wants.get(want.behind or "")
            if before is not None and before.id not in seen:
                ahead = place(before, seen | {want.id})
                places[want.id] = _follow(places[want.id], ahead)
        return places[want.id]

    for want in view.wants:
        place(want, frozenset((want.id,)))
    return places


def _follow(own: Place, ahead: Place) -> Place:
    """The own place, unless that is before the one to stay behind: then right after it."""
    return own if own > ahead else (ahead[0], ahead[1] + 1, own[2])


# -- how a request can get at a card -----------------------------------------------------


class Step(IntEnum):
    """What it takes to get at a card, easiest first."""

    FREE = 0
    #: Nobody is on it; the next measurements decide.
    CLEARING = 1
    IDLE_MODEL = 2
    LEAVING = 3
    CUT = 4
    ASK = 5
    #: Its holder stays until it goes by itself.
    HELD = 6
    #: Not for this request, whoever leaves.
    NEVER = 7


@dataclass(frozen=True)
class Occupant:
    """A lease or model on a card, and what this request can do about it."""

    kind: Literal["lease", "model"]
    id: str
    step: Step
    code: str
    until: float | None
    tenant: str
    priority: int
    devices: tuple[int, ...]
    since: float
    lost_s: float = 0.0
    arrival: int = 0
    #: It loses all its cards, not only the ones needed.
    whole: bool = True
    #: This request is the reason, or one of the reasons, why it has to go.
    on_demand: bool = False
    outranked: bool = False
    #: It has been asked already; asking somebody else too would be one more disturbance.
    asked: bool = False


@dataclass(frozen=True)
class Reach:
    card: CardView
    step: Step
    occupants: tuple[Occupant, ...] = ()
    #: Why, when it is no occupant's doing.
    block: Block | None = None
    #: Memory on the card that is the asking program's own.
    own_gib: float = 0.0
    #: The part of it that :func:`_stays` counts as somebody else's.
    own_other_gib: float = 0.0


def reach_lease(view: View, want: Want, lease: Holder, turn: frozenset[int]) -> Occupant:
    better = strictly_better(want, lease)
    held = _lease_occupant(lease, Step.HELD, "held", lease.leaves_at if lease.leaving else None)
    if not want.queued:
        # A vt.1 caller never cuts; at most the holder is asked, as ever.
        return replace(held, step=Step.ASK) if better and _may_ask(view, lease) else held
    refusal = cut_refusal(view, want, lease) if better else held
    if lease.leaving and (lease.leaves_anyway or refusal is None):
        found = _lease_occupant(lease, Step.LEAVING, "held", lease.leaves_at)
        return replace(found, on_demand=refusal is None)
    if refusal is None:
        found = _lease_occupant(lease, Step.CUT, "held", lease.leaves_at)
        return replace(found, on_demand=True)
    if hand_over_due(view, want, lease, turn) or (
        better and lease.mode == "ask" and _may_ask(view, lease)
    ):
        return replace(held, step=Step.ASK, on_demand=True)
    return refusal


def _lease_occupant(lease: Holder, step: Step, code: str, until: float | None) -> Occupant:
    return Occupant(
        "lease",
        lease.id,
        step,
        code,
        until,
        lease.tenant,
        lease.priority,
        lease.devices,
        lease.created_at,
        lost_s=lease.lost_s,
        arrival=lease.arrival,
        whole=not lease.can_shrink,
        asked=lease.notice is not None,
    )


def cut_refusal(view: View, want: Want, lease: Holder) -> Occupant | None:
    """Why this strictly better request may not cut the lease (yet); ``None``: it may."""
    asker = class_against(want, lease)
    if lease.mode == "ask":
        return _lease_occupant(lease, Step.HELD, "held", None)
    if _guard_holds(view, lease, asker):
        return _lease_occupant(lease, Step.HELD, "guarded", lease.guard_until)
    in_window = want.priority == BACKGROUND and want.window is not None and not want.outranks
    if in_window and lease.turn_until is not None and view.now < lease.turn_until:
        return _lease_occupant(lease, Step.HELD, "held", lease.turn_until)
    ripe_at = lease.created_at + lease.min_runtime_s
    if asker > INTERACTIVE and view.now < ripe_at:
        return _lease_occupant(lease, Step.HELD, "held", ripe_at)
    if lease.leaving:
        return None  # what follows is about starting a notice
    if asker == REQUESTED and lease.limit_until is not None:
        return _lease_occupant(lease, Step.HELD, "preempt_limit", lease.limit_until)
    if view.settling_until is not None:
        return _lease_occupant(lease, Step.HELD, "settling", view.settling_until)
    return None


def _guarded(view: View, lease: Holder) -> bool:
    return lease.guard_until is not None and view.now < lease.guard_until


def _guard_holds(view: View, lease: Holder, asker: int) -> bool:
    """The owner passes every guard, class 1 the one of background work."""
    passes = asker == OUTRANKS or (asker == INTERACTIVE and not lease.guard_strong)
    return _guarded(view, lease) and not passes


def _may_ask(view: View, lease: Holder) -> bool:
    if not lease.can_ask:
        return False
    if lease.notice is not None:
        return True
    return view.settling_until is None and not _guarded(view, lease)


def hand_over_due(view: View, want: Want, lease: Holder, turn: frozenset[int]) -> bool:
    """May this request ask a lease past its term to hand over? (docs/BROKER.md 2 and 3)"""
    if lease.mode != "requeue" or _guarded(view, lease):
        return False
    if view.settling_until is not None and lease.notice is None:
        return False
    if lease.priority == REQUESTED:
        reserved = aging(view.limits, want.priority, want.waited_s) == "reserved"
        # Its window is a guaranteed minimum, so window work need not wait twelve hours first.
        in_window = want.priority == BACKGROUND and want.window is not None
        return lease.term_over and (reserved or in_window)
    if lease.priority == BACKGROUND:
        if lease.term_over:
            return True
        # Several cards are not given up for one short job, unless the client can give one back.
        divisible = len(lease.devices) == 1 or lease.can_shrink
        return lease.turn_over and divisible and bool(turn.intersection(lease.devices))
    return False


def _forces(want: Want) -> bool:
    """``force: true`` keeps its vt.1 meaning on a vt.1 call and has none on any other."""
    return want.spec.force and not want.spec.vt2


@dataclass(frozen=True)
class Barrier:
    """Why a model may not be moved. ``never``: time alone does not change it."""

    code: str
    until: float | None = None
    never: bool = False


def protection(
    view: View,
    model: Model,
    cause: Literal["request", "memory", "timer", "reservation"],
    want: Want | None = None,
    *,
    by_owner: bool = False,
) -> Barrier | None:
    """**The one answer to "may this model be moved, for whom, and when".** ``None``: it may.

    Every path that ends in a drain or an unload asks here (docs/BROKER.md section 6): requests and
    stand-ins, a shortage of host memory, the timers, and reservations with ``preempt``. Only one
    the owner made at the panel (``by_owner``) passes everything; one made with a key, an admin's
    included, moves what class 1 could, idle or busy. The parts of the server that place models by
    themselves get the same answers as :attr:`Outlook.kept <studioforge.broker.core.Outlook>`.
    """
    if cause == "reservation" and by_owner:
        return None
    timed_out = _timed_out(view, model)
    if model.moves_for is not None:
        # Its tenant did not agree to be moved: nobody else's need counts, at no class, ever.
        if want is None or not {want.tenant, want.label} & model.moves_for:
            return Barrier("resident_protected", model.ends_at, never=model.ends_at is None)
        if model.busy:
            return Barrier("resident_busy")
    if model.protected_use:
        return Barrier("resident_protected")
    if cause == "reservation":
        if model.pinned:
            return Barrier("resident_pinned", never=True)
        its_time = model.own_time_until is not None and view.now < model.own_time_until
        kept = model.present or its_time
        return Barrier("resident_not_idle", model.own_time_until) if kept else None
    if want is None:
        if model.pinned:
            return Barrier("resident_pinned", never=True)
        if model.busy:
            return Barrier("resident_busy")
        if view.now < model.stay_until:
            return Barrier("resident_not_idle", model.stay_until)
        if timed_out or (cause == "memory" and not model.keeps_its_time):
            return None
        return Barrier("resident_not_idle", model.yields_at)
    better = strictly_better(want, model)
    its_own_time = model.own_time_until is not None and view.now < model.own_time_until
    if _forces(want) and not (model.busy or model.present or (its_own_time and not better)):
        return None
    if view.now < model.stay_until and class_against(want, model) > INTERACTIVE:
        return Barrier("resident_not_idle", model.stay_until)
    if timed_out or (better and not model.pinned and (want.queued or not model.busy)):
        return None
    if model.pinned:
        return Barrier("resident_pinned", never=model.yields_at is None)
    if model.busy:
        return Barrier("resident_busy")
    # A model that never yields is not worth collecting cards for.
    return Barrier("resident_not_idle", model.yields_at, never=model.yields_at is None)


def reach_model(view: View, want: Want, model: Model) -> Occupant:
    def found(step: Step, code: str, until: float | None = None, **more: bool) -> Occupant:
        return Occupant(
            "model",
            model.id,
            step,
            code,
            until,
            model.tenant,
            model.priority,
            model.devices,
            model.ready_at,
            **more,
        )

    if model.unloading:
        return found(Step.LEAVING, "memory_not_free")
    barrier = protection(view, model, "request", want)
    if barrier is not None:
        return found(Step.NEVER if barrier.never else Step.HELD, barrier.code, barrier.until)
    if not model.busy:
        outranked = strictly_better(want, model) and not model.pinned and not _forces(want)
        return found(Step.IDLE_MODEL, "memory_not_free", on_demand=True, outranked=outranked)
    if model.drain_until is not None:
        until = model.drain_until
        return found(
            Step.LEAVING, "resident_busy", until, on_demand=True, outranked=True, asked=True
        )
    if view.settling_until is not None:
        return found(Step.HELD, "settling", view.settling_until)
    until = view.now + view.limits.grace_default_s
    return found(Step.CUT, "resident_busy", until, on_demand=True, outranked=True)


def reserved_for_others(card: CardView, tenant: str) -> bool:
    return card.reservation is not None and card.reservation.tenant != tenant


#: What requests with the same :func:`standpoint` have found out about leases and models.
Known = dict[tuple[str, str], Occupant]


def standpoint(view: View, want: Want, turn: frozenset[int]) -> tuple[object, ...]:
    """Everything about a request that decides how it can get at a lease or model."""
    reserved = aging(view.limits, want.priority, want.waited_s) == "reserved"
    who = (want.tenant, want.label, want.priority, want.outranks, want.window)
    return (*who, want.queued, _forces(want), reserved, turn)


def _occupants(
    view: View, want: Want, card: CardView, turn: frozenset[int], known: Known
) -> tuple[Occupant, ...]:
    for id in card.holders:
        if ("lease", id) not in known:
            known["lease", id] = reach_lease(view, want, view.holders[id], turn)
    for id in card.models:
        if ("model", id) not in known:
            known["model", id] = reach_model(view, want, view.models[id])
    leases = tuple(known["lease", id] for id in card.holders)
    own = own_models(view, want, card)
    return leases + tuple(known["model", id] for id in card.models if id not in own)


def own_models(view: View, want: Want, card: CardView) -> frozenset[str]:
    """Models on this card that the request names: its holder's own, so not in its way.

    Naming a model of a better class does not make it one's own, and one that is being unloaded
    is nobody's any more.
    """
    return frozenset(
        id
        for id in card.models
        if id in want.spec.model_ids
        and not view.models[id].unloading
        and not strictly_better(view.models[id], want)
    )


def reach_card(
    view: View,
    want: Want,
    card: CardView,
    holds: Mapping[int, Hold],
    turn: frozenset[int],
    known: Known,
) -> Reach:
    """What it takes for this request to get this card."""
    d = card.index
    if card.free_gib is None or d in view.occupancy.unknown:
        return _never(card, Block("probe_unhealthy", (d,)))
    barred = bar(view, want, card, holds)
    if barred is None:
        found = _reach_free_to_ask(view, want, card, turn, known)
    elif barred.code == "reacquire_hold":
        # Whoever collects cards may still count on this one: it is a matter of minutes.
        found = Reach(card, Step.HELD, block=barred)
    else:
        return _never(card, barred)
    hold = _hold_against(want, d, holds)
    if hold is not None and found.step != Step.FREE:
        # It may borrow a card that is set aside, but neither make somebody leave for it nor
        # collect it for itself.
        return _never(card, _spoken_for(d, hold))
    return found


def _hold_against(want: Want, device: int, holds: Mapping[int, Hold]) -> Hold | None:
    hold = holds.get(device)
    return hold if hold is not None and hold.request_id != want.id else None


def _spoken_for(device: int, hold: Hold) -> Block:
    if hold.kind == "set_aside":
        return Block("set_aside", (device,), hold.tenant, hold.priority, hold.starts_at)
    return Block("ahead_in_queue", (device,), hold.tenant, hold.priority)


def bar(view: View, want: Want, card: CardView, holds: Mapping[int, Hold]) -> Block | None:
    """Why the broker keeps this card from this request, whoever is on it now.

    It looks at the owner's settings, at the requests that rank before this one, and at memory
    nobody explains; not at leases and models. ``vt1_bars`` answers with exactly this.
    """
    d = card.index
    if reserved_for_others(card, want.tenant):
        assert card.reservation is not None
        return Block("reserved", (d,), until=card.reservation.until)
    for pause in view.pauses:
        if pause.covers(want.tenant, d):
            return Block("tenant_paused", (d,), want.tenant, until=pause.until)
    # Before everything that is only a matter of time: this round may have given it out already.
    hold = _hold_against(want, d, holds)
    if hold is not None and not _ends_in_time(view, want, hold):
        return _spoken_for(d, hold)
    best = want.outranks or want.priority == INTERACTIVE
    if card.kept_until is not None and d not in want.kept and not best:
        return Block("reacquire_hold", (d,), until=card.kept_until)
    known_use = d in view.occupancy.occupied or d in view.occupancy.unreleased
    if known_use and not _old_ways(view, want) and view.occupancy.blocks(d, want.spec.pids):
        return Block("occupied", (d,))
    return None


def _old_ways(view: View, want: Want) -> bool:
    """A vt.1 caller gets a card that nobody leases, whatever else is on it, as ever."""
    return not want.spec.vt2 and not view.limits.vt1_refuse_occupied


def _reach_free_to_ask(
    view: View, want: Want, card: CardView, turn: frozenset[int], known: Known
) -> Reach:
    """Nobody ranks before it for this card: what is on it?"""
    d = card.index
    if card.restoring_until is not None:
        return _never(card, Block("resident_busy", (d,), until=card.restoring_until))
    pids = want.spec.pids
    own = sum(p.gib for p in card.processes if _is_own(p, pids))
    own_other = sum(p.gib for p in _strangers(card) if _is_own(p, pids))
    own += sum(view.models[id].gib.get(d, 0.0) for id in own_models(view, want, card))
    occupants = _occupants(view, want, card, turn, known)
    if occupants:
        step = max(o.step for o in occupants)
        return Reach(card, step, occupants, own_gib=own, own_other_gib=own_other)
    if _old_ways(view, want):
        return Reach(card, Step.FREE, own_gib=own)
    if card.stuck:
        return _never(card, Block("memory_not_free", (d,)))
    if card.clearing or view.occupancy.blocks(d, pids):
        block = Block("memory_not_free", (d,))
        return Reach(card, Step.CLEARING, block=block, own_gib=own, own_other_gib=own_other)
    return Reach(card, Step.FREE, own_gib=own)


def _never(card: CardView, block: Block) -> Reach:
    return Reach(card, Step.NEVER, block=block)


def _is_own(process: Process, pids: tuple[int, ...]) -> bool:
    return process.pid in pids or any(parent in pids for parent in process.parents)


def _ends_in_time(view: View, want: Want, hold: Hold) -> bool:
    """Is this request done before the one the card is set aside for can start?"""
    if hold.kind != "set_aside" or hold.starts_at is None:
        return False
    duration = want.spec.expected_duration_s
    return duration is not None and view.now + duration <= hold.starts_at


# -- finding a placement -----------------------------------------------------------------


def find_placement(
    claims: Sequence[Claim], reach: Mapping[int, Reach], limit: Step
) -> Placement | None:
    """Cards for every one of ``claims``, or ``None``. Nothing harder than ``limit`` is used.

    The cheapest placement in the sense of :func:`_price`. Exact unless the search is cut short
    at :data:`SEARCH_BUDGET` steps, which takes many leases of several cards each; then it is the
    best one seen.
    """
    options = []
    for claim in claims:
        cards = [d for d, r in sorted(reach.items()) if r.step <= limit and _fits(claim, r)]
        if len(cards) < _size(claim):
            return None  # by far the most common answer, so it comes first
        options.append((claim, cards))
    return _Search(options, reach).run()


def _size(claim: Claim) -> int:
    return claim.count if claim.devices is None else len(claim.devices)


def _fits(claim: Claim, reach: Reach) -> bool:
    if not _could_take(claim, reach.card):
        return False
    if reach.step == Step.FREE:
        return (reach.card.free_gib or 0.0) + reach.own_gib >= claim.min_free_gib
    # The bare card already offers the room of the asker's own models: it is not added again.
    return reach.card.bare_gib - _stays(reach.card) + reach.own_other_gib >= claim.min_free_gib


def _stays(card: CardView) -> float:
    """Memory of programs that hold no lease: nobody can make them leave, so moving a model or
    a lease does not free it. On a leased card everything is taken for the holder's."""
    return sum(p.gib for p in _strangers(card))


def _strangers(card: CardView) -> list[Process]:
    if card.holders:
        return []
    return [p for p in card.processes if p.kind == "other" and p.gib >= STRANGER_GIB]


class _Search:
    """Backtracking over the claims, tightest first."""

    def __init__(self, options: list[tuple[Claim, list[int]]], reach: Mapping[int, Reach]) -> None:
        self.reach = reach
        self.options = sorted(
            options, key=lambda o: (o[0].devices is None, len(o[1]) - _size(o[0]))
        )
        numbers: dict[tuple[object, ...], int] = {}
        #: Cards with the same number are interchangeable: only one of them is tried.
        self.alike = {
            d: numbers.setdefault(self._signature(d), len(numbers))
            for d in sorted({d for _, cards in options for d in cards})
        }
        self.best: Placement | None = None
        self.best_price: tuple[object, ...] = ()
        self.spent = 0
        #: Dead ends: ``(claims placed, kinds of cards used)`` from which nothing fits.
        self.dead: set[tuple[int, tuple[int, ...]]] = set()

    def run(self) -> Placement | None:
        self._visit(0, {}, frozenset())
        return self.best

    def _signature(self, device: int) -> tuple[object, ...]:
        """What makes two cards interchangeable.

        Occupants of one single card count as alike whoever they are: of these the best few are
        always the first few in the order of :meth:`_first_guess`. Only an occupant of several
        cards makes a difference to which cards go well together.
        """
        reach = self.reach[device]
        roles = tuple((device in cards, _wish(claim, device)) for claim, cards in self.options)
        occupants = tuple(
            (o.step, o.asked) if len(o.devices) == 1 else (o.kind, o.id) for o in reach.occupants
        )
        return (reach.card.class_key, reach.card.total_gib, reach.step, occupants, roles)

    def _visit(self, depth: int, chosen: Placement, used: frozenset[int]) -> bool:
        self.spent += 1
        if depth == len(self.options):
            price = _price(chosen, self.reach, [claim for claim, _ in self.options])
            if self.best is None or price < self.best_price:
                self.best, self.best_price = dict(chosen), price
            return True
        state = (depth, tuple(sorted(self.alike[d] for d in used)))
        if state in self.dead:
            return False
        claim, cards = self.options[depth]
        found = False
        for pick in self._picks(claim, [d for d in cards if d not in used]):
            if self.spent >= SEARCH_BUDGET:
                return found
            chosen[claim.name] = tuple(sorted(pick))
            found = self._visit(depth + 1, chosen, used.union(pick)) or found
            del chosen[claim.name]
        if not found:
            self.dead.add(state)
        return found

    def _picks(self, claim: Claim, cards: list[int]) -> Iterator[tuple[int, ...]]:
        if claim.devices is not None:
            if set(claim.devices) <= set(cards):
                yield tuple(claim.devices)
            return
        classes: dict[str, dict[int, list[int]]] = {}
        for d in sorted(cards, key=lambda d: self._first_guess(claim, d)):
            same_class = classes.setdefault(self.reach[d].card.class_key, {})
            same_class.setdefault(self.alike[d], []).append(d)
        for buckets in classes.values():
            yield from _combinations(list(buckets.values()), claim.count)

    def _first_guess(self, claim: Claim, device: int) -> tuple[object, ...]:
        """Promising cards first, so that a search cut short still ends well."""
        reach = self.reach[device]
        return (
            reach.step,
            -max((len(o.devices) for o in reach.occupants), default=0),
            -max((o.priority for o in reach.occupants), default=0),
            sum(o.lost_s for o in reach.occupants),
            min(((-o.since, -o.arrival) for o in reach.occupants), default=(0.0, 0)),
            _wish(claim, device),
            reach.card.total_gib,
            device,
        )


def _combinations(buckets: list[list[int]], count: int) -> Iterator[tuple[int, ...]]:
    """``count`` cards out of buckets of interchangeable ones."""
    if count == 0:
        yield ()
        return
    if sum(map(len, buckets)) < count:
        return
    first, rest = buckets[0], buckets[1:]
    for take in range(min(count, len(first)), -1, -1):
        for more in _combinations(rest, count - take):
            yield (*first[:take], *more)


def _wish(claim: Claim, device: int) -> int:
    return claim.prefer.index(device) if device in claim.prefer else len(claim.prefer)


def _price(
    placement: Placement, reach: Mapping[int, Reach], claims: Sequence[Claim]
) -> tuple[object, ...]:
    """Lower is better: the order of docs/BROKER.md section 4, rule 2, worst disturbance first."""
    cards = {d for chosen in placement.values() for d in chosen}
    occupants = {(o.kind, o.id): o for d in cards for o in reach[d].occupants}.values()
    asked = [o for o in occupants if o.step == Step.ASK]
    victims = [o for o in occupants if o.step == Step.CUT]
    return (
        sum(o.step == Step.HELD for o in occupants)
        + sum(reach[d].step == Step.HELD and not reach[d].occupants for d in cards),
        sum(not o.asked for o in asked),
        len(asked),
        len(victims),
        sorted(-o.priority for o in victims),
        sum(o.lost_s for o in victims),
        sum(len(set(o.devices) - cards) for o in victims if o.whole),
        sorted((-o.since, -o.arrival) for o in victims),
        sum(o.step == Step.LEAVING for o in occupants),
        sum(o.step == Step.IDLE_MODEL for o in occupants),
        sum(reach[d].step == Step.CLEARING for d in cards),
        sum(_wish(claim, d) for claim in claims for d in placement[claim.name]),
        sum(reach[d].card.total_gib for d in cards),  # leave the big cards to who needs them
        sorted(cards),
    )


# -- one round ---------------------------------------------------------------------------


def decide(view: View) -> Round:
    """Look at every waiting request once, best rank first."""
    if not view.healthy:
        devices = tuple(sorted(view.cards))
        blocked = (Block("probe_unhealthy", devices),)
        return Round({want.id: Verdict("wait", blocked=blocked) for want in view.wants})
    return _Sweep(view).run()


class _Sweep:
    """The running tally of one round: what is spoken for, and who has to leave."""

    def __init__(self, view: View) -> None:
        self.view = view
        self.memory = view.memory
        self.verdicts: dict[str, Verdict] = {}
        self.leases: dict[str, LeaseDemand] = {}
        self.models: dict[str, ModelDemand] = {}
        self.holds: dict[int, Hold] = {}
        #: Cards that a request waits for and cannot hold: occupied ones, and ones with a model
        #: that never yields. An old client could get such a card (the second with ``force``), and
        #: must not get it past a request that ranks before it.
        self.waited_for: dict[int, Hold] = {}
        self.old_client = any(not w.spec.vt2 for w in view.wants)
        self.grown: dict[str, Placement] = {}
        self.taken_over: set[str] = set()
        self.bars: dict[int, Block] = {}
        self.bars_seen: set[int] = set()
        self.known: dict[tuple[object, ...], Known] = {}
        #: Tiers whose first request that has to wait for cards has been met.
        self.headed: set[tuple[bool, int]] = set()

    def run(self) -> Round:
        self._make_room_in_memory()
        self._clear_reservations()
        self._clear_pauses()
        for want, turn, first_on in self._order():
            if not want.queued:
                self._note_bars(want, first_on if first_on is not None else self.view.cards)
            if first_on is not None:
                self._go_first(want, turn, first_on)
            elif want.id not in self.verdicts:
                self.verdicts[want.id] = self._consider(want, turn)
        self._grow_leases()
        self._time_out_models()
        restore = self._restorable()
        return Round(
            self.verdicts, self.leases, self.models, self.holds, self.grown, restore, self.bars
        )

    def _note_bars(self, want: Want, cards: Iterable[int]) -> None:
        """In the place where it stands: only what ranks before it holds cards by now."""
        for d in cards:
            if d in want.kept and d in self.bars_seen:
                continue
            self.bars_seen.add(d)
            found = bar(self.view, want, self.view.cards[d], self._holds_against(want))
            if found is not None:
                self.bars[d] = found

    # -- one request -------------------------------------------------------------------

    def _order(self) -> list[tuple[Want, frozenset[int], frozenset[int] | None]]:
        """Who is looked at when: ``(request, cards of its turn, only for these cards)``.

        A request that comes first on some cards only is looked at twice: early, but for those
        cards alone, then in its ordinary place for everything (``None``). That is the holder a
        card is kept for, and the request that has its turn on a card window work waits for.
        """
        view = self.view
        places = _places(view)
        in_window = [w for w in view.wants if w.queued and tier(view, w) == TIER_WINDOW]
        contested = usable_cards(view, (c for w in in_window for c in required(w.spec)))
        rows: list[tuple[Place, Want, frozenset[int], frozenset[int] | None]] = []

        def add(want: Want, tier_: int, turn: frozenset[int], cards: frozenset[int]) -> None:
            rank = _rank(want, tier_)
            place: Place = (rank, 0, rank)
            if want.behind in places:
                place = _follow(place, places[want.behind])
            rows.append((place, want, turn, cards))

        for want in view.wants:
            turn = turn_cards(view, want)
            rows.append((places[want.id], want, turn, None))
            kept = want.kept & usable_cards(view, required(want.spec))
            if kept:
                add(want, TIER_KEPT, frozenset(), kept)
            if want.queued and turn & contested:
                add(want, TIER_TURN, turn, turn & contested)
        rows.sort(key=lambda row: (row[0], row[3] is None))
        return [(want, turn, cards) for _, want, turn, cards in rows]

    def _reach(self, want: Want, cards: Iterable[int], turn: frozenset[int]) -> dict[int, Reach]:
        known = self.known.setdefault(standpoint(self.view, want, turn), {})
        holds = self._holds_against(want)
        return {
            d: reach_card(self.view, want, self.view.cards[d], holds, turn, known)
            for d in sorted(cards)
        }

    def _holds_against(self, want: Want) -> Mapping[int, Hold]:
        if not want.spec.vt2:
            return {**self.waited_for, **self.holds}
        return self.holds

    def _note_waiting_for(
        self, want: Want, claims: tuple[Claim, ...], reach: dict[int, Reach]
    ) -> None:
        """Note which cards this request would take if what nobody can move there went."""
        if not self.old_client or not want.queued:
            return
        stuck = {
            d
            for d, r in reach.items()
            if r.step == Step.NEVER
            and (r.occupants or (r.block is not None and r.block.code == "occupied"))
        }
        # Nobody leases them, so they are a nearer hope than a card that somebody holds.
        nearer = Step.CLEARING
        as_if = {d: replace(r, step=nearer) if d in stuck else r for d, r in reach.items()}
        goal = find_placement(claims, as_if, Step.HELD) or {}
        for d in stuck.intersection(d for chosen in goal.values() for d in chosen):
            self.waited_for.setdefault(d, Hold(want.id, want.tenant, want.priority, "plan"))

    def _go_first(self, want: Want, turn: frozenset[int], cards: frozenset[int]) -> None:
        """It gets these cards, or they are kept for it until they are free."""
        if want.id in self.verdicts or self._not_about_cards(want) is not None:
            return
        claims = required(want.spec)
        reach = self._reach(want, cards, turn)
        now = find_placement(claims, reach, Step.FREE)
        if now is not None:
            self.verdicts[want.id] = self._grant(want, now, reach, turn)
            return
        goal = find_placement(claims, reach, Step.HELD) if want.queued else None
        if goal is not None:
            chosen = {d for devices in goal.values() for d in devices}
            self._hold(want, chosen, "set_aside", start_of(self.view, chosen, reach))

    def _consider(self, want: Want, turn: frozenset[int]) -> Verdict:
        block = self._not_about_cards(want)
        if block is not None and block.code != "host_memory":
            return Verdict("wait", blocked=(block,))
        claims = required(want.spec)
        reach = self._reach(want, usable_cards(self.view, want.spec.claims), turn)
        if block is not None:
            return self._make_room_for(want, claims, reach, block)
        now = find_placement(claims, reach, Step.FREE)
        if now is not None:
            return self._grant(want, now, reach, turn)
        if not want.queued:
            return self._nudge(want, claims, reach)
        plan = find_placement(claims, reach, Step.CUT)
        if plan is not None:
            return self._prepare(want, plan, reach)
        self._ask(want, find_placement(claims, reach, Step.ASK), reach)
        self._set_aside(want, claims, reach)
        self._note_waiting_for(want, claims, reach)
        aside = tuple(
            d
            for d in sorted(reach)
            if reach[d].step <= Step.IDLE_MODEL
            and d in self.holds
            and self.holds[d].request_id == want.id
        )
        return Verdict("wait", set_aside=aside, blocked=explain(claims, reach))

    def _not_about_cards(self, want: Want) -> Block | None:
        """What keeps a request waiting whatever happens on the cards."""
        if want.impossible:
            return Block("no_fit")
        if want.dormant:
            return Block("dormant", until=want.dormant_until)
        if not want.spec.vt2:
            if want.paused:
                return Block("tenant_paused", tenant=want.tenant)
            # Only a stand-in is queued here; what its tenant is known to need has to be there.
            need = want.memory_need_gib if want.queued else None
            short = need and not hostmem.admits(self.view.limits, self.memory, want.priority, need)
            return Block("host_memory") if short else None
        if want.paused:
            return Block("tenant_paused", tenant=want.tenant)
        stuck_on = sorted(d for d, t in self.view.occupancy.unreleased.items() if t == want.tenant)
        if stuck_on:
            return Block("tenant_not_released", tuple(stuck_on), want.tenant)
        if want.retry_at is not None and self.view.now < want.retry_at:
            # Something is on the cards that no reading shows. Others may try meanwhile.
            return Block("memory_not_free", until=want.retry_at)
        need = want.memory_need_gib
        if not hostmem.admits(self.view.limits, self.memory, want.priority, need):
            return Block("host_memory")
        return None

    def _grant(
        self, want: Want, placement: Placement, reach: dict[int, Reach], turn: frozenset[int]
    ) -> Verdict:
        cards = {d for chosen in placement.values() for d in chosen}
        in_turn = bool(turn & cards)
        for claim in want.spec.claims:
            if claim.optional:
                left = {d: r for d, r in reach.items() if d not in cards}
                extra = find_placement([claim], left, Step.FREE)
                if extra is not None:
                    placement.update(extra)
                    cards.update(extra[claim.name])
        for d in cards:
            for id in own_models(self.view, want, self.view.cards[d]):
                # It goes on under this lease, whatever this round had in mind for it.
                self.taken_over.add(id)
                self.models.pop(id, None)
        self._drop_holds(want)
        self._hold(want, cards, "granted")
        self._spend_memory(want)
        return Verdict("grant", placement, in_turn=in_turn)

    def _prepare(self, want: Want, plan: Placement, reach: dict[int, Reach]) -> Verdict:
        """Start (or go on) freeing the cards of this plan, and hold them."""
        cards = {d for chosen in plan.values() for d in chosen}
        chosen_reach = {d: reach[d] for d in sorted(cards)}
        self._demand(want, cards, chosen_reach)
        self._drop_holds(want)
        self._hold(want, cards, "plan")
        self._spend_memory(want)
        return Verdict("prepare", plan, blocked=blocks(chosen_reach.values()))

    def _make_room_for(
        self, want: Want, claims: tuple[Claim, ...], reach: dict[int, Reach], short: Block
    ) -> Verdict:
        """The cards could be had, the host memory not: one thing of a worse class goes.

        The cheapest that is enough, on whatever card it is: idle models first, then for class 1 a
        busy model, then a lease. Nobody ends anything for a request that still could not start.
        """
        wait = Verdict("wait", blocked=(short,))
        if want.priority == BACKGROUND or not want.queued:
            return wait
        for_1 = want.priority == INTERACTIVE
        plan = find_placement(claims, reach, Step.CUT)
        if plan is None:
            return wait
        cards = {d for chosen in plan.values() for d in chosen}
        chosen_reach = {d: reach[d] for d in sorted(cards)}
        if not self.view.memory_measured or any(m.unloading for m in self.view.models.values()):
            # Somebody has just left: keep the cards and what is under way, and see what it gave.
            self._demand(want, cards, chosen_reach, only=Step.LEAVING)
        elif self._plan_frees_enough(want, chosen_reach):
            self._demand(want, cards, chosen_reach)
        elif (model := self._idle_model_with_enough(want)) is not None:
            self._demand_model(want, model)
        elif for_1 and (model := self._busy_model_with_enough(want)) is not None:
            self._demand_model(want, model)
            short = Block("host_memory", (), model.tenant, model.priority, model.until)
        elif for_1 and (lease := self._holder_with_enough(want, cards)) is not None:
            self._demand(want, cards, chosen_reach)
            devices = frozenset(lease.devices)
            demand = LeaseDemand("host_memory", devices, True, INTERACTIVE, want.id)
            self.leases[lease.id] = merge(self.leases.get(lease.id), demand)
            short = Block("host_memory", (), lease.tenant, lease.priority, lease.leaves_at)
        else:
            return wait
        self._drop_holds(want)
        self._hold(want, cards, "plan")
        self._spend_memory(want)
        return Verdict("prepare", plan, blocked=(short, *blocks(chosen_reach.values())))

    def _plan_frees_enough(self, want: Want, reach: Mapping[int, Reach]) -> bool:
        """The models that have to leave its cards anyway give the memory, too."""
        there = {o.id: o for r in reach.values() for o in r.occupants}
        if not there or any(o.kind == "lease" for o in there.values()):
            return False
        moving = any(o.step == Step.CUT or o.asked for o in there.values())
        if moving and want.priority != INTERACTIVE:
            return False
        freed = sum(self.view.models[id].commit_gib for id in there)
        return self._would_admit(want, freed, 0.0)

    def _idle_model_with_enough(self, want: Want) -> Occupant | None:
        """The smallest that is enough; else the largest, when all of them together are."""
        seen = [
            (model.commit_gib, model.id, reach_model(self.view, want, model))
            for model in self.view.models.values()
        ]
        idle = [row for row in seen if row[2].step == Step.IDLE_MODEL and row[0] > 0]
        enough = [row for row in idle if self._would_admit(want, row[0], 0.0)]
        if enough:
            return min(enough, key=lambda row: row[:2])[2]
        if idle and self._would_admit(want, sum(row[0] for row in idle), 0.0):
            return max(idle, key=lambda row: row[:2])[2]
        return None

    def _busy_model_with_enough(self, want: Want) -> Occupant | None:
        """One at a time: the one that is draining already, else the worst class, the smallest."""
        seen = [
            (model.commit_gib, reach_model(self.view, want, model))
            for model in self.view.models.values()
            if model.busy and self._would_admit(want, model.commit_gib, 0.0)
        ]
        able = [row for row in seen if row[1].step in (Step.CUT, Step.LEAVING) and row[1].outranked]
        best = min(able, key=lambda row: (not row[1].asked, -row[1].priority, row[0]), default=None)
        return best[1] if best is not None else None

    def _holder_with_enough(self, want: Want, cards: set[int]) -> Holder | None:
        """The one that has to leave anyway, else the worst class, else who loses least."""
        told = [id for id, d in self.leases.items() if d.reason_code == "host_memory"]
        found = [
            lease
            for lease in self.view.holders.values()
            if (not told or lease.id in told)  # one at a time
            and strictly_better(want, lease)
            and cut_refusal(self.view, want, lease) is None
            and self._would_admit(want, lease.commit_gib, lease.declared_gib)
        ]

        def cost(lease: Holder) -> tuple[object, ...]:
            noticed = lease.notice is not None and lease.notice.resource == "host_memory"
            in_plan = bool(cards.intersection(lease.devices))
            youth = (-lease.created_at, -lease.arrival)
            return (not noticed, not in_plan, -lease.priority, lease.lost_s, youth)

        return min(found, key=cost, default=None)

    def _would_admit(self, want: Want, commit_gib: float, declared_gib: float) -> bool:
        """Would there be room without somebody who uses and declared this much?"""
        free = self.memory.commit_free_gib
        if free is None:
            return False
        unused = self.memory.unused_gib - max(0.0, declared_gib - commit_gib)
        after = hostmem.assess(self.view.limits, free + commit_gib, [(unused, 0.0)])
        return hostmem.admits(self.view.limits, after, want.priority, want.memory_need_gib)

    def _spend_memory(self, want: Want) -> None:
        """What a grant or a plan needs is not there for those who come after it."""
        need = want.memory_need_gib or 0.0
        self.memory = replace(self.memory, unused_gib=self.memory.unused_gib + need)

    def _ask(self, want: Want, hoped: Placement | None, reach: dict[int, Reach]) -> None:
        """Ask those who can only be asked. Nobody is cut for a plan that hangs on a yes."""
        if hoped is None:
            return
        cards = {d for chosen in hoped.values() for d in chosen}
        self._demand(want, cards, {d: reach[d] for d in cards}, only=Step.ASK)

    def _nudge(self, want: Want, claims: tuple[Claim, ...], reach: dict[int, Reach]) -> Verdict:
        """A caller that does not queue: move idle models or ask, so that its next try works."""
        if want.may_nudge:
            for limit in (Step.IDLE_MODEL, Step.ASK):
                hoped = find_placement(claims, reach, limit)
                if hoped is not None:
                    cards = {d for chosen in hoped.values() for d in chosen}
                    self._demand(want, cards, {d: reach[d] for d in cards}, only=limit)
                    break
        return Verdict("wait", blocked=explain(claims, reach))

    def _set_aside(self, want: Want, claims: tuple[Claim, ...], reach: dict[int, Reach]) -> None:
        """Collect cards for the first of its tier, and for whoever has waited very long."""
        place = (want.outranks, tier(self.view, want))
        reserved = aging(self.view.limits, want.priority, want.waited_s) == "reserved"
        if place in self.headed and not reserved:
            return
        goal = find_placement(claims, reach, Step.HELD)
        if goal is None:
            return  # a card it needs will not come by waiting; holding others helps nobody
        self.headed.add(place)
        cards = {d for chosen in goal.values() for d in chosen}
        self._hold(want, cards, "set_aside", start_of(self.view, cards, reach))
        self._thin_out_models(want, cards, reach)

    def _thin_out_models(self, want: Want, cards: set[int], reach: dict[int, Reach]) -> None:
        """Only models are left in the way: those idle for long enough go one by one.

        Several on one card are seldom idle at the same moment, and the request would wait for
        that moment while the other cards stand empty for it.
        """
        in_the_way = [o for d in cards for o in reach[d].occupants]
        if any(o.kind == "lease" for o in in_the_way):
            return  # it may be hours, and the model would be back long before
        for occupant in in_the_way:
            if occupant.step == Step.IDLE_MODEL and not occupant.outranked:
                self._demand_model(want, occupant)

    # -- the tally ---------------------------------------------------------------------

    def _hold(
        self,
        want: Want,
        cards: Iterable[int],
        kind: Literal["granted", "plan", "set_aside"],
        starts_at: float | None = None,
    ) -> None:
        for d in cards:
            if kind != "granted" and _hold_against(want, d, self.holds) is not None:
                continue  # it could borrow this card now, not collect it: it is set aside already
            self.holds[d] = Hold(want.id, want.tenant, want.priority, kind, starts_at)

    def _drop_holds(self, want: Want) -> None:
        """It has found its cards: those kept for its turn are for others again."""
        for d in [d for d, hold in self.holds.items() if hold.request_id == want.id]:
            del self.holds[d]

    def _demand(
        self, want: Want, cards: set[int], reach: Mapping[int, Reach], only: Step | None = None
    ) -> None:
        for occupant in {(o.kind, o.id): o for r in reach.values() for o in r.occupants}.values():
            if only is not None and occupant.step != only:
                continue
            if occupant.kind == "model":
                if occupant.on_demand:
                    self._demand_model(want, occupant)
            elif occupant.on_demand or not want.queued:
                self._demand_lease(want, occupant, cards)

    def _demand_lease(self, want: Want, occupant: Occupant, cards: set[int]) -> None:
        lease = self.view.holders[occupant.id]
        forced = occupant.step != Step.ASK
        better = strictly_better(want, lease)
        # A lease that accepts preemption is only ever *asked* because its term is over.
        at_term = want.queued and not forced and lease.mode == "requeue"
        reason = "term_ended" if at_term else "higher_priority"
        if want.outranks and want.queued and not at_term:
            reason = "owner_override"
        needed = cards & set(lease.devices) if lease.can_shrink else set(lease.devices)
        demand = LeaseDemand(
            reason,
            frozenset(needed),
            forced,
            max(INTERACTIVE, class_against(want, lease)) if better else want.priority,
            want.id if want.queued else None,
        )
        self.leases[lease.id] = merge(self.leases.get(lease.id), demand)

    def _demand_model(self, want: Want, occupant: Occupant) -> None:
        model = self.view.models[occupant.id]
        reason = "higher_priority" if occupant.outranked else "idle"
        if _forces(want) and not occupant.outranked:
            reason = "force"
        # Background work that made room for something better has had its turn.
        restore = not occupant.outranked or model.priority < BACKGROUND
        by = max(INTERACTIVE, class_against(want, model))
        demand = ModelDemand(reason, by, want.id, occupant.outranked, restore)
        self.models.setdefault(model.id, demand)

    # -- not for a request -------------------------------------------------------------

    def _make_room_in_memory(self) -> None:
        level = self.view.memory.level
        if level not in ("short", "critical"):
            return
        idle = [
            m
            for m in self.view.models.values()
            if not m.unloading and protection(self.view, m, "memory") is None
        ]
        if idle and not any(m.unloading for m in self.view.models.values()):
            largest = max(idle, key=lambda m: (m.commit_gib, m.id))
            self.models[largest.id] = ModelDemand("host_memory")
        victim = memory_victim(self.view) if level == "critical" else None
        if victim is not None:
            self.leases[victim.id] = LeaseDemand("host_memory", frozenset(victim.devices), True)

    def _clear_reservations(self) -> None:
        """``preempt: true``: the owner decides, so class, guard and age do not matter."""
        reserved = {
            d: card.reservation
            for d, card in self.view.cards.items()
            if card.reservation is not None and card.reservation.preempt
        }
        settling = self.view.settling_until is not None
        for lease in self.view.holders.values():
            cards = {
                d for d in lease.devices if d in reserved and reserved[d].tenant != lease.tenant
            }
            if not cards or (settling and lease.notice is None):
                continue
            forced = lease.mode != "ask"
            if forced or lease.can_ask or lease.notice is not None:
                needed = cards if lease.can_shrink else set(lease.devices)
                demand = LeaseDemand("reservation", frozenset(needed), forced)
                self.leases[lease.id] = merge(self.leases.get(lease.id), demand)
        for model in self.view.models.values():
            here = [reserved[d] for d in model.devices if d in reserved]
            theirs = [reservation for reservation in here if reservation.tenant != model.tenant]
            owner = any(reservation.by_owner for reservation in theirs)
            if theirs and protection(self.view, model, "reservation", by_owner=owner) is None:
                demand_it = ModelDemand("reservation", outranked=True, restore=True)
                self.models.setdefault(model.id, demand_it)

    def _clear_pauses(self) -> None:
        """``preempt: true``: the paused tenants' own leases leave those cards, as above."""
        settling = self.view.settling_until is not None
        for pause in self.view.pauses:
            for lease in self.view.holders.values():
                cards = {d for d in lease.devices if pause.covers(lease.tenant, d)}
                if not pause.preempt or not cards or (settling and lease.notice is None):
                    continue
                forced = lease.mode != "ask"
                if forced or lease.can_ask or lease.notice is not None:
                    needed = cards if lease.can_shrink else set(lease.devices)
                    demand = LeaseDemand("owner_override", frozenset(needed), forced)
                    self.leases[lease.id] = merge(self.leases.get(lease.id), demand)

    def _grow_leases(self) -> None:
        """Fill optional claims late, from cards no waiting request could use."""
        waiting = [w for w in self.view.wants if w.queued]
        waiting = [w for w in waiting if self.verdicts[w.id].outcome != "grant"]
        wanted = usable_cards(self.view, (c for w in waiting for c in required(w.spec)))
        for lease in sorted(
            self.view.holders.values(), key=lambda h: (h.priority, h.created_at, h.arrival)
        ):
            for claim in lease.missing:
                self._grow(lease, claim, wanted)

    def _grow(self, lease: Holder, claim: Claim, wanted: frozenset[int]) -> None:
        spec = Spec(claims=(claim,), pids=lease.pids)
        since = lease.created_at
        want = Want(lease.id, lease.tenant, lease.priority, since, since, 0.0, spec, lease.outranks)
        known: Known = {}
        reach = {
            d: reach_card(self.view, want, self.view.cards[d], self.holds, frozenset(), known)
            for d in sorted(usable_cards(self.view, [claim]) - wanted)
        }
        found = find_placement([claim], reach, Step.FREE)
        if found is not None:
            self.grown.setdefault(lease.id, {}).update(found)
            self._hold(want, found[claim.name], "granted")
            return
        hoped = find_placement([claim], reach, Step.IDLE_MODEL)
        if hoped is not None:
            cards = set(hoped[claim.name])
            self._demand(want, cards, {d: reach[d] for d in cards}, only=Step.IDLE_MODEL)

    def _time_out_models(self) -> None:
        """A tenant with a time of its own: its models go when it is up, wanted or not."""
        for model in self.view.models.values():
            if model.id in self.taken_over:
                continue
            if model.by_timer and protection(self.view, model, "timer") is None:
                self.models.setdefault(model.id, ModelDemand("timer"))

    def _restorable(self) -> tuple[str, ...]:
        """The next displaced model that fits. One at a time: what a model takes of the host's
        memory shows only once it is up, and the next one has to be judged after that. Nobody
        waits for it, so it is admitted like background work, whatever its class; a commit charge
        that could not be read is unknown, not nothing."""
        if self.view.settling_until is not None or self.view.restoring:
            return ()
        for model in self.view.displaced:
            fits = all(self._takes_back(d, gib) for d, gib in model.gib.items())
            need = model.commit_gib or None
            enough = hostmem.admits(self.view.limits, self.memory, BACKGROUND, need)
            ready = self.view.now >= model.not_before
            if ready and fits and enough:
                return (model.id,)
        return ()

    def _takes_back(self, device: int, gib: float) -> bool:
        card = self.view.cards.get(device)
        return (
            card is not None
            and device not in self.holds
            and not (card.holders or card.models or card.clearing or card.stuck)
            and card.reservation is None
            and card.restoring_until is None
            and card.kept_until is None
            and not self.view.occupancy.blocks(device)
            and (card.free_gib or 0.0) >= gib
        )


def _timed_out(view: View, model: Model) -> bool:
    return not model.busy and model.yields_at is not None and view.now >= model.yields_at


def memory_victim(view: View) -> Holder | None:
    """Who has to end its process at ``critical`` (docs/BROKER.md section 7).

    One at a time: whoever was told already, and the next one only after a reading made since
    somebody left still says ``critical``.
    """
    able = [
        h
        for h in view.holders.values()
        if h.priority > INTERACTIVE and not h.outranks and h.mode != "ask"
    ]
    told = [h for h in able if h.notice is not None and h.notice.resource == "host_memory"]
    if told:
        return min(told, key=lambda h: h.id)
    if view.settling_until is not None or not view.memory_measured:
        return None
    candidates = [
        h
        for h in able
        if h.notice is None
        and _held_memory(h) > 0  # cutting one that holds nothing helps nobody
        and not _guarded(view, h)
    ]
    return max(candidates, key=lambda h: (h.priority, _held_memory(h), h.arrival), default=None)


def _held_memory(lease: Holder) -> float:
    return lease.commit_gib or lease.declared_gib


def merge(first: LeaseDemand | None, second: LeaseDemand) -> LeaseDemand:
    """Two demands on one lease: a forced one counts before an asked one, else the first.

    ``host_memory`` comes before the other forced ones: it takes more than giving back a card.
    """
    if first is None:
        return second
    if first.forced != second.forced:
        return first if first.forced else second
    if second.reason_code == "host_memory" and second.forced:
        first, second = second, first
    return replace(first, devices=first.devices | second.devices)


# -- words for the ticket ----------------------------------------------------------------


def start_of(view: View, cards: Iterable[int], reach: Mapping[int, Reach]) -> float | None:
    """When all of these cards can be free; ``None``: nobody can say."""
    latest = view.now
    for d in cards:
        block = reach[d].block
        if reach[d].step == Step.HELD and block is not None and block.until is not None:
            latest = max(latest, block.until)
        for occupant in reach[d].occupants:
            until = occupant.until
            if occupant.kind == "lease" and occupant.step >= Step.ASK:
                done_at = view.holders[occupant.id].done_at
                until = done_at if done_at is not None and done_at > view.now else until
            elif occupant.step in (Step.IDLE_MODEL, Step.LEAVING) and until is None:
                until = view.now
            if until is None:
                return None
            latest = max(latest, until)
    return latest


def blocks(reaches: Iterable[Reach]) -> tuple[Block, ...]:
    """The reasons on these cards, cards with the same reason together."""
    merged: dict[tuple[str, str | None, int | None, float | None], set[int]] = {}
    for reach in reaches:
        for o in reach.occupants:
            merged.setdefault((o.code, o.tenant, o.priority, o.until), set()).add(reach.card.index)
        if reach.block is not None:
            b = reach.block
            merged.setdefault((b.code, b.tenant, b.priority, b.until), set()).update(b.devices)
    return tuple(
        Block(code, tuple(sorted(devices)), tenant, priority, until)
        for (code, tenant, priority, until), devices in merged.items()
    )


def explain(claims: Sequence[Claim], reach: Mapping[int, Reach]) -> tuple[Block, ...]:
    """Why a request waits: every card it could use, and what is there."""
    relevant = [r for r in reach.values() if any(_could_take(c, r.card) for c in claims)]
    found = blocks(r for r in relevant if r.step != Step.FREE)
    small = tuple(
        r.card.index
        for r in relevant
        if r.step == Step.FREE and not any(_fits(c, r) for c in claims)
    )
    if small:
        found = (*found, Block("memory_not_free", small))
    return found or (Block("no_fit"),)


def estimate(view: View, want: Want) -> float | None:
    """When this request could start if nobody else waited; ``None``: nobody can say."""
    turn = turn_cards(view, want)
    claims = required(want.spec)
    reach = {
        d: reach_card(view, want, view.cards[d], {}, turn, {})
        for d in sorted(usable_cards(view, claims))
    }
    goal = find_placement(claims, reach, Step.HELD)
    if goal is None:
        return None
    return start_of(view, {d for chosen in goal.values() for d in chosen}, reach)


def satisfiable(cards: Iterable[Card], claims: Sequence[Claim]) -> bool:
    """Could this machine ever meet these claims, with nothing else on it?"""
    reach = {
        c.index: Reach(
            CardView(c.index, c.class_key, c.total_gib, c.free_gib, bare_gib=c.total_gib),
            Step.CLEARING,
        )
        for c in cards
    }
    return find_placement(claims, reach, Step.CLEARING) is not None
