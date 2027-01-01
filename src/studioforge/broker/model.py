# SPDX-License-Identifier: MIT-0
"""The broker's data: what it knows and what it wants done. No I/O, no clocks, no model code.

**Time.** Every ``*_at`` below is *broker time*: seconds on a clock that only moves forward and
stands still while the machine sleeps (:class:`Clock`). ``Override`` bounds and windows are the
exception: they are wall-clock, because a person said "until six o'clock".

**Effects.** The core never does anything itself. It appends an effect; the integration carries it
out and reports back through :meth:`Broker.observe <studioforge.broker.core.Broker.observe>`
(what is really there) or :meth:`Broker.grant_failed`.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal

INTERACTIVE = 1
REQUESTED = 2
BACKGROUND = 3
CLASS_NAMES = {INTERACTIVE: "interactive", REQUESTED: "requested", BACKGROUND: "background"}

#: The reserved tenant name of the person at the machine.
OWNER = "owner"
#: The tenant that this server's own model loads count as when nothing else is known.
SERVER_TENANT = "studioforge"


class BrokerRefusal(Exception):
    """A call the broker refuses. ``code`` is in ``docs/contracts/broker/errors.json``."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        param: str | None = None,
        retry_after_s: float | None = None,
        **details: Any,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.param = param
        self.retry_after_s = retry_after_s
        self.details = details


class Clock:
    """Broker time. ``mono`` is a monotonic source, ``wall`` the time of day.

    :meth:`tick` is called at every scheduler round. When a round comes more than ``stall_s``
    late (the machine slept, the loop hung), the gap is taken out, which extends every running time
    limit by exactly that much.
    """

    def __init__(
        self,
        mono: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
        *,
        start: float = 0.0,
        stall_s: float = 60.0,
    ) -> None:
        self._mono = mono
        self._wall = wall
        self._base = start - mono()
        self._stall_s = stall_s
        self._last = mono()

    def now(self) -> float:
        return self._mono() + self._base

    def wall(self) -> float:
        return self._wall()

    def to_wall(self, at: float) -> float:
        """The time of day of broker time ``at``, for display only."""
        return self._wall() + (at - self.now())

    def tick(self, expected_s: float) -> float:
        """Note a round; returns the gap that was taken out (0 normally)."""
        mono = self._mono()
        late = mono - self._last - expected_s
        self._last = mono
        if late <= self._stall_s:
            return 0.0
        self._base -= late
        return late


@dataclass(frozen=True)
class Limits:
    """``policy.settings`` (docs/BROKER.md section 12)."""

    tick_s: float = 5.0
    claim_s: float = 60.0
    request_keepalive_s: float = 900.0
    aged_after_s: float = 14400.0
    reserved_after_s: float = 43200.0
    term_class2_s: float = 14400.0
    term_class3_s: float = 43200.0
    min_runtime_s: float = 120.0
    guard_max_s: float = 4500.0
    guard_class3_max_s: float = 1200.0
    cut_yield_s: float = 1800.0
    notice_delivery_s: float = 20.0
    reacquire_hold_s: float = 60.0
    override_max_s: float = 604800.0
    grace_default_s: float = 45.0
    grace_min_s: float = 5.0
    grace_max_s: float = 180.0
    preempt_limit_per_hour: float = 3
    resident_min_stay_s: float = 60.0
    idle_yield_class2_s: float = 120.0
    idle_yield_class3_s: float = 30.0
    idle_yield_class1_s: float = 1800.0
    restore_cooldown_s: float = 180.0
    settling_s: float = 120.0
    pinned_idle_evict_after_s: float | None = None
    presence_away_after_s: float = 300.0
    queue_per_tenant: float = 20
    queue_per_key: float = 100
    queue_total: float = 200
    event_streams: float = 32
    #: What every admission and every load leaves free. In the server it is
    #: ``planner.min_commit_free_gb``, whatever a policy says (:meth:`with_reserve`).
    host_reserve_gib: float = 4.0
    host_low_gib: float = 8.0
    host_short_gib: float = 4.0
    host_critical_gib: float = 2.0
    disk_low_gib: float = 20.0
    disk_critical_gib: float = 5.0
    occupied_process_mib: float = 512.0
    occupied_unattributed_mib: float = 1536.0
    occupied_confirm_s: float = 10.0
    leftover_mib: float = 1536.0
    ended_lease_keep_s: float = 86400.0
    ended_request_keep_s: float = 604800.0
    clamp_vt1: bool = False
    vt1_refuse_occupied: bool = False
    vt1_preempts: bool = True
    vt1_reacquire_hold: bool = False
    vt1_defaults: bool = False

    def with_reserve(self, gib: float) -> Limits:
        """With this reserve, and no mark at which the broker takes away what a load was just
        allowed to use: ``short`` is never above the reserve."""
        short = min(self.host_short_gib, gib)
        return replace(
            self,
            host_reserve_gib=gib,
            host_short_gib=short,
            host_critical_gib=min(self.host_critical_gib, short),
        )

    @classmethod
    def from_settings(cls, settings: dict[str, Any] | None) -> Limits:
        """Defaults with ``settings`` over them. ``ValueError`` names a wrong entry."""
        known = {f.name: f for f in fields(cls)}
        values: dict[str, Any] = {}
        for name, value in (settings or {}).items():
            if name not in known:
                raise ValueError(f"settings.{name} is not a setting of the broker")
            default = known[name].default
            if isinstance(default, bool):
                if not isinstance(value, bool):
                    raise ValueError(f"settings.{name} must be true or false")
            elif value is None:
                if name != "pinned_idle_evict_after_s":
                    raise ValueError(f"settings.{name} must be a number")
            elif isinstance(value, bool) or not isinstance(value, int | float) or not value >= 0:
                raise ValueError(f"settings.{name} must be a number, 0 or more")
            elif value > 1e9:
                raise ValueError(f"settings.{name} must be at most 1e9")
            elif name == "tick_s" and not 1 <= value <= 60:
                raise ValueError("settings.tick_s must be 1 to 60")
            values[name] = value
        return cls(**values)


# -- what is there -----------------------------------------------------------------------


@dataclass(frozen=True)
class Card:
    index: int
    class_key: str
    total_gib: float
    #: Measured. ``None``: this card cannot be read; nothing is granted on it.
    free_gib: float | None


@dataclass(frozen=True)
class Process:
    """One process's memory on one card. ``started`` tells a reused pid from the old one."""

    device: int
    pid: int
    started: float
    gib: float
    #: ``server``: a model process of this server; ``desktop``: known to be harmless; else other.
    kind: Literal["server", "desktop", "other"] = "other"
    name: str = ""
    #: This pid's ancestors, so that a child counts for the lease that named its parent.
    parents: tuple[int, ...] = ()


@dataclass(frozen=True)
class Resident:
    """A loaded model of this server."""

    id: str
    devices: tuple[int, ...]
    gib: dict[int, float]
    tenant: str | None = None
    priority: int = BACKGROUND
    busy: bool = False
    pinned: bool = False
    ready_at: float = 0.0
    last_used_at: float = 0.0
    #: The lease it was loaded under. Such a model lives and dies with that lease.
    lease_id: str | None = None
    commit_gib: float = 0.0
    #: It is still being loaded (``busy`` as well).
    loading: bool = False
    #: The tenant that had it loaded, whoever uses it now: its consent is what counts. The label
    #: itself when no policy row knows it.
    loaded_for: str | None = None
    #: Somebody who did not agree to be interrupted has a request running on it.
    protected_use: bool = False
    #: Its own idle time, after which the server unloads it; ``None`` or 0: never.
    ttl_s: float | None = None


@dataclass(frozen=True)
class Reading:
    """One round of measurements. ``cards == ()`` or ``probe_ok=False``: grant nothing."""

    cards: tuple[Card, ...]
    #: ``None``: memory per process cannot be read; then the cards' totals decide.
    processes: tuple[Process, ...] | None = ()
    residents: tuple[Resident, ...] = ()
    probe_ok: bool = True
    commit_limit_gib: float | None = None
    commit_free_gib: float | None = None
    #: The disk this server keeps its data on. Shown, never scheduled.
    disk_total_gib: float | None = None
    disk_free_gib: float | None = None
    #: The disk the models are on; ``None``: it is gone, or was not read.
    model_disk_total_gib: float | None = None
    model_disk_free_gib: float | None = None
    #: Commit charge per process id, for the processes that leases name.
    process_commit_gib: dict[int, float] = field(default_factory=dict)

    def disks(self) -> dict[str, float | None]:
        """Free GiB by the disk's name in the state."""
        return {"system_disk": self.disk_free_gib, "model_disk": self.model_disk_free_gib}


# -- who asks ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Caller:
    """The caller of one operation, as authentication established it."""

    #: ``key:<id>``, ``owner`` (signed in at the panel) or ``local``.
    actor: str
    scope: Literal["read", "inference", "models", "admin"] = "inference"
    #: The ``X-SF-Client`` label. It chooses among the key's tenants, and says which of the
    #: programs that share a key this is.
    label: str | None = None
    #: ``X-SF-Job``: the ``job_id`` of the lease or ticket the caller says is its own.
    job: str | None = None

    @property
    def is_admin(self) -> bool:
        return self.scope == "admin"

    @property
    def is_owner(self) -> bool:
        """A person at the panel."""
        return self.actor == OWNER

    @property
    def key_id(self) -> str | None:
        return self.actor[4:] if self.actor.startswith("key:") else None


# -- what is wanted, and held --------------------------------------------------------------


@dataclass(frozen=True)
class Claim:
    name: str = "main"
    devices: tuple[int, ...] | None = None
    count: int = 1
    class_key: str | None = None
    #: Several classes will do; empty: as ``class_key`` says.
    class_keys: tuple[str, ...] = ()
    min_free_gib: float = 0.0
    prefer: tuple[int, ...] = ()
    avoid: tuple[int, ...] = ()
    optional: bool = False


@dataclass(frozen=True)
class Spec:
    """One acquire, checked and in the broker's words."""

    claims: tuple[Claim, ...] = (Claim(),)
    priority: int | None = None
    #: ``None``: the client did not say.
    host_memory_gib: float | None = None
    expected_duration_s: float | None = None
    grace_s: float | None = None
    ttl_s: float | None = 90.0
    max_wait_s: float = 86400.0
    #: How long the ticket lives without anybody asking; ``None``: ``request_keepalive_s``.
    keepalive_s: float | None = None
    #: The client said ``preempt_notice`` / ``shrink``.
    accepts_preemption: bool = False
    can_shrink: bool = False
    #: ``vt.2`` in any way (queueing, capabilities, protocol). ``False``: a ``vt.1`` caller.
    vt2: bool = True
    on_behalf_of: str | None = None
    job_id: str | None = None
    label: str | None = None
    holder: str | None = None
    model_ids: tuple[str, ...] = ()
    vacate_url: str | None = None
    pids: tuple[int, ...] = ()
    #: ``vt.1`` only: idle pinned and better-class models on the cards give way, and come back.
    force: bool = False
    #: Whatever else the integration needs back at the grant (callback, instances, exact ...).
    #: The core never reads it, never shows it, and hands it back with the :class:`GrantLease`.
    passthrough: dict[str, Any] = field(default_factory=dict, repr=False)


RequestPhase = Literal["queued", "preparing", "granted", "cancelled", "expired", "failed"]
LeasePhase = Literal["pending_claim", "active", "preempting", "released", "expired", "preempted"]
PreemptMode = Literal["requeue", "unload", "ask"]


@dataclass
class Request:
    id: str
    spec: Spec
    actor: str
    tenant: str
    priority_requested: int
    priority: int
    clamped_by: str | None
    #: Original time. A successor keeps it.
    created_at: float
    #: When THIS ticket was made (``max_wait_s`` runs from here).
    queued_at: float
    last_asked_at: float
    phase: RequestPhase = "queued"
    #: Cards chosen while ``preparing``: ``{claim name: devices}``.
    plan: dict[str, tuple[int, ...]] | None = None
    #: Cards set aside for it as they free up.
    set_aside: tuple[int, ...] = ()
    blocked_by: list[dict[str, Any]] = field(default_factory=list)
    has_callback: bool = False
    predecessor_lease: str | None = None
    successor_request: str | None = None
    lease_id: str | None = None
    ended_at: float | None = None
    error: str | None = None
    #: Time already held under the same job before a preemption; counts towards the term.
    term_used_s: float = 0.0
    #: This ticket already replaces an unclaimed grant; the next one missed makes it dormant.
    claim_missed: bool = False
    #: Unclaimed grants in a row, and before when asking does not wake a dormant ticket.
    claims_missed: int = 0
    dormant_until: float | None = None
    load_failures: int = 0
    #: Keeps its place and is passed over until its owner asks about it.
    dormant: bool = False
    #: The label it was asked with, and how the tenant was found (``PolicyBook.match``).
    owner_label: str | None = None
    matched_by: str = "default"
    #: Seconds that the tickets it continues have waited. Time held does not count.
    waited_before_s: float = 0.0
    #: The request its predecessor was cut for: it ranks after that one while it waits, and at
    #: most until ``behind_until``.
    behind: str | None = None
    behind_until: float | None = None
    #: Its place among its equals, when that is not ``created_at``: a job that handed over at the
    #: end of its term goes behind those that waited meanwhile.
    place_at: float | None = None
    #: Breaks every tie of times: clocks are coarse, and many requests can share one instant.
    #: Rises by one per request; a successor keeps it along with the original time.
    arrival: int = 0
    #: Grants of it that could not be carried out, and when the next one may be tried.
    grant_failures: int = 0
    retry_at: float | None = None
    #: What its predecessor was measured using when it was cut for host memory. It needs at least
    #: that, whatever it declared.
    memory_floor_gib: float | None = None
    #: The place of a caller that cannot queue (docs/BROKER.md section 18): it makes room like any
    #: ticket and is never granted. Its cards are held until the caller itself asks again.
    #: Which of the caller's programs it is for; ``None``: an ordinary ticket.
    stand_in: str | None = None
    #: A stand-in whose cards (and memory) are free now.
    ready: bool = False
    #: It has been ready at some time, whatever happened to its cards since.
    was_ready: bool = False
    #: It was refused again after that: it is not kept a third time.
    ready_refused: bool = False

    @property
    def waiting(self) -> bool:
        return self.phase in ("queued", "preparing")


@dataclass
class Preemption:
    id: str
    reason_code: str
    resource: Literal["gpu", "host_memory"]
    devices: tuple[int, ...]
    by_priority: int | None
    #: The request it is for; ``None`` for an owner's action or a memory shortage.
    for_request: str | None
    started_at: float
    deadline_at: float
    #: ``True``: the lease ends at the deadline. ``False``: it is only asked.
    forced: bool
    #: Rises within a lease whenever something about its notice gets worse, and never repeats.
    seq: int = 1
    #: When its holder has seen it; its whole grace runs from then.
    delivered_at: float | None = None
    grace_s: float = 0.0


@dataclass
class Lease:
    id: str
    spec: Spec
    actor: str
    tenant: str
    priority_requested: int
    priority: int
    clamped_by: str | None
    #: ``{claim name: devices}``.
    placement: dict[str, tuple[int, ...]]
    created_at: float
    renewed_at: float
    #: The request's original time, for the successor.
    requested_at: float
    preempt_mode: PreemptMode = "ask"
    phase: LeasePhase = "pending_claim"
    preemption: Preemption | None = None
    guard_until: float | None = None
    #: A guard was used and no checkpoint has passed since.
    guard_spent: bool = False
    checkpoint_at: float | None = None
    expected_remaining_s: float | None = None
    pids: tuple[int, ...] = ()
    #: ``(pid, started)`` pairs the pids were matched to, so a reused number does not count.
    processes: tuple[tuple[int, float], ...] = ()
    usage_mismatch: bool = False
    request_id: str | None = None
    predecessor_lease: str | None = None
    successor_request: str | None = None
    ended_at: float | None = None
    end_reason: str | None = None
    term_used_s: float = 0.0
    term_started_at: float = 0.0
    claim_missed: bool = False
    claims_missed: int = 0
    #: Known from before a restart and not heard of since.
    unconfirmed: bool = False
    #: A lease of the ``vt.1`` book, seen through :meth:`Broker.observe_foreign_lease`.
    foreign: bool = False
    #: When its holder claimed it; ``None``: not yet (``claim_s`` runs from ``renewed_at``).
    claimed_at: float | None = None
    #: It got its cards by the turn rule: until then the window's own work does not cut it.
    turn_until: float | None = None
    #: Exact loads that failed in a row on this job.
    load_failures: int = 0
    #: As on the request.
    owner_label: str | None = None
    matched_by: str = "default"
    waited_before_s: float = 0.0
    #: The highest ``Preemption.seq`` so far.
    notice_seq: int = 0
    #: The highest ``checkpoint_seq`` its client sent.
    checkpoint_seq: int | None = None
    #: The guard holds against class 1 too (it was set by a lease that counted as class 2).
    guard_strong: bool = False
    #: Granted in a window: it goes on counting as class 2 against all but these tenants until
    #: ``window_until``, which moves along while the window is open.
    window_tenants: tuple[str, ...] = ()
    window_until: float | None = None
    #: See :attr:`Request.arrival`.
    arrival: int = 0
    #: See :attr:`Request.memory_floor_gib`.
    memory_floor_gib: float | None = None
    #: The request it was cut for.
    cut_for: str | None = None

    @property
    def devices(self) -> tuple[int, ...]:
        return tuple(sorted({d for cards in self.placement.values() for d in cards}))

    @property
    def standing(self) -> bool:
        return self.phase in ("pending_claim", "active", "preempting")


@dataclass
class Override:
    id: str
    kind: Literal["reserve_devices", "priority", "outrank_all", "pause_tenant"]
    #: ``panel`` or ``key``.
    origin: Literal["panel", "key"]
    set_by: str
    created_wall: float
    devices: tuple[int, ...] = ()
    #: Who reserved cards are for; ``"owner"`` or ``None`` (nobody) included.
    tenant: str | None = None
    target: dict[str, str] = field(default_factory=dict)
    #: ``pause_tenant``: whom it keeps off ``devices`` (off every card when that is empty).
    target_tenants: tuple[str, ...] = ()
    priority: int | None = None
    preempt: bool = False
    from_wall: float | None = None
    until_wall: float | None = None
    client_ref: str | None = None
    #: ``reserve_devices``: the system memory it will use. Shown in the plan, kept from nobody.
    host_memory_gib: float | None = None

    def active(self, wall: float) -> bool:
        return (self.from_wall is None or wall >= self.from_wall) and (
            self.until_wall is None or wall < self.until_wall
        )


# -- effects -----------------------------------------------------------------------------


@dataclass(frozen=True)
class GrantLease:
    """Write this lease into the lease book, in one step. If that fails: ``grant_failed``."""

    lease_id: str
    tenant: str
    holder: str
    devices: tuple[int, ...]
    priority: int
    ttl_s: float | None
    spec: Spec


@dataclass(frozen=True)
class EndLease:
    """Take the lease out of the book. ``unload``: stop the server's own models under it."""

    lease_id: str
    devices: tuple[int, ...]
    unload: bool
    reason: str
    #: As :attr:`UnloadResident.ref`.
    ref: str | None = None


@dataclass(frozen=True)
class ShrinkLease:
    """The lease goes on with ``devices`` only (or with more: an optional claim was added)."""

    lease_id: str
    devices: tuple[int, ...]


@dataclass(frozen=True)
class AskToVacate:
    """Send the ``vt.1`` vacate request to this lease's ``vacate_url``, once."""

    lease_id: str
    devices: tuple[int, ...]
    requester: str
    requester_priority: int
    deadline_s: float


@dataclass(frozen=True)
class DrainResident:
    """Route no new requests to this model; it is unloaded at the deadline at the latest."""

    resident_id: str
    deadline_s: float


@dataclass(frozen=True)
class UndrainResident:
    """It may stay after all."""

    resident_id: str


@dataclass(frozen=True)
class UnloadResident:
    """Unload this model. ``forced``: a better class needs the card and the grace is over."""

    resident_id: str
    devices: tuple[int, ...]
    forced: bool
    reason: str
    #: The class it makes room for: a request of that class or better on it saves it.
    by_priority: int | None = None
    #: The decision it carries out (``Decision.detail["ref"]``), for the server's eviction list.
    ref: str | None = None


@dataclass(frozen=True)
class RestoreResident:
    """Load this model again, exactly as it was, at its own class. Failure is not retried."""

    resident_id: str
    devices: tuple[int, ...]


Effect = (
    GrantLease
    | EndLease
    | ShrinkLease
    | AskToVacate
    | DrainResident
    | UndrainResident
    | UnloadResident
    | RestoreResident
)


@dataclass(frozen=True)
class EventNote:
    """Something happened. :mod:`studioforge.broker.events` makes a CloudEvent of it."""

    type: str
    subject: str
    #: Whose it is; ``None`` for things that concern everybody (cards, memory, policy).
    tenant: str | None
    data: dict[str, Any]


@dataclass(frozen=True)
class AuditNote:
    actor: str
    action: str
    target: str
    old: dict[str, Any] | None = None
    new: dict[str, Any] | None = None
    #: Whose lease, request or model it was; ``None``: no single tenant's.
    tenant: str | None = None


@dataclass(frozen=True)
class Decision:
    """One thing the broker decided, and why: what an operator reads afterwards.

    ``rule`` is the rule of docs/BROKER.md that fired. ``displaced`` says who had to give way:
    ``{"what": "lease" | "model", "tenant", "priority", "devices", "lease_id"?}``. Never a prompt, a
    model id, a holder's text or a key.
    """

    kind: str
    rule: str
    tenant: str | None = None
    priority: int | None = None
    request_id: str | None = None
    lease_id: str | None = None
    devices: tuple[int, ...] = ()
    displaced: tuple[dict[str, Any], ...] = ()
    detail: dict[str, Any] = field(default_factory=dict)
