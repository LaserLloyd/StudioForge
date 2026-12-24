# SPDX-License-Identifier: MIT-0
"""What the model manager asks the broker, without ever waiting for it.

The broker decides on its own thread and behind its own lock. The event loop must not wait for
either, so after every call the broker leaves an :class:`~studioforge.broker.core.Outlook`: its
standing decisions, immutable. :class:`BrokerGate` answers from the last one.

``manager.broker_gate`` is ``None`` unless the broker decides (``broker.mode: enforce``). That one
assignment is the kill switch: from then on nothing in here is asked, and everything is as it was
before there was a broker. An outlook older than :data:`STALE_S` counts as none, too.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from studioforge.broker.classic import load_key
from studioforge.broker.core import CardNote, Outlook
from studioforge.broker.model import BACKGROUND, INTERACTIVE, Caller
from studioforge.broker.policy import PolicyBook, _Unset, clean_label
from studioforge.errors import ModelBusyError, StudioForgeError
from studioforge.logging import get_logger

log = get_logger(__name__)

#: A picture older than this says nothing: the broker hangs, and must not stand in anybody's way.
STALE_S = 60.0
RETRY_AFTER_S = 5.0
#: How long a load waits for room to be made, at most.
ROOM_WAIT_S = 75.0
ROOM_POLL_S = 0.5
#: Users of a model that are remembered.
MAX_USERS = 20
#: Loads the server starts by itself; they may not take a card kept for a returning holder.
OWN_ACCORD = ("pin-reconcile", "autoload", "rebalance", "priority-restore", "broker-restore")
#: A person at the panel decides for themselves.
BY_HAND = ("gui",)


@dataclass
class CallNote:
    """The request that is being served in this context."""

    caller: Caller
    #: ``X-SF-Lease``.
    lease_id: str | None = None
    #: Its class, once :meth:`BrokerGate.admit` has looked at it.
    priority: int | None = None


#: Set by the auth middleware; tasks started for a request inherit it.
CURRENT_CALL: ContextVar[CallNote | None] = ContextVar("sf_broker_call", default=None)


@dataclass(frozen=True)
class _Placing:
    model_id: str
    priority: int
    source: str


_PLACING: ContextVar[_Placing | None] = ContextVar("sf_broker_placing", default=None)


@dataclass(frozen=True)
class _Use:
    priority: int
    at: float


class BrokerGate:
    """``ask_room(caller, model_id, priority, need_gib, devices, memory_gib)`` makes a stand-in and
    returns its id; ``room_ready(id)``: ``None`` when it is gone; ``end_room(caller, model_id)``
    ends it. All of them leave the event loop by themselves."""

    def __init__(
        self,
        policy: PolicyBook,
        *,
        ask_room: Callable[..., Awaitable[str | None]],
        room_ready: Callable[[str], Awaitable[bool | None]],
        end_room: Callable[[Caller, str], Awaitable[None]],
        loader: Callable[[str], str | None] = lambda _model_id: None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._policy = policy
        self._ask_room = ask_room
        self._room_ready = room_ready
        self._end_room = end_room
        self._loader = loader
        #: Models that are being unloaded this moment -> class they make room for.
        self.going: dict[str, int] = {}
        #: Loads that room was made for: ``(model, caller)``.
        self._rooms: set[tuple[str, Caller]] = set()
        self._tasks: set[asyncio.Future[Any]] = set()
        self._clock = clock
        self._published: tuple[float, Outlook] | None = None
        #: Model -> tenant -> its best class and when it last called.
        self._users: dict[str, dict[str, _Use]] = {}

    # -- from the broker -------------------------------------------------------------------

    def publish(self, outlook: Outlook) -> None:
        """From any thread."""
        self._published = (self._clock(), outlook)

    def outlook(self) -> Outlook | None:
        """For what stands in somebody's way: only while the broker sees the machine. With a sick
        probe no drain ends and no card comes free, so nobody is held off for it either."""
        view = self._recent()
        return view if view is not None and view.healthy else None

    def _recent(self) -> Outlook | None:
        """For what protects: also while the cards cannot be read. ``None`` when the broker has said
        nothing for :data:`STALE_S`, or has not measured for that long."""
        found = self._published
        if found is None:
            return None
        since = self._clock() - found[0]
        view = found[1]
        return None if since > STALE_S or since + view.at - view.read_at > STALE_S else view

    def _broker_now(self) -> float:
        found = self._published
        return 0.0 if found is None else found[1].at + (self._clock() - found[0])

    # -- calls -----------------------------------------------------------------------------

    def class_of(self, model_id: str, requested: int | None, standing: int) -> int:
        """The class of the call in this context; one that nobody mapped keeps today's."""
        note = CURRENT_CALL.get()
        if note is None:
            return requested or standing
        return self._identify(note.caller, model_id, requested, standing)[1]

    def class_of_load(self, model_id: str, standing: int, lease_class: int | None) -> int:
        """The class of a load that states none: its lease's (``settings.vt1_defaults``), or that
        of the program that asks; never worse than the model's own."""
        named = self.class_of(model_id, None, standing)
        if lease_class is not None and self._policy.limits.vt1_defaults:
            named = min(named, lease_class)
        return min(standing, named)

    def _identify(
        self, caller: Caller, model_id: str, requested: int | None, standing: int
    ) -> tuple[str | None, int]:
        found = self._policy.identify_call(caller, model_id, requested)
        if not found.by_rule and self._policy.match(caller)[1] == "default":
            return None, requested or standing
        return found.tenant, found.effective.priority

    def admit(self, model_id: str, requested: int | None, standing: int) -> None:
        """Raise ``503 priority_hold`` when this model is being moved for a better class.

        A call of that class, or a better one, goes through: the model then counts as its own, and
        the broker lets it stay.
        """
        note = CURRENT_CALL.get()
        priority = self.class_of(model_id, requested, standing)
        if note is not None:
            note.priority = priority
        view = self.outlook()
        by = view.draining.get(model_id) if view is not None else None
        by = self.going.get(model_id, by)
        if by is not None and priority > by:
            raise ModelBusyError(
                f"'{model_id}' is making room for priority {by} work; requests of a lower priority "
                f"are held off until that is done. Retry shortly.",
                code="priority_hold",
                details={
                    "retry_after_s": RETRY_AFTER_S,
                    "priority_hold": {"model_id": model_id, "priority": by},
                },
            )

    def note_use(self, model_id: str) -> tuple[int | None, str | None]:
        """A request begins on this model. Returns its class and tenant, for the list of what is
        in flight."""
        note = CURRENT_CALL.get()
        if note is None:
            return None, None
        tenant, priority = self._identify(
            note.caller, model_id, note.priority, note.priority or BACKGROUND
        )
        if tenant is not None:
            users = self._users.setdefault(model_id, {})
            users[tenant] = _Use(priority, time.time())
            while len(users) > MAX_USERS:
                del users[min(users, key=lambda t: users[t].at)]
        return priority, tenant

    def forget_models(self, there: set[str]) -> None:
        for gone in [m for m in list(self._users) if m not in there]:
            self._users.pop(gone, None)

    def whose(self, instance: Any, loaded_by: str | None) -> tuple[str | None, int]:
        """``(tenant, class)`` a loaded model counts as: the best of those who use it.

        A user counts while its tenant's own idle time runs (a chat: 30 minutes), else for as long
        as its request runs. Called from the broker's thread; reads copies.
        """
        described = list(getattr(instance, "in_flight", ()))
        in_flight = [e.priority for e in described if e.priority is not None]
        best = (min([instance.priority, *in_flight]), loaded_by)
        now = time.time()
        started = instance.started_at or 0.0
        for tenant, use in list(self._users.get(instance.model_id, {}).items()):
            own_time = self._policy.tenant(tenant).evict_after_s
            lasts = 0.0 if isinstance(own_time, _Unset) else own_time
            running = any(getattr(e, "tenant", None) == tenant for e in described)
            fresh = lasts is None or now - use.at < lasts
            if use.at >= started and (running or fresh) and use.priority <= best[0]:
                best = (use.priority, tenant)
        return best[1], best[0]

    # -- placing models --------------------------------------------------------------------

    @contextlib.contextmanager
    def placing(self, model_id: str, priority: int, source: str) -> Iterator[None]:
        """Around the planning of a real load; previews see the cards as ever."""
        token = _PLACING.set(_Placing(model_id, priority, source))
        try:
            yield
        finally:
            _PLACING.reset(token)

    def barred(self, model_id: str | None) -> frozenset[int]:
        """Cards the load that is being planned here must leave alone."""
        load, view = _PLACING.get(), self.outlook()
        if load is None or view is None or load.model_id != model_id:
            return frozenset()
        if load.source.startswith(BY_HAND):
            return frozenset()
        note = CURRENT_CALL.get()
        tenant = (
            self._policy.identify_call(note.caller, load.model_id, load.priority).tenant
            if note is not None
            else None
        )
        return frozenset(d for d, card in view.cards.items() if self._bars(card, load, tenant))

    def _bars(self, card: CardNote, load: _Placing, tenant: str | None) -> bool:
        now = self._broker_now()
        view = self.outlook()
        if card.reserved is not None:
            whom, until = card.reserved
            if (until is None or now < until) and (whom is None or whom != tenant):
                return True
        if tenant is not None and tenant in card.paused:
            return True
        if card.hold is not None:
            _, holder, priority, key = card.hold
            own = key == load_key(load.model_id) or (tenant is not None and tenant == holder)
            if not own and priority <= load.priority:
                return True
        by_itself = load.source.startswith(OWN_ACCORD)
        if by_itself and card.kept_until is not None and now < card.kept_until:
            return True
        return card.occupied and view is not None and view.refuse_occupied

    def keeps(self, model_id: str, against: int) -> bool:
        """The answers of :func:`studioforge.broker.scheduler.protection` for whoever evicts by
        itself. A model whose tenant did not agree to be moved stays, but for its own tenant."""
        load, view, note = _PLACING.get(), self._recent(), CURRENT_CALL.get()
        keep = view.kept.get(model_id) if view is not None else None
        # Asked of the model itself as well: it may be newer than the picture.
        movers = self._policy.movers_of(self._loader(model_id))
        if movers is None and keep is not None:
            movers = keep.moves_for
        if movers is not None:
            return note is None or not self._is_one_of(note.caller, movers)
        if keep is None:
            return False
        if load is not None and load.source.startswith(BY_HAND):
            return False
        return against >= keep.priority

    def stays_after(self, model_id: str, lease: Any) -> bool:
        """A lease that named it ends. Did a tenant load it that did not agree to that?"""
        movers = self._policy.movers_of(self._loader(model_id))
        if movers is None:
            return False
        return not self._is_one_of(
            Caller("lease", label=lease.holder_label or lease.holder), movers
        )

    def _is_one_of(self, caller: Caller, movers: frozenset[str]) -> bool:
        """By tenant, or by its own label when its key makes it count as another tenant."""
        return self._policy.identify(caller) in movers or clean_label(caller.label) in movers

    def is_away(self, model_id: str) -> bool:
        """The broker took it down, or brings it back itself: nobody else reloads it unasked."""
        view = self._recent()
        return view is not None and model_id in view.away

    def owns_lease(self, lease_id: str) -> bool:
        view = self._recent()
        return view is not None and lease_id in view.own_leases

    def refuse_closing(self, lease_id: str | None) -> None:
        """Nothing is loaded under a lease that is about to end: it would eat the grace."""
        view = self.outlook()
        if view is not None and lease_id is not None and lease_id in view.closing:
            raise StudioForgeError(
                "This lease is about to end; nothing was loaded.",
                code="preempting",
                status_code=503,
                details={"retry_after_s": RETRY_AFTER_S, "lease_id": lease_id},
            )

    def needs_check(self, caller: Caller, lease_id: str | None) -> bool:
        """Could this be a call under a lease that was cut, or is about to be? Costs no lock."""
        view = self._recent()
        if view is None:
            return False
        label = (caller.label or "").lower()
        return (lease_id or "") in view.closing or any(
            cut.lease_id == lease_id or label in cut.labels for cut in view.cut
        )

    # -- making room -----------------------------------------------------------------------

    async def make_room(
        self,
        model_id: str,
        priority: int,
        error: StudioForgeError,
        *,
        devices: tuple[int, ...] | None,
        size_bytes: int | None = None,
        wait_s: float = ROOM_WAIT_S,
    ) -> bool:
        """A load was refused. ``True``: those in its way are gone, plan again.

        ``size_bytes``: of its file, for a refusal that does not say how much it takes.
        """
        need = _need_gib(error, size_bytes)
        memory = (error.details or {}).get("required_commit_gib")
        note = CURRENT_CALL.get()
        if priority >= BACKGROUND or need is None or note is None:
            return False
        load = _PLACING.get()
        if load is not None and load.source.startswith(OWN_ACCORD):
            return False  # nobody asked for this load, so nobody moves for it
        request_id = await self._ask_room(note.caller, model_id, priority, need, devices, memory)
        if request_id is None:
            return False
        self._rooms.add((model_id, note.caller))
        log.info("a load waits while room is made for it", model_id=model_id, priority=priority)
        end = self._clock() + wait_s
        while self._clock() < end:
            ready = await self._room_ready(request_id)
            if ready is None or self.outlook() is None:
                return False
            if ready:
                return True
            await asyncio.sleep(ROOM_POLL_S)
        return False

    def room_used(self, model_id: str) -> None:
        """The load is over, one way or the other: what was kept for it is anybody's."""
        note = CURRENT_CALL.get()
        if note is not None and (model_id, note.caller) in self._rooms:
            self._rooms.discard((model_id, note.caller))
            self._start(self._end_room(note.caller, model_id))

    def hint_room(self, model_id: str, standing: int, size_bytes: int | None) -> None:
        """A load is refused before it was tried: the next try should find room."""
        note = CURRENT_CALL.get()
        need = _need_gib(None, size_bytes)
        priority = self.class_of(model_id, note.priority if note else None, standing)
        if note is not None and need is not None and priority < BACKGROUND:
            self._start(self._ask_room(note.caller, model_id, priority, need, None, None))

    def _start(self, work: Awaitable[Any]) -> None:
        task = asyncio.ensure_future(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)


def _need_gib(error: StudioForgeError | None, size_bytes: int | None) -> float | None:
    details: Mapping[str, Any] = (error.details if error is not None else None) or {}
    need = details.get("required_bytes") or size_bytes
    return round(int(need) / 1024**3, 2) if isinstance(need, int) and need > 0 else None


def best_in_flight(instance: Any) -> int | None:
    """The best class of the requests this model is answering; ``None``: it answers none.

    Requests beyond those that are described count as the model's own class.
    """
    if instance.active_requests <= 0:
        return None
    known = [e.priority or instance.priority for e in instance.in_flight]
    if len(known) < instance.active_requests:
        known.append(instance.priority)
    return min(known)


def answers_class_1(instance: Any) -> bool:
    return best_in_flight(instance) == INTERACTIVE
