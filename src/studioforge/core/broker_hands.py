# SPDX-License-Identifier: MIT-0
"""The broker's hands on the live server: they do what it decided, and decide nothing.

Called on the broker's thread with its lock held (``broker.service.Hands``). The lease book and the
model manager belong to the event loop, so everything is handed over to it: a grant is waited for
(it has to be in the book before anybody is told), everything else is only started.

**The event loop never waits for the broker's lock.** That is what makes waiting for the loop here
safe; it is still bounded, and a grant that was given up is never made afterwards.

What the hands check once more, because it may have changed since the last measurement: a card that
got a lease or a model in between is not granted, and a model that somebody of the asker's class (or
class 1) has begun to use is not unloaded.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections.abc import Callable
from contextvars import Context
from typing import Any

from studioforge.broker.core import Broker
from studioforge.broker.events import Event
from studioforge.broker.model import (
    AskToVacate,
    AuditNote,
    Decision,
    Effect,
    EndLease,
    GrantLease,
    Lease,
    RestoreResident,
    ShrinkLease,
    Spec,
    UnloadResident,
)
from studioforge.core.broker_gate import answers_class_1, best_in_flight
from studioforge.core.instances import InstanceRequest, parse_instance_requests
from studioforge.core.leases import vacate_request_body
from studioforge.logging import get_logger
from studioforge.types import LeaseNeeds

log = get_logger(__name__)

#: How long a grant waits for the event loop. The lock is held meanwhile.
GRANT_WAIT_S = 5.0
#: How often a model that answers a person is looked at again before it is stopped.
ANSWER_POLL_S = 0.5
#: Between "no new calls" and the look at what still runs.
ADMITTED_S = 0.05
#: Ends that the holder asked for itself: the answers of its own instances are its own business.
BY_THE_HOLDER = ("released", "yielded")


class GrantRefused(RuntimeError):
    """The cards are not as the broker saw them. It asks again a little later."""


def needs_of(spec: Spec) -> LeaseNeeds | None:
    """What a request of the broker's own said it needs, in the lease book's words (D116)."""
    first = spec.claims[0]
    classes = list(first.class_keys) or ([first.class_key] if first.class_key else [])
    duration = spec.expected_duration_s
    if not (classes or first.min_free_gib or spec.host_memory_gib or duration):
        return None
    return LeaseNeeds(
        min_free_gib=first.min_free_gib or None,
        class_keys=classes,
        host_memory_gib=spec.host_memory_gib,
        expected_end_at=None if duration is None else time.time() + duration,
    )


class ServerHands:
    """``lease_of``: the broker's record of a lease; ``kick``: measure now; ``still_here``: this
    model was not unloaded after all (it must not wait for the broker's lock)."""

    def __init__(
        self,
        manager: Any,
        loop: asyncio.AbstractEventLoop,
        *,
        lease_of: Callable[[str], Lease | None],
        kick: Callable[[], None],
        still_here: Callable[[str], None],
        not_back: Callable[[str], None],
        settled: Callable[[Broker], None],
        decided: Callable[[Decision], None],
        published: Callable[[Event, str | None], None],
        audit: Callable[[AuditNote], None],
    ) -> None:
        self._manager = manager
        self._loop = loop
        self._loop_thread = threading.get_ident()  # built on the loop
        self._lease_of = lease_of
        self._kick = kick
        self._still_here = still_here
        self._not_back = not_back
        self.settled = settled
        self.decided = decided
        self.published = published
        self._audit = audit
        self._tasks: set[asyncio.Task[None]] = set()
        #: What it takes to load a model again as it was: ``(settings, class)``.
        self._shapes: dict[str, tuple[dict[str, Any], int]] = {}
        self._over = False

    def let_go(self) -> None:
        """The broker decides no more, from this instant. What has already left the lease book goes
        on ending; an order that has not been carried out yet never is."""
        self._over = True

    # -- on the broker's thread ------------------------------------------------------------

    def grant(self, effect: GrantLease) -> None:
        self._on_loop(lambda: self._grant(effect))

    def act(self, effect: Effect) -> None:
        with contextlib.suppress(RuntimeError):  # the loop is closed: the server ends
            self._loop.call_soon_threadsafe(self._begin, effect)

    def audit(self, note: AuditNote) -> None:
        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(self._audit, note)

    def _on_loop(self, work: Callable[[], None]) -> None:
        """Run ``work`` on the event loop and wait for it. Raises what it raises."""
        if threading.get_ident() == self._loop_thread:
            work()
            return
        done = threading.Event()
        claim = threading.Lock()
        failure: list[BaseException] = []

        def run() -> None:
            if not claim.acquire(blocking=False):
                return  # nobody waits for it any more
            try:
                work()
            except Exception as exc:  # noqa: BLE001 - handed to the waiting thread
                failure.append(exc)
            finally:
                done.set()

        self._loop.call_soon_threadsafe(run)
        if not done.wait(GRANT_WAIT_S):
            if claim.acquire(blocking=False):
                raise GrantRefused("the event loop did not answer")
            done.wait()  # it has begun, and is short
        if failure:
            raise failure[0]

    # -- on the event loop -----------------------------------------------------------------

    def _grant(self, effect: GrantLease) -> None:
        """One step, no ``await``: the checks and the entry in the book cannot be separated."""
        manager, book, wanted = self._manager, self._manager.leases, list(effect.devices)
        lease = self._lease_of(effect.lease_id)
        if book.blocked:
            raise GrantRefused("the lease table cannot be read")
        if lease is None or self._over or manager.draining:
            raise GrantRefused("no longer wanted")
        if book.conflicts(wanted):
            raise GrantRefused("a card is leased")
        if manager._loads_onto(wanted):
            raise GrantRefused("a load is on its way to a card")
        names, copies = self._own_models(effect)
        for instance in manager.supervisor.list():
            there = instance.plan is not None and set(instance.plan.devices) & set(wanted)
            if there and instance.model_id not in names:
                raise GrantRefused("a model is on a card")
        requests = parse_instance_requests(effect.spec.passthrough.get("instances"))
        sources = [manager._instance_source(r.model, f"instances[{r.index}]") for r in requests] + [
            manager.registry.get(name) for name in copies
        ]
        requests = [
            *requests,
            *(
                InstanceRequest(model=name, load=False, origin="second_holder", index=n)
                for n, name in enumerate(copies, len(requests))
            ),
        ]
        planned = manager._plan_instances(requests, sources, cards=wanted)
        granted = book.acquire(
            wanted,
            lease_id=effect.lease_id,
            holder=effect.holder,
            model_ids=names,
            idle_ttl_s=effect.ttl_s,
            priority=effect.priority,
            vacate_url=effect.spec.vacate_url,
            vacate_token=effect.spec.passthrough.get("vacate_token"),
            holder_key=lease.actor if lease.actor.startswith("key:") else None,
            holder_label=lease.owner_label,
            needs=needs_of(effect.spec),
        )
        try:
            for request, source, ids, gpus in planned:
                for instance_id in ids:
                    manager._make_instance(
                        granted,
                        source,
                        instance_id=instance_id,
                        devices=gpus,
                        launch=request.launch,
                        tag=instance_id[len(source.id) + 1 :]
                        if request.tag is not None and instance_id is not None
                        else None,
                        load=False,  # a grant never loads (docs/BROKER.md section 1, 5)
                        origin=request.origin,
                    )
        except BaseException:
            manager._end_instances(granted, why="rolled back")
            book.release(granted.id)
            raise
        log.info(
            "gpu lease granted by the broker",
            lease_id=effect.lease_id,
            devices=wanted,
            priority=effect.priority,
        )

    def _own_models(self, effect: GrantLease) -> tuple[list[str], list[str]]:
        """``(models the lease names, models another lease holds: it gets copies of those)``."""
        names: list[str] = []
        copies: list[str] = []
        for name in effect.spec.model_ids:
            record = self._manager.registry.resolve(name)
            if record is None:
                continue  # it was there when the request was made
            serving = self._manager.serving_record(record)
            held = self._manager.leases.for_model(serving.id) is not None
            (copies if held else names).append(serving.id)
        return list(dict.fromkeys(names)), list(dict.fromkeys(copies))

    def _begin(self, effect: Effect) -> None:
        by_holder = isinstance(effect, EndLease) and effect.reason in BY_THE_HOLDER
        if self._over and not by_holder:
            return
        try:
            if isinstance(effect, EndLease):
                self._end_lease(effect)
            elif isinstance(effect, ShrinkLease):
                if self._manager.leases.get(effect.lease_id) is not None:
                    self._manager.leases.resize(effect.lease_id, effect.devices)
            elif isinstance(effect, AskToVacate):
                self._ask_to_vacate(effect)
            elif isinstance(effect, UnloadResident):
                self._spawn(self._take_down(effect), f"unload-{effect.resident_id}")
            elif isinstance(effect, RestoreResident):
                self._spawn(self._bring_back(effect), f"restore-{effect.resident_id}")
            # Draining is the gate's business: it reads who drains from the outlook.
        except Exception as exc:  # noqa: BLE001 - the broker looks again and orders it again
            log.warning(
                "the broker's order could not be carried out",
                order=type(effect).__name__,
                error=f"{type(exc).__name__}: {exc}",
            )

    def _spawn(self, work: Any, name: str) -> None:
        # In nobody's name: the round may have been made in the context of some request.
        task = self._loop.create_task(
            self._watched(work), name=f"studioforge-broker-{name}", context=Context()
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _watched(self, work: Any) -> None:
        try:
            await work
        except Exception as exc:  # noqa: BLE001 - see _begin
            log.warning("the broker's order failed", error=f"{type(exc).__name__}: {exc}")
        finally:
            self._kick()  # what it changed is measured at once

    async def idle(self) -> None:
        """Until everything that was started is done (tests, and the end of the server)."""
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    # -- leases ----------------------------------------------------------------------------

    def _end_lease(self, effect: EndLease) -> None:
        """Out of the book now; its models follow, class 1 answers first."""
        manager = self._manager
        lease = manager.leases.get(effect.lease_id)
        if lease is None:
            return
        why = "preempted" if effect.reason == "preempted" else "released"
        ended = manager._end_instances(lease, why=why)
        manager._release_book(lease.id)
        named = [
            m
            for m in lease.model_ids
            if m not in ended and manager.leases.for_model(m) is None and self._is_on(m, lease)
        ]
        log.info(
            "the broker ended a gpu lease",
            lease_id=lease.id,
            reason=effect.reason,
            devices=list(lease.devices),
            unload=effect.unload,
        )
        by_holder = effect.reason in BY_THE_HOLDER
        self._spawn(
            self._empty(lease, ended, named if effect.unload else [], why, by_holder, effect.ref),
            f"end-{lease.id}",
        )

    def _is_on(self, model_id: str, lease: Any) -> bool:
        instance = self._manager.supervisor.get(model_id)
        plan = instance.plan if instance is not None else None
        return plan is not None and bool(set(plan.devices) & set(lease.devices))

    async def _empty(
        self,
        lease: Any,
        ended: list[str],
        named: list[str],
        why: str,
        by_holder: bool,
        ref: str | None,
    ) -> None:
        manager = self._manager
        for model_id in (*ended, *named):
            instance = manager.supervisor.get(model_id)
            if instance is None or (model_id in named and instance.ttl_s == 0):
                continue  # a pin is the owner's own wish; the card stays taken, and says so
            if model_id in named or not by_holder:
                await self._after_class_1(model_id)
            if manager.leases.for_model(model_id) is not None:
                continue  # somebody has leased it meanwhile
            gate = manager.broker_gate
            if model_id in named and gate is not None and gate.stays_after(model_id, lease):
                continue  # not this lease's to take down: see protection() in broker/scheduler.py
            if self._over and model_id in named:
                continue  # switched off while it waited: the model is anybody's, as ever
            if model_id in ended:
                await manager._stop_instances([model_id], lease=lease, why=why)
            elif manager.supervisor.get(model_id) is not None:
                manager._record_eviction(
                    model_id, reason=f"lease_{why}", evicted_by=lease.holder, decision=ref
                )
                await manager.unload(model_id, deliberate=False, source=f"broker:{lease.id}")

    async def _after_class_1(self, model_id: str) -> None:
        """Wait while the model answers a person. However long: that is never cut."""
        told = False
        while (instance := self._manager.supervisor.get(model_id)) is not None:
            if not answers_class_1(instance):
                return
            if not told:
                told = True
                log.info("an unload waits for an interactive answer", model_id=model_id)
            await asyncio.sleep(ANSWER_POLL_S)

    def _ask_to_vacate(self, effect: AskToVacate) -> None:
        """The ``vt.1`` request, once per window, whoever opened the window."""
        manager = self._manager
        lease, now = manager.leases.get(effect.lease_id), time.time()
        if lease is None or not lease.vacate_url or lease.vacating(now):
            return
        manager.leases.mark_vacating(
            lease.id,
            requested_by=effect.requester,
            deadline_s=effect.deadline_s,
            now=now,
            move_to=manager.cards_to_move_to(lease, effect.devices),
        )
        body = vacate_request_body(
            lease,
            requester=effect.requester,
            requester_priority=effect.requester_priority,
            deadline_s=effect.deadline_s,
        )
        manager._spawn_vacate(lease, body)

    # -- models without a lease ------------------------------------------------------------

    async def _take_down(self, effect: UnloadResident) -> None:
        manager, model_id = self._manager, effect.resident_id
        if manager.supervisor.get(model_id) is None:
            return
        gate = manager.broker_gate
        if gate is not None and effect.by_priority is not None:
            gate.going[model_id] = effect.by_priority
        try:
            # A call that was let in a moment ago shows on the model by now; new ones wait.
            await asyncio.sleep(ADMITTED_S)
            await self._take_down_now(effect)
        finally:
            if gate is not None:
                gate.going.pop(model_id, None)

    async def _take_down_now(self, effect: UnloadResident) -> None:
        manager, model_id = self._manager, effect.resident_id
        instance = manager.supervisor.get(model_id)
        if instance is None or instance.plan is None or self._over:
            return
        best = best_in_flight(instance)
        # Used since the last measurement: when idle, by anybody; at a deadline, by its betters.
        saved = best is not None and (not effect.forced or best <= (effect.by_priority or 1))
        if saved or instance.state != "ready" or manager.leases.for_model(model_id) is not None:
            log.info("a model stays: it is in use again", model_id=model_id)
            self._still_here(model_id)
            return
        from studioforge.core.manager import reload_settings

        self._shapes[model_id] = (reload_settings(instance.plan), instance.priority)
        log.info(
            "the broker unloads a model",
            model_id=model_id,
            reason=effect.reason,
            forced=effect.forced,
            active_requests=int(instance.active_requests),
        )
        manager._record_eviction(
            model_id, reason="broker", evicted_by=effect.reason, decision=effect.ref
        )
        await manager.unload(model_id, deliberate=False, source="broker")

    async def _bring_back(self, effect: RestoreResident) -> None:
        """Once, as it was, where it fits. If not, its next request loads it."""
        try:
            await self._load_again(effect.resident_id)
        finally:
            if self._manager.supervisor.get(effect.resident_id) is None:
                self._not_back(effect.resident_id)  # its cards are kept for it no longer

    async def _load_again(self, model_id: str) -> None:
        manager = self._manager
        found = self._shapes.pop(model_id, None)
        record = manager.registry.resolve(model_id)
        if found is None or record is None or manager.supervisor.get(model_id) is not None:
            return
        if model_id in manager._pin_suppressed or manager.draining:
            return  # somebody unloaded it on purpose
        settings, priority = found
        try:
            await manager.load(
                model_id,
                **settings,
                source="broker-restore",
                evict_busy=False,
                allow_evict=False,
                priority=priority,
                hold_traffic=False,
                enforce_parallel_cap=False,
            )
            log.info("a model the broker had moved is back", model_id=model_id)
        except Exception as exc:  # noqa: BLE001 - never retried, by contract
            log.info(
                "a model the broker had moved stays unloaded until it is asked for",
                model_id=model_id,
                reason=getattr(exc, "message", type(exc).__name__),
            )
