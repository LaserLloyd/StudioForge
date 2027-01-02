# SPDX-License-Identifier: MIT-0
"""The broker beside the live server (docs/BROKER-INTEGRATION.md).

One object, two modes, and the same decisions in both:

* ``observe``: it measures, shows (``/api/broker/v1``) and writes down **what it would do**. Every
  acquire of today's clients is judged after the fact, by the code that judges it in ``enforce``, on
  a copy of the broker (:meth:`Broker.twin`).
* ``enforce``: the same, with hands (:mod:`studioforge.core.broker_hands`) and with a gate for the
  model manager (:mod:`studioforge.core.broker_gate`).

What keeps it from ever costing the server anything:

* It measures on a thread of its own, with counters of its own. The cards it asks through the
  server's probe, the only one that may talk to the driver: should that call hang, everybody else
  gets the last figures after a short wait (D99), and no worker thread is taken from a request.
* It keeps its state in a file of its own, ``broker.sqlite3``; it never opens the registry.
* The event loop never waits for its lock. A request that needs its opinion asks in a worker thread,
  for at most :data:`ASK_WAIT_S`; then today's code decides alone.
* :meth:`BrokerRuntime._classic_again` is the first step of every way out, and needs no lock.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import ipaddress
import json
import math
import sqlite3
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Coroutine, Mapping
from pathlib import Path
from typing import Any

import anyio
import anyio.to_thread
from starlette.concurrency import run_in_threadpool

from studioforge.broker import classic
from studioforge.broker.api import BrokerApi
from studioforge.broker.classic import Asked, Judgement
from studioforge.broker.core import Broker
from studioforge.broker.events import Event
from studioforge.broker.keyhook import KeyPolicyHook
from studioforge.broker.model import (
    OWNER,
    AuditNote,
    BrokerRefusal,
    Caller,
    Clock,
    Decision,
    Effect,
    EndLease,
    GrantLease,
    Lease,
    Spec,
    UnloadResident,
)
from studioforge.broker.policy import PolicyBook, PolicyError
from studioforge.broker.service import BrokerService
from studioforge.broker.store import BrokerStore, StoreError
from studioforge.config import CONFIG_EDIT_LOCK, apply_overrides
from studioforge.core.attribution import client_label
from studioforge.core.broker_callbacks import Callbacks
from studioforge.core.broker_gate import BrokerGate
from studioforge.core.broker_hands import ServerHands
from studioforge.core.broker_reading import BrokerReader, calmly
from studioforge.core.instances import parse_instance_requests
from studioforge.core.leases import lease_view, validate_vacate_token, validate_vacate_url
from studioforge.db import _Connection
from studioforge.errors import (
    BadRequestError,
    LeaseNotFoundError,
    ModelNotFoundError,
    StudioForgeError,
)
from studioforge.logging import get_logger
from studioforge.netguard import TenantUrlError, validate_tenant_url
from studioforge.types import LeaseNeeds

log = get_logger(__name__)

#: Rounds that may fail one after the other before the broker stops looking.
MAX_FAILURES = 5
SUMMARY_EVERY_S = 3600.0
#: The broker's own database, next to the registry. Delete it and it starts afresh.
DB_FILE = "broker.sqlite3"
#: Events that say that something was done. Nothing is done in ``observe`` mode.
NOT_DONE = frozenset(
    {
        *("resident.evict_notice", "resident.evicted"),
        *("lease.preempt_notice", "lease.preempted", "lease.grown"),
    }
)
#: Answered acquires waiting to be compared; the oldest are dropped.
MAX_NOTES = 200
#: What is kept of the names a lease holder sends.
MAX_TEXT = 200
MAX_MODELS = 50
#: How long the end of the server waits for a round to finish.
STOP_WAIT_S = 3.0
#: ... and then for a call that is using the broker's database.
CLOSE_WAIT_S = 1.0
#: How long a request waits for the broker's opinion before today's code decides without it.
ASK_WAIT_S = 2.0
#: Rounds that somebody asked for do not follow each other faster than this.
MIN_PAUSE_S = 0.2
#: A lease of an old client counts what its tenant declares it needs until its program has had the
#: time to take it; after that only what is measured.
STARTING_S = 180.0
#: Class 1 work that waits this long behind something only consent moves: the owner is told.
TELL_WAIT_S = 600.0
#: Switches on their way, which go on without whoever asked for them.
_switches: set[asyncio.Future[Any]] = set()
#: Threads for the questions of old clients, apart from those of the broker's own routes.
_ask_pool = anyio.CapacityLimiter(4)


class Busy(RuntimeError):
    """The broker's lock was not free in time."""


class _Watcher:
    """The broker's hands in ``observe`` mode: they write down and do nothing."""

    def __init__(self, seen: Counter[str]) -> None:
        self._seen = seen
        self._told: set[tuple[str, str]] = set()

    def grant(self, effect: GrantLease) -> None:
        raise RuntimeError("the broker only observes")  # cannot happen: it takes no requests

    def act(self, effect: Effect) -> None:
        kind = type(effect).__name__
        if isinstance(effect, UnloadResident):
            key = (effect.resident_id, effect.reason)
            if key in self._told:
                return
            self._told.add(key)
        self._seen[f"would:{kind}"] += 1
        if isinstance(effect, UnloadResident):
            log.info(
                "broker observe: would unload an idle model",
                model_id=effect.resident_id,
                devices=list(effect.devices),
                reason=effect.reason,
            )
            return
        log.info("broker observe: would act", action=kind)

    def forget(self, resident_ids: set[str]) -> None:
        """Models that were used or unloaded since: tell again next time."""
        self._told = {key for key in self._told if key[0] not in resident_ids}

    def audit(self, note: AuditNote) -> None:
        pass  # the broker's store keeps it

    def published(self, event: Event, tenant: str | None) -> None:
        pass  # streams poll

    def decided(self, decision: Decision) -> None:
        pass  # the store keeps it

    def settled(self, broker: Broker) -> None:
        pass  # nobody asks a broker that only watches


class _Keys:
    """What the broker may know of a key (``KeyDirectory``): never its value or hash."""

    def __init__(self, accounts: Any) -> None:
        self._accounts = accounts

    def key_info(self, key_id: str) -> Mapping[str, Any] | None:
        for key in self._accounts.list_keys() if self._accounts is not None else ():
            if key.id == key_id:
                return {
                    "name": key.name,
                    "scope": key.scope,
                    "active": key.active(),
                    "expires_at": key.expires_at,
                }
        return None


class BrokerRuntime:
    """Built by ``create_app`` when ``broker.mode`` is not ``off``."""

    def __init__(
        self,
        state: Any,
        *,
        reader: BrokerReader | None = None,
        mono: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ) -> None:
        config = state.config
        self._mono, self._wall = mono, wall
        self._state = state
        self._seen: Counter[str] = Counter()
        self._watcher = _Watcher(self._seen)
        self._book = state.leases
        #: Why it watches although it is set to decide; ``None``: it does as it was told.
        self.held_back: str | None = None
        self._path = Path(config.data_dir) / DB_FILE
        self._store, self.service = self._open(config)
        self.policy = self.service.policy
        self._follow_reserve()
        self._start_deciding = config.broker.mode == "enforce" and self.held_back is None
        #: What it does now: ``observe`` until :meth:`start`.
        self.mode = "observe"
        self.api = BrokerApi(
            self.service,
            mode="observe",
            keys=_Keys(getattr(state, "accounts", None)),
            lease_base=self._lease_base,
            rehearse=self.rehearse,
            held_back=lambda: self.held_back,
            lease_table=lambda: self._book.table,
            version=state.version,
        )
        self.gate = BrokerGate(
            self.policy,
            ask_room=self._ask_room,
            room_ready=self._room_ready,
            end_room=self._end_room,
            loader=self._loader_of,
            clock=mono,
        )
        self._reader = reader or BrokerReader(
            state.probe,
            state.supervisor.list,
            self._book.all,
            whose=self._whose,
            loaded_for=self._loaded_for,
            protected_use=self._protected_use,
            data_dir=config.data_dir,
            models_dir=lambda: config.models.dir,
        )
        self._book_changed = True
        self._ended_calls: deque[tuple[Any, str | None]] = deque()
        if not self._start_deciding:
            self.service.call(_only_watch)
        self.service.catch_up = self._catch_up
        #: The number of the last round that began, and of the last that was finished.
        self._begun = self.rounds = 0
        self._failures = 0
        self.stopped_because: str | None = None
        self._thread: threading.Thread | None = None
        self._wake = threading.Event()
        self._kicked = False
        self._ending = False
        self._summary_at = time.monotonic() + SUMMARY_EVERY_S
        self._last_used: dict[str, float] = {}
        self._notes: deque[tuple[dict[str, Any], Caller, str, int, float | None]] = deque(
            maxlen=MAX_NOTES
        )
        self._stayed: deque[str] = deque()
        #: Models that a restore did not bring back.
        self._not_back: deque[str] = deque()
        #: Notices about :meth:`_tell_long_waits` that stand.
        self._waits_told: set[str] = set()
        #: Leases that left the book since the broker last looked at it.
        self._left: deque[Any] = deque(maxlen=MAX_NOTES)
        self._vacate_urls: dict[str, str] = {}
        self._hands: ServerHands | None = None
        self._callbacks: Callbacks | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._switching: asyncio.Lock | None = None
        self._tasks: set[asyncio.Task[Any]] = set()

    # -- its file --------------------------------------------------------------------------

    def _open(self, config: Any) -> tuple[BrokerStore, BrokerService]:
        """A file that cannot be used is set aside, and the broker starts afresh, watching."""
        try:
            return self._read_file(config)
        except (sqlite3.Error, StoreError, ValueError, KeyError, TypeError) as exc:
            with contextlib.suppress(sqlite3.Error, AttributeError):
                self._db.close_within(CLOSE_WAIT_S)
            aside = _set_aside(self._path)
            if config.broker.mode == "enforce":
                self.held_back = "damaged_database"
            log.error(
                "the broker's database cannot be used; it was set aside and the broker watches",
                error=type(exc).__name__,
                file=aside,
            )
            return self._read_file(config)

    def _read_file(self, config: Any) -> tuple[BrokerStore, BrokerService]:
        self._db = sqlite3.connect(
            str(self._path), check_same_thread=False, timeout=1.0, factory=_Connection
        )
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.execute("PRAGMA journal_size_limit=4194304")
        store = BrokerStore(self._db)
        store.create()
        policy = _load_policy(store, config.broker.policy_file)
        service = BrokerService(policy, self._clock, self._watcher, store, unsaid=NOT_DONE)
        last = store.last_run()
        if config.broker.mode == "enforce" and self.held_back is None and last is not None:
            mode, clean = last
            if mode == "held" or not clean:
                self.held_back = "unclean_stop"
        return store, service

    def _follow_reserve(self) -> None:
        """One number for the load check and for the broker, also after it was changed."""
        planner = getattr(self._state.config, "planner", None)
        self.policy.use_reserve(float(getattr(planner, "min_commit_free_gb", 4.0)))

    def _clock(self, start: float) -> Clock:
        return Clock(self._mono, self._wall, start=start)

    # -- life ------------------------------------------------------------------------------

    def start(self) -> None:
        """Once the server is up; on the event loop."""
        if self._thread is not None:
            return
        with contextlib.suppress(RuntimeError):  # none in some tests: then it can only watch
            self._loop = asyncio.get_running_loop()
        self._install_key_policy()
        self._book.on_change = self._note_book
        self._look_at_the_book()
        self._state.manager.bookings = self.bookings
        if self._start_deciding and self._loop is not None:
            self._decide_from_now_on()
        else:
            self._note_run("held" if self.held_back else "observe", clean=False)
            log.info("broker observes; it decides nothing", mode=self.mode)
        if self.held_back is not None:
            log.error(
                "the broker is set to enforce and only watches; switch it on again when ready",
                because=self.held_back,
            )
            self._tell_owner()
        # A daemon: should a driver call never return, the process can still end.
        self._thread = threading.Thread(target=self._run, name="broker", daemon=True)
        self._thread.start()

    def _look_at_the_book(self) -> None:
        """Who does not know what is leased decides nothing."""
        if self._start_deciding and self._book.blocked:
            self.held_back, self._start_deciding = "leases_unreadable", False

    async def stop(self) -> None:
        """Waits at most ``STOP_WAIT_S``, whatever the thread is stuck in."""
        self._classic_again()
        for task in list(self._tasks):
            task.cancel()
        if self._callbacks is not None:
            await self._callbacks.close()
        await run_in_threadpool(self._stop)

    def _stop(self) -> None:
        self._ending = True
        self.service.ended = True  # first: the round that runs now needs the lock to finish
        self._book.on_change = None
        self._wake.set()
        if self._thread is not None:
            self._thread.join(STOP_WAIT_S)
            if self._thread.is_alive():
                log.warning("broker: a measurement hangs; left behind")
                return  # it may still use the database, which ends with the process
        # A worker of the API may still be saving. ``_Connection`` is never closed under a call
        # (D99); the service's lock, which every use of the database holds, keeps whole saves whole.
        if not self.service.changed.acquire(timeout=CLOSE_WAIT_S):
            log.warning("broker: its database is in use; left open")
            return
        try:
            if self._thread is not None:
                self._note_run("held" if self.held_back else self.mode, clean=True)
            with contextlib.suppress(sqlite3.Error):
                self._db.close_within(CLOSE_WAIT_S)
        finally:
            self.service.changed.release()

    def _note_run(self, mode: str, *, clean: bool) -> None:
        try:
            with self.service.changed:
                self._store.note_run(mode, time.time(), clean=clean)
        except StoreError as exc:
            log.warning("broker: how it runs could not be noted", error=str(exc))

    def _tell_owner(self) -> None:
        notices = getattr(self._state, "notices", None)
        if notices is None:
            return
        from studioforge.core.notices import Condition

        why = {
            "unclean_stop": "the server did not end in good order while it ran",
            "damaged_database": "its database was damaged and has been set aside",
            "switched_off": "it was switched off, and that could not be saved",
            "leases_unreadable": "the leases from before the restart could not be read",
            "rounds_failed": "it could not measure the machine several times in a row",
        }.get(self.held_back or "", self.held_back or "")
        with contextlib.suppress(Exception):
            notices.report(
                Condition(
                    "broker:held_back",
                    "broker",
                    "warning",
                    "GPU broker",
                    f"The GPU broker only watches although it is set to enforce: {why}. Models and "
                    "leases work as they do without it.",
                    "Look at its last decisions, then switch broker.mode to enforce again.",
                )
            )

    def _install_key_policy(self) -> None:
        """Key management tells the policy about rotated and revoked keys (``KEY-POLICY-HOOK``)."""
        keys = getattr(self._state, "key_policy", None)
        if keys is None:
            return

        def changed(actor: str, target: str, old: Any, new: Any) -> None:
            def work(broker: Broker) -> None:
                self._store.save_policy(self.policy.document(), self.policy.rotations)
                broker.policy_changed(Caller(actor, "admin"), target, old, new)

            self._later(lambda: self.service.call(work))

        def revoked(actor: str) -> None:
            self._later(lambda: self.service.call(lambda broker: broker.key_revoked(actor)))

        keys.install(KeyPolicyHook(self.policy, keys, changed=changed, revoked=revoked))

    # -- switching -------------------------------------------------------------------------

    async def switch(self, mode: str, *, sure: bool = True) -> None:
        """``observe`` or ``enforce``, at run time. On the event loop.

        ``sure=False``: the way out before anything is saved; a restart then stays on ``observe``.
        """
        if mode != "enforce":
            self._classic_again()  # before anything that could have to wait
        # To the end, also when whoever asked goes away: never half switched.
        await _to_the_end(self._switch(mode, sure))

    async def _switch(self, mode: str, sure: bool) -> None:
        if self._switching is None:
            self._switching = asyncio.Lock()
        async with self._switching:
            if mode == "enforce":
                await self._step_up()
            else:
                self.held_back = None if sure else "switched_off"
                await self._step_down()
                if sure and self._thread is not None:
                    await run_in_threadpool(self._note_run, "observe", clean=False)
            self.kick()

    async def _step_up(self) -> None:
        if self.stopped_because is not None or self._thread is None:
            raise RuntimeError("the broker has stopped; restart the server first")
        if self._book.blocked:
            raise RuntimeError("the table of GPU leases cannot be read")
        if not self.deciding:
            try:
                if not await run_in_threadpool(self._step_up_locked, self._make_hands()):
                    raise RuntimeError("the broker does not answer")
                self._open_the_gate()
            except BaseException:
                await self._step_down()
                raise
        self.held_back = None
        notices = getattr(self._state, "notices", None)
        if notices is not None:
            with contextlib.suppress(Exception):
                notices.clear("broker:held_back")

    @property
    def deciding(self) -> bool:
        """Does it act, or is it about to? True from the moment its hands are the server's."""
        return self.mode == "enforce" or self._hands is not None

    def _decide_from_now_on(self) -> None:
        """At the start of the server, on the loop: nobody else has the lock yet."""
        self._take_over(self._make_hands())
        self._open_the_gate()

    def _make_hands(self) -> ServerHands:
        assert self._loop is not None
        self._callbacks = Callbacks(self._loop, lambda: self.service.broker)
        return ServerHands(
            self._state.manager,
            self._loop,
            lease_of=lambda lease_id: self.service.broker.leases.get(lease_id),
            kick=self.kick,
            still_here=self._note_stayed,
            not_back=self._note_not_back,
            settled=self._after_a_call,
            decided=self._log_decision,
            published=self._callbacks.offer,
            audit=self._write_audit,
        )

    def _step_up_locked(self, hands: ServerHands) -> bool:
        """In a worker thread. ``False``: the lock was not free, and nothing has changed."""
        if not self.service.changed.acquire(timeout=ASK_WAIT_S):
            return False
        try:
            self.service.call(lambda broker: broker.step_up())
            self._take_over(hands)
            return True
        finally:
            self.service.changed.release()

    def _take_over(self, hands: ServerHands) -> None:
        self._hands = hands  # first: from here on the way out finds what it has to let go
        self.service.use_hands(hands)
        self.api.use_mode("enforce")
        self._note_run("enforce", clean=False)

    def _open_the_gate(self) -> None:
        """On the loop, and last: until then nobody asks it anything."""
        manager = self._state.manager
        self.mode = "enforce"
        self._book_changed = True
        self._book.also_blocked = self.gate.barred
        manager.planner.keeps = self.gate.keeps
        manager.broker_gate = self.gate
        self._state.supervisor.class_of_request = self.gate.note_use
        log.info("the broker decides from now on", mode=self.mode)

    def _after_a_call(self, broker: Broker) -> None:
        """With the lock held: leave the picture for the gate, and the classes for the book."""
        self.gate.publish(broker.outlook())
        for lease in broker.leases.values():
            if lease.standing and not lease.foreign:
                found = self._book.get(lease.id)
                if found is not None and found.priority != lease.priority:
                    self._later_on_loop(
                        functools.partial(self._book.reprioritise, lease.id, lease.priority)
                    )

    def _classic_again(self) -> None:
        """From this instant every answer is the one of a server without a broker.

        No lock, no disk, nothing that can fail: whatever else is wrong, this works.
        """
        manager = self._state.manager
        manager.broker_gate = None
        manager.planner.keeps = None
        self._book.also_blocked = None
        self._state.supervisor.class_of_request = None
        if self._hands is not None:
            self._hands.let_go()

    async def _step_down(self) -> None:
        """Back to watching: tickets end, notices are taken back, leases go on as ``vt.1`` ones."""
        self._classic_again()
        if not self.deciding:
            return
        self.mode = "observe"
        try:
            async with asyncio.timeout(CLOSE_WAIT_S + ASK_WAIT_S):
                await run_in_threadpool(self._step_down_locked)
        except TimeoutError:
            log.error("the broker does not answer; the server goes on without it")
            self.stopped_because = "hangs"

    def _step_down_locked(self) -> None:
        if not self.service.changed.acquire(timeout=CLOSE_WAIT_S):
            raise TimeoutError
        try:
            self.api.use_mode("observe")
            self.service.call(lambda broker: broker.step_down())
            self.service.use_hands(self._watcher, NOT_DONE)
            self._note_run("held" if self.held_back else "observe", clean=False)
        finally:
            self.service.changed.release()
        self._hands = None
        log.info("the broker only watches from now on", because=self.held_back)

    # -- the thread ------------------------------------------------------------------------

    def _note_book(self, lease: Any, gone: bool) -> None:
        """The lease book changed. On the event loop; also a lease that came and went between two
        rounds is seen: its holder may want its card back."""
        if gone and self.mode == "enforce":
            self._left.append(lease)
        self.kick()

    def kick(self) -> None:
        """Something changed: measure soon. From any thread; returns at once."""
        self._book_changed = self._kicked = True
        self._wake.set()

    def _run(self) -> None:
        try:
            while not self._ending and self.stopped_because is None:
                self._kicked = False
                self.round()
                began = time.monotonic()
                next_at = began + self._pause_s()
                while not self._ending and (left := next_at - time.monotonic()) > 0:
                    self._wake.wait(left)
                    self._wake.clear()
                    self.compare_noted()
                    if self._kicked and self.mode == "enforce":
                        next_at = min(next_at, max(time.monotonic(), began + MIN_PAUSE_S))
        except Exception as exc:  # noqa: BLE001 - a silent end would look like a quiet machine
            self._give_up(type(exc).__name__)

    def _pause_s(self) -> float:
        return self.policy.limits.tick_s

    def _give_up(self, why: str) -> None:
        """It cannot do its work: out of the way first, then say so."""
        self._classic_again()
        self.stopped_because = why
        if self.mode == "enforce":
            self.held_back, self.mode = "rounds_failed", "observe"
            with contextlib.suppress(Exception):
                self._step_down_locked()
            self._later_on_loop(self._tell_owner)
        log.error("broker: stopped after repeated failures; the server goes on", error=why)

    def round(self) -> None:
        """Look once, and act on it. A failure is logged and counted; it never leaves here."""
        try:
            self._begun += 1
            number, wall = self._begun, self._wall()
            reading = self._reader.read(self.service.clock, wall)
            used = {r.id: r.last_used_at for r in reading.residents}
            changed = {i for i, at in self._last_used.items() if abs(used.get(i, -1.0) - at) > 1.0}
            self._watcher.forget(changed)
            self._last_used = used
            self.gate.forget_models(set(used))
            self._follow_reserve()

            def work(broker: Broker) -> None:
                while self._stayed:
                    broker.still_here(self._stayed.popleft())
                while self._not_back:
                    broker.not_back(self._not_back.popleft())
                self._follow_book(broker, wall)
                broker.observe(reading)
                broker.tick()

            self.service.call(work)
            self.rounds = number
            self._failures = 0
            if self.mode == "enforce" or self._waits_told:
                self._tell_long_waits()
            if time.monotonic() >= self._summary_at:
                self._summarise()
        except Exception as exc:  # noqa: BLE001 - it must never cost the server anything
            self._failures += 1
            log.warning(
                "broker: a round failed",
                error=type(exc).__name__,
                in_a_row=self._failures,
                exc_info=self._failures == 1,
            )
            if self._failures >= MAX_FAILURES:
                self._give_up(type(exc).__name__)

    def _tell_long_waits(self) -> None:
        """What a benchmark holds is moved by nobody (docs/BROKER.md section 16), so the owner has
        to hear it when a person's program waits behind it."""
        notices = getattr(self._state, "notices", None)
        if notices is None:
            return
        found = self.service.broker.long_waits(TELL_WAIT_S) if self.mode == "enforce" else []
        waits = {
            f"broker:waits:{tenant}:{name}": (tenant, kind, name) for tenant, kind, name, _ in found
        }
        for key in self._waits_told - set(waits):
            notices.clear(key)
        for key in set(waits) - self._waits_told:
            notices.report(self._long_wait(key, *waits[key]))
        self._waits_told = set(waits)

    def _long_wait(self, key: str, tenant: str, kind: str, name: str) -> Any:
        from studioforge.core.notices import Condition

        if kind == "lease":
            lease = self._book.get(name)
            ttl = lease.idle_ttl_s if lease is not None else None
            what = f"lease {name} of {lease.holder if lease is not None else 'an unknown holder'}"
            ends = f"It ends when it is not renewed for {ttl:.0f} s." if ttl else "It has no TTL."
            way = f"Release lease {name}, or wait."
        else:
            instance = self._state.supervisor.get(name)
            ttl = instance.ttl_s if instance is not None else None
            loader = client_label(instance.loaded_by_client) if instance is not None else None
            what = f"model {name}, loaded by {loader or 'an unknown program'}"
            ends = (
                f"The server unloads it after {ttl:.0f} s without use."
                if ttl
                else "It has no idle time after which it would go."
            )
            way = "Unload it by name, or reserve its card in the panel and let it make room."
        return Condition(
            key,
            "broker",
            "warning",
            "GPU broker",
            f"Class 1 work of {tenant} has been waiting for more than {TELL_WAIT_S / 60:.0f} "
            f"minutes behind {what}. Its program did not agree to be moved. {ends}",
            way,
        )

    def _summarise(self) -> None:
        self._summary_at = time.monotonic() + SUMMARY_EVERY_S
        broker = self.service.broker
        log.info(
            f"broker {self.mode}: the last hour",
            **{key.replace(":", "_").lower(): n for key, n in sorted(self._seen.items())},
            occupied=sorted(broker.occupancy.occupied),
            host_memory=broker.memory.level,
            commit_free_gib=broker.memory.commit_free_gib,
            unmatched_labels=len(self.service.unmatched_labels),
        )
        self._seen.clear()

    def _log_decision(self, decision: Decision) -> None:
        if decision.kind == "wait":
            return  # the record has it; the log would repeat it for every ticket
        log.info(
            f"broker: {decision.kind}",
            rule=decision.rule,
            tenant=decision.tenant,
            priority=decision.priority,
            lease_id=decision.lease_id,
            request_id=decision.request_id,
            devices=list(decision.devices) or None,
            displaced=list(decision.displaced) or None,
            **{k: v for k, v in decision.detail.items() if k != "priority"},
        )

    def _write_audit(self, note: AuditNote) -> None:
        """On the loop: forced ends also stand in the server's own audit log."""
        audit = getattr(self._state, "audit", None)
        if audit is not None and note.action in ("broker.preempted", "broker.forced_unload"):
            audit.record(
                actor=note.actor,
                action=note.action,
                target=note.target,
                result="ok",
                surface="broker",
                peer=None,
                detail=json.dumps(note.new) if note.new else None,
            )

    # -- the lease book --------------------------------------------------------------------

    def _catch_up(self, broker: Broker) -> None:
        """Before every answer: a lease that came or went since the last round counts already."""
        while self._ended_calls:
            self.service.end_once(*self._ended_calls.popleft())
        if self._book_changed:
            try:
                self._follow_book(broker, self._wall())
            except Exception as exc:  # noqa: BLE001 - the next round tries again, and counts it
                log.warning("broker: the lease book could not be read", error=type(exc).__name__)

    async def measured(self) -> None:
        """After a card was given back: wait for the measurement that shows it, for a moment.

        Without it a caller would be told to queue for a card that is free.
        """
        if self._thread is None:
            return
        need = self._begun + (1 if self._kicked else 0)
        end = time.monotonic() + ASK_WAIT_S
        while self.rounds < need and time.monotonic() < end:  # noqa: ASYNC110 - a poll
            if self.stopped_because is not None:
                return
            await asyncio.sleep(0.02)

    def _follow_book(self, broker: Broker, wall: float) -> None:
        """The book is right. What only the broker knows has ended; what only the book knows is a
        ``vt.1`` lease; and what the broker ended has to leave the book."""
        if not self._book.known and not self._book.declared:
            return  # it is not empty, it is unknown
        self._book_changed = False
        while self._left:
            lease = self._left.popleft()
            if lease.id not in broker.leases:
                broker.observe_foreign_lease(self._foreign(lease, wall))
                broker.foreign_lease_gone(lease.id)
        standing = {lease.id: lease for lease in calmly(self._book.all)}
        for known in [x for x in broker.leases.values() if x.standing]:
            if known.id not in standing:
                broker.foreign_lease_gone(known.id)
        self._vacate_urls = {i: x.vacate_url for i, x in standing.items() if x.vacate_url}
        for lease in standing.values():
            seen = broker.leases.get(lease.id)
            if seen is not None and not seen.standing and not self._came_back(seen):
                if self._hands is not None:  # told already; it did not happen, or not yet
                    cards = tuple(int(d) for d in lease.devices)
                    self._hands.act(EndLease(lease.id, cards, True, seen.end_reason or "ended"))
                continue
            if seen is None or seen.foreign or not seen.standing:
                broker.observe_foreign_lease(self._foreign(lease, wall))

    @staticmethod
    def _came_back(known: Lease) -> bool:
        """A lease of the book that the broker had only lost sight of."""
        return known.foreign and known.end_reason != "preempted"

    def _foreign(self, lease: Any, wall: float) -> Lease:
        def at(stamp: float) -> float:
            return self.service.clock.now() - max(0.0, wall - stamp)

        actor = lease.holder_key or "local"
        holder = str(lease.holder)[:MAX_TEXT]
        caller = Caller(actor, label=str(lease.holder_label or holder)[:MAX_TEXT])
        if lease.id not in self._book.damaged:
            self.service.note_label(caller)
        tenant, matched_by = self.policy.match(caller, holder)
        starting = wall - lease.created_at < STARTING_S
        needs = lease.needs or LeaseNeeds()
        memory_gib = needs.host_memory_gib or self.policy.tenant(tenant).host_memory_gib
        end = needs.expected_end_at
        return Lease(
            id=lease.id,
            spec=Spec(
                priority=lease.priority,
                ttl_s=lease.idle_ttl_s,
                vt2=False,
                holder=holder,
                model_ids=tuple(str(m)[:MAX_TEXT] for m in lease.model_ids[:MAX_MODELS]),
                # A broker that only watches must not even think of asking.
                vacate_url=lease.vacate_url if self.mode == "enforce" else None,
                host_memory_gib=memory_gib if starting else None,
                expected_duration_s=None if end is None else max(0.0, end - lease.created_at),
            ),
            actor=actor,
            tenant=tenant,
            priority_requested=lease.priority,
            priority=lease.priority,
            clamped_by=None,
            placement={"main": tuple(int(d) for d in lease.devices)},
            created_at=at(lease.created_at),
            renewed_at=at(lease.last_activity_at),
            requested_at=at(lease.created_at),
            owner_label=str(lease.holder_label)[:MAX_TEXT] if lease.holder_label else None,
            matched_by=matched_by,
        )

    def _lease_base(self, lease: Lease) -> Mapping[str, Any]:
        found = self._book.get(lease.id)
        if found is None:
            return {}
        view = lease_view(found, gpu_uuids=self._reader.uuids())
        # The class is the broker's to work out; the book follows a moment later.
        return view if lease.foreign else {**view, "priority": lease.priority}

    def _loaded_for(self, instance: Any) -> str | None:
        """The tenant whose program had it loaded; the label itself when no row knows it. ``None``:
        the server, the panel, or a program that sends no label."""
        return self._who(instance.loaded_by_client)

    def _who(self, raw: str | None) -> str | None:
        label = client_label(raw)
        if not label or is_address(label):
            return None
        return self.policy.match(Caller("local", label=label))[0]

    def _protected_use(self, instance: Any) -> bool:
        """Does somebody who did not agree to be interrupted have a request running on it?"""
        return any(
            self.policy.movers_of(self._who(entry.client)) is not None
            for entry in list(getattr(instance, "in_flight", ()))
        )

    def _loader_of(self, model_id: str) -> str | None:
        instance = self._state.supervisor.get(model_id)
        return None if instance is None else self._loaded_for(instance)

    def _whose(self, instance: Any) -> tuple[str | None, int]:
        """The tenant a loaded model counts as: the best of those who use it, else its loader."""
        loader = self._loaded_for(instance)
        known = loader if loader is not None and self.policy.has_row(loader) else None
        return self.gate.whose(instance, known)

    # -- old clients: before and after today's code ----------------------------------------

    async def _ask[T](self, work: Callable[[Broker], T], fallback: T) -> T:
        """An answer of the broker for a request that is waiting; ``fallback`` if there is none."""

        def locked() -> T:
            if not self.service.changed.acquire(timeout=ASK_WAIT_S):
                raise Busy
            try:
                return self.service.read(work)
            finally:
                self.service.changed.release()

        try:
            with anyio.fail_after(ASK_WAIT_S * 1.5):
                return await anyio.to_thread.run_sync(
                    locked, limiter=_ask_pool, abandon_on_cancel=True
                )
        except (TimeoutError, Busy):
            log.warning("the broker did not answer in time; today's code decides alone")
        except BrokerRefusal:
            pass  # it cannot read this body, and has no opinion
        except Exception as exc:  # noqa: BLE001 - see the module's docstring
            log.error("the broker failed at a question", error=type(exc).__name__, exc_info=True)
        return fallback

    async def judge(self, body: Mapping[str, Any], caller: Caller, holder: str) -> Judgement:
        """``enforce``: what stands in the way of this acquire that the lease book cannot see."""
        if self.mode != "enforce":
            return classic.GO
        return await self._ask(
            lambda broker: classic.judge(broker, classic.read(body, caller, holder)), classic.GO
        )

    def bookings(
        self, holder: str, holder_key: str | None, holder_label: str | None, for_s: float | None
    ) -> dict[int, int]:
        """Booked cards during the next ``for_s`` seconds (``None``: at any time): -1 for this
        holder's tenant, 1 for somebody else or because that tenant is kept off.

        On the event loop, so without the lock: a booking made this instant counts next time.
        """
        caller = Caller(holder_key or "local", label=str(holder_label or holder)[:MAX_TEXT])
        tenant, _ = self.policy.match(caller, holder[:MAX_TEXT])
        now = self._wall()
        end = math.inf if for_s is None else now + for_s
        reading = self.service.broker.reading
        every = tuple(card.index for card in reading.cards) if reading is not None else ()
        out: dict[int, int] = {}
        for override in calmly(self.service.broker.overrides.values):
            over = override.until_wall is not None and override.until_wall <= now
            if over or (override.from_wall or 0.0) >= end:
                continue
            if override.kind == "reserve_devices":
                mark = -1 if override.tenant == tenant else 1
            elif override.kind == "pause_tenant" and tenant in override.target_tenants:
                mark = 1
            else:
                continue
            for device in override.devices or every:  # a pause without cards is for all of them
                out[device] = max(mark, out.get(device, mark))
        return out

    async def plan(self) -> dict[str, Any] | None:
        """``GET /api/broker/v1/plan`` as the owner sees it; ``None``: no answer in time."""
        return await self._ask(lambda _broker: self.api.views.plan(Caller(OWNER, "admin")), None)

    async def check_call(self, caller: Caller, lease_id: str | None, loads: bool) -> Any:
        """The refusal for a call under a lease that was cut, or ``None``."""

        def work(_broker: Broker) -> Any:
            return self.api.check_call(caller, lease_id=lease_id, loads=loads)

        return await self._ask(work, None)

    async def prepare(self, body: dict[str, Any], *, admin: bool) -> dict[str, Any]:
        """An acquire that opted in, with what only this server can check: its models, and the
        addresses it wants called. Raises the refusals that the route has today."""
        manager = self._state.manager
        out = dict(body)
        names = out.get("model_ids")
        if isinstance(names, list) and all(isinstance(n, str) for n in names):
            found = []
            for name in names:
                record = manager.registry.resolve(name)
                if record is None:
                    raise ModelNotFoundError(name, known=manager.registry.known_ids())
                found.append(manager.serving_record(record).id)
            out["model_ids"] = list(dict.fromkeys(found))
        for request in parse_instance_requests(out.get("instances")):
            where = f"instances[{request.index}]"
            source = manager._instance_source(request.model, where)
            manager._validate_launch(source, request.launch, f"{where}.launch")
        url = out.get("vacate_url")
        if isinstance(url, str):
            validate_vacate_url(url)
            validate_vacate_token(out.get("vacate_token"), has_url=True)
            if not admin:
                try:
                    validate_tenant_url(
                        url,
                        field="vacate_url",
                        allowed_hosts=self._state.config.tenants.allowed_hosts,
                    )
                except TenantUrlError as exc:
                    raise BadRequestError(
                        str(exc), code="tenant_url_refused", param="vacate_url"
                    ) from exc
            if await manager._vacate_url_is_ours(url):
                raise BadRequestError(
                    "vacate_url points at this server itself. Register the holder's endpoint.",
                    param="vacate_url",
                )
        return out

    def renewed(self, lease_id: str) -> None:
        """On the loop: the lease book hears of every renewal, so that a lease of the broker does
        not run out the moment the broker is switched off."""
        with contextlib.suppress(LeaseNotFoundError):
            self._book.touch(lease_id)

    def today_view(self, lease_id: str) -> dict[str, Any] | None:
        """On the loop: the record of a standing lease as the old routes show it."""
        found = self._book.get(lease_id)
        return None if found is None else lease_view(found, gpu_uuids=self._reader.uuids())

    # -- idempotency of old callers ----------------------------------------------------------------

    async def begin_once(self, caller: Caller, key: str, body: Any) -> tuple[Any, Any]:
        """As ``BrokerService.begin_once``. Raises its refusals; ``(None, None)``: no broker."""
        refusals: list[BrokerRefusal] = []

        def work(_broker: Broker) -> tuple[Any, Any]:
            try:
                return self.service.begin_once(caller, "POST /api/leases", key, body)
            except BrokerRefusal as refusal:
                refusals.append(refusal)
                return None, None

        found = await self._ask(work, (None, None))
        if refusals:
            raise refusals[0]
        return found

    def end_once(self, name: Any, lease_id: str | None) -> None:
        self._ended_calls.append((name, lease_id))  # before the next answer: see _catch_up

    def note_refused(
        self,
        body: Mapping[str, Any],
        caller: Caller,
        holder: str,
        status: int,
        retry_after_s: float | None,
    ) -> None:
        """``enforce``: today's code said no. Room is made while the caller waits to ask again."""
        if self.mode != "enforce" or status not in classic.ROOM_HELPS:
            return

        def work(broker: Broker) -> None:
            classic.refused(broker, classic.read(body, caller, holder), status, retry_after_s)

        self._start_task(self._ask(work, None))

    def note_acquire(
        self,
        body: Mapping[str, Any],
        caller: Caller,
        today: str,
        status: int = 409,
        retry_after_s: float | None = None,
    ) -> None:
        """``observe``: an acquire was answered: ``granted``, or a refusal's code."""
        if self.stopped_because is None and self.mode == "observe":
            self._notes.append((dict(body), caller, today, status, retry_after_s))
            self._wake.set()

    def compare_noted(self) -> None:
        with contextlib.suppress(IndexError):
            while not self._ending:
                self.compare(*self._notes.popleft())

    def _twin(self) -> Broker:
        """A copy that is about to decide: with what a watching broker leaves out."""
        with self.service.changed:
            twin = self.service.broker.twin()
        twin.pretend_to_enforce(self._vacate_urls)
        return twin

    def compare(
        self,
        body: Mapping[str, Any],
        caller: Caller,
        today: str,
        status: int = 409,
        retry_after_s: float | None = None,
    ) -> str | None:
        """What an enforcing broker would have made of this acquire. ``None``: it cannot tell."""
        try:
            holder = str(body.get("holder") or caller.label or "api")
            asked: Asked = classic.read(body, caller, holder)
            twin = self._twin()
            twin.take_decisions()
            judged = classic.judge(twin, asked)
            made_room = False
            if today != "granted" and judged.case is None:
                made_room = classic.refused(twin, asked, status, retry_after_s) is not None
            verdict = classic.verdict_of(judged, today, made_room or judged.making_room)
            moved = [d for d in twin.take_decisions() if d.kind in ("notice", "drain", "unload")]
            tenant, matched_by = self.policy.match(caller, asked.spec.holder)
            self.service.note_label(caller)
        except BrokerRefusal:
            return None  # the live route refused this body, too
        except Exception as exc:  # noqa: BLE001 - see the module's docstring
            log.debug("broker observe: could not compare an acquire", error=type(exc).__name__)
            return None
        self._seen[f"acquire:{verdict}"] += 1
        if verdict != "same":
            log.info(
                "broker observe: acquire",
                today=today,
                broker=verdict,
                cases=[judged.case] if judged.case else [],
                would_move=[dict(row, how=d.kind) for d in moved for row in d.displaced] or None,
                tenant=tenant,
                matched_by=matched_by,
                priority=asked.spec.priority or 3,
            )
        return verdict

    def rehearse(self) -> dict[str, Any]:
        """What enforcing would do right now, on a copy: the round that would come next."""
        from studioforge.broker.store import _decision_line

        twin = self._twin()
        twin.take_decisions()
        twin.tick()
        effects = Counter(type(e).__name__ for e in twin.take_effects())
        outlook = twin.outlook()
        return {
            "mode": self.mode,
            "held_back": self.held_back,
            "would_decide": [_decision_line(d) for d in twin.take_decisions()],
            "would_do": dict(sorted(effects.items())),
            "protected_models": len(outlook.kept),
            "host_memory": {
                "level": twin.memory.level,
                "commit_free_gib": twin.memory.commit_free_gib,
                "available_gib": twin.memory.available_gib,
            },
            "waiting": len(twin.queue()),
        }

    # -- room for a model ------------------------------------------------------------------

    async def _ask_room(
        self,
        caller: Caller,
        model_id: str,
        priority: int,
        need_gib: float,
        devices: tuple[int, ...] | None,
        memory_gib: float | None,
    ) -> str | None:
        def work(broker: Broker) -> str | None:
            request = classic.room_for_model(
                broker,
                caller,
                model_id,
                priority,
                need_gib,
                devices=devices,
                memory_gib=memory_gib,
            )
            return None if request is None else request.id

        return await self._ask(work, None)

    async def _room_ready(self, request_id: str) -> bool | None:
        def work(broker: Broker) -> bool | None:
            broker.get_request(request_id, asked=True)
            return broker.is_ready(request_id)

        return await self._ask(work, None)

    async def _end_room(self, caller: Caller, model_id: str) -> None:
        await self._ask(lambda broker: classic.room_done(broker, caller, model_id), None)

    # -- small things ----------------------------------------------------------------------

    def _note_stayed(self, model_id: str) -> None:
        self._stayed.append(model_id)
        self.kick()

    def _note_not_back(self, model_id: str) -> None:
        self._not_back.append(model_id)
        self.kick()

    def _start_task(self, work: Any) -> None:
        """On the loop: something that nobody waits for."""
        task = asyncio.ensure_future(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _later(self, work: Callable[[], Any]) -> None:
        """A call that may come from the event loop, which must not wait for the lock."""

        def run() -> None:
            try:
                work()
            except Exception as exc:  # noqa: BLE001 - key management must not fail over it
                log.error("the broker could not follow a change of a key", error=repr(exc))

        threading.Thread(target=run, name="broker-later", daemon=True).start()

    def _later_on_loop(self, work: Callable[[], Any]) -> None:
        if self._loop is not None:
            with contextlib.suppress(RuntimeError):
                self._loop.call_soon_threadsafe(work)


def _only_watch(broker: Broker) -> None:
    """After a run that decided: what waits then is told, what stands goes on in the book."""
    if any(r.waiting for r in broker.requests.values()) or any(
        x.standing and not x.foreign for x in broker.leases.values()
    ):
        broker.step_down()


def _set_aside(path: Path) -> str | None:
    """Rename a damaged database out of the way; nothing of it is deleted."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = None
    for suffix in ("", "-wal", "-shm"):
        old = path.with_name(path.name + suffix)
        if old.exists():
            new = path.with_name(f"{path.name}.damaged-{stamp}{suffix}")
            old.replace(new)
            name = name or new.name
    return name


def _load_policy(store: BrokerStore, file: Path | None) -> PolicyBook:
    """The stored policy; the first time, the one in ``broker.policy_file``; else the default.

    A wrong file is told in the log and not used. The stored policy is changed over the API.
    """
    saved = store.load_policy()
    if saved is not None:
        book = PolicyBook(saved[0])
        book.restore_rotations(saved[1])
        return book
    if file is None:
        return PolicyBook()
    try:
        book = PolicyBook(json.loads(Path(file).read_text(encoding="utf-8")))
        store.save_policy(book.document(), {})
        log.info("broker policy imported", file=Path(file).name, tenants=len(book.tenants))
        return book
    except (OSError, ValueError, PolicyError) as exc:
        log.error("broker policy file not used", file=str(file), error=str(exc))
        return PolicyBook()


def build_broker(state: Any) -> BrokerRuntime | None:
    """``None`` when it is off, or when it cannot be built: the server starts without it."""
    if state.config.broker.mode == "off":
        return None
    try:
        return BrokerRuntime(state)
    except Exception as exc:  # noqa: BLE001 - whatever it is, the server must start
        log.error(
            "the broker is not available; the server goes on without it",
            error=f"{type(exc).__name__}: {exc}",
        )
        return None


async def _to_the_end[T](work: Coroutine[Any, Any, T]) -> T:
    """Run it as a task of its own: a caller that is cancelled does not stop it half way."""
    task = asyncio.ensure_future(work)
    _switches.add(task)
    task.add_done_callback(_switches.discard)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
        raise


def is_address(label: str) -> bool:
    """A program that sends no label is known by its address, which names nobody."""
    try:
        ipaddress.ip_address(label.strip("[]"))
    except ValueError:
        return False
    return True


def _wanted_mode(updates: Mapping[str, Any]) -> Any:
    section = updates.get("broker")
    inside = section.get("mode") if isinstance(section, Mapping) else None
    return updates.get("broker.mode", inside)


async def leave_enforce_first(state: Any, updates: Mapping[str, Any]) -> None:
    """The way out does not depend on a valid configuration, its lock or the disk: called before
    any of that. Whether the setting is saved comes after."""
    runtime = getattr(state, "broker", None)
    leaving = _wanted_mode(updates) in ("observe", "off", False)
    if leaving and runtime is not None and runtime.deciding:
        await runtime.switch("observe", sure=False)


async def follow_config(
    state: Any, updates: Mapping[str, Any], updated: Any, previous: Mapping[str, Any]
) -> bool:
    """After a change was saved: does ``broker.mode`` count now? ``False``: it was not changed, or
    needs a restart (``off``; until then the broker only watches). When ``enforce`` cannot be
    switched on, the old value is saved again and ``503 broker_not_ready`` raised: otherwise the
    next restart would begin to enforce with nobody watching."""
    if _wanted_mode(updates) is None:
        return False
    if getattr(state, "broker", None) is None:
        return False
    return await _to_the_end(_follow_mode(state, updated, previous))


async def _follow_mode(state: Any, updated: Any, previous: Mapping[str, Any]) -> bool:
    runtime, wanted = state.broker, updated.broker.mode
    try:
        await runtime.switch("enforce" if wanted == "enforce" else "observe")
    except RuntimeError as exc:
        _put_back(state, str((previous.get("broker") or {}).get("mode") or "observe"))
        raise StudioForgeError(
            f"The broker was not switched to enforce: {exc}. The setting is as it was.",
            code="broker_not_ready",
            status_code=503,
            details={"retry_after_s": 30},
        ) from exc
    if wanted == "off":
        return False
    state.config.broker.mode = wanted
    return True


def _put_back(state: Any, mode: str) -> None:
    try:
        with CONFIG_EDIT_LOCK:
            accounts = getattr(state, "accounts", None)
            apply_overrides(state.config, {"broker.mode": mode}, accounts=accounts).save()
    except Exception as exc:  # noqa: BLE001 - the caller hears about the switch itself
        log.error("broker.mode could not be put back in the configuration", error=str(exc))
