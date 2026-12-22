# SPDX-License-Identifier: MIT-0
"""The broker beside the live server, in ``observe`` mode (docs/BROKER-INTEGRATION.md).

It measures, shows (``/api/broker/v1``) and writes down **what it would do**. It decides nothing: no
lease, load or unload goes through it, and whatever goes wrong in here stays in here. Every
entrance from the live server (:meth:`BrokerRuntime.note_acquire`) returns at once and never raises.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from starlette.concurrency import run_in_threadpool

from studioforge.broker.api import BrokerApi
from studioforge.broker.core import Broker
from studioforge.broker.events import Event
from studioforge.broker.model import (
    AuditNote,
    BrokerRefusal,
    Caller,
    Clock,
    Effect,
    GrantLease,
    Lease,
    Limits,
    Spec,
    UnloadResident,
)
from studioforge.broker.policy import PolicyBook, PolicyError
from studioforge.broker.service import BrokerService
from studioforge.broker.store import BrokerStore, StoreError
from studioforge.broker.wire import read_acquire
from studioforge.core.attribution import client_label
from studioforge.core.broker_reading import BrokerReader
from studioforge.core.leases import gpu_uuid_map, lease_view
from studioforge.core.vram_holders import pdh_process_gpu_bytes
from studioforge.logging import get_logger

log = get_logger(__name__)

#: Rounds that may fail one after the other before the broker stops looking.
MAX_FAILURES = 5
SUMMARY_EVERY_S = 3600.0


class _Watcher:
    """The broker's hands in ``observe`` mode: they write down and do nothing."""

    def __init__(self, seen: Counter[str]) -> None:
        self._seen = seen
        self._told: set[tuple[str, str]] = set()

    def grant(self, effect: GrantLease) -> None:
        raise RuntimeError("the broker only observes")  # cannot happen: it takes no requests

    def act(self, effect: Effect) -> None:
        kind = type(effect).__name__
        self._seen[f"would:{kind}"] += 1
        if isinstance(effect, UnloadResident):
            key = (effect.resident_id, effect.reason)
            if key in self._told:
                return
            self._told.add(key)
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
    """Built by ``build_state`` when ``broker.mode`` is ``observe``."""

    def __init__(self, state: Any, *, reader: BrokerReader | None = None) -> None:
        config = state.config
        self.mode: str = config.broker.mode
        self._state = state
        self._seen: Counter[str] = Counter()
        self._watcher = _Watcher(self._seen)
        self._book = state.leases
        self._db = sqlite3.connect(
            str(config.db_path), check_same_thread=False, timeout=5.0
        )  # one of our own: the broker's transactions are its own business
        store = BrokerStore(self._db)
        self.policy = _load_policy(store, config.broker.policy_file)
        self.service = BrokerService(self.policy, lambda at: Clock(start=at), self._watcher, store)
        self.api = BrokerApi(
            self.service,
            mode=self.mode,
            keys=_Keys(getattr(state, "accounts", None)),
            lease_base=self._lease_base,
            version=state.version,
        )
        self._reader = reader or BrokerReader(
            state.probe,
            state.supervisor.list,
            self._book.all,
            whose=self._whose,
            data_dir=config.data_dir,
            models_dir=lambda: config.models.dir,
            gpu_processes=pdh_process_gpu_bytes,
        )
        self._failures = 0
        self.stopped_because: str | None = None
        self._task: asyncio.Task[None] | None = None
        self._summary_at = time.monotonic() + SUMMARY_EVERY_S
        self._last_used: dict[str, float] = {}
        self._pending: set[asyncio.Task[Any]] = set()
        #: Held during a round; closing waits for it. A cancelled task leaves its thread running.
        self._looking = threading.Lock()
        self._closed = False

    # -- life --------------------------------------------------------------------------------

    def start(self) -> None:
        """From the running event loop, once the server is up."""
        if self._task is None:
            log.info("broker observes; it decides nothing", mode=self.mode)
            self._task = asyncio.get_running_loop().create_task(self._loop(), name="broker-observe")

    async def stop(self) -> None:
        tasks = [t for t in (self._task, *self._pending) if t is not None]
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._task = None
        await run_in_threadpool(self._close)

    def _close(self) -> None:
        with self._looking, contextlib.suppress(sqlite3.Error):
            self._closed = True
            self._db.close()

    async def _loop(self) -> None:
        while self.stopped_because is None:
            await run_in_threadpool(self.round)
            await asyncio.sleep(self.policy.limits.tick_s)

    def round(self) -> None:
        """Look once. A failure is logged and counted; it never leaves this method."""
        with self._looking:
            if not self._closed:
                self._round()

    def _round(self) -> None:
        try:
            wall = time.time()
            reading = self._reader.read(self.service.clock, wall)
            used = {r.id: r.last_used_at for r in reading.residents}
            changed = {i for i, at in self._last_used.items() if abs(used.get(i, -1.0) - at) > 1.0}
            self._watcher.forget(changed)
            self._last_used = used

            def work(broker: Broker) -> None:
                self._follow_book(broker, wall)
                broker.observe(reading)
                broker.tick()

            self.service.call(work)
            self._failures = 0
            if time.monotonic() >= self._summary_at:
                self._summarise()
        except Exception as exc:  # noqa: BLE001 - observing must never cost the server anything
            self._failures += 1
            log.warning(
                "broker observe: a round failed",
                error=type(exc).__name__,
                in_a_row=self._failures,
                exc_info=self._failures == 1,
            )
            if self._failures >= MAX_FAILURES:
                self.stopped_because = type(exc).__name__
                log.error("broker observe: stopped after repeated failures; the server goes on")

    def _summarise(self) -> None:
        self._summary_at = time.monotonic() + SUMMARY_EVERY_S
        broker = self.service.broker
        log.info(
            "broker observe: the last hour",
            **{key.replace(":", "_").lower(): n for key, n in sorted(self._seen.items())},
            occupied=sorted(broker.occupancy.occupied),
            host_memory=broker.memory.level,
            unmatched_labels=len(self.service.unmatched_labels),
        )
        self._seen.clear()

    # -- the lease book ------------------------------------------------------------------------

    def _follow_book(self, broker: Broker, wall: float) -> None:
        standing = {lease.id: lease for lease in self._book.all()}
        for known in [x for x in broker.leases.values() if x.foreign and x.standing]:
            if known.id not in standing:
                broker.foreign_lease_gone(known.id)
        for lease in standing.values():
            broker.observe_foreign_lease(self._foreign(lease, wall))

    def _foreign(self, lease: Any, wall: float) -> Lease:
        def at(stamp: float) -> float:
            return self.service.clock.now() - max(0.0, wall - stamp)

        actor = lease.holder_key or "local"
        caller = Caller(actor, label=lease.holder_label or lease.holder)
        self.service.note_label(caller)
        tenant, matched_by = self.policy.match(caller, lease.holder)
        return Lease(
            id=lease.id,
            # No vacate_url: in observe mode the broker must not even think of asking.
            spec=Spec(
                priority=lease.priority,
                ttl_s=lease.idle_ttl_s,
                vt2=False,
                holder=lease.holder,
                model_ids=tuple(lease.model_ids),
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
            owner_label=lease.holder_label,
            matched_by=matched_by,
        )

    def _lease_base(self, lease: Lease) -> Mapping[str, Any]:
        found = self._book.get(lease.id)
        if found is None:
            return {}
        return lease_view(found, gpu_uuids=gpu_uuid_map(self._state.probe))

    def _whose(self, instance: Any) -> tuple[str | None, int]:
        """The tenant a loaded model counts as, by the label of whoever loaded or uses it."""
        label = client_label(instance.loaded_by_client)
        if not label:
            return None, instance.priority
        tenant, matched_by = self.policy.match(Caller("local", label=label))
        return (tenant if matched_by != "default" else None), instance.priority

    # -- beside the live acquire ---------------------------------------------------------------

    def note_acquire(self, body: Mapping[str, Any], caller: Caller, today: str) -> None:
        """An acquire was answered: ``granted``, or the refusal's code. Compare, off the request."""
        if self.stopped_because is not None:
            return
        with contextlib.suppress(Exception):
            work = run_in_threadpool(self.compare, dict(body), caller, today)
            task = asyncio.get_running_loop().create_task(work)
            self._pending.add(task)
            task.add_done_callback(self._pending.discard)

    def compare(self, body: Mapping[str, Any], caller: Caller, today: str) -> str | None:
        """What the broker would have said to this acquire. ``None`` when it cannot tell."""
        try:
            spec = read_acquire(body, None, Limits(), local=False).spec
            with self.service.changed:
                broker = self.service.broker
                bars = broker.vt1_bars(caller, spec)
                cards = {c.index for c in broker.reading.cards} if broker.reading else set()
                tenant, matched_by = self.policy.match(caller, spec.holder)
                self.service.note_label(caller)
            claim = spec.claims[0]
            wanted = set(claim.devices) if claim.devices is not None else cards - set(claim.avoid)
            in_the_way = {d: case for d, (case, _) in bars.items() if d in wanted}
            # Named cards: one barred card refuses. "auto": only when too few are left.
            stuck = bool(in_the_way) and (
                claim.devices is not None or len(wanted) - len(in_the_way) < claim.count
            )
            if today == "granted":
                verdict = "would_refuse" if stuck else "same"
            else:
                verdict = "could_queue"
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
                cases=sorted(set(in_the_way.values())),
                tenant=tenant,
                matched_by=matched_by,
                priority=spec.priority or 3,
            )
        return verdict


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
    except (StoreError, sqlite3.Error, ValueError, KeyError) as exc:
        log.error("the broker is not available; the server goes on without it", error=str(exc))
        return None
