# SPDX-License-Identifier: MIT-0
"""The broker beside the live server, in ``observe`` mode (docs/BROKER-INTEGRATION.md).

It measures, shows (``/api/broker/v1``) and writes down **what it would do**. It decides nothing: no
lease, load or unload goes through it, and whatever goes wrong in here stays in here:

* It measures on a thread of its own, with counters of its own. The cards it asks through the
  server's probe, the only one that may talk to the driver: should that call hang, everybody else
  gets the last figures after a short wait (D99), and no worker thread is taken from a request.
* It keeps its state in a file of its own, ``broker.sqlite3``; it never opens the registry.
* The one entrance from the live server (:meth:`BrokerRuntime.note_acquire`) puts a note in a short
  list and returns. It waits for nothing and never raises.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
import time
from collections import Counter, deque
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
from studioforge.broker.store import BrokerStore
from studioforge.broker.wire import read_acquire
from studioforge.core.attribution import client_label
from studioforge.core.broker_reading import BrokerReader
from studioforge.core.leases import lease_view
from studioforge.db import _Connection
from studioforge.logging import get_logger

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
    """Built by ``create_app`` when ``broker.mode`` is ``observe``."""

    def __init__(self, state: Any, *, reader: BrokerReader | None = None) -> None:
        config = state.config
        self.mode: str = config.broker.mode
        self._state = state
        self._seen: Counter[str] = Counter()
        self._watcher = _Watcher(self._seen)
        self._book = state.leases
        self._db = sqlite3.connect(
            str(Path(config.data_dir) / DB_FILE),
            check_same_thread=False,
            timeout=1.0,
            factory=_Connection,
        )
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.execute("PRAGMA journal_size_limit=4194304")
        store = BrokerStore(self._db)
        store.create()
        self.policy = _load_policy(store, config.broker.policy_file)
        self.service = BrokerService(
            self.policy, lambda at: Clock(start=at), self._watcher, store, unsaid=NOT_DONE
        )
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
        )
        self._failures = 0
        self.stopped_because: str | None = None
        self._thread: threading.Thread | None = None
        self._wake = threading.Event()
        self._ending = False
        self._summary_at = time.monotonic() + SUMMARY_EVERY_S
        self._last_used: dict[str, float] = {}
        self._notes: deque[tuple[dict[str, Any], Caller, str]] = deque(maxlen=MAX_NOTES)

    # -- life --------------------------------------------------------------------------------

    def start(self) -> None:
        """Once the server is up."""
        if self._thread is None:
            log.info("broker observes; it decides nothing", mode=self.mode)
            # A daemon: should a driver call never return, the process can still end.
            self._thread = threading.Thread(target=self._run, name="broker-observe", daemon=True)
            self._thread.start()

    async def stop(self) -> None:
        """Waits at most ``STOP_WAIT_S``, whatever the thread is stuck in."""
        await run_in_threadpool(self._stop)

    def _stop(self) -> None:
        self._ending = True
        self._wake.set()
        if self._thread is not None:
            self._thread.join(STOP_WAIT_S)
            if self._thread.is_alive():
                log.warning("broker observe: a measurement hangs; left behind")
                return  # it may still use the database, which ends with the process
        # A worker of the API may still be saving. Closing under it would end the process (D99),
        # and ``with connection:`` commits past the lock of ``_Connection``; but every use of the
        # database happens under the service's lock.
        if not self.service.changed.acquire(timeout=CLOSE_WAIT_S):
            log.warning("broker observe: its database is in use; left open")
            return
        try:
            with contextlib.suppress(sqlite3.Error):
                self._db.close_within(CLOSE_WAIT_S)
        finally:
            self.service.changed.release()

    def _run(self) -> None:
        try:
            while not self._ending and self.stopped_because is None:
                self.round()
                next_at = time.monotonic() + self._pause_s()
                while not self._ending and (left := next_at - time.monotonic()) > 0:
                    self._wake.wait(left)
                    self._wake.clear()
                    self.compare_noted()
        except Exception as exc:  # noqa: BLE001 - a silent end would look like a quiet machine
            self.stopped_because = type(exc).__name__
            log.error("broker observe: stopped; the server goes on", error=type(exc).__name__)

    def _pause_s(self) -> float:
        return self.policy.limits.tick_s

    def round(self) -> None:
        """Look once. A failure is logged and counted; it never leaves this method."""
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
        holder = str(lease.holder)[:MAX_TEXT]
        caller = Caller(actor, label=str(lease.holder_label or holder)[:MAX_TEXT])
        self.service.note_label(caller)
        tenant, matched_by = self.policy.match(caller, holder)
        return Lease(
            id=lease.id,
            # No vacate_url: in observe mode the broker must not even think of asking.
            spec=Spec(
                priority=lease.priority,
                ttl_s=lease.idle_ttl_s,
                vt2=False,
                holder=holder,
                model_ids=tuple(str(m)[:MAX_TEXT] for m in lease.model_ids[:MAX_MODELS]),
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
        return lease_view(found, gpu_uuids=self._reader.uuids())

    def _whose(self, instance: Any) -> tuple[str | None, int]:
        """The tenant a loaded model counts as, by the label of whoever loaded or uses it."""
        label = client_label(instance.loaded_by_client)
        if not label:
            return None, instance.priority
        tenant, matched_by = self.policy.match(Caller("local", label=label))
        return (tenant if matched_by != "default" else None), instance.priority

    # -- beside the live acquire ---------------------------------------------------------------

    def note_acquire(self, body: Mapping[str, Any], caller: Caller, today: str) -> None:
        """An acquire was answered: ``granted``, or the refusal's code. Compared later."""
        if self.stopped_because is None:
            self._notes.append((dict(body), caller, today))
            self._wake.set()

    def compare_noted(self) -> None:
        with contextlib.suppress(IndexError):
            while not self._ending:
                self.compare(*self._notes.popleft())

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
    except Exception as exc:  # noqa: BLE001 - whatever it is, the server must start
        log.error(
            "the broker is not available; the server goes on without it",
            error=f"{type(exc).__name__}: {exc}",
        )
        return None
