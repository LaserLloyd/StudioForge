# SPDX-License-Identifier: MIT-0
"""The core with a lock, a disk and hands: what the server holds one of.

:class:`BrokerService` serialises the calls, has the effects carried out, saves the state and
keeps the events. Everything that touches the world is behind :class:`Hands`, which the
integration writes; there is no thread and no timer in here.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, Protocol, TypeVar

from studioforge.broker.core import Broker
from studioforge.broker.counters import Counters
from studioforge.broker.events import Event, EventLog
from studioforge.broker.model import (
    AuditNote,
    BrokerRefusal,
    Caller,
    Clock,
    Decision,
    Effect,
    GrantLease,
    Lease,
    Reading,
    Request,
    Spec,
)
from studioforge.broker.policy import PolicyBook, PolicyError
from studioforge.broker.store import BrokerStore, StoreError

log = logging.getLogger(__name__)
T = TypeVar("T")

IDEMPOTENCY_KEEP_S = 86400.0
#: A call that never said how it ended stops being "in progress" after this.
RUNNING_KEEP_S = 900.0
#: How long a caller waits for the lock.
LOCK_WAIT_S = 5.0
MAX_IDEMPOTENT = 2000  # the oldest go first
#: Unmatched labels to remember; the text is the caller's, so it is bounded.
MAX_LABELS = 100
#: Ids handed out after the last save may be lost; new ones start well above them.
EVENT_ID_GAP = 10_000


class Hands(Protocol):
    """What the server does for the broker. Called with the broker's lock held: be quick."""

    def grant(self, effect: GrantLease) -> None:
        """Write the lease into the lease book, in one step, now. Raise if that fails."""

    def act(self, effect: Effect) -> None:
        """Start everything else (unload, vacate request ...). MUST NOT block or raise."""

    def audit(self, note: AuditNote) -> None:
        """One line for the server's own audit log. The broker's store keeps it as well."""

    def published(self, event: Event, tenant: str | None) -> None:
        """An event was made: wake the streams, send the webhook. MUST NOT block."""

    def decided(self, decision: Decision) -> None:
        """One decision, for the server's log. MUST NOT block."""

    def settled(self, broker: Broker) -> None:
        """Everything of this call is done: look at what stands now. Be quick; MUST NOT raise."""


class BrokerService:
    def __init__(
        self,
        policy: PolicyBook,
        clock_factory: Callable[[float], Clock],
        hands: Hands,
        store: BrokerStore | None = None,
        *,
        new_id: Callable[[str], str] | None = None,
        unsaid: frozenset[str] = frozenset(),
    ) -> None:
        """``unsaid``: event types not to publish (a broker that only observes does nothing)."""
        self.policy = policy
        self._unsaid = unsaid
        self._hands = hands
        self._store = store
        self._lock = threading.RLock()
        #: Notified after every change; long polls and streams wait on it.
        self.changed = threading.Condition(self._lock)
        self.version = 0
        self.saved = True
        #: The server stops: whoever comes now is told so and does not queue for the lock. Callers
        #: without a pause would keep it from the stop, which waits for it only a moment.
        self.ended = False
        self.counters = Counters()
        #: Called first in every call from outside, with the lock held: what the server knows and
        #: the broker does not yet (the lease book). It MUST be quick and MUST NOT raise.
        self.catch_up: Callable[[Broker], None] | None = None
        self.clock: Clock

        def make(start: float) -> Clock:
            self.clock = clock_factory(start)
            return self.clock

        snapshot = store.load() if store is not None else None
        last_event = 0
        if snapshot is None:
            self.broker = Broker(policy, make(0.0), new_id=new_id)
        else:
            last_event = int(snapshot.pop("last_event_id", 0)) + EVENT_ID_GAP
            self.broker = Broker.restore(snapshot, policy, make, new_id=new_id)
        self.events = EventLog(last_id=last_event)
        #: ``X-SF-Client`` values that no tenant answers to (a dict used as an ordered set).
        self.unmatched_labels: dict[str, None] = {}
        self._idempotent: dict[tuple[str, str, str], tuple[float, str, Any]] = {}
        self._running: dict[tuple[str, str, str], tuple[float, str]] = {}
        with self._lock:
            standing = [x for x in self.broker.leases.values() if x.standing]
            known = [(x.actor, x.owner_label) for x in standing]
            known += [(r.actor, r.owner_label) for r in self.broker.requests.values() if r.waiting]
            for actor, label in known:
                self.note_label(Caller(actor, label=label))
            self._settle()

    def note_label(self, caller: Caller) -> None:
        """Warn, once per label, that nobody mapped it: its calls count as a default tenant."""
        label = " ".join((caller.label or "").split())[:64]
        if not label or label in self.unmatched_labels or len(self.unmatched_labels) >= MAX_LABELS:
            return
        tenant, matched_by = self.policy.match(caller)
        if matched_by == "default":
            self.unmatched_labels[label] = None
            log.warning(
                "the client label %r matches no tenant of the broker policy; it counts as %r. "
                "Add it to a tenant's labels.",
                label,
                tenant,
            )

    # -- calls ---------------------------------------------------------------------------

    def call(self, work: Callable[[Broker], T]) -> T:
        """Run ``work`` on the broker, then carry out, save and publish what came of it."""
        with self._lock:
            try:
                self.look()
                return work(self.broker)
            finally:
                self._settle()

    def read(self, work: Callable[[Broker], T]) -> T:
        """As :meth:`call`, for a question. Nothing is saved or published for it, unless answering
        it changed something."""
        with self._lock:
            self.look()
            try:
                return work(self.broker)
            finally:
                if self.broker.has_news():
                    self._settle()

    @contextmanager
    def locked(self) -> Iterator[None]:
        """The lock, but not for ever: a caller hears that the broker does not answer."""
        if self.ended or not self._lock.acquire(timeout=LOCK_WAIT_S):
            raise BrokerRefusal(
                "broker_not_ready", "The broker does not answer right now.", retry_after_s=5.0
            )
        try:
            if self.ended:  # while it waited
                raise BrokerRefusal(
                    "broker_not_ready", "The broker does not answer right now.", retry_after_s=5.0
                )
            yield
        finally:
            self._lock.release()

    def look(self) -> None:
        """See what changed in the lease book since. For readers, which settle nothing."""
        if self.catch_up is not None:
            self.catch_up(self.broker)

    def tick(self, reading: Reading | None = None) -> None:
        """One round: every ``limits.tick_s``, with a fresh reading when there is one.

        The reading must have been made after the effects of the last call were carried out.
        """

        def work(broker: Broker) -> None:
            if reading is not None:
                broker.observe(reading)
            broker.tick()

        self.call(work)

    def submit(self, caller: Caller, spec: Spec, *, queue: bool) -> Lease | Request:
        """As :meth:`Broker.submit`; nobody is promised a place that a restart would lose."""
        with self._lock:
            if queue and self._store is not None:
                # First of all: a request that is refused for this must not have moved anybody.
                try:
                    self._store.check()
                except StoreError:
                    self.saved = False
                    raise BrokerRefusal(
                        "queue_unavailable",
                        "The queue cannot be saved right now.",
                        retry_after_s=30.0,
                    ) from None
            found = self.call(lambda broker: broker.submit(caller, spec, queue=queue))
            if isinstance(found, Lease) and found.end_reason == "grant_failed":
                request = self.broker.requests.get(found.request_id or "")
                if request is None or not queue:
                    raise BrokerRefusal(
                        "broker_not_ready", "The cards could not be taken.", retry_after_s=5.0
                    )
                found = request
            if isinstance(found, Request) and found.waiting and not self.saved:
                ticket = found.id
                self.call(lambda broker: broker.cancel(caller, ticket))
                raise BrokerRefusal(
                    "queue_unavailable", "The queue cannot be saved right now.", retry_after_s=30.0
                )
            return found

    def use_hands(self, hands: Hands, unsaid: frozenset[str] = frozenset()) -> None:
        """Between two calls: from now on these carry out what is decided."""
        with self._lock:
            self._hands, self._unsaid = hands, unsaid

    def keep(self, work: Callable[[Broker], T]) -> T:
        """As :meth:`call`, for what a caller relies on afterwards (overrides).

        It is written down before it counts: when it cannot be saved it is refused, and nothing
        has changed.
        """
        with self._lock:
            if self._store is not None:
                trial = self.broker.twin()
                work(trial)  # a refusal of the core's own comes from here
                try:
                    self._store.save({**trial.snapshot(), "last_event_id": self.events.last_id})
                except StoreError:
                    self.saved = False
                    raise BrokerRefusal(
                        "broker_not_ready", "This cannot be saved right now.", retry_after_s=30.0
                    ) from None
            return self.call(work)

    def change_policy(self, caller: Caller, target: str, work: Callable[[PolicyBook], T]) -> T:
        """Change the policy book, save it, and let everything that stands and waits follow."""
        with self._lock:
            old = self.policy.document()
            try:
                out = work(self.policy)
            except PolicyError as exc:
                raise BrokerRefusal("invalid_policy", str(exc), param=exc.param) from exc
            new = self.policy.document()
            if self._store is not None:
                try:
                    self._store.save_policy(new, self.policy.rotations)
                except StoreError:
                    self.policy.replace(old)
                    raise BrokerRefusal(
                        "broker_not_ready", "The policy cannot be saved.", retry_after_s=30.0
                    ) from None
            before, after = _difference(old, new)
            self.call(lambda broker: broker.policy_changed(caller, target, before, after))
            self.unmatched_labels = {}  # the new policy may know them; they are noted again
            return out

    # -- idempotency -----------------------------------------------------------------------

    def once(
        self, caller: Caller, route: str, key: str | None, body: Any, work: Callable[[], T]
    ) -> tuple[T, bool]:
        """``(what work returned, was it a repeat)``. Runs ``work`` once per key within 24 h.

        ``work`` returns the id of what it made; the caller answers a repeat with the present
        state of that. The key counts per principal, tenant and route. A refusal is not kept. Calls
        run one at a time, so "still running" cannot be seen from outside.
        """
        if not key:
            return work(), False
        with self._lock:
            name, known = self.begin_once(caller, route, key, body)
            if known is not None:
                return known, True
            out = None
            try:
                out = work()
                return out, False
            finally:
                self.end_once(name, out)

    def begin_once(
        self, caller: Caller, route: str, key: str, body: Any
    ) -> tuple[tuple[str, str, str], Any]:
        """The two halves of :meth:`once`, for work that takes a while: ``(name, what it made)``.

        ``None`` made: do the work now, then :meth:`end_once` with the name, whatever came of it.
        """
        if len(key) > 255:
            raise BrokerRefusal(
                "invalid_request_error", "Idempotency-Key is too long.", param="Idempotency-Key"
            )
        with self._lock:
            old = self.clock.now() - IDEMPOTENCY_KEEP_S
            self._idempotent = {k: v for k, v in self._idempotent.items() if v[0] >= old}
            late = self.clock.now() - RUNNING_KEEP_S
            self._running = {k: v for k, v in self._running.items() if v[0] >= late}
            digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
            who = f"{caller.actor}/{self.policy.identify(caller)}"
            # The key itself may be anything; only its hash is kept, like the body's.
            name = (who, route, hashlib.sha256(key.encode()).hexdigest())
            known = self._idempotent.get(name)
            other = known[1] if known is not None else self._running.get(name, (0.0, None))[1]
            if other is not None and other != digest:
                raise BrokerRefusal(
                    "idempotency_mismatch", "This idempotency key had another body."
                )
            if known is not None:
                return name, known[2]
            if other is not None:
                raise BrokerRefusal(
                    "idempotency_in_progress", "The first call is still running.", retry_after_s=2.0
                )
            self._running[name] = (self.clock.now(), digest)
            return name, None

    def end_once(self, name: tuple[str, str, str], made: Any) -> None:
        """``made``: what a repeat is answered with; ``None``: it was refused, and may be tried."""
        with self._lock:
            _, digest = self._running.pop(name, (0.0, None))
            if digest is None or made is None:
                return
            self._idempotent[name] = (self.clock.now(), digest, made)
            while len(self._idempotent) > MAX_IDEMPOTENT:
                del self._idempotent[next(iter(self._idempotent))]

    def audit_lines(
        self,
        limit: int,
        *,
        since: float | None = None,
        cursor: int | None = None,
        tenants: list[str] | None = None,
    ) -> tuple[list[dict[str, Any]], int | None]:
        if self._store is None:
            return [], None
        if self.ended:
            raise StoreError("closed")
        with self._lock:
            return self._store.audit(limit, since=since, cursor=cursor, tenants=tenants)

    def decision_lines(self, limit: int, *, before: int | None = None) -> list[dict[str, Any]]:
        if self._store is None:
            return []
        with self._lock:
            return self._store.decisions(limit, before=before)

    def record(self, decision: Decision) -> None:
        """A decision made beside the core (an answer to an old client)."""
        with self._lock:
            self._keep_decisions([decision])

    # -- after every call -------------------------------------------------------------------

    def _settle(self) -> None:
        for _ in range(20):  # a failed grant makes new effects; it cannot do so for ever
            effects = self.broker.take_effects()
            if not effects:
                break
            for effect in effects:
                self._carry_out(effect)
        audit = self.broker.take_audit()
        for note in audit:
            self._hands.audit(note)
        if audit and self._store is not None:
            try:
                self._store.add_audit(audit, self.clock.wall())
            except StoreError as exc:
                log.error("%d audit lines could not be saved (%s)", len(audit), exc)
        self._keep_decisions(self.broker.take_decisions())
        notes = [n for n in self.broker.take_events() if n.type not in self._unsaid]
        fresh = [(self.events.append(note, self.clock.wall()), note.tenant) for note in notes]
        self._save()
        self.version += 1
        for event, tenant in fresh:
            self._hands.published(event, tenant)
        self._hands.settled(self.broker)
        self.changed.notify_all()

    def _keep_decisions(self, decisions: list[Decision]) -> None:
        if not decisions:
            return
        self.counters.note(decisions)
        for decision in decisions:
            self._hands.decided(decision)
        if self._store is not None:
            try:
                self._store.add_decisions(decisions, self.clock.wall())
            except StoreError as exc:
                log.warning("%d decisions could not be saved (%s)", len(decisions), exc)

    def _carry_out(self, effect: Effect) -> None:
        if not isinstance(effect, GrantLease):
            self._hands.act(effect)
            return
        try:
            self._hands.grant(effect)
        except Exception as exc:  # whatever went wrong: the cards were not given
            log.warning("grant %s failed (%s)", effect.lease_id, type(exc).__name__)
            self.broker.grant_failed(effect.lease_id, type(exc).__name__)

    def _save(self) -> None:
        if self._store is None:
            return
        snapshot = {**self.broker.snapshot(), "last_event_id": self.events.last_id}
        try:
            self._store.save(snapshot)
            self.saved = True
        except StoreError as exc:
            if self.saved:
                log.error("the broker's state cannot be saved (%s)", exc)
            self.saved = False


def _difference(old: dict[str, Any], new: dict[str, Any]) -> tuple[Any, Any]:
    """The parts of the policy that changed: enough for the audit log, without the rest."""
    before: dict[str, Any] = {}
    after: dict[str, Any] = {}
    for part, name in (("tenants", "name"), ("keys", "key_id")):
        a = {row[name]: row for row in old.get(part, [])}
        b = {row[name]: row for row in new.get(part, [])}
        for key in sorted(a.keys() | b.keys()):
            if a.get(key) != b.get(key):
                before[f"{part}/{key}"], after[f"{part}/{key}"] = a.get(key), b.get(key)
    for part in ("windows", "settings"):
        if old.get(part) != new.get(part):
            before[part], after[part] = old.get(part), new.get(part)
    return before, after
