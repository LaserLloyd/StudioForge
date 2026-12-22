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
from collections.abc import Callable
from typing import Any, Protocol, TypeVar

from studioforge.broker.core import Broker
from studioforge.broker.events import Event, EventLog
from studioforge.broker.model import (
    AuditNote,
    BrokerRefusal,
    Caller,
    Clock,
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
                return work(self.broker)
            finally:
                self._settle()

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
            if queue and not self.saved:
                self._save()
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
        if len(key) > 255:
            raise BrokerRefusal(
                "invalid_request_error", "Idempotency-Key is too long.", param="Idempotency-Key"
            )
        with self._lock:
            now = self.clock.now()
            old = now - IDEMPOTENCY_KEEP_S
            self._idempotent = {k: v for k, v in self._idempotent.items() if v[0] >= old}
            digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
            who = f"{caller.actor}/{self.policy.identify(caller)}"
            # The key itself may be anything; only its hash is kept, like the body's.
            name = (who, route, hashlib.sha256(key.encode()).hexdigest())
            known = self._idempotent.get(name)
            if known is not None:
                if known[1] != digest:
                    raise BrokerRefusal(
                        "idempotency_mismatch", "This idempotency key had another body."
                    )
                return known[2], True
            out = work()
            self._idempotent[name] = (now, digest, out)
            while len(self._idempotent) > MAX_IDEMPOTENT:
                del self._idempotent[next(iter(self._idempotent))]
            return out, False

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
        with self._lock:
            return self._store.audit(limit, since=since, cursor=cursor, tenants=tenants)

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
        notes = [n for n in self.broker.take_events() if n.type not in self._unsaid]
        fresh = [(self.events.append(note, self.clock.wall()), note.tenant) for note in notes]
        self._save()
        self.version += 1
        for event, tenant in fresh:
            self._hands.published(event, tenant)
        self.changed.notify_all()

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
