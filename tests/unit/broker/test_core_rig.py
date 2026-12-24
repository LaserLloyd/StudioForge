# SPDX-License-Identifier: MIT-0
"""A machine on a fake clock for the ``test_core_*`` files, and the simplest paths through it.

:class:`Rig` plays everything around the broker: it measures, ticks, carries out effects at once,
and renews the leases of clients that behave. Nothing here touches a GPU, a port or real time.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from typing import Any

import pytest

from studioforge.broker.core import Broker
from studioforge.broker.model import (
    BrokerRefusal,
    Caller,
    Card,
    Claim,
    Clock,
    Effect,
    EndLease,
    GrantLease,
    Lease,
    Process,
    Reading,
    Request,
    Resident,
    ShrinkLease,
    Spec,
    UnloadResident,
)
from studioforge.broker.policy import SCHEMA, PolicyBook

#: 2026-12-14 12:00 UTC, a Monday: outside every window of the tests.
NOON = 1_797_249_600.0

TENANTS: list[dict[str, Any]] = [
    {
        "name": "chat-app",
        "role": "interactive_chat",
        "default_priority": 1,
        "priority_ceiling": 1,
    },
    {"name": "voice-server", "default_priority": 3, "priority_ceiling": 1},
    {"name": "video-pipeline", "default_priority": 2, "priority_ceiling": 1},
    {
        "name": "image-frontend",
        "default_priority": 2,
        "priority_ceiling": 1,
        "presence_rule": True,
    },
    {"name": "translator", "default_priority": 3, "priority_ceiling": 1},
    {"name": "bench", "role": "benchmark", "default_priority": 3, "priority_ceiling": 2},
]

OWNER = Caller("owner", "admin")
ADMIN = Caller("key:admin", "admin")


#: Host memory: a machine on which 16 GiB are kept free. The numbers in the tests are made for it.
MARKS = {
    "host_reserve_gib": 16,
    "host_low_gib": 24,
    "host_short_gib": 16,
    "host_critical_gib": 8,
}


def policy(**more: Any) -> PolicyBook:
    """The usual tenants; ``windows`` and ``settings`` may be given."""
    return PolicyBook({"schema": SCHEMA, "tenants": TENANTS, **more})


def as_tenant(name: str) -> Caller:
    return Caller(f"key:{name}", "inference", name)


class Rig:
    """Four empty cards of 32 GiB unless told otherwise."""

    def __init__(
        self,
        cards: int | Iterable[Card] = 4,
        *,
        policy: PolicyBook | None = None,
        wall: float = NOON,
        **settings: Any,
    ) -> None:
        if isinstance(cards, int):
            cards = [Card(i, "big-32g", 32.0, 32.0) for i in range(cards)]
        self.cards: dict[int, Card] = {c.index: c for c in cards}
        self.t = 0.0
        self.wall0 = wall
        self.ids = 0
        if policy is None:
            # Graces to the second; that a notice waits to be seen has tests of its own.
            settings.setdefault("notice_delivery_s", 0)
            settings = {**MARKS, **settings}
            policy = PolicyBook({"schema": SCHEMA, "tenants": TENANTS, "settings": settings})
        self.policy = policy
        self.residents: dict[str, Resident] = {}
        self.processes: list[Process] = []
        self.commit: dict[int, float] = {}
        self.commit_free: float | None = 200.0
        self.probe_ok = True
        self.with_processes = True
        #: Holders that do not renew (and do not claim).
        self.silent: set[str] = set()
        #: Effects are kept in order; ``carry_out=False`` leaves the world as it is.
        self.carry_out = True
        self.effects: list[Effect] = []
        self.events: list[Any] = []
        self.audit: list[Any] = []
        self.decided: list[Any] = []
        self.broker = Broker(policy, self.clock(0.0), new_id=self.new_id)
        self.step(0)

    # -- plumbing --------------------------------------------------------------------------

    def new_id(self, prefix: str) -> str:
        self.ids += 1
        return f"{prefix}{self.ids:04d}"

    def clock(self, start: float) -> Clock:
        return Clock(lambda: self.t, lambda: self.wall0 + self.t, start=start)

    def reading(self) -> Reading:
        used: dict[int, float] = {}
        for process in self.processes:
            used[process.device] = used.get(process.device, 0.0) + process.gib
        for resident in self.residents.values():
            for d, gib in resident.gib.items():
                used[d] = used.get(d, 0.0) + gib
        cards = tuple(
            c if c.free_gib is None else replace(c, free_gib=c.free_gib - used.get(c.index, 0.0))
            for c in self.cards.values()
        )
        models = [
            Process(d, 9000 + n * 10 + d, 0.0, gib, "server")
            for n, r in enumerate(self.residents.values())
            for d, gib in r.gib.items()
        ]
        return Reading(
            cards=cards,
            processes=(*self.processes, *models) if self.with_processes else None,
            residents=tuple(self.residents.values()),
            probe_ok=self.probe_ok,
            commit_limit_gib=256.0,
            commit_free_gib=self.commit_free,
            process_commit_gib=dict(self.commit),
        )

    def drain(self) -> list[Effect]:
        """Take what the broker wants done, do it, and return it."""
        fresh = self.broker.take_effects()
        self.effects += fresh
        self.events += self.broker.take_events()
        self.audit += self.broker.take_audit()
        self.decided += self.broker.take_decisions()
        for effect in fresh if self.carry_out else ():
            if isinstance(effect, UnloadResident):
                self.residents.pop(effect.resident_id, None)
            elif isinstance(effect, EndLease) and effect.unload:
                for r in [r for r in self.residents.values() if r.lease_id == effect.lease_id]:
                    del self.residents[r.id]
        return fresh

    def measure(self) -> None:
        self.broker.observe(self.reading())
        self.drain()

    def step(self, seconds: float = 5.0) -> None:
        """Time passes, clients renew, the broker measures and has its round."""
        self.t += seconds
        for lease in self.standing():
            if lease.id not in self.silent and not lease.foreign:
                self.renew(lease)
        self.measure()
        self.broker.tick()
        self.drain()

    def run(self, seconds: float, every: float = 5.0) -> None:
        end = self.t + seconds
        while self.t < end - 1e-9:
            self.step(min(every, end - self.t))

    # -- what clients do -------------------------------------------------------------------

    def ask(self, tenant: str, *devices: int, queue: bool = True, **more: Any) -> Lease | Request:
        """``cards=N`` or named devices; ``notice=True`` opts in to preemption."""
        claims = more.pop("claims", None)
        if claims is None:
            given = {"devices": devices} if devices else {"count": more.pop("cards", 1)}
            given["min_free_gib"] = more.pop("min_free_gib", 0.0)
            claims = (Claim(**given),)
        accepts = more.pop("notice", False)
        spec = Spec(claims=claims, accepts_preemption=accepts, **more)
        try:
            return self.broker.submit(as_tenant(tenant), spec, queue=queue)
        finally:
            self.drain()

    def hold(self, tenant: str, *devices: int, **more: Any) -> Lease:
        """A lease that is granted at once."""
        got = self.ask(tenant, *devices, **more)
        assert isinstance(got, Lease), got
        return got

    def wait(self, tenant: str, *devices: int, **more: Any) -> Request:
        """A request that has to wait."""
        got = self.ask(tenant, *devices, **more)
        assert isinstance(got, Request), got
        return got

    def renew(self, lease: Lease, **more: Any) -> Lease:
        try:
            return self.broker.renew(Caller(lease.actor, "inference"), lease.id, **more)
        finally:
            self.drain()

    def release(self, lease: Lease, **more: Any) -> Lease:
        try:
            return self.broker.release(Caller(lease.actor, "inference"), lease.id, **more)
        finally:
            self.drain()

    def refused(self, call: Any, *args: Any, **more: Any) -> BrokerRefusal:
        with pytest.raises(BrokerRefusal) as caught:
            call(*args, **more)
        self.drain()
        return caught.value

    # -- the world -------------------------------------------------------------------------

    def load(self, id: str, *devices: int, tenant: str | None = None, **more: Any) -> Resident:
        """A model of this server, used just now. The broker is told, as the integration must."""
        gib = {d: more.pop("gib", 10.0) for d in devices}
        more.setdefault("ready_at", self.now)
        more.setdefault("last_used_at", self.now)
        self.residents[id] = Resident(id, devices, gib, tenant, **more)
        self.measure()
        return self.residents[id]

    def use(self, id: str, **more: Any) -> None:
        self.residents[id] = replace(self.residents[id], **more)
        self.measure()

    # -- looking ---------------------------------------------------------------------------

    @property
    def now(self) -> float:
        return self.broker._clock.now()

    def standing(self) -> list[Lease]:
        return [x for x in self.broker.leases.values() if x.standing]

    def lease_of(self, request: Request) -> Lease:
        assert request.phase == "granted", (request.phase, request.blocked_by)
        assert request.lease_id is not None
        return self.broker.leases[request.lease_id]

    def successor(self, lease: Lease) -> Request:
        assert lease.successor_request is not None
        return self.broker.requests[lease.successor_request]

    def codes(self, request: Request) -> set[str]:
        return {b["code"] for b in request.blocked_by}

    def done(self, kind: type) -> list[Any]:
        return [e for e in self.effects if isinstance(e, kind)]

    def told(self, name: str) -> list[Any]:
        return [e for e in self.events if e.type == name]


# -- the simplest paths --------------------------------------------------------------------


def test_a_free_card_is_granted_at_once_and_is_already_claimed():
    rig = Rig()
    lease = rig.hold("video-pipeline", 1)
    assert (lease.devices, lease.phase) == ((1,), "active")
    granted = rig.done(GrantLease)
    assert [(g.lease_id, g.devices) for g in granted] == [(lease.id, (1,))]


def test_a_request_for_a_held_card_waits_and_gets_it_after_the_release():
    rig = Rig()
    first = rig.hold("video-pipeline", 1)
    second = rig.wait("translator", 1)
    assert second.phase == "queued"
    rig.release(first)
    assert second.phase != "granted", "nobody has measured the card free yet"
    rig.step()
    assert rig.lease_of(second).devices == (1,)


def test_a_grant_from_the_queue_is_claimed_by_the_first_renewal():
    rig = Rig(1)
    first = rig.hold("video-pipeline")
    second = rig.wait("translator")
    rig.release(first)
    rig.step()
    lease = rig.lease_of(second)
    assert lease.phase == "pending_claim"
    assert rig.renew(lease).phase == "active"


def test_a_better_class_gives_notice_waits_the_grace_and_gets_the_card():
    rig = Rig(1)
    victim = rig.hold("translator", notice=True, grace_s=30)
    rig.run(150)
    asker = rig.wait("video-pipeline")
    assert victim.phase == "preempting"
    assert victim.preemption is not None and victim.preemption.forced
    assert asker.phase == "preparing"
    rig.run(25)
    assert victim.standing, "inside the grace"
    rig.run(10)
    assert victim.phase == "preempted"
    assert rig.lease_of(asker).devices == (0,)
    assert rig.successor(victim).created_at == victim.requested_at


def test_a_holder_with_shrink_gives_back_only_the_cards_asked_for():
    rig = Rig(2)
    victim = rig.hold("translator", cards=2, notice=True, can_shrink=True)
    asker = rig.wait("chat-app", 1)
    assert victim.preemption is not None and victim.preemption.devices == (1,)
    rig.renew(victim, release_devices=(1,))
    assert (victim.phase, victim.preemption, victim.devices) == ("active", None, (0,))
    assert rig.done(ShrinkLease)[-1].devices == (0,)
    rig.step()
    assert rig.lease_of(asker).devices == (1,)
