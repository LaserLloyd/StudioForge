# SPDX-License-Identifier: MIT-0
"""Random days on a whole (pretend) server, against what must always hold (docs/BROKER.md 17).

Old and new programs, people, loads, strangers on cards, broken readings, switching, restarts and
crashes, in an order that a seed decides: a failure names its seed and step and happens again. The
rules are written from the document; nothing here asks the scheduler what it thinks.
"""

from __future__ import annotations

import asyncio
import random
from pathlib import Path
from typing import Any

import pytest

from studioforge.broker.core import STAND_IN_MAX_S
from tests.fixtures.enforce_rig import BASE, SIZES, Machine, machine, policy
from tests.fixtures.replay import replay

STEPS = 130
#: What a caller may be told. Never a 500, never a hang.
ALLOWED = {200, 201, 202, 400, 403, 404, 409, 410, 422, 429, 503, 507}
OLD = ["painter", "translator", "video", "bench"]
CEILING = {"painter": 2, "translator": 3, "video": 1, "bench": 2, "chat": 1}
CHAT_S = 1800.0


class Day:
    def __init__(self, rig: Machine, seed: int) -> None:
        self.rig, self.dice = rig, random.Random(seed)
        self.names = 0
        #: Lease -> what this test knows of it: whose, which kind.
        self.leases: dict[str, dict[str, Any]] = {}
        self.tickets: dict[str, str] = {}
        self.running: list[tuple[str, str, float]] = []
        self.calls: list[asyncio.Task[Any]] = []
        #: When a chat last used a model.
        self.chatted: dict[str, float] = {}
        #: Models that a benchmark loaded and uses without a lease: nobody but the owner moves them.
        self.benched: set[str] = set()
        #: Those of them that were stopped, and not by the owner.
        self.taken: list[str] = []
        #: Stopped children that this test, or a holder by leaving, took down on purpose.
        self.seen_stops = 0
        #: Somebody used one of the two things that move a pinned model (docs/BROKER.md section 6).
        self.pin_may_go = False
        self.log: list[str] = []
        self.counts = {"grants": 0, "tickets": 0, "stops": 0, "cuts": 0, "restarts": 0}

    # -- what may never happen -----------------------------------------------------------------

    def check(self) -> None:
        rig = self.rig
        holder: dict[int, str] = {}
        for lease in rig.book.all():
            for card in lease.devices:
                assert card not in holder, f"card {card}: {holder[card]} and {lease.id}"
                holder[card] = lease.id
        broker = rig.runtime.service.broker
        for lease in broker.leases.values():
            if lease.standing and not lease.foreign:
                assert rig.book.get(lease.id) is not None, "a lease that the book does not have"
        if rig.runtime.mode != "enforce":
            assert rig.manager.broker_gate is None and rig.supervisor.class_of_request is None
            waiting = [r for r in broker.requests.values() if r.waiting]
            assert not waiting, "nobody waits for a broker that does not decide"
        for model, best in rig.supervisor.stopped[self.seen_stops :]:
            self.counts["stops"] += 1
            assert best != 1, f"{model} was cut while it answered a person"
            by_the_owner = any(
                row["evicted"] == model and row["evicted_by"] == "reservation"
                for row in rig.manager.evictions()
            )
            forced = self.pin_may_go or by_the_owner
            assert model != "m/pinned" or forced, "a pinned model was moved"
            since = rig.clock.wall - self.chatted.get(model, -1e9)
            safe = model in self.guarded() and since < CHAT_S and not by_the_owner
            assert not safe, f"a chat model went: {model}"
            if model in self.benched and rig.runtime.mode == "enforce" and not by_the_owner:
                self.taken.append(model)
            self.benched.discard(model)
        self.seen_stops = len(rig.supervisor.stopped)
        for request in broker.requests.values():
            if request.waiting and request.stand_in is not None and not rig.broken:
                age = broker._clock.now() - request.queued_at
                assert age <= STAND_IN_MAX_S + 200, "a place is kept for ever"
        if "m/pinned" not in rig.supervisor.instances and not rig.book.conflicts([3]):
            rig.supervisor.put("m/pinned", [3], ttl_s=0)
            self.pin_may_go = False

    def guarded(self) -> set[str]:
        """Models a chat used: safe for its half hour while a broker decides. Without one, today's
        rules hold, and an equal class may move an idle one."""
        return set(self.chatted) if self.rig.runtime.mode == "enforce" else set()

    async def consent_holds(self) -> None:
        """What a benchmark loaded without a lease went for nobody but a benchmark."""
        taken, self.taken = self.taken, []
        for model in taken:
            rows = [e for e in self.rig.manager.evictions() if e["evicted"] == model]
            assert rows, f"{model} was evicted by a load of somebody else"
            ref = rows[-1].get("decision")
            why = [d for d in await self.rig.decisions() if ref is not None and d.get("ref") == ref]
            who = why[0].get("tenant") if why else rows[-1]["evicted_by"]
            assert who == "bench", f"{model} went without consent: {rows[-1]} {why}"

    async def story_holds(self) -> None:
        """From the record: whoever was cut had been told, long enough before, by a better class."""
        rows = list(reversed(await self.rig.decisions()))
        told: dict[str, dict[str, Any]] = {}
        for row in rows:
            if row["kind"] == "notice":
                for moved in row["displaced"]:
                    told[moved["lease_id"]] = {**row, **{"of": moved["priority"]}}
            if row["kind"] == "end" and row["rule"] == "preempted" and row.get("forced"):
                self.counts["cuts"] += 1
                notice = told.get(row["lease_id"])
                assert notice is not None, "cut, and never told"
                assert row["at"] - notice["at"] >= 5 - 1e-3, "cut inside the shortest grace"
                known = self.leases.get(row["lease_id"], {})
                assert known.get("who") != "bench" or known.get("opted"), "a benchmark was cut"
                # A notice for memory may go on for a request that came later: same deadline.
                if row.get("because") == notice["rule"] == "higher_priority":
                    assert notice["by_priority"] < notice["of"], "cut by an equal or worse class"

    # -- what happens --------------------------------------------------------------------------

    async def step(self) -> None:
        acts = [
            (22, self.time_passes),
            (16, self.an_old_program_asks),
            (12, self.a_new_program_asks),
            (12, self.a_holder_renews),
            (5, self.a_holder_leaves),
            (10, self.somebody_uses_a_model),
            (8, self.an_answer_ends),
            (4, self.a_ticket_is_dropped),
            (4, self.a_stranger_comes_or_goes),
            (3, self.memory_changes),
            (2, self.the_reading_breaks_or_heals),
            (3, self.the_owner_reserves_or_clears),
            (4, self.a_benchmark_loads_a_model),
            (6, self.a_better_class_wants_a_held_card),
            (1, self.the_owner_switches),
            (1, self.the_server_restarts),
        ]
        weights, calls = zip(*acts, strict=True)
        act = self.dice.choices(calls, weights)[0]
        self.log.append(act.__name__)
        await act()
        self.calls = [c for c in self.calls if not c.done() or self.answered(c)]
        self.check()
        await self.consent_holds()

    def answered(self, call: asyncio.Task[Any]) -> bool:
        reply = call.result()
        assert reply.status_code in ALLOWED, reply.text
        return False

    def fine(self, reply: Any) -> Any:
        assert reply.status_code in ALLOWED, f"{reply.status_code}: {reply.text}"
        return reply

    async def time_passes(self) -> None:
        if self.dice.random() < 0.3:
            self.rig.commit_total = 256.0  # trouble passes, or it would be all there is
        self.rig.clock.pass_(self.dice.choice([1, 5, 5, 20, 50, 200]))
        for _ in range(self.dice.choice([1, 1, 2])):
            await self.rig.round()
        await self.rig.quiet() if not self.calls else await asyncio.sleep(0.002)

    async def an_old_program_asks(self) -> None:
        dice, who = self.dice, self.dice.choice(OLD)
        body: dict[str, Any] = {"priority": dice.choice([None, 1, 2, 3])}
        body = {k: v for k, v in body.items() if v is not None}
        if dice.random() < 0.3:
            body["force"] = self.pin_may_go = True
        if dice.random() < 0.5:
            body["vacate_url"] = "http://127.0.0.1:9/v"
        if dice.random() < 0.4:
            body["model_ids"] = [dice.choice(["m/agent", "m/bench"])]
        if dice.random() < 0.3:
            body["idle_ttl_s"] = dice.choice([60, 600])
        devices: Any = "auto" if dice.random() < 0.4 else [dice.choice(list(SIZES))]
        reply = self.fine(await self.rig.ask(who, devices, **body))
        if reply.status_code == 200:
            self.counts["grants"] += 1
            self.leases[reply.json()["id"]] = {"who": who, "opted": False}

    async def a_new_program_asks(self) -> None:
        dice, who = self.dice, self.dice.choice(OLD)
        self.names += 1
        opted = dice.random() < 0.7
        body: dict[str, Any] = {
            "claims": [
                dice.choice([{"count": 1}, {"count": 2}, {"devices": [0]}, {"devices": [1]}])
            ],
            "job_id": f"j{self.names}",
            "client_capabilities": ["preempt_notice"] if opted else [],
            "termination_grace_period_seconds": dice.choice([5, 30, 60]),
            "priority": dice.choice([1, 1, 2, 3, 3, 3]),
            "idle_ttl_s": dice.choice([90, 600, 600]),
        }
        reply = self.fine(await self.rig.ask(who, None, prefer=True, **body))
        if reply.status_code == 200:
            self.counts["grants"] += 1
            self.leases[reply.json()["id"]] = {"who": who, "opted": opted}
        elif reply.status_code == 202:
            self.counts["tickets"] += 1
            self.tickets[reply.json()["name"].removeprefix("requests/")] = who

    async def a_better_class_wants_a_held_card(self) -> None:
        """What cuts are made of; by chance alone they are rare."""
        for lease in self.rig.book.all():
            known = self.leases.get(lease.id)
            if known and known["opted"] and known["who"] in ("painter", "translator"):
                self.names += 1
                body = {"priority": 1, "job_id": f"j{self.names}", "idle_ttl_s": 600}
                claims = [{"devices": [lease.devices[0]]}]
                reply = await self.rig.ask("video", None, prefer=True, claims=claims, **body)
                if self.fine(reply).status_code == 202:
                    self.counts["tickets"] += 1
                    self.tickets[reply.json()["name"].removeprefix("requests/")] = "video"
                return

    async def collect(self) -> None:
        """Owners look at their tickets; a granted one becomes a lease that somebody renews."""
        for ticket, who in list(self.tickets.items()):
            seen = await self.rig.see(who, ticket)
            if not seen.get("done"):
                continue
            del self.tickets[ticket]
            lease = (seen.get("response") or {}).get("lease")
            if lease is not None:
                self.leases[lease["id"]] = {"who": who, "opted": True}
                self.fine(await self.rig.renew(who, lease["id"]))

    async def a_holder_renews(self) -> None:
        await self.collect()
        for lease_id, known in list(self.leases.items()):
            if self.dice.random() < 0.8:
                self.fine(await self.rig.renew(known["who"], lease_id))

    async def a_holder_leaves(self) -> None:
        if not self.leases:
            return
        lease_id = self.dice.choice(sorted(self.leases))
        known = self.leases[lease_id]
        busy = [i.model_id for i in self.rig.supervisor.list() if i.active_requests]
        lease = self.rig.book.get(lease_id)
        if lease is not None and set(lease.model_ids) & set(busy):
            return  # its own answers would be its own business; that is another test
        query = self.dice.choice(["", "", "?requeue=false"])
        self.fine(await self.rig.release(known["who"], lease_id, query))

    async def somebody_uses_a_model(self) -> None:
        who = self.dice.choice(["chat", "chat", "painter", "translator"])
        model = {"chat": "m/chat"}.get(who) or self.dice.choice(["m/small", "m/agent", "m/bench"])
        if who == "chat" and self.dice.random() < 0.2:
            model = "m/small"
        there = self.rig.supervisor.instances.get(model)
        if there is None:
            call = asyncio.create_task(
                self.rig.http.post(
                    "/v1/chat/completions",
                    json={"model": model, "messages": [{"role": "user", "content": "x"}]},
                    headers=self.rig.key(who),
                )
            )
            self.calls.append(call)
            await asyncio.sleep(0.01)
            return
        request_id = self.rig.supervisor.mark_request_start(model) or ""
        deciding = self.rig.runtime.mode == "enforce"
        there.in_flight[-1].priority = CEILING[who] if deciding else None
        if who == "chat" and deciding:
            from studioforge.core.broker_gate import _Use

            self.rig.runtime.gate._users.setdefault(model, {})["chat"] = _Use(
                1, self.rig.clock.wall
            )
            self.chatted[model] = self.rig.clock.wall
        self.running.append((model, request_id, self.rig.clock.wall))

    async def a_benchmark_loads_a_model(self) -> None:
        """Without a lease, as ``sfctl`` and today's benchmark clients may."""
        rig, model = self.rig, "m/bench"
        if model in rig.supervisor.instances:
            return
        named = any(model in lease.model_ids for lease in rig.book.all())
        room = [d for d in SIZES if rig._free(d) >= 21 and not rig.book.conflicts([d])]
        if room and not named:
            rig.supervisor.put(model, [room[0]], priority=3, loaded_by_client="bench")
            if rig.runtime.mode == "enforce":
                self.benched.add(model)
            if self.dice.random() < 0.5:
                request_id = rig.supervisor.mark_request_start(model) or ""
                self.running.append((model, request_id, rig.clock.wall))

    async def an_answer_ends(self) -> None:
        if self.running:
            model, request_id, _ = self.running.pop(self.dice.randrange(len(self.running)))
            self.rig.supervisor.mark_request_end(model, request_id=request_id)

    async def a_ticket_is_dropped(self) -> None:
        if self.tickets:
            ticket = self.dice.choice(sorted(self.tickets))
            who = self.tickets.pop(ticket)
            self.fine(
                await self.rig.http.delete(f"{BASE}/requests/{ticket}", headers=self.rig.key(who))
            )

    async def a_stranger_comes_or_goes(self) -> None:
        if self.rig.programs:
            self.rig.programs.pop(self.dice.choice(sorted(self.rig.programs)))
        else:
            self.rig.programs[900] = (self.dice.choice(list(SIZES)), 6.0, 10.0)

    async def memory_changes(self) -> None:
        self.rig.commit_total = self.dice.choice([256.0, 256.0, 60.0, 45.0, 30.0])

    async def the_reading_breaks_or_heals(self) -> None:
        self.rig.broken = not self.rig.broken
        await self.rig.round()
        self.rig.broken = False if self.dice.random() < 0.7 else self.rig.broken

    async def the_owner_reserves_or_clears(self) -> None:
        admin = self.rig.key("admin", "admin")
        rows = (await self.rig.http.get(f"{BASE}/overrides", headers=admin)).json()["overrides"]
        for row in rows:
            self.fine(await self.rig.http.delete(f"{BASE}/overrides/{row['id']}", headers=admin))
        if not rows:
            body = {
                "kind": "reserve_devices",
                "devices": [self.dice.choice(list(SIZES))],
                "tenant": self.dice.choice(["owner", None, "video"]),
                "preempt": self.dice.random() < 0.5,
                "for_s": 300,
            }
            self.pin_may_go = self.pin_may_go or bool(body["preempt"])
            self.fine(await self.rig.http.post(f"{BASE}/overrides", json=body, headers=admin))

    async def the_owner_switches(self) -> None:
        before = {lease.id for lease in self.rig.book.all()}
        stops = len(self.rig.supervisor.stopped)
        mode = "observe" if self.rig.runtime.mode == "enforce" else "enforce"
        await self.rig.switch(mode)
        if mode == "observe":
            assert {lease.id for lease in self.rig.book.all()} == before, "a lease went with it"
            assert len(self.rig.supervisor.stopped) == stops, "a model went with it"
            self.benched.clear()  # today's rules now
            self.tickets.clear()

    async def the_server_restarts(self) -> None:
        self.counts["restarts"] += 1
        crash = self.dice.random() < 0.5
        for call in self.calls:
            call.cancel()
        await asyncio.gather(*self.calls, return_exceptions=True)
        self.calls, self.running = [], []
        was = self.rig.runtime.mode
        standing = {lease.id: list(lease.devices) for lease in self.rig.book.all()}
        self.rig.broken = False
        await self.rig.restart(crash=crash)
        self.seen_stops = 0
        self.chatted.clear()
        self.benched.clear()
        granted = self.rig.runtime.service.broker.leases  # a ticket may have had its turn since
        for lease in self.rig.book.all():
            known = granted.get(lease.id)
            assert lease.id in standing or (known and not known.foreign), "a lease from nowhere"
        if crash and self.rig.mode == "enforce" and was == "enforce":
            assert self.rig.runtime.held_back == "unclean_stop"
        if self.rig.runtime.held_back:
            self.tickets.clear()
            if self.dice.random() < 0.8:
                await self.rig.switch("enforce")

    # -- the evening ---------------------------------------------------------------------------

    async def evening(self) -> None:
        """Nobody new, no trouble; everybody works a little and leaves. Then nothing is left."""
        rig = self.rig
        rig.broken, rig.commit_total = False, 256.0
        rig.programs.clear()
        for model, request_id, _ in self.running:
            rig.supervisor.mark_request_end(model, request_id=request_id)
        self.running = []
        admin = rig.key("admin", "admin")
        for row in (await rig.http.get(f"{BASE}/overrides", headers=admin)).json()["overrides"]:
            await rig.http.delete(f"{BASE}/overrides/{row['id']}", headers=admin)
        for _ in range(130):
            rig.clock.pass_(40)
            for info in rig.supervisor.list():  # the idle sweep, which nobody runs here
                idle = rig.clock.wall - info.last_activity_at
                if info.ttl_s and not info.active_requests and idle > info.ttl_s:
                    rig.supervisor.instances.pop(info.model_id)
                    self.benched.discard(info.model_id)
            await rig.settle(1)
            await self.collect()
            for lease in rig.book.all():
                await rig.http.delete(f"/api/leases/{lease.id}?requeue=false", headers=admin)
            self.calls = [c for c in self.calls if not c.done() or self.answered(c)]
            self.check()
            broker = rig.runtime.service.broker
            waiting = [r for r in broker.requests.values() if r.waiting]
            if not waiting and not rig.book.all() and not self.calls:
                break
            await asyncio.sleep(0.02)
        else:
            left = [(r.tenant, r.phase, r.blocked_by) for r in waiting]
            raise AssertionError(f"it does not come to rest: {left} {rig.book.all()}")
        outlook = rig.runtime.service.broker.outlook()
        assert not outlook.draining and not outlook.closing
        await self.story_holds()


async def one_day(
    folder: Path,
    seed: int,
    steps: int = STEPS,
    *,
    story: list[str] | None = None,
    **timers: Any,
) -> dict[str, int]:
    """``story``: gets every act of the day and every decision the broker made."""
    document = policy(reacquire_hold_s=20, claim_s=60, **timers)
    next(t for t in document["tenants"] if t["name"] == "video")["host_memory_gib"] = 20
    async with machine(folder, document=document) as rig:
        day = Day(rig, seed)
        rig.supervisor.put("m/pinned", [3], ttl_s=0)
        for step in range(steps):
            try:
                await day.step()
            except Exception as error:
                tail = " > ".join(day.log[-8:])
                raise AssertionError(f"seed {seed}, step {step} ({tail}): {error}") from error
        await day.evening()
        if story is not None:
            story += day.log + [repr(sorted(row.items())) for row in await rig.decisions()]
        return day.counts


@pytest.mark.parametrize("seed", range(16))
def test_whatever_happens_the_rules_hold_and_the_day_ends(tmp_path: Path, seed: int) -> None:
    replay(seed, lambda: one_day(tmp_path, seed))


@pytest.mark.parametrize("seed", range(200, 204))
def test_the_rules_hold_with_the_protective_times_of_a_real_policy(
    tmp_path: Path, seed: int
) -> None:
    times = {"settling_s": 60, "resident_min_stay_s": 60, "min_runtime_s": 120}
    replay(seed, lambda: one_day(tmp_path, seed, **times))


def test_the_same_seed_is_the_same_day(tmp_path: Path) -> None:
    """Else a seed that fails could not be looked at again."""
    days: list[list[str]] = []
    for name in ("one", "two"):
        story: list[str] = []
        replay(7, lambda name=name, story=story: one_day(tmp_path / name, 7, story=story))
        days.append(story)
    assert len(days[0]) > 20 and days[0] == days[1]


def test_the_days_reach_what_they_are_meant_to_check(tmp_path: Path) -> None:
    """Random tests in which nobody is ever moved would pass for the wrong reason."""
    total: dict[str, int] = {}
    for seed in range(100, 105):
        day = replay(seed, lambda seed=seed: one_day(tmp_path / str(seed), seed))
        for name, count in day.items():
            total[name] = total.get(name, 0) + count
    assert total["grants"] > 20 and total["tickets"] > 10 and total["stops"] > 3, total
    assert total["cuts"] > 0 and total["restarts"] > 0, total
