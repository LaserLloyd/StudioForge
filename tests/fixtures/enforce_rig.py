# SPDX-License-Identifier: MIT-0
"""A whole server with an enforcing broker on a pretend machine: no GPU, no engine, no port.

Real: the app and its routes, authentication, the lease book, the model manager's lease and
admission code, the broker with its database. Pretended: cards, processes, commit memory, model
children, and time. Nothing happens by itself: :meth:`Machine.round` measures and decides, and
:meth:`Machine.settle` does so until nothing changes any more.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from tests.fixtures.classic_script import Library
from tests.unit.test_gateway_lifecycle import CountingSupervisor, make_record

from studioforge.api.app import build_state, create_app
from studioforge.config import Config
from studioforge.core import broker_gate, broker_hands, broker_reading, leases, manager
from studioforge.core.broker_runtime import BrokerRuntime
from studioforge.errors import InsufficientVramError
from studioforge.types import GpuInfo, InFlightRequest, InstanceInfo, LoadPlan

GIB = 1024**3
BASE = "/api/broker/v1"
SIZES = {0: 32, 1: 32, 2: 24, 3: 24}
MODELS = {"m/chat": 10, "m/bench": 20, "m/agent": 12, "m/small": 4, "m/pinned": 6}
TENANTS: list[dict[str, Any]] = [
    {"name": "chat", "role": "interactive_chat", "default_priority": 1, "priority_ceiling": 1},
    {"name": "video", "default_priority": 2, "priority_ceiling": 1},
    {"name": "painter", "default_priority": 3, "priority_ceiling": 2},
    {"name": "translator", "default_priority": 3, "priority_ceiling": 3},
    {"name": "bench", "role": "benchmark", "default_priority": 3, "priority_ceiling": 2},
]


def policy(**settings: Any) -> dict[str, Any]:
    return {
        "schema": "studioforge.broker.policy/v1",
        "tenants": [dict(row) for row in TENANTS],
        "settings": {"settling_s": 0, "resident_min_stay_s": 0, "min_runtime_s": 0, **settings},
    }


class Time:
    """Moves only when told; stands in for the ``time`` module where the server reads it."""

    def __init__(self) -> None:
        self.wall = 1_800_000_000.0
        self.mono = 1000.0

    def pass_(self, seconds: float) -> None:
        self.wall += seconds
        self.mono += seconds

    def module(self) -> Any:
        return SimpleNamespace(
            time=lambda: self.wall,
            monotonic=lambda: self.mono,
            strftime=time.strftime,
            perf_counter=time.perf_counter,
        )


class Shelf(Library):
    """The library, for a server that is also asked to serve."""

    def touch(self, model_id: str) -> None:
        pass

    def add_ephemeral(self, record: Any) -> None:
        self._records.append(record)

    def drop_ephemeral(self, model_id: str) -> None:
        self._records = [r for r in self._records if r.id != model_id]

    def ephemeral_records(self) -> list[Any]:
        return [r for r in self._records if getattr(r, "ephemeral", False)]


class RunningTime(Time):
    """Goes by itself, ``speed`` times as fast as the real one: for a server that is served."""

    def __init__(self, speed: float) -> None:
        self.speed = speed
        self._wall0, self._mono0 = time.time(), time.monotonic()

    @property
    def mono(self) -> float:
        return self._mono0 + (time.monotonic() - self._mono0) * self.speed

    @property
    def wall(self) -> float:
        return self._wall0 + (time.monotonic() - self._mono0) * self.speed


class Supervisor(CountingSupervisor):
    """Children that are up at once, with the requests they answer."""

    def __init__(self, clock: Time) -> None:
        super().__init__()
        self._clock = clock
        self.class_of_request: Any = None
        #: ``(model, best class in flight)`` of every child that was stopped.
        self.stopped: list[tuple[str, int | None]] = []
        self.pids = 100

    def put(self, model_id: str, devices: list[int], **more: Any) -> InstanceInfo:
        self.pids += 1
        gib = MODELS.get(model_id.split(":")[0], 8) / len(devices)
        info = InstanceInfo(
            model_id=model_id,
            state="ready",
            pid=self.pids,
            ttl_s=more.pop("ttl_s", 1800),
            started_at=self._clock.wall,
            last_activity_at=self._clock.wall,
            plan=LoadPlan(
                model_id=model_id,
                devices=list(devices),
                ctx_size=32768,
                ctx_per_slot=32768,
                parallel=1,
                kv_cache_type="f16",
                per_gpu_bytes={d: int(gib * GIB) for d in devices},
            ),
            **more,
        )
        self.instances[model_id] = info
        return info

    def mark_request_start(self, model_id: str, *, client: str | None = None) -> str | None:
        info = self.instances.get(model_id)
        if info is None:
            return None
        self.starts += 1
        info.active_requests += 1
        info.last_activity_at = self._clock.wall
        classify = self.class_of_request
        priority, tenant = classify(model_id) if classify is not None else (None, None)
        request_id = f"req-{self.starts}"
        info.in_flight.append(
            InFlightRequest(
                id=request_id,
                started_at=self._clock.wall,
                client=client,
                priority=priority,
                tenant=tenant,
            )
        )
        return request_id

    def mark_request_end(self, model_id: str, **kw: Any) -> None:
        info = self.instances.get(model_id)
        if info is None:
            return
        info.active_requests = max(0, info.active_requests - 1)
        info.last_activity_at = self._clock.wall
        info.in_flight = [e for e in info.in_flight if e.id != kw.get("request_id")]

    async def stop(self, model_id: str, **_kwargs: Any) -> None:
        info = self.instances.get(model_id)
        if info is not None:
            self.stopped.append((model_id, broker_gate.best_in_flight(info)))
        await asyncio.sleep(0)
        self.instances.pop(model_id, None)


def _completion(_request: httpx.Request) -> httpx.Response:
    """What every child of the pretend supervisor answers."""
    message = {"role": "assistant", "content": "pong"}
    choice = {"index": 0, "message": message, "finish_reason": "stop"}
    return httpx.Response(200, json={"id": "c", "object": "chat.completion", "choices": [choice]})


class Machine:
    """See the module's docstring. ``http`` speaks to the server; ``key(name)`` makes a caller.

    ``port``: the one the server's configuration names; give the real one when it is served.
    ``more_models``: ids the library has besides :data:`MODELS`.
    """

    def __init__(
        self,
        folder: Path,
        document: Any,
        mode: str,
        clock: Time,
        *,
        port: int = 1234,
        more_models: tuple[str, ...] = (),
    ) -> None:
        self.folder, self.document, self.mode, self.clock = folder, document, mode, clock
        self.port, self.more_models = port, more_models
        #: pid -> (card, GiB on it, GiB of commit).
        self.programs: dict[int, tuple[int, float, float]] = {}
        self.model_commit = 2.0
        self.commit: dict[str, float] = {}
        self.commit_total = 256.0
        self.broken = False
        self.tokens: dict[str, str] = {}
        self.vacates: list[dict[str, Any]] = []
        self.vacate_works = True
        self.app: FastAPI
        self.http: httpx.AsyncClient
        self.runtime: BrokerRuntime

    # -- the server ------------------------------------------------------------------------

    def build(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        file = self.folder / "policy.json"
        file.write_text(json.dumps(self.document), "utf-8")
        config = Config(
            data_dir=self.folder / "data",
            server={"host": "127.0.0.1", "port": self.port},
            models={"dir": self.folder / "models", "auto_load_pinned": False},
            gui={"enabled": False},
            watchdog={"enabled": False},
            logging={"level": "ERROR"},
            broker={"mode": self.mode, "policy_file": file},
        )
        state = build_state(config)
        state.probe = state.planner.probe = self
        records = [
            make_record(m, **({"pinned": True} if m == "m/pinned" else {}))
            for m in (*MODELS, *self.more_models)
        ]
        state.registry = state.manager.registry = state.planner.registry = Shelf(records)
        state.supervisor = state.manager.supervisor = Supervisor(self.clock)
        state.manager._vacate_sender = self._vacate
        state.manager._load_once = self._load_once
        state.manager._restore_leases()
        state.broker = BrokerRuntime(
            state, mono=lambda: self.clock.mono, wall=lambda: self.clock.wall
        )
        self.app = create_app(config, state=state, start_background=False)
        self.runtime = state.broker
        self.runtime._reader._gpu_processes = self._gpu_processes
        self.runtime._reader._look_up = self._look_up  # type: ignore[method-assign]
        self.runtime._reader._commit = self._commit  # type: ignore[method-assign]
        self.app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(_completion))
        self.supervisor: Supervisor = state.supervisor
        self.manager = state.manager
        self.book = state.leases
        self.http = httpx.AsyncClient(
            transport=httpx.ASGITransport(self.app, client=("127.0.0.1", 5000)),
            base_url="http://127.0.0.1:1234",
        )

    def start(self) -> None:
        """What ``BrokerRuntime.start`` does, without its thread."""
        runtime = self.runtime
        runtime._thread = SimpleNamespace(  # type: ignore[assignment]
            join=lambda _s=None: None, is_alive=lambda: False
        )
        runtime._loop = asyncio.get_running_loop()
        runtime._install_key_policy()
        self.book.on_change = runtime._note_book
        runtime.measured = self._measured  # type: ignore[method-assign]
        runtime._look_at_the_book()
        if runtime._start_deciding:
            runtime._decide_from_now_on()
        else:
            runtime._note_run("held" if runtime.held_back else "observe", clean=False)

    async def crash(self) -> None:
        """The process is gone: nothing is told goodbye, children die with it (D23)."""
        await self.http.aclose()
        self.runtime._db.close_within(1.0)
        self.app.state.db.close()
        for task in [*self.manager._vacate_tasks, *self.runtime._tasks]:
            task.cancel()
        if self.runtime._hands is not None:
            for task in list(self.runtime._hands._tasks):
                task.cancel()
        await asyncio.sleep(0)

    async def stop(self) -> None:
        """An orderly end."""
        await self.http.aclose()
        await self.runtime.stop()
        self.app.state.db.close()

    async def restart(self, *, crash: bool = False, mode: str | None = None) -> None:
        await (self.crash() if crash else self.stop())
        self.mode = mode or self.mode
        self.build()
        self.start()
        await self.settle()

    async def _measured(self) -> None:
        """What the broker's thread does soon after a kick."""
        if self.runtime._kicked:
            self.runtime._kicked = False
            await self.round()

    # -- the machine -----------------------------------------------------------------------

    def list_gpus(self) -> list[GpuInfo]:
        if self.broken:
            raise RuntimeError("no driver")
        return self._cards()

    def _cards(self) -> list[GpuInfo]:
        used = dict.fromkeys(SIZES, 0.2)
        for info in self.supervisor.list() if hasattr(self, "supervisor") else ():
            for d, amount in (info.plan.per_gpu_bytes if info.plan else {}).items():
                used[int(d)] += amount / GIB
        for card, gib, _ in self.programs.values():
            used[card] += gib
        return [
            GpuInfo(
                index=i,
                name="card",
                total_bytes=size * GIB,
                free_bytes=max(1, int((size - used[i]) * GIB)),
                used_bytes=int(used[i] * GIB),
                compute_capability=(12, 0) if size == 32 else (8, 6),
            )
            for i, size in SIZES.items()
        ]

    def processes(self) -> list[Any]:
        return []

    def _gpu_processes(self) -> dict[int, dict[int, int]]:
        rows: dict[int, dict[int, int]] = {4: {0: 1}}
        for info in self.supervisor.list():
            if info.plan and info.pid:
                rows[info.pid] = {int(d): b for d, b in info.plan.per_gpu_bytes.items()}
        for pid, (card, gib, _) in self.programs.items():
            rows[pid] = {card: int(gib * GIB)}
        return rows

    def _look_up(self, pid: int) -> Any:
        return broker_reading._Known(1.0, "program.exe", ())

    def _commit(self, pids: Any) -> dict[int, float]:
        mine = {
            i.pid: self.commit.get(i.model_id, self.model_commit) for i in self.supervisor.list()
        }
        mine |= {pid: commit for pid, (_, _, commit) in self.programs.items()}
        return {int(p): mine[p] for p in pids if p in mine}

    def commit_charge(self) -> tuple[float, float]:
        used = 20.0 + sum(
            self.commit.get(i.model_id, self.model_commit) for i in self.supervisor.list()
        )
        used += sum(commit for _, _, commit in self.programs.values())
        return self.commit_total, self.commit_total - used

    async def _vacate(self, lease: Any, body: dict[str, Any], *, timeout_s: float) -> Any:
        self.vacates.append(body)
        return (True, "200") if self.vacate_works else (False, "ConnectError")

    async def _load_once(self, record: Any, *, priority: int = 3, **how: Any) -> InstanceInfo:
        """In place of the planner and the engine: the emptiest card with room; evicts idle
        models of an equal or worse class, as the planner does."""
        need = MODELS.get(record.id, 8)
        blocked = self.book.blocked_for(record.id)
        own = self.book.for_model(record.id)
        cards = [d for d in SIZES if d not in blocked and (own is None or d in own.devices)]
        for evict in (False, True):
            for card in sorted(cards, key=lambda d: -self._free(d)):
                here = [i for i in self.supervisor.list() if i.plan and card in i.plan.devices]
                keeps = self.manager.planner.keeps
                able = [
                    i
                    for i in here
                    if i.active_requests == 0
                    and i.ttl_s != 0
                    and i.priority >= priority
                    and self.book.for_model(i.model_id) is None
                    and not (keeps is not None and keeps(i.model_id, priority))
                ]
                gain = sum(MODELS.get(i.model_id, 8) for i in able) if evict else 0
                if self._free(card) + gain < need:
                    continue
                for victim in able if evict and self._free(card) < need else ():
                    await self.supervisor.stop(victim.model_id)
                return self.supervisor.put(record.id, [card], priority=priority)
        leased = {d for lease in self.book.all() for d in lease.devices}
        if not cards and not leased:
            raise self.manager._spoken_for(record.id)
        code = "gpu_leased" if not cards else None
        raise InsufficientVramError("no room", code=code, details={"required_bytes": need * GIB})

    def _free(self, card: int) -> float:
        return next(g.free_bytes for g in self._cards() if g.index == card) / GIB

    # -- driving it ------------------------------------------------------------------------

    async def round(self) -> None:
        await asyncio.to_thread(self.runtime.round)
        await asyncio.sleep(0)  # what was handed to the loop begins
        await asyncio.sleep(0)

    async def settle(self, rounds: int = 3) -> None:
        for _ in range(rounds):
            await self.round()
            await self.quiet()

    async def quiet(self) -> None:
        """Everything that was started and waits for nobody is done."""
        for _ in range(200):
            hands = self.runtime._hands
            tasks = [*self.runtime._tasks, *self.manager._vacate_tasks, *self.runtime.gate._tasks]
            tasks += list(hands._tasks) if hands is not None else []
            if not [t for t in tasks if not t.done()]:
                return
            await asyncio.sleep(0.002)

    async def pass_(self, seconds: float, step: float = 5.0) -> None:
        while seconds > 0:
            self.clock.pass_(min(step, seconds))
            seconds -= step
            await self.round()
            await asyncio.sleep(0.003)
            while self.runtime.gate.going:  # noqa: ASYNC110 - real time: the last look
                await asyncio.sleep(0.005)

    # -- callers ---------------------------------------------------------------------------

    def key(self, name: str, scope: str = "inference") -> dict[str, str]:
        """The headers of a program called ``name``, with a key of its own."""
        if name not in self.tokens:
            self.tokens[name] = self.app.state.accounts.create_key(name, scope)[1]
        return {"Authorization": f"Bearer {self.tokens[name]}", "X-SF-Client": name}

    async def ask(self, who: str, devices: Any = "auto", **body: Any) -> httpx.Response:
        """A classic acquire, unless ``body`` or ``prefer`` says otherwise."""
        headers = self.key(who)
        if body.pop("prefer", False):
            headers["Prefer"] = "respond-async"
        sent = {"holder": who, **({"devices": devices} if devices is not None else {}), **body}
        return await self.http.post("/api/leases", json=sent, headers=headers)

    async def hold(self, who: str, devices: Any = "auto", **body: Any) -> str:
        reply = await self.ask(who, devices, **body)
        assert reply.status_code == 200, reply.text
        return str(reply.json()["id"])

    async def ticket(self, who: str, devices: Any = None, **body: Any) -> str:
        reply = await self.ask(who, devices, prefer=True, **body)
        assert reply.status_code == 202, reply.text
        return str(reply.json()["name"]).removeprefix("requests/")

    async def see(self, who: str, request_id: str) -> dict[str, Any]:
        reply = await self.http.get(f"{BASE}/requests/{request_id}", headers=self.key(who))
        return dict(reply.json())

    async def release(self, who: str, lease_id: str, query: str = "") -> httpx.Response:
        return await self.http.delete(f"/api/leases/{lease_id}{query}", headers=self.key(who))

    async def renew(self, who: str, lease_id: str, **body: Any) -> httpx.Response:
        sent = {"renew_time": "now", **body}
        return await self.http.patch(f"/api/leases/{lease_id}", json=sent, headers=self.key(who))

    async def state(self) -> dict[str, Any]:
        reply = await self.http.get(f"{BASE}/state", headers=self.key("admin", "admin"))
        assert reply.status_code == 200, reply.text
        return dict(reply.json())

    async def decisions(self) -> list[dict[str, Any]]:
        reply = await self.http.get(
            f"{BASE}/decisions", params={"limit": 500}, headers=self.key("admin", "admin")
        )
        assert reply.status_code == 200, reply.text
        return list(reply.json()["decisions"])

    async def switch(self, mode: str) -> dict[str, Any]:
        reply = await self.http.patch(
            "/api/config", json={"broker.mode": mode}, headers=self.key("admin", "admin")
        )
        assert reply.status_code == 200, reply.text
        return dict(reply.json())


@asynccontextmanager
async def machine(
    folder: Path, *, mode: str = "enforce", document: Any = None, clock: Time | None = None
) -> AsyncIterator[Machine]:
    """A running machine; the ``time`` of the server's modules is the machine's."""
    clock = clock or Time()
    with pytest.MonkeyPatch.context() as patch:
        for module in (leases, manager, broker_gate, broker_hands):
            patch.setattr(module, "time", clock.module())
        rig = Machine(folder, document or policy(), mode, clock)
        patch.setattr(broker_reading, "commit_charge", rig.commit_charge)
        rig.build()
        rig.start()
        await rig.settle(2)
        try:
            yield rig
        finally:
            await rig.quiet()
            await rig.stop()
