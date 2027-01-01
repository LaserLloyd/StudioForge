# SPDX-License-Identifier: MIT-0
"""What a classic (vt.1) lease client can see, as a script that can be replayed.

Guaranteed: the same calls in the same order against the same four fake cards, on a clock that
only the script moves. Every scenario starts from an app of its own. No GPU, engine, network or
port is used.

Record again with the sources of the build whose answers are the reference (its ``src``, its
tenant package's ``src`` and its root) first on ``PYTHONPATH``, running this file by its path so
that it may be newer than that build::

    SF_GPU_PROBE=null python <this repository>/tests/fixtures/classic_script.py
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from tests.unit.test_catalog_routes import FakeRegistry
from tests.unit.test_gateway_lifecycle import CountingSupervisor, make_record

from studioforge import __version__, credential_guard, types
from studioforge.api import app as app_module
from studioforge.api import auth, mgmt_routes, openai_routes
from studioforge.api.app import build_state, create_app
from studioforge.build import build_id
from studioforge.config import Config
from studioforge.core import leases, manager
from studioforge.core.broker_runtime import build_broker
from studioforge.credential_guard import CredentialGuard
from studioforge.types import GpuInfo, GpuLease, InstanceInfo, LoadPlan, ModelRecord

ANSWERS = Path(__file__).with_name("classic_answers.json")
GIB = 1024**3
#: Where the script's clock starts. It only moves when a scenario moves it, so every time and
#: duration in an answer is a real, recorded value and none needs to be taken out.
START = 1_800_000_000.0
LOOPBACK = ("127.0.0.1", 50000)
BASE_URL = "http://127.0.0.1:1234"
HOLDER_URL = "http://127.0.0.1:8700/vacate"
HEADERS_KEPT = ("content-type", "retry-after", "deprecation", "link")
#: Everything that is rewritten in an answer, with why. Nothing is removed.
NORMALISED: dict[str, str] = {
    "<lease-N>": "lease ids are random; numbered by first appearance, also inside message texts",
    "<key:NAME>": "API key ids are random; named after the key's made-up name",
    "<data-dir>": "the temporary data directory differs from run to run",
    '"version":"<version>"': "the release number of the build under test",
    '"build":"<build>"': "the commit of the build under test",
}
#: A policy that holds nobody back: each of the script's names may claim any class.
POLICY: dict[str, Any] = {
    "schema": "studioforge.broker.policy/v1",
    "tenants": [
        {"name": "bench", "labels": ["bench-*"], "role": "benchmark", "priority_ceiling": 1},
        {"name": "chat-app", "role": "interactive_chat", "priority_ceiling": 1},
        {"name": "painter", "priority_ceiling": 1},
    ],
}

CHAT = "vendor/chat-8b"
LOADER = "vendor/loader-8b"
FIXED = "vendor/fixed-card-8b"


class Clock:
    """A wall clock that stands still until told otherwise; all else is :mod:`time`."""

    def __init__(self) -> None:
        self.now = START

    def time(self) -> float:
        return self.now

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


class Cards:
    """Four quiet cards: two of 32 GiB, two of 24 GiB."""

    def list_gpus(self) -> list[GpuInfo]:
        return [
            GpuInfo(
                index=index,
                name="card",
                total_bytes=total * GIB,
                free_bytes=(total - 1) * GIB,
                used_bytes=GIB,
                compute_capability=(12, 0) if total == 32 else (8, 6),
            )
            for index, total in enumerate((32, 32, 24, 24))
        ]

    def processes(self) -> list[Any]:
        return []


class Vacate:
    """Stands where the vacate POST is sent from; ``delivered`` says whether it arrives."""

    def __init__(self) -> None:
        self.delivered = True

    async def __call__(
        self, lease: GpuLease, body: dict[str, Any], *, timeout_s: float
    ) -> tuple[bool, str]:
        return self.delivered, "200" if self.delivered else "ConnectError"


class Library(FakeRegistry):
    """The fake registry, with the start-up scan finding nothing new."""

    def scan(self, *, force: bool = False) -> Any:
        found = len(self.all())
        return SimpleNamespace(added=[], removed=[], unchanged=found, errors=[], duration_s=0.0)


def records() -> list[ModelRecord]:
    """The models the fake library holds."""
    made = [make_record(CHAT), make_record(LOADER), make_record(FIXED, device_override=[0])]
    return [r.model_copy(update={"added_at": START, "mtime": START}) for r in made]


def make_app(tmp_path: Path, mode: str = "off", policy: Any = None) -> FastAPI:
    """The server with four fake cards, a fake supervisor and the broker in ``mode``."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    file = None
    if policy is not None:
        file = tmp_path / "policy.json"
        file.write_text(policy if isinstance(policy, str) else json.dumps(policy), "utf-8")
    config = Config(
        data_dir=tmp_path / "data",
        server={"host": "127.0.0.1", "port": 1234},
        models={"dir": tmp_path / "models"},
        gui={"enabled": False},
        watchdog={"enabled": False},
        logging={"level": "ERROR"},
        broker={"mode": mode, "policy_file": file},
    )
    state = build_state(config)
    cards = Cards()
    state.probe = state.planner.probe = cards
    state.registry = state.manager.registry = state.planner.registry = Library(records())
    state.supervisor = state.manager.supervisor = CountingSupervisor()
    state.manager._vacate_sender = Vacate()
    state.broker = build_broker(state)  # as create_app does in the process that owns the data
    built = create_app(config, state=state, start_background=False)
    runtime = built.state.broker
    if runtime is not None:
        runtime._reader._probe = cards
        runtime._reader._models_dir = lambda: None  # how full this machine is changes no answer
        runtime._reader._data_dir = None
        runtime._reader._gpu_processes = lambda: {4: {0: 1}}  # counters work, nobody is there
        runtime.round()
    return built


def start_broker(app: FastAPI, http: TestClient) -> None:
    """As the boot does it, on the server's event loop: only then does it enforce."""
    runtime = app.state.broker
    if runtime is None:
        return
    assert http.portal is not None
    http.portal.call(runtime.start)
    if hasattr(runtime, "held_back"):  # not in the build that was recorded
        assert runtime.mode == app.state.config.broker.mode, runtime.held_back


class Session:
    """One scenario's calls and their normalised answers."""

    def __init__(self, name: str, app: FastAPI, http: TestClient, clock: Clock) -> None:
        self.name, self.app, self.http, self.clock = name, app, http, clock
        self.rows: list[dict[str, Any]] = []
        self._leases: dict[str, str] = {}
        self._keys: dict[str, str] = {}
        self._tokens: dict[str, str] = {}

    # -- arranging ------------------------------------------------------------------------

    def key(self, name: str, scope: str = "inference") -> None:
        """Make an API key through the server's own accounts code."""
        record, token = self.app.state.accounts.create_key(name, scope)
        self._keys[record.id] = f"<key:{name}>"
        self._tokens[name] = token

    def resident(
        self,
        model_id: str,
        devices: list[int],
        *,
        busy: int = 0,
        pinned: bool = False,
        tier: int = 3,
    ) -> None:
        """Put a fake model on cards: idle unless ``busy``, unpinned unless ``pinned``."""
        self.app.state.supervisor.instances[model_id] = InstanceInfo(
            model_id=model_id,
            state="ready",
            ttl_s=0 if pinned else 1800,
            started_at=self.clock.now - 3600.0,
            last_activity_at=self.clock.now - 400.0,
            active_requests=busy,
            priority=tier,
            plan=LoadPlan(
                model_id=model_id,
                devices=list(devices),
                ctx_size=32768,
                ctx_per_slot=32768,
                parallel=1,
                kv_cache_type="f16",
            ),
        )

    def vacate_arrives(self, delivered: bool) -> None:
        self.app.state.manager._vacate_sender.delivered = delivered

    def advance(self, seconds: float) -> None:
        self.clock.now += seconds

    # -- asking ---------------------------------------------------------------------------

    def _clean(self, text: str) -> str:
        for real, name in {**self._leases, **self._keys}.items():
            text = text.replace(real, name)
        data_dir = Path(self.app.state.config.data_dir).parent
        for form in (json.dumps(str(data_dir))[1:-1], str(data_dir), data_dir.as_posix()):
            text = text.replace(form, "<data-dir>")
        text = text.replace(f'"version":"{__version__}"', '"version":"<version>"')
        return text.replace(f'"build":"{build_id()}"', '"build":"<build>"')

    def call(
        self,
        method: str,
        path: str,
        *,
        client: str | None = None,
        key: str | None = None,
        bearer: str | None = None,
        only: Iterable[str] | None = None,
        **kw: Any,
    ) -> Any:
        """Send one request, record the answer, return the parsed body as it really was.

        ``key`` names a key made with :meth:`key`; ``bearer`` is sent as written. ``only``
        records just those members of the body (for the status report, whose other members
        describe the machine).
        """
        headers: dict[str, str] = {}
        if client is not None:
            headers["X-SF-Client"] = client
        if key is not None:
            headers["Authorization"] = f"Bearer {self._tokens[key]}"
        if bearer is not None:
            headers["Authorization"] = f"Bearer {bearer}"
        reply = self.http.request(method, path, headers=headers, **kw)
        self._settle()
        body = reply.json()
        if method == "POST" and path == "/api/leases" and reply.status_code == 200:
            self._leases[body["id"]] = f"<lease-{len(self._leases) + 1}>"
        text = reply.text
        if only is not None:
            part = {name: body[name] for name in only}
            text = json.dumps(part, separators=(",", ":"), ensure_ascii=False)
        sent = {"client": client, "key": key, "bearer": bearer, "json": kw.get("json")}
        if "content" in kw:
            sent["content"] = kw["content"]
        self.rows.append(
            {
                "scenario": self.name,
                "request": self._clean(f"{method} {path}"),
                "sent": {k: v for k, v in sent.items() if v is not None},
                "status": reply.status_code,
                "headers": {k: reply.headers[k] for k in HEADERS_KEPT if k in reply.headers},
                "body": self._clean(text),
            }
        )
        return body

    def _settle(self) -> None:
        """Let a vacate request that was just started finish."""
        for _ in range(1000):
            if not getattr(self.app.state.manager, "_vacate_tasks", None):
                return
            self.http.portal.call(asyncio.sleep, 0.001)

    def lease(
        self,
        devices: Any = None,
        *,
        client: str | None = None,
        key: str | None = None,
        **body: Any,
    ) -> Any:
        """``POST /api/leases``; ``devices`` is left out of the body when ``None``."""
        if devices is not None:
            body = {"devices": devices, **body}
        return self.call("POST", "/api/leases", json=body, client=client, key=key)

    def book(self, **who: Any) -> None:
        """The lease book as ``/api/leases`` and ``/api/status`` show it."""
        self.call("GET", "/api/leases", **who)
        self.call("GET", "/api/status", only=("leases",), **who)

    def chat(self, model: str, *, stream: bool, client: str = "chat-app") -> None:
        body = {"model": model, "messages": [{"role": "user", "content": "hello"}]}
        if stream:
            body["stream"] = True
        self.call("POST", "/v1/chat/completions", json=body, client=client)


# -- scenarios --------------------------------------------------------------------------------


def acquire_named(s: Session) -> None:
    s.call("GET", "/api/leases")
    s.lease([0], holder="bench-one", priority=2, reason="a run", client="bench-one")
    s.book()
    s.lease([3, 2], client="painter")
    s.lease([1], idle_ttl_s=None)
    s.book()


def acquire_auto(s: Session) -> None:
    def take_and_give_back(devices: Any = "auto", **body: Any) -> None:
        made = s.lease(devices, client="painter", **body)
        if "id" in made:
            s.call("DELETE", f"/api/leases/{made['id']}", client="painter")

    take_and_give_back()
    take_and_give_back(None)  # no "devices" at all
    take_and_give_back(count=2)
    take_and_give_back(min_free_gib=25)
    take_and_give_back(prefer=[3])
    take_and_give_back(avoid=[0, 1])
    take_and_give_back(count=2, prefer=[2], avoid=[0])
    take_and_give_back(count=3)
    take_and_give_back(count=9)
    take_and_give_back(count=0)
    take_and_give_back(min_free_gib=100)
    take_and_give_back(min_free_gib=0)
    take_and_give_back(prefer=["x"])
    take_and_give_back("all")
    take_and_give_back([0], count=2)
    take_and_give_back([0], min_free_gib=8)
    s.lease([0, 1, 2], client="bench-one")
    s.lease("auto", client="painter")
    s.lease("auto", client="painter")


def conflict_equal_holder(s: Session) -> None:
    s.lease([0], client="bench-one")
    s.lease([0, 1], client="painter")
    s.lease([0], client="painter", force=True)


def conflict_better_holder(s: Session) -> None:
    s.lease([0], client="chat-app", priority=1)
    s.lease([0], client="painter", priority=3)
    s.lease([0], client="painter", priority=2)


def conflict_worse_holder_without_url(s: Session) -> None:
    s.lease([0], client="bench-one", priority=3)
    s.lease([0], client="chat-app", priority=1)
    s.lease([0], client="chat-app", priority=1, force=True)
    s.book()


def conflict_open_ended_holder(s: Session) -> None:
    s.lease([0], client="bench-one", idle_ttl_s=None)
    s.lease([1], client="bench-two", idle_ttl_s=30)
    s.lease([0], client="painter")
    s.lease([0, 1], client="painter")


def _vacatable(s: Session, devices: list[int], client: str = "painter") -> Any:
    return s.lease(
        devices,
        client=client,
        priority=3,
        vacate_url=HOLDER_URL,
        vacate_token="vt_made_up_token_for_the_script",
    )


def vacating_first_ask_and_reask(s: Session) -> None:
    held = _vacatable(s, [0])["id"]
    s.lease([0], client="chat-app", priority=1)
    s.book()
    s.advance(5)
    s.lease([0], client="chat-app", priority=1)
    s.lease([0], client="bench-one", priority=3)
    s.lease([0], client="bench-one", priority=2)
    s.lease([0], client="chat-app", priority=1, force=True)
    s.call("DELETE", f"/api/leases/{held}", client="painter")
    s.lease([0], client="chat-app", priority=1)
    s.book()


def vacating_timed_out(s: Session) -> None:
    window = float(s.app.state.config.leases.vacate_timeout_s)
    _vacatable(s, [0])
    s.lease([0], client="chat-app", priority=1)
    s.advance(window + 1)
    s.lease([0], client="chat-app", priority=1)
    s.book()
    s.advance(window)
    s.lease([0], client="chat-app", priority=1)
    s.book()


def vacating_undeliverable(s: Session) -> None:
    s.vacate_arrives(False)
    _vacatable(s, [0])
    s.lease([0], client="chat-app", priority=1)
    s.book()
    s.advance(1)
    s.lease([0], client="chat-app", priority=1)


def vacating_one_holder_cannot_be_asked(s: Session) -> None:
    _vacatable(s, [0])
    s.lease([1], client="bench-one")
    s.lease([0, 1], client="chat-app", priority=1)
    s.book()


def vacating_two_holders(s: Session) -> None:
    _vacatable(s, [0])
    _vacatable(s, [1], "bench-one")
    s.lease([0, 1], client="chat-app", priority=1)
    s.book()


def busy_resident(s: Session) -> None:
    s.resident(CHAT, [0], busy=2)
    s.lease([0], client="bench-one")
    s.lease([0], client="bench-one", force=True, priority=1)
    s.lease("auto", client="bench-one", count=2, prefer=[0])
    for index, model in enumerate((LOADER, "vendor/b", "vendor/c"), start=1):
        s.resident(model, [index], busy=1)
    s.lease("auto", client="bench-one")


def pinned_resident(s: Session) -> None:
    s.resident(CHAT, [0], pinned=True)
    s.lease([0], client="bench-one")
    s.lease([0], client="bench-one", force=True)
    s.book()


def better_tier_resident(s: Session) -> None:
    s.resident(CHAT, [1], tier=1)
    s.lease([1], client="bench-one")
    s.lease([1], client="bench-one", priority=2)
    s.lease([1], client="bench-one", force=True)
    s.resident(LOADER, [2], tier=1)
    s.lease([2], client="bench-one", priority=1)


def idle_resident_is_unloaded(s: Session) -> None:
    s.resident(CHAT, [0, 1])
    s.lease([0], client="bench-one")


def named_model_and_release(s: Session) -> None:
    s.resident(CHAT, [0])
    first = s.lease([0], client="bench-one", model_ids=[CHAT])["id"]
    s.book()
    s.call("DELETE", f"/api/leases/{first}", client="bench-one")
    s.resident(LOADER, [1])
    second = s.lease([1], client="bench-one", model_ids=[LOADER])["id"]
    s.call("DELETE", f"/api/leases/{second}?unload=false", client="bench-one")
    s.lease([2], client="bench-one", model_ids=["vendor/unknown"])


def load_in_flight(s: Session) -> None:
    s.app.state.manager._loading.add(LOADER)
    s.app.state.manager._loading_devices[LOADER] = frozenset({1})
    s.lease([1], client="bench-one")
    s.lease([1], client="bench-one", force=True, priority=1)
    s.lease([0], client="bench-one")


def bad_requests(s: Session) -> None:
    s.lease([9])
    s.lease([0, 9])
    s.lease([])
    s.lease("0,1")
    s.lease(["zero"])
    s.lease([0], exclusive=False)
    for ttl in (0, -5, "soon"):
        s.lease([0], idle_ttl_s=ttl)
    for priority in (0, 4, "high"):
        s.lease([0], priority=priority)
    for url in ("ftp://127.0.0.1/vacate", "not a url", "http://127.0.0.1:1234/vacate"):
        s.lease([0], vacate_url=url)
    s.lease([0], vacate_token="vt_made_up_token_for_the_script")
    s.call("POST", "/api/leases", content="{not json")
    s.call("GET", "/api/leases")


def refused_vacate_url_for_a_key(s: Session) -> None:
    s.key("painter")
    s.lease([0], key="painter", vacate_url="http://203.0.113.9/vacate")
    s.lease([0], key="painter", vacate_url=HOLDER_URL)


def renew_and_touch(s: Session) -> None:
    held = s.lease([0], client="bench-one", idle_ttl_s=600)["id"]
    path = f"/api/leases/{held}"
    s.advance(100)
    s.book()
    s.call("PATCH", path, json={"renew_time": "now"}, client="bench-one")
    s.advance(100)
    s.call("PATCH", path, json={"priority": 1}, client="bench-one")
    s.call("PATCH", path, json={"renew_time": "now", "holder": "x"}, client="bench-one")
    s.call("PATCH", path, json={}, client="bench-one")
    s.call("POST", f"{path}/touch", client="bench-one")
    s.book()
    s.call("PATCH", "/api/leases/nosuchlease", json={"renew_time": "now"})
    s.call("POST", "/api/leases/nosuchlease/touch")


def release_twice(s: Session) -> None:
    first = s.lease([0], client="bench-one")["id"]
    second = s.lease([1], client="bench-one")["id"]
    s.book()
    for path in (f"/api/leases/{first}", f"/api/leases/{second}?unload=false"):
        s.call("DELETE", path, client="bench-one")
        s.call("DELETE", path, client="bench-one")
    s.book()


def _act_on(s: Session, held: str, **who: Any) -> None:
    path = f"/api/leases/{held}"
    s.call("PATCH", path, json={"renew_time": "now"}, **who)
    s.call("POST", f"{path}/touch", **who)
    s.call("DELETE", path, **who)


def ownership_another_key(s: Session) -> None:
    s.key("bench")
    s.key("painter")
    s.key("chat-app", "read")
    held = s.lease([0], key="bench", client="bench-one")["id"]
    s.lease([1], key="chat-app")
    _act_on(s, held, key="painter", client="painter")
    _act_on(s, held, key="painter")
    _act_on(s, held, key="painter", client="bench-one")
    _act_on(s, held, key="chat-app")
    s.book(key="painter")
    _act_on(s, held, key="bench", client="bench-one")


def ownership_another_label_same_key(s: Session) -> None:
    s.key("bench")
    held = s.lease([0], key="bench", client="bench-one")["id"]
    s.lease([1], key="bench", client="chat-app")
    _act_on(s, held, key="bench", client="chat-app")
    for label in ("stranger", "bench-two", None):
        made = s.lease([2], key="bench", client="bench-one")["id"]
        _act_on(s, made, key="bench", client=label)
        s.call("DELETE", f"/api/leases/{made}", key="bench", client="bench-one")
    s.book(key="bench")


def health_and_status(s: Session) -> None:
    for _ in range(2):
        s.call("GET", "/health")
        s.call("GET", "/api/health")
        s.call("GET", "/api/status", only=("leases",))
        s.lease([0], client="bench-one")


def priority_hold_plain(s: Session) -> None:
    s.app.state.manager._priority_holds[LOADER] = 1
    s.chat(CHAT, stream=False)
    s.call("GET", "/health")


def priority_hold_stream(s: Session) -> None:
    s.app.state.manager._priority_holds[LOADER] = 1
    s.chat(CHAT, stream=True)
    s.resident(CHAT, [0])
    s.chat(CHAT, stream=True)


def gpu_leased_plain(s: Session) -> None:
    s.lease([0, 1, 2, 3], client="bench-one", reason="a run")
    s.chat(CHAT, stream=False)


def gpu_leased_stream(s: Session) -> None:
    s.lease([0, 1, 2, 3], client="bench-one", idle_ttl_s=None)
    s.chat(CHAT, stream=True)


def gpu_leased_saved_card_plain(s: Session) -> None:
    s.lease([0], client="bench-one")
    s.chat(FIXED, stream=False)


def gpu_leased_saved_card_stream(s: Session) -> None:
    s.lease([0], client="bench-one", idle_ttl_s=90)
    s.chat(FIXED, stream=True)


def no_key_and_wrong_key(s: Session) -> None:
    s.key("bench")
    wrong = "sf-i-not-a-key-that-was-ever-made"
    for bearer in (None, wrong, "made-up"):
        for method, path, body in (
            ("GET", "/api/leases", None),
            ("POST", "/api/leases", {"devices": [0]}),
            ("GET", "/v1/models", None),
        ):
            s.call(method, path, json=body, bearer=bearer)
            s.advance(1000)  # past the lockout's memory: each answer is a first attempt's
    s.call("GET", "/api/leases", key="bench")


def wrong_key_lockout(s: Session) -> None:
    s.key("bench")
    for _ in range(5):
        s.call("GET", "/api/leases", bearer="made-up")
    s.call("GET", "/v1/models", bearer="made-up")
    s.call("GET", "/api/leases", key="bench")


SCENARIOS: dict[str, Callable[[Session], None]] = {
    f.__name__: f
    for f in (
        acquire_named,
        acquire_auto,
        conflict_equal_holder,
        conflict_better_holder,
        conflict_worse_holder_without_url,
        conflict_open_ended_holder,
        vacating_first_ask_and_reask,
        vacating_timed_out,
        vacating_undeliverable,
        vacating_one_holder_cannot_be_asked,
        vacating_two_holders,
        busy_resident,
        pinned_resident,
        better_tier_resident,
        idle_resident_is_unloaded,
        named_model_and_release,
        load_in_flight,
        bad_requests,
        refused_vacate_url_for_a_key,
        renew_and_touch,
        release_twice,
        ownership_another_key,
        ownership_another_label_same_key,
        health_and_status,
        priority_hold_plain,
        priority_hold_stream,
        gpu_leased_plain,
        gpu_leased_stream,
        gpu_leased_saved_card_plain,
        gpu_leased_saved_card_stream,
        no_key_and_wrong_key,
        wrong_key_lockout,
    )
}


def record(
    app_factory: Callable[[str], FastAPI], names: Iterable[str] | None = None
) -> list[dict[str, Any]]:
    """Run the scenarios (all, or ``names``) and return their normalised answers in order.

    ``app_factory`` is called once per scenario, with its name, and must return a new app made
    by :func:`make_app`. The clock and the lockout memory are replaced while it runs.
    """
    rows: list[dict[str, Any]] = []
    for name in SCENARIOS if names is None else names:
        clock = Clock()
        with pytest.MonkeyPatch.context() as patch:
            for module in (app_module, mgmt_routes, openai_routes, leases, manager, types):
                patch.setattr(module, "time", clock)
            # The lockout for wrong keys counts on the monotonic clock; hold that still too.
            guard_clock = SimpleNamespace(time=clock.time, monotonic=clock.time)
            patch.setattr(credential_guard, "time", guard_clock)
            patch.setattr(auth, "GUARD", CredentialGuard())
            app = app_factory(name)
            with TestClient(app, client=LOOPBACK, base_url=BASE_URL) as http:
                start_broker(app, http)
                session = Session(name, app, http, clock)
                try:
                    SCENARIOS[name](session)
                finally:
                    # Shutting down waits for busy models on a clock that stands still.
                    app.state.supervisor.instances.clear()
        rows.extend(session.rows)
    return rows


def dumps(rows: list[dict[str, Any]]) -> str:
    """The recording as it is kept on disk."""
    return json.dumps(rows, indent=1, ensure_ascii=False) + "\n"


def main() -> None:
    """Record with the broker off, twice; write :data:`ANSWERS` if both runs agree."""
    runs: list[str] = []
    for _ in range(2):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            runs.append(dumps(record(lambda name, at=Path(tmp): make_app(at / name))))
    if runs[0] != runs[1]:
        raise SystemExit("two recordings differ: something that changes per run is not handled")
    ANSWERS.write_text(runs[0], "utf-8", newline="\n")
    print(f"{ANSWERS}: {len(json.loads(runs[0]))} answers from {Path(app_module.__file__).parent}")


if __name__ == "__main__":
    main()
