# SPDX-License-Identifier: MIT-0
"""The real server in ``enforce`` mode passes the same black-box suite as the fake and the core.

The whole app on the pretend machine of :mod:`tests.fixtures.enforce_rig`, served by uvicorn on a
loopback port, with the broker's own thread running and the server's time going faster than the
real one. Pretended besides the machine: the engine that answers a completion.

A check in :data:`KNOWN` asks for something that the answers of old clients do not have, and those
stay byte for byte what they were. It is an expected failure only while it fails in that way; once
it passes, the test says to drop the entry.
"""

from __future__ import annotations

import asyncio
import json
import socket
import sys
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
import referencing
import uvicorn
from jsonschema import Draft202012Validator
from referencing.jsonschema import DRAFT202012

from studioforge.core import (
    broker_gate,
    broker_hands,
    broker_reading,
    broker_runtime,
    leases,
    manager,
)
from tests.fixtures.enforce_rig import Machine, RunningTime, machine, policy

ROOT = Path(__file__).resolve().parents[3]
SDK_SRC = ROOT / "packages" / "studioforge-tenant" / "src"
if str(SDK_SRC) not in sys.path:
    sys.path.insert(0, str(SDK_SRC))

from studioforge_tenant.testing.conformance import (  # noqa: E402
    CHECKS,
    Report,
    Target,
    run_conformance,
)

SCHEMA_DIR = ROOT / "docs" / "contracts" / "broker" / "schemas"
BASE = "/api/broker/v1"
SPEED = 20.0
MODEL = "m/small"
#: How often the pretend server's lease sweeper runs, in real seconds.
SWEEP_S = 0.1
#: The model the suite names itself, in ``privacy.old_callers``.
SUITE_MODEL = "example/one"

#: check id -> (what its failure shows, why)
KNOWN: dict[str, tuple[str, str]] = {
    "compat.vt1_client": (
        "expected 400 invalid_request_error",
        "PATCH /api/leases/{id} without renew_time answers 400 with error.code null "
        "(TENANTS.md: invalid_request_error)",
    ),
    "compat.kind_by_role": (
        "kind is other",
        "the vt.1 field kind is not set from the role of the tenant: GET /api/leases and a vt.1 "
        "acquire say other for a benchmark tenant",
    ),
    "time.server_time": (
        "the lease list has no server_time",
        "GET /api/leases is byte for byte what it was; server_time is there for vt.2 callers only",
    ),
}


def _engine(request: httpx.Request) -> httpx.Response:
    """In place of a model's child: every completion is one word."""
    asked = json.loads(request.content or b"{}")
    message = {"role": "assistant", "content": "pong"}
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "model": asked.get("model"),
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


@dataclass
class Served:
    url: str = ""
    keys: dict[str, str] = field(default_factory=dict)
    #: Exceptions that reached the server's outermost layer: a 500 of its own.
    failures: list[str] = field(default_factory=list)
    machine: Machine | None = None
    ready: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    crashed: BaseException | None = None


async def _serve(made: Served, folder: Path, clock: RunningTime, rig_patch: Any) -> None:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    rig = Machine(folder, policy(), "enforce", clock, port=port, more_models=(SUITE_MODEL,))
    rig_patch.setattr(broker_reading, "commit_charge", rig.commit_charge)
    rig.build()
    made.machine = rig

    async def watched(scope: Any, receive: Any, send: Any) -> None:
        try:
            await rig.app(scope, receive, send)
        except Exception as exc:
            made.failures.append(f"{scope.get('method')} {scope.get('path')}: {exc!r}")
            raise

    server = uvicorn.Server(uvicorn.Config(watched, log_level="critical", lifespan="on"))
    serving = asyncio.create_task(server.serve(sockets=[listener]))
    while not server.started:
        assert not serving.done(), "the server did not start"
        await asyncio.sleep(0.01)
    await rig.app.state.boot_task
    engine = httpx.AsyncClient(transport=httpx.MockTransport(_engine))
    rig.app.state.client, real = engine, rig.app.state.client
    await real.aclose()
    # The broker's rounds and its pause between them are in the server's time.
    rig.runtime._pause_s = lambda: max(0.05, rig.runtime.policy.limits.tick_s / clock.speed)  # type: ignore[method-assign]
    rig.runtime.start()

    async def sweep() -> None:
        """What the manager's sweeper does for leases; the rest of it has no machine here."""
        while True:
            await asyncio.sleep(SWEEP_S)
            await rig.manager._sweep_step("expire_leases", rig.manager._expire_leases)

    sweeper = asyncio.create_task(sweep())
    scopes = {"admin": "admin", "admin-2": "admin", "a": "inference", "b": "inference"}
    for name, scope in scopes.items():
        made.keys[name] = rig.app.state.accounts.create_key(f"k-{name}", scope)[1]
    made.url = f"http://127.0.0.1:{port}"
    made.ready.set()
    try:
        await asyncio.to_thread(made.done.wait)
    finally:
        sweeper.cancel()
        await rig.http.aclose()
        server.should_exit = True  # the app's own shutdown stops the broker and the models
        await serving
        await engine.aclose()
        rig.app.state.db.close()


@pytest.fixture(scope="module")
def outcome(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Report, Served, dict]]:
    made = Served()
    clock = RunningTime(SPEED)
    folder = tmp_path_factory.mktemp("server")
    with pytest.MonkeyPatch.context() as patch:
        for module in (leases, manager, broker_gate, broker_hands):
            patch.setattr(module, "time", clock.module())
        # The least pause between two rounds is a time of the server, too.
        patch.setattr(broker_runtime, "MIN_PAUSE_S", broker_runtime.MIN_PAUSE_S / SPEED)

        def run() -> None:
            try:
                asyncio.run(_serve(made, folder, clock, patch))
            except BaseException as exc:  # told to the test that waits for it
                made.crashed = exc
            finally:
                made.ready.set()

        thread = threading.Thread(target=run, name="server", daemon=True)
        thread.start()
        try:
            assert made.ready.wait(60), "the server did not come up"
            if made.crashed is not None:
                raise made.crashed
            target = Target(
                url=made.url,
                admin_key=made.keys["admin"],
                key_a=made.keys["a"],
                key_b=made.keys["b"],
                admin_key_2=made.keys["admin-2"],
                schema_dir=SCHEMA_DIR,
                speed=SPEED,
                model_id=MODEL,
            )
            report = run_conformance(target, allow_policy_reset=True)
            yield report, made, _why_documents(made)
        finally:
            made.done.set()
            thread.join(60)


def _why_documents(made: Served) -> dict:
    """What the server says about the run it has just had."""
    documents = {}
    with httpx.Client(base_url=made.url, trust_env=False, timeout=30.0) as http:
        for name, path, key in (
            ("decisions", f"{BASE}/decisions?limit=1000", "admin"),
            ("decisions of a key", f"{BASE}/decisions?limit=1000", "a"),
            ("rehearsal", f"{BASE}/rehearsal", "admin"),
        ):
            reply = http.get(path, headers={"Authorization": f"Bearer {made.keys[key]}"})
            documents[name] = (reply.status_code, reply.json())
    return documents


@pytest.mark.parametrize("check_id", list(CHECKS))
def test_the_server_conforms(outcome: tuple[Report, Served, dict], check_id: str) -> None:
    result = next(r for r in outcome[0].results if r.id == check_id)
    if check_id in KNOWN:
        shows, why = KNOWN[check_id]
        if result.status == "fail" and shows in result.reason:
            pytest.xfail(why)
        assert result.status == "fail", "it passes now: drop it from KNOWN"
    assert result.status == "pass", result.reason


def test_the_suite_ran_to_its_end(outcome: tuple[Report, Served, dict]) -> None:
    assert outcome[0].errors == []


def _invalid(document: Any, name: str) -> list[str]:
    base = "https://contract.invalid/schemas/"
    registry = referencing.Registry().with_resources(
        (
            base + path.name,
            referencing.Resource.from_contents(
                json.loads(path.read_text("utf-8")), default_specification=DRAFT202012
            ),
        )
        for path in SCHEMA_DIR.glob("*.schema.json")
    )
    validator = Draft202012Validator({"$ref": f"{base}{name}.schema.json"}, registry=registry)
    return [f"{e.json_path}: {e.message}" for e in validator.iter_errors(document)]


@pytest.mark.parametrize(
    ("name", "schema"),
    [
        ("decisions", "decisions"),
        ("decisions of a key", "decisions"),
        ("rehearsal", "rehearsal"),
    ],
)
def test_what_the_server_says_about_the_run_validates(
    outcome: tuple[Report, Served, dict], name: str, schema: str
) -> None:
    status, document = outcome[2][name]
    assert status == 200, document
    assert _invalid(document, schema) == []


def test_the_server_had_no_errors_of_its_own(outcome: tuple[Report, Served, dict]) -> None:
    assert outcome[1].failures == []


def test_the_broker_was_still_deciding_at_the_end(outcome: tuple[Report, Served, dict]) -> None:
    assert outcome[1].machine is not None
    runtime = outcome[1].machine.runtime
    assert (runtime.stopped_because, runtime.held_back) == (None, None)


# -- a vt.1 call and the next, with no round of the broker between ---------------------------
# Time stands still here and nothing runs by itself, so the order is certain.


async def test_a_ticket_right_after_a_vt1_grant_hears_that_the_card_is_held(
    tmp_path: Path,
) -> None:
    async with machine(tmp_path) as rig:
        await rig.hold("painter", [0])
        reply = await rig.ask("video", [0], prefer=True)
        codes = [b["code"] for b in reply.json()["metadata"]["blocked_by"]]
        await rig.settle()
        # Today: the broker grants the card itself, the lease book refuses it (grant_failed).
        assert codes == ["held"], codes


async def test_a_card_given_back_by_a_vt1_caller_is_free_at_once(tmp_path: Path) -> None:
    async with machine(tmp_path, document=policy(reacquire_hold_s=0)) as rig:
        held = await rig.hold("painter", [0])
        await rig.settle()
        await rig.release("painter", held)
        reply = await rig.ask("video", [0], prefer=True)
        assert reply.status_code == 200, reply.json()["metadata"]["blocked_by"]


async def test_a_short_vt1_lease_still_keeps_its_card_for_its_holder(tmp_path: Path) -> None:
    async with machine(tmp_path) as rig:
        await rig.release("painter", await rig.hold("painter", [0]))
        await rig.settle()
        reply = await rig.ask("video", [0], prefer=True)
        assert reply.status_code == 202, "reacquire_hold_s: the card is the painter's for a while"


async def test_a_new_vt1_lease_is_filtered_for_vt2_callers_at_once(tmp_path: Path) -> None:
    async with machine(tmp_path) as rig:
        await rig.hold("painter", [0], reason="a private note")
        headers = {**rig.key("video"), "X-SF-Protocol": "vt.2"}
        (row,) = (await rig.http.get("/api/leases", headers=headers)).json()["leases"]
        assert row.get("filtered") is True and "reason" not in row, row
