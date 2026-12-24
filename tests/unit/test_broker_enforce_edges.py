# SPDX-License-Identifier: MIT-0
"""The edges of the enforcing broker, one test per promise of the documents (D112).

Saving first, webhooks, keys, the hands, privacy, and the gate. No GPU, no engine, no port:
the machine is ``tests/fixtures/enforce_rig.py``.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import sqlite3
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import httpx._transports.default as httpx_default
import pytest

from studioforge.broker.core import CardNote, CutHolder, Keep, Outlook
from studioforge.broker.events import signature_headers
from studioforge.broker.model import Caller
from studioforge.broker.policy import PolicyBook
from studioforge.core import broker_callbacks, broker_gate, broker_hands
from studioforge.core.broker_gate import CURRENT_CALL, STALE_S, BrokerGate, CallNote
from studioforge.core.broker_runtime import DB_FILE
from studioforge.db import _Connection
from tests.fixtures.enforce_rig import BASE, Machine, Time, machine, policy
from tests.unit.test_gateway_lifecycle import make_record

VACATE = {"vacate_url": "http://127.0.0.1:9/vacate"}
OPTED_IN = {"client_capabilities": ["preempt_notice"]}
HOOK_HOST = "hooks.example.test"
SECRET = "whsec_" + base64.b64encode(b"zq-callback-secret-of-32-bytes!!").decode()
HOOK = {"url": f"http://{HOOK_HOST}/zq-hook-path?k=zq-hook-query", "secret": SECRET}
PLANTED = ("m/zq-model-classic", "m/zq-model-new", "m/zq-model-loaded", "m/zq-model-ticket")


@pytest.fixture(autouse=True)
def _one_ssl_context(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each pretend server would read the machine's certificates again; nothing here uses them."""
    monkeypatch.setattr(httpx_default, "create_ssl_context", _ssl_context)


@lru_cache(maxsize=1)
def _made_ssl_context() -> Any:
    return httpx.create_ssl_context()


def _ssl_context(*_: Any, **__: Any) -> Any:
    return _made_ssl_context()


def document() -> dict[str, Any]:
    """The rig's policy, with one tenant that may be called back."""
    found = policy()
    next(t for t in found["tenants"] if t["name"] == "video")["callback_hosts"] = [HOOK_HOST]
    return found


@pytest.fixture
async def rig(tmp_path: Path) -> AsyncIterator[Machine]:
    async with machine(tmp_path, document=document()) as made:
        yield made


def admin(rig: Machine) -> dict[str, str]:
    return rig.key("admin", "admin")


def error_of(reply: httpx.Response) -> tuple[int, str]:
    """Status and code, from a problem document or from today's envelope."""
    body = reply.json()
    return reply.status_code, str(body.get("code") or body["error"]["code"])


def waiting(rig: Machine) -> list[Any]:
    return [r for r in rig.runtime.service.broker.requests.values() if r.waiting]


async def later(rig: Machine) -> None:
    """What key management left for the broker to do on a thread of its own is done."""
    for _ in range(500):
        if not [t for t in threading.enumerate() if t.name == "broker-later"]:
            break
        await asyncio.sleep(0.005)
    await rig.settle(2)


# -- saving first ------------------------------------------------------------------------------


def break_database(rig: Machine, how: str) -> Callable[[], None]:
    """The broker's database stops taking writes. Returns what mends it."""
    db = rig.runtime._db
    if how == "read_only":
        db.execute("PRAGMA query_only=ON")
        return lambda: db.execute("PRAGMA query_only=OFF") and None
    db.close()

    def reopen() -> None:
        fresh = sqlite3.connect(
            rig.folder / "data" / DB_FILE, check_same_thread=False, factory=_Connection
        )
        rig.runtime._db = rig.runtime._store._db = fresh

    return reopen


async def overrides_of(rig: Machine) -> list[tuple[Any, ...]]:
    rows = (await rig.state())["overrides"]
    return [(o["id"], o["devices"], o["until"], o["preempt"]) for o in rows]


async def reserve(rig: Machine, card: int) -> httpx.Response:
    body = {"kind": "reserve_devices", "devices": [card], "tenant": "owner", "for_s": 600}
    return await rig.http.post(f"{BASE}/overrides", json=body, headers=admin(rig))


@pytest.mark.parametrize("how", ["read_only", "closed"])
async def test_an_override_that_cannot_be_saved_is_refused_and_nothing_changes(
    rig: Machine, how: str
) -> None:
    made = (await reserve(rig, 3)).json()["id"]
    before = await overrides_of(rig)
    mend = break_database(rig, how)
    url = f"{BASE}/overrides/{made}"
    change = {"for_s": 3000, "devices": [0]}
    for reply in (
        await reserve(rig, 2),
        await rig.http.patch(url, json=change, headers=admin(rig)),
        await rig.http.delete(url, headers=admin(rig)),
    ):
        assert error_of(reply) == (503, "broker_not_ready"), reply.text
        assert int(reply.headers["retry-after"]) > 0
    assert await overrides_of(rig) == before
    assert (await rig.ask("painter", [2])).status_code == 200, "the refused one keeps no card"
    mend()
    second = await reserve(rig, 1)
    assert second.status_code == 201, second.text
    assert (await rig.http.patch(url, json=change, headers=admin(rig))).status_code == 200
    assert (await rig.http.delete(url, headers=admin(rig))).status_code == 200
    assert [o[1] for o in await overrides_of(rig)] == [[1]]


async def test_an_override_cleared_right_after_a_failed_save_stays_cleared(rig: Machine) -> None:
    made = (await reserve(rig, 3)).json()["id"]
    url = f"{BASE}/overrides/{made}"
    mend = break_database(rig, "read_only")
    assert (await rig.http.delete(url, headers=admin(rig))).status_code == 503
    mend()
    assert (await rig.http.delete(url, headers=admin(rig))).status_code == 200
    await rig.settle()
    await rig.restart()
    assert await overrides_of(rig) == [], "a cleared reservation is back after a restart"


@pytest.mark.parametrize("how", ["read_only", "closed"])
async def test_a_queue_request_that_cannot_be_saved_leaves_no_ticket(
    rig: Machine, how: str
) -> None:
    held = await rig.hold("painter", [0])
    mend = break_database(rig, how)
    reply = await rig.ask("video", [0], prefer=True)
    assert error_of(reply) == (503, "queue_unavailable"), reply.text
    assert int(reply.headers["retry-after"]) > 0
    assert waiting(rig) == [] and (await rig.state())["requests"] == []
    assert [x.id for x in rig.book.all()] == [held]
    mend()
    ticket = await rig.ticket("video", [0])
    await rig.restart()
    assert (await rig.see("video", ticket))["metadata"]["phase"] == "queued"
    assert [r.id for r in waiting(rig)] == [ticket]


async def test_a_queue_request_that_cannot_be_saved_never_touches_a_standing_lease(
    rig: Machine,
) -> None:
    held = await rig.hold("translator", [0], model_ids=["m/agent"], **VACATE)
    rig.supervisor.put("m/agent", [0])
    await rig.settle()
    break_database(rig, "read_only")
    reply = await rig.ask("video", [0], priority=1, prefer=True)
    assert error_of(reply) == (503, "queue_unavailable"), reply.text
    await rig.quiet()
    assert rig.vacates == [], "the holder was told to leave for a request that was refused"
    lease = rig.book.get(held)
    assert lease is not None and lease.vacate_deadline is None


async def test_presence_is_answered_while_nothing_can_be_saved(rig: Machine) -> None:
    for how in ("read_only", "closed"):
        mend = break_database(rig, how)
        reply = await rig.http.put(
            f"{BASE}/presence", json={"present": True}, headers=rig.key("chat")
        )
        assert reply.status_code == 200, reply.text
        mend()


# -- webhooks ----------------------------------------------------------------------------------


class Receiver:
    """The other end of a callback. ``answer(n)``: a status, or an exception, for the n-th call."""

    def __init__(self, answer: Callable[[int], Any] = lambda _n: 200) -> None:
        self.answer = answer
        self.got: list[httpx.Request] = []

    async def handle(self, request: httpx.Request) -> httpx.Response:
        self.got.append(request)
        found = self.answer(len(self.got))
        if isinstance(found, Exception):
            raise found
        if isinstance(found, asyncio.Event):
            await found.wait()
            found = 200
        return httpx.Response(found)

    def attach(self, rig: Machine) -> Receiver:
        assert rig.runtime._callbacks is not None
        transport = httpx.MockTransport(self.handle)
        rig.runtime._callbacks._new_client = lambda: httpx.AsyncClient(transport=transport)
        return self

    def news(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.got]


async def delivered(rig: Machine) -> None:
    assert rig.runtime._callbacks is not None
    for _ in range(1000):
        await asyncio.sleep(0.002)
        if not rig.runtime._callbacks._tasks:
            return
    raise AssertionError("a delivery does not end")


async def called_back_ticket(rig: Machine) -> tuple[str, str]:
    """``video`` waits for card 0, with a callback. Returns ``(lease in its way, ticket)``."""
    held = await rig.hold("painter", [0])
    return held, await rig.ticket("video", [0], callback=HOOK)


async def test_a_callback_gets_signed_news_of_its_ticket_and_of_its_lease(rig: Machine) -> None:
    receiver = Receiver().attach(rig)
    held, ticket = await called_back_ticket(rig)
    await delivered(rig)
    assert f"requests/{ticket}" in {n["subject"] for n in receiver.news()}
    await rig.release("painter", held)
    await rig.pass_(70)
    await delivered(rig)
    lease = (await rig.see("video", ticket))["response"]["lease"]["id"]
    assert f"leases/{lease}" in {n["subject"] for n in receiver.news()}
    for sent, news in zip(receiver.got, receiver.news(), strict=True):
        assert str(sent.url) == HOOK["url"] and sent.method == "POST"
        message, stamp = sent.headers["webhook-id"], int(sent.headers["webhook-timestamp"])
        assert message == news["id"] and abs(time.time() - stamp) < 60
        key = base64.b64decode(SECRET.removeprefix("whsec_"))
        signed = f"{message}.{stamp}.".encode() + sent.content
        digest = base64.b64encode(hmac.new(key, signed, hashlib.sha256).digest()).decode()
        assert sent.headers["webhook-signature"] == f"v1,{digest}"
        assert signature_headers(SECRET, message, stamp, sent.content) == {
            name: sent.headers[name]
            for name in ("webhook-id", "webhook-timestamp", "webhook-signature")
        }


async def test_a_failed_delivery_is_tried_again_and_then_given_up_quietly(
    rig: Machine, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert len(broker_callbacks.RETRY_S) == 3, "four tries"
    monkeypatch.setattr(broker_callbacks, "RETRY_S", (0.0, 0.0, 0.0))
    unheard: list[Any] = []
    asyncio.get_running_loop().set_exception_handler(lambda _loop, what: unheard.append(what))
    down = httpx.ConnectError("refused")
    answers: list[Any] = [down, 500]
    receiver = Receiver(lambda _n: answers.pop(0) if answers else 200).attach(rig)
    _, ticket = await called_back_ticket(rig)
    await delivered(rig)
    ids = [r.headers["webhook-id"] for r in receiver.got]
    assert len(ids) >= 3 and len(ids) == len(set(ids)) + 2, "tried until it was taken"

    receiver.answer, receiver.got = lambda _n: 503, []
    reply = await rig.http.patch(
        f"{BASE}/requests/{ticket}", json={"priority": 3}, headers=rig.key("video")
    )
    assert reply.status_code == 200, reply.text
    await delivered(rig)
    ids = [r.headers["webhook-id"] for r in receiver.got]
    assert ids and all(ids.count(i) == 4 for i in ids), ids
    assert unheard == [] and (await rig.see("video", ticket))["metadata"]["phase"] == "queued"


async def test_a_410_ends_the_news_of_that_ticket(rig: Machine) -> None:
    receiver = Receiver(lambda _n: 410).attach(rig)
    _, ticket = await called_back_ticket(rig)
    await delivered(rig)
    ids = [r.headers["webhook-id"] for r in receiver.got]
    assert ids and len(ids) == len(set(ids)), "not tried again"
    await rig.http.delete(f"{BASE}/requests/{ticket}", headers=rig.key("video"))
    await delivered(rig)
    assert len(receiver.got) == len(ids), [n["type"] for n in receiver.news()]


async def test_a_410_ends_the_callback_also_for_the_lease_the_ticket_becomes(
    rig: Machine,
) -> None:
    receiver = Receiver(lambda _n: 410).attach(rig)
    held, ticket = await called_back_ticket(rig)
    await delivered(rig)
    sent = len(receiver.got)
    await rig.release("painter", held)
    await rig.pass_(70)
    await delivered(rig)
    assert (await rig.see("video", ticket))["metadata"]["phase"] == "granted"
    assert len(receiver.got) == sent, [n["type"] for n in receiver.news()[sent:]]


async def test_a_callback_to_a_host_off_the_tenants_list_is_refused(rig: Machine) -> None:
    receiver = Receiver().attach(rig)
    await rig.hold("painter", [0])
    for who, url in (
        ("video", "http://evil.example.test/x"),
        ("video", f"http://{HOOK_HOST}@evil.example.test/x"),
        ("video", f"http://{HOOK_HOST}.evil.example.test/x"),
        ("translator", HOOK["url"]),  # a tenant's list is empty at first
    ):
        reply = await rig.ask(who, [0], prefer=True, callback={**HOOK, "url": url})
        assert error_of(reply) == (400, "callback_refused"), (url, reply.text)
    await rig.quiet()
    assert waiting(rig) == [] and receiver.got == []


class Heard:
    """Everything the server writes to a log, however its loggers are set up."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def __getattr__(self, _level: str) -> Callable[..., None]:
        return lambda *a, **kw: self.lines.append(repr((a, kw)))


@contextmanager
def listening(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    heard = Heard()
    for name, module in list(sys.modules.items()):
        if name.startswith("studioforge.") and hasattr(getattr(module, "log", None), "info"):
            monkeypatch.setattr(module, "log", heard)

    class Lines(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            heard.lines.append(self.format(record))

    root, handler = logging.getLogger(), Lines()
    level = root.level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    try:
        yield heard.lines
    finally:
        root.removeHandler(handler)
        root.setLevel(level)


async def test_the_callback_secret_and_address_appear_nowhere(
    rig: Machine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(broker_callbacks, "RETRY_S", (0.0, 0.0, 0.0))
    said: list[str] = []
    with listening(monkeypatch) as logged:
        Receiver(lambda n: httpx.ConnectError(HOOK["url"]) if n % 2 else 500).attach(rig)
        held = await rig.hold("painter", [0])
        first = await rig.ask("video", [0], prefer=True, callback=HOOK, **OPTED_IN)
        ticket = first.json()["name"].removeprefix("requests/")
        bad = {**HOOK, "secret": "whsec_zq-short"}
        replies = [
            first,
            await rig.ask("video", [0], prefer=True, callback=bad),
            await rig.ask("translator", [0], prefer=True, callback=HOOK),
        ]
        await rig.release("painter", held)
        await rig.pass_(70)
        await delivered(rig)
        lease = (await rig.see("video", ticket))["response"]["lease"]["id"]
        urls = [f"{BASE}/{x}" for x in ("state", "decisions", "audit", "requests")]
        urls += [f"{BASE}/requests/{ticket}", f"/api/leases/{lease}", "/api/leases"]
        replies += [await rig.http.get(url, headers=admin(rig)) for url in urls]
        replies.append(await rig.renew("video", lease))
        said += [r.text + str(dict(r.headers)) for r in replies]
        said += [json.dumps(e) for _, _, e in rig.runtime.service.events.after(0)[0]]
    assert any("not delivered" in line for line in logged), "the log was listened to"
    needles = (SECRET.removeprefix("whsec_"), "zq-short", "zq-hook-path", "zq-hook-query")
    for needle in needles:
        assert not [x for x in said if needle in x], needle
        assert not [x for x in logged if needle in x], needle


async def test_a_hanging_receiver_delays_no_lease_call(rig: Machine) -> None:
    release = asyncio.Event()
    receiver = Receiver(lambda _n: release).attach(rig)
    began = time.perf_counter()
    held, ticket = await called_back_ticket(rig)
    other = await rig.hold("translator", [1])
    assert (await rig.renew("painter", held)).status_code == 200
    await rig.release("painter", held)
    await rig.pass_(70)
    lease = (await rig.see("video", ticket))["response"]["lease"]["id"]
    assert (await rig.renew("video", lease)).status_code == 200
    assert (await rig.release("video", lease)).status_code == 200
    assert (await rig.release("translator", other)).status_code == 200
    assert time.perf_counter() - began < 4.0
    assert receiver.got and rig.runtime._callbacks and rig.runtime._callbacks._tasks
    release.set()


# -- keys --------------------------------------------------------------------------------------


def key_id(rig: Machine, name: str) -> str:
    (found,) = [k for k in rig.app.state.accounts.list_keys() if k.name == name and not k.revoked]
    return str(found.id)


async def revoke(rig: Machine, ident: str) -> None:
    reply = await rig.http.delete(f"/api/keys/{ident}", headers=admin(rig))
    assert reply.status_code == 200, reply.text


async def test_revoking_a_key_ends_its_tickets_and_stand_ins_and_leaves_its_lease(
    rig: Machine,
) -> None:
    classic = await rig.hold("video", [1])
    new_style = await rig.hold("video", [2], **OPTED_IN, job_id="a")
    rig.supervisor.put("m/bench", [0], priority=3)
    rig.supervisor.mark_request_start("m/bench", client="painter")
    await rig.settle()
    assert (await rig.ask("video", [0], priority=1)).status_code == 503
    await rig.quiet()
    await rig.ticket("video", [0], priority=1, job_id="b")
    theirs = await rig.ticket("translator", [0])
    mine = [r for r in waiting(rig) if r.tenant == "video"]
    assert sorted(r.stand_in is not None for r in mine) == [False, True]
    assert rig.runtime.gate.outlook().draining

    await revoke(rig, key_id(rig, "video"))
    await later(rig)
    assert [(r.phase, r.error) for r in mine] == [("failed", "key_revoked")] * 2
    assert [r.id for r in waiting(rig)] == [theirs]
    assert rig.runtime.gate.outlook().draining == {}, "nothing is moved for a key that is gone"
    for lease in (classic, new_style):
        assert rig.book.get(lease) is not None
        assert rig.runtime.service.broker.leases[lease].standing


async def lease_and_ticket(rig: Machine) -> tuple[str, str, str]:
    """``painter`` holds card 0 and waits for card 1. Returns ``(lease, ticket, in its way)``."""
    held = await rig.hold("painter", [0], **OPTED_IN, job_id="a")
    other = await rig.hold("translator", [1])
    return held, await rig.ticket("painter", [1], job_id="b"), other


async def goes_on(rig: Machine, held: str, ticket: str, other: str) -> None:
    renewed = await rig.renew("painter", held)
    assert renewed.status_code == 200, renewed.text
    seen = await rig.see("painter", ticket)
    assert seen["metadata"]["mine"] is True and seen["metadata"]["job_id"] == "b", seen
    await rig.release("translator", other)
    await rig.pass_(70)
    granted = (await rig.see("painter", ticket))["response"]["lease"]["id"]
    assert (await rig.renew("painter", granted)).status_code == 200
    assert (await rig.release("painter", granted)).status_code == 200
    assert (await rig.release("painter", held)).status_code == 200


async def test_a_rotated_key_goes_on_with_its_lease_and_ticket(rig: Machine) -> None:
    held, ticket, other = await lease_and_ticket(rig)
    old = rig.key("painter")
    reply = await rig.http.post(
        f"/api/keys/{key_id(rig, 'painter')}/rotate",
        json={"overlap_hours": 0},
        headers=admin(rig),
    )
    assert reply.status_code == 200, reply.text
    rig.tokens["painter"] = reply.json()["token"]
    await later(rig)
    late = await rig.http.patch(f"/api/leases/{held}", json={"renew_time": "now"}, headers=old)
    assert late.status_code == 401
    await goes_on(rig, held, ticket, other)


async def test_a_new_key_under_the_same_name_goes_on_with_the_lease_and_ticket(
    rig: Machine,
) -> None:
    """BROKER.md section 10: "One principal, several keys"."""
    held, ticket, other = await lease_and_ticket(rig)
    reply = await rig.http.post(
        "/api/keys", json={"name": "painter", "scope": "inference"}, headers=admin(rig)
    )
    assert reply.status_code == 200, reply.text
    rig.tokens["painter"] = reply.json()["token"]
    await later(rig)
    await goes_on(rig, held, ticket, other)


async def test_the_policy_row_of_a_revoked_key_is_gone(rig: Machine) -> None:
    rig.key("painter")
    ident = key_id(rig, "painter")
    row = {"tenants": ["painter"], "default_tenant": "painter"}
    reply = await rig.http.put(f"{BASE}/keys/{ident}/policy", json=row, headers=admin(rig))
    assert reply.status_code == 200, reply.text
    await revoke(rig, ident)
    await later(rig)
    assert rig.runtime.policy.key_document(ident) is None
    await rig.restart()
    assert rig.runtime.policy.key_document(ident) is None, "also the stored one"
    whole = await rig.http.get(f"{BASE}/policy", headers=admin(rig))
    assert ident not in whole.text


async def test_key_management_does_not_wait_for_the_brokers_lock(rig: Machine) -> None:
    await rig.hold("painter", [0])
    ticket = await rig.ticket("translator", [0])
    accounts, ident = rig.app.state.accounts, key_id(rig, "translator")
    admin(rig)
    held, release = threading.Event(), threading.Event()

    def stuck() -> None:
        with rig.runtime.service.changed:
            held.set()
            release.wait(20)

    holder = threading.Thread(target=stuck, daemon=True)
    holder.start()
    held.wait(5)
    try:
        began = time.perf_counter()
        async with asyncio.timeout(5):
            made = await rig.http.post(
                "/api/keys", json={"name": "n", "scope": "read"}, headers=admin(rig)
            )
            new = made.json()["key"]["id"]
            row = {"key_id": new, "tenants": ["painter"], "default_tenant": "painter"}
            accounts.policy.set_policy(new, row, "owner")
            assert accounts.policy.describe(new, "read")["stored"] is True
            rotated = await rig.http.post(f"/api/keys/{new}/rotate", headers=admin(rig))
            assert rotated.status_code == 200, rotated.text
            assert (await rig.http.get("/api/keys", headers=admin(rig))).status_code == 200
            await revoke(rig, ident)
        assert time.perf_counter() - began < 1.5 and holder.is_alive()
    finally:
        release.set()
    await later(rig)
    assert rig.runtime.service.broker.requests[ticket].error == "key_revoked"


# -- the hands ---------------------------------------------------------------------------------


async def test_a_grant_the_lease_book_refuses_keeps_its_place_and_comes_later(
    rig: Machine,
) -> None:
    held = await rig.hold("painter", [0])
    first = await rig.ticket("video", [0], job_id="a")
    second = await rig.ticket("translator", [0], job_id="b")
    assert rig.runtime._hands is not None
    real = rig.runtime._hands._grant
    slipped: list[str] = []

    def a_classic_lease_slips_in(effect: Any) -> None:
        if not slipped:
            slipped.append(rig.book.acquire([0], holder="slipped-in").id)
        real(effect)

    rig.runtime._hands._grant = a_classic_lease_slips_in  # type: ignore[method-assign]
    await rig.release("painter", held)
    await rig.pass_(70)
    assert slipped, "a grant was tried"
    assert [x.id for x in rig.book.all()] == slipped
    seen = await rig.see("video", first)
    assert (seen["metadata"]["phase"], seen["metadata"]["position"]) == ("queued", 1), seen
    assert (await rig.see("translator", second))["metadata"]["position"] == 2
    gone = await rig.http.delete(f"/api/leases/{slipped[0]}", headers=admin(rig))
    assert gone.status_code == 200, gone.text
    await rig.pass_(70)
    assert (await rig.see("video", first))["metadata"]["phase"] == "granted"
    assert (await rig.see("translator", second))["metadata"]["phase"] == "queued"


async def test_a_grant_given_up_on_a_blocked_event_loop_is_never_made(
    rig: Machine, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = await rig.hold("painter", [0])
    ticket = await rig.ticket("video", [0])
    await rig.release("painter", held)
    await rig.settle(1)  # it sees the card given back, and keeps it for its holder for a minute
    await rig.pass_(55)
    rig.clock.pass_(10)  # the next round grants
    monkeypatch.setattr(broker_hands, "GRANT_WAIT_S", 0.2)
    assert rig.runtime._hands is not None
    real = rig.runtime._hands.grant
    tried: list[str] = []

    def noted(effect: Any) -> None:
        tried.append(effect.lease_id)
        real(effect)

    rig.runtime._hands.grant = noted  # type: ignore[method-assign]
    round_ = threading.Thread(target=rig.runtime.round)
    round_.start()
    round_.join(10)  # the event loop is blocked all the while
    assert not round_.is_alive() and tried
    await asyncio.sleep(0.05)
    assert rig.book.all() == [], "the loop made the grant that was given up"
    assert (await rig.see("video", ticket))["metadata"]["phase"] == "queued"
    await rig.pass_(15)
    lease = (await rig.see("video", ticket))["response"]["lease"]["id"]
    assert [x.id for x in rig.book.all()] == [lease] and lease != tried[0]


async def test_an_end_of_lease_that_failed_is_ordered_again_by_the_next_round(
    rig: Machine,
) -> None:
    held = await rig.hold(
        "painter",
        [0],
        model_ids=["m/agent"],
        termination_grace_period_seconds=30,
        **OPTED_IN,
    )
    rig.supervisor.put("m/agent", [0])
    await rig.settle()
    ticket = await rig.ticket("video", [0], priority=1)
    await rig.renew("painter", held)
    await rig.quiet()
    real = rig.manager._release_book
    calls: list[str] = []

    def fails_once(lease_id: str) -> Any:
        calls.append(lease_id)
        if len(calls) == 1:
            raise OSError("the registry is busy")
        return real(lease_id)

    rig.manager._release_book = fails_once
    rig.clock.pass_(31)
    await rig.round()
    await rig.quiet()
    assert calls == [held] and rig.book.get(held) is not None
    await rig.round()
    await rig.quiet()
    assert calls == [held, held] and rig.book.get(held) is None
    await rig.settle()
    assert "m/agent" not in rig.supervisor.instances
    assert (await rig.see("video", ticket))["metadata"]["phase"] == "granted"


async def test_a_holder_that_can_shrink_gives_one_card_back_and_the_book_shows_one(
    rig: Machine,
) -> None:
    held = await rig.hold("painter", [0, 1], client_capabilities=["preempt_notice", "shrink"])
    ticket = await rig.ticket("video", [1], priority=1)
    notice = (await rig.renew("painter", held)).json()["preemption"]
    assert notice["devices"] == [1], notice
    reply = await rig.renew("painter", held, release_devices=[1])
    assert reply.status_code == 200, reply.text
    assert reply.json()["devices"] == [0] and reply.json()["preemption"] is None
    await rig.settle()
    assert rig.book.get(held).devices == [0]
    lease = (await rig.see("video", ticket))["response"]["lease"]["id"]
    assert rig.book.get(lease).devices == [1]


@pytest.mark.parametrize("waits", [False, True])
async def test_instances_of_an_opted_in_lease_are_not_loaded_and_end_with_it(
    rig: Machine, waits: bool
) -> None:
    asked = {"instances": [{"model": "m/agent", "load": True}], **OPTED_IN}
    if waits:
        other = await rig.hold("translator", [0])
        ticket = await rig.ticket("painter", [0], **asked)
        await rig.release("translator", other)
        await rig.pass_(70)
        held = (await rig.see("painter", ticket))["response"]["lease"]["id"]
    else:
        reply = await rig.ask("painter", [0], prefer=True, **asked)
        assert reply.status_code == 200, reply.text
        held = reply.json()["id"]
    await rig.quiet()
    (instance,) = rig.book.get(held).instances
    assert rig.manager.registry.resolve(instance.id) is not None
    assert rig.supervisor.instances == {}, "a grant never loads"
    assert (await rig.release("painter", held)).status_code == 200
    await rig.settle()
    assert rig.book.get(held) is None and rig.manager.registry.resolve(instance.id) is None


# -- privacy -----------------------------------------------------------------------------------


@pytest.fixture
async def shared(tmp_path: Path) -> AsyncIterator[Machine]:
    async with machine(tmp_path, document=document()) as made:
        for name in PLANTED:
            made.manager.registry.add_ephemeral(make_record(name))
        yield made


async def plant(rig: Machine) -> str:
    """``painter`` has leases, a model and a ticket, each full of marked texts, and ``video``
    waits for their cards. Returns painter's ticket. :func:`move` then carries it out."""
    classic = await rig.ask(
        "painter",
        [0],
        holder="zq-holder-classic",
        reason="zq-reason-classic",
        model_ids=[PLANTED[0]],
    )
    assert classic.status_code == 200, classic.text
    new = await rig.ask(
        "painter",
        [1],
        holder="zq-holder-new",
        reason="zq-reason-new",
        model_ids=[PLANTED[1]],
        job_id="zq-job-lease",
        label="zq-label-lease",
        **OPTED_IN,
    )
    assert new.status_code == 200, new.text
    rig.supervisor.put(PLANTED[2], [2], priority=3, loaded_by_client="painter")
    rig.supervisor.mark_request_start(PLANTED[2], client="zq-label-chat")
    await rig.settle()
    ticket = await rig.ticket(
        "painter",
        [0],
        holder="zq-holder-ticket",
        reason="zq-reason-ticket",
        model_ids=[PLANTED[3]],
        job_id="zq-job-ticket",
        label="zq-label-ticket",
    )
    for card in (0, 1, 2):
        await rig.ticket("video", [card], priority=1, job_id=f"v{card}")
    return ticket


async def move(rig: Machine) -> None:
    """Notices run out, the busy model is drained and unloaded."""
    await rig.pass_(100)
    await rig.settle()


def _around(text: str, needle: str = "zq-") -> str:
    at = text.find(needle)
    return text[max(0, at - 200) : at + 80]


async def test_state_shows_nothing_private_of_another_tenant(shared: Machine) -> None:
    await plant(shared)
    for moved in (False, True):
        for who in (shared.key("video"), shared.key("reader", "read")):
            reply = await shared.http.get(f"{BASE}/state", headers=who)
            assert reply.status_code == 200 and reply.json()["leases"], reply.text
            assert "zq-" not in reply.text, _around(reply.text)
        if not moved:
            await move(shared)


async def test_decisions_show_nothing_private_of_another_tenant(shared: Machine) -> None:
    await plant(shared)
    await move(shared)
    reply = await shared.http.get(
        f"{BASE}/decisions", params={"limit": 500}, headers=shared.key("video")
    )
    assert any(d.get("displaced") for d in reply.json()["decisions"]), reply.text
    assert "zq-" not in reply.text, _around(reply.text)


async def test_tickets_show_nothing_private_of_another_tenant(shared: Machine) -> None:
    theirs = await plant(shared)
    headers = shared.key("video")
    for moved in (False, True):
        listed = await shared.http.get(f"{BASE}/requests", headers=headers)
        assert theirs in listed.text
        ids = [r["name"].split("/")[1] for r in listed.json()["requests"]]
        for row in [listed] + [
            await shared.http.get(f"{BASE}/requests/{i}", headers=headers) for i in ids
        ]:
            assert row.status_code == 200 and "zq-" not in row.text, _around(row.text)
        if not moved:
            await move(shared)


async def vt2_list(rig: Machine, who: str) -> str:
    headers = {**rig.key(who), "X-SF-Protocol": "vt.2"}
    reply = await rig.http.get("/api/leases", headers=headers)
    assert reply.status_code == 200 and reply.json()["leases"], reply.text
    return reply.text


async def test_the_filtered_lease_list_shows_nothing_private_of_another_tenant(
    shared: Machine,
) -> None:
    await plant(shared)
    for moved in (False, True):
        text = await vt2_list(shared, "video")
        assert "zq-" not in text, _around(text)
        if not moved:
            await move(shared)


async def test_tickets_and_state_do_not_carry_a_label_that_no_tenant_matches(
    rig: Machine,
) -> None:
    await rig.hold("zq-stranger", [0])
    await rig.ticket("zq-stranger", [0])
    mine = await rig.ticket("video", [0])
    headers = rig.key("video")
    found = {
        url: (await rig.http.get(url, headers=headers)).text
        for url in (f"{BASE}/state", f"{BASE}/requests", f"{BASE}/requests/{mine}")
    }
    leaks = {url: _around(text) for url, text in found.items() if "zq-stranger" in text}
    assert not leaks, leaks


async def test_the_filtered_lease_list_does_not_carry_a_label_that_no_tenant_matches(
    rig: Machine,
) -> None:
    await rig.hold("zq-stranger", [0])
    text = await vt2_list(rig, "video")
    assert "zq-stranger" not in text, _around(text)


async def test_the_filtered_lease_list_does_not_name_who_asked_a_holder_to_leave(
    rig: Machine,
) -> None:
    await rig.hold("translator", [0], **VACATE)
    asked = await rig.ask("video", [0], priority=1, holder="zq-holder-asker")
    assert error_of(asked) == (409, "lease_vacating"), asked.text
    text = await vt2_list(rig, "painter")
    assert "zq-holder-asker" not in text, _around(text)


# -- the gate, without a server ----------------------------------------------------------------


class Gate:
    """A :class:`BrokerGate` on pretend time, with the rig's tenants."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.clock = Time()
        monkeypatch.setattr(broker_gate, "time", self.clock.module())

        async def nothing(*_: Any) -> None:
            return None

        self.gate = BrokerGate(
            PolicyBook(policy()),
            ask_room=nothing,
            room_ready=nothing,
            end_room=nothing,
            clock=lambda: self.clock.mono,
        )

    def publish(self, *cards: CardNote, **more: Any) -> None:
        fields: dict[str, Any] = {
            "at": 500.0,
            "healthy": True,
            "cards": dict(enumerate(cards)),
            "draining": {},
            "kept": {},
            "away": frozenset(),
            "closing": frozenset(),
            "cut": (),
            "refuse_occupied": False,
            "read_at": 500.0,
        }
        self.gate.publish(Outlook(**{**fields, **more}))

    def barred(self, *, by: str | None, priority: int = 2, source: str = "api") -> set[int]:
        with calling(by), self.gate.placing("m/x", priority, source):
            return set(self.gate.barred("m/x"))

    def use(self, who: str, instance: Any, priority: int | None = None) -> int | None:
        with calling(who, priority):
            return self.gate.note_use(instance.model_id)[0]


@contextmanager
def calling(label: str | None, priority: int | None = None) -> Iterator[None]:
    """A request of this program is being served here; ``None``: none is."""
    note = None
    if label is not None:
        note = CallNote(Caller("key:k1", "inference", label), priority=priority)
    token = CURRENT_CALL.set(note)
    try:
        yield
    finally:
        CURRENT_CALL.reset(token)


@pytest.fixture
def gate(monkeypatch: pytest.MonkeyPatch) -> Gate:
    return Gate(monkeypatch)


def model(gate: Gate, *running: tuple[int, str], priority: int = 3) -> Any:
    return SimpleNamespace(
        model_id="m/x",
        priority=priority,
        started_at=gate.clock.wall,
        active_requests=len(running),
        in_flight=[SimpleNamespace(priority=p, tenant=t) for p, t in running],
    )


def test_the_class_of_a_call(gate: Gate) -> None:
    with calling(None):
        assert gate.gate.class_of("m/x", None, 3) == 3
        assert gate.gate.class_of("m/x", 1, 3) == 1
    with calling("video"):
        assert gate.gate.class_of("m/x", None, 3) == 2, "its tenant's default"
    with calling("translator"):
        assert gate.gate.class_of("m/x", 1, 2) == 3, "never better than the ceiling"
    with calling("nobody-knows"):
        assert gate.gate.class_of("m/x", None, 2) == 2, "one that nobody mapped keeps today's"
        assert gate.gate.class_of("m/x", 1, 2) == 1


def test_a_chats_use_counts_for_its_half_hour(gate: Gate) -> None:
    instance = model(gate)
    assert gate.use("chat", instance) == 1
    gate.clock.pass_(1799)
    assert gate.gate.whose(instance, "painter") == ("chat", 1)
    gate.clock.pass_(2)
    assert gate.gate.whose(instance, "painter") == ("painter", 3)


def test_another_programs_use_counts_only_while_its_request_runs(gate: Gate) -> None:
    instance = model(gate, (2, "video"))
    assert gate.use("video", instance) == 2
    assert gate.gate.whose(instance, "painter") == ("video", 2)
    instance.active_requests, instance.in_flight = 0, []
    assert gate.gate.whose(instance, "painter") == ("painter", 3)


def test_a_use_that_is_over_does_not_count_because_another_of_its_class_runs(gate: Gate) -> None:
    instance = model(gate, (2, "bench"))
    gate.use("bench", instance, 2)  # runs on
    gate.use("video", instance, 2)  # over at once: only bench's request is in flight
    assert gate.gate.whose(instance, "painter") == ("bench", 2)


def test_a_reserved_card_is_barred_for_everyone_but_whom_it_is_for(gate: Gate) -> None:
    gate.publish(
        CardNote(reserved=("video", None)),
        CardNote(reserved=(None, None)),
        CardNote(reserved=("video", 530.0)),
        CardNote(),
    )
    assert gate.barred(by="video") == {1}
    assert gate.barred(by="painter") == {0, 1, 2}
    assert gate.barred(by=None) == {0, 1, 2}
    gate.clock.pass_(31)
    assert gate.barred(by="painter") == {0, 1}, "its end has passed"


def test_a_card_is_barred_for_a_tenant_that_is_paused_there(gate: Gate) -> None:
    gate.publish(CardNote(paused=frozenset({"painter"})), CardNote())
    assert gate.barred(by="painter") == {0}
    assert gate.barred(by="video") == set()


def test_a_card_spoken_for_is_barred_for_its_holders_class_and_worse(gate: Gate) -> None:
    gate.publish(CardNote(hold=("rq_1", "video", 2, None)))
    assert gate.barred(by="painter", priority=3) == {0}, "spoken for by a better class"
    assert gate.barred(by="painter", priority=2) == {0}, "by an equal one"
    assert gate.barred(by="painter", priority=1) == set(), "by a worse one"
    assert gate.barred(by="video", priority=3) == set(), "its own"
    gate.publish(CardNote(hold=("rq_2", "video", 2, "load:m/x")))
    assert gate.barred(by="painter", priority=3) == set(), "kept for this very load"


def test_a_kept_card_is_barred_only_for_loads_the_server_starts_itself(gate: Gate) -> None:
    gate.publish(CardNote(kept_until=530.0))
    own = ("pin-reconcile", "autoload", "rebalance", "priority-restore", "broker-restore")
    for source in own:
        assert gate.barred(by=None, source=source) == {0}, source
    assert gate.barred(by="painter", source="api") == set()
    gate.clock.pass_(31)
    assert gate.barred(by=None, source="autoload") == set()


def test_a_load_from_the_panel_is_exempt(gate: Gate) -> None:
    gate.publish(
        CardNote(reserved=(None, None)),
        CardNote(paused=frozenset({"painter"})),
        CardNote(hold=("rq_1", "video", 1, None)),
        CardNote(occupied=True),
        kept={"m/chat": Keep(1)},
        refuse_occupied=True,
    )
    assert gate.barred(by="painter", source="api") == {0, 1, 2, 3}
    assert gate.barred(by="painter", source="gui") == set()
    with gate.gate.placing("m/x", 3, "gui"):
        assert gate.gate.keeps("m/chat", 3) is False


def test_a_model_whose_own_time_runs_is_moved_by_a_strictly_better_class_only(
    gate: Gate,
) -> None:
    gate.publish(kept={"m/chat": Keep(2)})
    assert [gate.gate.keeps("m/chat", c) for c in (1, 2, 3)] == [False, True, True]
    assert gate.gate.keeps("m/other", 3) is False


def test_a_picture_older_than_a_minute_says_nothing(gate: Gate) -> None:
    gate.publish(
        CardNote(reserved=(None, None)),
        kept={"m/chat": Keep(1)},
        draining={"m/x": 1},
        away=frozenset({"m/x"}),
        closing=frozenset({"ls_1"}),
        cut=(CutHolder("ls_2", frozenset({"painter"})),),
    )

    def says() -> list[Any]:
        return [
            gate.gate.outlook() is not None,
            bool(gate.barred(by="painter")),
            gate.gate.keeps("m/chat", 3),
            gate.gate.is_away("m/x"),
            gate.gate.needs_check(Caller("key:k1", label="painter"), None),
        ]

    assert STALE_S == 60.0
    gate.clock.pass_(60)
    assert says() == [True] * 5
    gate.clock.pass_(0.1)
    assert says() == [False] * 5
    with calling("painter"):
        gate.gate.admit("m/x", None, 3)  # draining says nothing any more, too
        gate.gate.refuse_closing("ls_1")
