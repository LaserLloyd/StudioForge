# SPDX-License-Identifier: MIT-0
"""The ``vt.2`` client against the fake broker, and against today's real server as an old one."""

from __future__ import annotations

import asyncio
import contextlib
import io
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from tests.unit.test_catalog_routes import app as app  # noqa: PLC0414 - fixture re-export

SDK_SRC = Path(__file__).resolve().parents[3] / "packages" / "studioforge-tenant" / "src"
if str(SDK_SRC) not in sys.path:
    sys.path.insert(0, str(SDK_SRC))

from studioforge_tenant import (  # noqa: E402
    KEY_NAME,
    BrokerLease,
    BrokerSession,
    Failed,
    KeyProblem,
    KeySource,
    NotGranted,
    Notice,
    ServerDown,
    TenantClient,
    WebhookVerifier,
    WhoAmI,
    claim,
    keys,
    new_webhook_secret,
    sign_webhook,
    wait_async,
    webhook_asgi_route,
)
from studioforge_tenant._wire import Down, Response, Transport, send  # noqa: E402
from studioforge_tenant.events import parse_sse  # noqa: E402
from studioforge_tenant.testing import FakeBroker, FakeKey  # noqa: E402

GOOD = "sf-i-" + "a" * 43
READER = "sf-r-" + "b" * 43


@pytest.fixture(autouse=True)
def no_key_in_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(KEY_NAME, raising=False)


@pytest.fixture
def fake() -> Iterator[FakeBroker]:
    with FakeBroker(speed=20) as server:
        yield server
        assert server.errors == []


def session(server: FakeBroker, tenant: str = "video-pipeline", **kwargs: Any) -> BrokerSession:
    return BrokerSession(server.url, tenant, **kwargs)


def until(check: Callable[[], Any], timeout_s: float = 8.0) -> Any:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        found = check()
        if found:
            return found
        time.sleep(0.02)
    raise AssertionError("did not happen in time")


class Waiter:
    """``request.wait()`` in a thread."""

    def __init__(self, request: Any, **kwargs: Any) -> None:
        self.request = request
        self.updates: list[Any] = []
        self.result: Any = None
        self._thread = threading.Thread(
            target=self._run, kwargs={"on_update": self.updates.append, **kwargs}, daemon=True
        )
        self._thread.start()

    def _run(self, **kwargs: Any) -> None:
        self.result = self.request.wait(**kwargs)

    def join(self, timeout_s: float = 10.0) -> Any:
        self._thread.join(timeout_s)
        assert not self._thread.is_alive(), "wait() did not come back"
        return self.result


# ---------------------------------------------------------------------------
# waiting and holding
# ---------------------------------------------------------------------------


def test_free_cards_are_granted_at_once_and_named_by_claim(fake: FakeBroker) -> None:
    with session(fake) as broker:
        request = broker.request(
            claims=[
                claim("render", min_free_gib=30, prefer=[1, 0]),
                claim("helper", min_free_gib=20, prefer=[2, 3], optional=True),
            ],
            priority=2,
        )
        lease = request.wait()
        assert isinstance(lease, BrokerLease) and lease
        assert lease.cards("render") == [1] and lease.cards("helper") == [2]
        assert lease.devices == [1, 2]
        assert lease.release() is None and lease.ended == "released"
        assert fake.lease(lease.id)["phase"] == "released"


def test_a_missing_optional_card_is_an_empty_list_not_an_error(fake: FakeBroker) -> None:
    fake.hold([2, 3])
    with session(fake) as broker:
        lease = broker.request(
            claims=[claim("render", devices=[0]), claim("helper", devices=[2], optional=True)]
        ).wait()
        assert lease and lease.cards("render") == [0] and lease.cards("helper") == []


def test_a_held_card_is_waited_for_and_the_place_is_shown(fake: FakeBroker) -> None:
    held = fake.hold([0, 1, 2, 3])
    with session(fake) as broker:
        waiter = Waiter(broker.request(claims=[claim(devices=[1])], priority=2))
        first = until(lambda: waiter.updates and waiter.updates[0])
        assert first.position == 1 and first.blocked_by[0]["code"] == "held"
        assert first.message.startswith("Waiting for a graphics card. Place 1")
        fake.end(held)
        lease = waiter.join()
        assert lease and lease.devices == [1]
        assert fake.lease(lease.id)["phase"] == "active", "wait() claims what it was granted"


def test_a_lease_outlives_its_time_limit_because_it_is_renewed() -> None:
    with FakeBroker() as real_time, session(real_time) as broker:
        lease = broker.request(ttl_s=3).wait()
        assert lease
        time.sleep(4.5)
        assert real_time.lease(lease.id)["phase"] == "active" and lease.ended is None


def test_closing_the_session_gives_everything_back(fake: FakeBroker) -> None:
    with session(fake) as broker:
        lease = broker.request().wait()
        assert lease
    assert fake.lease(lease.id)["phase"] == "released"


def test_cancel_from_another_thread_leaves_the_queue(fake: FakeBroker) -> None:
    fake.hold([0, 1, 2, 3])
    with session(fake) as broker:
        waiter = Waiter(broker.request())
        until(lambda: waiter.request.ticket)
        waiter.request.cancel()
        result = waiter.join()
        assert isinstance(result, NotGranted) and not result and result.reason == "cancelled"
        assert not [t for t in fake.tickets() if not t["done"]]


def test_the_cancel_event_works_too(fake: FakeBroker) -> None:
    fake.hold([0, 1, 2, 3])
    stop = threading.Event()
    with session(fake) as broker:
        waiter = Waiter(broker.request(), cancel=stop)
        until(lambda: waiter.updates)
        stop.set()
        assert waiter.join().reason == "cancelled"


def test_what_can_never_work_is_refused_not_waited_for(fake: FakeBroker) -> None:
    with session(fake) as broker:
        result = broker.request(claims=[claim(count=9)]).wait()
        assert result.reason == "refused" and result.code == "unsatisfiable" and result.message


def test_a_repeated_request_does_not_take_two_cards(fake: FakeBroker) -> None:
    with session(fake) as broker:
        broker.request(claims=[claim(devices=[0])]).wait()
        posts = [c for c in fake.calls if c.method == "POST" and c.path == "/api/leases"]
        header = {k.lower(): v for k, v in posts[-1].headers.items()}
        assert header["idempotency-key"].startswith('"') and "respond-async" in header["prefer"]
        assert "force" not in posts[-1].body


def test_asyncio_programs_can_wait_and_cancel(fake: FakeBroker) -> None:
    async def run() -> None:
        with session(fake) as broker:
            lease = await wait_async(broker.request(claims=[claim(devices=[0])], job_id="a"))
            assert lease
            waiting = asyncio.create_task(
                wait_async(broker.request(claims=[claim(devices=[0])], job_id="b"))
            )
            await asyncio.sleep(0.3)
            waiting.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await waiting
            assert waiting.cancelled()
            assert not [t for t in fake.tickets() if not t["done"]]

    asyncio.run(run())


# ---------------------------------------------------------------------------
# preemption
# ---------------------------------------------------------------------------


def test_a_notice_reaches_the_handler_once_and_release_queues_a_successor(
    fake: FakeBroker,
) -> None:
    notices: list[Notice] = []
    done = threading.Event()

    def leave(lease: BrokerLease, notice: Notice) -> None:
        notices.append(notice)
        lease.release()
        done.set()

    with session(fake) as broker:
        lease = broker.request(claims=[claim(devices=[0])], on_preempt=leave, grace_s=180).wait()
        assert lease and lease.view["preempt_mode"] == "requeue"
        created = fake.lease(lease.id)["acquire_time"]
        fake.preempt(lease.id)
        lease.renew_soon()
        assert done.wait(5)
        assert [n.forced for n in notices] == [True] and notices[0].devices == [0]
        assert 0 < notices[0].deadline_in_s <= 180
        assert lease.ended == "preempted" and lease.successor is not None
        again = lease.successor.wait()
        assert again and again.id != lease.id
        assert fake.lease(again.id)["predecessor_lease"] == lease.id
        assert created


def test_without_a_handler_the_lease_is_not_offered_for_preemption(fake: FakeBroker) -> None:
    with session(fake) as broker:
        lease = broker.request().wait()
        assert lease and lease.view["preempt_mode"] == "ask"
        assert fake.calls[-1].method in ("POST", "PATCH")
        posts = [c for c in fake.calls if c.method == "POST"]
        assert posts[-1].body["client_capabilities"] == []


def test_a_notice_nobody_followed_ends_as_preempted_not_as_lost(fake: FakeBroker) -> None:
    lost = threading.Event()
    with session(fake) as broker:
        lease = broker.request(
            claims=[claim(devices=[0])],
            on_preempt=lambda *_: None,
            on_lost=lambda _: lost.set(),
            grace_s=5,
        ).wait()
        assert lease
        fake.preempt(lease.id, grace_s=5)
        until(lambda: fake.lease(lease.id)["phase"] == "preempted")
        assert lease.renew() is False
        assert lost.wait(3) and lease.ended == "preempted" and lease.successor is not None


def test_a_handler_that_fails_does_not_stop_the_renewals(fake: FakeBroker) -> None:
    called = threading.Event()

    def broken(*_: Any) -> None:
        called.set()
        raise RuntimeError("a bug in the program")

    with session(fake) as broker:
        lease = broker.request(on_preempt=broken, grace_s=180).wait()
        assert lease
        fake.preempt(lease.id, grace_s=180)
        lease.renew_soon()
        assert called.wait(5)
        assert lease.renew() is True


def test_giving_back_one_card_ends_the_notice(fake: FakeBroker) -> None:
    with session(fake) as broker:
        lease = broker.request(
            claims=[claim("a", devices=[0]), claim("b", devices=[2], optional=True)],
            on_preempt=lambda *_: None,
            can_shrink=True,
        ).wait()
        assert lease
        fake.preempt(lease.id, devices=[2], grace_s=180)
        assert lease.renew() and lease.notice is not None and lease.notice.devices == [2]
        assert lease.shrink([2])
        assert lease.notice is None and lease.devices == [0] and lease.cards("b") == []


def test_guard_needs_class_two_and_a_checkpoint_before_the_next(fake: FakeBroker) -> None:
    with session(fake) as broker:
        two = broker.request(claims=[claim(devices=[0])], priority=2, job_id="a").wait()
        three = broker.request(claims=[claim(devices=[2])], priority=3, job_id="b").wait()
        assert two and three
        assert two.guard(60) and two.view["no_preempt_until"]
        assert not three.guard(60)
        assert not two.guard(80)
        assert two.checkpoint() and two.guard(10)


def test_an_event_makes_the_lease_ask_at_once(fake: FakeBroker) -> None:
    seen = threading.Event()
    with session(fake, events=True) as broker:
        lease = broker.request(on_preempt=lambda *_: seen.set(), grace_s=180, ttl_s=900).wait()
        assert lease
        until(lambda: broker.events_connected)
        lease.renew()
        assert lease._interval() > 5, "with a stream open it may renew rarely"
        lease.renew_soon()  # settle on the long interval
        time.sleep(0.2)
        fake.preempt(lease.id, grace_s=180)
        assert seen.wait(3), "the stream should have made it renew"


# ---------------------------------------------------------------------------
# a server that goes away
# ---------------------------------------------------------------------------


def test_a_restart_while_queued_keeps_the_place(fake: FakeBroker) -> None:
    held = fake.hold([0, 1, 2, 3])
    with session(fake) as broker:
        waiter = Waiter(broker.request(claims=[claim(devices=[0])]))
        ticket = until(lambda: waiter.request.ticket)
        fake.go_down()
        time.sleep(0.3)
        fake.restart()
        fake.come_up()
        until(lambda: waiter.request.ticket == ticket)
        fake.end(held)
        assert waiter.join(20)


def test_a_server_that_stays_away_is_said_plainly_and_the_ticket_is_kept(
    fake: FakeBroker,
) -> None:
    fake.hold([0, 1, 2, 3])
    with session(fake) as broker:
        waiter = Waiter(broker.request(), give_up_when_down_for_s=0.5)
        ticket = until(lambda: waiter.request.ticket)
        fake.go_down()
        result = waiter.join()
        assert result.reason == "down" and "does not answer" in result.message
        assert waiter.request.ticket == ticket
        fake.come_up()


# ---------------------------------------------------------------------------
# keys
# ---------------------------------------------------------------------------


def keyed() -> FakeBroker:
    return FakeBroker(
        speed=20,
        keys={
            GOOD: FakeKey("k1", "inference", ["video-pipeline"], "video-pipeline"),
            READER: FakeKey("k2", "read", ["video-pipeline"], "video-pipeline"),
        },
    )


def test_whoami_says_what_the_key_may_do(tmp_path: Path) -> None:
    source = KeySource(tmp_path / "secrets.env")
    with keyed() as fake, session(fake, key=source) as broker:
        missing = broker.whoami()
        assert isinstance(missing, KeyProblem) and missing.kind == "missing"
        assert str(tmp_path / "secrets.env") in missing.message and KEY_NAME in missing.message

        source.store("sf-i-" + "x" * 43)
        rejected = broker.whoami()
        assert isinstance(rejected, KeyProblem) and rejected.kind == "rejected"

        source.store(GOOD)  # picked up without a new session
        good = broker.whoami()
        assert isinstance(good, WhoAmI) and good
        assert good.tenant == "video-pipeline" and good.scope == "inference"
        assert good.default_priority in (1, 2, 3) and good.priority_ceiling in (1, 2, 3)
        assert good.can_take_leases and "works" in good.message
        for text in (repr(broker), repr(source), good.message, missing.message, rejected.message):
            assert GOOD not in text and "x" * 20 not in text


def test_a_key_problem_ends_the_wait_with_a_plain_reason(tmp_path: Path) -> None:
    source = KeySource(tmp_path / "secrets.env")
    with keyed() as fake, session(fake, key=source) as broker:
        for value, kind in (
            (None, "missing"),
            ("sf-i-" + "x" * 43, "rejected"),
            (READER, "too_weak"),
        ):
            if value:
                source.store(value)
            result = broker.request().wait()
            assert isinstance(result, NotGranted) and result.reason == "key"
            assert result.key_problem is not None and result.key_problem.kind == kind


def test_a_key_never_goes_into_the_url() -> None:
    for url in ("http://user:pw@127.0.0.1:1", "http://127.0.0.1:1/?key=abc", "ftp://127.0.0.1"):
        with pytest.raises(ValueError, match="URL|url"):
            BrokerSession(url, "tenant-a")


def test_the_secrets_file_keeps_its_other_lines(tmp_path: Path) -> None:
    path = tmp_path / "secrets.env"
    path.write_text("# mine\nOTHER=1\n", encoding="utf-8")
    source = KeySource(path)
    source.store(f"  {GOOD}\n")
    assert path.read_text(encoding="utf-8").splitlines()[:2] == ["# mine", "OTHER=1"]
    assert source.read() == GOOD
    row = source.status()
    assert row["set"] and row["last4"] == GOOD[-4:] and GOOD not in str(row)
    source.remove()
    assert source.read() is None and "OTHER=1" in path.read_text(encoding="utf-8")
    assert [p.name for p in tmp_path.iterdir()] == ["secrets.env"], "no temp file left behind"


def test_the_environment_wins_and_status_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = KeySource(tmp_path / "secrets.env")
    source.store(GOOD)
    monkeypatch.setenv(KEY_NAME, READER)
    assert source.read() == READER
    assert source.status()["source"] == "environment" and "wins" in source.status()["warning"]


@pytest.mark.parametrize("bad", ["", "  ", "two words", "smile\u263a", "line\nbreak"])
def test_what_cannot_be_a_key_is_not_stored(tmp_path: Path, bad: str) -> None:
    with pytest.raises(ValueError):
        KeySource(tmp_path / "secrets.env").store(bad)
    assert not (tmp_path / "secrets.env").exists()


def test_an_unusable_key_in_the_environment_does_not_break_a_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(KEY_NAME, "smile\u263a")
    with keyed() as fake, session(fake) as broker:
        answer = broker.whoami()
        assert isinstance(answer, KeyProblem) and answer.kind == "missing"
        assert "cannot be a key" in broker.key.status()["warning"]


def test_the_keys_command_reads_the_value_from_stdin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = str(tmp_path / "secrets.env")
    monkeypatch.setattr("sys.stdin", io.StringIO(GOOD + "\n"))
    assert keys.main(["set", "--file", path]) == 0
    with keyed() as fake:
        assert keys.main(["test", "--file", path, "--url", fake.url]) == 0
    assert keys.main(["list", "--file", path]) == 0
    assert keys.main(["remove", "--file", path]) == 0
    out = capsys.readouterr().out
    assert GOOD not in out and "ends in aaaa" in out and "The key works" in out


# ---------------------------------------------------------------------------
# the owner's side
# ---------------------------------------------------------------------------


def test_a_reservation_is_made_extended_and_exactly_that_one_cleared(fake: FakeBroker) -> None:
    with session(fake, "ops") as broker:
        made = broker.reserve([2, 3], for_tenant="owner", for_s=3600, client_ref="mine-1")
        assert made["id"].startswith("ov_") and made["devices"] == [2, 3]
        longer = broker.extend(made["id"], for_s=7200)
        assert longer["id"] == made["id"] and longer["until"] > made["until"]
        assert broker.clear_reservation(made["id"]) is True
        assert broker.clear_reservation(made["id"]) is True, "already gone is what was wanted"
        with pytest.raises(ValueError, match="for_s or until"):
            broker.reserve([2], for_tenant="owner")


def test_lent_cards_are_free_for_everybody_but_the_paused(fake: FakeBroker) -> None:
    """(review A1) The owner's work reaches lent cards through ordinary tenants."""
    with session(fake, "bench") as lanes, session(fake, "image-frontend") as guest:
        made = lanes.pause(["bench"], devices=[0, 1], for_s=600)
        assert made["kind"] == "pause_tenant" and made["devices"] == [0, 1]
        assert not lanes.request(claims=[claim(devices=[0])]).wait(mode="once")
        assert guest.request(claims=[claim(devices=[0])]).wait(mode="once")
        assert lanes.request(claims=[claim(devices=[2])]).wait(mode="once")


def test_lending_goes_on_when_the_broker_refuses_or_is_down(tmp_path: Path) -> None:
    source = KeySource(tmp_path / "secrets.env")
    source.store(GOOD)
    with keyed() as fake, session(fake, key=source) as broker:
        refused = broker.pause(["bench"], for_s=60)
        assert not refused and isinstance(refused, KeyProblem | Failed)
        fake.go_down()
        down = broker.pause(["video-pipeline"], for_s=60)
        assert not down and isinstance(down, ServerDown)
        assert broker.clear_reservation("ov_x") is False


def test_the_state_shows_a_full_disk_and_short_memory(fake: FakeBroker) -> None:
    with session(fake) as broker:
        assert broker.state()["system_disk"]["level"] == "ok"
        fake.set_disk(12)
        fake.set_host_memory(12)
        state = broker.state()
        assert state["system_disk"] == {"total_gib": 1000.0, "free_gib": 12.0, "level": "low"}
        assert state["host_memory"]["level"] == "short"


# ---------------------------------------------------------------------------
# events and webhooks
# ---------------------------------------------------------------------------


def test_the_stream_parser_skips_comments_and_rubbish() -> None:
    lines = [": hello", "", "id: 1", "event: x", 'data: {"id":', 'data: "1"}', "", "data: nope", ""]
    assert list(parse_sse(lines)) == [{"id": "1"}]


def test_a_webhook_is_checked_for_signature_age_and_repetition() -> None:
    secret = new_webhook_secret()
    now = [1000.0]
    verifier = WebhookVerifier(secret, clock=lambda: now[0])
    body = b'{"id":"1"}'
    good = {
        "Webhook-Id": "m1",
        "Webhook-Timestamp": "1000",
        "Webhook-Signature": "v1,AAAA " + sign_webhook(secret, "m1", 1000, body),
    }
    assert verifier.verify(good, body + b" ") == "bad"
    assert verifier.verify({**good, "Webhook-Timestamp": "\u0661"}, body) == "bad"
    assert verifier.verify({**good, "Webhook-Signature": "v1,\xe9"}, body) == "bad"
    assert verifier.verify(good, body) == "ok"
    assert verifier.verify(good, body) == "repeat"
    now[0] = 1301.0
    assert verifier.verify(good, body) == "stale"
    assert secret not in repr(verifier)


def test_the_webhook_route_hands_over_each_event_once() -> None:
    secret = new_webhook_secret()
    got: list[Any] = []
    route = webhook_asgi_route(secret, got.append)
    body = b'{"id":"7","type":"x"}'
    stamp = int(time.time())
    headers = {
        "webhook-id": "7",
        "webhook-timestamp": str(stamp),
        "webhook-signature": sign_webhook(secret, "7", stamp, body),
    }

    async def run() -> list[int]:
        transport = httpx.ASGITransport(app=route)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            answers = [
                await http.post("/", content=body, headers=headers),
                await http.post("/", content=body, headers=headers),
                await http.post("/", content=b"{}", headers=headers),
                await http.get("/"),
            ]
        return [a.status_code for a in answers]

    assert asyncio.run(run()) == [204, 204, 401, 405]
    assert got == [{"id": "7", "type": "x"}]


# ---------------------------------------------------------------------------
# an older server: exactly today's behaviour
# ---------------------------------------------------------------------------


def test_the_acquire_body_for_an_old_server_is_tenant_clients_own() -> None:
    bodies: list[Any] = []
    with FakeBroker(protocol="vt.1") as old:

        async def today() -> None:
            async with TenantClient(old.url, "video-pipeline", 2, reason="work") as client:
                granted = await client.acquire("auto", min_free_gib=20.0, prefer=[2, 3])
                await client.release(granted.lease_id)

        asyncio.run(today())
        with session(old) as broker:
            lease = broker.request(
                claims=[claim(min_free_gib=20, prefer=[2, 3])],
                priority=2,
                vt1_reason="work",
                on_preempt=lambda *_: None,
                host_memory_gib=10,
            ).wait()
            assert lease and lease.is_vt1 and lease.devices == [2]
            assert lease.renew() and not lease.guard(10) and not lease.shrink([2])
        posts = [c for c in old.calls if c.method == "POST" and c.path == "/api/leases"]
        bodies = [c.body for c in posts]
        assert not [c for c in old.calls if "/api/broker/" in c.path]
        assert not [
            k for c in posts for k in c.headers if k.lower() in ("prefer", "idempotency-key")
        ]
    assert len(bodies) == 2 and bodies[0] == bodies[1]


def test_on_an_old_server_several_claims_are_all_or_nothing() -> None:
    with FakeBroker(protocol="vt.1") as old:
        held = old.hold([1])
        with session(old) as broker:
            request = broker.request(
                claims=[claim("a", devices=[0]), claim("b", devices=[1])], vt1_retry="always"
            )
            updates: list[Any] = []
            assert isinstance(request._step(updates.append), float)
            assert updates and [x["devices"] for x in _standing(old)] == [[1]], "card 0 given back"
            old.end(held)
            lease = request.wait()
            assert lease and lease.cards("a") == [0] and lease.cards("b") == [1]
        assert _standing(old) == []


def test_what_an_old_server_refuses_is_asked_again_only_as_today() -> None:
    """(review G1) One caller must stop at once on a 409; rc1 went on for 24 h."""
    with FakeBroker(protocol="vt.1") as old:
        old.hold([0])
        with session(old) as broker:
            started = time.monotonic()
            refused = broker.request(claims=[claim(devices=[0])]).wait()
            assert (refused.reason, refused.code) == ("refused", "lease_conflict")
            assert time.monotonic() - started < 2


def test_a_pause_never_outlasts_the_time_given(monkeypatch: pytest.MonkeyPatch) -> None:
    """(review G2) The server advises 300 s; whoever has 1 s must not sleep them."""
    with FakeBroker(protocol="vt.1") as old:
        old.hold([0])
        with session(old) as broker:
            started = time.monotonic()
            result = broker.request(
                claims=[claim(devices=[0])], max_wait_s=1, vt1_retry="always"
            ).wait()
            assert result.reason == "expired" and time.monotonic() - started < 3


def test_a_lost_answer_of_an_old_server_is_told_not_asked_again() -> None:
    """(review G3) Our own lease stands and would refuse us until its time limit."""
    with FakeBroker(protocol="vt.1") as old:

        def loses_the_answer(
            method: str, url: str, headers: dict[str, str], body: bytes | None, timeout_s: float
        ) -> Response:
            found = send(method, url, headers, body, timeout_s)
            if method == "POST":
                assert timeout_s == 900, "an acquire may load models first"
                raise Down("TimeoutError")
            return found

        with session(old, transport=loses_the_answer) as broker:
            result = broker.request(claims=[claim(devices=[0])]).wait()
        assert (result.reason, result.code) == ("down", "reply_lost")
        assert result.details["leases"] == [row["id"] for row in _standing(old)]


def test_an_old_server_gets_holder_force_and_vacate_url_as_given() -> None:
    """(review G4 to G6)"""
    with FakeBroker(protocol="vt.1") as old, session(old) as broker:
        broker.request(
            claims=[claim(devices=[0])],
            holder="bench-lane-2",
            vacate_url="http://127.0.0.1:9/vacate",
            vacate_token="t" * 20,
            vt1_force=True,
        ).wait()
        body = [c for c in old.calls if c.method == "POST"][-1].body
        assert body["holder"] == "bench-lane-2" and body["force"] is True
        assert body["vacate_url"].endswith("/vacate")


@pytest.mark.parametrize("protocol", ["vt.1", "vt.2"])
def test_now_or_not_at_all(protocol: str) -> None:
    with FakeBroker(protocol=protocol) as server, session(server) as broker:
        server.hold([0])
        refused = broker.request(claims=[claim(devices=[0])]).wait(mode="once")
        assert (refused.reason, refused.code) == ("refused", "lease_conflict")
        got = broker.request(claims=[claim(devices=[1])]).wait(mode="once")
        assert got and got.devices == [1]


def test_the_new_client_needs_the_standard_library_only() -> None:
    """(review G9) One caller is a single file without any package."""
    code = (
        "import sys; sys.modules['httpx'] = None\n"
        "import studioforge_tenant as s, studioforge_tenant.testing as t\n"
        "with t.FakeBroker() as f, s.BrokerSession(f.url, 'tenant-a') as b:\n"
        "    assert b.request().wait()\n"
        "try: s.TenantClient('http://127.0.0.1', 'a')\n"
        "except ImportError as e: print(e)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": str(SDK_SRC)},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "needs the package httpx" in done.stdout


def _standing(server: FakeBroker) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = httpx.get(f"{server.url}/api/leases").json()["leases"]
    return rows


def in_process(http: TestClient) -> Transport:
    """Hands each call to a starlette test client: the server's own code, no port."""

    def send(
        method: str, url: str, headers: dict[str, str], body: bytes | None, timeout_s: float
    ) -> Response:
        path = url.split("://", 1)[1].partition("/")[2]
        headers = {**headers, "Host": "127.0.0.1:1234"}
        answer = http.request(method, f"/{path}", content=body, headers=headers)
        found = {k.lower(): v for k, v in answer.headers.items()}
        return Response(answer.status_code, found, answer.content)

    return send


def test_against_todays_real_server(app: Any) -> None:
    """The routes of this very commit are a pre-``vt.2`` server: nothing may need the broker."""
    with TestClient(app, client=("127.0.0.1", 50000)) as http:
        transport = in_process(http)
        with BrokerSession("http://127.0.0.1:1234", "video-pipeline", transport=transport) as one:
            who = one.whoami()
            assert isinstance(who, WhoAmI) and who.scope is None
            lease = one.request(claims=[claim(devices=[0])], on_preempt=lambda *_: None).wait()
            assert lease and lease.is_vt1 and lease.devices == [0]
            assert lease.renew()
            row = http.get("/api/leases").json()["leases"][0]
            assert row["holder"] == "video-pipeline" and row["priority"] == 3
            with BrokerSession("http://127.0.0.1:1234", "tenant-b", transport=transport) as two:
                refused = two.request(claims=[claim(devices=[0])]).wait()
                assert isinstance(refused, NotGranted), "a held card ends the wait, as today"
                assert refused.code == "lease_conflict" and refused.retry_after_s
            assert not one.presence(True) or one.presence(True).missing == "broker"
            lease.release()
            assert http.get("/api/leases").json()["count"] == 0
