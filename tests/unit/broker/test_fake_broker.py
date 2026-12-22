# SPDX-License-Identifier: MIT-0
"""``studioforge_tenant.testing.fake_broker`` over real loopback HTTP.

Every body the fake returns goes through :class:`Client`, which validates it against the schemas in
``docs/contracts/broker`` (vt.2) or against the exact vt.1 field set of ``docs/TENANTS.md``; an
answer it has no rule for fails the test. Ports are picked by the system and time is moved with
``advance``.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import socketserver
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

REPO_ROOT = Path(__file__).resolve().parents[3]
SDK_SRC = REPO_ROOT / "packages" / "studioforge-tenant" / "src"
if str(SDK_SRC) not in sys.path:
    sys.path.insert(0, str(SDK_SRC))

from studioforge_tenant.testing import FakeBroker, FakeCard, FakeKey  # noqa: E402
from studioforge_tenant.testing import __main__ as module_entry  # noqa: E402

CONTRACT = REPO_ROOT / "docs" / "contracts" / "broker"
REGISTRY: Registry = Registry().with_resources(
    (
        path.name,
        Resource.from_contents(
            json.loads(path.read_text(encoding="utf-8")), default_specification=DRAFT202012
        ),
    )
    for path in (CONTRACT / "schemas").glob("*.json")
)
ERROR_CODES = {
    row["code"]: row["status"]
    for row in json.loads((CONTRACT / "errors.json").read_text(encoding="utf-8"))["errors"]
}
_VALIDATORS: dict[str, Draft202012Validator] = {}

ASYNC = {"Prefer": "respond-async"}
PROBLEM = {"Accept": "application/problem+json"}
NOTICE = ["preempt_notice"]
SECRET = "whsec_" + base64.b64encode(bytes(range(32))).decode()
TOKENS = {
    "admin": "sk-test-admin-0001",  # scrub-ok: throwaway test key
    "admin2": "sk-test-admin-0002",  # scrub-ok: throwaway test key
    "a": "sk-test-inference-a",  # scrub-ok: throwaway test key
    "b": "sk-test-inference-b",  # scrub-ok: throwaway test key
    "reader": "sk-test-read-only",  # scrub-ok: throwaway test key
}
KEYS = {
    TOKENS["admin"]: FakeKey("k-admin", "admin"),
    TOKENS["admin2"]: FakeKey("k-admin2", "admin"),
    TOKENS["a"]: FakeKey("k-a", "inference", ["tenant-a", "bench"], "tenant-a"),
    TOKENS["b"]: FakeKey("k-b", "inference", ["video-pipeline"], "video-pipeline"),
    TOKENS["reader"]: FakeKey("k-read", "read"),
}

_VT1_FIELDS = """
    id devices holder model_ids reason priority created_at last_activity_at idle_ttl_s idle_s
    expires_at state holder_family kind retry_after_s vacate_registered vacate_requested_at
    vacate_requested_by vacate_deadline vacate_reask_at vacate_delivery vacate_delivery_status
    restored_at instances holder_identity lease_duration_seconds acquire_time renew_time
    lease_transitions allocation lease_id expires_in_s
"""
VT1_LEASE = set(_VT1_FIELDS.split())


def valid(body: Any, schema: str) -> None:
    validator = _VALIDATORS.get(schema)
    if validator is None:
        validator = Draft202012Validator({"$ref": schema}, registry=REGISTRY)
        _VALIDATORS[schema] = validator
    validator.validate(body)


class Client:
    """One caller of one fake. Every answer is checked on the way in."""

    def __init__(self, fake: FakeBroker, key: str | None = None, tenant: str | None = None):
        self.fake = fake
        headers = {}
        if key:
            headers["Authorization"] = f"Bearer {TOKENS.get(key, key)}"
        if tenant:
            headers["X-SF-Client"] = tenant
        self.http = httpx.Client(
            base_url=fake.url, headers=headers, timeout=5.0, trust_env=False, verify=False
        )

    def call(self, method: str, path: str, status: int = 200, **kwargs: Any) -> httpx.Response:
        response = self.http.request(method, path, **kwargs)
        assert response.status_code == status, (method, path, response.text)
        self.check(method, response.url.path, response)
        return response

    def get(self, path: str, status: int = 200, **kwargs: Any) -> Any:
        return self.call("GET", path, status, **kwargs).json()

    def broker(self, method: str, path: str, status: int = 200, **kwargs: Any) -> Any:
        return self.call(method, f"/api/broker/v1/{path}", status, **kwargs).json()

    def acquire(self, status: int = 200, headers: dict[str, str] | None = None, **body: Any) -> Any:
        return self.call("POST", "/api/leases", status, json=body, headers=headers).json()

    def queue(self, **body: Any) -> str:
        """Acquire with queueing, expecting a ticket; returns its id."""
        ticket = self.acquire(202, ASYNC, **body)
        return ticket["name"].removeprefix("requests/")

    def ticket(self, ticket_id: str, **kwargs: Any) -> Any:
        return self.broker("GET", f"requests/{ticket_id}", **kwargs)

    def renew(self, lease_id: str, status: int = 200, **body: Any) -> Any:
        body = body or {"renew_time": "now"}
        return self.call("PATCH", f"/api/leases/{lease_id}", status, json=body).json()

    def release(self, lease_id: str, status: int = 200, **kwargs: Any) -> Any:
        return self.call("DELETE", f"/api/leases/{lease_id}", status, **kwargs).json()

    # -- validation -------------------------------------------------------------

    def check(self, method: str, path: str, response: httpx.Response) -> None:
        if response.status_code == 304:
            return
        body = response.json()
        if response.status_code >= 400:
            self.check_error(response, body)
            return
        if path == "/api/capabilities":
            assert isinstance(body["implemented"]["features"], list)
        elif path.startswith("/api/leases"):
            self.check_leases(method, path, response.status_code, body)
        else:
            self.check_broker(method, path.removeprefix("/api/broker/v1/"), body)

    def check_error(self, response: httpx.Response, body: dict[str, Any]) -> None:
        if body in ({"detail": "Not Found"}, {"detail": "Method Not Allowed"}):
            return
        if response.headers["content-type"] == "application/problem+json":
            valid(body, "problem.schema.json")
            assert body["status"] == response.status_code
            code = body["code"]
        else:
            assert set(body["error"]) <= {"message", "type", "code", "param", "studioforge"}
            assert set(body) <= {"error", "phase", "successor_request"}
            code = body["error"]["code"]
        if code in ERROR_CODES and self.fake.protocol == "vt.2":
            assert ERROR_CODES[code] == response.status_code, code

    def check_lease(self, lease: dict[str, Any]) -> None:
        if self.fake.protocol == "vt.2":
            valid(lease, "lease.schema.json")
            assert set(lease) >= VT1_LEASE
        else:
            assert set(lease) - {"vacate_url", "placement"} == VT1_LEASE
        assert lease["state"] in ("active", "idle", "expiring", "vacating")

    def check_leases(self, method: str, path: str, status: int, body: dict[str, Any]) -> None:
        if status == 202:
            valid(body, "operation.schema.json")
        elif method == "POST" and path == "/api/leases":
            grant = {"lease", "evicted", "adopted", "deprecated_fields"}
            self.check_lease({k: v for k, v in body.items() if k not in grant})
            self.check_lease(body["lease"])
        elif path == "/api/leases":
            assert set(body) == {"leases", "count", "deprecated_fields"}
            assert body["count"] == len(body["leases"])
            for lease in body["leases"]:
                self.check_lease(lease)
        elif method == "DELETE":
            keys = {"released", "unloaded", "kept", "instances_ended"}
            if self.fake.protocol == "vt.2":
                keys.add("successor_request")
            assert set(body) == keys
            self.check_lease(body["released"])
        else:
            self.check_lease(body)

    def check_broker(self, method: str, route: str, body: dict[str, Any]) -> None:
        head, _, tail = route.partition("/")
        single = {"whoami": "whoami", "state": "state", "policy": "policy"}
        if head in single:
            valid(body, f"{single[head]}.schema.json")
        elif head == "requests" and tail:
            valid(body, "operation.schema.json")
        elif head == "requests":
            assert body["count"] == len(body["requests"])
            for ticket in body["requests"]:
                valid(ticket, "operation.schema.json")
        elif head == "presence":
            assert set(body) == {"tenant", "present", "expires_in_s"}
        elif head == "tenants" and tail:
            valid(body, "policy.schema.json#/$defs/tenant_policy")
        elif head == "tenants":
            for row in body["tenants"]:
                valid(row, "policy.schema.json#/$defs/tenant_policy")
        elif head == "keys":
            valid(body, "policy.schema.json#/$defs/key_policy")
        elif head == "overrides" and (tail or method == "POST"):
            valid(body, "override.schema.json")
        elif head == "overrides":
            for row in body["overrides"]:
                valid(row, "override.schema.json")
        elif head == "preemptions":
            valid(body, "lease.schema.json")
        elif head == "audit":
            for row in body["entries"]:
                valid(row, "audit-entry.schema.json")
        else:
            pytest.fail(f"no schema rule for {method} {route}")


@contextmanager
def broker(**kwargs: Any) -> Iterator[FakeBroker]:
    with FakeBroker(**kwargs) as fake:
        yield fake
        assert fake.errors == []
        for ticket in fake.tickets():
            valid(ticket, "operation.schema.json")


@pytest.fixture
def fake() -> Iterator[FakeBroker]:
    with broker() as running:
        yield running


class QuickServer(ThreadingHTTPServer):
    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)  # no name lookup: it is slow on Windows


class Receiver:
    """A tenant's loopback listener for webhooks and vacate calls."""

    def __init__(self, status: int = 200) -> None:
        self.status = status
        self.got: list[tuple[str, dict[str, str], bytes]] = []
        received = self.got
        answer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                data = self.rfile.read(int(self.headers["content-length"]))
                headers = {k.lower(): v for k, v in self.headers.items()}
                received.append((self.path, headers, data))
                self.send_response(answer.status)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args: Any) -> None:
                pass

        self.server = QuickServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/hook"
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()

    def __enter__(self) -> Receiver:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()


def read_events(client: Client, count: int, headers: dict[str, str] | None = None) -> list[dict]:
    """The first ``count`` events of a stream, each validated."""
    events: list[dict] = []
    frame: dict[str, str] = {}
    with client.http.stream("GET", "/api/broker/v1/events", headers=headers) as response:
        assert response.status_code == 200
        assert response.headers["content-type"] == "text/event-stream"
        for line in response.iter_lines():
            if line.startswith(":"):
                continue
            if line:
                name, _, value = line.partition(": ")
                frame[name] = value
                continue
            if not frame:
                continue
            event = json.loads(frame["data"])
            valid(event, "event.schema.json")
            assert (frame["id"], frame["event"]) == (event["id"], event["type"])
            events.append(event)
            frame = {}
            if len(events) == count:
                break
    return events


def short(event: dict) -> str:
    return event["type"].removeprefix("com.laserlloyd.studioforge.")


# -- vt.1 --------------------------------------------------------------------------------


def test_vt1_server_answers_like_one_from_before_the_broker() -> None:
    with broker(protocol="vt.1") as fake:
        client = Client(fake, tenant="video-pipeline")
        features = client.get("/api/capabilities")["implemented"]["features"]
        assert not {"broker_v1", "lease_queue", "lease_preempt"} & set(features)
        for path in ("whoami", "state", "events", "requests", "policy"):
            assert client.get(f"/api/broker/v1/{path}", 404) == {"detail": "Not Found"}

        lease = client.acquire(
            holder="video-pipeline", devices=[0], queue=True, client_capabilities=NOTICE
        )
        assert (lease["priority"], lease["idle_ttl_s"], lease["expires_in_s"]) == (3, 3600.0, 3600)
        # Prefer and queue mean nothing: a held card is the vt.1 conflict.
        refused = client.acquire(
            409, {**ASYNC, **PROBLEM}, holder="chat-app", devices=[0], priority=1
        )
        assert refused["error"]["code"] == "lease_conflict"
        assert refused["error"]["studioforge"]["code"] == "lease_conflict"
        same = client.acquire(409, holder="bench", devices=[0], priority=3)
        assert same["error"]["studioforge"]["code"] == "lease_outranked"

        auto = client.acquire(holder="bench", devices="auto", count=2)
        assert auto["placement"]["mode"] == "auto" and auto["devices"] == [2, 3]
        assert client.acquire(400, holder="x", devices=[1], prefer=[1])["error"]["param"]
        assert client.acquire(400, holder="x", exclusive=False)["error"]["code"] == "unsupported"

        assert client.get("/api/leases")["count"] == 2
        client.renew(lease["id"])
        bad = client.renew(lease["id"], 400, renew_time="now", priority=1)
        assert bad["error"]["param"] == "priority"
        client.renew(lease["id"], 400, checkpoint=True)
        touched = client.call("POST", f"/api/leases/{lease['id']}/touch")
        assert "deprecation" in touched.headers
        client.call("GET", f"/api/leases/{lease['id']}", 405)
        client.release(lease["id"])
        assert client.release(lease["id"], 404)["error"]["code"] == "lease_not_found"


def test_vt1_vacate_is_asked_once_and_the_token_is_not_kept() -> None:
    token = "vacate-token-for-this-test"  # scrub-ok: throwaway
    with broker(protocol="vt.1") as fake, Receiver() as receiver:
        client = Client(fake)
        lease = client.acquire(
            holder="video-pipeline", devices=[0], vacate_url=receiver.url, vacate_token=token
        )
        for _ in range(2):
            refused = client.acquire(409, holder="chat-app", devices=[0], priority=1)
            assert refused["error"]["code"] == "lease_vacating"
        fake.wait_for(lambda: receiver.got)
        path, headers, body = receiver.got[0]
        assert headers["x-sf-vacate-token"] == token and headers["x-sf-lease-id"] == lease["id"]
        assert json.loads(body)["requester_priority"] == 1
        assert len(receiver.got) == 1
        assert client.get("/api/leases")["leases"][0]["state"] == "vacating"
        assert token not in repr(fake.calls)


# -- vt.2: grants, queue, claims -----------------------------------------------------------


def test_capabilities_and_the_direct_grant(fake: FakeBroker) -> None:
    client = Client(fake, tenant="video-pipeline")
    features = client.get("/api/capabilities")["implemented"]["features"]
    assert {"broker_v1", "lease_queue", "lease_preempt"} <= set(features)

    reply = client.call(
        "POST", "/api/leases", json={"queue": True, "priority": 1, "nonsense": 1}, headers=ASYNC
    )
    lease = reply.json()
    assert reply.headers["preference-applied"] == "respond-async"
    assert (lease["phase"], lease["claim_in_s"], lease["protocol"]) == ("active", None, "vt.2")
    assert lease["preempt_mode"] == "ask" and lease["priority"] == 1
    assert lease["warnings"] == ["unknown field ignored: nonsense"]
    assert fake.tickets() == []

    old = client.acquire(holder="video-pipeline", devices=[1])
    assert (old["protocol"], old["priority"], old["priority_clamped_by"]) == ("vt.1", 3, None)
    held = client.acquire(409, holder="chat-app", devices=[1], priority=1)
    assert held["error"]["code"] == "lease_conflict"
    problem = client.acquire(409, PROBLEM, holder="chat-app", devices=[1])
    assert problem["code"] == "lease_conflict" and problem["error"]["code"] == "lease_conflict"
    assert client.get(f"/api/leases/{lease['id']}")["devices"] == lease["devices"]


def test_a_queued_request_is_granted_and_claimed(fake: FakeBroker) -> None:
    held = fake.hold([0, 1, 2, 3], priority=1)
    client = Client(fake, tenant="video-pipeline")
    response = client.call("POST", "/api/leases", 202, json={"count": 2}, headers=ASYNC)
    ticket = response.json()
    name = ticket["name"]
    assert response.headers["location"] == f"/api/broker/v1/{name}"
    assert int(response.headers["retry-after"]) >= 1
    assert ticket["metadata"]["position"] == 1 and ticket["metadata"]["priority"] == 2
    assert ticket["metadata"]["blocked_by"][0]["code"] == "held"
    assert client.broker("GET", "requests")["count"] == 1

    fake.end(held)
    done = client.ticket(name.split("/")[1])
    lease = done["response"]["lease"]
    assert done["done"] and lease["phase"] == "pending_claim" and 59 < lease["claim_in_s"] <= 60
    assert client.renew(lease["id"])["phase"] == "active"


def test_long_poll_answers_as_soon_as_the_ticket_changes(fake: FakeBroker) -> None:
    held = fake.hold([0, 1, 2, 3])
    client = Client(fake, tenant="tenant-a")
    ticket = client.queue(devices=[0])
    timer = threading.Timer(0.15, fake.end, [held])
    timer.start()
    started = time.monotonic()
    done = client.ticket(ticket, params={"wait": 4})
    timer.join()
    assert done["done"] and time.monotonic() - started < 3

    other = Client(fake, tenant="chat-app")
    again = other.acquire(202, {"Prefer": "respond-async, wait=0.1"}, devices=[0], priority=3)
    assert again["done"] is False


def test_an_unclaimed_grant_is_requeued_once(fake: FakeBroker) -> None:
    held = fake.hold([0, 1, 2, 3])
    client = Client(fake, tenant="tenant-a")
    first = client.queue(devices=[0])
    created = client.ticket(first)["metadata"]["created_at"]
    fake.end(held)
    lease = client.ticket(first)["response"]["lease"]
    fake.advance(61)
    gone = client.get(f"/api/leases/{lease['id']}")
    assert (gone["phase"], gone["end_reason"]) == ("expired", "claim_missed")
    second = client.ticket(gone["successor_request"])
    assert second["metadata"]["created_at"] == created
    assert second["metadata"]["predecessor_lease"] == lease["id"]
    renewal = client.renew(lease["id"], 404)
    assert renewal["successor_request"] == gone["successor_request"]
    fake.advance(61)
    assert (
        client.get(f"/api/leases/{second['response']['lease']['id']}")["successor_request"] is None
    )
    assert client.broker("GET", "requests")["count"] == 0


def test_queueing_refusals(fake: FakeBroker) -> None:
    client = Client(fake, tenant="tenant-a")
    assert client.acquire(422, ASYNC, count=5)["error"]["code"] == "unsatisfiable"
    claims = [{"count": 3, "class_key": "sm_120-32g"}]
    assert client.acquire(422, ASYNC, claims=claims)["error"]["code"] == "unsatisfiable"

    mine = client.acquire(200, ASYNC, devices=[0], job_id="one")
    fake.hold([1])
    refused = client.acquire(409, {**ASYNC, **PROBLEM}, devices=[1], job_id="one")
    assert refused["code"] == "would_hold_and_wait"
    client.queue(devices=[1], job_id="two")

    fake.set_queue_writable(False)
    other = Client(fake, tenant="chat-app")
    assert other.acquire(503, ASYNC, devices=[1])["error"]["code"] == "queue_unavailable"
    other.acquire(200, ASYNC, devices=[2])  # no place in a queue is needed
    fake.set_queue_writable(True)

    policy = client.broker("GET", "policy")
    client.broker("PUT", "policy", json={**policy, "settings": {"queue_per_tenant": 1}})
    full = client.call("POST", "/api/leases", 429, json={"devices": [1], "queue": True})
    assert full.json()["error"]["code"] == "queue_limit" and full.headers["retry-after"]
    client.release(mine["id"])


def test_optional_claims_never_delay_a_grant(fake: FakeBroker) -> None:
    fake.hold([2, 3])
    claims = [
        {"name": "main", "count": 2, "class_key": "sm_120-32g"},
        {"name": "extra", "count": 1, "optional": True},
    ]
    lease = Client(fake).acquire(200, ASYNC, claims=claims)
    assert lease["devices"] == [0, 1] and lease["placement"]["missing"] == ["extra"]


# -- vt.2: preemption ----------------------------------------------------------------------


def test_preemption_notice_grace_successor(fake: FakeBroker) -> None:
    bench = Client(fake, tenant="bench")
    holder = bench.acquire(
        200,
        ASYNC,
        devices=[0, 1, 2, 3],
        client_capabilities=NOTICE,
        termination_grace_period_seconds=30,
    )
    asked_at = holder["acquire_time"]
    assert holder["preempt_mode"] == "requeue"
    chat = Client(fake, tenant="chat-app")
    ticket = chat.queue(devices=[0])
    assert chat.ticket(ticket)["metadata"]["phase"] == "preparing"
    state = chat.broker("GET", "state")
    assert state["devices"][0]["set_aside_for"] == ticket

    notified = bench.renew(holder["id"])
    notice = notified["preemption"]
    assert (notified["phase"], notified["state"]) == ("preempting", "vacating")
    assert notice["at_deadline"] == "forced" and notice["reason_code"] == "higher_priority"
    assert 29 < notice["deadline_in_s"] <= 30 and notice["by_priority"] == 1

    fake.advance(31)
    assert chat.ticket(ticket)["response"]["lease"]["devices"] == [0]
    ended = bench.call("PATCH", f"/api/leases/{holder['id']}", 503, json={"renew_time": 1})
    assert ended.headers["retry-after"]
    assert ended.json()["error"]["code"] == "preempted"
    successor = ended.json()["successor_request"]
    assert bench.get(f"/api/leases/{holder['id']}")["phase"] == "preempted"
    waiting = bench.ticket(successor)
    assert waiting["metadata"]["created_at"] == pytest.approx(asked_at, abs=0.5)
    assert not waiting["done"]
    assert bench.release(holder["id"], 404)["error"]["code"] == "lease_not_found"


def test_only_a_strictly_worse_opted_in_lease_is_cut(fake: FakeBroker) -> None:
    uncut = fake.hold([0, 1], priority=3)
    equal = fake.hold([2, 3], priority=1, cuttable=True)
    client = Client(fake, tenant="chat-app")
    ticket = client.queue(count=1)
    assert client.ticket(ticket)["metadata"]["phase"] == "queued"
    assert fake.lease(uncut)["preemption"] is None and fake.lease(equal)["preemption"] is None
    client.broker("POST", "preemptions", 409, json={"lease_id": uncut})


def test_minimum_runtime_protects_from_all_but_class_1(fake: FakeBroker) -> None:
    held = fake.hold([0, 1, 2, 3], priority=3, cuttable=True)
    client = Client(fake, tenant="video-pipeline")
    client.queue(count=1)
    assert fake.lease(held)["preemption"] is None
    fake.advance(121)
    assert fake.lease(held)["preemption"]["by_priority"] == 2


def test_guard_and_checkpoint(fake: FakeBroker) -> None:
    render = Client(fake, tenant="video-pipeline")
    lease = render.acquire(200, ASYNC, devices=[0, 1, 2, 3], client_capabilities=NOTICE)
    guarded = render.renew(lease["id"], renew_time=1, no_preempt_for_s=3600)
    assert 3599 < guarded["no_preempt_in_s"] <= 3600
    too_soon = render.renew(lease["id"], 400, no_preempt_for_s=60)
    assert too_soon["error"]["code"] == "no_preempt_too_long"

    chat = Client(fake, tenant="chat-app")
    ticket = chat.queue(devices=[0])
    assert chat.ticket(ticket)["metadata"]["blocked_by"][0]["code"] == "guarded"
    assert render.renew(lease["id"])["preemption"] is None
    assert render.renew(lease["id"], checkpoint=True)["preemption"]["devices"] == [0, 1, 2, 3]

    low = Client(fake, tenant="tenant-a")
    other = low.acquire(202, ASYNC, devices=[1], priority=3)
    assert other["metadata"]["priority"] == 3
    fake.end(lease["id"])
    third = low.ticket(other["name"].split("/")[1])["response"]["lease"]
    refused = low.renew(third["id"], 403, no_preempt_for_s=60)
    assert refused["error"]["code"] == "priority_not_allowed"


def test_shrink_gives_back_some_cards(fake: FakeBroker) -> None:
    render = Client(fake, tenant="video-pipeline")
    lease = render.acquire(
        200, ASYNC, devices=[0, 1, 2, 3], client_capabilities=["preempt_notice", "shrink"]
    )
    chat = Client(fake, tenant="chat-app")
    ticket = chat.queue(count=1)
    fake.advance(1)
    notice = render.renew(lease["id"])["preemption"]
    assert len(notice["devices"]) == 1
    render.renew(lease["id"], 400, release_devices=[0, 1, 2, 3])
    after = render.renew(lease["id"], renew_time="now", release_devices=notice["devices"])
    assert after["preemption"] is None and after["phase"] == "active" and len(after["devices"]) == 3
    assert chat.ticket(ticket)["response"]["lease"]["devices"] == notice["devices"]


def test_the_test_controls_preempt_and_memory(fake: FakeBroker) -> None:
    client = Client(fake, tenant="tenant-a")
    lease = client.acquire(200, ASYNC, devices=[0], client_capabilities=NOTICE, host_memory_gib=40)
    fake.preempt(lease["id"], reason_code="term_ended", by_priority=None, grace_s=5)
    notice = client.renew(lease["id"])["preemption"]
    assert notice["reason_code"] == "term_ended" and 4 < notice["deadline_in_s"] <= 5
    assert notice["at_deadline"] == "asked"
    fake.advance(6)  # a term stays until the holder hands over
    kept = client.renew(lease["id"])
    assert (kept["phase"], kept["preemption"]["deadline_in_s"]) == ("preempting", 0)
    left = client.release(lease["id"], params={"requeue": "false"})  # no successor to compete
    assert left["released"]["end_reason"] == "preempted"

    big = client.acquire(200, ASYNC, devices=[1], client_capabilities=NOTICE, host_memory_gib=40)
    fake.set_host_memory(4)
    critical = client.renew(big["id"])["preemption"]
    assert (critical["resource"], critical["reason_code"]) == ("host_memory", "host_memory")


@pytest.mark.parametrize("code", ["held", "reserved", "occupied", "probe_unhealthy", "host_memory"])
def test_blocked_by(fake: FakeBroker, code: str) -> None:
    client = Client(fake, tenant="tenant-a")
    if code == "held":
        fake.hold([0])
    elif code == "reserved":
        client.broker(
            "POST",
            "overrides",
            201,
            json={"kind": "reserve_devices", "devices": [0], "tenant": "owner"},
        )
    elif code == "occupied":
        fake.set_occupied(0, 20)
    elif code == "probe_unhealthy":
        fake.set_probe_healthy(False)
    else:
        fake.set_host_memory(20)
    ticket = client.queue(devices=[0], host_memory_gib=8)
    assert [b["code"] for b in client.ticket(ticket)["metadata"]["blocked_by"]] == [code]
    state = client.broker("GET", "state")
    statuses = {"held": "leased", "reserved": "reserved", "occupied": "occupied"}
    expected = "unknown" if code == "probe_unhealthy" else statuses.get(code, "free")
    assert state["devices"][0]["status"] == expected
    assert state["ready"] is (code != "probe_unhealthy")
    assert state["requests"][0]["id"] == ticket


def test_state_has_an_etag(fake: FakeBroker) -> None:
    client = Client(fake)
    first = client.call("GET", "/api/broker/v1/state")
    tag = {"If-None-Match": first.headers["etag"]}
    client.call("GET", "/api/broker/v1/state", 304, headers=tag)
    fake.set_occupied(3, 2)
    changed = client.call("GET", "/api/broker/v1/state", headers=tag).json()
    assert changed["unleased"] == [{"device": 3, "gib": 2.0, "attributed": False}]
    fake.clear_occupied(3)
    assert client.broker("GET", "state")["devices"][3]["occupied"] is None


# -- leaving, notices, occupied cards --------------------------------------------------------


@pytest.mark.parametrize(
    ("noticed", "params", "reason", "queued"),
    [
        (True, None, "preempted", True),
        (True, {"requeue": "false"}, "preempted", False),
        (False, None, "released", False),
        (False, {"requeue": "true"}, "yielded", True),
    ],
)
def test_delete_during_and_outside_a_notice(
    fake: FakeBroker,
    noticed: bool,
    params: dict[str, str] | None,
    reason: str,
    queued: bool,
) -> None:
    client = Client(fake, tenant="tenant-a")
    lease = client.acquire(200, ASYNC, devices=[0], client_capabilities=NOTICE)
    if noticed:
        fake.preempt(lease["id"])
    reply = client.release(lease["id"], params=params)
    gone = reply["released"]
    assert gone["end_reason"] == reason and gone["preemption"] is None
    assert gone["phase"] == ("preempted" if noticed else "released")
    successor = reply["successor_request"]
    assert bool(successor) is queued and gone["successor_request"] == successor
    if successor:
        assert successor.startswith("rq_")
        metadata = client.ticket(successor)["metadata"]
        assert metadata["created_at"] == pytest.approx(lease["acquire_time"], abs=0.5)


def test_a_held_lease_never_gets_a_successor(fake: FakeBroker) -> None:
    first = fake.hold([0], cuttable=True)
    assert fake.preempt(first, vanish=True) is None
    second = fake.hold([0], cuttable=True)
    fake.preempt(second, grace_s=5)
    fake.advance(6)
    for lease_id in (first, second):
        gone = fake.lease(lease_id)
        assert (gone["phase"], gone["successor_request"]) == ("preempted", None)
    assert fake.tickets() == []


def test_an_asked_vt1_window_is_a_notice_until_it_lapses(fake: FakeBroker) -> None:
    holder = Client(fake, tenant="video-pipeline")
    with Receiver() as receiver:
        lease = holder.acquire(
            holder="video-pipeline",
            devices=[0, 1, 2, 3],
            vacate_url=receiver.url,
            vacate_token="vacate-token",  # scrub-ok: throwaway
        )
        Client(fake, tenant="chat-app").queue(devices=[0])
        fake.wait_for(lambda: receiver.got)
        asked = holder.get(f"/api/leases/{lease['id']}")
        assert (asked["phase"], asked["state"]) == ("preempting", "vacating")
        assert asked["preemption"]["at_deadline"] == "asked"
        fake.advance(181)
        after = holder.get(f"/api/leases/{lease['id']}")
        assert (after["phase"], after["preemption"]) == ("active", None)


def test_a_named_pid_makes_an_occupied_card_free_for_its_program(fake: FakeBroker) -> None:
    fake.set_occupied(0, 30, pid=4321)
    client = Client(fake, tenant="tenant-a")
    ticket = client.queue(devices=[0], usage={"pids": [1]})
    assert client.ticket(ticket)["metadata"]["blocked_by"][0]["code"] == "occupied"
    client.broker("DELETE", f"requests/{ticket}")
    lease = client.acquire(200, ASYNC, devices=[0], usage={"pids": [4321]})
    card = client.broker("GET", "state")["devices"][0]
    assert (card["status"], card["occupied"]) == ("leased", None)
    client.release(lease["id"])
    assert client.broker("GET", "state")["devices"][0]["status"] == "occupied"


def test_vt1_callers_and_the_two_settings(fake: FakeBroker) -> None:
    client = Client(fake, tenant="tenant-a")
    fake.set_occupied(0, 30)
    refused = client.acquire(409, devices=[0])
    assert refused["error"]["code"] == "lease_conflict"
    assert refused["error"]["studioforge"]["code"] == "occupied"
    assert client.acquire(holder="x", devices=[1], priority=1)["priority"] == 1
    admin = Client(fake)
    policy = admin.broker("GET", "policy")
    settings = {"clamp_vt1": True, "vt1_refuse_occupied": False}
    admin.broker("PUT", "policy", json={**policy, "settings": settings})
    assert client.acquire(holder="x", devices=[0])["priority"] == 3
    clamped = Client(fake, tenant="bench").acquire(holder="x", devices=[2], priority=1)
    assert (clamped["priority"], clamped["priority_clamped_by"]) == (2, "tenant_ceiling")
    # One vt.2 field is enough to be treated as vt.2: the tenant's default, not vt.1's 3.
    aware = Client(fake, tenant="video-pipeline").acquire(devices=[3], job_id="j1")
    assert (aware["protocol"], aware["priority"]) == ("vt.2", 2)


def test_a_secret_in_the_query_is_refused(fake: FakeBroker) -> None:
    refused = Client(fake).broker("GET", "state?secret=abc", 400)
    assert refused["code"] == "credential_in_query"
    assert "abc" not in repr(fake.calls)


def test_a_stream_speaks_as_soon_as_it_opens(fake: FakeBroker) -> None:
    with Client(fake).http.stream("GET", "/api/broker/v1/events") as response:
        assert next(response.iter_lines()).startswith(":")


# -- time ------------------------------------------------------------------------------------


def test_speed_divides_durations_and_reports_real_seconds() -> None:
    with broker(speed=600) as fake:
        client = Client(fake, tenant="tenant-a")
        lease = client.acquire(200, ASYNC, devices=[0], idle_ttl_s=120)
        assert lease["idle_ttl_s"] == 120 and lease["lease_duration_seconds"] == 120
        gone = fake.wait_for(lambda: fake.lease(lease["id"])["phase"] == "expired", 2)
        assert gone and fake.lease(lease["id"])["end_reason"] == "ttl_expired"
        fake.hold([0])
        ticket = client.queue(devices=[0], max_wait_s=60)
        assert client.ticket(ticket)["metadata"]["expires_in_s"] <= 0.1
        fake.wait_for(lambda: fake.tickets()[0]["done"], 2)
        assert client.ticket(ticket)["error"]["code"] == "request_expired"


def test_a_ticket_nobody_asks_about_expires(fake: FakeBroker) -> None:
    fake.hold([0])
    client = Client(fake, tenant="tenant-a")
    ticket = client.queue(devices=[0])
    fake.advance(901)
    assert client.ticket(ticket)["metadata"]["phase"] == "expired"


# -- keys and priorities ---------------------------------------------------------------------


def test_keys_missing_invalid_too_weak_and_not_yours() -> None:
    with broker(keys=KEYS) as fake:
        nobody = Client(fake)
        assert nobody.broker("GET", "whoami", 401)["code"] == "missing_api_key"
        assert Client(fake, "sk-test-unknown").broker("GET", "whoami", 401)["code"] == (
            "invalid_api_key"
        )
        nobody.get("/api/capabilities", 401)
        nobody.get("/api/capabilities?brief=true")
        reader = Client(fake, "reader")
        assert reader.acquire(403, devices=[0])["error"]["code"] == "permission_denied"
        assert reader.broker("GET", "policy", 403)["code"] == "permission_denied"
        in_url = nobody.broker("GET", f"state?api_key={TOKENS['admin']}", 400)
        assert in_url["code"] == "credential_in_query"

        a, b = Client(fake, "a"), Client(fake, "b")
        old = a.acquire(holder="tenant-a", devices=[0])
        new = a.acquire(200, ASYNC, devices=[1], job_id="secretjob", label="mine")
        assert b.renew(old["id"], 403)["error"]["code"] == "permission_denied"
        assert b.renew(new["id"], 403)["error"]["code"] == "not_your_lease"
        theirs = b.get(f"/api/leases/{new['id']}")
        assert theirs["job_id"] is None and theirs["tenant"] == "tenant-a"
        rows = b.broker("GET", "state")["leases"]
        assert all(not r["mine"] and r["job_id"] is None and r["label"] is None for r in rows)
        fake.hold([2, 3])
        ticket = Client(fake, "a", tenant="bench").queue(devices=[2])
        assert b.broker("DELETE", f"requests/{ticket}", 403)["code"] == "not_your_lease"
        assert a.broker("DELETE", f"requests/{ticket}")["metadata"]["phase"] == "cancelled"
        assert a.broker("DELETE", f"requests/{ticket}")["error"]["code"] == "request_cancelled"

        text = repr(fake.calls) + repr(fake) + repr(vars(fake))
        assert not any(token in text for token in TOKENS.values())
        assert fake.calls[-1].headers["authorization"] == "<redacted>"


def test_priority_clamps_presence_and_whoami() -> None:
    with broker(keys=KEYS) as fake:
        a, admin = Client(fake, "a"), Client(fake, "admin")
        me = a.broker("GET", "whoami", headers={"X-SF-Client": "chat-app"})
        assert me["tenant"] == "tenant-a"  # a label the key does not allow counts as the default
        assert me["authenticated"] and me["scopes"] == ["read", "inference"]
        assert me["may"] == {"read_state": True, "take_leases": True, "change_policy": False}
        bench = a.acquire(200, ASYNC, devices=[0], priority=1)
        assert (bench["priority"], bench["priority_requested"]) == (1, 1)

        capped = a.acquire(200, {**ASYNC, "X-SF-Client": "bench"}, devices=[1], priority=1)
        assert (capped["priority"], capped["priority_clamped_by"]) == (2, "tenant_ceiling")

        row = {"key_id": "k-a", "tenants": ["tenant-a"], "default_tenant": "tenant-a"}
        admin.broker("PUT", "keys/k-a/policy", json={**row, "priority_ceiling": 3})
        low = a.acquire(200, ASYNC, devices=[2], priority=1)
        assert (low["priority"], low["priority_clamped_by"]) == (3, "key_ceiling")
        assert admin.broker("GET", "keys/k-b/policy")["default_tenant"] == "video-pipeline"
        assert admin.broker("GET", "keys/none/policy", 404)["code"] == "key_not_found"

        patch = {"presence_rule": True}
        admin.broker("PATCH", "tenants/video-pipeline", json=patch)
        b = Client(fake, "b")
        away = b.acquire(200, ASYNC, devices=[3])
        assert (away["priority"], away["priority_clamped_by"]) == (3, "presence")
        assert b.broker("PUT", "presence", json={"present": True})["expires_in_s"] == 90
        assert b.get(f"/api/leases/{away['id']}")["priority"] == 2
        fake.advance(301)
        assert b.get(f"/api/leases/{away['id']}")["priority"] == 3


# -- idempotency -----------------------------------------------------------------------------


def test_idempotency(fake: FakeBroker) -> None:
    client = Client(fake, tenant="tenant-a")
    headers = {**ASYNC, "Idempotency-Key": '"one"'}
    first = client.acquire(200, headers, devices=[0])
    assert client.acquire(200, headers, devices=[0]) == first
    other = client.acquire(422, headers, devices=[1])
    assert other["error"]["code"] == "idempotency_mismatch"

    fake.hold([1])
    queued = {**ASYNC, "Idempotency-Key": '"two"'}
    body = {"devices": [1], "job_id": "x"}
    other_tenant = Client(fake, tenant="chat-app")
    ticket = other_tenant.acquire(202, queued, **body)
    assert other_tenant.acquire(202, queued, **body) == ticket
    assert len(fake.tickets()) == 1

    override = {"kind": "reserve_devices", "devices": [2], "tenant": None}
    key = {"Idempotency-Key": '"three"'}
    made = client.broker("POST", "overrides", 201, json=override, headers=key)
    assert client.broker("POST", "overrides", 201, json=override, headers=key) == made


# -- owner controls ----------------------------------------------------------------------------


def test_reservations_and_not_your_override() -> None:
    with broker(keys=KEYS) as fake:
        one, two = Client(fake, "admin"), Client(fake, "admin2")
        body = {"kind": "reserve_devices", "devices": [2, 3], "tenant": "owner", "preempt": True}
        assert one.broker("POST", "overrides", 400, json=body)["param"] == "until"
        holder = Client(fake, "a").acquire(200, ASYNC, devices=[2], client_capabilities=NOTICE)
        stuck = fake.hold([3])
        body |= {"until": time.time() + 3600, "client_ref": "lend-1"}
        made = one.broker("POST", "overrides", 201, json=body)
        assert made["origin"] == "key" and made["waiting_for"] == [holder["id"], stuck]
        assert fake.lease(holder["id"])["preemption"]["reason_code"] == "reservation"
        assert fake.lease(stuck)["preemption"]["at_deadline"] == "asked"
        assert two.broker("POST", "overrides", 409, json=body)["code"] == "override_conflict"
        refused = two.broker("DELETE", f"overrides/{made['id']}", 403)
        assert refused["code"] == "not_your_override"
        assert two.broker("GET", "overrides")["overrides"][0]["mine"] is False
        fake.advance(46)
        assert fake.lease(holder["id"])["phase"] == "preempted"
        assert fake.lease(stuck)["phase"] == "active"
        one.broker("DELETE", f"overrides/{made['id']}")
        assert one.broker("DELETE", f"overrides/{made['id']}", 404)["code"] == "override_not_found"
        actions = [e["action"] for e in one.broker("GET", "audit")["entries"]]
        assert actions == ["broker.override_cleared", "broker.override_set"]


def test_policy_overrides_and_preemption_by_hand(fake: FakeBroker) -> None:
    admin = Client(fake)
    policy = admin.broker("GET", "policy")
    wrong = {**policy, "tenants": [{"name": "tenant-a", "default_priority": 4}]}
    assert admin.broker("PUT", "policy", 400, json=wrong)["code"] == "invalid_policy"
    assert admin.broker("GET", "policy") == policy
    assert admin.broker("GET", "tenants")["count"] == 4
    added = admin.broker("PATCH", "tenants/newcomer", json={"priority_ceiling": 2})
    assert added == {"name": "newcomer", "priority_ceiling": 2}
    assert admin.broker("GET", "tenants")["count"] == 5
    bad = admin.broker("PATCH", "tenants/Not-Allowed", 400, json={"presence_rule": True})
    assert bad["code"] == "invalid_policy"
    admin.broker("PATCH", "tenants/tenant-a", 400, json={"name": "x"})

    lease = admin.acquire(200, ASYNC, devices=[0], client_capabilities=NOTICE)
    forced = {"lease_id": lease["id"], "force_uncuttable": True}
    assert admin.broker("POST", "preemptions", 403, json=forced)["code"] == "owner_session_required"
    given = admin.broker("POST", "preemptions", 202, json={"lease_id": lease["id"]})
    assert given["preemption"]["reason_code"] == "manual"
    admin.broker("POST", "preemptions", 404, json={"lease_id": "nothing"})

    fake.hold([1, 2, 3], priority=1, cuttable=True)
    low = Client(fake, tenant="tenant-a")
    ticket = low.queue(devices=[1], priority=3)
    assert low.broker("PATCH", f"requests/{ticket}", json={"priority": 2})["metadata"]["phase"] == (
        "queued"
    )
    boost = {"kind": "outrank_all", "target": {"request_id": ticket}}
    admin.broker("POST", "overrides", 201, json=boost)
    assert low.ticket(ticket)["metadata"]["phase"] == "preparing"
    paused = {"kind": "pause_tenant", "target": {"tenant": "chat-app"}}
    admin.broker("POST", "overrides", 201, json=paused)
    chat = Client(fake, tenant="chat-app")
    waiting = chat.queue(devices=[2])
    assert chat.ticket(waiting)["metadata"]["blocked_by"][0]["code"] == "tenant_paused"


# -- events, webhooks, restarts ------------------------------------------------------------


def test_events_resume_from_last_event_id_and_ask_for_a_sync(fake: FakeBroker) -> None:
    client = Client(fake, tenant="tenant-a")
    lease = client.acquire(200, ASYNC, devices=[0])
    client.release(lease["id"])
    events = read_events(client, 2, {"Last-Event-ID": "0"})
    assert [short(e) for e in events] == ["lease.granted", "lease.released"]
    resumed = read_events(client, 1, {"Last-Event-ID": events[0]["id"]})
    assert resumed == events[1:]

    assert [short(e) for e in read_events(client, 1, {"Last-Event-ID": "99"})] == ["sync.required"]
    fake.advance(86500)
    fake.set_occupied(1, 4)
    fake.clear_occupied(1)
    late = read_events(client, 1, {"Last-Event-ID": "1"})
    assert [short(e) for e in late] == ["sync.required"]


def test_a_live_stream_hears_a_notice(fake: FakeBroker) -> None:
    held = fake.hold([0], cuttable=True)
    timer = threading.Timer(0.15, fake.preempt, [held])
    timer.start()
    events = read_events(Client(fake), 1)
    timer.join()
    assert short(events[0]) == "lease.preempt_notice"
    assert events[0]["data"]["lease_id"] == held


def test_stream_limit() -> None:
    policy = {
        "schema": "studioforge.broker.policy/v1",
        "tenants": [],
        "settings": {"event_streams": 0},
    }
    with broker(policy=policy) as fake:
        assert Client(fake).broker("GET", "events", 429)["code"] == "stream_limit"


def test_webhooks_are_signed_and_410_ends_them(fake: FakeBroker) -> None:
    client = Client(fake, tenant="tenant-a")
    far = {"url": "http://192.0.2.1/x", "secret": SECRET}
    assert client.acquire(400, ASYNC, callback=far)["error"]["code"] == "callback_refused"
    with Receiver() as receiver:
        callback = {"url": receiver.url, "secret": SECRET}
        lease = client.acquire(200, ASYNC, devices=[0], callback=callback)
        fake.wait_for(lambda: receiver.got)
        _, headers, body = receiver.got[0]
        valid(json.loads(body), "event.schema.json")
        signed = f"{headers['webhook-id']}.{headers['webhook-timestamp']}.".encode() + body
        mac = hmac.new(bytes(range(32)), signed, hashlib.sha256).digest()
        assert headers["webhook-signature"] == "v1," + base64.b64encode(mac).decode()
        assert abs(time.time() - int(headers["webhook-timestamp"])) < 30
        receiver.status = 410
        client.release(lease["id"])
        fake.wait_for(lambda: len(receiver.got) == 2)
        assert SECRET not in repr(fake.calls)
        assert fake.calls[-2].body["callback"]["secret"] == "<redacted>"


def test_restart_keeps_tickets_and_event_ids(fake: FakeBroker) -> None:
    client = Client(fake, tenant="tenant-a")
    lease = client.acquire(200, ASYNC, devices=[0], client_capabilities=NOTICE)
    fake.hold([1, 2, 3])
    other = Client(fake, tenant="video-pipeline")
    ticket = other.queue(devices=[1])
    fake.preempt(lease["id"])
    fake.advance(40)
    before = read_events(client, 3, {"Last-Event-ID": "0"})
    fake.restart()
    after = client.renew(lease["id"])
    assert after["epoch"] == 2 and after["restored_at"]
    assert after["preemption"]["deadline_in_s"] > 44  # the notice starts again
    assert other.ticket(ticket)["metadata"]["phase"] == "queued"
    client.release(lease["id"], params={"requeue": "false"})
    last = before[-1]["id"]
    assert int(read_events(client, 1, {"Last-Event-ID": last})[0]["id"]) > int(last)

    cut = fake.hold([0], cuttable=True)
    chat = Client(fake, tenant="chat-app")
    waiting = chat.queue(devices=[0])
    assert chat.ticket(waiting)["metadata"]["blocked_by"][0]["code"] == "settling"
    assert fake.lease(cut)["preemption"] is None
    fake.advance(121)
    assert fake.lease(cut)["preemption"]


def test_go_down_and_come_up(fake: FakeBroker) -> None:
    client = Client(fake)
    client.get("/api/capabilities")
    url = fake.url
    fake.go_down()
    for _ in range(2):
        with pytest.raises(httpx.TransportError):
            client.http.get("/api/capabilities")
    fake.come_up()
    assert fake.url == url
    client.get("/api/capabilities")


def test_custom_cards_and_bad_arguments() -> None:
    with broker(cards=[FakeCard(5, "tiny-8g", 8.0)]) as fake:
        lease = Client(fake).acquire(holder="x")
        assert lease["devices"] == [5]
        with pytest.raises(ValueError):
            fake.hold([5])
        with pytest.raises(TimeoutError):
            fake.wait_for(lambda: False, 0.05)
    for wrong in ({"protocol": "vt.3"}, {"speed": 0}, {"policy": {"schema": "no"}}):
        with pytest.raises(ValueError):
            FakeBroker(**wrong)


def test_the_module_serves_on_a_free_port_until_ctrl_c(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[list[str]] = []

    def one_request_then_ctrl_c(_seconds: float) -> None:
        url = re.search(r"http://127\.0\.0\.1:\d+", capsys.readouterr().out)
        assert url
        answer = httpx.get(f"{url[0]}/api/capabilities", trust_env=False, verify=False)
        seen.append(answer.json()["implemented"]["features"])
        raise KeyboardInterrupt

    stub = SimpleNamespace(sleep=one_request_then_ctrl_c)
    monkeypatch.setattr(module_entry, "time", stub)
    assert module_entry.main(["--port", "0", "--protocol", "vt.1"]) == 0
    assert seen and "lease_queue" not in seen[0]
