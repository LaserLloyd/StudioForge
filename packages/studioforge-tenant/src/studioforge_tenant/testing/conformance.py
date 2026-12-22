# SPDX-License-Identifier: MIT-0
"""Black-box conformance suite for the ``vt.2`` broker contract (docs/BROKER.md section 15).

It talks HTTP only and needs no test hooks. It **replaces the policy** and takes every
card, so it must never be pointed at a server that is in use::

    python -m studioforge_tenant.testing.conformance \\
        --url http://127.0.0.1:<port> --allow-policy-reset [--json]

The keys come from ``BROKER_TEST_ADMIN_KEY``, ``BROKER_TEST_KEY_A`` and
``BROKER_TEST_KEY_B``, never from arguments, and are never printed. A second admin key in
``BROKER_TEST_ADMIN_KEY_2`` is optional: without it the check that needs it is skipped.

Each check is a function registered with :func:`check`. Everything a check took is
released afterwards, so checks do not depend on each other.

Time: the server's durations are in *server seconds*. ``Target.speed`` says how many of
them pass in one real second, and every wait here is scaled by it.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

__all__ = [
    "CHECKS",
    "Check",
    "CheckResult",
    "ConformanceRefused",
    "Report",
    "Target",
    "check",
    "main",
    "run_conformance",
    "suite_policy",
    "suite_settings",
]

ENV_ADMIN = "BROKER_TEST_ADMIN_KEY"
ENV_KEY_A = "BROKER_TEST_KEY_A"
ENV_KEY_B = "BROKER_TEST_KEY_B"
ENV_ADMIN_2 = "BROKER_TEST_ADMIN_KEY_2"

PROBLEM = "application/problem+json"
ACCEPT_PROBLEM = f"application/json, {PROBLEM}"
BROKER = "/api/broker/v1"
TENANT_A = "tenant-a"
TENANT_B = "tenant-b"
BENCH = "bench"
NOTICE = ("preempt_notice",)
NOTICE_SHRINK = ("preempt_notice", "shrink")

#: Never a real key: what is put in a query string to see it refused.
DUMMY_CREDENTIAL = "conformance-dummy-not-a-key"
#: The query parameters that count as a credential (BROKER.md section 10).
CREDENTIAL_NAMES = ("key", "api_key", "apikey", "token", "access_token", "authorization", "secret")


class ConformanceRefused(RuntimeError):
    """The suite will not run against this server. Nothing was changed."""


class CheckFailed(AssertionError):
    """The server did not do what the contract says."""


class Skip(Exception):
    """This check cannot be made on this server."""


@dataclass
class Target:
    """The server under test. ``key_a`` and ``key_b`` are ``inference`` keys."""

    url: str
    admin_key: str = field(repr=False)
    key_a: str = field(repr=False)
    key_b: str = field(repr=False)
    schema_dir: str | os.PathLike[str] | None = None
    speed: float = 1.0
    #: A second ``admin`` key, for ``not_your_override``; that check is skipped without it.
    admin_key_2: str | None = field(default=None, repr=False)


@dataclass
class CheckResult:
    id: str
    section: str
    status: str  # "pass" | "fail" | "skip"
    reason: str
    seconds: float = 0.0


@dataclass
class Report:
    url: str
    speed: float
    results: list[CheckResult] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def failed(self) -> list[CheckResult]:
        return [r for r in self.results if r.status == "fail"]

    @property
    def ok(self) -> bool:
        return not self.failed and not self.errors

    def counts(self) -> dict[str, int]:
        return {s: sum(r.status == s for r in self.results) for s in ("pass", "fail", "skip")}

    def result(self, check_id: str) -> CheckResult:
        for row in self.results:
            if row.id == check_id:
                return row
        raise KeyError(check_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "speed": self.speed,
            "ok": self.ok,
            "counts": self.counts(),
            "errors": list(self.errors),
            "results": [vars(r).copy() for r in self.results],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def __str__(self) -> str:
        width = max((len(r.id) for r in self.results), default=0)
        lines = [f"vt.2 broker conformance: {self.url}"]
        for r in self.results:
            tail = f"  {r.reason}" if r.reason else ""
            lines.append(f"  {r.status.upper():4}  {r.id:{width}}  [{r.section}]{tail}")
        lines += [f"  ERROR {e}" for e in self.errors]
        c = self.counts()
        lines.append(f"{c['pass']} passed, {c['fail']} failed, {c['skip']} skipped")
        return "\n".join(lines)


@dataclass(frozen=True)
class Check:
    id: str
    section: str
    func: Callable[[Suite], None]

    @property
    def doc(self) -> str:
        return (self.func.__doc__ or "").strip()


CHECKS: dict[str, Check] = {}


def check(check_id: str, section: str) -> Callable[[Callable[[Suite], None]], Callable]:
    """Register a check. ``section`` is the BROKER.md section it proves."""

    def register(func: Callable[[Suite], None]) -> Callable[[Suite], None]:
        if check_id in CHECKS:
            raise ValueError(f"duplicate check id {check_id}")
        CHECKS[check_id] = Check(check_id, section, func)
        return func

    return register


# --------------------------------------------------------------------------- policy


def suite_settings(speed: float = 1.0) -> dict[str, float | bool]:
    """The ``policy.settings`` (BROKER.md section 12) the suite runs under, server seconds.

    Times the suite waits for are low. Times that must *not* run out during a run are
    kept long in real time as well, however fast the server's clock goes.
    """
    return {
        "tick_s": 1,
        "clamp_vt1": False,
        "vt1_refuse_occupied": True,
        "claim_s": max(10, 2 * speed),
        "request_keepalive_s": max(900, 120 * speed),
        "aged_after_s": max(14400, 3600 * speed),
        "reserved_after_s": max(43200, 7200 * speed),
        "term_class2_s": max(14400, 3600 * speed),
        "term_class3_s": max(43200, 7200 * speed),
        "min_runtime_s": 0,
        "guard_max_s": 4500,
        "preempt_limit_per_hour": 1000,
        "resident_min_stay_s": 0,
        "restore_cooldown_s": 0,
        "settling_s": 0,
        "presence_away_after_s": 0,
        "queue_per_tenant": 20,
        "queue_total": 200,
        "event_streams": 32,
    }


def suite_policy(key_a_id: str, key_b_id: str, speed: float = 1.0) -> dict[str, Any]:
    """The policy the suite installs: three test tenants and two key rows."""
    plain = {"default_priority": 3, "priority_ceiling": 1, "preemption": "notified"}
    return {
        "schema": "studioforge.broker.policy/v1",
        "tenants": [
            {"name": TENANT_A, **plain},
            {"name": TENANT_B, **plain},
            {"name": BENCH, "role": "benchmark", "default_priority": 3, "priority_ceiling": 2},
        ],
        "keys": [
            {"key_id": key_a_id, "tenants": [TENANT_A, BENCH], "default_tenant": TENANT_A},
            {"key_id": key_b_id, "tenants": [TENANT_B], "default_tenant": TENANT_B},
        ],
        "windows": [],
        "settings": suite_settings(speed),
    }


# --------------------------------------------------------------------------- helpers


def require(condition: object, message: str) -> None:
    if not condition:
        raise CheckFailed(message)


def _short(value: Any, limit: int = 220) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _ident(value: Any) -> str:
    """``requests/rq_x``, a path ending in it, or ``rq_x`` -> ``rq_x``."""
    require(isinstance(value, str) and value, f"expected an id, got {value!r}")
    return value.rstrip("/").rsplit("/", 1)[-1]


def _code(body: Any) -> str | None:
    """The error code of a problem document or of a vt.1 error envelope."""
    if not isinstance(body, dict):
        return None
    if isinstance(body.get("code"), str):
        return body["code"]
    error = body.get("error")
    if isinstance(error, dict):
        return error.get("code")
    return None


def _successor(value: Any) -> str:
    """``successor_request`` is the bare id of a ticket: ``rq_...``."""
    ok = isinstance(value, str) and re.fullmatch(r"rq_[A-Za-z0-9_-]{1,60}", value)
    require(ok, f"successor_request is {value!r}, not a bare rq_ id")
    return str(value)


def _param(body: Any) -> str | None:
    """``param`` of a problem document or of a vt.1 error envelope."""
    if not isinstance(body, dict):
        return None
    error = body.get("error")
    return body.get("param") or (error.get("param") if isinstance(error, dict) else None)


def _coherent(lease: dict[str, Any]) -> None:
    """``phase`` is ``preempting`` exactly while ``preemption`` is not null (section 4)."""
    if "phase" not in lease:
        return
    noticed = lease.get("preemption") is not None
    require(
        (lease["phase"] == "preempting") == noticed,
        f"phase is {lease['phase']} while preemption is {'set' if noticed else 'null'}",
    )
    if noticed:
        require(lease.get("state") == "vacating", f"state is {lease.get('state')} in a notice")


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


class _Schemas:
    """Validation against ``contracts/broker/schemas`` (needs ``jsonschema``)."""

    BASE = "https://contract.invalid/schemas/"

    def __init__(self, schema_dir: str | os.PathLike[str]) -> None:
        import jsonschema  # type: ignore[import-untyped]
        import referencing
        from referencing.jsonschema import DRAFT202012

        self._validator = jsonschema.Draft202012Validator
        resources = []
        for path in sorted(Path(schema_dir).glob("*.schema.json")):
            doc = json.loads(path.read_text(encoding="utf-8"))
            resource = referencing.Resource.from_contents(doc, default_specification=DRAFT202012)
            resources.append((self.BASE + path.name, resource))
        if not resources:
            raise ConformanceRefused(f"no *.schema.json files in {schema_dir}")
        self._registry = referencing.Registry().with_resources(resources)

    def errors(self, doc: Any, ref: str) -> list[str]:
        name, _, pointer = ref.partition("#")
        url = f"{self.BASE}{name}.schema.json" + (f"#{pointer}" if pointer else "")
        validator = self._validator({"$ref": url}, registry=self._registry)
        return [f"{e.json_path}: {e.message}" for e in validator.iter_errors(doc)]


@dataclass
class _Held:
    id: str
    key: str = field(repr=False)


class Suite:
    """What a check works with: the server, the three keys and the clean-up book."""

    def __init__(self, target: Target) -> None:
        if target.speed <= 0:
            raise ValueError("speed must be positive")
        self.target = target
        self.speed = float(target.speed)
        self.admin = target.admin_key
        self.a = target.key_a
        self.b = target.key_b
        self.http = httpx.Client(
            base_url=target.url.rstrip("/"),
            timeout=httpx.Timeout(75.0, connect=5.0),
            trust_env=False,
        )
        self.schemas = _Schemas(target.schema_dir) if target.schema_dir is not None else None
        self.cards: list[int] = []
        self.key_ids: dict[str, str] = {}
        self.policy: dict[str, Any] = {}
        self.policy_dirty = False
        self._leases: list[_Held] = []
        self._tickets: list[_Held] = []
        self._overrides: list[_Held] = []

    # -- time ---------------------------------------------------------------

    def real(self, server_s: float) -> float:
        """Real seconds that ``server_s`` of the server's time take."""
        return server_s / self.speed

    @property
    def claim_s(self) -> float:
        return float(suite_settings(self.speed)["claim_s"])

    @property
    def grace_s(self) -> float:
        """A grace long enough to look at a running notice: about 1.5-10 real seconds."""
        return min(180.0, max(10.0, 1.5 * self.speed))

    @property
    def ttl_s(self) -> float:
        """An idle TTL that does not run out during a check."""
        return max(1200.0, 120.0 * self.speed)

    @property
    def patience(self) -> float:
        """Real seconds to wait for something that must happen."""
        return 15.0 + self.real(10)

    def settle(self) -> None:
        """Give the scheduler a few ticks to do what it must *not* do."""
        time.sleep(max(0.3, self.real(3) + 0.1))

    def wait_until[T](
        self, probe: Callable[[], T | None], what: str, timeout: float | None = None
    ) -> T:
        deadline = time.monotonic() + (self.patience if timeout is None else timeout)
        while True:
            value = probe()
            if value:
                return value
            require(time.monotonic() < deadline, f"timed out waiting for {what}")
            time.sleep(0.02)

    # -- HTTP ---------------------------------------------------------------

    def call(
        self,
        method: str,
        path: str,
        key: str | None,
        *,
        body: Any = None,
        client: str | None = None,
        headers: dict[str, str] | None = None,
        problem: bool = True,
        params: dict[str, Any] | None = None,
    ) -> httpx.Response:
        sent: dict[str, str] = {}
        if key is not None:
            sent["Authorization"] = f"Bearer {key}"
        if client is not None:
            sent["X-SF-Client"] = client
        if problem:
            sent["Accept"] = ACCEPT_PROBLEM
        sent.update(headers or {})
        return self.http.request(method, path, json=body, headers=sent, params=params)

    def body(self, response: httpx.Response) -> Any:
        try:
            return response.json()
        except ValueError:
            raise CheckFailed(
                f"{response.request.method} {response.request.url.path} answered "
                f"{response.status_code} with a body that is not JSON"
            ) from None

    def expect(self, response: httpx.Response, status: int, code: str | None = None) -> Any:
        where = f"{response.request.method} {response.request.url.path}"
        try:
            doc = response.json()
        except ValueError:
            doc = None
        require(
            response.status_code == status and (code is None or _code(doc) == code),
            f"{where}: expected {status} {code or ''}".rstrip()
            + f", got {response.status_code} {_code(doc) or _short(doc)}",
        )
        require(doc is not None, f"{where}: no JSON body")
        if status >= 400 and response.headers.get("content-type", "").startswith(PROBLEM):
            self.validate(doc, "problem")
        return doc

    def validate(self, doc: Any, ref: str) -> None:
        if ref == "lease":
            _coherent(doc)
        if self.schemas is None:
            return
        errors = self.schemas.errors(doc, ref)
        require(not errors, f"not a valid {ref}: {_short('; '.join(errors[:3]))}")

    def get(self, path: str, key: str | None = None, **kw: Any) -> Any:
        return self.expect(self.call("GET", path, key or self.admin, **kw), 200)

    # -- leases and tickets -------------------------------------------------

    def lease_body(
        self,
        devices: list[int] | None,
        *,
        priority: int | None = None,
        caps: tuple[str, ...] = (),
        grace: float | None = None,
        job_id: str | None = None,
        holder: str = "conformance",
        **extra: Any,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "protocol": "vt.2",
            "queue": True,
            "holder": holder,
            "idle_ttl_s": self.ttl_s,
            "job_id": job_id or f"cf{uuid.uuid4().hex[:16]}",
        }
        if devices is not None:
            body["devices"] = devices
        if priority is not None:
            body["priority"] = priority
        if caps:
            body["client_capabilities"] = list(caps)
        if grace is not None:
            body["termination_grace_period_seconds"] = grace
        body.update(extra)
        return body

    def vt1_body(self, devices: list[int], **extra: Any) -> dict[str, Any]:
        """What a ``vt.1`` client sends (TENANTS.md section 7)."""
        return {
            "devices": devices,
            "holder": "conformance-vt1",
            "priority": 2,
            "reason": "conformance",
            "idle_ttl_s": self.ttl_s,
            "model_ids": [],
            "force": False,
            "exclusive": True,
            **extra,
        }

    def post(
        self,
        key: str,
        body: dict[str, Any],
        *,
        client: str | None = None,
        headers: dict[str, str] | None = None,
        problem: bool = True,
    ) -> httpx.Response:
        """``POST /api/leases``; whatever it creates is noted for clean-up."""
        response = self.call(
            "POST", "/api/leases", key, body=body, client=client, headers=headers, problem=problem
        )
        if response.status_code == 200:
            self._leases.append(_Held(response.json().get("id", ""), key))
        elif response.status_code == 202:
            name = response.json().get("name", "")
            self._tickets.append(_Held(str(name).rsplit("/", 1)[-1], key))
        return response

    def grant(self, key: str, devices: list[int] | None, **kw: Any) -> dict[str, Any]:
        """A direct ``200`` grant."""
        client = kw.pop("client", None)
        lease = self.expect(self.post(key, self.lease_body(devices, **kw), client=client), 200)
        self.validate(lease, "lease")
        return lease

    def hold_all(self, **kw: Any) -> dict[str, Any]:
        """Take every card as ``bench`` with key A: a holder that cannot be cut."""
        kw.setdefault("client", BENCH)
        return self.grant(self.a, self.cards, **kw)

    def enqueue(self, key: str, devices: list[int] | None, **kw: Any) -> str:
        client = kw.pop("client", None)
        response = self.post(key, self.lease_body(devices, **kw), client=client)
        ticket = self.expect(response, 202)
        self.validate(ticket, "operation")
        return _ident(ticket.get("name"))

    def ticket(self, ticket_id: str, key: str | None = None, wait: float = 0) -> dict[str, Any]:
        params = {"wait": wait} if wait else None
        doc = self.get(f"{BROKER}/requests/{ticket_id}", key or self.admin, params=params)
        self.validate(doc, "operation")
        return doc

    def granted(self, ticket_id: str, key: str) -> dict[str, Any]:
        """Wait for a ticket to be granted and return its (unclaimed) lease."""

        def done() -> dict[str, Any] | None:
            doc = self.ticket(ticket_id, key, wait=1)
            return doc if doc.get("done") else None

        doc = self.wait_until(done, f"the grant of {ticket_id}")
        lease: dict[str, Any] = (doc.get("response") or {}).get("lease") or {}
        require(lease, f"ticket ended without a lease: {_short(doc.get('error'))}")
        self._leases.append(_Held(lease["id"], key))
        return lease

    def waiting(self, ticket_id: str, key: str) -> dict[str, Any]:
        """The ticket, which must still be waiting after a few ticks."""
        self.settle()
        doc = self.ticket(ticket_id, key)
        require(doc.get("done") is False, f"{ticket_id} should still wait: {_short(doc)}")
        return doc

    def read(self, lease_id: str, key: str | None = None) -> dict[str, Any]:
        lease = self.get(f"/api/leases/{lease_id}", key or self.admin)
        self.validate(lease, "lease")
        return lease

    def patch(self, lease_id: str, key: str, **body: Any) -> httpx.Response:
        body.setdefault("renew_time", "now")
        return self.call("PATCH", f"/api/leases/{lease_id}", key, body=body)

    def renew(self, lease_id: str, key: str, **body: Any) -> dict[str, Any]:
        lease = self.expect(self.patch(lease_id, key, **body), 200)
        self.validate(lease, "lease")
        return lease

    def release(self, lease_id: str, key: str, requeue: bool | None = None) -> dict[str, Any]:
        """``DELETE``; ``requeue=None`` leaves the server's default."""
        params = None if requeue is None else {"requeue": "true" if requeue else "false"}
        return self.expect(self.call("DELETE", f"/api/leases/{lease_id}", key, params=params), 200)

    def cancel(self, ticket_id: str, key: str) -> dict[str, Any]:
        doc = self.expect(self.call("DELETE", f"{BROKER}/requests/{ticket_id}", key), 200)
        self.validate(doc, "operation")
        return doc

    def standing(self) -> list[dict[str, Any]]:
        return self.get("/api/leases")["leases"]

    def queue(self, key: str | None = None) -> list[dict[str, Any]]:
        return self.get(f"{BROKER}/requests", key)["requests"]

    def state(self, key: str | None = None) -> dict[str, Any]:
        doc = self.get(f"{BROKER}/state", key)
        self.validate(doc, "state")
        return doc

    def holding_on(self, device: int) -> list[str]:
        return [x["id"] for x in self.standing() if device in x.get("devices", [])]

    # -- owner --------------------------------------------------------------

    def put_policy(self, policy: dict[str, Any]) -> dict[str, Any]:
        return self.expect(self.call("PUT", f"{BROKER}/policy", self.admin, body=policy), 200)

    def patch_tenant(self, name: str, **body: Any) -> dict[str, Any]:
        self.policy_dirty = True
        path = f"{BROKER}/tenants/{name}"
        doc = self.expect(self.call("PATCH", path, self.admin, body=body), 200)
        self.validate(doc, "policy#/$defs/tenant_policy")
        return doc

    def server_now(self) -> float:
        return float(self.state()["generated_at"])

    def override(self, *, key: str | None = None, **body: Any) -> httpx.Response:
        maker = key or self.admin
        response = self.call("POST", f"{BROKER}/overrides", maker, body=body)
        if response.status_code == 201:
            self._overrides.append(_Held(response.json().get("id", ""), maker))
        return response

    def reserve(
        self, devices: list[int], tenant: str | None, *, key: str | None = None, **extra: Any
    ) -> dict[str, Any]:
        response = self.override(
            key=key,
            kind="reserve_devices",
            devices=devices,
            tenant=tenant,
            until=self.server_now() + max(3600.0, 600.0 * self.speed),
            **extra,
        )
        doc = self.expect(response, 201)
        self.validate(doc, "override")
        return doc

    # -- clean-up -----------------------------------------------------------

    def cleanup(self) -> None:
        """Clear overrides, cancel every ticket, release every lease."""
        for mark in self._overrides:
            self.call("DELETE", f"{BROKER}/overrides/{mark.id}", mark.key)
        self._overrides.clear()
        tickets = {t.id: t.key for t in self._tickets}
        leases = {x.id: x.key for x in self._leases}
        deadline = time.monotonic() + self.patience
        while True:
            # Tickets first: releasing a lease would grant what still waits.
            waiting = [_ident(r.get("name")) for r in self.queue()]
            for ticket_id in waiting:
                key = tickets.get(ticket_id, self.admin)
                self.call("DELETE", f"{BROKER}/requests/{ticket_id}", key)
            standing = [x["id"] for x in self.standing()]
            # requeue=false: a DELETE during a notice would otherwise queue a successor.
            params = {"requeue": "false"}
            for lease_id in standing:
                path = f"/api/leases/{lease_id}"
                key = leases.get(lease_id, self.admin)
                response = self.call("DELETE", path, key, params=params)
                if response.status_code == 403:
                    self.call("DELETE", path, self.admin, params=params)
            if not waiting and not standing and not self.queue() and not self.standing():
                break
            require(time.monotonic() < deadline, "clean-up could not empty the server")
            time.sleep(0.05)
        self._tickets.clear()
        self._leases.clear()


# --------------------------------------------------------------------------- checks: opting in


@check("capabilities.flags", "1")
def _capabilities(s: Suite) -> None:
    """A broker that is switched on lists its three features."""
    features = s.get("/api/capabilities").get("implemented", {}).get("features", [])
    for name in ("broker_v1", "lease_queue", "lease_preempt"):
        require(name in features, f"{name} is not in implemented.features")


def _expect_vt1_conflict(s: Suite, response: httpx.Response) -> None:
    doc = s.expect(response, 409, "lease_conflict")
    kind = response.headers.get("content-type", "")
    require(kind.startswith("application/json"), f"vt.1 refusal has content type {kind}")
    error = doc.get("error")
    require(isinstance(error, dict), "no vt.1 `error` object")
    require(isinstance(error.get("message"), str) and error["message"], "error.message missing")
    require("type" in error, "error.type missing")
    require(isinstance(error.get("studioforge", {}), dict), "error.studioforge is not an object")


@check("compat.not_opted_in", "1")
def _not_opted_in(s: Suite) -> None:
    """Without respond-async or queue the answer is the vt.1 answer, also while others queue."""
    s.hold_all()
    body = s.vt1_body(s.cards)
    _expect_vt1_conflict(s, s.post(s.b, body, problem=False))
    s.enqueue(s.b, s.cards, priority=2)
    _expect_vt1_conflict(s, s.post(s.b, body, problem=False))
    # `protocol: vt.2` and `preempt_notice` alone opt in to nothing but preemption.
    almost = {**body, "protocol": "vt.2", "client_capabilities": ["preempt_notice"]}
    _expect_vt1_conflict(s, s.post(s.b, almost, problem=False))
    require(len(s.queue()) == 1, "a request that did not opt in was queued")


_VT1_FIELDS: dict[str, Callable[[Any], bool]] = {
    "id": lambda v: isinstance(v, str) and bool(v),
    "devices": lambda v: isinstance(v, list) and all(type(i) is int for i in v),
    "holder": lambda v: isinstance(v, str),
    "model_ids": lambda v: isinstance(v, list),
    "reason": lambda v: isinstance(v, str),
    "priority": lambda v: type(v) is int,
    "created_at": _number,
    "last_activity_at": _number,
    "idle_ttl_s": _number,
    "idle_s": _number,
    "expires_at": _number,
    "expires_in_s": _number,
    "state": lambda v: v in ("active", "idle", "expiring", "vacating"),
    "holder_family": lambda v: isinstance(v, str),
    "kind": lambda v: isinstance(v, str),
    "retry_after_s": _number,
    "vacate_registered": lambda v: isinstance(v, bool),
    "vacate_deadline": lambda v: v is None or _number(v),
    "vacate_requested_by": lambda v: v is None or isinstance(v, str),
    "restored_at": lambda v: v is None or _number(v),
    "holder_identity": lambda v: isinstance(v, str),
    "lease_duration_seconds": _number,
    "acquire_time": _number,
    "renew_time": _number,
    "lease_transitions": lambda v: type(v) is int,
    "lease_id": lambda v: isinstance(v, str),
    "allocation": lambda v: (
        isinstance(v, dict)
        and isinstance(v.get("devices"), list)
        and all(type(d.get("index")) is int and "uuid" in d for d in v["devices"])
    ),
}


def _require_vt1_record(lease: dict[str, Any], where: str) -> None:
    missing = [name for name in _VT1_FIELDS if name not in lease]
    require(not missing, f"{where}: vt.1 fields missing: {', '.join(missing)}")
    wrong = [name for name, ok in _VT1_FIELDS.items() if not ok(lease[name])]
    require(not wrong, f"{where}: vt.1 fields of the wrong type: {', '.join(wrong)}")


@check("compat.vt1_client", "1")
def _vt1_client(s: Suite) -> None:
    """A vt.1 client's POST, PATCH renew_time and DELETE see every vt.1 field with its type."""
    card = s.cards[0]
    lease = s.expect(s.post(s.a, s.vt1_body([card]), problem=False), 200)
    _require_vt1_record(lease, "POST")
    require(lease["devices"] == [card], "POST: other cards than asked")
    require(lease["holder"] == "conformance-vt1" and lease["priority"] == 2, "POST: not as asked")
    require(isinstance(lease.get("lease"), dict), "POST: no copy under `lease`")
    require(lease["lease"].get("id") == lease["id"], "POST: `lease.id` differs")
    for name in ("evicted", "adopted", "deprecated_fields"):
        require(isinstance(lease.get(name), list), f"POST: `{name}` is not a list")

    path = f"/api/leases/{lease['id']}"
    renewed = s.expect(s.call("PATCH", path, s.a, body={"renew_time": "now"}, problem=False), 200)
    _require_vt1_record(renewed, "PATCH")
    bad = s.call("PATCH", path, s.a, body={"nonsense": 1}, problem=False)
    s.expect(bad, 400, "invalid_request_error")

    book = s.get("/api/leases", problem=False)
    require(book.get("count") == len(book.get("leases", [])) == 1, "GET: wrong count")
    _require_vt1_record(book["leases"][0], "GET")

    gone = s.expect(s.call("DELETE", path, s.a, problem=False), 200)
    require(isinstance(gone.get("released"), dict), "DELETE: `released` is not an object")
    for name in ("unloaded", "kept", "instances_ended"):
        require(isinstance(gone.get(name), list), f"DELETE: `{name}` is not a list")
    s.expect(s.call("DELETE", path, s.a, problem=False), 404, "lease_not_found")


@check("compat.vt1_priority", "2")
def _vt1_priority(s: Suite) -> None:
    """A call that uses nothing of vt.2 keeps the priority it sent."""
    body = s.vt1_body([s.cards[0]], priority=1)
    lease = s.expect(s.post(s.a, body, client=BENCH, problem=False), 200)
    require(lease["priority"] == 1, f"a vt.1 priority became {lease['priority']}")


@check("compat.vt1_ownership", "1")
def _vt1_ownership(s: Suite) -> None:
    """Another inference key on a vt.1 lease gets the vt.1 refusal, permission_denied."""
    lease = s.expect(s.post(s.a, s.vt1_body([s.cards[0]]), problem=False), 200)
    path = f"/api/leases/{lease['id']}"
    other = s.call("PATCH", path, s.b, body={"renew_time": "now"}, problem=False)
    s.expect(other, 403, "permission_denied")
    s.expect(s.call("DELETE", path, s.b, problem=False), 403, "permission_denied")


# --------------------------------------------------------------------------- checks: queue


@check("lease.grant.direct", "5")
def _direct(s: Suite) -> None:
    """A free card is answered 200 at once: the lease, claimed, also under `lease`."""
    body = s.lease_body([s.cards[0]])
    del body["queue"]
    response = s.post(s.a, body, headers={"Prefer": "respond-async"})
    lease = s.expect(response, 200)
    s.validate(lease, "lease")
    require(lease["phase"] == "active", f"a direct grant is {lease['phase']}, not active")
    require(lease["protocol"] == "vt.2" and lease["state"] == "active", "wrong protocol or state")
    require(lease.get("tenant") == TENANT_A, f"tenant is {lease.get('tenant')}")
    require(lease.get("claim_in_s") is None, "a direct grant still asks to be claimed")
    require((lease.get("lease") or {}).get("id") == lease["id"], "no copy under `lease`")
    require(not s.queue(), "a direct grant left a request in the queue")


@check("lease.queue.ticket", "5")
def _ticket(s: Suite) -> None:
    """202 with Location, Retry-After, Preference-Applied and a ticket."""
    s.hold_all()
    plain = s.lease_body([s.cards[0]], priority=3)
    del plain["queue"]
    by_header = s.post(s.b, plain, headers={"Prefer": "respond-async"})
    doc = s.expect(by_header, 202)
    s.validate(doc, "operation")
    ticket_id = _ident(doc.get("name"))
    require(doc["name"] == f"requests/{ticket_id}", f"name is {doc['name']}")
    require(ticket_id.startswith("rq_"), "ticket ids start with rq_")
    require(doc.get("done") is False, "a new ticket is not done")
    meta = doc.get("metadata", {})
    require(meta.get("phase") == "queued", f"phase is {meta.get('phase')}")
    require(meta.get("tenant") == TENANT_B and meta.get("priority") == 3, "wrong tenant or class")
    require(_number(meta.get("created_at")) and _number(meta.get("age_s")), "no created_at/age_s")
    location = by_header.headers.get("Location", "")
    require(location.endswith(f"{BROKER}/requests/{ticket_id}"), f"Location is {location!r}")
    retry = by_header.headers.get("Retry-After", "")
    require(retry.isdigit(), f"Retry-After is {retry!r}, not a whole number")
    applied = by_header.headers.get("Preference-Applied", "")
    require("respond-async" in applied, f"Preference-Applied is {applied!r}")
    by_field = s.post(s.b, s.lease_body([s.cards[0]]))
    require(by_field.status_code == 202, f"`queue: true` answered {by_field.status_code}")
    applied = by_field.headers.get("Preference-Applied", "")
    require("respond-async" in applied, f"202 for `queue: true`: Preference-Applied {applied!r}")
    listed = [_ident(r["name"]) for r in s.queue()]
    require(listed[:1] == [ticket_id] and len(listed) == 2, f"the queue lists {listed}")


@check("lease.queue.prefer_wait", "5")
def _prefer_wait(s: Suite) -> None:
    """Prefer: wait=N holds the first answer for at most N seconds."""
    s.hold_all()
    body = s.lease_body([s.cards[0]])
    del body["queue"]
    started = time.monotonic()
    response = s.post(s.b, body, headers={"Prefer": "respond-async, wait=2"})
    elapsed = time.monotonic() - started
    s.expect(response, 202)
    require(elapsed <= 5.0, f"wait=2 held the answer for {elapsed:.1f} s")
    applied = response.headers.get("Preference-Applied", "")
    require("respond-async" in applied, f"Preference-Applied is {applied!r}")


@check("lease.queue.long_poll", "8")
def _long_poll(s: Suite) -> None:
    """A long poll answers as soon as the request is granted."""
    holder = s.hold_all()
    ticket_id = s.enqueue(s.b, [s.cards[0]])
    delay = min(1.0, s.real(10))  # a sixth of the wait asked for
    answer: dict[str, Any] = {}

    def poll() -> None:
        started = time.monotonic()
        try:
            answer["response"] = s.call(
                "GET", f"{BROKER}/requests/{ticket_id}", s.b, params={"wait": 60}
            )
        except httpx.HTTPError as exc:
            answer["error"] = repr(exc)
        answer["elapsed"] = time.monotonic() - started

    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    time.sleep(delay)
    s.release(holder["id"], s.a)
    thread.join(timeout=80)
    require("response" in answer, f"the long poll failed: {answer.get('error', 'no answer')}")
    doc = s.expect(answer["response"], 200)
    require(doc.get("done") is True, "the long poll ended before the grant")
    limit = max(delay + 0.3, min(delay + 5.0, 0.75 * s.real(60)))
    require(
        answer["elapsed"] <= limit,
        f"the long poll took {answer['elapsed']:.2f} s, the grant came after {delay:.2f} s",
    )
    s.granted(ticket_id, s.b)


@check("lease.claim.first_patch", "5")
def _claim(s: Suite) -> None:
    """A granted ticket carries a pending_claim lease; the first PATCH claims it."""
    holder = s.hold_all()
    ticket_id = s.enqueue(s.b, [s.cards[0]])
    s.release(holder["id"], s.a)
    lease = s.granted(ticket_id, s.b)
    s.validate(lease, "lease")
    require(lease["phase"] == "pending_claim", f"a queued grant is {lease['phase']}")
    claim_in: Any = lease.get("claim_in_s")
    require(_number(claim_in) and 0 <= claim_in <= s.claim_s + 1, f"claim_in_s is {claim_in!r}")
    doc = s.ticket(ticket_id, s.b)
    require(doc["metadata"]["phase"] == "granted", "ticket phase is not granted")
    claimed = s.renew(lease["id"], s.b)
    require(claimed["phase"] == "active", f"after the first PATCH it is {claimed['phase']}")
    require(claimed.get("claim_in_s") is None, "claim_in_s stays after the claim")


@check("lease.claim.missed", "5")
def _claim_missed(s: Suite) -> None:
    """A grant nobody claims expires and is followed by a successor request, once."""
    holder = s.hold_all()
    ticket_id = s.enqueue(s.b, s.cards)
    created = s.ticket(ticket_id, s.b)["metadata"]["created_at"]
    s.release(holder["id"], s.a)
    lease = s.granted(ticket_id, s.b)

    def expired(lease_id: str) -> Callable[[], dict[str, Any] | None]:
        def probe() -> dict[str, Any] | None:
            doc = s.read(lease_id, s.b)
            return doc if doc["phase"] == "expired" else None

        return probe

    timeout = s.real(s.claim_s) + s.patience
    ended = s.wait_until(expired(lease["id"]), "the unclaimed lease to expire", timeout)
    require(ended.get("end_reason") == "claim_missed", f"end_reason {ended.get('end_reason')}")
    late = s.expect(s.patch(lease["id"], s.b), 404, "lease_not_found")
    require(late.get("phase") == "expired", "the 404 does not say phase: expired")
    successor = _successor(ended.get("successor_request"))
    require(late.get("successor_request") == successor, "the 404 names no successor")
    require(successor != ticket_id, "the successor is not a new ticket")
    again = s.ticket(successor, s.b)["metadata"]["created_at"]
    require(abs(again - created) < 0.01, f"successor created_at {again}, original {created}")
    require(s.ticket(ticket_id, s.b)["done"] is True, "done went back to false")
    second = s.granted(successor, s.b)
    ended = s.wait_until(expired(second["id"]), "the second lease to expire", timeout)
    require(not ended.get("successor_request"), "a second successor was queued")
    s.settle()
    require(not s.queue() and not s.standing(), "something followed the second miss")


@check("lease.ended.readable", "5")
def _ended(s: Suite) -> None:
    """A plain release queues nothing; the lease stays readable and is no longer listed."""
    lease = s.grant(s.a, [s.cards[0]], caps=NOTICE)
    done = s.release(lease["id"], s.a)
    require(not done.get("successor_request"), "a plain release queued a successor")
    ended = s.read(lease["id"], s.a)
    require(ended["phase"] == "released", f"phase is {ended['phase']}")
    require(ended.get("end_reason") == "released", f"end_reason is {ended.get('end_reason')}")
    require(not s.standing() and not s.queue(), "something is left after a release")


@check("lease.claims.atomic", "5")
def _atomic(s: Suite) -> None:
    """Two required claims are granted together in one lease, or not at all."""
    first, second = s.cards[0], s.cards[1]
    holder = s.grant(s.a, [first], client=BENCH)
    claims = [{"name": "one", "devices": [first]}, {"name": "two", "devices": [second]}]
    ticket_id = s.enqueue(s.b, None, claims=claims)
    s.waiting(ticket_id, s.b)
    require(s.holding_on(second) == [], "one claim was granted without the other")
    s.release(holder["id"], s.a)
    lease = s.granted(ticket_id, s.b)
    require(sorted(lease["devices"]) == sorted([first, second]), f"devices {lease['devices']}")
    placed = {c["name"]: c["devices"] for c in lease.get("placement", {}).get("claims", [])}
    require(placed == {"one": [first], "two": [second]}, f"placement.claims is {placed}")
    require(len(s.standing()) == 1, "the claims became more than one lease")


@check("lease.claims.optional", "5")
def _optional(s: Suite) -> None:
    """An optional claim never blocks or preempts; placement.missing names it."""
    first, second = s.cards[0], s.cards[1]
    holder = s.grant(s.a, [second], priority=3, caps=NOTICE, client=BENCH)
    claims = [
        {"name": "main", "devices": [first]},
        {"name": "extra", "devices": [second], "optional": True},
    ]
    lease = s.grant(s.b, None, priority=1, claims=claims)
    require(lease["devices"] == [first], f"devices are {lease['devices']}")
    missing = lease.get("placement", {}).get("missing")
    require(missing == ["extra"], f"placement.missing is {missing}")
    s.settle()
    other = s.renew(holder["id"], s.a)
    require(other["phase"] == "active" and other["preemption"] is None, "an optional claim cut")


@check("lease.hold_and_wait", "5")
def _hold_and_wait(s: Suite) -> None:
    """A holder may not queue for more, unless the job_ids differ."""
    first, second = s.cards[0], s.cards[1]
    rest = [c for c in s.cards if c != first]
    s.grant(s.a, rest, client=BENCH)
    s.grant(s.b, [first], job_id="cfjobone")
    for job in ("cfjobone", None):
        body = s.lease_body([second], job_id="cfjobone")
        if job is None:
            del body["job_id"]
        s.expect(s.post(s.b, body), 409, "would_hold_and_wait")
    s.expect(s.post(s.b, s.lease_body([second], job_id="cfjobtwo")), 202)


def _impossible_claim(s: Suite) -> dict[str, Any]:
    total = len(s.state()["devices"])
    if total < 16:
        return {"name": "toomany", "count": total + 1}
    return {"name": "toobig", "min_free_gib": 1_000_000}


@check("lease.idempotency", "8")
def _idempotency(s: Suite) -> None:
    """Same key and body: same answer. Different body: 422. Keys are counted per API key."""
    held = s.lease_body([s.cards[0]])
    header = {"Idempotency-Key": f'"{uuid.uuid4()}"'}
    first = s.expect(s.post(s.a, held, client=BENCH, headers=header), 200)
    again = s.expect(s.post(s.a, held, client=BENCH, headers=header), 200)
    require(again["id"] == first["id"], "a replayed grant gave another lease")
    require(len(s.standing()) == 1, "a replay took a second lease")

    body = s.lease_body([s.cards[0]])
    header = {"Idempotency-Key": f'"{uuid.uuid4()}"'}
    one = s.expect(s.post(s.b, body, headers=header), 202)
    two = s.expect(s.post(s.b, body, headers=header), 202)
    require(one["name"] == two["name"], "a replayed request made a second ticket")
    require(len(s.queue()) == 1, "a replay joined the queue twice")
    other = {**body, "priority": 2}
    s.expect(s.post(s.b, other, headers=header), 422, "idempotency_mismatch")
    third = s.expect(s.post(s.a, body, headers=header), 202)
    require(third["name"] != one["name"], "an idempotency key crossed API keys")

    header = {"Idempotency-Key": f'"{uuid.uuid4()}"'}
    refused = s.lease_body(None, claims=[_impossible_claim(s)])
    s.expect(s.post(s.b, refused, headers=header), 422, "unsatisfiable")
    s.expect(s.post(s.b, s.lease_body([s.cards[0]]), headers=header), 202)


@check("lease.unsatisfiable", "5")
def _unsatisfiable(s: Suite) -> None:
    """What this machine can never meet is 422 unsatisfiable, not a queue place."""
    body = s.lease_body(None, claims=[_impossible_claim(s)])
    s.expect(s.post(s.a, body), 422, "unsatisfiable")
    require(not s.queue() and not s.standing(), "it was queued or granted anyway")


@check("lease.requeue", "4")
def _requeue(s: Suite) -> None:
    """DELETE ?requeue=true yields: a successor is queued with the original time."""
    blocker = s.hold_all()
    ticket_id = s.enqueue(s.b, s.cards, priority=3)
    created = s.ticket(ticket_id, s.b)["metadata"]["created_at"]
    s.release(blocker["id"], s.a)
    lease = s.granted(ticket_id, s.b)
    s.renew(lease["id"], s.b)
    better = s.enqueue(s.a, s.cards, priority=2)
    done = s.release(lease["id"], s.b, requeue=True)
    successor = _successor(done.get("successor_request"))
    ended = s.read(lease["id"], s.b)
    require(ended.get("end_reason") == "yielded", f"end_reason is {ended.get('end_reason')}")
    require(ended.get("successor_request") == successor, "the lease names another successor")
    s.granted(better, s.a)
    doc = s.ticket(successor, s.b)
    require(doc["done"] is False, "the successor is not waiting behind the better request")
    require(
        abs(doc["metadata"]["created_at"] - created) < 0.01,
        f"successor created_at {doc['metadata']['created_at']} is not the original {created}",
    )


@check("queue.order", "2")
def _order(s: Suite) -> None:
    """The queue is ordered by class, then by the time of the request."""
    holder = s.hold_all()
    late3 = s.enqueue(s.a, s.cards, priority=3)
    next3 = s.enqueue(s.b, s.cards, priority=3)
    two = s.enqueue(s.b, s.cards, priority=2)
    one = s.enqueue(s.a, s.cards, priority=1)
    expected = [one, two, late3, next3]
    listed = s.queue()
    order = [_ident(r["name"]) for r in listed]
    require(order == expected, f"queue order {order}, expected {expected}")
    positions = [r["metadata"].get("position") for r in listed]
    if any(p is not None for p in positions):
        require(positions == [1, 2, 3, 4], f"positions are {positions}")
    owners = {late3: s.a, next3: s.b, two: s.b, one: s.a}
    current, key = holder["id"], s.a
    for ticket_id in expected:
        s.release(current, key)
        key = owners[ticket_id]
        current = s.granted(ticket_id, key)["id"]
        s.renew(current, key)


@check("queue.patch.priority", "2")
def _patch_priority(s: Suite) -> None:
    """A waiting request's priority can change; it is clamped like the first time."""
    s.hold_all(client=None)
    ticket_id = s.enqueue(s.a, [s.cards[0]], priority=3, client=BENCH)
    path = f"{BROKER}/requests/{ticket_id}"
    doc = s.expect(s.call("PATCH", path, s.a, body={"priority": 1}, client=BENCH), 200)
    s.validate(doc, "operation")
    meta = doc["metadata"]
    require(meta["priority"] == 2, f"priority is {meta['priority']}, the ceiling is 2")
    require(meta.get("priority_requested") == 1, "priority_requested is not 1")
    require(meta.get("priority_clamped_by") == "tenant_ceiling", "not clamped by the ceiling")


@check("queue.cancel", "5")
def _cancel(s: Suite) -> None:
    """DELETE cancels a ticket for good; cancelling again changes nothing."""
    holder = s.hold_all()
    ticket_id = s.enqueue(s.b, [s.cards[0]])
    for _ in range(2):
        doc = s.cancel(ticket_id, s.b)
        require(doc.get("done") is True, "a cancelled ticket is not done")
        require(doc["metadata"]["phase"] == "cancelled", f"phase {doc['metadata']['phase']}")
        require(doc.get("error", {}).get("code") == "request_cancelled", "no request_cancelled")
    require(not s.queue(), "a cancelled ticket is still in the queue")
    s.release(holder["id"], s.a)
    s.settle()
    require(not s.standing(), "a cancelled request was granted")
    s.hold_all()
    by_admin = s.enqueue(s.b, [s.cards[0]])
    doc = s.cancel(by_admin, s.admin)
    require(doc["metadata"]["phase"] == "cancelled", "an admin could not cancel a ticket")


@check("queue.expiry", "5")
def _expiry(s: Suite) -> None:
    """A request that waited max_wait_s ends as request_expired."""
    s.hold_all()
    wait = max(5.0, 0.5 * s.speed)
    ticket_id = s.enqueue(s.b, [s.cards[0]], max_wait_s=wait)

    def ended() -> dict[str, Any] | None:
        doc = s.ticket(ticket_id, s.b)
        return doc if doc["done"] else None

    doc = s.wait_until(ended, "the request to expire", s.real(wait) + s.patience)
    require(doc["metadata"]["phase"] == "expired", f"phase {doc['metadata']['phase']}")
    require(doc.get("error", {}).get("code") == "request_expired", "no request_expired")


@check("ownership.not_your_lease", "10")
def _not_yours(s: Suite) -> None:
    """One inference key cannot touch the other's vt.2 lease or ticket."""
    lease = s.grant(s.a, [s.cards[0]])
    path = f"/api/leases/{lease['id']}"
    s.expect(s.patch(lease["id"], s.b), 403, "not_your_lease")
    s.expect(s.call("DELETE", path, s.b), 403, "not_your_lease")
    ticket_id = s.enqueue(s.a, [s.cards[0]], client=BENCH)
    ticket = f"{BROKER}/requests/{ticket_id}"
    s.expect(s.call("DELETE", ticket, s.b), 403, "not_your_lease")
    s.expect(s.call("PATCH", ticket, s.b, body={"priority": 2}), 403, "not_your_lease")
    require(s.read(lease["id"])["phase"] == "active", "the lease did not survive")
    require(s.ticket(ticket_id)["done"] is False, "the ticket did not survive")


# --------------------------------------------------------------------------- checks: priority


def _require_class(doc: dict[str, Any], asked: int, got: int, by: str | None, tenant: str) -> None:
    seen = (doc.get("priority_requested"), doc.get("priority"), doc.get("priority_clamped_by"))
    require(seen == (asked, got, by), f"requested/priority/clamped_by {seen} != {(asked, got, by)}")
    require(doc.get("tenant") == tenant, f"tenant is {doc.get('tenant')}, expected {tenant}")


@check("priority.tenant_ceiling", "2")
def _tenant_ceiling(s: Suite) -> None:
    """Too good a priority is lowered to the tenant's ceiling, never refused."""
    lease = s.grant(s.a, [s.cards[0]], priority=1, client=BENCH)
    _require_class(lease, 1, 2, "tenant_ceiling", BENCH)
    require(lease.get("priority_class_name") in (None, "requested"), "wrong class name")


@check("priority.key_cap", "2")
def _key_cap(s: Suite) -> None:
    """A key's own cap lowers below the tenant's ceiling."""
    key_id = s.key_ids["b"]
    path = f"{BROKER}/keys/{key_id}/policy"
    row = {
        "key_id": key_id,
        "tenants": [TENANT_B],
        "default_tenant": TENANT_B,
        "priority_ceiling": 2,
    }
    s.policy_dirty = True
    stored = s.expect(s.call("PUT", path, s.admin, body=row), 200)
    s.validate(stored, "policy#/$defs/key_policy")
    require(s.get(path).get("priority_ceiling") == 2, "GET does not show the cap")
    lease = s.grant(s.b, [s.cards[0]], priority=1)
    _require_class(lease, 1, 2, "key_ceiling", TENANT_B)
    seen = s.get(f"{BROKER}/whoami", s.b)
    require(seen["priority_ceiling"] == 2, "whoami does not show the key's cap")
    missing = s.call("GET", f"{BROKER}/keys/cf-no-such-key/policy", s.admin)
    s.expect(missing, 404, "key_not_found")


@check("priority.label", "2")
def _label(s: Suite) -> None:
    """A label the key does not allow counts as the default tenant and raises nothing."""
    for index, label in enumerate(("cf-unknown-label", TENANT_B)):
        lease = s.grant(s.a, [s.cards[index]], priority=1, client=label)
        _require_class(lease, 1, 1, None, TENANT_A)


@check("priority.tenant_patch", "2")
def _tenant_patch(s: Suite) -> None:
    """An admin's change of a tenant's default and ceiling takes effect at once."""
    stored = s.patch_tenant(TENANT_B, default_priority=2, priority_ceiling=2)
    require(
        (stored.get("default_priority"), stored.get("priority_ceiling")) == (2, 2),
        "PATCH did not answer the tenant as stored",
    )
    rows = {t["name"]: t for t in s.get(f"{BROKER}/tenants")["tenants"]}
    require(rows[TENANT_B].get("priority_ceiling") == 2, "GET tenants shows the old ceiling")
    plain = s.grant(s.b, [s.cards[0]])
    require(plain["priority"] == 2, f"default class is {plain['priority']}, expected 2")
    eager = s.grant(s.b, [s.cards[1]], priority=1)
    _require_class(eager, 1, 2, "tenant_ceiling", TENANT_B)


@check("priority.tenant_create", "10")
def _tenant_create(s: Suite) -> None:
    """PATCH for a tenant the policy does not have yet creates its row."""
    name = "cf-new-tenant"
    stored = s.patch_tenant(name, priority_ceiling=2)
    require(stored.get("name") == name and stored.get("priority_ceiling") == 2, "not as sent")
    rows = {t["name"]: t for t in s.get(f"{BROKER}/tenants")["tenants"]}
    require(rows.get(name, {}).get("priority_ceiling") == 2, "the new tenant is not listed")


@check("priority.presence", "9")
def _presence(s: Suite) -> None:
    """A tenant with presence_rule is class 3 while nobody is present."""

    def present(value: bool) -> dict[str, Any]:
        body = {"present": value, "ttl_s": 300}
        return s.expect(s.call("PUT", f"{BROKER}/presence", s.b, body=body), 200)

    s.patch_tenant(TENANT_B, presence_rule=True)
    present(False)
    away = s.grant(s.b, [s.cards[0]], priority=1)
    _require_class(away, 1, 3, "presence", TENANT_B)
    noted = present(True)
    require(noted.get("tenant") == TENANT_B and noted.get("present") is True, "presence lost")
    require(_number(noted.get("expires_in_s")), "no expires_in_s")

    def raised() -> dict[str, Any] | None:
        lease = s.read(away["id"], s.b)
        return lease if lease["priority"] == 1 else None

    now = s.wait_until(raised, "the standing lease to change class with presence")
    require(now["phase"] == "active", "presence changed more than the class")
    present(False)


# --------------------------------------------------------------------------- checks: preemption


def _victim_through_queue(s: Suite, **kw: Any) -> tuple[dict[str, Any], float]:
    """A claimed key-A lease on every card that went through the queue, and its request time."""
    blocker = s.grant(s.b, s.cards, priority=3)
    ticket_id = s.enqueue(s.a, s.cards, **kw)
    created = s.ticket(ticket_id, s.a)["metadata"]["created_at"]
    s.release(blocker["id"], s.b)
    lease = s.granted(ticket_id, s.a)
    return s.renew(lease["id"], s.a), created


@check("preempt.strictly_better", "4")
def _preempt(s: Suite) -> None:
    """A strictly better class gives notice, waits the grace, then ends and requeues the lease."""
    grace = s.grace_s
    victim, created = _victim_through_queue(s, priority=3, caps=NOTICE, grace=grace)
    require(victim.get("preempt_mode") == "requeue", f"preempt_mode {victim.get('preempt_mode')}")
    require(victim["preemption"] is None, "a notice without any reason")
    ticket_id = s.enqueue(s.b, s.cards, priority=2)

    def noticed() -> dict[str, Any] | None:
        doc = s.renew(victim["id"], s.a)
        return doc if doc["preemption"] else None

    seen_at = time.monotonic()
    doc = s.wait_until(noticed, "the preemption notice in the renewal reply")
    notice = doc["preemption"]
    require(notice.get("reason_code") == "higher_priority", f"reason {notice.get('reason_code')}")
    require(notice.get("resource") == "gpu", "resource is not gpu")
    require(notice.get("by_priority") == 2, f"by_priority {notice.get('by_priority')}")
    require(notice.get("at_deadline") == "forced", "at_deadline is not forced")
    require(set(notice.get("devices", [])) == set(s.cards), "the notice does not name the cards")
    require(0 <= notice.get("deadline_in_s", -1) <= grace + 1, "deadline_in_s is not the grace")
    require(_number(notice.get("deadline_at")), "no deadline_at")
    require(doc["phase"] == "preempting" and doc["state"] == "vacating", "not preempting/vacating")

    time.sleep(0.4 * s.real(grace))
    during = s.read(victim["id"], s.a)
    require(during["phase"] == "preempting", f"inside the grace the lease is {during['phase']}")
    require(s.ticket(ticket_id, s.b)["done"] is False, "granted before the grace ran out")

    def over() -> dict[str, Any] | None:
        lease = s.read(victim["id"], s.a)
        return lease if lease["phase"] == "preempted" else None

    ended = s.wait_until(over, "the lease to end as preempted", s.real(grace) + s.patience)
    took = time.monotonic() - seen_at
    require(took >= 0.8 * s.real(grace), f"ended after {took:.2f} s, grace {s.real(grace):.2f} s")
    require(ended.get("end_reason") == "preempted", f"end_reason {ended.get('end_reason')}")
    successor = _successor(ended.get("successor_request"))

    response = s.patch(victim["id"], s.a)
    late = s.expect(response, 503, "preempted")
    require(response.headers.get("Retry-After", "").isdigit(), "503 without Retry-After")
    require(late.get("successor_request") == successor, "503 names no successor")

    s.granted(ticket_id, s.b)
    after = s.ticket(successor, s.a)
    require(after["done"] is False, "the successor is not waiting")
    require(
        abs(after["metadata"]["created_at"] - created) < 0.01,
        f"successor created_at {after['metadata']['created_at']} is not the original {created}",
    )


def _in_notice(s: Suite) -> tuple[dict[str, Any], float, str]:
    """A ``requeue`` lease under a running notice, its request time and the waiting ticket."""
    victim, created = _victim_through_queue(s, priority=3, caps=NOTICE, grace=s.grace_s)
    ticket_id = s.enqueue(s.b, s.cards, priority=2)
    s.wait_until(lambda: s.renew(victim["id"], s.a)["preemption"], "the preemption notice")
    return victim, created, ticket_id


@check("preempt.delete_in_notice", "4")
def _delete_in_notice(s: Suite) -> None:
    """DELETE during a notice ends the lease as preempted and queues the successor by itself."""
    victim, created, ticket_id = _in_notice(s)
    done = s.release(victim["id"], s.a)
    successor = _successor(done.get("successor_request"))
    ended = s.read(victim["id"], s.a)
    require(ended["phase"] == "preempted", f"phase is {ended['phase']}")
    require(ended.get("end_reason") == "preempted", f"end_reason {ended.get('end_reason')}")
    require(ended.get("successor_request") == successor, "the lease names another successor")
    s.granted(ticket_id, s.b)
    doc = s.ticket(successor, s.a)
    require(doc["done"] is False, "the successor is not waiting")
    again = doc["metadata"]["created_at"]
    require(abs(again - created) < 0.01, f"successor created_at {again}, original {created}")


@check("preempt.delete_no_successor", "4")
def _delete_no_successor(s: Suite) -> None:
    """DELETE ?requeue=false during a notice says the job needs no successor."""
    victim, _, ticket_id = _in_notice(s)
    done = s.release(victim["id"], s.a, requeue=False)
    require(not done.get("successor_request"), "requeue=false still queued a successor")
    ended = s.read(victim["id"], s.a)
    require(ended["phase"] == "preempted", f"phase is {ended['phase']}")
    require(not ended.get("successor_request"), "the ended lease names a successor")
    s.granted(ticket_id, s.b)
    require(not s.queue(), "something was queued in the lease's place")


@check("preempt.equal_never", "4")
def _equal(s: Suite) -> None:
    """An equal or worse class never preempts."""
    victim = s.grant(s.a, s.cards, priority=2, caps=NOTICE, grace=5)
    same = s.enqueue(s.b, s.cards, priority=2)
    worse = s.enqueue(s.b, s.cards, priority=3)
    s.settle()
    time.sleep(s.real(10))
    lease = s.renew(victim["id"], s.a)
    require(lease["phase"] == "active" and lease["preemption"] is None, "preempted by an equal")
    for ticket_id in (same, worse):
        require(s.ticket(ticket_id, s.b)["done"] is False, "a request was granted")


@check("preempt.free_first", "4")
def _free_first(s: Suite) -> None:
    """Free cards are used before anything is preempted."""
    victim = s.grant(s.a, [s.cards[0]], priority=3, caps=NOTICE)
    lease = s.grant(s.b, None, priority=1, count=1)
    require(s.cards[0] not in lease["devices"], "a held card was given while others were free")
    s.settle()
    require(s.renew(victim["id"], s.a)["preemption"] is None, "a notice although cards were free")


@check("preempt.not_opted_in", "4")
def _never_cut(s: Suite) -> None:
    """Without preempt_notice nothing is ever cut, the benchmark role included."""
    first, rest = s.cards[0], s.cards[1:]
    plain = s.grant(s.a, [first], priority=3, grace=5)
    bench = s.grant(s.a, rest, priority=3, grace=5, client=BENCH)
    for lease in (plain, bench):
        require(lease.get("preempt_mode") == "ask", f"preempt_mode {lease.get('preempt_mode')}")
    ticket_id = s.enqueue(s.b, s.cards, priority=1)
    s.settle()
    time.sleep(2 * s.real(5) + 0.2)
    for lease, client in ((plain, None), (bench, BENCH)):
        doc = s.expect(
            s.call(
                "PATCH",
                f"/api/leases/{lease['id']}",
                s.a,
                body={"renew_time": "now"},
                client=client,
            ),
            200,
        )
        require(doc["phase"] != "preempted", "a lease that did not opt in was cut")
        _coherent(doc)
        notice = doc.get("preemption")
        require(notice is None or notice.get("at_deadline") == "asked", "a forced notice")
    require(len(s.standing()) == 2, "a lease that did not opt in is gone")
    require(s.ticket(ticket_id, s.b)["done"] is False, "granted over a lease that cannot be cut")


@check("preempt.guard_rules", "4")
def _guard_rules(s: Suite) -> None:
    """Guard: class 2 only, at most 75 minutes, a checkpoint before the next one."""
    background = s.grant(s.a, [s.cards[0]], priority=3, caps=NOTICE)
    s.expect(s.patch(background["id"], s.a, no_preempt_for_s=60), 403, "priority_not_allowed")
    lease = s.grant(s.b, [s.cards[1]], priority=2, caps=NOTICE)
    s.expect(s.patch(lease["id"], s.b, no_preempt_for_s=4501), 400, "no_preempt_too_long")
    short = max(10.0, 0.5 * s.speed)
    doc = s.renew(lease["id"], s.b, no_preempt_for_s=short)
    require(_number(doc.get("no_preempt_in_s")) and doc["no_preempt_in_s"] > 0, "no guard set")
    require(_number(doc.get("no_preempt_until")), "no no_preempt_until")
    time.sleep(s.real(short) + 0.2)
    doc = s.renew(lease["id"], s.b)
    require(not doc.get("no_preempt_in_s"), "the guard did not end")
    s.expect(s.patch(lease["id"], s.b, no_preempt_for_s=60), 400, "no_preempt_too_long")
    s.renew(lease["id"], s.b, checkpoint=True)
    doc = s.renew(lease["id"], s.b, no_preempt_for_s=4500)
    require(doc.get("no_preempt_in_s"), "no guard after a checkpoint")


@check("preempt.guard_blocks", "4")
def _guard_blocks(s: Suite) -> None:
    """A guarded lease is skipped, class 1 included, and blocked_by says so."""
    victim = s.grant(s.a, s.cards, priority=2, caps=NOTICE, grace=s.grace_s)
    s.renew(victim["id"], s.a, no_preempt_for_s=4500)
    ticket_id = s.enqueue(s.b, s.cards, priority=1)
    doc = s.waiting(ticket_id, s.b)
    blocked = {b["code"]: b for b in doc["metadata"].get("blocked_by", [])}
    require("guarded" in blocked, f"blocked_by is {sorted(blocked)}")
    guarded = blocked["guarded"]
    require(guarded.get("until") or guarded.get("until_in_s"), "guarded without `until`")
    lease = s.renew(victim["id"], s.a)
    require(lease["preemption"] is None and lease["phase"] == "active", "a guarded lease was cut")
    s.renew(victim["id"], s.a, no_preempt_for_s=0)
    s.wait_until(
        lambda: s.renew(victim["id"], s.a)["preemption"], "the notice once the guard is cleared"
    )


@check("preempt.guard_checkpoint", "4")
def _guard_checkpoint(s: Suite) -> None:
    """A checkpoint ends a guard; a waiting preemption's notice is in that same reply."""
    victim = s.grant(s.a, s.cards, priority=2, caps=NOTICE, grace=s.grace_s)
    s.renew(victim["id"], s.a, no_preempt_for_s=4500)
    doc = s.renew(victim["id"], s.a, checkpoint=True)
    require(not doc.get("no_preempt_in_s"), "a checkpoint did not end the guard")
    s.renew(victim["id"], s.a, checkpoint=True)
    s.renew(victim["id"], s.a, no_preempt_for_s=4500)
    ticket_id = s.enqueue(s.b, s.cards, priority=1)
    s.waiting(ticket_id, s.b)
    reply = s.renew(victim["id"], s.a, checkpoint=True)
    require(reply["preemption"], "the notice is not in the reply to the checkpoint")
    require(not reply.get("no_preempt_in_s"), "the guard stands beside the notice")


@check("preempt.shrink", "4")
def _shrink(s: Suite) -> None:
    """A holder with `shrink` gives back the cards asked for and goes on with the rest."""
    first = s.cards[0]
    victim = s.grant(s.a, s.cards, priority=3, caps=NOTICE_SHRINK, grace=s.grace_s)
    ticket_id = s.enqueue(s.b, [first], priority=1)
    notice = s.wait_until(lambda: s.renew(victim["id"], s.a)["preemption"], "the notice")
    wanted = notice["devices"]
    require(first in wanted, f"the notice asks for {wanted}, not card {first}")
    require(len(wanted) < len(s.cards), "the notice asks for every card, nothing to keep")
    doc = s.renew(victim["id"], s.a, release_devices=wanted)
    require(sorted(doc["devices"]) == sorted(set(s.cards) - set(wanted)), f"kept {doc['devices']}")
    require(doc["phase"] == "active" and doc["preemption"] is None, "the notice is not over")
    lease = s.granted(ticket_id, s.b)
    require(lease["devices"] == [first], f"granted {lease['devices']}")


@check("preempt.by_hand", "4")
def _by_hand(s: Suite) -> None:
    """An admin preempts with the normal notice; a lease that cannot be cut is refused."""
    path = f"{BROKER}/preemptions"
    stuck = s.grant(s.a, [s.cards[0]], priority=3)
    body = {"lease_id": stuck["id"]}
    s.expect(s.call("POST", path, s.admin, body=body), 409, "not_preemptible")
    forced = {**body, "force_uncuttable": True}
    s.expect(s.call("POST", path, s.admin, body=forced), 403, "owner_session_required")
    lease = s.grant(s.b, [s.cards[1]], priority=3, caps=NOTICE, grace=s.grace_s)
    s.expect(s.call("POST", path, s.b, body={"lease_id": lease["id"]}), 403, "permission_denied")
    doc = s.expect(s.call("POST", path, s.admin, body={"lease_id": lease["id"]}), 202)
    s.validate(doc, "lease")
    notice = s.renew(lease["id"], s.b)["preemption"]
    require(notice and notice.get("reason_code") == "manual", f"notice is {_short(notice)}")


# --------------------------------------------------------------------------- checks: keys


@check("auth.whoami", "10")
def _whoami(s: Suite) -> None:
    """whoami says what each key is, and never returns the key."""
    for name, key, tenant in (("admin", s.admin, None), ("a", s.a, TENANT_A), ("b", s.b, TENANT_B)):
        response = s.call("GET", f"{BROKER}/whoami", key)
        doc = s.expect(response, 200)
        s.validate(doc, "whoami")
        require(key not in response.text, f"whoami returned key {name}")
        require(doc.get("authenticated") is True, f"key {name} is not authenticated")
        may = doc.get("may", {})
        if name == "admin":
            require(doc.get("scope") == "admin" and may.get("change_policy") is True, "not admin")
            continue
        require(doc.get("scope") == "inference", f"key {name} scope {doc.get('scope')}")
        require("admin" not in doc.get("scopes", []), f"key {name} has admin")
        require(may.get("take_leases") is True and may.get("change_policy") is False, "may wrong")
        require(doc.get("tenant") == tenant, f"key {name} counts as {doc.get('tenant')}")
        require(doc.get("principal", {}).get("key_id") == s.key_ids[name], "key_id changed")
    doc = s.get(f"{BROKER}/whoami", s.a, client=BENCH)
    require(doc.get("tenant") == BENCH and doc.get("priority_ceiling") == 2, "label not used")
    rows = {t["name"]: t["priority_ceiling"] for t in doc.get("tenants", [])}
    require(rows == {TENANT_A: 1, BENCH: 2}, f"key a may act as {rows}")


@check("auth.missing_invalid_denied", "10")
def _auth_codes(s: Suite) -> None:
    """missing_api_key, invalid_api_key and permission_denied are told apart."""
    none = s.call("GET", f"{BROKER}/whoami", None)
    if none.status_code == 200:
        # A server may let a local caller in without a key; it must then say so.
        require(s.body(none).get("authenticated") is False, "no key, but `authenticated`")
    else:
        s.expect(none, 401, "missing_api_key")
        s.expect(s.call("GET", f"{BROKER}/policy", None), 401, "missing_api_key")
    wrong = "cf-wrong-" + uuid.uuid4().hex
    s.expect(s.call("GET", f"{BROKER}/whoami", wrong), 401, "invalid_api_key")
    s.expect(s.call("GET", f"{BROKER}/state", wrong), 401, "invalid_api_key")
    s.expect(s.post(wrong, s.lease_body([s.cards[0]])), 401, "invalid_api_key")
    s.expect(s.call("GET", f"{BROKER}/policy", s.a), 403, "permission_denied")
    require(not s.standing(), "a wrong key took a lease")


@check("auth.no_self_raise", "10")
def _no_raise(s: Suite) -> None:
    """A key below admin can never raise its own ceiling or a tenant's, or lend cards."""
    s.policy_dirty = True
    key_id = s.key_ids["a"]
    row = {"key_id": key_id, "tenants": [BENCH], "default_tenant": BENCH}
    reservation = {
        "kind": "reserve_devices",
        "devices": [s.cards[0]],
        "tenant": TENANT_A,
        "until": s.server_now() + 3600,
    }
    attempts: list[tuple[str, str, Any]] = [
        ("PATCH", f"{BROKER}/tenants/{BENCH}", {"priority_ceiling": 1}),
        ("PUT", f"{BROKER}/keys/{key_id}/policy", row),
        ("PUT", f"{BROKER}/policy", s.policy),
        ("POST", f"{BROKER}/overrides", reservation),
    ]
    for method, path, body in attempts:
        response = s.call(method, path, s.a, body=body)
        if method == "POST" and response.status_code == 201:
            made = response.json().get("id")
            s.call("DELETE", f"{BROKER}/overrides/{made}", s.a)
        s.expect(response, 403, "permission_denied")
    rows = {t["name"]: t for t in s.get(f"{BROKER}/tenants")["tenants"]}
    require(rows[BENCH]["priority_ceiling"] == 2, "the ceiling changed")


@check("auth.credential_in_query", "10")
def _query(s: Suite) -> None:
    """Every listed credential name in a query string is refused."""
    for path in ("whoami", "state"):
        for name in CREDENTIAL_NAMES:
            params = {name: DUMMY_CREDENTIAL}
            response = s.call("GET", f"{BROKER}/{path}", s.a, params=params)
            doc = s.body(response)
            require(
                response.status_code == 400 and _code(doc) == "credential_in_query",
                f"?{name}= on {path}: {response.status_code} {_code(doc) or ''}",
            )


# --------------------------------------------------------------------------- checks: owner


@check("overrides.reserve", "11")
def _reserve(s: Suite) -> None:
    """Reserved cards go to nobody but the named tenant; `owner` means to no program."""
    first = s.cards[0]
    mark = s.reserve([first], "owner", client_ref="cf-lend")
    require(mark.get("origin") == "key" and mark.get("mine") is True, "origin/mine wrong")
    require(mark.get("client_ref") == "cf-lend" and mark.get("devices") == [first], "not as sent")
    ticket_id = s.enqueue(s.b, [first], priority=1)
    doc = s.waiting(ticket_id, s.b)
    codes = [b["code"] for b in doc["metadata"].get("blocked_by", [])]
    require("reserved" in codes, f"blocked_by is {codes}")
    vt1 = s.post(s.a, s.vt1_body([first], priority=1), problem=False)
    refusal = s.expect(vt1, 409, "lease_conflict")
    detail = refusal["error"].get("studioforge") or {}
    require(detail.get("code") == "reserved", f"error.studioforge.code is {detail.get('code')}")
    device = next(d for d in s.state()["devices"] if d["index"] == first)
    require(device["status"] == "reserved", f"card status is {device['status']}")
    require(device.get("reserved_by_override") == mark["id"], "reserved_by_override missing")
    clash = s.override(
        kind="reserve_devices",
        devices=[first],
        tenant=None,
        until=s.server_now() + max(3600.0, 600.0 * s.speed),
    )
    s.expect(clash, 409, "override_conflict")
    endless = s.override(kind="reserve_devices", devices=[s.cards[1]], tenant=None)
    body = s.expect(endless, 400, "invalid_request_error")
    require(_param(body) == "until", f"param is {_param(body)}, not until")
    path = f"{BROKER}/overrides/{mark['id']}"
    s.expect(s.call("DELETE", path, s.b), 403)
    seen = {o["id"]: o for o in s.get(f"{BROKER}/overrides", s.b)["overrides"]}
    require(mark["id"] in seen and seen[mark["id"]].get("mine") is not True, "not listed/mine")
    cleared = s.expect(s.call("DELETE", path, s.admin), 200)
    s.validate(cleared, "override")
    s.expect(s.call("DELETE", path, s.admin), 404, "override_not_found")
    s.granted(ticket_id, s.b)


@check("overrides.reserve_tenant", "11")
def _reserve_tenant(s: Suite) -> None:
    """A reservation for a tenant lets that tenant in and nobody else."""
    first = s.cards[0]
    s.reserve([first], TENANT_B)
    ticket_id = s.enqueue(s.a, [first], priority=1)
    s.waiting(ticket_id, s.a)
    lease = s.grant(s.b, [first], priority=3)
    require(lease["devices"] == [first], "the named tenant did not get the card")


@check("overrides.not_your_override", "11")
def _not_your_override(s: Suite) -> None:
    """A key clears only what that same key made, another admin key included."""
    other = s.target.admin_key_2
    if not other:
        raise Skip(f"no second admin key (Target.admin_key_2, {ENV_ADMIN_2})")
    mine = s.reserve([s.cards[0]], "owner")
    theirs = s.reserve([s.cards[1]], "owner", key=other)
    for key, mark in ((other, mine), (s.admin, theirs)):
        response = s.call("DELETE", f"{BROKER}/overrides/{mark['id']}", key)
        s.expect(response, 403, "not_your_override")
    rows = {o["id"]: o for o in s.get(f"{BROKER}/overrides", other)["overrides"]}
    require(set(rows) >= {mine["id"], theirs["id"]}, "a refused DELETE removed an override")
    require(rows[theirs["id"]].get("mine") is True, "`mine` is not set for the maker")
    require(rows[mine["id"]].get("mine") is not True, "`mine` is set for another key")
    s.expect(s.call("DELETE", f"{BROKER}/overrides/{theirs['id']}", other), 200)
    s.expect(s.call("DELETE", f"{BROKER}/overrides/{mine['id']}", s.admin), 200)


@check("overrides.reserve_preempt", "11")
def _reserve_preempt(s: Suite) -> None:
    """With preempt: true holders get the notice; one that cannot be cut is waited for."""
    first, second = s.cards[0], s.cards[1]
    cut = s.grant(s.a, [first], priority=1, caps=NOTICE, grace=s.grace_s)
    stuck = s.grant(s.b, [second], priority=3)
    mark = s.reserve([first, second], "owner", preempt=True)
    notice = s.wait_until(lambda: s.renew(cut["id"], s.a)["preemption"], "the notice")
    require(notice.get("reason_code") == "reservation", f"reason {notice.get('reason_code')}")
    rows = {o["id"]: o for o in s.get(f"{BROKER}/overrides")["overrides"]}
    require(stuck["id"] in rows[mark["id"]].get("waiting_for", []), "waiting_for omits a holder")

    def gone() -> bool:
        return s.read(cut["id"], s.a)["phase"] == "preempted"

    s.wait_until(gone, "the cuttable lease to be preempted", s.real(s.grace_s) + s.patience)
    kept = s.renew(stuck["id"], s.b)
    require(kept["phase"] in ("active", "preempting"), f"an uncuttable lease is {kept['phase']}")
    asked = kept["preemption"]
    require(asked is None or asked.get("at_deadline") == "asked", "a forced notice")
    require(stuck["devices"] == kept["devices"], "an uncuttable lease lost a card")


@check("audit.entries", "11")
def _audit(s: Suite) -> None:
    """Overrides are audited, and the audit is for admins."""
    s.reserve([s.cards[0]], "owner")
    doc = s.get(f"{BROKER}/audit", params={"limit": 50})
    require(doc.get("count") == len(doc.get("entries", [])), "count does not match")
    for entry in doc["entries"]:
        s.validate(entry, "audit-entry")
    actions = [e.get("action") for e in doc["entries"]]
    require("broker.override_set" in actions, "the override was not audited")
    require(s.admin not in json.dumps(doc), "the audit holds a key")
    s.expect(s.call("GET", f"{BROKER}/audit", s.a), 403, "permission_denied")


@check("policy.document", "12")
def _policy(s: Suite) -> None:
    """The policy reads back as stored, and a wrong one changes nothing."""
    before = s.get(f"{BROKER}/policy")
    s.validate(before, "policy")
    require({t["name"] for t in before["tenants"]} == {TENANT_A, TENANT_B, BENCH}, "tenants")
    s.policy_dirty = True
    bad = {"schema": "studioforge.broker.policy/v1", "tenants": [{"name": "Not Allowed"}]}
    s.expect(s.call("PUT", f"{BROKER}/policy", s.admin, body=bad), 400, "invalid_policy")
    require(s.get(f"{BROKER}/policy") == before, "a refused policy changed something")


# --------------------------------------------------------------------------- checks: status


@check("state.document", "13")
def _state(s: Suite) -> None:
    """The state document is complete and shows what stands."""
    lease = s.grant(s.a, [s.cards[0]])
    ticket_id = s.enqueue(s.b, [s.cards[0]])
    doc = s.state(s.b)
    require(doc.get("schema") == "studioforge.broker.state/v1", "wrong schema name")
    for name in (
        "generated_at",
        "mode",
        "ready",
        "epoch",
        "devices",
        "host_memory",
        "leases",
        "requests",
        "tenants",
        "residents",
        "unleased",
        "overrides",
        "windows",
    ):
        require(name in doc, f"state has no `{name}`")
    require(doc["mode"] == "enforce" and doc["ready"] is True, "not enforcing and ready")
    card = next(d for d in doc["devices"] if d["index"] == s.cards[0])
    require(card["status"] == "leased" and card["lease_ids"] == [lease["id"]], "card not leased")
    require([x["id"] for x in doc["leases"]] == [lease["id"]], "leases differ")
    require([r["id"] for r in doc["requests"]] == [ticket_id], "requests differ")
    require(doc["requests"][0]["mine"] is True and doc["leases"][0]["mine"] is False, "mine")


@check("privacy.other_tenants", "13")
def _privacy(s: Suite) -> None:
    """A caller below admin sees no job_id or label of another tenant."""
    job, label = "cfsecretjob", "cfsecretlabel"
    lease = s.grant(s.a, s.cards, job_id=job, label=label)
    s.enqueue(s.a, s.cards, job_id="cfsecretjob2", label=label, client=BENCH)
    for path in (f"{BROKER}/state", f"{BROKER}/requests", "/api/leases"):
        text = s.call("GET", path, s.b).text
        for secret in (job, "cfsecretjob2", label):
            require(secret not in text, f"{path} shows another tenant's {secret}")
    one = s.call("GET", f"/api/leases/{lease['id']}", s.b)
    require(job not in one.text and label not in one.text, "GET lease shows job_id or label")
    row = next(x for x in s.state(s.admin)["leases"] if x["id"] == lease["id"])
    require(row.get("job_id") == job, "an admin does not see job_id")
    mine = next(x for x in s.state(s.a)["leases"] if x["id"] == lease["id"])
    require(mine.get("job_id") == job, "the holder does not see its own job_id")


def _sse(lines: Iterator[str]) -> Iterator[dict[str, str]]:
    frame: dict[str, str] = {}
    for line in lines:
        if not line:
            if "data" in frame:
                yield frame
            frame = {}
        elif not line.startswith(":"):
            name, _, value = line.partition(":")
            value = value.removeprefix(" ")
            frame[name] = f"{frame[name]}\n{value}" if name in frame else value


class _EventStream:
    def __init__(self, s: Suite, key: str, last_id: str | None = None) -> None:
        self.s = s
        headers = {"Authorization": f"Bearer {key}", "Accept": "text/event-stream"}
        if last_id is not None:
            headers["Last-Event-ID"] = last_id
        self._context = s.http.stream(
            "GET", f"{BROKER}/events", headers=headers, timeout=httpx.Timeout(20.0)
        )

    def __enter__(self) -> _EventStream:
        self.response = self._context.__enter__()
        try:
            status = self.response.status_code
            require(status == 200, f"GET events answered {status}")
            kind = self.response.headers.get("content-type", "")
            require(kind.startswith("text/event-stream"), f"events content type is {kind}")
        except BaseException:
            self._context.__exit__(None, None, None)
            raise
        self._deadline = time.monotonic() + self.s.patience
        self._frames = _sse(self._lines())
        return self

    def _lines(self) -> Iterator[str]:
        for line in self.response.iter_lines():
            require(time.monotonic() < self._deadline, "the awaited event did not come")
            yield line

    def __exit__(self, *exc: object) -> None:
        self._context.__exit__(None, None, None)

    def until(self, kind: str, ticket_id: str) -> tuple[dict[str, Any], list[int]]:
        """Read to the ``kind`` event of a request. Returns it and every id seen."""
        seen: list[int] = []
        self._deadline = time.monotonic() + self.s.patience
        try:
            for frame in self._frames:
                event = json.loads(frame["data"])
                self.s.validate(event, "event")
                require(frame.get("id") == event.get("id"), "SSE id differs from the event id")
                require(frame.get("event") == event.get("type"), "SSE event differs from type")
                seen.append(int(event["id"]))
                about = event.get("data", {}).get("request_id") or event.get("subject", "")
                if event["type"].endswith(kind) and str(about).endswith(ticket_id):
                    return event, seen
        except httpx.ReadTimeout:
            raise CheckFailed(f"no {kind} event for {ticket_id}") from None
        raise CheckFailed(f"the stream ended before {kind} for {ticket_id}")


@check("events.resume", "8")
def _events(s: Suite) -> None:
    """Events are CloudEvents with rising ids; Last-Event-ID resumes without a gap."""
    s.hold_all()
    with _EventStream(s, s.b) as stream:
        ticket_id = s.enqueue(s.b, [s.cards[0]])
        queued, seen = stream.until("request.queued", ticket_id)
    require(seen == sorted(set(seen)), f"ids do not rise: {seen}")
    require(queued.get("specversion") == "1.0", "not CloudEvents 1.0")
    require(queued.get("source") == "/studioforge/broker", "wrong source")
    s.cancel(ticket_id, s.b)
    with _EventStream(s, s.b, queued["id"]) as stream:
        _, later = stream.until("request.ended", ticket_id)
    require(all(i > int(queued["id"]) for i in later), f"old events replayed: {later}")
    require(later == sorted(set(later)), f"ids do not rise after resume: {later}")


@check("events.connect_comment", "8")
def _connect_comment(s: Suite) -> None:
    """A comment line comes at once on connecting."""
    # "At once": well before the first 15 s keep-alive.
    limit = min(5.0, max(0.2, 0.5 * s.real(15)))
    headers = {"Authorization": f"Bearer {s.b}", "Accept": "text/event-stream"}
    timeout = httpx.Timeout(20.0)
    with s.http.stream("GET", f"{BROKER}/events", headers=headers, timeout=timeout) as response:
        require(response.status_code == 200, f"GET events answered {response.status_code}")
        started = time.monotonic()
        try:
            found = any(
                line.startswith(":") or time.monotonic() - started > limit
                for line in response.iter_lines()
            )
        except httpx.ReadTimeout:
            raise CheckFailed("no line at all after connecting") from None
        elapsed = time.monotonic() - started
    require(found and elapsed <= limit, f"no comment line within {limit:.1f} s of connecting")


@check("errors.problem_json", "8")
def _problem(s: Suite) -> None:
    """Broker routes answer problem+json; /api/leases does so only when Accept asks."""

    def problem(response: httpx.Response, status: int, code: str) -> None:
        kind = response.headers.get("content-type", "")
        require(kind.startswith(PROBLEM), f"{response.request.url.path}: content type {kind}")
        doc = s.expect(response, status, code)
        for name in ("type", "title", "status", "detail", "code"):
            require(name in doc, f"problem without `{name}`")
        require(doc["status"] == status, "status in the body differs")
        require(doc["type"] == f"urn:studioforge:error:{code}", f"type is {doc['type']}")

    ticket = f"{BROKER}/requests/rq_cfnosuchrequest"
    problem(s.call("GET", ticket, s.a, problem=False), 404, "request_not_found")
    missing = "/api/leases/cfnosuchlease"
    body = {"renew_time": "now"}
    problem(s.call("PATCH", missing, s.a, body=body), 404, "lease_not_found")
    plain = s.call("PATCH", missing, s.a, body=body, problem=False)
    doc = s.expect(plain, 404, "lease_not_found")
    kind = plain.headers.get("content-type", "")
    require(kind.startswith("application/json"), f"vt.1 error has content type {kind}")
    require(isinstance(doc.get("error"), dict), "no vt.1 error object")


# --------------------------------------------------------------------------- running


def _select(only: Iterable[str] | None) -> list[Check]:
    if only is None:
        return list(CHECKS.values())
    patterns = [only] if isinstance(only, str) else list(only)
    for pattern in patterns:
        if not fnmatch.filter(CHECKS, pattern):
            raise ValueError(f"no check matches {pattern!r}")
    return [c for c in CHECKS.values() if any(fnmatch.fnmatch(c.id, p) for p in patterns)]


def _redact(text: str, target: Target) -> str:
    for key in (target.admin_key, target.key_a, target.key_b, target.admin_key_2):
        if key:
            text = text.replace(key, "<key>")
    return text


def _preflight(s: Suite) -> dict[str, Any]:
    """Look before touching anything. Returns the policy to put back afterwards."""

    def whoami(key: str, name: str) -> dict[str, Any]:
        response = s.call("GET", f"{BROKER}/whoami", key)
        if response.status_code != 200:
            raise ConformanceRefused(f"whoami with the {name} key: {response.status_code}")
        return response.json()

    admin, a, b = whoami(s.admin, "admin"), whoami(s.a, "A"), whoami(s.b, "B")
    if admin.get("scope") != "admin":
        raise ConformanceRefused("the admin key does not have the admin scope")
    if s.target.admin_key_2:
        second = whoami(s.target.admin_key_2, "second admin")
        ids = [(d.get("principal") or {}).get("key_id") for d in (admin, second)]
        if second.get("scope") != "admin" or ids[0] == ids[1]:
            raise ConformanceRefused("the second admin key must be another key with admin scope")
    for name, doc in (("a", a), ("b", b)):
        if doc.get("scope") != "inference":
            raise ConformanceRefused(f"key {name.upper()} must be an inference key")
        key_id = (doc.get("principal") or {}).get("key_id")
        if not key_id:
            raise ConformanceRefused(f"whoami gives no key_id for key {name.upper()}")
        s.key_ids[name] = key_id
    if s.key_ids["a"] == s.key_ids["b"]:
        raise ConformanceRefused("key A and key B must be different keys")
    if s.standing():
        raise ConformanceRefused("the server has standing leases; it is in use")
    if s.queue():
        raise ConformanceRefused("the server has waiting requests; it is in use")
    devices = s.get(f"{BROKER}/state")["devices"]
    s.cards = sorted(d["index"] for d in devices if d.get("status") in ("free", "resident"))[:16]
    if len(s.cards) < 2:
        raise ConformanceRefused("at least two cards with nothing on them are needed")
    return s.get(f"{BROKER}/policy")


def run_conformance(
    target: Target,
    *,
    only: Iterable[str] | None = None,
    allow_policy_reset: bool = False,
) -> Report:
    """Run the suite. ``only`` takes check ids or ``fnmatch`` patterns.

    The suite replaces the server's policy (and puts it back) and takes every card:
    ``allow_policy_reset=True`` says you know that.

    Raises :class:`ConformanceRefused` before anything is changed when the server
    is not fit to be tested, and ``ValueError`` for an unknown check id.
    """
    checks = _select(only)
    if not allow_policy_reset:
        raise ConformanceRefused(
            "the suite replaces the server's policy; pass allow_policy_reset=True "
            "(--allow-policy-reset) for a server that is not in use"
        )
    s = Suite(target)
    report = Report(url=target.url, speed=target.speed)
    try:
        try:
            previous = _preflight(s)
        except ConformanceRefused as exc:
            raise ConformanceRefused(_redact(str(exc), target)) from None
        except (CheckFailed, httpx.HTTPError, KeyError, ValueError) as exc:
            reason = _redact(_short(f"{type(exc).__name__}: {exc}"), target)
            raise ConformanceRefused(f"the server cannot be tested: {reason}") from None
        s.policy = suite_policy(s.key_ids["a"], s.key_ids["b"], s.speed)
        try:
            try:
                s.put_policy(s.policy)
            except (CheckFailed, httpx.HTTPError) as exc:
                reason = _redact(_short(str(exc)), target)
                raise ConformanceRefused(f"the test policy was refused: {reason}") from None
            for item in checks:
                report.results.append(_run_one(s, item))
        finally:
            try:
                s.cleanup()
            except Exception as exc:  # the policy must still be put back
                report.errors.append(_redact(_short(f"clean-up: {exc}"), target))
            try:
                s.put_policy(previous)
            except Exception as exc:
                report.errors.append(
                    _redact(_short(f"the previous policy was NOT restored: {exc}"), target)
                )
    finally:
        s.http.close()
    return report


def _run_one(s: Suite, item: Check) -> CheckResult:
    started = time.monotonic()
    status, reason = "pass", ""
    try:
        item.func(s)
    except Skip as exc:
        status, reason = "skip", str(exc)
    except CheckFailed as exc:
        status, reason = "fail", str(exc)
    except Exception as exc:  # a broken answer must fail one check, not the run
        status, reason = "fail", f"{type(exc).__name__}: {exc}"
    try:
        s.cleanup()
        if s.policy_dirty:
            s.put_policy(s.policy)
            s.policy_dirty = False
    except Exception as exc:
        status = "fail"
        reason = f"{reason}; clean-up: {exc}" if reason else f"clean-up: {exc}"
    return CheckResult(
        item.id,
        item.section,
        status,
        _redact(_short(reason, 400), s.target) if reason else "",
        round(time.monotonic() - started, 3),
    )


def main(argv: list[str] | None = None) -> int:
    """CLI. Exit 0: conforms; 1: a check failed; 2: refused or wrong usage."""
    parser = argparse.ArgumentParser(
        prog="python -m studioforge_tenant.testing.conformance",
        description="Conformance suite for the vt.2 broker contract.",
        epilog=f"Keys are read from {ENV_ADMIN}, {ENV_KEY_A}, {ENV_KEY_B} and, if set, "
        f"{ENV_ADMIN_2}.",
        allow_abbrev=False,
    )
    parser.add_argument("--url", help="the server under test, e.g. http://127.0.0.1:<port>")
    parser.add_argument(
        "--allow-policy-reset",
        action="store_true",
        help="replace the server's policy and take every card (never on a server in use)",
    )
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument("--only", action="append", metavar="ID", help="check id or pattern")
    parser.add_argument("--schema-dir", help="contracts/broker/schemas (needs jsonschema)")
    parser.add_argument("--speed", type=float, default=1.0, help="server seconds per second")
    parser.add_argument("--list", action="store_true", help="list the checks and exit")
    args = parser.parse_args(argv)
    if args.list:
        for item in CHECKS.values():
            print(f"{item.id}  [{item.section}]  {item.doc.splitlines()[0]}")
        return 0
    if not args.url:
        parser.error("--url is required")
    missing = [name for name in (ENV_ADMIN, ENV_KEY_A, ENV_KEY_B) if not os.environ.get(name)]
    if missing:
        print(f"set {', '.join(missing)} in the environment", file=sys.stderr)
        return 2
    target = Target(
        url=args.url,
        admin_key=os.environ[ENV_ADMIN],
        key_a=os.environ[ENV_KEY_A],
        key_b=os.environ[ENV_KEY_B],
        schema_dir=args.schema_dir,
        speed=args.speed,
        admin_key_2=os.environ.get(ENV_ADMIN_2) or None,
    )
    try:
        report = run_conformance(target, only=args.only, allow_policy_reset=args.allow_policy_reset)
    except (ConformanceRefused, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    print(report.to_json() if args.json else report)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
