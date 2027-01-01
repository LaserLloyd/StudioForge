# SPDX-License-Identifier: MIT-0
"""The ``vt.2`` contract files agree with themselves and with each other (docs/BROKER.md).

No server is involved: schemas, ``openapi.yaml``, ``errors.json``, the example
policies and the two normative pages are read from disk and held against one
another, and against the settings the conformance suite runs a server under, the
broker's own routes and limits, and what a real ``BrokerService`` writes down.
"""

from __future__ import annotations

import copy
import json
import re
import sqlite3
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import referencing
import yaml
from jsonschema import Draft202012Validator
from referencing.jsonschema import DRAFT202012

REPO_ROOT = Path(__file__).resolve().parents[3]
SDK_SRC = REPO_ROOT / "packages" / "studioforge-tenant" / "src"
if str(SDK_SRC) not in sys.path:
    sys.path.insert(0, str(SDK_SRC))

from studioforge_tenant.testing import conformance, fake_broker  # noqa: E402

from studioforge.broker import classic  # noqa: E402
from studioforge.broker.api import _ROUTES, BrokerApi, Call  # noqa: E402
from studioforge.broker.api import BASE as API_BASE  # noqa: E402
from studioforge.broker.model import Caller, Clock, Limits  # noqa: E402
from studioforge.broker.policy import PolicyBook, PolicyError  # noqa: E402
from studioforge.broker.service import BrokerService  # noqa: E402
from studioforge.broker.store import BrokerStore  # noqa: E402
from tests.unit.broker.core_server import Keys, World  # noqa: E402

DOCS = REPO_ROOT / "docs"
CONTRACT = DOCS / "contracts" / "broker"
SCHEMA_DIR = CONTRACT / "schemas"
BASE = "https://contract.invalid/"


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


SCHEMAS = {p.name.removesuffix(".schema.json"): _load(p) for p in SCHEMA_DIR.glob("*.json")}
OPENAPI = yaml.safe_load((CONTRACT / "openapi.yaml").read_text(encoding="utf-8"))
ERRORS = _load(CONTRACT / "errors.json")
BROKER_MD = (DOCS / "BROKER.md").read_text(encoding="utf-8")
TENANTS_MD = (DOCS / "TENANTS.md").read_text(encoding="utf-8")
EXAMPLES = sorted((CONTRACT / "examples").glob("*.json"))
NEW_FILES = sorted([DOCS / "BROKER.md", *[p for p in CONTRACT.rglob("*") if p.is_file()]])


def _resource(doc: Any) -> referencing.Resource:
    return referencing.Resource.from_contents(doc, default_specification=DRAFT202012)


REGISTRY = referencing.Registry().with_resources(
    [(f"{BASE}schemas/{name}.schema.json", _resource(doc)) for name, doc in SCHEMAS.items()]
    + [(f"{BASE}openapi.yaml", _resource(OPENAPI))]
)


def _errors(doc: Any, schema: Any) -> list[str]:
    """Validation errors of ``doc``; ``schema`` is a ref under the contract folder or inline."""
    if isinstance(schema, str):
        schema = {"$ref": BASE + schema}
    elif "$ref" in schema:
        ref = schema["$ref"]
        base = f"{BASE}openapi.yaml" if ref.startswith("#") else BASE
        schema = {**schema, "$ref": base + ref if ref.startswith("#") else BASE + ref}
    validator = Draft202012Validator(schema, registry=REGISTRY)
    return [f"{e.json_path}: {e.message}" for e in validator.iter_errors(doc)]


def _walk(node: Any) -> Iterator[dict[str, Any]]:
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value)


# --------------------------------------------------------------------------- the files


@pytest.mark.parametrize("path", NEW_FILES, ids=lambda p: p.name)
def test_every_new_contract_file_has_an_spdx_marker(path: Path) -> None:
    head = path.read_text(encoding="utf-8")[:600]
    assert "SPDX-License-Identifier: MIT-0" in head


@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_schema_is_valid_draft_2020_12(name: str) -> None:
    assert SCHEMAS[name]["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    Draft202012Validator.check_schema(SCHEMAS[name])


@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_every_ref_in_a_schema_resolves(name: str) -> None:
    resolver = REGISTRY.resolver(f"{BASE}schemas/{name}.schema.json")
    for node in _walk(SCHEMAS[name]):
        if "$ref" in node:
            resolver.lookup(node["$ref"])


def test_every_ref_in_openapi_resolves() -> None:
    resolver = REGISTRY.resolver(f"{BASE}openapi.yaml")
    refs = [node["$ref"] for node in _walk(OPENAPI) if "$ref" in node]
    assert refs
    for ref in refs:
        resolver.lookup(ref)


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_example_policy_validates_and_names_only_declared_tenants(path: Path) -> None:
    policy = _load(path)
    assert _errors(policy, "schemas/policy.schema.json") == []
    declared = {t["name"] for t in policy["tenants"]}
    for row in policy.get("keys", []):
        assert row["default_tenant"] in row["tenants"], row["key_id"]
        assert set(row["tenants"]) <= declared, row["key_id"]
        assert {r["tenant"] for r in row.get("model_rules", [])} <= declared, row["key_id"]
    for window in policy.get("windows", []):
        assert set(window["tenants"]) <= declared


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_a_label_nobody_mapped_is_no_benchmark(path: Path) -> None:
    """The default tenant of every key is a neutral row (review A5)."""
    policy = _load(path)
    tenants = {t["name"]: t for t in policy["tenants"]}
    assert any(t.get("labels") for t in tenants.values())
    for row in policy["keys"]:
        default = tenants[row["default_tenant"]]
        if any(tenants[name].get("role") == "benchmark" for name in row["tenants"]):
            assert not default.get("role"), row["key_id"]


def test_there_are_two_example_policies() -> None:
    assert len(EXAMPLES) == 2


# --------------------------------------------------------------------------- errors


def _check_retry(entry: dict[str, Any]) -> None:
    assert entry["retry"] in {"never", "after_s", "after_change"}, entry["code"]
    advised = entry["retry_after_default_s"]
    if entry["retry"] == "after_s":
        assert isinstance(advised, int) and advised > 0, entry["code"]
    else:
        assert advised is None, entry["code"]


def test_error_codes_are_unique_and_have_a_legal_status() -> None:
    # A ticket may end with the code an HTTP refusal also uses, so each list is its own.
    for entries in (ERRORS["errors"], ERRORS["operation_errors"]):
        codes = [e["code"] for e in entries]
        assert len(codes) == len(set(codes))
    for entry in ERRORS["errors"]:
        assert re.fullmatch(r"[a-z0-9_]+", entry["code"])
        assert entry["status"] in {400, 401, 403, 404, 409, 422, 429, 503, 507}, entry["code"]
        assert "retryable" not in entry
        _check_retry(entry)
        assert entry["meaning"] and entry["client_action"]


def test_the_cases_of_lease_conflict_are_listed_and_known_to_the_suite() -> None:
    cases = ERRORS["cases"]["lease_conflict"]
    codes = [c["code"] for c in cases]
    assert len(codes) == len(set(codes))
    assert set(codes) == set(conformance.CONFLICT_CASES)
    for case in cases:
        _check_retry(case)
        assert case["meaning"] and case["since"] in {"vt.1", "vt.2"}, case["code"]


def test_every_error_code_is_documented_or_older_than_vt2() -> None:
    undocumented = [
        e["code"]
        for e in ERRORS["errors"]
        if e.get("since") != "vt.1" and not re.search(rf"\b{e['code']}\b", BROKER_MD)
    ]
    assert not undocumented, f"in errors.json, not in BROKER.md, not vt.1: {undocumented}"


def test_status_and_code_pairs_on_the_page_match_the_catalogue() -> None:
    catalogue = {e["code"]: e["status"] for e in ERRORS["errors"]}
    pairs = re.findall(r"`(\d{3})\s+([a-z0-9_]+)`", BROKER_MD)
    assert pairs
    for status, code in pairs:
        assert catalogue.get(code) == int(status), f"{status} {code}"


def test_the_table_of_new_codes_matches_the_catalogue() -> None:
    section = BROKER_MD.split("## 8.", 1)[1].split("\n## ", 1)[0]
    listed: dict[str, int] = {}
    for line in section.splitlines():
        match = re.match(r"^\| (\d{3})[^|]*\|(.*)\|$", line)
        if match:
            for code in re.findall(r"`([a-z0-9_]+)`", re.sub(r"\([^)]*\)", "", match[2])):
                assert code not in listed, code
                listed[code] = int(match[1])
    catalogue = {e["code"]: e for e in ERRORS["errors"]}
    for code, status in listed.items():
        assert catalogue[code]["status"] == status, code
    new = {code for code, e in catalogue.items() if e.get("since") == "vt.2"}
    assert new <= set(listed), new - set(listed)


def test_operation_error_codes_match_the_ticket_schema() -> None:
    enum = SCHEMAS["operation"]["properties"]["error"]["properties"]["code"]["enum"]
    assert sorted(enum) == sorted(e["code"] for e in ERRORS["operation_errors"])


# --------------------------------------------------------------------------- limits

_ROW = re.compile(r"^\|(.+?)\|(.+?)\|.*\|$")


def _section_12() -> dict[str, float | bool | None]:
    """``name -> default`` from the limits table."""
    text = BROKER_MD.split("## 12.", 1)[1].split("\n## ", 1)[0]
    limits: dict[str, float | bool | None] = {}
    words = {"null": None, "true": True, "false": False}
    for line in text.splitlines():
        match = _ROW.match(line)
        if not match:
            continue
        names = re.findall(r"`([a-z0-9_]+)`", match[1])
        values = re.findall(r"null|true|false|\d+", match[2])
        if names:
            assert len(names) == len(values), line
            for name, value in zip(names, values, strict=True):
                limits[name] = words[value] if value in words else float(value)
    return limits


@pytest.mark.parametrize("speed", [1.0, 100.0])
def test_the_suite_uses_only_settings_the_page_names(speed: float) -> None:
    limits = _section_12()
    used = conformance.suite_settings(speed)
    assert set(used) <= set(limits), set(used) - set(limits)
    for name in ("guard_max_s", "clamp_vt1", "vt1_refuse_occupied"):
        assert used[name] == limits[name], name


def test_the_suite_tries_every_credential_name_on_the_page() -> None:
    section = BROKER_MD.split("## 10.", 1)[1].split("\n## ", 1)[0]
    listed = re.search(r"query string \(([^)]*)\)", section)
    assert listed
    assert set(re.findall(r"`([a-z_]+)`", listed[1])) == set(conformance.CREDENTIAL_NAMES)


def test_limits_on_the_page_match_the_schemas() -> None:
    limits = _section_12()
    patch = SCHEMAS["lease-patch"]["properties"]
    request = SCHEMAS["lease-request"]["properties"]
    grace = request["termination_grace_period_seconds"]
    assert limits["guard_max_s"] == patch["no_preempt_for_s"]["maximum"] == 4500
    assert limits["grace_default_s"] == grace["default"]
    assert (grace["minimum"], grace["maximum"]) == (5, 180)
    assert "5-180" in BROKER_MD


@pytest.mark.parametrize("speed", [1.0, 100.0, 1000.0])
def test_the_suite_policy_validates(speed: float) -> None:
    policy = conformance.suite_policy("key-a", "key-b", speed)
    assert _errors(policy, "schemas/policy.schema.json") == []
    assert [t["name"] for t in policy["tenants"]] == ["tenant-a", "tenant-b", "bench"]


# --------------------------------------------------------------------------- openapi


def _operations() -> Iterator[tuple[str, str, dict[str, Any]]]:
    for path, item in OPENAPI["paths"].items():
        for method, operation in item.items():
            if method in {"get", "put", "post", "patch", "delete"}:
                yield method.upper(), path, operation


@pytest.mark.parametrize(
    "operation", list(_operations()), ids=lambda o: f"{o[0]} {o[1]}" if o else ""
)
def test_endpoint_has_a_response_schema(operation: tuple[str, str, dict[str, Any]]) -> None:
    responses = operation[2]["responses"]
    success = {code: r for code, r in responses.items() if str(code).startswith("2")}
    assert success, "no 2xx response"
    for code, response in success.items():
        content = response.get("content", {})
        assert content, f"{code} has no content"
        assert all("schema" in media for media in content.values()), f"{code} has no schema"


def test_every_embedded_example_validates() -> None:
    found = 0
    for node in _walk(OPENAPI):
        if "schema" not in node:
            continue
        values = [e["value"] for e in node.get("examples", {}).values()]
        if "example" in node:
            values.append(node["example"])
        for value in values:
            found += 1
            assert _errors(value, node["schema"]) == [], value
    assert found >= 6


# --------------------------------------------------------------------------- samples

PLAN: dict[str, Any] = {
    "schema": "studioforge.broker.plan/v1",
    "generated_at": 1.8e9,
    "mode": "observe",
    "cards": [
        {
            "index": 0,
            "class_key": "sm_120-32g",
            "status": "free",
            "total_gib": 32.0,
            "free_gib": 31.0,
            "now": None,
            "outside": None,
            "bookings": [],
            "kept_off": [],
        }
    ],
    "waiting": [],
    "host_memory": {"level": "ok", "promised": []},
    "system_disk": {},
    "model_disk": {},
}
LEASE = {
    "id": "ab12cd34ef56",
    "devices": [0],
    "holder": "conformance",
    "priority": 3,
    "state": "active",
    "phase": "active",
    "protocol": "vt.2",
    "preempt_mode": "requeue",
    "preemption": None,
    "kind": "other",
    "server_time": 1.8e9,
}
NOTICE = {
    "id": "pr_1",
    "reason_code": "higher_priority",
    "resource": "gpu",
    "devices": [0],
    "deadline_at": 1.8e9,
    "deadline_in_s": 45,
    "at_deadline": "forced",
    "seq": 1,
}
TICKET = {
    "name": "requests/rq_1",
    "done": False,
    "metadata": {
        "phase": "queued",
        "tenant": "tenant-a",
        "priority": 3,
        "created_at": 1.8e9,
        "age_s": 0,
        "waited_total_s": 0,
        "server_time": 1.8e9,
    },
}
EVENT = {
    "specversion": "1.0",
    "id": "7",
    "source": "/studioforge/broker",
    "type": "com.laserlloyd.studioforge.request.queued",
    "time": "2026-12-22T00:00:00Z",
    "datacontenttype": "application/json",
    "data": {"tenant": "tenant-a", "request_id": "rq_1"},
}
PROBLEM = {
    "type": "urn:studioforge:error:unsatisfiable",
    "title": "Unsatisfiable",
    "status": 422,
    "detail": "no",
    "code": "unsatisfiable",
}
POLICY = {
    "schema": "studioforge.broker.policy/v1",
    "tenants": [{"name": "tenant-a", "default_priority": 3, "priority_ceiling": 1}],
    "keys": [{"key_id": "k1", "tenants": ["tenant-a"], "default_tenant": "tenant-a"}],
}
STATE = {
    "schema": "studioforge.broker.state/v1",
    "generated_at": 1.8e9,
    "mode": "enforce",
    "ready": True,
    "epoch": 1,
    "devices": [{"index": 0, "status": "free", "total_gib": 24, "lease_ids": [], "occupied": None}],
    "host_memory": {"level": "ok"},
    "model_disk": {"level": "unknown"},
    "system_disk": {"level": "ok"},
    "leases": [],
    "requests": [],
    "tenants": [],
    "residents": [],
    "unleased": [],
    "overrides": [],
    "windows": [],
}
WHOAMI = {
    "schema": "studioforge.broker.whoami/v1",
    "authenticated": True,
    "principal": {"kind": "key", "key_id": "k1"},
    "scope": "inference",
    "scopes": ["read", "inference"],
    "tenant": "tenant-a",
    "tenants": [{"name": "tenant-a", "default_priority": 3, "priority_ceiling": 1}],
    "default_priority": 3,
    "priority_ceiling": 1,
    "server": {"protocols": ["vt.1", "vt.2"], "mode": "enforce"},
    "tenant_matched_by": "default",
    "server_time": 1.8e9,
}
RESERVATION = {"kind": "reserve_devices", "devices": [0], "tenant": "owner", "until": 1.8e9}
AUDIT = {
    "at": 1.8e9,
    "actor": "key:k1",
    "action": "broker.override_set",
    "target": "overrides/ov_1",
    "old": None,
    "new": {"devices": [0]},
}


def _with(doc: dict[str, Any], **changes: Any) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    out.update(changes)
    return out


def _without(doc: dict[str, Any], name: str) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    del out[name]
    return out


DECISION = {
    "id": 4,
    "at": 1.8e9,
    "kind": "grant",
    "rule": "asked",
    "tenant": "tenant-a",
    "priority": 3,
    "lease_id": "ab12cd34ef56",
    "devices": [0],
    "waited_s": 0.0,
}
COUNTERS = {
    **dict.fromkeys(("grants", "queued", "notices", "withdrawn", "drains"), 0),
    **dict.fromkeys(("undrains", "unloads", "restores", "expired"), 0),
    "refusals": {"reserved": 2},
    "preemptions": {},
    "wait_s": {
        name: {"le_1s": 1, "longest": 0.5} for name in ("interactive", "requested", "background")
    },
}
DECISIONS = {
    "mode": "enforce",
    "held_back": None,
    "saved": True,
    "counters": COUNTERS,
    "decisions": [DECISION],
    "count": 1,
    "next_before": None,
}
REHEARSAL = {
    "mode": "observe",
    "held_back": None,
    "would_decide": [],
    "would_do": {},
    "protected_models": 0,
    "host_memory": {"level": "ok", "commit_free_gib": 90.0, "available_gib": None},
    "waiting": 0,
}


#: ref -> (good documents, bad documents)
SAMPLES: dict[str, tuple[list[Any], list[Any]]] = {
    "lease-request": (
        [
            {},
            {"protocol": "vt.2", "queue": True, "priority": 1, "devices": [0, 1]},
            {"queue": True, "usage": {"pids": [4321]}},
            {"queue": True, "keepalive_s": 7200, "label": "a1b2c3"},
            {"claims": [{"name": "a", "count": 2}, {"name": "b", "optional": True}]},
        ],
        [
            {"priority": 0},
            {"keepalive_s": 7201},
            {"label": "two words"},
            {"usage": {"pids": [0]}},
            {"usage": {"names": ["x"]}},
            {"claims": []},
            {"claims": [{"name": "a", "mode": "shared"}]},
            {"termination_grace_period_seconds": 181},
            {"client_capabilities": ["teleport"]},
            {"job_id": "a title with spaces"},
            {"callback": {"url": "http://127.0.0.1/x"}},
        ],
    ),
    "lease": (
        [
            LEASE,
            _with(LEASE, phase="preempting", preemption=NOTICE),
            _with(LEASE, kind="benchmark", tenant_matched_by="label", renew_within_s=20),
        ],
        [
            _without(LEASE, "preempt_mode"),
            _without(LEASE, "kind"),
            _without(LEASE, "server_time"),
            _with(LEASE, preemption=_without(NOTICE, "seq")),
            _with(LEASE, tenant_matched_by="guess"),
            _with(LEASE, phase="vacating"),
            _with(LEASE, successor_request="requests/rq_1"),
            _with(LEASE, preemption=_without(NOTICE, "at_deadline")),
        ],
    ),
    "operation": (
        [
            TICKET,
            _with(TICKET, done=True, response={"lease": LEASE}),
            _with(TICKET, done=True, error={"code": "request_expired", "message": "no"}),
        ],
        [
            _with(TICKET, name="rq_1"),
            _with(TICKET, done=True),
            _with(TICKET, response={"lease": LEASE}),
            _with(
                TICKET,
                done=True,
                response={"lease": LEASE},
                error={"code": "request_expired", "message": "no"},
            ),
            _with(TICKET, done=True, error={"code": "preempted", "message": "no"}),
            _with(TICKET, metadata=_without(TICKET["metadata"], "waited_total_s")),
            _with(TICKET, metadata=_without(TICKET["metadata"], "server_time")),
            _with(TICKET, metadata=_without(TICKET["metadata"], "created_at")),
        ],
    ),
    "override": (
        [
            RESERVATION,
            {"kind": "priority", "target": {"tenant": "tenant-a"}, "priority": 1},
            {"kind": "pause_tenant", "target": {"tenant": "tenant-a"}},
            {
                "kind": "pause_tenant",
                "target": {"tenants": ["tenant-a", "tenant-b"]},
                "devices": [0, 1],
                "for_s": 7200,
            },
            _with(RESERVATION, tenant=None),
            {"kind": "reserve_devices", "tenant": "tenant-a", "count": 1, "starts_in_s": 60},
        ],
        [
            _without(RESERVATION, "tenant"),
            _without(RESERVATION, "devices"),
            {"kind": "priority", "target": {"tenant": "tenant-a"}},
            {"kind": "outrank_all"},
            {"kind": "outrank_all", "target": {"tenant": "a", "lease_id": "b"}},
            {"kind": "take_everything"},
            _with(RESERVATION, for_s=60),
            _with(RESERVATION, until=None, for_s=0),
            {"kind": "pause_tenant", "target": {"tenants": []}},
        ],
    ),
    "policy": (
        [POLICY, {"schema": "studioforge.broker.policy/v1", "tenants": []}],
        [
            _without(POLICY, "tenants"),
            _with(POLICY, schema="studioforge.broker.policy/v2"),
            _with(POLICY, extra=1),
            _with(POLICY, tenants=[{"name": "Upper Case"}]),
            _with(POLICY, tenants=[{"name": "a", "idle_evict_after": 1}]),
            _with(POLICY, keys=[{"key_id": "k", "tenants": [], "default_tenant": "a"}]),
            _with(POLICY, settings={"claim_s": "soon"}),
            _with(POLICY, tenants=[{"name": "a", "labels": [""]}]),
            _with(POLICY, tenants=[{"name": "a", "min_runtime_s": 3601}]),
            _with(POLICY, tenants=[{"name": "a", "reacquire_hold_s": 901}]),
            _with(POLICY, tenants=[{"name": "a", "host_memory_gib": 0}]),
            _with(POLICY, tenants=[{"name": "a", "host_memory_gib": 4097}]),
            _with(POLICY, tenants=[{"name": "a", "host_memory_gib": "64"}]),
        ],
    ),
    "lease-patch": (
        [
            {"renew_time": "now"},
            {"renew_time": "2026-12-22", "release_devices": [1]},
            {"checkpoint": True, "checkpoint_seq": 3, "no_preempt_for_s": 1200},
        ],
        [
            {},
            {"nonsense": 1},
            {"no_preempt_for_s": 4501},
            {"usage": {"names": ["x"]}},
            {"checkpoint_seq": -1},
        ],
    ),
    "request-patch": ([{"priority": 1}], [{}, {"priority": 4}, {"devices": [0]}]),
    "tenant-patch": (
        [
            {"priority_ceiling": 2},
            {"idle_evict_after": None},
            {"labels": ["cf-*"], "min_runtime_s": 0, "reacquire_hold_s": 0},
            {"host_memory_gib": 4096},
            {"host_memory_gib": None},
        ],
        [
            {},
            {"priority_ceiling": 0},
            {"name": "x"},
            {"idle_evict_after": 5},
            {"host_memory_gib": 0},
            {"host_memory_gib": 5000},
        ],
    ),
    "presence": (
        [{"present": True, "ttl_s": 90}],
        [{}, {"present": "yes"}, {"present": True, "ttl_s": 5}],
    ),
    "preemption-request": (
        [{"lease_id": "ab12"}],
        [{}, {"lease_id": "a b"}, {"lease_id": "ab", "force_uncuttable": "yes"}],
    ),
    "problem": (
        [PROBLEM, _with(PROBLEM, successor_request="rq_1", phase="preempted")],
        [
            _without(PROBLEM, "code"),
            _with(PROBLEM, status=200),
            _with(PROBLEM, type="oops"),
            _with(PROBLEM, successor_request="requests/rq_1"),
        ],
    ),
    "event": (
        [EVENT],
        [_with(EVENT, id="x"), _with(EVENT, type="something.else"), _with(EVENT, extra=1)],
    ),
    "state": (
        [STATE],
        [
            _without(STATE, "unleased"),
            _with(STATE, schema="x"),
            _with(STATE, devices=[_with(STATE["devices"][0], status="busy")]),
        ],
    ),
    "plan": (
        [PLAN],
        [
            _without(PLAN, "cards"),
            _with(PLAN, mode="off"),
            _with(PLAN, cards=[_without(PLAN["cards"][0], "now")]),
        ],
    ),
    "whoami": (
        [WHOAMI],
        [_without(WHOAMI, "server"), _with(WHOAMI, scope="owner"), _with(WHOAMI, scopes=["x"])],
    ),
    "override-patch": (
        [{"for_s": 3600}, {"devices": [1], "preempt": True}, {"until": 1.8e9}],
        [{}, {"for_s": 0}, {"until": 1.8e9, "for_s": 60}, {"kind": "pause_tenant"}],
    ),
    "audit-entry": (
        [AUDIT, _without(AUDIT, "actor"), _with(AUDIT, id=7, tenant=None)],
        [
            _without(AUDIT, "old"),
            _without(AUDIT, "new"),
            _with(AUDIT, actor="somebody"),
            _with(AUDIT, target="example/model"),
            _with(AUDIT, new="a model id"),
            _with(AUDIT, extra=1),
        ],
    ),
    "decisions": (
        [
            DECISIONS,
            _with(DECISIONS, decisions=[], count=0, next_before=17, held_back="unclean_stop"),
            _with(DECISIONS, decisions=[_with(DECISION, request_id="", kind="refuse")]),
            _with(DECISIONS, saved=False, held_back="switched_off"),
            _with(DECISIONS, decisions=[_with(DECISION, kind="unload", ref="dc_1")]),
        ],
        [
            _without(DECISIONS, "counters"),
            _without(DECISIONS, "saved"),
            _with(DECISIONS, decisions=[_with(DECISION, ref="17")]),
            _with(DECISIONS, mode="off"),
            _with(DECISIONS, decisions=[_without(DECISION, "id")]),
            _with(DECISIONS, decisions=[_with(DECISION, kind="guess")]),
            _with(DECISIONS, decisions=[_with(DECISION, request_id="17")]),
            _with(DECISIONS, decisions=[_with(DECISION, displaced=[{"what": "model"}])]),
        ],
    ),
    "rehearsal": (
        [REHEARSAL, _with(REHEARSAL, would_decide=[{"kind": "switch", "rule": "enforce"}])],
        [
            _without(REHEARSAL, "would_do"),
            _with(REHEARSAL, waiting=-1),
            _with(REHEARSAL, would_do={"GrantLease": 0}),
            _with(REHEARSAL, would_decide=[{"kind": "grant"}]),
        ],
    ),
    "common#/$defs/preemption": ([NOTICE], [_with(NOTICE, reason_code="because")]),
    "common#/$defs/claim": (
        [{"name": "a"}, {"name": "a", "mode": "shared", "vram_gib": 8}],
        [{"name": "A B"}, {"name": "a", "count": 0}, {"name": "a", "surprise": 1}],
    ),
}


def _schema_ref(ref: str) -> str:
    name, _, pointer = ref.partition("#")
    return f"schemas/{name}.schema.json" + (f"#{pointer}" if pointer else "")


def test_every_schema_has_samples() -> None:
    assert {ref.partition("#")[0] for ref in SAMPLES} == set(SCHEMAS)
    for name in ("lease-request", "operation", "override", "policy"):
        assert len(SAMPLES[name][1]) >= 3, name


@pytest.mark.parametrize(("ref", "doc"), [(r, d) for r, (good, _) in SAMPLES.items() for d in good])
def test_good_sample_validates(ref: str, doc: Any) -> None:
    assert _errors(doc, _schema_ref(ref)) == []


@pytest.mark.parametrize(("ref", "doc"), [(r, d) for r, (_, bad) in SAMPLES.items() for d in bad])
def test_bad_sample_is_refused(ref: str, doc: Any) -> None:
    assert _errors(doc, _schema_ref(ref))


# --------------------------------------------------------------------------- vt.1


def _tenants_md_acquire() -> dict[str, Any]:
    section = TENANTS_MD.split("### `POST /api/leases` — acquire", 1)[1]
    return json.loads(section.split("```json", 1)[1].split("```", 1)[0])


VT1_BODIES = [
    _tenants_md_acquire(),
    {"devices": [3], "holder": "speechforge"},
    {"devices": "auto", "holder": "imagegen", "count": 2, "priority": 3, "idle_ttl_s": None},
    {"holder": "harness-run", "min_free_gib": None, "prefer": None, "vacate_url": None},
    {
        "devices": [1],
        "holder": "bench-judge",
        "force": True,
        "exclusive": True,
        "instances": [{"model": "example/judge", "count": 2, "gpus": [1], "tag": "j"}],
    },
]


@pytest.mark.parametrize("body", VT1_BODIES)
def test_old_vt1_lease_request_still_validates(body: dict[str, Any]) -> None:
    assert _errors(body, "schemas/lease-request.schema.json") == []


def test_old_vt1_renew_body_still_validates() -> None:
    assert _errors({"renew_time": "<anything>"}, "schemas/lease-patch.schema.json") == []


# --------------------------------------------------------------------------- the server's own


def test_openapi_lists_every_route_of_the_broker() -> None:
    def shape(path: str) -> str:
        return re.sub(r"\{[^}]*\}|\(\[\^/\]\+\)", "{}", path)

    served = {(verb, shape(pattern.pattern)) for verb, pattern, _scope, _name in _ROUTES}
    served.add(("GET", f"{API_BASE}/events"))  # the stream is not in the table
    listed = {(method, shape(path)) for method, path, _ in _operations()}
    assert served <= listed, served - listed
    assert listed - served == {("GET", "/api/leases")}  # the server's own route


def test_the_limits_on_the_page_are_the_brokers_own() -> None:
    limits, built = _section_12(), Limits()
    assert {"queue_per_key", "vt1_preempts"} <= set(limits)
    for name, value in limits.items():
        assert getattr(built, name) == value, name


def test_the_memory_case_of_lease_vacating_is_listed() -> None:
    (case,) = ERRORS["cases"]["lease_vacating"]
    assert case["code"] == "host_memory"
    assert case["retry_after_default_s"] == classic.MEMORY_RETRY_S
    _check_retry(case)


def test_the_tenants_host_memory_goes_round() -> None:
    row = {"name": "tenant-a", "default_priority": 3, "priority_ceiling": 1}
    book = PolicyBook(_with(POLICY, tenants=[{**row, "host_memory_gib": 64}]))
    stored = book.document()
    assert _errors(stored, "schemas/policy.schema.json") == []
    assert stored["tenants"][0]["host_memory_gib"] == 64
    assert PolicyBook(stored).document() == stored
    fake_broker._check_policy(stored)  # the fake takes what the server writes
    changed = book.patch_tenant("tenant-a", {"host_memory_gib": None}).document()
    assert "host_memory_gib" not in changed
    for wrong in (0, 4097, "64"):
        with pytest.raises(PolicyError):
            book.patch_tenant("tenant-a", {"host_memory_gib": wrong})


def test_the_decisions_of_a_real_broker_validate() -> None:
    """A grant, a queue, a refusal, a preemption and its end, read by an admin and by each side."""
    now = [1000.0]
    world = World()
    store = BrokerStore(sqlite3.connect(":memory:", check_same_thread=False))
    store.create()

    def clock(at: float) -> Clock:
        return Clock(lambda: now[0], lambda: 1.8e9 + now[0], start=at)

    service = BrokerService(PolicyBook(conformance.suite_policy("k-a", "k-b")), clock, world, store)
    keys = {"a": ("k-a", "inference"), "b": ("k-b", "inference")}
    api = BrokerApi(service, keys=Keys(keys), lease_base=lambda _lease: {})
    a = Caller("key:k-a", "inference", "tenant-a")
    b = Caller("key:k-b", "inference", "tenant-b")
    admin = Caller("key:k-admin", "admin")

    def step() -> None:
        now[0] += 1.0
        with service.changed:
            service.tick(world.reading())

    def acquire(who: Caller, **body: Any) -> Any:
        headers = {"prefer": "respond-async"}
        reply = api.handle(Call("POST", "/api/leases", who, headers=headers, body=body))
        step()
        return reply

    step()
    held = acquire(a, devices=[0, 1, 2, 3], client_capabilities=["preempt_notice"])
    assert held.status == 200, held.body
    assert acquire(b, devices=[0], priority=1).status == 202
    asked = classic.read({"devices": [0]}, b, "tenant-b")
    service.call(lambda broker: broker.note_refusal("reserved", asked.caller, asked.spec, (0,)))
    released = api.handle(Call("DELETE", f"/api/leases/{held.body['id']}", a))
    assert released.status == 200, released.body
    step()
    step()

    def read(who: Caller, **query: str) -> dict[str, Any]:
        reply = api.handle(Call("GET", f"{API_BASE}/decisions", who, query=query))
        assert reply.status == 200, reply.body
        document = json.loads(json.dumps(reply.body))
        assert _errors(document, "schemas/decisions.schema.json") == []
        return document

    everything = read(admin, limit="500")
    kinds = {row["kind"] for row in everything["decisions"]}
    assert {"grant", "queue", "notice", "end", "refuse"} <= kinds, kinds
    for who in (a, b):
        mine = read(who)
        assert mine["decisions"]
        assert {row.get("tenant") for row in mine["decisions"]} <= {who.label, "other"}
    page = read(admin, limit="2")
    assert page["count"] == 2 and page["next_before"] == page["decisions"][-1]["id"]
    older = read(admin, limit="2", before=str(page["next_before"]))
    assert older["decisions"][0]["id"] < page["next_before"]
