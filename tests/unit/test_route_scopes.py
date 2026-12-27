"""Every HTTP route has a scope somebody chose (D101).

``api/auth.py:required_scope`` classifies by prefix, so a new route always gets *some*
scope, and a new write that nobody thought about gets ``admin``. That default is safe
with a key; it says nothing about whether it is right, and on an install with no
credentials the question is a different one (may anybody call it, or only this
machine?), which ``POST /api/server/stop`` got wrong for months. So both answers are
written down here for every route of the gateway, and a route without a row fails.

Adding a route: decide who may call it, make ``required_scope`` and
``needs_trusted_caller`` agree, and add its line to the block that says so.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from studioforge.api.auth import GUARD, PUBLIC_PATHS, needs_trusted_caller, required_scope
from studioforge.config import Config
from studioforge.mcp_policy import WATCHDOG_TOOLS
from tests.unit.test_auth_scopes import LAN, LOOPBACK, bearer, make_app

#: ``(scope, who may call it with no credential on an install that has none)``:
#: ``open`` is anybody who can reach the port, ``local`` a caller on this machine.
ROUTES: dict[tuple[str, str], str] = {
    # Looking. Bodies that name paths or hold secrets are redacted by their handlers.
    ("read", "open"): """
        GET /api/adapters
        GET /api/auth/status
        GET /api/benchmark/jobs
        GET /api/benchmark/jobs/{job_id}
        GET /api/benchmark/modes
        GET /api/capabilities
        GET /api/catalog
        GET /api/config
        GET /api/downloads
        GET /api/engine
        GET /api/engine/releases
        GET /api/engines
        GET /api/engines/rules
        GET /api/engines/{tag}
        GET /api/evictions
        GET /api/gpus
        GET /api/health
        GET /api/hf/repo/{repo_id:path}
        GET /api/hf/search
        GET /api/leases
        GET /api/library/disk
        GET /api/library/tags
        GET /api/logs
        GET /api/logs/models/{model_id:path}
        GET /api/mcp/info
        GET /api/model-gate
        GET /api/models
        GET /api/models/{model_id:path}/benchmark/modes
        GET /api/models/{model_id:path}/benchmarks
        GET /api/tested-configs
        GET /api/models/{model_id:path}/engine
        GET /api/models/{model_id:path}/introspect
        GET /api/models/{model_id:path}/monitor
        GET /api/models/{model_id:path}/notes
        GET /api/models/{model_id:path}/options
        GET /api/models/{model_id:path}/parallel-observations
        GET /api/models/{model_id:path}/plan
        GET /api/models/{model_id:path}/plan-recommended
        GET /api/models/{model_id:path}/profiles
        GET /api/models/{model_id:path}/settings
        GET /api/models/{model_id:path}/default
        GET /api/model-defaults
        GET /api/models/{model_id:path}/verify
        GET /api/monitor
        GET /api/openclaw-setup
        GET /api/restart/status
        GET /api/settings/schema
        GET /api/status
        GET /api/tenants
        GET /api/tenants/{name}
        GET /api/update
        GET /api/update/releases
        GET /api/v0/models
        GET /api/v0/models/{model_id:path}
        GET /api/v1/models
        GET /api/v1/models/download/status
        GET /api/v1/models/download/status/{job_id}
        GET /api/verify/jobs
        GET /api/verify/jobs/{job_id}
        GET /api/version
        GET /api/whoami
        GET /api/vram/holders
        GET /docs
        GET /docs/oauth2-redirect
        GET /health
        GET /metrics
        GET /models
        GET /openapi.json
        GET /props
        GET /redoc
        GET /slots
        GET /v1/models
        GET /v1/models/{model_id:path}
        GET /v2/health/live
        GET /v2/health/ready
        GET /v2/models/{model_id:path}/ready
    """,
    # Using the models: open on an install with no credentials (LM Studio parity, D32).
    ("inference", "open"): """
        POST /api/models/{model_id:path}/load
        POST /api/models/{model_id:path}/load-recommended
        DELETE /api/models/{model_id:path}/monitor
        PUT /api/models/{model_id:path}/monitor
        POST /api/models/{model_id:path}/monitor/check
        POST /api/models/{model_id:path}/test
        POST /api/models/{model_id:path}/unload
        POST /api/v0/chat/completions
        POST /api/v0/completions
        POST /api/v0/embeddings
        POST /api/v1/chat
        POST /api/v1/models/load
        POST /api/v1/models/unload
        POST /apply-template
        POST /completion
        POST /detokenize
        POST /embedding
        POST /infill
        POST /models/load
        POST /models/unload
        POST /rerank
        POST /reranking
        POST /tokenize
        POST /v1/chat/completions
        POST /v1/completions
        POST /v1/embeddings
        POST /v1/messages
        POST /v1/rerank
        POST /v1/responses
        POST /v1/tokenize
    """,
    # A tenant's own lease and registration (D80); on an open install, this machine only.
    ("inference", "local"): """
        POST /api/leases
        DELETE /api/leases/{lease_id}
        PATCH /api/leases/{lease_id}
        POST /api/leases/{lease_id}/touch
        POST /api/tenants/register
        DELETE /api/tenants/{name}
    """,
    # The download queue (D93).
    ("models", "local"): """
        POST /api/downloads
        DELETE /api/downloads/leftovers
        GET /api/downloads/leftovers
        DELETE /api/downloads/{group_id}
        POST /api/downloads/{group_id}/pause
        POST /api/downloads/{group_id}/resume
        POST /api/v1/models/download
    """,
    # Residency upkeep: admin with a key, open on an install without any (D32, D101).
    ("admin", "open"): """
        POST /api/adapters/scan
        DELETE /api/benchmark/jobs/{job_id}
        POST /api/engine/validate-flags
        POST /api/models/scan
        POST /api/models/unload-all
        POST /api/models/{model_id:path}/adapter-scales
        POST /api/models/{model_id:path}/benchmark
        POST /api/models/{model_id:path}/default/verify
        POST /api/models/{model_id:path}/benchmark-parallel
        POST /api/models/{model_id:path}/probe
        POST /api/models/{model_id:path}/restart
        POST /props
    """,
    # Changes the box, or says who may.
    ("admin", "local"): """
        POST /api/leases/declare-empty
        DELETE /api/adapters/{adapter_id:path}
        GET /api/audit
        GET /api/auth/lockouts
        GET /api/secrets
        PUT /api/secrets/{name}
        DELETE /api/secrets/{name}
        POST /api/secrets/{name}/test
        DELETE /api/auth/lockouts/{address:path}
        POST /api/backup
        POST /api/backup/inspect
        POST /api/backup/restore
        PATCH /api/config
        GET /api/doctor
        POST /api/engine/activate
        POST /api/engine/install
        POST /api/engine/smoke-test
        POST /api/engines/add
        POST /api/engines/prune
        POST /api/engines/rollback
        POST /api/engines/rules
        DELETE /api/engines/rules/{rule_id}
        DELETE /api/engines/{tag}
        PATCH /api/engines/{tag}
        POST /api/engines/{tag}/check
        POST /api/engines/{tag}/default
        GET /api/keys
        POST /api/keys
        DELETE /api/keys/{key_id}
        PATCH /api/keys/{key_id}
        POST /api/keys/{key_id}/renew
        POST /api/keys/{key_id}/rotate
        DELETE /api/models/{model_id:path}
        PUT /api/models/{model_id:path}/engine
        POST /api/models/{model_id:path}/pin
        PATCH /api/models/{model_id:path}/notes
        PUT /api/models/{model_id:path}/notes
        PATCH /api/models/{model_id:path}/settings
        PUT /api/models/{model_id:path}/settings
        PUT /api/model-defaults
        DELETE /api/model-defaults
        POST /api/models/{model_id:path}/default/use
        POST /api/models/{model_id:path}/verify
        POST /api/restart/backend
        POST /api/restart/server
        POST /api/server/stop
        POST /api/support-bundle
        POST /api/tenants/{name}/warm
        POST /api/update/install
        POST /api/update/rollback
        GET /api/notices
        POST /api/notices/read
        POST /api/notices/test
        GET /api/usage
        DELETE /api/verify/jobs/{job_id}
        GET /api/users
        POST /api/users
        POST /api/users/password
        POST /api/virtual-models
        DELETE /api/virtual-models/{model_id:path}
        POST /api/vram/reclaim
    """,
}


@pytest.fixture(autouse=True)
def _fresh_guard() -> Iterator[None]:
    GUARD.reset()
    yield
    GUARD.reset()


def declared() -> dict[str, tuple[str, str]]:
    return {
        line.strip(): decision
        for decision, block in ROUTES.items()
        for line in block.splitlines()
        if line.strip()
    }


def routes_of(routes: Any, prefix: str = "") -> Iterator[str]:
    """``METHOD /path`` for every HTTP route, whichever way FastAPI nests its routers."""
    for route in routes:
        nested = getattr(route, "original_router", None)
        if nested is not None:  # FastAPI keeps an included router as one entry
            yield from routes_of(nested.routes, prefix + route.include_context.prefix)
        elif getattr(route, "methods", None):
            for method in route.methods - {"HEAD"}:
                yield f"{method} {prefix}{route.path}"


def test_every_route_of_the_gateway_has_a_deliberate_scope(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    actual = set(routes_of(app.routes))
    # The walk is over FastAPI's internals, so check it saw what the schema lists.
    for path, operations in app.openapi()["paths"].items():
        for method in operations:
            # The schema drops converters: {model_id:path} is {model_id} there.
            assert any(
                found.replace(":path}", "}") == f"{method.upper()} {path}" for found in actual
            ), f"the route walk missed {method.upper()} {path}"
    rows = declared()
    assert actual - rows.keys() == set(), "new routes: decide who may call them and add a row"
    assert rows.keys() - actual == set(), "rows for routes that no longer exist"


def test_the_code_agrees_with_every_row(tmp_path: Path) -> None:
    config = make_app(tmp_path).state.config
    wrong = {}
    for route, decision in declared().items():
        method, path = route.split(" ", 1)
        path = path.replace("{", "").replace(":path}", "").replace("}", "")
        found = (
            required_scope(method, path, config),
            "local" if needs_trusted_caller(method, path, config) else "open",
        )
        if found != decision:
            wrong[route] = (decision, found)
    assert wrong == {}


def test_nothing_but_the_probes_answers_without_a_key_once_there_is_one(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    app.state.accounts.create_key("one", "admin")
    client = TestClient(app, client=LAN, raise_server_exceptions=False)
    answered = set()
    for route in declared():
        method, path = route.split(" ", 1)
        path = path.replace("{", "").replace(":path}", "").replace("}", "")
        if client.request(method, path).status_code != 401:
            answered.add(path)
    assert answered <= set(PUBLIC_PATHS)


@pytest.mark.parametrize("scope", ["read", "inference", "models"])
def test_a_weaker_key_is_refused_every_route_above_it(tmp_path: Path, scope: str) -> None:
    app = make_app(tmp_path)
    _record, token = app.state.accounts.create_key("k", scope)
    client = TestClient(app, client=LAN, headers=bearer(token), raise_server_exceptions=False)
    order = ["read", "inference", "models", "admin"]
    for route, (need, _gate) in declared().items():
        if order.index(need) <= order.index(scope):
            continue
        method, path = route.split(" ", 1)
        path = path.replace("{", "").replace(":path}", "").replace("}", "")
        reply = client.request(method, path)
        assert reply.status_code == 403, route
        assert reply.json()["error"]["code"] == "permission_denied", route


@pytest.mark.parametrize(
    "caller",
    [
        {"client": LAN},
        # A page whose name was re-pointed at 127.0.0.1: a loopback peer, foreign Host.
        {"client": LOOPBACK, "headers": {"Host": "evil.test", "Origin": "http://evil.test"}},
    ],
    ids=["lan", "dns-rebinding"],
)
def test_an_open_install_refuses_every_local_route_to_everyone_else(
    tmp_path: Path, caller: dict[str, Any]
) -> None:
    app = make_app(tmp_path)
    client = TestClient(app, raise_server_exceptions=False, **caller)
    for route, (_scope, gate) in declared().items():
        if gate != "local":
            continue
        method, path = route.split(" ", 1)
        path = path.replace("{", "").replace(":path}", "").replace("}", "")
        reply = client.request(method, path)
        assert reply.status_code == 403, route
        assert reply.json()["error"]["code"] == "remote_admin_requires_credential", route


def test_an_unlisted_write_is_closed_on_both_kinds_of_install() -> None:
    """What a route added tomorrow gets before anybody classifies it."""
    config = Config()
    for path in ("/api/engines/custom", "/api/server/anything", "/something/new"):
        assert required_scope("POST", path, config) == "admin"
        assert needs_trusted_caller("POST", path, config) is True


def test_a_write_nobody_serves_is_still_a_404_and_a_new_route_is_closed(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    client = TestClient(app, client=LAN)
    assert client.post("/something/new").status_code == 404
    assert client.put("/api/models").status_code == 405

    @app.post("/something/new")
    async def new() -> dict[str, bool]:
        return {"ok": True}

    assert client.post("/something/new").status_code == 403
    assert TestClient(app, client=LOOPBACK).post("/something/new").json() == {"ok": True}


# ---------------------------------------------------------------------------
# The watchdog
# ---------------------------------------------------------------------------


async def _watchdog_call(
    app: Any, method: str, path: str, headers: dict[str, str], body: bytes = b""
) -> tuple[int, dict[str, Any]]:
    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "query_string": b"",
        "scheme": "http",
        "client": ("192.168.1.50", 5),
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
    }
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    await app(scope, receive, send)
    raw = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    return int(status), dict(json.loads(raw or b"{}"))


async def test_the_watchdog_serves_three_paths_and_guards_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``/health``, ``POST /restart`` and the MCP path; every tool has a policy row."""
    from studioforge.watchdog.server import Watchdog, create_asgi_app

    main = make_app(tmp_path)
    config = main.state.config
    monkeypatch.setenv("SF_DATA_DIR", str(config.data_dir))
    config.mcp.pin = ""
    config.save()
    _record, token = main.state.accounts.create_key("viewer", "read")
    app, server = create_asgi_app(Watchdog(config.data_dir / "config.yaml"))
    inner = server.streamable_http_app(streamable_http_path="/mcp")
    assert {route.path for route in inner.routes} == {"/mcp"}, "a new watchdog route: guard it"
    assert {tool.name for tool in await server.list_tools()} == set(WATCHDOG_TOOLS)

    for method, path in (("POST", "/restart"), ("POST", "/mcp"), ("GET", "/nothing")):
        status, body = await _watchdog_call(app, method, path, {})
        assert status == 401 and body["error"]["code"] == "invalid_api_key", path
    status, body = await _watchdog_call(app, "POST", "/restart", bearer(token))
    assert status == 403 and body["error"]["code"] == "permission_denied"
