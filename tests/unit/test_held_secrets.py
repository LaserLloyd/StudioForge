"""The secrets the server itself holds: listed, set, tested and removed, never shown (D101)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from studioforge.api.auth import GUARD
from studioforge.core.held_secrets import SECRET_NAMES
from tests.unit.test_auth_scopes import LAN, LEGACY, LOOPBACK, PIN, bearer, make_app

HF = "hf_synthetic_token_0123456789"  # scrub-ok: synthetic
GH = "synthetic-github-token-0123"


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    GUARD.reset()
    yield
    GUARD.reset()


class Remote:
    """Hugging Face and GitHub, as far as a token test is concerned."""

    def __init__(self, status: int = 200) -> None:
        self.status = status
        self.down = False
        self.seen: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        if self.down:
            raise httpx.ConnectError("no route")
        if request.url.host == "api.github.com":
            body: Any = {"resources": {"core": {"limit": 5000, "remaining": 4999}}}
        else:
            body = {"name": "somebody", "auth": {"accessToken": {"role": "read"}}}
        return httpx.Response(self.status, json=body)


@pytest.fixture
def remote() -> Remote:
    return Remote()


@pytest.fixture
def app(tmp_path: Path, remote: Remote) -> Any:
    app = make_app(tmp_path)
    app.state.held_secrets._http = lambda: httpx.AsyncClient(transport=httpx.MockTransport(remote))
    return app


@pytest.fixture
def client(app: Any) -> TestClient:
    return TestClient(app, client=LOOPBACK)


def row(client: TestClient, name: str) -> dict[str, Any]:
    rows = client.get("/api/secrets").json()["secrets"]
    return next(r for r in rows if r["name"] == name)


def test_the_list_says_what_is_set_where_and_what_can_be_done(
    app: Any, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", GH)
    reply = client.get("/api/secrets")
    rows = {r["name"]: r for r in reply.json()["secrets"]}
    assert tuple(rows) == SECRET_NAMES
    assert rows["mcp.pin"]["set"] is True and rows["hf.token"]["set"] is False
    assert rows["mcp.pin"]["where"] == str(app.state.config.config_path)
    assert rows["cli.key"]["where"].endswith("cli.key")
    assert "GITHUB_TOKEN" in rows["github.token"]["where"]
    assert rows["github.token"]["can"] == {
        "set": False,
        "replace": False,
        "test": True,
        "remove": False,
    }
    assert rows["hf.token"]["can"] == {
        "set": True,
        "replace": False,
        "test": False,
        "remove": False,
    }
    assert GH not in reply.text and PIN not in reply.text


def test_a_token_is_set_live_tested_and_removed_without_ever_being_shown(
    app: Any, client: TestClient, remote: Remote
) -> None:
    answers = [client.put("/api/secrets/hf.token", json={"value": HF})]
    assert app.state.config.hf.token == HF, "downloads use it without a restart"
    assert "not tested" not in str(row(client, "hf.token")) and row(client, "hf.token")["set"]

    answers.append(client.post("/api/secrets/hf.token/test"))
    assert answers[-1].json()["ok"] is True and "It works" in answers[-1].json()["message"]
    assert remote.seen[0].headers["Authorization"] == f"Bearer {HF}"
    assert remote.seen[0].url.host == "huggingface.co" and HF not in str(remote.seen[0].url)
    answers.append(client.get("/api/secrets"))
    assert row(client, "hf.token")["last_test"]["ok"] is True

    # What was found about the old value says nothing about a new one.
    client.put("/api/secrets/hf.token", json={"value": HF + "x"})
    assert row(client, "hf.token")["last_test"] is None
    answers.append(client.delete("/api/secrets/hf.token"))
    assert app.state.config.hf.token is None and row(client, "hf.token")["set"] is False
    assert all(HF not in a.text for a in answers)
    trail = app.state.audit.tail(50)
    assert {e["target"] for e in trail} == {"hf.token"} and HF not in json.dumps(trail)


@pytest.mark.parametrize(
    ("status", "down", "ok", "says"),
    [
        (401, False, False, "does not accept"),
        (500, False, None, "500"),
        (200, True, None, "reached"),
    ],
)
def test_a_refusal_and_an_outage_are_not_the_same_answer(
    client: TestClient, remote: Remote, status: int, down: bool, ok: bool | None, says: str
) -> None:
    client.put("/api/secrets/hf.token", json={"value": HF})
    remote.status, remote.down = status, down
    answer = client.post("/api/secrets/hf.token/test").json()
    assert answer["ok"] is ok and says in answer["message"]


def test_the_github_token_is_tested_but_not_changed_from_here(
    client: TestClient, remote: Remote, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GH_TOKEN", GH)
    answer = client.post("/api/secrets/github.token/test").json()
    assert answer["ok"] is True and "4999 of 5000" in answer["message"]
    refused = client.put("/api/secrets/github.token", json={"value": "x"})
    assert refused.status_code == 400 and "environment" in refused.json()["error"]["message"]


def test_the_pin_is_made_here_shown_once_and_stays_gone_when_removed(
    app: Any, client: TestClient
) -> None:
    made = client.put("/api/secrets/mcp.pin", json={}).json()["generated"]
    assert made != PIN and app.state.config.mcp.pin == made
    assert (
        "generated" not in client.put("/api/secrets/mcp.pin", json={"value": "1234567890"}).json()
    )
    assert client.put("/api/secrets/mcp.pin", json={"value": "123"}).status_code == 400
    assert client.post("/api/secrets/mcp.pin/test").json()["ok"] is True

    client.delete("/api/secrets/mcp.pin")
    saved = yaml.safe_load(app.state.config.config_path.read_text(encoding="utf-8"))
    # Required and empty would be made anew at the next start.
    assert saved["mcp"]["pin"] is None and saved["mcp"]["pin_required"] is False


def test_this_computers_key_is_replaced_not_removed(app: Any, client: TestClient) -> None:
    accounts = app.state.accounts
    old = accounts.local_cli_key()
    client.headers.update(bearer(old))
    assert client.post("/api/secrets/cli.key/test").json()["ok"] is True
    assert client.put("/api/secrets/cli.key", json={"value": "mine"}).status_code == 400
    assert client.delete("/api/secrets/cli.key").status_code == 400
    assert client.put("/api/secrets/cli.key", json={}).status_code == 200
    new = accounts.local_cli_key_path.read_text(encoding="utf-8").strip()
    assert new != old and accounts.authenticate(new, count=False) is not None
    assert TestClient(app, client=LOOPBACK, headers=bearer(old)).get("/api/keys").status_code == 401


def test_the_shared_key_keeps_its_mirror_and_the_last_way_in_is_not_removed(
    tmp_path: Path,
) -> None:
    app = make_app(tmp_path, server={"api_key": LEGACY, "host": "0.0.0.0"})
    client = TestClient(app, client=LAN, headers=bearer(LEGACY))
    assert client.post("/api/secrets/server.api_key/test").json()["ok"] is True
    refused = client.delete("/api/secrets/server.api_key")
    assert refused.status_code == 400 and "only way to sign in" in refused.text
    admin = app.state.accounts.create_key("root", "admin")[1]
    assert client.delete("/api/secrets/server.api_key").status_code == 200
    assert app.state.config.server.api_key is None
    assert client.get("/api/keys").status_code == 401
    assert TestClient(app, client=LAN, headers=bearer(admin)).get("/api/keys").status_code == 200
    short = {"value": "short"}
    client = TestClient(app, client=LAN, headers=bearer(admin))
    assert client.put("/api/secrets/server.api_key", json=short).status_code == 400


def test_a_bad_request_does_not_quote_the_secret(client: TestClient) -> None:
    reply = client.put("/api/secrets/hf.token", json={"value": [HF]})
    assert reply.status_code == 400 and HF not in reply.text
    assert client.put("/api/secrets/hf.token", json={"value": f"{HF} {HF}"}).status_code == 400
    unknown = client.put("/api/secrets/nope", json={"value": HF})
    assert unknown.status_code == 400 and "hf.token" in unknown.text and HF not in unknown.text


def test_the_cli_reads_the_value_from_stdin(
    app: Any, client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from typer.testing import CliRunner

    import studioforge.cli_commands as commands
    from studioforge.__main__ import app as cli

    class Local:
        def __init__(self, _config: Any) -> None: ...
        def __enter__(self) -> Local:
            return self

        def __exit__(self, *_exc: object) -> None: ...
        def request(self, method: str, path: str, *, json: Any = None) -> Any:
            return client.request(method, path, json=json).json()

        def get(self, path: str) -> Any:
            return self.request("GET", path)

        def post(self, path: str) -> Any:
            return self.request("POST", path, json={})

        def delete(self, path: str) -> Any:
            return self.request("DELETE", path)

    monkeypatch.setattr(commands, "LocalClient", Local)
    monkeypatch.setenv("SF_DATA_DIR", str(app.state.config.data_dir))
    path = str(app.state.config.save())

    def run(*args: str, stdin: str | None = None) -> Any:
        return CliRunner().invoke(cli, ["secrets", *args, "--config", path], input=stdin)

    done = run("set", "hf.token", "--stdin", stdin=HF + "\n")
    assert done.exit_code == 0 and HF not in done.output and app.state.config.hf.token == HF
    assert "It works" in run("test", "hf.token").output
    listed = run("list")
    assert "hf.token: set" in listed.output and "tested" in listed.output
    assert HF not in listed.output
    assert "Nothing removed" in run("remove", "hf.token", stdin="n\n").output
    assert run("remove", "hf.token", "--yes").exit_code == 0
    assert app.state.config.hf.token is None
