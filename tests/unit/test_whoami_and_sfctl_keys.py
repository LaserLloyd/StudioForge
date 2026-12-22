"""``GET /api/whoami`` and ``sfctl keys``: which key is this, and what may it do (D101).

sfctl is driven in-process: its HTTP client talks to the real app over an ASGI transport,
so no port is opened.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "packages" / "studioforge-companion" / "src")
)

from studioforge_companion import cli as sfctl  # noqa: E402
from studioforge_companion.client import StudioForgeClient  # noqa: E402
from studioforge_companion.config import load_companion_config, write_secret_file  # noqa: E402

from studioforge.api.auth import GUARD  # noqa: E402
from tests.unit.test_auth_scopes import LAN, LEGACY, LOOPBACK, bearer, make_app  # noqa: E402

WRONG = "sf-i-" + "z" * 43  # scrub-ok: synthetic


@pytest.fixture(autouse=True)
def _fresh_guard() -> Iterator[None]:
    GUARD.reset()
    yield
    GUARD.reset()


# ---------------------------------------------------------------------------
# The route
# ---------------------------------------------------------------------------


def ask(app: Any, token: str | None = None, *, client: Any = LAN) -> httpx.Response:
    headers = bearer(token) if token else {}
    return TestClient(app, client=client, headers=headers).get("/api/whoami")


def test_every_scope_may_ask_about_itself_and_sees_no_secret(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    expected = {
        "read": ["read"],
        "inference": ["read", "inference"],
        "models": ["read", "inference", "models"],
        "admin": ["read", "inference", "models", "admin"],
    }
    for scope, scopes in expected.items():
        record, token = app.state.accounts.create_key(f"{scope}-key", scope, rate_limit_rpm=600)
        reply = ask(app, token)
        assert reply.status_code == 200
        body = reply.json()
        assert body["authenticated"] is True
        assert body["principal"] == {
            "kind": "key",
            "key_id": record.id,
            "key_name": f"{scope}-key",
            "expires_in_s": None,
            "replaced_by_rotation": False,
        }
        assert (body["scope"], body["scopes"]) == (scope, scopes)
        assert body["may"]["read_state"] is True
        assert body["may"]["take_leases"] is (scope != "read")
        assert body["may"]["download_models"] is (scope in {"models", "admin"})
        assert body["may"]["change_policy"] is body["may"]["manage_keys"] is (scope == "admin")
        assert body["rate_limit_rpm"] == 600 and body["rotation"] is None
        assert f"the key '{scope}-key' and it works" in body["summary"]
        assert token not in reply.text and token[-6:] not in reply.text
        assert record.key_hash not in reply.text


def test_missing_wrong_revoked_and_expired_are_told_apart(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    accounts = app.state.accounts
    _r, revoked = accounts.create_key("gone", "read")
    accounts.revoke_key("gone")
    old, expired = accounts.create_key("old", "read", expires_in_days=1)
    app.state.db.execute_write("UPDATE api_keys SET expires_at = 1 WHERE id = ?", (old.id,))
    accounts.create_key("live", "read")

    codes = {}
    for name, token in (
        ("missing", None),
        ("wrong", WRONG),
        ("revoked", revoked),
        ("expired", expired),
    ):
        reply = ask(app, token)
        assert reply.status_code == 401
        codes[name] = reply.json()["error"]["code"]
    assert codes == {
        "missing": "missing_api_key",
        "wrong": "invalid_api_key",
        "revoked": "api_key_revoked",
        "expired": "api_key_expired",
    }
    # The new code belongs to this route alone: clients match on the old one elsewhere.
    other = TestClient(app, client=LAN).get("/v1/models")
    assert other.json()["error"]["code"] == "invalid_api_key"


def test_a_server_that_needs_no_key_says_so_but_still_judges_one_it_is_sent(
    tmp_path: Path,
) -> None:
    app = make_app(tmp_path)
    local = ask(app, client=LOOPBACK).json()
    assert local["authenticated"] is False and local["principal"]["kind"] == "local"
    assert local["principal"]["key_id"] is None and "needs no key" in local["summary"]
    assert ask(app).json()["principal"]["kind"] == "anonymous"
    wrong = ask(app, WRONG, client=LOOPBACK)
    assert wrong.status_code == 401
    assert wrong.json()["error"]["code"] == "invalid_api_key"


def test_rotation_expiry_and_last_use_are_reported(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    accounts = app.state.accounts
    record, old = accounts.create_key("bench", "inference", expires_in_days=30)
    first = ask(app, old).json()
    assert first["last_used_at"] is None, "before this request, not because of it"
    assert first["principal"]["expires_in_s"] == pytest.approx(30 * 86400, abs=60)
    assert ask(app, old).json()["last_used_at"] == pytest.approx(time.time(), abs=60)

    _new, new = accounts.rotate_key("bench", overlap_hours=2)
    stale, fresh = ask(app, old).json(), ask(app, new).json()
    assert stale["principal"]["replaced_by_rotation"] is True
    assert stale["principal"]["expires_in_s"] == pytest.approx(7200, abs=60)
    assert stale["rotation"]["this_secret"] == "previous" and "new secret" in stale["summary"]
    assert fresh["principal"]["replaced_by_rotation"] is False
    assert fresh["rotation"]["this_secret"] == "current"
    assert fresh["rotation"]["previous_valid_until"] == pytest.approx(time.time() + 7200, abs=60)
    assert stale["principal"]["key_id"] == fresh["principal"]["key_id"] == record.id


def test_the_shared_server_key_is_a_key_like_any_other(tmp_path: Path) -> None:
    body = ask(make_app(tmp_path, server={"api_key": LEGACY}), LEGACY).json()
    assert body["principal"]["kind"] == "key" and body["principal"]["key_name"] == "legacy"
    assert body["scope"] == "admin"


# ---------------------------------------------------------------------------
# sfctl keys
# ---------------------------------------------------------------------------


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    app = make_app(tmp_path / "server")
    monkeypatch.setenv("SF_COMPANION_CONFIG", str(tmp_path / "companion.toml"))
    monkeypatch.delenv("SF_API_KEY", raising=False)

    def build(self: StudioForgeClient) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=LAN),
            headers=self.profile.auth_headers(),
        )

    monkeypatch.setattr(StudioForgeClient, "_build", build)
    run("servers", "add", "rig", "http://127.0.0.1:1234")
    return app


def run(*args: str, stdin: str | None = None) -> Any:
    return CliRunner().invoke(sfctl.app, list(args), input=stdin)


@pytest.fixture
def admin(app: Any) -> str:
    """An admin key, set as the one sfctl holds."""
    token = str(app.state.accounts.create_key("root", "admin")[1])
    assert run("keys", "set", "--stdin", stdin=token + "\n").exit_code == 0
    return token


def test_sfctl_tests_the_key_it_holds_and_one_it_is_given(app: Any, admin: str) -> None:
    good = run("keys", "test")
    assert good.exit_code == 0 and "'root' and it works" in good.output
    assert "create, change and revoke keys" in good.output and admin not in good.output

    reader = app.state.accounts.create_key("viewer", "read")[1]
    other = run("keys", "test", "--stdin", "--json", stdin=reader + "\n")
    assert json.loads(other.stdout)["scope"] == "read"
    assert load_companion_config().profile("rig").api_key == admin, "testing changes nothing"

    bad = run("keys", "test", "--stdin", stdin=WRONG + "\n")
    assert bad.exit_code == 5 and "does NOT work" in bad.output and WRONG not in bad.output
    pin = run("keys", "test", "--stdin", stdin="12345678\n")
    assert pin.exit_code == 5 and "pairing PIN" in pin.output
    app.state.accounts.revoke_key("viewer")
    gone = run("keys", "test", "--stdin", "--json", stdin=reader + "\n")
    assert json.loads(gone.stdout)["code"] == "api_key_revoked"


def test_sfctl_says_no_key_is_set(app: Any) -> None:
    app.state.accounts.create_key("root", "admin")
    result = run("keys", "test")
    assert result.exit_code == 5 and "sfctl keys set" in result.output


def test_a_refused_key_is_not_saved(app: Any, admin: str) -> None:
    result = run("keys", "set", "--stdin", stdin=WRONG + "\n")
    assert result.exit_code == 5 and "not saved" in result.output
    assert load_companion_config().profile("rig").api_key == admin
    assert run("keys", "set", "--stdin", "--no-test", stdin=WRONG + "\n").exit_code == 0
    assert load_companion_config().profile("rig").api_key == WRONG


def test_without_a_terminal_a_key_is_never_waited_for(app: Any) -> None:
    result = run("keys", "set")
    assert result.exit_code == 3 and "--stdin" in result.output


def test_no_keys_command_takes_a_secret_as_an_argument() -> None:
    import typer

    group = typer.main.get_command(sfctl.app).commands["keys"]  # type: ignore[attr-defined]
    for name, command in group.commands.items():
        for param in command.params:
            assert param.name not in {"api_key", "token", "secret", "value"}, name


def test_the_life_of_a_key_through_sfctl(app: Any, admin: str, tmp_path: Path) -> None:
    accounts = app.state.accounts
    made = run("keys", "create", "bench", "--scope", "inference", "--expires-in-days", "5")
    assert made.exit_code == 0, made.output
    token = next(w for w in made.output.split() if w.startswith("sf-i-"))
    assert accounts.authenticate(token, count=False) is not None

    listed = run("keys", "list")
    assert "bench" in listed.output and "expires in" in listed.output
    assert token not in listed.output and "root" in listed.output

    renewed = run("keys", "renew", "bench", "--days", "50")
    assert renewed.exit_code == 0 and "Renewed 'bench'" in renewed.output
    assert "expires in" not in run("keys", "list").output, "the 14-day warning is gone"
    assert accounts.authenticate(token, count=False) is not None

    assert run("keys", "rename", "bench", "bench-2").exit_code == 0
    assert run("keys", "update", "bench-2", "--never-expires").exit_code == 0
    assert accounts.find_key("bench-2").expires_at is None
    assert run("keys", "update", "bench-2").exit_code == 2

    target = tmp_path / "new.key"
    rotated = run("keys", "rotate", "bench-2", "--out", str(target))
    assert rotated.exit_code == 0 and "keeps working until" in rotated.output
    fresh = target.read_text(encoding="utf-8").strip()
    assert fresh.startswith("sf-i-") and fresh not in rotated.output
    assert accounts.authenticate(fresh, count=False) is not None

    # The file must be new, and that is found out before the server makes a secret.
    before = accounts.find_key("bench-2").key_hash
    again = run("keys", "rotate", "bench-2", "--replace-previous", "--out", str(target))
    assert again.exit_code == 2 and accounts.find_key("bench-2").key_hash == before

    refused = run("keys", "revoke", "bench-2")
    assert refused.exit_code == 3 and accounts.find_key("bench-2").revoked is False
    assert run("keys", "revoke", "bench-2", "--yes").exit_code == 0
    assert "bench-2" not in run("keys", "list").output
    assert "bench-2" in run("keys", "list", "--all").output


def test_rotating_sfctls_own_key_can_update_its_profile(app: Any, admin: str) -> None:
    hint = run("keys", "rotate", "root", "--json")
    assert hint.exit_code == 0 and "sfctl keys set" in hint.stderr
    assert load_companion_config().profile("rig").api_key == admin
    done = run("keys", "rotate", "root", "--replace-previous", "--update-profile", "--json")
    token = json.loads(done.stdout)["token"]
    assert load_companion_config().profile("rig").api_key == token
    assert run("keys", "test").exit_code == 0


def test_managing_keys_needs_an_admin_key(app: Any) -> None:
    token = app.state.accounts.create_key("bench", "inference")[1]
    run("keys", "set", "--stdin", stdin=token + "\n")
    result = run("keys", "list")
    assert result.exit_code == 5 and "admin" in result.output


def test_an_older_server_is_named_as_the_reason(
    app: Any, admin: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def old(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": {"message": "Not Found", "code": "not_found"}})

    monkeypatch.setattr(
        StudioForgeClient,
        "_build",
        lambda _self: httpx.AsyncClient(transport=httpx.MockTransport(old)),
    )
    result = run("keys", "test")
    assert result.exit_code == 1 and "older than" in result.output


def test_a_secret_file_is_the_owners_alone_and_never_replaced(tmp_path: Path) -> None:
    from studioforge.secure_files import is_owner_only

    path = tmp_path / "k"
    write_secret_file(path, "secret\n")
    assert path.read_text(encoding="utf-8") == "secret\n"
    assert is_owner_only(path) is not False
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        write_secret_file(path, "other")
    assert path.read_text(encoding="utf-8") == "secret\n"
