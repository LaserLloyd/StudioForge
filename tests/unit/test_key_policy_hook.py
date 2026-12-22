"""The seam between API keys and an optional policy layer (D101).

``FakeHook`` is written from the interface document alone: five synchronous methods, a row
of ``key_policy`` shape, ``ValueError`` with a plain sentence for a row it will not take.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from studioforge.core.accounts import AccountStore
from studioforge.db import Database
from studioforge.errors import BadRequestError, StudioForgeError
from studioforge.gui.tabs.key_policy_panel import edited_row, rule_from_form
from studioforge.key_policy import KeyPolicyHook
from tests.unit.test_auth_scopes import LAN, bearer, make_app


class FakeHook:
    """A policy layer as the contract describes it."""

    TENANTS = (("chat-app", 1, 1), ("bench", 3, 2))

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
        self.calls: list[tuple[Any, ...]] = []

    def describe_key(self, key_id: str, scope: str) -> dict[str, Any]:
        row = self.get_policy(key_id)
        return {
            "stored": key_id in self.rows,
            "tenants": [
                {"name": n, "default_priority": d, "priority_ceiling": c}
                for n, d, c in self.TENANTS
            ],
            "default_tenant": row["default_tenant"],
            "priority_ceiling": row["priority_ceiling"],
            "model_rules": len(row.get("model_rules") or []),
            "summary": f"Counts as {row['default_tenant']}.",
        }

    def get_policy(self, key_id: str) -> dict[str, Any]:
        built_in = {
            "key_id": key_id,
            "tenants": [n for n, _d, _c in self.TENANTS],
            "default_tenant": "bench",
            "priority_ceiling": None,
            "networks": ["loopback"],
        }
        return copy.deepcopy(self.rows.get(key_id, built_in))

    def set_policy(self, key_id: str, row: dict[str, Any], actor: str) -> dict[str, Any]:
        self.calls.append(("set_policy", key_id, actor))
        if "forbidden" in row["tenants"]:
            raise ValueError("There is no tenant 'forbidden'.")
        self.rows[key_id] = row
        return row

    def key_rotated(self, old_id: str, new_id: str) -> None:
        self.calls.append(("key_rotated", old_id, new_id))

    def key_revoked(self, key_id: str) -> None:
        self.calls.append(("key_revoked", key_id))
        self.rows.pop(key_id, None)


class BrokenHook:
    def __getattr__(self, name: str) -> Any:
        def boom(*_args: Any) -> Any:
            raise RuntimeError(f"{name} failed")

        return boom


@pytest.fixture
def store(tmp_path: Path) -> AccountStore:
    db = Database(tmp_path / "registry.sqlite3")
    db.migrate()
    return AccountStore(db, tmp_path)


def test_without_a_hook_nothing_about_policy_exists(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    policy = app.state.key_policy
    assert policy is app.state.accounts.policy and policy.installed is False
    record, admin = app.state.accounts.create_key("root", "admin")
    assert policy.describe(record.id, "admin") is None and policy.get_policy(record.id) is None
    with pytest.raises(BadRequestError):
        policy.set_policy(record.id, {}, "owner:pat")
    app.state.accounts.rotate_key("root")
    rows = TestClient(app, client=LAN, headers=bearer(admin)).get("/api/keys").json()["keys"]
    assert all("policy" not in row for row in rows)


def test_key_info_is_what_the_policy_side_may_know(store: AccountStore) -> None:
    record, token = store.create_key("bench", "inference", expires_in_days=3)
    info = store.policy.key_info(record.id)
    assert info == store.key_info(record.id)
    assert info == {
        "name": "bench",
        "scope": "inference",
        "active": True,
        "expires_at": record.expires_at,
        "replaced_by": None,
    }
    assert token not in str(info) and record.key_hash not in str(info)
    store.revoke_key("bench")
    assert store.key_info(record.id)["active"] is False  # type: ignore[index]
    assert store.key_info("nobody") is None


def test_the_hook_hears_of_rotation_with_the_same_id_and_of_the_end_once(
    store: AccountStore,
) -> None:
    hook = FakeHook()
    assert isinstance(hook, KeyPolicyHook)
    store.policy.install(hook)
    record, _token = store.create_key("bench", "inference")
    store.rotate_key("bench")
    store.revoke_key("bench")
    store.revoke_key(record.id)
    store.posture()
    assert hook.calls == [
        ("key_rotated", record.id, record.id),
        ("key_revoked", record.id),
    ]


def test_a_revocation_by_another_process_is_noticed_and_an_expiry_is_not_one(
    tmp_path: Path, store: AccountStore
) -> None:
    """An expired key can be renewed under the same id, and must find its policy again."""
    hook = FakeHook()
    store.policy.install(hook)
    lapsing, _t = store.create_key("lapsing", "read", expires_in_days=1)
    revoked, _t = store.create_key("revoked", "read")
    store.policy.set_policy(lapsing.id, hook.get_policy(lapsing.id), "owner:pat")
    store.posture()
    hook.calls.clear()

    other = AccountStore(Database(tmp_path / "registry.sqlite3"), tmp_path)  # the CLI
    other.revoke_key("revoked")
    now = [time.time() + 2 * 86400]
    store._clock = lambda: now[0]
    for _ in range(3):  # asked on every request; told once
        now[0] += 5
        store.posture()
    assert hook.calls == [("key_revoked", revoked.id)]
    store.renew_key("lapsing", days=1)
    store.posture()
    assert hook.calls == [("key_revoked", revoked.id)] and lapsing.id in hook.rows


def test_a_hook_that_raises_breaks_nothing(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    accounts = app.state.accounts
    accounts.policy.install(BrokenHook())  # type: ignore[arg-type]
    admin = accounts.create_key("root", "admin")[1]
    client = TestClient(app, client=LAN, headers=bearer(admin))
    made = client.post("/api/keys", json={"name": "bench"}).json()["key"]
    assert client.get("/api/keys").json()["keys"][0]["policy"] is None
    assert client.post(f"/api/keys/{made['id']}/rotate").status_code == 200
    assert client.delete(f"/api/keys/{made['id']}").status_code == 200
    assert client.get("/api/whoami").status_code == 200
    with pytest.raises(StudioForgeError, match="could not be saved"):
        accounts.policy.set_policy(made["id"], {"tenants": ["bench"]}, "owner:pat")


def test_a_refused_row_says_why_and_the_list_carries_the_summary(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    hook = FakeHook()
    app.state.key_policy.install(hook)
    record, admin = app.state.accounts.create_key("root", "admin")
    with pytest.raises(BadRequestError, match="no tenant 'forbidden'"):
        app.state.key_policy.set_policy(record.id, {"tenants": ["forbidden"]}, "owner:pat")
    [row] = TestClient(app, client=LAN, headers=bearer(admin)).get("/api/keys").json()["keys"]
    assert row["policy"]["summary"] == "Counts as bench."


# ---------------------------------------------------------------------------
# The form
# ---------------------------------------------------------------------------


def test_the_form_gives_a_key_policy_row_and_keeps_what_it_does_not_show() -> None:
    before = {
        "key_id": "k",
        "tenants": ["bench"],
        "default_tenant": "bench",
        "networks": ["loopback", "tailnet"],
    }
    rule = rule_from_form("vendor/chat-*, vendor/judge", "chat-app", 1, 0)
    assert rule == {
        "models": ["vendor/chat-*", "vendor/judge"],
        "tenant": "chat-app",
        "default_priority": 1,
    }
    row = edited_row(
        before,
        "k",
        tenants=["bench", "chat-app", "bench"],
        default_tenant="chat-app",
        ceiling=2,
        rules=[rule],
    )
    assert row == {
        "key_id": "k",
        "tenants": ["bench", "chat-app"],
        "default_tenant": "chat-app",
        "priority_ceiling": 2,
        "networks": ["loopback", "tailnet"],
        "model_rules": [rule],
    }
    plain = edited_row(before, "k", tenants=["bench"], default_tenant="bench", ceiling=0, rules=[])
    assert plain["priority_ceiling"] is None and "model_rules" not in plain


@pytest.mark.parametrize(
    ("tenants", "default", "says"),
    [
        ([], "bench", "at least one"),
        (["Bench!"], "Bench!", "not a tenant id"),
        (["bench"], "other", "must be one of those"),
    ],
)
def test_a_form_that_cannot_be_right_is_refused_in_words(
    tenants: list[str], default: str, says: str
) -> None:
    with pytest.raises(StudioForgeError, match=says):
        edited_row({}, "k", tenants=tenants, default_tenant=default, ceiling=0, rules=[])


def test_a_rule_needs_models_and_a_tenant() -> None:
    with pytest.raises(StudioForgeError, match="at least one model"):
        rule_from_form(" , ", "bench", 0, 0)
    with pytest.raises(StudioForgeError, match="not a tenant id"):
        rule_from_form("vendor/a", "", 0, 0)
