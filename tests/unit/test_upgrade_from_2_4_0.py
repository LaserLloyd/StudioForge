"""An upgrade from the pre-upgrade build (commit c8f62ba) keeps what clients depend on.

``tests/fixtures/upgrade_2_4_0/fixture.json`` is a synthetic data directory written by
that code (schema 16) plus what that code answered to a fixed conversation
(``scenario.py``). Here the current code is started on a copy of the directory and
asked the same things. See ``generate.py`` to remake the fixture.

If one of the byte comparisons fails, the change broke a client: fix the code, do not
re-record.

The way back is checked too, when the old code is at hand: set
``SF_PRE_UPGRADE_PYTHON`` to the interpreter of a c8f62ba checkout.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import pytest

from studioforge.db import SCHEMA_VERSION
from tests.fixtures.upgrade_2_4_0 import scenario

pytestmark = pytest.mark.usefixtures("restore_logging")

HERE = Path(scenario.__file__).resolve().parent
COMPANION_SRC = HERE.parents[2] / "packages" / "studioforge-companion" / "src"
FIXTURE: dict[str, Any] = scenario.load_fixture()
RECORDED: dict[str, Any] = FIXTURE["recorded"]
IDS: dict[str, str] = FIXTURE["ids"]
EXACT = [
    (group, name)
    for group in ("leases", "priority_hold", "delete")
    for name in sorted(RECORDED[group])
]


def _schema_version(database: Path) -> int:
    with contextlib.closing(sqlite3.connect(database)) as connection:
        return int(connection.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0])


@pytest.fixture(scope="module")
def upgraded(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The current code's answers over a copy of the pre-upgrade data directory."""
    root = tmp_path_factory.mktemp("upgrade").resolve()
    scenario.materialize(FIXTURE, root)
    before = _schema_version(root / scenario.DB_NAME)
    now = scenario.converse(root, IDS, COMPANION_SRC)
    return {
        "now": now,
        "root": root,
        "schema_before": before,
        "schema_after": _schema_version(root / scenario.DB_NAME),
    }


def _body(answers: dict[str, Any], name: str) -> Any:
    assert answers[name]["status"] == 200, answers[name]["body"]
    return json.loads(answers[name]["body"])


def _kind(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int | float):
        return "number"
    return {str: "string", dict: "object", list: "array", type(None): "null"}[type(value)]


def _missing(old: Any, new: Any, path: str = "$") -> list[str]:
    """Where ``new`` lost a field of ``old`` or changed its type. Additions are fine."""
    if _kind(old) != _kind(new):
        return [f"{path}: {_kind(old)} is now {_kind(new)}"]
    if isinstance(old, dict):
        found = [f"{path}.{key}: gone" for key in old if key not in new]
        for key in old:
            if key in new:
                found += _missing(old[key], new[key], f"{path}.{key}")
        return found
    if isinstance(old, list) and old:
        if len(old) != len(new):
            return [f"{path}: {len(old)} entries are now {len(new)}"]
        return [
            line for i, item in enumerate(old) for line in _missing(item, new[i], f"{path}[{i}]")
        ]
    return []


def _by_model(status: dict[str, Any]) -> dict[str, Any]:
    status["loaded"] = sorted(status.get("loaded") or [], key=lambda row: row["model_id"])
    return status


# ---------------------------------------------------------------------------
# The fixture itself
# ---------------------------------------------------------------------------


def test_the_recording_covers_what_it_claims_to() -> None:
    """A recording made of refusals would make every comparison below meaningless."""
    leases = RECORDED["leases"]
    assert {name: entry["status"] for name, entry in leases.items()} == {
        "acquire": 200,
        "refused": 409,
        "renew": 200,
        "touch": 200,
        "release": 200,
        "acquire_models": 200,
        "release_models": 200,
    }
    assert {entry["status"] for entry in RECORDED["priority_hold"].values()} == {503}
    assert all('"priority_hold"' in e["body"] for e in RECORDED["priority_hold"].values())
    assert RECORDED["delete"]["as_admin"]["status"] == 200
    assert {entry["status"] for entry in RECORDED["loads"].values()} == {200}
    assert len(json.loads(RECORDED["status_loaded"]["body"])["loaded"]) == 4
    builds = {row["model"]: row["build"] for row in RECORDED["launches"]}
    assert builds[IDS["translate"]] == "b10100"  # pinned
    assert builds[IDS["chat"]] == builds[IDS["judge"]] == builds[IDS["embed"]] == "b10200"
    assert FIXTURE["schema_version"] == 16


# ---------------------------------------------------------------------------
# What must not change
# ---------------------------------------------------------------------------


def test_the_database_is_migrated_to_the_current_schema(upgraded: dict[str, Any]) -> None:
    assert upgraded["schema_before"] == 16
    assert upgraded["schema_after"] == SCHEMA_VERSION > 16


def test_the_default_engine_is_the_same_build(upgraded: dict[str, Any]) -> None:
    now = upgraded["now"]
    assert _body(now, "status")["engine"]["tag"] == "b10200"  # not the newer b10300
    assert json.loads(now["sfctl_status"])["engine"]["tag"] == "b10200"
    active = upgraded["root"] / "data" / "engines" / "active.json"
    assert json.loads(active.read_text(encoding="utf-8"))["tag"] == "b10200"


def test_no_model_moves_to_another_build(upgraded: dict[str, Any]) -> None:
    now = upgraded["now"]
    expected = {row["model"]: row["build"] for row in RECORDED["launches"]}
    assert {row["model"]: row["build"] for row in now["launches"]} == expected
    reported = {
        row["model_id"]: row["resolved_engine_tag"] for row in _body(now, "status_loaded")["loaded"]
    }
    assert reported == expected


def test_saved_settings_still_produce_the_same_launch_commands(upgraded: dict[str, Any]) -> None:
    expected = {row["model"]: row["argv"] for row in RECORDED["launches"]}
    assert {row["model"]: row["argv"] for row in upgraded["now"]["launches"]} == expected
    assert upgraded["now"]["loads"] == RECORDED["loads"]


def test_the_same_model_ids_are_listed(upgraded: dict[str, Any]) -> None:
    assert upgraded["now"]["model_ids"] == RECORDED["model_ids"]


def test_saved_settings_are_unchanged(upgraded: dict[str, Any]) -> None:
    now = upgraded["now"]["settings"]

    def check(old: Any, new: Any, path: str) -> None:
        if not isinstance(old, dict):
            assert new == old, path
            return
        for key, value in old.items():
            assert key in new, f"{path}.{key} is gone"
            check(value, new[key], f"{path}.{key}")
        for key in set(new) - set(old):
            # A new setting must start out with no opinion.
            assert new[key] in (None, False, "", [], {}), f"{path}.{key} = {new[key]!r}"

    for model_id, old in RECORDED["settings"].items():
        check(old, now[model_id], model_id)


def test_keys_keep_their_ids_scopes_and_validity(upgraded: dict[str, Any]) -> None:
    now = {key["id"]: key for key in upgraded["now"]["keys"]}
    for old in RECORDED["keys"]:
        assert old["id"] in now, old["name"]
        assert {k: now[old["id"]].get(k) for k in old} == old
    assert sorted(k["scope"] for k in RECORDED["keys"]) == ["admin", "inference", "models"]
    assert upgraded["now"]["scopes"] == RECORDED["scopes"]


def test_health_keeps_its_fields(upgraded: dict[str, Any]) -> None:
    now = _body(upgraded["now"], "health")
    assert isinstance(now["build"], str) and now["build"]
    assert _missing(_body(RECORDED, "health"), now) == []


def test_status_keeps_its_fields(upgraded: dict[str, Any]) -> None:
    assert _missing(_body(RECORDED, "status"), _body(upgraded["now"], "status")) == []


def test_status_with_models_loaded_keeps_its_fields(upgraded: dict[str, Any]) -> None:
    old = _by_model(_body(RECORDED, "status_loaded"))
    new = _by_model(_body(upgraded["now"], "status_loaded"))
    assert _missing(old, new) == []
    assert all(gpu["total_bytes"] > 0 for gpu in new["gpus"])


@pytest.mark.parametrize(("group", "name"), EXACT, ids=[f"{g}-{n}" for g, n in EXACT])
def test_the_answer_is_byte_for_byte_the_same(
    upgraded: dict[str, Any], group: str, name: str
) -> None:
    new, old = upgraded["now"][group][name], RECORDED[group][name]
    assert new["status"] == old["status"], new["body"]
    assert new["headers"] == old["headers"]
    assert new["body"] == old["body"]


def test_sfctl_delete_with_files_behaves_the_same(upgraded: dict[str, Any]) -> None:
    now = upgraded["now"]
    assert now["sfctl_delete"] == RECORDED["sfctl_delete"]
    assert now["files_after_delete"] == RECORDED["files_after_delete"]
    assert not any("doomed" in name for name in now["files_after_delete"])


# ---------------------------------------------------------------------------
# The way back
# ---------------------------------------------------------------------------


needs_old_code = pytest.mark.skipif(
    not os.environ.get("SF_PRE_UPGRADE_PYTHON"),
    reason="set SF_PRE_UPGRADE_PYTHON to the python of a c8f62ba checkout",
)


def _old_code(root: Path, *args: str, **extra: str) -> dict[str, Any]:
    environment = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    done = subprocess.run(
        [os.environ["SF_PRE_UPGRADE_PYTHON"], str(HERE / "rollback_check.py"), str(root), *args],
        capture_output=True,
        text=True,
        timeout=600,
        env={**environment, **extra},
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.splitlines()[-1])


@needs_old_code
def test_the_old_code_still_works_on_an_upgraded_data_directory(tmp_path: Path) -> None:
    """Roll back without restoring the database: keys, settings and models survive."""
    root = tmp_path.resolve()
    scenario.materialize(FIXTURE, root)
    scenario.converse(root, IDS, COMPANION_SRC)  # the new build runs, loads, serves, writes
    assert _schema_version(root / scenario.DB_NAME) == SCHEMA_VERSION
    for relative, blob in FIXTURE["files"].items():  # the conversation deletes two models
        if relative.startswith("models/"):
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            (root / relative).write_bytes(base64.b64decode(blob))

    old = _old_code(root)
    assert old["schema_known_to_old_code"] == 16
    then = old["answers"]
    assert then["model_ids"] == RECORDED["model_ids"]
    assert then["settings"] == RECORDED["settings"]
    assert then["keys"] == RECORDED["keys"]
    assert then["scopes"] == RECORDED["scopes"]
    assert then["loads"] == RECORDED["loads"]
    assert {r["model"]: r["build"] for r in then["launches"]} == {
        r["model"]: r["build"] for r in RECORDED["launches"]
    }
    for group, name in EXACT:
        assert then[group][name] == RECORDED[group][name], f"{group}.{name}"


@needs_old_code
def test_rolling_back_after_a_key_rotation_and_a_config_save(tmp_path: Path) -> None:
    """The one thing that does not travel back: the overlap of a rotated key.

    The new code keeps the previous secret in ``prev_hash``; the old code reads only
    ``key_hash``, so after a rollback the new secret works at once and the previous
    one stops, however much of the overlap was left.
    """
    from studioforge.core.accounts import AccountStore

    root = tmp_path.resolve()
    scenario.materialize(FIXTURE, root)
    with scenario.server(root) as (app, _http):
        store = AccountStore(app.state.db, app.state.config.data_dir)
        general = next(k for k in store.list_keys() if k.name == "general")
        _record, rotated = store.rotate_key(general.id, overlap_hours=24)
        app.state.config.save()  # writes the new sections the old code does not know

    tokens = {
        "previous": scenario.throwaway_token("inference"),
        "rotated": rotated,
        "admin": scenario.throwaway_token("admin"),
    }
    old = _old_code(root, "tokens", SF_ROLLBACK_TOKENS=json.dumps(tokens))
    assert old["tokens"] == {"previous": 401, "rotated": 200, "admin": 200}
