# SPDX-License-Identifier: MIT-0
"""The broker stays a module of its own, and says nothing it should not."""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import pytest

from studioforge.broker.errors import CONFLICT_CASES, STATUS

ROOT = Path(__file__).resolve().parents[3]
BROKER = ROOT / "src" / "studioforge" / "broker"
CONTRACT = ROOT / "docs" / "contracts" / "broker"
FILES = sorted(BROKER.glob("*.py"))


def _imports(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{path.name}: relative import"
            found.add(node.module or "")
    return found


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_the_broker_needs_nothing_of_the_server_and_no_package(path: Path) -> None:
    """No model code, no HTTP framework: ComfyUI-like tenants are as good as any other."""
    for name in _imports(path):
        top = name.split(".")[0]
        if top == "studioforge":
            assert name.startswith("studioforge.broker"), f"{path.name} imports {name}"
        else:
            assert top in sys.stdlib_module_names, f"{path.name} imports {name}"


def test_the_server_meets_the_broker_in_its_own_modules_only() -> None:
    """Measuring, running, acting, answering, telling. Whatever else needs it goes through those."""
    users = {
        path.name
        for path in (ROOT / "src" / "studioforge").rglob("*.py")
        if BROKER not in path.parents and "studioforge.broker" in path.read_text(encoding="utf-8")
    }
    assert users == {
        *("broker_reading.py", "broker_runtime.py", "broker_hands.py", "broker_gate.py"),
        *("broker_callbacks.py", "broker_routes.py", "broker_panel.py"),
    }


@pytest.mark.parametrize("path", [*FILES, BROKER / "schema.sql"], ids=lambda p: p.name)
def test_every_file_states_its_licence(path: Path) -> None:
    first = path.read_text(encoding="utf-8").splitlines()[0]
    assert "SPDX-License-Identifier: MIT-0" in first


def test_statuses_are_those_of_the_catalogue() -> None:
    rows = json.loads((CONTRACT / "errors.json").read_text(encoding="utf-8"))["errors"]
    assert {r["code"]: (r["status"], r["retry_after_default_s"]) for r in rows} == STATUS


def test_the_cases_of_a_conflict_are_those_of_the_catalogue() -> None:
    cases = json.loads((CONTRACT / "errors.json").read_text(encoding="utf-8"))["cases"]
    found = {row["code"]: row["retry_after_default_s"] for row in cases["lease_conflict"]}
    assert found == CONFLICT_CASES


def test_every_refusal_in_the_code_is_in_the_catalogue() -> None:
    used = set()
    for path in FILES:
        text = path.read_text(encoding="utf-8")
        used |= set(re.findall(r'BrokerRefusal\(\s*"([a-z_]+)"', text))
    assert used and used <= set(STATUS)
