# SPDX-License-Identifier: MIT-0
"""The broker core behind HTTP passes the same black-box suite as the fake broker.

The two were written by different hands from ``docs/BROKER.md``; that both pass is what says the
contract can be implemented as written.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.unit.broker.core_server import CoreServer

ROOT = Path(__file__).resolve().parents[3]
SDK_SRC = ROOT / "packages" / "studioforge-tenant" / "src"
if str(SDK_SRC) not in sys.path:
    sys.path.insert(0, str(SDK_SRC))

from studioforge_tenant.testing.conformance import (  # noqa: E402
    CHECKS,
    Report,
    Target,
    run_conformance,
)

ADMIN, KEY_A, KEY_B, ADMIN_2 = ("sf-test-" + c * 40 for c in "abcd")
SPEED = 20.0


@pytest.fixture(scope="module")
def outcome() -> Iterator[tuple[Report, CoreServer]]:
    keys = {
        ADMIN: ("k-admin", "admin"),
        ADMIN_2: ("k-admin-2", "admin"),
        KEY_A: ("k-a", "inference"),
        KEY_B: ("k-b", "inference"),
    }
    with CoreServer(keys, speed=SPEED) as rig:
        target = Target(
            url=rig.url,
            admin_key=ADMIN,
            key_a=KEY_A,
            key_b=KEY_B,
            admin_key_2=ADMIN_2,
            schema_dir=ROOT / "docs" / "contracts" / "broker" / "schemas",
            speed=SPEED,
            model_id="example-model",
        )
        yield run_conformance(target, allow_policy_reset=True), rig


@pytest.mark.parametrize("check_id", list(CHECKS))
def test_the_core_conforms(outcome: tuple[Report, CoreServer], check_id: str) -> None:
    result = next(r for r in outcome[0].results if r.id == check_id)
    assert result.status == "pass", result.reason


def test_the_server_had_no_errors_of_its_own(outcome: tuple[Report, CoreServer]) -> None:
    assert outcome[1].failures == []
