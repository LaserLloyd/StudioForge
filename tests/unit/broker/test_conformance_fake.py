# SPDX-License-Identifier: MIT-0
"""The conformance suite against the fake broker: one test per check.

The suite runs once, with the fake's clock running fast, on a local port the
system picks. The fake is also the proof that the suite itself is runnable.
"""

from __future__ import annotations

import json
import re
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SDK_SRC = REPO_ROOT / "packages" / "studioforge-tenant" / "src"
if str(SDK_SRC) not in sys.path:
    sys.path.insert(0, str(SDK_SRC))

from studioforge_tenant.testing import conformance  # noqa: E402
from studioforge_tenant.testing.fake_broker import FakeBroker, FakeKey  # noqa: E402

SCHEMA_DIR = REPO_ROOT / "docs" / "contracts" / "broker" / "schemas"
SPEED = 50.0
MODEL = "example/model"
#: The findings of the rc1 review that were reproduced there and can be seen over HTTP. (A9, the
#: ``vt1_refuse_occupied`` default, needs a program outside the broker on a card, which no
#: request can bring about.)
TESTED_FINDINGS = ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "B1", "B2", "C6")

# One test of this module runs the whole suite; a failing run waits longer than a good one.
pytestmark = pytest.mark.timeout(900)


def _keys() -> tuple[dict[str, FakeKey], dict[str, str]]:
    """Four throwaway keys, made afresh for every run."""
    tokens = {name: f"sk-test-{uuid.uuid4().hex}" for name in ("admin", "admin2", "a", "b")}
    any_tenant = ["tenant-a", "tenant-b", "bench"]
    keys = {
        tokens["admin"]: FakeKey("k-admin", "admin", any_tenant, "tenant-a"),
        tokens["admin2"]: FakeKey("k-admin-2", "admin", any_tenant, "tenant-a"),
        tokens["a"]: FakeKey("k-a", "inference", ["tenant-a", "bench"], "tenant-a"),
        tokens["b"]: FakeKey("k-b", "inference", ["tenant-b"], "tenant-b"),
    }
    return keys, tokens


def _target(
    url: str, tokens: dict[str, str], second: bool = True, model: str | None = MODEL
) -> conformance.Target:
    return conformance.Target(
        url=url,
        admin_key=tokens["admin"],
        key_a=tokens["a"],
        key_b=tokens["b"],
        schema_dir=SCHEMA_DIR,
        speed=SPEED,
        admin_key_2=tokens["admin2"] if second else None,
        model_id=model,
    )


@pytest.fixture(scope="module")
def broker() -> Iterator[tuple[FakeBroker, dict[str, str]]]:
    keys, tokens = _keys()
    with FakeBroker(port=0, keys=keys, speed=SPEED) as fake:
        yield fake, tokens


@pytest.fixture(scope="module")
def server(broker: tuple[FakeBroker, dict[str, str]]) -> tuple[str, dict[str, str]]:
    return broker[0].url, broker[1]


@pytest.fixture(scope="module")
def report(server: tuple[str, dict[str, str]]) -> conformance.Report:
    url, tokens = server
    return conformance.run_conformance(_target(url, tokens), allow_policy_reset=True)


@pytest.mark.parametrize("check_id", list(conformance.CHECKS))
def test_the_fake_conforms(report: conformance.Report, check_id: str) -> None:
    result = report.result(check_id)
    assert result.status != "fail", f"[{result.section}] {result.reason}"


def test_no_check_is_skipped_with_all_four_keys(report: conformance.Report) -> None:
    assert [r.id for r in report.results if r.status == "skip"] == []


def test_the_refused_inference_calls_loaded_nothing(
    report: conformance.Report, broker: tuple[FakeBroker, dict[str, str]]
) -> None:
    """The suite only makes loads that must be refused (review A11, A12)."""
    assert report.result("inference.preempted").status == "pass"
    assert broker[0].loaded == []


def test_without_a_model_the_inference_checks_are_skipped(
    server: tuple[str, dict[str, str]],
) -> None:
    url, tokens = server
    partial = conformance.run_conformance(
        _target(url, tokens, model=None), only=["inference.*"], allow_policy_reset=True
    )
    assert [r.status for r in partial.results] == ["skip", "skip"]


@pytest.mark.parametrize("finding", TESTED_FINDINGS)
def test_a_tested_finding_has_a_check(finding: str) -> None:
    pattern = re.compile(rf"\(review[^)]*\b{finding}\b[^)]*\)")
    assert [c.id for c in conformance.CHECKS.values() if pattern.search(c.doc)], finding


def test_without_a_second_admin_key_that_check_is_skipped(
    server: tuple[str, dict[str, str]],
) -> None:
    url, tokens = server
    partial = conformance.run_conformance(
        _target(url, tokens, second=False),
        only=["overrides.not_your_override"],
        allow_policy_reset=True,
    )
    assert [r.status for r in partial.results] == ["skip"]
    assert partial.ok


def test_the_run_leaves_no_errors(report: conformance.Report) -> None:
    assert report.errors == []


def test_the_report_prints_and_dumps_without_a_key(
    report: conformance.Report, server: tuple[str, dict[str, str]]
) -> None:
    _, tokens = server
    data = json.loads(report.to_json())
    assert [r["id"] for r in data["results"]] == list(conformance.CHECKS)
    assert sum(data["counts"].values()) == len(conformance.CHECKS)
    for text in (str(report), report.to_json(), repr(_target("http://127.0.0.1:1", tokens))):
        assert not any(token in text for token in tokens.values())


def test_every_check_has_a_section_and_a_docstring() -> None:
    assert len(conformance.CHECKS) >= 30
    for item in conformance.CHECKS.values():
        assert item.section.isdigit() and item.doc


def test_without_allow_policy_reset_nothing_is_touched() -> None:
    target = conformance.Target("http://127.0.0.1:1", "x", "y", "z")
    with pytest.raises(conformance.ConformanceRefused, match="allow-policy-reset"):
        conformance.run_conformance(target)


def test_a_server_in_use_is_refused(server: tuple[str, dict[str, str]]) -> None:
    url, tokens = server
    s = conformance.Suite(_target(url, tokens))
    lease = s.expect(s.post(s.a, s.vt1_body([0])), 200)
    try:
        with pytest.raises(conformance.ConformanceRefused, match="standing leases"):
            conformance.run_conformance(_target(url, tokens), allow_policy_reset=True)
    finally:
        s.release(lease["id"], s.a)
        s.http.close()


def test_a_server_without_the_broker_is_refused() -> None:
    keys, tokens = _keys()
    with (
        FakeBroker(port=0, keys=keys, protocol="vt.1", speed=SPEED) as old,
        pytest.raises(conformance.ConformanceRefused),
    ):
        conformance.run_conformance(_target(old.url, tokens), allow_policy_reset=True)


def test_the_policy_is_put_back_and_only_selects(server: tuple[str, dict[str, str]]) -> None:
    url, tokens = server
    s = conformance.Suite(_target(url, tokens))
    try:
        before = s.get("/api/broker/v1/policy")
        partial = conformance.run_conformance(
            _target(url, tokens), only=["capabilities.*"], allow_policy_reset=True
        )
        assert [r.id for r in partial.results] == ["capabilities.flags"]
        assert s.get("/api/broker/v1/policy") == before
    finally:
        s.http.close()


def test_an_unknown_check_id_is_an_error() -> None:
    target = conformance.Target("http://127.0.0.1:1", "x", "y", "z")
    with pytest.raises(ValueError, match="no check matches"):
        conformance.run_conformance(target, only=["no.such.check"], allow_policy_reset=True)


def test_the_cli_takes_keys_from_the_environment_only(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    names = ("ADMIN_KEY", "ADMIN_KEY_2", "KEY_A", "KEY_B")
    for name in (f"BROKER_TEST_{suffix}" for suffix in names):
        monkeypatch.delenv(name, raising=False)
    assert conformance.main(["--url", "http://127.0.0.1:1", "--allow-policy-reset"]) == 2
    assert "BROKER_TEST_ADMIN_KEY" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        conformance.main(["--url", "http://127.0.0.1:1", "--admin-key", "x"])
