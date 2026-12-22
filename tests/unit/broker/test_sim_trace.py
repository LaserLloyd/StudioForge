# SPDX-License-Identifier: MIT-0
"""Traces: what a server log is reduced to, and a busy made-up day replayed."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import structlog

from studioforge.broker import simulator as s

ROOT = Path(__file__).parents[3]
FIXTURES = ROOT / "tests" / "fixtures" / "broker"
LOG = FIXTURES / "synthetic_gpu_log.jsonl"
DAY = FIXTURES / "synthetic_day.jsonl"
KEYS = {"t", "op", "tenant", "cards", "class"}


def _lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def _cli():
    spec = importlib.util.spec_from_file_location("broker_sim", ROOT / "scripts" / "broker_sim.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_log_is_reduced_to_tenant_cards_times_and_class_only():
    """No reason, model name, lease id or address survives; tenants become t1, t2 ..."""
    rows = s.reduce_log(_lines(LOG))
    assert all(set(row) == KEYS for row in rows)
    assert [(r["t"], r["op"], r["tenant"], r["cards"], r["class"]) for r in rows] == [
        (0.0, "acquire", "t1", [2], 3),
        (900.0, "acquire", "t2", [0, 1], 3),
        (2100.0, "vacate", "t2", [0, 1], 1),
        (2190.0, "release", "t2", [0, 1], 3),
        (2220.0, "acquire", "t3", [0], 1),
        (3300.0, "release", "t1", [2], 3),
        (4500.0, "release", "t3", [0], 1),
    ]
    text = s.dump_trace(rows)
    for secret in ("example", "reason", "ls_", "invalid", "model"):
        assert secret not in text


def test_keep_names_keeps_the_holders_and_still_nothing_else():
    rows = s.reduce_log(_lines(LOG), keep_names=True)
    assert [r["tenant"] for r in rows][:2] == ["example-translator", "example-lane"]
    assert "example/model" not in s.dump_trace(rows)


@pytest.mark.parametrize("prefix", ["", "2026-12-20 10:00:00,123 INFO "])
def test_the_console_format_of_the_log_is_read_too(prefix):
    """Lines as the server's own renderer writes them, with and without the file's stamp."""
    render = structlog.dev.ConsoleRenderer(colors=False)

    def line(event: str, at: str, **fields) -> str:
        data = {
            "event": event,
            "level": "info",
            "logger": "studioforge.core.manager",
            "timestamp": f"2026-12-20T{at}Z",
            **fields,
        }
        return prefix + render(None, "info", data)

    tricky = "devices=[3] holder=nobody priority=1 it's"
    lines = [
        line(
            "gpu lease acquired",
            "01:00:00.000000",
            lease_id="ls_1",
            devices=[0, 1],
            holder="an app's name",
            model_ids=["x/y holder=z"],
            reason=tricky,
            priority=2,
        ),
        line(
            "gpu lease vacate requested",
            "01:00:10.000000",
            lease_id="ls_1",
            holder="an app's name",
            devices=[0, 1],
            requester="other",
            requester_priority=1,
        ),
        line(
            "gpu lease released by the system: idle past its ttl",
            "01:00:20.000000",
            lease_id="ls_1",
            holder="an app's name",
            devices=[0, 1],
        ),
    ]
    rows = s.reduce_log(lines, keep_names=True)
    assert [(r["t"], r["op"], r["tenant"], r["cards"], r["class"]) for r in rows] == [
        (0.0, "acquire", "an app's name", [0, 1], 2),
        (10.0, "vacate", "an app's name", [0, 1], 1),
        (20.0, "release", "an app's name", [0, 1], 2),
    ]


def test_a_broken_line_of_a_log_is_skipped_and_a_broken_line_of_a_trace_is_named():
    assert (
        s.reduce_log(["{not json", "gpu lease acquired", '{"event": "gpu lease released"}']) == []
    )
    with pytest.raises(ValueError, match="line 2"):
        s.read_trace([json.dumps(s.reduce_log(_lines(LOG))[0]), '{"t": 1, "op": "fly"}'])


def test_the_day_fixture_is_the_synthetic_day():
    licence, *rows = _lines(DAY)
    assert "SPDX-License-Identifier: MIT-0" in licence
    assert rows == s.dump_trace(s.synthetic_day(1)).splitlines()


@pytest.fixture(scope="module")
def day() -> dict:
    return s.compare(s.read_trace(_lines(DAY)))


def test_the_synthetic_day_through_the_broker_serves_everybody_and_people_at_once(day, capsys):
    """Printed side by side with the same demand through ``vt.1``."""
    with capsys.disabled():
        print("\n" + s.table_of(day))
    broker, old = day["broker"], day["vt1"]
    assert broker["unserved"] == 0 and broker["forced_ends"] == 0
    assert broker["wait_s"]["1"]["max_s"] <= 60
    assert old["wait_s"]["1"]["median_s"] > 600, "without priorities a person waits"
    assert broker["preemptions"] > 0 and old["preemptions"] == 0
    assert broker["refusals"] == 0 and old["refusals"] > 1000, "old clients ask again and again"


def test_a_trace_can_be_replayed_on_the_very_same_cards():
    rows = s.reduce_log(_lines(LOG))
    sim = s.replay(rows, exact=True, start="12:00")
    assert sim.metrics.unserved == 0 and sim.metrics.grants >= 3
    first = [e for _, e in sim.told("lease.granted") if e.tenant == "t2"][0]
    assert first.data["devices"] == [0, 1]


def test_loads_of_a_trace_become_models_and_go_again():
    rows = [
        {"t": 10, "op": "load", "tenant": "chat", "cards": [1], "class": 1},
        {"t": 600, "op": "unload", "tenant": "chat", "cards": [1], "class": 1},
    ]
    sim = s.replay(rows, start="12:00")
    assert sim.metrics.no_room == 0 and not sim.world.models and not sim.catalogue


@pytest.mark.parametrize("name", sorted(s.SCENARIOS))
def test_every_named_scenario_of_the_command_line_runs_and_prints(name, capsys):
    assert _cli().main(["--scenario", name]) == 0
    assert "class 3 wait max_s" in capsys.readouterr().out


def test_the_command_line_reduces_a_log_replays_it_and_runs_random_traffic(tmp_path, capsys):
    cli = _cli()
    out = tmp_path / "day.jsonl"
    assert cli.main(["--from-log", str(LOG), "--out", str(out)]) == 0
    assert len(s.read_trace(_lines(out))) == 7
    capsys.readouterr()
    assert cli.main(["--trace", str(out), "--json"]) == 0
    assert set(json.loads(capsys.readouterr().out)) == {"broker", "vt1"}
    assert cli.main(["--random", "1", "--days", "0.2"]) == 0
    assert "checked:" in capsys.readouterr().out
    assert cli.main(["--trace", str(tmp_path / "missing.jsonl")]) == 1
