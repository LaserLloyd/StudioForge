"""The live run monitor's decisions (D95): live rate, report, issues, fixes, splits."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from studioforge.core import monitor as mon
from studioforge.core.planner import engine_tensor_split, loop_contained_split, unrolled_layer_count

GIB = 1024**3


# ---------------------------------------------------------------------------
# spec
# ---------------------------------------------------------------------------


def test_monitor_is_off_unless_asked() -> None:
    assert mon.parse_spec(None) is None
    assert mon.parse_spec(False) is None
    assert mon.parse_spec({"enabled": False}) is None
    spec = mon.parse_spec(True)
    assert spec is not None and spec.fixes == []


def test_fix_list_shorthand_keeps_canonical_order_without_repeats() -> None:
    spec = mon.parse_spec(["add_devices", "drop_slots", "drop_slots"])
    assert spec is not None
    assert spec.fixes == ["drop_slots", "add_devices"]


def test_unknown_fix_or_field_is_refused() -> None:
    with pytest.raises(ValueError):
        mon.parse_spec(["reboot_box"])
    with pytest.raises(ValueError):
        mon.parse_spec({"fixes": [], "surprise": 1})
    with pytest.raises(ValueError):
        mon.parse_spec("yes")


# ---------------------------------------------------------------------------
# live rate from /slots
# ---------------------------------------------------------------------------


def _slots(*rows: tuple[int, int, bool, int]) -> list[dict[str, Any]]:
    return [
        {
            "id": sid,
            "id_task": task,
            "is_processing": busy,
            "n_ctx": 90112,
            "next_token": [{"n_decoded": decoded}],
        }
        for sid, task, busy, decoded in rows
    ]


def test_aggregate_is_every_stream_per_wall_second() -> None:
    # The 2026-12-16 Inkling run: three streams at ~14.5 each, 43.5 together.
    before = mon.parse_slots(_slots((0, 10, True, 26081), (1, 11, True, 4539), (2, 12, True, 2113)))
    after = mon.parse_slots(_slots((0, 10, True, 26509), (1, 11, True, 4990), (2, 12, True, 2541)))
    rate = mon.live_rate(before, after, 30.0)
    assert rate is not None
    assert rate["aggregate_tps"] == pytest.approx(43.6, abs=0.1)
    assert rate["per_stream_tps"] == pytest.approx(14.3, abs=0.1)
    assert rate["busy_slots"] == 3 and rate["streams_measured"] == 3


def test_a_new_task_counts_its_own_tokens_and_is_not_a_full_window_stream() -> None:
    before = mon.parse_slots(_slots((0, 1, True, 900), (1, 2, True, 100)))
    after = mon.parse_slots(_slots((0, 7, True, 50), (1, 2, True, 400)))
    rate = mon.live_rate(before, after, 10.0)
    assert rate is not None
    assert rate["tokens"] == 350
    assert rate["streams_measured"] == 1 and rate["per_stream_tps"] == 30.0


def test_idle_is_none_and_old_next_token_object_is_read() -> None:
    idle = mon.parse_slots(_slots((0, 1, False, 10)))
    assert mon.live_rate(idle, idle, 60.0) is None
    legacy = mon.parse_slots(
        [{"id": 0, "id_task": 3, "is_processing": True, "next_token": {"n_decoded": 7}}]
    )
    assert legacy[0].n_decoded == 7
    assert mon.parse_slots("garbage") == []


# ---------------------------------------------------------------------------
# report and issues
# ---------------------------------------------------------------------------


def _gpu(index: int, free_gib: float, total_gib: float = 31.84) -> Any:
    return SimpleNamespace(
        index=index,
        name="RTX 5090",
        free_bytes=int(free_gib * GIB),
        total_bytes=int(total_gib * GIB),
    )


def _plan(per_gpu: dict[int, float], total_gib: float, parallel: int = 3, ctx: int = 89960) -> Any:
    return SimpleNamespace(
        devices=sorted(per_gpu),
        parallel=parallel,
        ctx_per_slot=ctx,
        ctx_size=ctx,
        kv_cache_type="q8_0",
        per_gpu_bytes={d: int(g * GIB) for d, g in per_gpu.items()},
        estimate=SimpleNamespace(total_bytes=int(total_gib * GIB)),
    )


def _report(
    measured: dict[int, float], gpus: list[Any], plan: Any, rate: Any = None
) -> dict[str, Any]:
    return mon.build_report(
        model_id="m",
        arch="inkling2_loop",
        attention="iswa",
        plan=plan,
        measured_total=int(sum(measured.values()) * GIB),
        measured_per_gpu={d: int(g * GIB) for d, g in measured.items()},
        gpus=gpus,
        slot_kv_bytes=int(0.8 * GIB),
        rate=rate,
        est_gen_tps=60.0,
        thresholds=mon.Thresholds(),
    )


def test_the_lopsided_inkling_run_is_caught() -> None:
    plan = _plan({0: 15.8, 1: 16.1}, 31.9)
    report = _report({0: 28.5, 1: 3.9}, [_gpu(0, 0.5), _gpu(1, 27.5)], plan)
    assert report["verdict"] == "ok"  # the total was right: the SPLIT was wrong
    codes = [
        i["code"] for i in mon.evaluate(report, baseline_tps=None, thresholds=mon.Thresholds())
    ]
    assert codes[0] == "card_full"
    assert codes.count("split_mismatch") == 2


def test_verdicts_and_spare_slots() -> None:
    plan = _plan({0: 12.0, 1: 12.0}, 24.0)
    under = _report({0: 14.0, 1: 14.0}, [_gpu(0, 17.0), _gpu(1, 17.0)], plan)
    assert under["verdict"] == "planner_under"
    assert "needs planner work" in under["verdict_message"]
    over = _report({0: 8.0, 1: 8.0}, [_gpu(0, 23.0), _gpu(1, 23.0)], plan)
    assert over["verdict"] == "planner_over"
    ok = _report({0: 12.5, 1: 12.0}, [_gpu(0, 19.0), _gpu(1, 19.0)], plan)
    assert ok["verdict"] == "ok" and "acceptable" in ok["verdict_message"]
    # ~15.8 GiB spare per card over headroom, one slot costs 0.8 GiB split ~50/50.
    assert ok["could_add_slots"] and ok["could_add_slots"] >= 30
    assert ok["could_raise_ctx_per_slot_to"] > 89960


def test_overrun_inside_headroom_is_critical_and_slow_needs_strikes() -> None:
    t = mon.Thresholds()
    plan = _plan({0: 12.0, 1: 12.0}, 24.0)
    report = _report({0: 14.5, 1: 14.0}, [_gpu(0, 2.5), _gpu(1, 3.0)], plan)
    issues = mon.evaluate(report, baseline_tps=None, thresholds=t)
    assert issues[0]["code"] == "vram_overrun" and issues[0]["severity"] == "critical"
    assert mon.overburdened(issues, strikes=1, thresholds=t)

    slow = _report(
        {0: 12.0, 1: 12.0},
        [_gpu(0, 15.0), _gpu(1, 15.0)],
        plan,
        rate={"aggregate_tps": 9.0, "per_stream_tps": 3.0},
    )
    slow_issues = mon.evaluate(slow, baseline_tps=None, thresholds=t)
    assert [i["code"] for i in slow_issues] == ["slow_generation"]
    assert not mon.overburdened(slow_issues, strikes=1, thresholds=t)
    assert mon.overburdened(slow_issues, strikes=2, thresholds=t)


def test_slow_against_own_baseline() -> None:
    plan = _plan({0: 12.0, 1: 12.0}, 24.0)
    report = _report(
        {0: 12.0, 1: 12.0},
        [_gpu(0, 15.0), _gpu(1, 15.0)],
        plan,
        rate={"aggregate_tps": 30.0, "per_stream_tps": 10.0},
    )
    t = mon.Thresholds()
    assert mon.evaluate(report, baseline_tps=20.0, thresholds=t) == []
    assert mon.evaluate(report, baseline_tps=40.0, thresholds=t)[0]["code"] == "slow_generation"


def test_slower_than_its_own_history_at_fewer_streams() -> None:
    """The 2026-12-17 Inkling run (D97): ~14.6 tok/s a stream at ~8.9 busy for
    four hours, then 6.2 at 4 busy from the minute the monitor attached -- so
    its own baseline was the slow speed and nothing was raised."""
    t = mon.Thresholds()
    plan = _plan({0: 17.9, 1: 18.2}, 33.6, parallel=9, ctx=73728)
    rate = {"aggregate_tps": 24.8, "per_stream_tps": 6.2, "busy_slots": 4}
    report = _report({0: 19.3, 1: 24.2}, [_gpu(0, 13.1), _gpu(1, 8.9)], plan, rate=rate)
    history = {"per_stream_tps": 14.6, "busy_slots": 8.9, "tokens": 1998990}
    assert mon.evaluate(report, baseline_tps=6.5, thresholds=t) == []
    issues = mon.evaluate(report, baseline_tps=6.5, thresholds=t, history=history)
    assert [i["code"] for i in issues] == ["slow_generation"]
    assert issues[0]["data"]["memory_ok"] is True
    assert issues[0]["data"]["history_tps"] == 14.6
    assert "before the monitor attached" in issues[0]["message"]
    # Busier than the history averaged: more streams share the cards, not judged.
    busier = dict(rate, busy_slots=12)
    report2 = _report({0: 19.3, 1: 24.2}, [_gpu(0, 13.1), _gpu(1, 8.9)], plan, rate=busier)
    assert mon.evaluate(report2, baseline_tps=None, thresholds=t, history=history) == []
    # Within the fraction: fine.
    ok = dict(rate, per_stream_tps=9.0)
    report3 = _report({0: 19.3, 1: 24.2}, [_gpu(0, 13.1), _gpu(1, 8.9)], plan, rate=ok)
    assert mon.evaluate(report3, baseline_tps=None, thresholds=t, history=history) == []


def test_slow_with_a_card_out_of_headroom_is_not_memory_ok() -> None:
    t = mon.Thresholds()
    plan = _plan({0: 12.0, 1: 12.0}, 24.0)
    report = _report(
        {0: 12.0, 1: 12.0},
        [_gpu(0, 2.0), _gpu(1, 15.0)],
        plan,
        rate={"aggregate_tps": 9.0, "per_stream_tps": 3.0},
    )
    slow = mon.evaluate(report, baseline_tps=None, thresholds=t)
    assert slow[0]["code"] == "slow_generation" and slow[0]["data"]["memory_ok"] is False


# ---------------------------------------------------------------------------
# fixes
# ---------------------------------------------------------------------------


def test_no_fix_unless_enabled_and_drop_slots_is_sized() -> None:
    t = mon.Thresholds()
    plan = _plan({0: 12.0, 1: 12.0}, 24.0, parallel=8, ctx=65536)
    report = _report({0: 14.5, 1: 14.0}, [_gpu(0, 1.0), _gpu(1, 1.5)], plan)
    none = mon.MonitorSpec()
    assert mon.propose_fix(none, report, exhausted=set(), extra_devices=[], thresholds=t) is None
    spec = mon.MonitorSpec(fixes=["drop_slots"])
    fix = mon.propose_fix(spec, report, exhausted=set(), extra_devices=[], thresholds=t)
    assert fix is not None and fix.action == "drop_slots"
    assert 1 <= fix.parallel < 8 and fix.ctx_per_slot == 65536
    # Exhausted, the next enabled fix gets its turn.
    spec2 = mon.MonitorSpec(fixes=["drop_slots", "drop_context"])
    nxt = mon.propose_fix(spec2, report, exhausted={"drop_slots"}, extra_devices=[], thresholds=t)
    assert nxt is not None and nxt.action == "drop_context"
    assert nxt.parallel == 8 and 8192 <= nxt.ctx_per_slot < 65536 and nxt.ctx_per_slot % 1024 == 0


def test_floors_and_add_devices() -> None:
    t = mon.Thresholds()
    plan = _plan({0: 12.0, 1: 12.0}, 24.0, parallel=1, ctx=8192)
    report = _report({0: 14.5, 1: 14.0}, [_gpu(0, 1.0), _gpu(1, 1.5)], plan)
    spec = mon.MonitorSpec(fixes=["drop_slots", "drop_context", "add_devices"])
    assert mon.propose_fix(spec, report, exhausted=set(), extra_devices=[], thresholds=t) is None
    fix = mon.propose_fix(spec, report, exhausted=set(), extra_devices=[2, 3], thresholds=t)
    assert fix is not None and fix.action == "add_devices" and fix.devices == [0, 1, 2, 3]


def test_restart_is_for_slow_runs_with_memory_to_spare() -> None:
    t = mon.Thresholds()
    plan = _plan({0: 12.0, 1: 12.0}, 24.0, parallel=8, ctx=65536)
    roomy = _report({0: 12.0, 1: 12.0}, [_gpu(0, 15.0), _gpu(1, 15.0)], plan)
    spec = mon.MonitorSpec(fixes=["drop_slots", "restart"])
    assert spec.fixes == ["drop_slots", "restart"]  # as given; parse_spec orders
    spec = mon.parse_spec(["drop_slots", "restart"])
    assert spec is not None and spec.fixes == ["restart", "drop_slots"]
    fix = mon.propose_fix(spec, roomy, exhausted=set(), extra_devices=[], thresholds=t)
    assert fix is not None and fix.action == "restart"
    assert (fix.parallel, fix.ctx_per_slot, fix.devices) == (8, 65536, [0, 1])
    # Already restarted once: the shape is the problem, drop slots next.
    nxt = mon.propose_fix(spec, roomy, exhausted={"restart"}, extra_devices=[], thresholds=t)
    assert nxt is not None and nxt.action == "drop_slots"
    # Out of headroom: a restart would land in the same place.
    tight = _report({0: 14.5, 1: 14.0}, [_gpu(0, 1.0), _gpu(1, 1.5)], plan)
    mem = mon.propose_fix(spec, tight, exhausted=set(), extra_devices=[], thresholds=t)
    assert mem is not None and mem.action == "drop_slots"
    only_restart = mon.parse_spec(["restart"])
    assert only_restart is not None
    assert (
        mon.propose_fix(only_restart, tight, exhausted=set(), extra_devices=[], thresholds=t)
        is None
    )


# ---------------------------------------------------------------------------
# looped stacks: llama.cpp splits against the unrolled layer count
# ---------------------------------------------------------------------------


def _inkling() -> Any:
    return SimpleNamespace(
        n_layer=24,
        n_vocab=201024,
        n_embd=2304,
        tensor_bytes=27_808_121_856,
        param_count=0,
        extra={"loop_start": 6, "loop_end": 18, "loop_count": 3},
    )


def test_unrolled_layer_count() -> None:
    assert unrolled_layer_count(_inkling()) == 50
    assert unrolled_layer_count(SimpleNamespace(n_layer=40, extra={})) == 40


def test_engine_split_rescales_only_looped_models() -> None:
    plain = SimpleNamespace(n_layer=40, extra={})
    assert engine_tensor_split(plain, [0.5, 0.5]) == [0.5, 0.5]
    # Weights only: 0.5 of 24 real layers is the boundary at unrolled index 12.
    assert engine_tensor_split(_inkling(), [0.5007, 0.4993]) == [0.2403, 0.7597]
    # With the cache, the repeats' KV on the last card pulls the boundary up.
    with_kv = engine_tensor_split(
        _inkling(), [0.5007, 0.4993], weights_bytes=27_808_121_856, kv_bytes=5 * GIB
    )
    assert 0.25 < with_kv[0] < 0.28 and sum(with_kv) == pytest.approx(1.0, abs=1e-3)


def test_loop_contained_split_keeps_the_loop_on_one_card() -> None:
    estimate = SimpleNamespace(
        weights_bytes=27_808_121_856, kv_bytes=int(2.5 * GIB), total_bytes=int(32.0 * GIB)
    )
    caps = {0: int(28 * GIB), 1: int(28 * GIB)}
    placed = loop_contained_split(_inkling(), [0, 1], caps, estimate)
    assert placed is not None
    fractions, per_gpu = placed
    assert fractions == [0.12, 0.88]  # the boundary sits exactly at loop_start (6 / 50)
    assert per_gpu[1] > per_gpu[0]
    # When the last card cannot hold the loop and everything after it: None.
    tight = {0: int(28 * GIB), 1: int(15 * GIB)}
    assert loop_contained_split(_inkling(), [0, 1], tight, estimate) is None
    assert (
        loop_contained_split(SimpleNamespace(n_layer=24, extra={}), [0, 1], caps, estimate) is None
    )


# ---------------------------------------------------------------------------
# the runner, against a fake manager
# ---------------------------------------------------------------------------


class _FakeSupervisor:
    def __init__(self, instance: Any, slot_rows: list[list[dict[str, Any]]]) -> None:
        self.instance = instance
        self.slot_rows = slot_rows

    def list(self) -> list[Any]:
        return [self.instance] if self.instance is not None else []

    def get(self, model_id: str) -> Any:
        return self.instance if self.instance and self.instance.model_id == model_id else None

    async def slots(self, model_id: str) -> Any:
        return self.slot_rows.pop(0) if self.slot_rows else None

    metrics_text: str | None = None

    async def metrics(self, model_id: str) -> str | None:
        return self.metrics_text


def _fake_manager(tmp_path: Any, free_gib: tuple[float, float]) -> Any:
    from studioforge.config import Config
    from studioforge.types import LoadPlan, VramEstimate

    plan = LoadPlan(
        model_id="m",
        devices=[0, 1],
        parallel=8,
        ctx_size=65536,
        ctx_per_slot=65536,
        kv_cache_type="q8_0",
        kv_cache_type_v="q8_0",
        per_gpu_bytes={0: 14 * GIB, 1: 14 * GIB},
        estimate=VramEstimate(weights_bytes=20 * GIB, kv_bytes=6 * GIB, compute_bytes=2 * GIB),
    )
    instance = SimpleNamespace(
        model_id="m",
        state="ready",
        pid=1234,
        plan=plan,
        started_at=1.0,
        restarts=0,
        last_error=None,
    )
    rows = [
        _slots((0, 1, True, 100), (1, 2, True, 100)),
        _slots((0, 1, True, 400), (1, 2, True, 400)),
    ]
    loads: list[dict[str, Any]] = []

    async def load(model_id: str, **kwargs: Any) -> Any:
        loads.append({"model_id": model_id, **kwargs})
        return instance

    config = Config(data_dir=tmp_path)
    return SimpleNamespace(
        config=config,
        supervisor=_FakeSupervisor(instance, rows),
        planner=SimpleNamespace(
            probe=SimpleNamespace(list_gpus=lambda: [_gpu(0, free_gib[0]), _gpu(1, free_gib[1])])
        ),
        registry=SimpleNamespace(get=lambda _id: None),
        leases=SimpleNamespace(for_model=lambda _id: None, all=lambda: []),
        load=load,
        loads=loads,
    )


async def test_runner_measures_reports_and_drops_slots_when_a_card_is_full(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import json

    from studioforge.core import manager as manager_mod
    from studioforge.core.monitor_runner import MonitorRunner

    monkeypatch.setattr(
        manager_mod,
        "measure_child_vram",
        lambda probe, pid, devices: (30 * GIB, {0: 16 * GIB, 1: 14 * GIB}),
    )
    fake = _fake_manager(tmp_path, free_gib=(0.4, 9.0))
    runner = MonitorRunner(fake)
    runner.enable("m", mon.MonitorSpec(fixes=["drop_slots"]))
    await runner.tick()  # takes the /slots baseline
    state = runner.get("m")
    assert state is not None and state.slots
    state.slots_at -= 10.0  # pretend the window lasted 10 s
    row = await runner.check("m")
    report = row["report"]
    assert report["throughput"]["aggregate_tps"] == pytest.approx(60.0, abs=0.5)
    assert report["verdict"] == "ok"
    assert [i["code"] for i in row["issues"]][0] == "card_full"
    assert row["fix"]["action"] == "drop_slots"
    await asyncio.sleep(0)  # let the fix task run
    for _ in range(5):
        if fake.loads:
            break
        await asyncio.sleep(0)
    assert fake.loads and fake.loads[0]["parallel"] < 8 and fake.loads[0]["force"] is True
    assert fake.loads[0]["allow_evict"] is False
    await runner.stop()
    assert state.fixes[0]["result"] == "ok"
    lines = (tmp_path / "logs" / "monitor.jsonl").read_text(encoding="utf-8").splitlines()
    events = [json.loads(line)["event"] for line in lines]
    assert "check" in events and "fix" in events


async def test_runner_reports_only_without_fixes_and_closes_on_unload(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studioforge.core import manager as manager_mod
    from studioforge.core.monitor_runner import MonitorRunner

    monkeypatch.setattr(
        manager_mod,
        "measure_child_vram",
        lambda probe, pid, devices: (30 * GIB, {0: 16 * GIB, 1: 14 * GIB}),
    )
    fake = _fake_manager(tmp_path, free_gib=(0.4, 9.0))
    runner = MonitorRunner(fake)
    runner.enable("m", mon.MonitorSpec())
    await runner.tick()
    row = await runner.check("m")
    assert "fix" not in row and not fake.loads
    assert runner.issue_count() == 1
    fake.supervisor.instance = None
    await runner.tick()
    assert runner.get("m") is None
    assert runner.finished[0]["why"] == "unloaded"


def test_re_enabling_the_same_spec_does_not_postpone_the_check(tmp_path: Any) -> None:
    from studioforge.core.monitor_runner import MonitorRunner

    runner = MonitorRunner(_fake_manager(tmp_path, free_gib=(10.0, 10.0)))
    first = runner.enable("m", mon.MonitorSpec())
    due = first.next_check_at
    again = runner.enable("m", mon.MonitorSpec())
    assert again is first and again.next_check_at == due
    shorter = runner.enable("m", mon.MonitorSpec(interval_s=60))
    assert shorter.next_check_at <= due
    runner.enable("m", mon.MonitorSpec(interval_s=60, fixes=["drop_slots"]))
    assert runner.get("m").spec.fixes == ["drop_slots"]


def test_monitor_route_scopes() -> None:
    from studioforge.api.auth import is_admin_mutation, required_scope

    m = "/api/models/org/repo/file-Q8_0/monitor"
    assert required_scope("GET", m) == "read"
    assert required_scope("GET", "/api/monitor") == "read"
    assert required_scope("PUT", m) == "inference"
    assert required_scope("DELETE", m) == "inference"
    assert required_scope("POST", m + "/check") == "inference"
    assert not is_admin_mutation("DELETE", m)
    # Deleting the model itself is still an admin box change.
    assert is_admin_mutation("DELETE", "/api/models/org/repo/file-Q8_0")


def test_loop_contained_split_is_opt_in() -> None:
    from studioforge.config import PlannerConfig

    assert PlannerConfig().loop_contained_split is False


async def test_runner_reads_pre_monitor_history_and_restarts_once(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from studioforge.core import manager as manager_mod
    from studioforge.core.monitor_runner import MonitorRunner

    monkeypatch.setattr(
        manager_mod,
        "measure_child_vram",
        lambda probe, pid, devices: (28 * GIB, {0: 14 * GIB, 1: 14 * GIB}),
    )
    fake = _fake_manager(tmp_path, free_gib=(12.0, 12.0))
    fake.config.monitor.strikes_to_fix = 1
    fake.config.monitor.fix_cooldown_s = 0
    # Four hours at ~14.6 tok/s a stream, ~8.9 streams busy per decode.
    fake.supervisor.metrics_text = (
        "llamacpp:tokens_predicted_total 1998990\n"
        "llamacpp:tokens_predicted_seconds_total 136512\n"
        "llamacpp:n_busy_slots_per_decode 8.9\n"
    )
    # Two streams decoding 6 tok/s each over a 10 s window.
    fake.supervisor.slot_rows = [
        _slots((0, 1, True, 100), (1, 2, True, 100)),
        _slots((0, 1, True, 160), (1, 2, True, 160)),
    ]
    runner = MonitorRunner(fake)
    runner.enable("m", mon.MonitorSpec(fixes=["restart", "drop_slots"]))
    await runner.tick()
    state = runner.get("m")
    assert state is not None
    assert state.pre_monitor == {"per_stream_tps": 14.6, "busy_slots": 8.9, "tokens": 1998990}
    assert state.summary()["history_tps"] == 14.6
    state.slots_at -= 10.0
    row = await runner.check("m")
    assert [i["code"] for i in row["issues"]] == ["slow_generation"]
    assert row["fix"]["action"] == "restart"
    for _ in range(5):
        if fake.loads:
            break
        await asyncio.sleep(0)
    assert fake.loads[0]["parallel"] == 8 and fake.loads[0]["devices"] == [0, 1]
    await runner.stop()
    assert state.fixes[0]["result"] == "ok"
    # The history survives the reload; a second collapse is not another restart.
    assert state.pre_monitor is not None
    fake.supervisor.slot_rows = [
        _slots((0, 1, True, 100), (1, 2, True, 100)),
        _slots((0, 1, True, 160), (1, 2, True, 160)),
    ]
    await runner.tick()
    state.slots_at -= 10.0
    row2 = await runner.check("m")
    assert row2["fix"]["action"] == "drop_slots"
    await runner.stop()


async def test_a_crash_and_relaunch_between_two_checks_is_reported(tmp_path: Any) -> None:
    """The relaunched child has a new start time, which took its crash for the normal count."""
    from studioforge.core.monitor_runner import MonitorRunner

    fake = _fake_manager(tmp_path, free_gib=(9.0, 9.0))
    runner = MonitorRunner(fake)
    runner.enable("m", mon.MonitorSpec())
    child = fake.supervisor.instance
    child.restarts = 2  # before anybody looked: not this monitor's news
    await runner.tick()

    def told(row: dict[str, Any]) -> list[str]:
        return [i["message"] for i in row["issues"] if i["code"] == "restarted"]

    assert told(await runner.check("m")) == []
    child.restarts, child.started_at = 3, child.started_at + 60
    await runner.tick()  # a baseline of the new child
    (message,) = told(await runner.check("m"))
    assert "restarted 1 time(s)" in message
    assert told(await runner.check("m")) == [], "once"

    child.restarts, child.started_at = 0, child.started_at + 60  # loaded anew
    await runner.tick()
    assert told(await runner.check("m")) == []
    child.restarts, child.started_at = 1, child.started_at + 60
    await runner.tick()
    assert len(told(await runner.check("m"))) == 1


async def test_a_model_that_never_answers_slots_is_checked_all_the_same(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studioforge.core import manager as manager_mod
    from studioforge.core.monitor_runner import MonitorRunner

    usage = (30 * GIB, {0: 16 * GIB, 1: 14 * GIB})
    monkeypatch.setattr(manager_mod, "measure_child_vram", lambda probe, pid, devices: usage)
    fake = _fake_manager(tmp_path, free_gib=(0.4, 9.0))  # one card is full: there is news
    fake.supervisor.slot_rows = [[]]
    runner = MonitorRunner(fake)
    runner.enable("m", mon.MonitorSpec())
    state = runner.get("m")
    assert state is not None
    await runner.tick()
    assert not state.history, "not before it is due"
    state.next_check_at = 0.0
    await runner.tick()
    assert len(state.history) == 1 and state.last_issues
    assert state.next_check_at > 0.0
    await runner.tick()
    assert len(state.history) == 1, "and then one interval later"
