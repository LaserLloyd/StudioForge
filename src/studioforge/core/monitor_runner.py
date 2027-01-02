"""The I/O half of the live run monitor (D95): samples, state, fixes.

:mod:`studioforge.core.monitor` decides; this module gathers what it needs
(the child's ``/slots``, its VRAM per card, the plan) on the manager's sweep,
keeps per-model state, applies an enabled fix through the manager's own
forced-reload path, and writes every check to ``logs/monitor.jsonl``.

It rides the TTL sweeper (one more step, every ~15 s) and only does work for a
model whose next check is due, so an unmonitored server pays one dict lookup.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import statistics
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from studioforge.core import monitor as mon
from studioforge.logging import get_logger

if TYPE_CHECKING:
    from studioforge.core.manager import ModelManager

log = get_logger(__name__)

#: Healthy per-stream samples averaged into a run's own baseline speed.
BASELINE_SAMPLES = 3

#: Fewest tokens llama.cpp must have counted (finished requests) before its
#: lifetime average is trusted as the run's pre-monitor history (D97).
HISTORY_MIN_TOKENS = 2000

#: Finished runs (unloaded while monitored) kept for ``GET /api/monitor``.
FINISHED_KEEP = 20


@dataclass
class MonitorState:
    model_id: str
    spec: mon.MonitorSpec
    started_at: float
    next_check_at: float
    #: The previous ``/slots`` sample and when it was taken.
    slots: list[mon.SlotSample] = field(default_factory=list)
    slots_at: float = 0.0
    #: ``started_at`` of the child the samples belong to: a relaunch resets them.
    child_started_at: float | None = None
    restarts: int = 0
    strikes: int = 0
    baseline: list[float] = field(default_factory=list)
    #: The run's speed before the monitor attached (D97), from the child's
    #: lifetime ``/metrics``: ``{"per_stream_tps", "busy_slots", "tokens"}``.
    #: Read once, from the child that was serving when monitoring began; kept
    #: across a fix's reload (the new child's counters start at zero).
    pre_monitor: dict[str, Any] | None = None
    pre_monitor_read: bool = False
    checks: int = 0
    fixes: list[dict[str, Any]] = field(default_factory=list)
    exhausted: set[str] = field(default_factory=set)
    last_fix_at: float = 0.0
    last_report: dict[str, Any] | None = None
    last_issues: list[dict[str, Any]] = field(default_factory=list)
    last_check_at: float | None = None
    history: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=48))
    fixing: bool = False

    @property
    def baseline_tps(self) -> float | None:
        return round(statistics.median(self.baseline), 1) if self.baseline else None

    def summary(self) -> dict[str, Any]:
        """The short form for ``/api/status`` rows and ``/api/monitor`` lists."""
        report = self.last_report or {}
        throughput = report.get("throughput") or {}
        return {
            "model_id": self.model_id,
            "enabled": True,
            "interval_s": self.spec.interval_s,
            "fixes_enabled": list(self.spec.fixes),
            "checks": self.checks,
            "last_check_at": self.last_check_at,
            "next_check_at": self.next_check_at,
            "issues": [{"code": i["code"], "severity": i["severity"]} for i in self.last_issues],
            "aggregate_tps": throughput.get("aggregate_tps"),
            "per_stream_tps": throughput.get("per_stream_tps"),
            "baseline_tps": self.baseline_tps,
            "history_tps": (self.pre_monitor or {}).get("per_stream_tps"),
            "verdict": report.get("verdict"),
            "could_add_slots": report.get("could_add_slots"),
            "fixes_applied": len([f for f in self.fixes if f.get("result") == "ok"]),
            "fixing": self.fixing,
        }

    def view(self) -> dict[str, Any]:
        """Everything about one monitored run, for ``GET /api/models/{id}/monitor``."""
        return {
            **self.summary(),
            "spec": self.spec.model_dump(),
            "started_at": self.started_at,
            "strikes": self.strikes,
            "pre_monitor": self.pre_monitor,
            "issues": self.last_issues,
            "report": self.last_report,
            "fixes": list(self.fixes),
            "history": list(self.history),
        }


class MonitorRunner:
    """Per-model monitor state and the sweep step that drives it."""

    def __init__(self, manager: ModelManager) -> None:
        self.manager = manager
        self.states: dict[str, MonitorState] = {}
        self.finished: deque[dict[str, Any]] = deque(maxlen=FINISHED_KEEP)
        self._tasks: set[asyncio.Task[Any]] = set()

    # -- configuration ---------------------------------------------------------

    @property
    def config(self) -> Any:
        return self.manager.config.monitor

    def thresholds(self) -> mon.Thresholds:
        cfg = self.config
        return mon.Thresholds(
            headroom_fraction=float(self.manager.config.planner.headroom_fraction),
            min_free_bytes=int(cfg.min_free_mb) * 1024 * 1024,
            slow_fraction=float(cfg.slow_fraction),
            history_slow_fraction=float(cfg.history_slow_fraction),
            min_gen_tps=float(cfg.min_gen_tps),
            strikes_to_fix=int(cfg.strikes_to_fix),
            min_slots=int(cfg.min_slots),
            min_ctx_per_slot=int(cfg.min_ctx_per_slot),
        )

    def interval_for(self, state: MonitorState) -> int:
        return int(state.spec.interval_s or self.config.interval_s)

    # -- enabling --------------------------------------------------------------

    def enable(self, model_id: str, spec: mon.MonitorSpec) -> MonitorState:
        """Start (or re-spec) monitoring one loaded model. The first check is one
        interval away, except that a ``/slots`` baseline is taken on the next
        sweep so the first check already has a window to measure."""
        now = time.time()
        state = self.states.get(model_id)
        if state is None:
            state = MonitorState(
                model_id=model_id,
                spec=spec,
                started_at=now,
                next_check_at=now + (spec.interval_s or self.config.interval_s),
            )
            state.history = deque(maxlen=int(self.config.history))
            self.states[model_id] = state
        elif state.spec == spec:
            # Idempotent: a guard that re-PUTs the same spec every few minutes
            # must not push the next check back each time (it would never run).
            return state
        else:
            old_interval = self.interval_for(state)
            state.spec = spec
            if self.interval_for(state) != old_interval:
                state.next_check_at = min(state.next_check_at, now + self.interval_for(state))
        log.info(
            "monitor enabled",
            model_id=model_id,
            interval_s=self.interval_for(state),
            fixes=list(spec.fixes),
        )
        return state

    def disable(self, model_id: str) -> bool:
        state = self.states.pop(model_id, None)
        if state is None:
            return False
        self._finish(state, why="disabled")
        return True

    def get(self, model_id: str) -> MonitorState | None:
        return self.states.get(model_id)

    def issue_count(self) -> int:
        """Monitored runs whose last check raised a warning or worse (cheap)."""
        return sum(1 for s in self.states.values() if s.last_issues)

    # -- the sweep step --------------------------------------------------------

    async def tick(self) -> None:
        """One sweep: take ``/slots`` baselines, run every check that is due,
        and close the state of runs that are no longer loaded."""
        if not self.states:
            return
        if not self.config.enabled:
            return
        live = {i.model_id: i for i in self.manager.supervisor.list()}
        now = time.time()
        for model_id in list(self.states):
            state = self.states[model_id]
            instance = live.get(model_id)
            if instance is None:
                if not state.fixing:
                    self.states.pop(model_id, None)
                    self._finish(state, why="unloaded")
                continue
            if state.fixing:
                continue
            if instance.state == "ready" and (
                not state.slots or state.child_started_at != instance.started_at
            ):
                await self._take_baseline(state, instance, now)
                if state.slots or now < state.next_check_at:
                    continue
            if now >= state.next_check_at:
                try:
                    await self.check(model_id)
                except Exception as exc:  # noqa: BLE001 - a check must never kill the sweep
                    log.warning("monitor check failed", model_id=model_id, error=repr(exc))
                    state.next_check_at = now + self.interval_for(state)

    async def _take_baseline(self, state: MonitorState, instance: Any, now: float) -> None:
        payload = await self.manager.supervisor.slots(state.model_id)
        state.slots = mon.parse_slots(payload)
        state.slots_at = now
        if not state.pre_monitor_read:
            state.pre_monitor_read = True
            with contextlib.suppress(Exception):
                state.pre_monitor = await self._read_history(state.model_id)
        restarts = int(getattr(instance, "restarts", 0) or 0)
        if state.child_started_at is None or restarts < state.restarts:
            state.restarts = restarts  # first look, or a reload began a new count
        state.child_started_at = instance.started_at

    async def _read_history(self, model_id: str) -> dict[str, Any] | None:
        """The run's per-stream speed so far, from llama.cpp's lifetime counters.

        ``tokens_predicted_seconds_total`` sums every slot's decode time, so
        tokens over seconds is the average speed *one stream* saw; the busy-
        slots gauge is how many streams shared each decode on average. Only
        finished requests are counted, which is why a short history is ignored.
        """
        from studioforge.core import throughput

        text = await self.manager.supervisor.metrics(model_id)
        counters = throughput.parse_metrics(text)
        tokens = counters.get(throughput.METRIC_PREDICTED_TOKENS) or 0.0
        seconds = counters.get(throughput.METRIC_PREDICTED_SECONDS) or 0.0
        if tokens < HISTORY_MIN_TOKENS or seconds <= 0:
            return None
        busy = counters.get(throughput.METRIC_BUSY_SLOTS)
        return {
            "per_stream_tps": round(tokens / seconds, 1),
            "busy_slots": round(float(busy), 1) if busy else None,
            "tokens": int(tokens),
        }

    # -- one check ---------------------------------------------------------------

    async def check(self, model_id: str, *, allow_fix: bool = True) -> dict[str, Any]:
        """Run one check now and return its row (report, issues, any fix)."""
        state = self.states.get(model_id)
        if state is None:
            raise KeyError(model_id)
        manager = self.manager
        now = time.time()
        state.next_check_at = now + self.interval_for(state)
        instance = manager.supervisor.get(model_id)
        thresholds = self.thresholds()
        issues: list[dict[str, Any]] = []
        if instance is None or instance.state != "ready":
            issues.append(
                mon.issue(
                    "not_ready",
                    "warning",
                    f"the model is {getattr(instance, 'state', 'gone')}, not serving",
                )
            )
            return self._record(state, now, None, issues, None)
        restarts = int(getattr(instance, "restarts", 0) or 0)
        if restarts > state.restarts:
            issues.append(
                mon.issue(
                    "restarted",
                    "warning",
                    f"the child restarted {restarts - state.restarts} time(s) since the last "
                    f"check (last error: {instance.last_error or 'none recorded'})",
                )
            )
            state.restarts = restarts

        # Live speed: this window's /slots against the previous one.
        payload = await manager.supervisor.slots(model_id)
        current = mon.parse_slots(payload)
        rate = None
        if state.slots and state.child_started_at == instance.started_at and current:
            rate = mon.live_rate(state.slots, current, now - state.slots_at)
        if current:
            state.slots, state.slots_at = current, now
            state.child_started_at = instance.started_at

        report = await asyncio.to_thread(self._build_report, instance, rate)
        issues.extend(
            mon.evaluate(
                report,
                baseline_tps=state.baseline_tps,
                thresholds=thresholds,
                min_gen_tps=state.spec.min_gen_tps,
                history=state.pre_monitor,
            )
        )
        memory_trouble = any(i["severity"] == "critical" for i in issues)
        slow = any(i["code"] == "slow_generation" for i in issues)
        state.strikes = state.strikes + 1 if (slow or memory_trouble) else 0
        per_stream = (report.get("throughput") or {}).get("per_stream_tps")
        if (
            isinstance(per_stream, int | float)
            and not slow
            and not memory_trouble
            and len(state.baseline) < BASELINE_SAMPLES
        ):
            state.baseline.append(float(per_stream))

        fix = None
        if (
            allow_fix
            and state.spec.fixes
            and mon.overburdened(issues, strikes=state.strikes, thresholds=thresholds)
        ):
            fix = self._maybe_fix(state, instance, report, thresholds, now)
        return self._record(state, now, report, issues, fix)

    def _build_report(self, instance: Any, rate: dict[str, Any] | None) -> dict[str, Any]:
        """Measure VRAM and assemble the report (runs in a thread: PDH is sync)."""
        from studioforge.core import throughput
        from studioforge.core.manager import measure_child_vram
        from studioforge.core.planner import attention_kind, kv_alloc_bytes, kv_read_bytes_per_slot

        manager = self.manager
        plan = instance.plan
        record = manager.registry.get(instance.model_id)
        meta = getattr(record, "meta", None)
        probe = manager.planner.probe
        gpus = list(probe.list_gpus())
        measured_total, per_gpu = (0, None)
        if instance.pid and plan is not None:
            with contextlib.suppress(Exception):
                measured_total, per_gpu = measure_child_vram(probe, int(instance.pid), plan.devices)
        slot_kv = 0
        est = None
        if meta is not None and plan is not None:
            ctx_per_slot = int(plan.ctx_per_slot or plan.ctx_size or 0)
            with contextlib.suppress(Exception):
                slot_kv = int(
                    kv_alloc_bytes(
                        meta,
                        ctx_total=max(1, ctx_per_slot),
                        kv_k=plan.kv_cache_type,
                        kv_v=plan.kv_cache_type_v,
                        parallel=1,
                    )
                )
            with contextlib.suppress(Exception):
                predicted = throughput.estimate(
                    meta,
                    plan.estimate.weights_bytes,
                    plan.per_gpu_bytes or {},
                    kv_read_bytes_per_slot=kv_read_bytes_per_slot(
                        meta,
                        kv_k=plan.kv_cache_type,
                        kv_v=plan.kv_cache_type_v,
                        ctx_fill=min(int(plan.ctx_size), throughput.REFERENCE_FILL_TOKENS),
                    ),
                    parallel=plan.parallel,
                    gpus={g.index: g for g in gpus},
                )
                est = predicted.get("gen_tps")
        attention = None
        if meta is not None:
            with contextlib.suppress(Exception):
                attention = attention_kind(meta)
        return mon.build_report(
            model_id=instance.model_id,
            arch=getattr(meta, "architecture", None),
            attention=attention,
            plan=plan,
            measured_total=int(measured_total or 0),
            measured_per_gpu=per_gpu,
            gpus=gpus,
            slot_kv_bytes=slot_kv,
            rate=rate,
            est_gen_tps=est,
            thresholds=self.thresholds(),
        )

    # -- fixes -------------------------------------------------------------------

    def _extra_devices(self, model_id: str, devices: list[int]) -> list[int]:
        """Cards ``add_devices`` may spread onto: the rest of the model's lease, or
        (unleased) cards no lease, exclusion or other loaded model claims."""
        manager = self.manager
        lease = manager.leases.for_model(model_id)
        if lease is not None:
            return sorted(set(lease.devices) - set(devices))
        claimed: set[int] = {int(d) for d in manager.config.planner.excluded_devices}
        for other in manager.leases.all():
            claimed |= {int(d) for d in other.devices}
        for inst in manager.supervisor.list():
            if inst.model_id != model_id and inst.plan is not None:
                claimed |= {int(d) for d in inst.plan.devices}
        known = {int(g.index) for g in manager.planner.probe.list_gpus()}
        return sorted(known - claimed - set(devices))

    def _maybe_fix(
        self,
        state: MonitorState,
        instance: Any,
        report: dict[str, Any],
        thresholds: mon.Thresholds,
        now: float,
    ) -> dict[str, Any] | None:
        applied = len([f for f in state.fixes if f.get("result") == "ok"])
        if applied >= int(self.config.max_fixes):
            return {"skipped": "max_fixes reached", "max_fixes": int(self.config.max_fixes)}
        if state.last_fix_at and now - state.last_fix_at < int(self.config.fix_cooldown_s):
            return {"skipped": "cooldown", "until": state.last_fix_at + self.config.fix_cooldown_s}
        # A restart is worth one try per run: if the run is slow again after
        # it, the shape is the problem and the next enabled fix gets its turn.
        restarted = any(
            f.get("action") == "restart" and f.get("result") == "ok" for f in state.fixes
        )
        proposal = mon.propose_fix(
            state.spec,
            report,
            exhausted=state.exhausted | ({"restart"} if restarted else set()),
            extra_devices=self._extra_devices(state.model_id, list(report.get("devices") or [])),
            thresholds=thresholds,
        )
        if proposal is None:
            return {"skipped": "no enabled fix can help (floors reached or no spare cards)"}
        state.fixing = True
        state.last_fix_at = now
        row = {**proposal.to_dict(), "at": now, "result": "running"}
        state.fixes.append(row)
        task = asyncio.get_running_loop().create_task(
            self._apply(state, instance, proposal, row),
            name=f"studioforge-monitor-fix-{state.model_id}",
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return row

    async def _apply(
        self, state: MonitorState, instance: Any, proposal: mon.FixProposal, row: dict[str, Any]
    ) -> None:
        from studioforge.core.manager import reload_settings

        manager = self.manager
        plan = instance.plan
        settings = reload_settings(plan)
        settings["parallel"] = proposal.parallel
        settings["ctx_size"] = proposal.ctx_per_slot
        log.warning(
            "monitor applying fix",
            model_id=state.model_id,
            action=proposal.action,
            reason=proposal.reason,
        )
        try:
            await manager.load(
                state.model_id,
                **settings,
                devices=proposal.devices,
                force=True,
                # The fix exists to restart this run: its own in-flight
                # requests are what it interrupts. Nothing else is evicted.
                evict_busy=True,
                allow_evict=False,
                require_resident=True,
                source="monitor",
                hold_traffic=False,
                enforce_parallel_cap=False,
                # No lease_id: a leased model is already named in its lease, so
                # the planner may use the lease's cards (add_devices only offers
                # those), and re-binding would ask the lease code for a copy.
            )
        except Exception as exc:  # noqa: BLE001 - a failed fix is recorded, not raised
            row["result"] = "failed"
            row["error"] = str(exc) or type(exc).__name__
            state.exhausted.add(proposal.action)
            log.warning(
                "monitor fix failed",
                model_id=state.model_id,
                action=proposal.action,
                error=row["error"],
            )
        else:
            row["result"] = "ok"
            # A new child: its speed is a new baseline, and its slots a new sample.
            state.baseline.clear()
            state.strikes = 0
            state.slots = []
            state.child_started_at = None
            log.warning(
                "monitor fix applied", model_id=state.model_id, action=proposal.action, to=row["to"]
            )
        finally:
            row["done_at"] = time.time()
            state.fixing = False
            self._write({"event": "fix", "model_id": state.model_id, **row})

    # -- recording ---------------------------------------------------------------

    def _record(
        self,
        state: MonitorState,
        now: float,
        report: dict[str, Any] | None,
        issues: list[dict[str, Any]],
        fix: dict[str, Any] | None,
    ) -> dict[str, Any]:
        state.checks += 1
        state.last_check_at = now
        state.last_issues = issues
        if report is not None:
            state.last_report = report
        row = {
            "at": now,
            "model_id": state.model_id,
            "issues": issues,
            "report": report,
            **({"fix": fix} if fix else {}),
        }
        state.history.append(row)
        self._write({"event": "check", **row})
        if issues:
            log.warning(
                "monitor issues",
                model_id=state.model_id,
                issues=[i["code"] for i in issues],
                first=issues[0]["message"],
            )
        return row

    def _finish(self, state: MonitorState, *, why: str) -> None:
        summary = {
            **state.summary(),
            "ended_at": time.time(),
            "why": why,
            "report": state.last_report,
            "fixes": list(state.fixes),
        }
        self.finished.appendleft(summary)
        self._write({"event": "finished", **summary})

    def _write(self, row: dict[str, Any]) -> None:
        if not self.config.report_file:
            return
        try:
            path = self.manager.config.logs_dir / "monitor.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, default=str) + "\n")
        except OSError as exc:
            log.debug("monitor report write failed", error=str(exc))

    async def stop(self) -> None:
        for task in list(self._tasks):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
