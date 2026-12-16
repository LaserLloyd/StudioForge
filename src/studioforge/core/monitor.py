"""Live run monitor: an opt-in check on a loaded model every few minutes (D95).

A load that fits at plan time can still go bad while it serves. The case that
started this: on 2026-12-16 an Inkling-2-Mini-26B ran three slots on the 5090
pair at ~14 tok/s a stream with GPU0 98% full and GPU1 holding 4 GiB, because
llama.cpp put every layer on the first card -- nothing failed, nothing
warned, and the benchmark it served measured the wrong thing for hours. D92's
post-load check only looks once, at load time.

The monitor is **off unless a load asks for it** (``monitor`` on the load, or
``PUT /api/models/{id}/monitor`` on a model already loaded). Each check:

* reads the child's ``/slots`` twice across the interval and turns each slot's
  ``n_decoded`` into a live rate: the **aggregate** tokens/second over every
  stream (wall clock) and the per-stream rate. ``/metrics`` cannot do this --
  llama.cpp adds to ``tokens_predicted_total`` only when a request *finishes*,
  so a long generation reads as zero for its whole length;
* measures the child's VRAM per card (PDH/NVML, :func:`measure_child_vram`)
  against the plan and each card's free memory;
* builds a **usage report**: planned vs measured, a verdict on the planner for
  this architecture, and how many more slots (or how much more context) the
  free memory would hold;
* raises **issues** (a card inside its headroom, a run that went over its plan,
  a split that landed nowhere near the plan, generation that collapsed, a
  restart) and, only for the fixes the load enabled, proposes one: drop slots,
  drop context, or spread onto more cards.

Everything in this module is pure (no I/O): the manager feeds it samples and
applies what it returns, so every rule here is unit-testable.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

FixAction = Literal["restart", "drop_slots", "drop_context", "add_devices"]

#: The order fixes are tried in when more than one is enabled. ``restart`` is
#: only ever offered for slow generation with memory to spare (D97) and only
#: once per run, so it sits first without displacing the others: for memory
#: pressure dropping slots comes first -- it frees KV without touching what
#: each request can see, and it is the fix the operator asked for by default.
FIX_ORDER: tuple[FixAction, ...] = ("restart", "drop_slots", "drop_context", "add_devices")

Severity = Literal["info", "warning", "critical"]

GIB = 1024**3


class MonitorSpec(BaseModel):
    """What one load asked the monitor to do. Every fix is off unless named.

    ``fixes`` lists the corrective actions the monitor may take **on its own**
    when the run is over-burdened (a card out of memory headroom, or
    generation collapsed for ``strikes_to_fix`` checks in a row):

    * ``restart`` -- reload at the same shape (D97). Offered only when
      generation collapsed while every card has memory to spare -- an engine
      that fell off its fast path (on 2026-12-17 llama.cpp stopped reusing its
      compute graph mid-run and every stream dropped from 15 to 6 tok/s with
      both cards 80% idle) -- and only once per run;
    * ``drop_slots`` -- reload with fewer slots (same context per slot);
    * ``drop_context`` -- reload with less context per slot (same slots);
    * ``add_devices`` -- reload spread over more cards (free ones, inside the
      lease when the model is leased).

    A fix reloads the model: requests in flight on it are cut. That is the
    trade the flag buys -- a run paging at 3 tok/s is worth less than one
    restarted at full speed -- and why each fix is opt-in.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    #: Seconds between checks; ``None`` keeps ``monitor.interval_s``.
    interval_s: int | None = Field(default=None, ge=30, le=86400)
    fixes: list[FixAction] = Field(default_factory=list)
    #: Per-stream generation floor in tok/s; ``None`` keeps ``monitor.min_gen_tps``.
    min_gen_tps: float | None = Field(default=None, ge=0.0)
    #: Lower bounds the fixes never go under; ``None`` keeps the config's.
    min_slots: int | None = Field(default=None, ge=1)
    min_ctx_per_slot: int | None = Field(default=None, ge=512)


def parse_spec(value: Any) -> MonitorSpec | None:
    """A load's ``monitor`` argument -> a spec, or ``None`` for "not monitored".

    ``true`` is the default spec (report only, no fixes); ``false``/``null``
    nothing; an object is validated as :class:`MonitorSpec`; a list of fix names
    is shorthand for ``{"fixes": [...]}``. A spec whose ``enabled`` is false is
    "not monitored" too.
    """
    if value is None or value is False:
        return None
    if value is True:
        return MonitorSpec()
    if isinstance(value, MonitorSpec):
        spec = value
    elif isinstance(value, list | tuple):
        spec = MonitorSpec(fixes=list(value))
    elif isinstance(value, Mapping):
        spec = MonitorSpec.model_validate(dict(value))
    else:
        raise ValueError("monitor must be true, false, a list of fixes, or an object")
    if not spec.enabled:
        return None
    # Keep the canonical order and drop repeats, whatever order was given.
    spec.fixes = [f for f in FIX_ORDER if f in set(spec.fixes)]
    return spec


# ---------------------------------------------------------------------------
# Live throughput from /slots
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SlotSample:
    id: int
    task: int | None
    processing: bool
    n_decoded: int
    n_ctx: int


def parse_slots(payload: Any) -> list[SlotSample]:
    """llama-server's ``GET /slots`` -> one :class:`SlotSample` per slot.

    Tolerant by design: a field that moved or vanished in some build reads as
    zero rather than failing the check. ``next_token`` is an object in older
    builds and a one-element list in newer ones; both are read.
    """
    out: list[SlotSample] = []
    if not isinstance(payload, list):
        return out
    for row in payload:
        if not isinstance(row, Mapping):
            continue
        token = row.get("next_token")
        if isinstance(token, list):
            token = token[0] if token else {}
        decoded = token.get("n_decoded", 0) if isinstance(token, Mapping) else 0
        try:
            out.append(
                SlotSample(
                    id=int(row.get("id", len(out))),
                    task=int(row["id_task"]) if row.get("id_task") is not None else None,
                    processing=bool(row.get("is_processing", False)),
                    n_decoded=max(0, int(decoded or 0)),
                    n_ctx=max(0, int(row.get("n_ctx", 0) or 0)),
                )
            )
        except (TypeError, ValueError):
            continue
    return out


def live_rate(
    previous: Sequence[SlotSample], current: Sequence[SlotSample], elapsed_s: float
) -> dict[str, Any] | None:
    """Generation speed between two ``/slots`` samples, or ``None`` if idle.

    * ``aggregate_tps`` -- every token any slot decoded in the window, divided
      by the wall-clock window: the run's total throughput, all streams.
    * ``per_stream_tps`` -- the median over slots that generated the whole
      window on one task: what one request sees.

    A slot whose task changed inside the window counts the new task's tokens
    (all decoded inside the window) and loses the old task's tail -- a slight
    undercount, never an overcount. ``None`` when nothing was decoded.
    """
    if elapsed_s <= 0 or not current:
        return None
    before = {s.id: s for s in previous}
    total = 0
    streams: list[float] = []
    busy = 0
    for slot in current:
        if slot.processing:
            busy += 1
        old = before.get(slot.id)
        if old is None:
            continue
        if old.task == slot.task:
            delta = slot.n_decoded - old.n_decoded
            if delta > 0:
                total += delta
                if old.processing and slot.processing:
                    streams.append(delta / elapsed_s)
        elif slot.n_decoded > 0:
            total += slot.n_decoded
    if total <= 0:
        return None
    return {
        "aggregate_tps": round(total / elapsed_s, 1),
        "per_stream_tps": round(statistics.median(streams), 1) if streams else None,
        "streams_measured": len(streams),
        "busy_slots": busy,
        "slots": len(current),
        "tokens": total,
        "window_s": round(elapsed_s, 1),
    }


# ---------------------------------------------------------------------------
# Usage report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Thresholds:
    """The config knobs the pure functions need, in one place."""

    headroom_fraction: float = 0.10
    min_free_bytes: int = 768 * 1024 * 1024
    ok_band_pct: float = 10.0
    over_reserve_pct: float = 20.0
    split_mismatch_pct: float = 35.0
    split_mismatch_min_bytes: int = 2 * GIB
    slow_fraction: float = 0.4
    history_slow_fraction: float = 0.5
    min_gen_tps: float = 5.0
    strikes_to_fix: int = 2
    min_slots: int = 1
    min_ctx_per_slot: int = 8192


def _pct(measured: int, planned: int) -> float | None:
    if planned <= 0 or measured <= 0:
        return None
    return round((measured - planned) / planned * 100.0, 1)


def build_report(
    *,
    model_id: str,
    arch: str | None,
    attention: str | None,
    plan: Any,
    measured_total: int,
    measured_per_gpu: Mapping[int, int] | None,
    gpus: Sequence[Any],
    slot_kv_bytes: int,
    rate: Mapping[str, Any] | None,
    est_gen_tps: float | None,
    thresholds: Thresholds,
) -> dict[str, Any]:
    """Planned vs actual, spare capacity and live speed for one check.

    ``slot_kv_bytes`` is what one more slot at this context costs (the
    planner's figure, scaled up by the measured/planned ratio when the plan
    under-estimated). The verdict compares the measured footprint with what the
    plan reserved: within ``ok_band_pct`` is "ok", above it the planner
    under-estimates this architecture (the OOM/paging direction), more than
    ``over_reserve_pct`` below it the planner leaves memory on the table.
    """
    planned_total = int(getattr(getattr(plan, "estimate", None), "total_bytes", 0) or 0)
    planned_per_gpu = {
        int(d): int(b) for d, b in (getattr(plan, "per_gpu_bytes", {}) or {}).items()
    }
    devices = [int(d) for d in (getattr(plan, "devices", []) or [])]
    parallel = max(1, int(getattr(plan, "parallel", 1) or 1))
    ctx_per_slot = int(getattr(plan, "ctx_per_slot", 0) or 0) or int(
        getattr(plan, "ctx_size", 0) or 0
    )
    by_index = {int(g.index): g for g in gpus}

    delta = _pct(measured_total, planned_total)
    if delta is None:
        verdict, message = "unknown", "no VRAM measurement for this child"
    elif delta > thresholds.ok_band_pct:
        verdict = "planner_under"
        message = (
            f"planner estimated {planned_total / GIB:.1f} GiB, actual {measured_total / GIB:.1f} "
            f"GiB (+{delta:.0f}%): the planner under-estimates {arch or 'this architecture'} "
            "-- it needs planner work (risk of OOM or paging on a tighter fit)"
        )
    elif delta < -thresholds.over_reserve_pct:
        verdict = "planner_over"
        message = (
            f"planner estimated {planned_total / GIB:.1f} GiB, actual {measured_total / GIB:.1f} "
            f"GiB ({delta:.0f}%): the planner over-reserves for {arch or 'this architecture'} "
            "-- memory is left on the table"
        )
    else:
        verdict = "ok"
        message = (
            f"planner estimated {planned_total / GIB:.1f} GiB, actual {measured_total / GIB:.1f} "
            f"GiB ({delta:+.0f}%): acceptable"
        )

    measured_map = {int(d): int(b) for d, b in (measured_per_gpu or {}).items()}
    cards: list[dict[str, Any]] = []
    for dev in devices:
        gpu = by_index.get(dev)
        total = int(getattr(gpu, "total_bytes", 0) or 0)
        free = int(getattr(gpu, "free_bytes", 0) or 0)
        headroom = int(total * thresholds.headroom_fraction)
        cards.append(
            {
                "device": dev,
                "name": getattr(gpu, "name", None),
                "planned_bytes": planned_per_gpu.get(dev),
                "measured_bytes": measured_map.get(dev),
                "delta_pct": _pct(measured_map.get(dev, 0), planned_per_gpu.get(dev, 0)),
                "free_bytes": free if gpu is not None else None,
                "total_bytes": total if gpu is not None else None,
                "headroom_bytes": headroom,
                "spare_bytes": max(0, free - headroom) if gpu is not None else None,
            }
        )

    # How much more the free memory would hold. A layer split spreads KV over
    # the cards in proportion to where the model landed, so each card's share
    # of one more slot is its share of the measured footprint; the tightest
    # card bounds the answer.
    shares: dict[int, float] = {}
    if measured_map and sum(measured_map.values()) > 0:
        measured_sum = sum(measured_map.get(d, 0) for d in devices) or 1
        shares = {d: measured_map.get(d, 0) / measured_sum for d in devices}
    elif devices:
        shares = {d: 1.0 / len(devices) for d in devices}
    scale = 1.0
    if delta is not None and delta > 0:
        scale = 1.0 + delta / 100.0
    slot_cost = int(max(0, slot_kv_bytes) * scale)
    could_add = None
    raise_ctx_to = None
    if slot_cost > 0 and cards and all(c["spare_bytes"] is not None for c in cards):
        fits = []
        for card in cards:
            share = shares.get(card["device"], 0.0)
            if share <= 0:
                continue
            fits.append(int(card["spare_bytes"] // max(1, slot_cost * share)))
        if fits:
            could_add = max(0, min(fits))
        if ctx_per_slot > 0:
            per_token = slot_cost / ctx_per_slot
            tokens = []
            for card in cards:
                share = shares.get(card["device"], 0.0)
                if share <= 0 or per_token <= 0:
                    continue
                tokens.append(card["spare_bytes"] / (per_token * share * parallel))
            if tokens:
                extra = int(min(tokens)) // 1024 * 1024
                raise_ctx_to = ctx_per_slot + extra if extra > 0 else None

    capacity_note = None
    if could_add:
        capacity_note = (
            f"free VRAM would hold about {could_add} more slot(s) at {ctx_per_slot} context "
            f"(or ~{raise_ctx_to} context per slot at {parallel} slots)"
            if raise_ctx_to
            else f"free VRAM would hold about {could_add} more slot(s) at {ctx_per_slot} context"
        )

    throughput: dict[str, Any] = dict(rate or {})
    throughput["est_single_stream_tps"] = est_gen_tps
    if rate and est_gen_tps and rate.get("per_stream_tps"):
        throughput["per_stream_vs_estimate"] = round(rate["per_stream_tps"] / est_gen_tps, 2)

    return {
        "model_id": model_id,
        "arch": arch,
        "attention": attention,
        "parallel": parallel,
        "ctx_per_slot": ctx_per_slot,
        "devices": devices,
        "kv_cache_type": getattr(plan, "kv_cache_type", None),
        "planned_bytes": planned_total,
        "measured_bytes": measured_total or None,
        "delta_pct": delta,
        "verdict": verdict,
        "verdict_message": message,
        "per_gpu": cards,
        "slot_cost_bytes": slot_cost or None,
        "could_add_slots": could_add,
        "could_raise_ctx_per_slot_to": raise_ctx_to,
        "capacity_note": capacity_note,
        "throughput": throughput,
    }


# ---------------------------------------------------------------------------
# Issues
# ---------------------------------------------------------------------------


def issue(code: str, severity: Severity, message: str, **data: Any) -> dict[str, Any]:
    return {
        "code": code,
        "severity": severity,
        "message": message,
        **({"data": data} if data else {}),
    }


def evaluate(
    report: Mapping[str, Any],
    *,
    baseline_tps: float | None,
    thresholds: Thresholds,
    min_gen_tps: float | None = None,
    history: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """The problems one report shows, worst first.

    * ``card_full`` (critical): a card of the placement has less free memory
      than ``min_free_bytes`` -- on Windows that is where WDDM starts paging
      the child and decode drops by an order of magnitude without an error.
    * ``vram_overrun`` (critical): the run measured over its plan by more than
      the ok band AND a card is inside its headroom -- D92's rule, re-checked
      while the model serves.
    * ``split_mismatch`` (warning): a card holds far more or less than the
      plan put there (the lopsided-split case).
    * ``slow_generation`` (warning): per-stream speed below the floor, below
      ``slow_fraction`` of this run's own healthy baseline, or below
      ``history_slow_fraction`` of ``history`` -- the per-stream speed the run
      had before the monitor attached -- while no more streams are busy than
      it averaged then (D97). The baseline alone cannot see a run that
      degraded before or as the monitor started: its first checks *are* the
      slow speed. ``memory_ok`` in the issue's data says every card had memory
      to spare, i.e. the slowness is not paging.
    """
    out: list[dict[str, Any]] = []
    cards = list(report.get("per_gpu") or [])
    for card in cards:
        free = card.get("free_bytes")
        if free is not None and free < thresholds.min_free_bytes:
            out.append(
                issue(
                    "card_full",
                    "critical",
                    f"CUDA{card['device']} has {free / GIB:.2f} GiB free: the card is full and "
                    "the run is likely paging (slow decode, no error)",
                    device=card["device"],
                    free_bytes=free,
                )
            )
    delta = report.get("delta_pct")
    if delta is not None and delta > thresholds.ok_band_pct:
        tight = [
            c
            for c in cards
            if c.get("free_bytes") is not None and c["free_bytes"] < c.get("headroom_bytes", 0)
        ]
        if tight:
            out.append(
                issue(
                    "vram_overrun",
                    "critical",
                    f"measured {delta:+.0f}% over the plan and "
                    + ", ".join(f"CUDA{c['device']}" for c in tight)
                    + " is inside its headroom",
                    devices=[c["device"] for c in tight],
                )
            )
    for card in cards:
        planned = card.get("planned_bytes") or 0
        measured = card.get("measured_bytes")
        if measured is None or planned <= 0:
            continue
        gap = measured - planned
        if (
            abs(gap) >= thresholds.split_mismatch_min_bytes
            and abs(gap) / planned * 100.0 >= thresholds.split_mismatch_pct
        ):
            out.append(
                issue(
                    "split_mismatch",
                    "warning",
                    f"CUDA{card['device']} holds {measured / GIB:.1f} GiB where the plan put "
                    f"{planned / GIB:.1f} GiB: the split did not land as planned",
                    device=card["device"],
                    planned_bytes=planned,
                    measured_bytes=measured,
                )
            )
    throughput = report.get("throughput") or {}
    per_stream = throughput.get("per_stream_tps")
    floor = thresholds.min_gen_tps if min_gen_tps is None else float(min_gen_tps)
    if isinstance(per_stream, int | float):
        if floor > 0 and per_stream < floor:
            out.append(
                issue(
                    "slow_generation",
                    "warning",
                    f"{per_stream:.1f} tok/s per stream is below the {floor:g} tok/s floor",
                    per_stream_tps=per_stream,
                    floor=floor,
                )
            )
        elif baseline_tps and per_stream < baseline_tps * thresholds.slow_fraction:
            out.append(
                issue(
                    "slow_generation",
                    "warning",
                    f"{per_stream:.1f} tok/s per stream is under "
                    f"{thresholds.slow_fraction:.0%} of this run's own {baseline_tps:.1f}",
                    per_stream_tps=per_stream,
                    baseline_tps=baseline_tps,
                )
            )
        elif slower_than_history(throughput, history, thresholds.history_slow_fraction):
            assert history is not None
            hist_tps = float(history["per_stream_tps"])
            hist_busy = history.get("busy_slots")
            busy = throughput.get("busy_slots")
            out.append(
                issue(
                    "slow_generation",
                    "warning",
                    f"{per_stream:.1f} tok/s per stream with {busy} stream(s) busy is under "
                    f"{thresholds.history_slow_fraction:.0%} of the {hist_tps:.1f} this run "
                    f"averaged before the monitor attached"
                    + (f" at {float(hist_busy):.1f} busy" if hist_busy else ""),
                    per_stream_tps=per_stream,
                    history_tps=hist_tps,
                    history_busy_slots=hist_busy,
                )
            )
    memory_ok = not any(i["severity"] == "critical" for i in out) and all(
        c.get("free_bytes") is not None and c["free_bytes"] >= c.get("headroom_bytes", 0)
        for c in cards
    )
    for found in out:
        if found["code"] == "slow_generation":
            found.setdefault("data", {})["memory_ok"] = bool(cards) and memory_ok
    rank = {"critical": 0, "warning": 1, "info": 2}
    out.sort(key=lambda i: rank.get(i["severity"], 3))
    return out


def slower_than_history(
    throughput: Mapping[str, Any], history: Mapping[str, Any] | None, fraction: float
) -> bool:
    """Whether this window's per-stream speed fell under ``fraction`` of the
    run's pre-monitor history while no more streams were busy than then.

    Per-stream decode speed does not drop when fewer streams share the cards,
    so "slower *and* less busy than its own past" is the engine, not the load.
    A window busier than the history's average is not judged (more streams
    legitimately share the bandwidth).
    """
    if not history:
        return False
    per_stream = throughput.get("per_stream_tps")
    hist_tps = history.get("per_stream_tps")
    if not isinstance(per_stream, int | float) or not isinstance(hist_tps, int | float):
        return False
    if hist_tps <= 0:
        return False
    busy = throughput.get("busy_slots")
    hist_busy = history.get("busy_slots")
    # Half a slot of slack: the history's busy count is an average.
    if (
        isinstance(busy, int | float)
        and isinstance(hist_busy, int | float)
        and busy > hist_busy + 0.5
    ):
        return False
    return per_stream < hist_tps * fraction


def overburdened(
    issues: Sequence[Mapping[str, Any]], *, strikes: int, thresholds: Thresholds
) -> bool:
    """Whether a fix is warranted: any critical memory issue at once, or slow
    generation for ``strikes_to_fix`` checks in a row."""
    if any(i.get("severity") == "critical" for i in issues):
        return True
    slow = any(i.get("code") == "slow_generation" for i in issues)
    return slow and strikes >= max(1, thresholds.strikes_to_fix)


# ---------------------------------------------------------------------------
# Fixes
# ---------------------------------------------------------------------------


@dataclass
class FixProposal:
    action: FixAction
    parallel: int
    ctx_per_slot: int
    devices: list[int]
    reason: str
    before: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "reason": self.reason,
            "from": self.before,
            "to": {
                "parallel": self.parallel,
                "ctx_per_slot": self.ctx_per_slot,
                "devices": self.devices,
            },
        }


def _deficit_bytes(report: Mapping[str, Any]) -> int:
    """Bytes the placement must shed for every card to sit at its headroom,
    expressed as a whole-run figure (a card's gap over its share)."""
    cards = list(report.get("per_gpu") or [])
    measured = {c["device"]: c.get("measured_bytes") or 0 for c in cards}
    total = sum(measured.values())
    worst = 0
    for card in cards:
        free = card.get("free_bytes")
        if free is None:
            continue
        gap = int(card.get("headroom_bytes", 0)) - int(free)
        if gap <= 0:
            continue
        share = measured.get(card["device"], 0) / total if total > 0 else 1.0 / max(1, len(cards))
        worst = max(worst, int(gap / max(share, 0.05)))
    return worst


def propose_fix(
    spec: MonitorSpec,
    report: Mapping[str, Any],
    *,
    exhausted: set[str],
    extra_devices: Sequence[int],
    thresholds: Thresholds,
) -> FixProposal | None:
    """The first enabled fix that can still help, sized from the report.

    Memory pressure is sized: enough slots (or context) to bring every card
    back to its headroom. Slow generation without a memory deficit is first
    a ``restart`` at the same shape (when enabled -- nothing about the shape
    is wrong), then sheds a quarter of the slots or context. ``exhausted``
    names fixes that already failed (or, for ``restart``, already ran) on this
    run, so the next one gets its turn instead of retrying.
    """
    parallel = max(1, int(report.get("parallel") or 1))
    ctx = int(report.get("ctx_per_slot") or 0)
    devices = [int(d) for d in report.get("devices") or []]
    min_slots = spec.min_slots or thresholds.min_slots
    min_ctx = spec.min_ctx_per_slot or thresholds.min_ctx_per_slot
    deficit = _deficit_bytes(report)
    slot_cost = int(report.get("slot_cost_bytes") or 0)
    before = {"parallel": parallel, "ctx_per_slot": ctx, "devices": devices}
    why = (
        f"{deficit / GIB:.1f} GiB over the cards' headroom"
        if deficit > 0
        else "generation collapsed"
    )
    for action in spec.fixes:
        if action in exhausted:
            continue
        if action == "restart" and deficit <= 0:
            return FixProposal(
                action,
                parallel,
                ctx,
                devices,
                "generation collapsed with memory to spare: restart at the same shape",
                before,
            )
        if action == "drop_slots" and parallel > min_slots:
            if deficit > 0 and slot_cost > 0:
                drop = max(1, math.ceil(deficit / slot_cost))
            else:
                drop = max(1, parallel // 4)
            target = max(min_slots, parallel - drop)
            if target < parallel:
                return FixProposal(
                    action, target, ctx, devices, f"{why}: {parallel} -> {target} slots", before
                )
        if action == "drop_context" and ctx > min_ctx:
            if deficit > 0 and slot_cost > 0 and ctx > 0:
                per_token = slot_cost / ctx
                shed = math.ceil(deficit / max(1.0, per_token * parallel))
            else:
                shed = ctx // 4
            target = max(min_ctx, (ctx - max(1024, shed)) // 1024 * 1024)
            if target < ctx:
                return FixProposal(
                    action,
                    parallel,
                    target,
                    devices,
                    f"{why}: context {ctx} -> {target} per slot",
                    before,
                )
        if action == "add_devices":
            more = [int(d) for d in extra_devices if int(d) not in devices]
            if more:
                return FixProposal(
                    action,
                    parallel,
                    ctx,
                    sorted(devices + more),
                    f"{why}: spread over CUDA{sorted(devices + more)}",
                    before,
                )
    return None
