"""Model lifecycle orchestration: JIT loading, TTL unloading, eviction.

This is the glue between the registry (what models exist), the planner (where
a model can go) and the supervisor (running llama-server children). It owns the
rule that makes OpenClaw work unchanged: naming an unloaded model in a request
loads it, and every request that arrives *during* that load waits for the same
load rather than starting a second one or erroring.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import math
import re
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from studioforge.config import Config, KvCacheType
from studioforge.core import gguf
from studioforge.core.arch_support import (
    ArchVerdict,
    StartupRejection,
    StartupRejectionMemo,
    file_signature,
    redact_paths,
    startup_rejection,
)
from studioforge.core.attribution import attributed_source
from studioforge.core.broker_gate import BrokerGate
from studioforge.core.chat_template import MAX_TEMPLATE_BYTES, oversized_embedded_template
from studioforge.core.engine_library import EngineChoice, EngineLibrary
from studioforge.core.gpu import vram_processes
from studioforge.core.harmony import effective_reasoning_format, record_uses_harmony
from studioforge.core.instances import (
    Caller,
    InstanceRequest,
    claims,
    ephemeral_record,
    instance_held,
    instance_ids_for,
    instance_not_found,
    instance_released,
    instance_row,
    labelled_others,
    loaded_shape,
    numbered_id,
    other_clients,
    parse_instance_requests,
    parse_numbered_id,
)
from studioforge.core.leases import (
    DEFAULT_IDLE_TTL_S,
    LEASE_OPEN_ENDED_RETRY_S,
    OWN_HOLDER_FAMILIES,
    VERDICT_AVOIDED,
    VERDICT_BETTER_TIER,
    VERDICT_BUSY,
    VERDICT_CANDIDATE,
    VERDICT_LEASED,
    VERDICT_PINNED,
    VERDICT_TOO_LITTLE_FREE,
    AutoPlacement,
    LeaseBook,
    card_class_key,
    check_amount,
    choose_auto_devices,
    holder_family,
    lease_store_for,
    lease_view,
    send_vacate_request,
    vacate_reaskable,
    vacate_request_body,
    vacate_url_target,
    vacate_url_targets_self,
    validate_vacate_url,
)
from studioforge.core.load_failure import exit_code_words, is_crash_exit, mark_retried
from studioforge.core.monitor import MonitorSpec
from studioforge.core.monitor import parse_spec as parse_monitor_spec
from studioforge.core.monitor_runner import MonitorRunner
from studioforge.core.planner import (
    BUSY_RETRY_AFTER_S,
    OBSERVATION_NOTE_PER_PID_DEVICE,
    Planner,
    post_load_headroom_shortfall,
    resident_weight_bytes,
)
from studioforge.core.priority import (
    PRIORITY_BACKGROUND,
    PRIORITY_CHAT,
    PriorityLock,
    normalise_priority,
)
from studioforge.core.registry import Registry
from studioforge.core.supervisor import Supervisor
from studioforge.db import Database
from studioforge.errors import (
    BadRequestError,
    InsufficientMemoryError,
    InsufficientVramError,
    LeaseConflictError,
    LeaseNotFoundError,
    ModelBusyError,
    ModelLoadError,
    ModelNotFoundError,
    ModelUnloadError,
    StudioForgeError,
    UnsupportedArchitectureError,
)
from studioforge.logging import first_time, get_logger
from studioforge.types import (
    GB,
    MB,
    AdapterRecord,
    GpuLease,
    InstanceInfo,
    LeaseInstance,
    LeaseNeeds,
    LoadPlan,
    LoadRejected,
    ModelRecord,
    ModelSettings,
    ServerStatus,
)

log = get_logger(__name__)

#: How many ended instance ids (D91) are remembered, so a later request naming
#: one is a 404 ``instance_not_found`` that says when and why it went, and a
#: request in flight when it went ends ``instance_released``.
RELEASED_INSTANCE_MEMORY = 1024

#: Reference value for "this virtual model changes nothing at launch time".
#: Compared by value (pydantic ``__eq__``), so any future ModelSettings field
#: automatically counts as a launch-time delta until proven request-time.
_DEFAULT_SETTINGS = ModelSettings()

#: ModelSettings fields proven NOT to be launch-time deltas: they never reach
#: the child's argv, so a virtual model that sets one of them still shares its
#: base's instance (D13). Normalised out of BOTH sides of the comparison in
#: :meth:`ModelManager.serving_record`; gui/state.py's two sibling comparisons
#: (``has_launch_overrides``, ``shares_base_instance``) carry the same list.
#: ``priority`` joined it in D48: a tier is a scheduling opinion, and a tiered
#: persona that split off its own llama-server would double the VRAM the
#: preset sharing exists to save.
_NON_LAUNCH_SETTINGS: dict[str, Any] = {"priority": None}

#: Substrings in a failed launch's stderr tail that mean "the machine was out
#: of memory *at that moment*". Taken from the real messages llama.cpp/CUDA
#: emit, not invented: a model swap that overlaps the previous model's teardown
#: hits these, and the identical load succeeds seconds later. Matched
#: case-insensitively.
TRANSIENT_LOAD_MARKERS: tuple[str, ...] = (
    "out of memory",
    "cuda error",
    "failed to allocate",
    "cudamalloc",
    "ggml_assert",
)

#: Substrings that mean the *configuration* is wrong. These never retry: the
#: second attempt would fail identically, just slower, and would bury the real
#: message under a second copy of itself.
CONFIG_ERROR_MARKERS: tuple[str, ...] = (
    "unknown argument",
    "invalid argument",
    "unrecognized argument",
    "error while handling argument",
    "unsupported model architecture",
    "unknown model architecture",
    "unknown architecture",
    "failed to open gguf file",
    "no such file or directory",
    "does not exist",
)


#: How many per-request attribution events the ring keeps. On 2026-08-24 an
#: unidentified tailnet client starved a lease for four hours and naming it
#: took rig-side netstat; this ring is what makes the next one name itself.
CLIENT_EVENT_HISTORY = 5000

#: How many eviction events the in-memory ring keeps. In-memory on purpose:
#: the question it answers -- "why did that model disappear?" -- is asked about
#: the running server, and completed benchmark/settings history is what SQLite
#: is for. At this rig's eviction rate, 500 events is weeks.
EVICTION_HISTORY = 500

#: How recently a displaced model must have served to count as *active* and be
#: reloaded after a priority load lands (D46). The figure is D42's idleness
#: threshold for the same reason it is D42's: five minutes without a request
#: means the conversation has plausibly gone away, so the VRAM is better left
#: to whoever the priority load was for.
RESTORE_ACTIVE_WINDOW_S = 300.0


def reload_settings(plan: LoadPlan) -> dict[str, Any]:
    """The settings tuple a faithful reload of ``plan``'s instance needs.

    ``ctx_per_slot or ctx_size`` is the load-bearing subtlety: ``ctx_size`` on
    a plan is already per slot, but older plans carried only the total, and
    reloading a 4-slot model at its *total* context quadruples the ask. One
    implementation, because the D42 rebalancer and the D46 restore must never
    drift on it.

    A shared pool (D72) adds ``kv_unified: True``: its ``ctx_size`` is the
    pool, and replayed without the flag it would launch ``ctx_size`` per slot
    -- the pool times the slots, twice the KV cache of a two-slot pool. The
    key is absent for every other plan, so their replay is unchanged.
    """
    settings: dict[str, Any] = {
        "ctx_size": int(plan.ctx_per_slot or plan.ctx_size),
        "kv_cache_type": plan.kv_cache_type,
        "kv_cache_type_v": plan.kv_cache_type_v,
        "parallel": int(plan.parallel),
    }
    if plan.kv_unified:
        settings["kv_unified"] = True
    return settings


#: What a model's process takes beside what its plan says, in GiB of commit charge.
LOAD_OVERHEAD_GIB = 1.0
GIB = 1024.0**3
MEMORY_RETRY_AFTER_S = 30.0
#: A lease that ran out while the server was down is kept this long, for its holder to come back.
RESTART_GRACE_S = 45.0


@dataclass
class _RestoreEntry:
    """What it takes to bring a displaced model back exactly as it was (D46).

    The five-field settings tuple is the D42 rebalancer's: everything else a
    faithful reload needs, the planner re-derives. ``devices`` is deliberately
    absent -- the old cards now belong to the priority model, so the restore
    lets the planner place it fresh, with no eviction licence at all.
    """

    model_id: str
    priority: int
    ctx_size: int
    kv_cache_type: Any
    kv_cache_type_v: Any
    parallel: int
    evicted_at: float
    #: The slots shared one KV pool of ``ctx_size`` (D72).
    kv_unified: bool = False


#: Sanity ceilings for per-request load arguments. Not policy -- the planner
#: refuses anything VRAM cannot hold with the numbers -- but a bound that keeps
#: ``--ctx-size -100`` and ``--parallel 0`` out of a child's argv, where they
#: die as an opaque llama-server exit instead of a 400 naming the parameter.
MAX_REQUEST_CTX = 16_777_216
MAX_REQUEST_PARALLEL = 256
KV_CACHE_TYPES: tuple[str, ...] = tuple(KvCacheType.__args__)  # type: ignore[attr-defined]


def validate_load_args(
    *,
    ctx_size: int | None,
    parallel: int | None,
    kv_cache_type: Any,
    kv_cache_type_v: Any = None,
    devices: Sequence[int] | None = None,
    allowed_devices: Any = None,
    known_devices: Sequence[int] | None = None,
) -> None:
    """Raise :class:`BadRequestError` for a load argument no load could use.

    Called by :meth:`ModelManager.load` (so the HTTP route, the MCP tool, the
    GUI and the benchmark all get it) rather than by each caller. ``0``/negative
    values used to fall through the planner's ``x or default`` idiom -- ``0``
    silently meant "default", ``-1`` was honoured verbatim into the argv.

    ``devices`` is checked against ``known_devices`` -- the CUDA indices the
    probe actually reports -- so ``devices: [7]`` on a four-card box is a 400
    naming the parameter rather than a planner refusal several frames deeper
    that reads like a VRAM problem. ``allowed_devices`` (D59) is checked the
    same way and against the same list, and the two are mutually exclusive:
    one forces a placement, the other bounds one, so a request carrying both
    would have had its ``allowed_devices`` silently ignored.
    """
    if ctx_size is not None and not (1 <= int(ctx_size) <= MAX_REQUEST_CTX):
        raise BadRequestError(
            f"ctx_size must be between 1 and {MAX_REQUEST_CTX} tokens (got {ctx_size}); "
            "omit it to let the planner choose",
            param="ctx_size",
        )
    if parallel is not None and not (1 <= int(parallel) <= MAX_REQUEST_PARALLEL):
        raise BadRequestError(
            f"parallel must be between 1 and {MAX_REQUEST_PARALLEL} slots (got {parallel}); "
            "omit it to let the planner choose",
            param="parallel",
        )
    for param, value in (("kv_cache_type", kv_cache_type), ("kv_cache_type_v", kv_cache_type_v)):
        if value is not None and str(value) not in KV_CACHE_TYPES:
            raise BadRequestError(
                f"{param} must be one of {', '.join(KV_CACHE_TYPES)} (got {value!r})",
                param=param,
            )
    if devices is not None and allowed_devices is not None:
        raise BadRequestError(
            "devices and allowed_devices cannot both be given. devices is a forced "
            "placement -- use exactly these cards, all of them -- while allowed_devices "
            "is a set the planner chooses within, so a request carrying both means the "
            "allow-list decides nothing. Pass devices to place the load yourself, or "
            "allowed_devices to let the planner place it inside a bound.",
            param="allowed_devices",
        )
    _validate_allowed_devices(allowed_devices, known_devices)
    if devices is None:
        return
    indices = list(devices)
    if not indices:
        raise BadRequestError(
            "devices must name at least one CUDA index; omit it to let the planner choose",
            param="devices",
        )
    if len(set(indices)) != len(indices):
        raise BadRequestError(
            f"devices must not repeat a CUDA index (got {indices})",
            param="devices",
        )
    if known_devices is not None:
        unknown = sorted(set(indices) - set(known_devices))
        if unknown:
            raise BadRequestError(
                f"devices names CUDA index/indices {unknown}, which this machine does not "
                f"have (it has {sorted(known_devices)})",
                param="devices",
            )


def _validate_allowed_devices(value: Any, known_devices: Sequence[int] | None) -> None:
    """The shape checks for a one-shot ``allowed_devices`` (D59).

    An empty list is a 400 rather than a silent no-op, and that is the whole
    point of the parameter: the caller that sends one has computed "every card
    except ComfyUI's" and got nothing back, and treating that as "no
    constraint" would place the load on precisely the card it was told to
    avoid -- the failure D59 exists to stop, arrived at by the code meant to
    prevent it. Repeats, unlike in ``devices``, are collapsed rather than
    refused: this is a set, and a repeated member of a set is unambiguous,
    where a repeated index in a tensor split is not.
    """
    if value is None:
        return
    if not isinstance(value, (list, tuple)):
        raise BadRequestError(
            f"allowed_devices must be a list of CUDA indices or null (got {type(value).__name__})",
            param="allowed_devices",
        )
    entries = list(value)
    for entry in entries:
        if isinstance(entry, bool) or not isinstance(entry, int):
            raise BadRequestError(
                f"allowed_devices entries must be CUDA indices (got {entry!r})",
                param="allowed_devices",
            )
        if entry < 0:
            raise BadRequestError(
                f"allowed_devices entries must be CUDA indices >= 0 (got {entry})",
                param="allowed_devices",
            )
    if not entries:
        raise BadRequestError(
            "allowed_devices must name at least one CUDA index; omit it (or send null) "
            "to leave the placement entirely to the planner. An empty list is refused "
            "rather than ignored, because a caller that computed 'every card except "
            "one' and got nothing back means 'nowhere is allowed', not 'anywhere is'.",
            param="allowed_devices",
        )
    if known_devices is not None:
        unknown = sorted(set(entries) - set(known_devices))
        if unknown:
            raise BadRequestError(
                f"allowed_devices names CUDA index/indices {unknown}, which this machine "
                f"does not have (it has {sorted(known_devices)})",
                param="allowed_devices",
            )


def classify_load_failure(stderr_tail: Sequence[str]) -> str:
    """``"transient"`` / ``"config"`` / ``"unknown"`` for a failed launch.

    Configuration wins over transience when both match: a bad flag can make
    llama-server abort in a way that also trips ``GGML_ASSERT``, and retrying a
    bad flag is pure waste.
    """
    blob = "\n".join(stderr_tail).lower()
    if any(marker in blob for marker in CONFIG_ERROR_MARKERS):
        return "config"
    if any(marker in blob for marker in TRANSIENT_LOAD_MARKERS):
        return "transient"
    return "unknown"


#: Longest ``last_load_failure.message`` on a listing row.
LOAD_FAILURE_MESSAGE_CHARS = 700


def _listed_failure_fields(exit_code: Any, next_step: Any, retried: bool) -> dict[str, Any]:
    """The additive keys of ``last_load_failure`` (D99); each only when it says something.

    StudioForge's own words and a number: never the engine's output, which may
    name paths and flags and stays off the open listings (D55/D66).
    """
    fields: dict[str, Any] = {}
    if isinstance(exit_code, int):
        fields["exit_code"] = exit_code
        words = exit_code_words(exit_code)
        if words:
            fields["exit_reason"] = words
    if next_step:
        fields["next_step"] = str(next_step)
    if retried:
        fields["retried"] = True
    return fields


#: The transient markers that name the *card's* memory. A launch that says this is
#: the eviction retry's business: with nothing to evict, the same plan meets the
#: same full card (D99).
VRAM_EXHAUSTED_MARKERS: tuple[str, ...] = ("out of memory", "cudamalloc", "failed to allocate")


def startup_crash(details: Any) -> bool:
    """Whether a failed launch is a crash worth one more identical attempt (D99).

    The engine broke (an abnormal exit: an NTSTATUS, a fatal signal, a failed
    ``GGML_ASSERT``) and nothing in its output says why a second launch would end
    the same way: no configuration error, no unknown architecture, no exhausted
    card. A child that exited by itself with an error, never became healthy or
    was unloaded while loading is not a crash.
    """
    if not isinstance(details, dict):
        return False
    stderr = details.get("stderr")
    tail = [str(line) for line in stderr] if isinstance(stderr, list) else []
    if not is_crash_exit(details.get("exit_code"), tail):
        return False
    if classify_load_failure(tail) == "config" or startup_rejection(tail) is not None:
        return False
    blob = "\n".join(tail).lower()
    return not any(marker in blob for marker in VRAM_EXHAUSTED_MARKERS)


class ModelNotResidentError(ModelLoadError):
    """A load that existed only to relocate a resident found none to move (D42).

    Raised at the gate, not before it: the wait behind another load is the
    window in which a TTL unload can take the model away, and a relocation
    that proceeded anyway would cold-load a model nobody asked for.
    """


def _kv_rank(kv_k: str, kv_v: str) -> int:
    from studioforge.core.kv_sensitivity import kv_quality_rank

    return int(kv_quality_rank(kv_k, kv_v))


def measure_child_vram(
    probe: Any, pid: int, devices: Sequence[int]
) -> tuple[int, dict[int, int] | None]:
    """Our child's VRAM on ``devices``: ``(total_bytes, {device: bytes} | None)``.

    Three answers, tried in order (D40):

    1. **PDH per adapter, joined to CUDA ordinals** (Windows, D39) -- the only
       per-device figure Windows has. Summed over the plan's devices; a CUDA
       context the child opened on a card it was not placed on is left out,
       exactly as the plan leaves it out.
    2. **NVML per process per GPU** (Linux) -- ``vram_processes`` rows whose
       ``used_bytes`` NVML itself measured. Detected by their NOT all equalling
       the PDH per-process total: on Windows :func:`gpu._fill_missing_used_bytes`
       writes that one total onto every row of the pid, which is what made the
       old sum wrong, and which is why this path never sums rows that match it.
    3. **The PDH per-process total, once**, with no per-device split -- when
       the LUID map is unavailable. Still our child's bytes, still not counted
       per card.

    ``(0, None)`` when nothing can attribute, so the caller skips the row.
    """
    from studioforge.core.vram_holders import (
        OTHER_ADAPTER,
        pdh_process_dedicated_bytes,
        process_gpu_bytes,
    )

    wanted = [int(d) for d in devices]
    # The no-GPU staging probe (D85) keeps its own ledger of what each stub
    # child "holds"; nothing else can attribute a pid that holds no real VRAM.
    ledger = getattr(probe, "child_vram", None)
    if callable(ledger):
        held = ledger(pid)
        if held:
            per_device = {d: int(b) for d, b in held.items() if not wanted or d in wanted}
            if per_device:
                return sum(per_device.values()), per_device
    # A fresh sample: the child just became ready, and a cached counter read
    # from before its weights landed would say it holds nothing.
    split = process_gpu_bytes(pid, ttl_s=0.0)
    measured = {d: int(b) for d, b in split.items() if d != OTHER_ADAPTER and b > 0}
    if measured:
        per_device = {d: measured.get(d, 0) for d in wanted} if wanted else dict(measured)
        total = sum(per_device.values()) if wanted else sum(measured.values())
        if total > 0:
            return total, per_device
    pdh_total = int(pdh_process_dedicated_bytes(ttl_s=0.0).get(pid, 0) or 0)
    rows = [h for h in vram_processes(probe, own_pids=[pid]) if h.pid == pid and h.used_bytes > 0]
    rows = [h for h in rows if not wanted or h.gpu_index in wanted]
    if rows and not (pdh_total > 0 and all(h.used_bytes == pdh_total for h in rows)):
        # Genuine per-GPU figures (NVML on Linux): one row per device, summable.
        per_device = {}
        for row in rows:
            per_device[row.gpu_index] = per_device.get(row.gpu_index, 0) + int(row.used_bytes)
        return sum(per_device.values()), per_device
    if pdh_total > 0:
        return pdh_total, None
    return 0, None


def _validate_recommended_args(
    *,
    ctx_size: int,
    max_slots: int | None,
    allowed_devices: Sequence[int] | None,
    known_devices: Sequence[int] | None,
    min_slots: int | None = None,
    kv_unified: bool | None = None,
) -> None:
    """The 400s ``load_recommended`` and its dry run share (D64, D72)."""
    validate_load_args(
        ctx_size=ctx_size,
        parallel=None,
        kv_cache_type=None,
        allowed_devices=list(allowed_devices) if allowed_devices is not None else None,
        known_devices=known_devices,
    )
    if max_slots is not None and int(max_slots) < 1:
        raise BadRequestError(
            f"max_slots must be at least 1 slot (got {max_slots}); omit it to let "
            f"the server size the slot count itself",
            param="max_slots",
        )
    if min_slots is not None:
        if isinstance(min_slots, bool) or not isinstance(min_slots, int):
            raise BadRequestError(
                f"min_slots must be a whole number of slots (got {min_slots!r})",
                param="min_slots",
            )
        if not 1 <= int(min_slots) <= MAX_REQUEST_PARALLEL:
            raise BadRequestError(
                f"min_slots must be between 1 and {MAX_REQUEST_PARALLEL} slots (got "
                f"{min_slots}); omit it to let the server size the slot count itself",
                param="min_slots",
            )
        if max_slots is not None and int(min_slots) > int(max_slots):
            raise BadRequestError(
                f"min_slots ({min_slots}) is above max_slots ({max_slots}): no slot count "
                f"satisfies both. Send equal values to ask for exactly that many slots.",
                param="min_slots",
                details={"min_slots": int(min_slots), "max_slots": int(max_slots)},
            )
    if kv_unified is not None and not isinstance(kv_unified, bool):
        raise BadRequestError(
            f"kv_unified must be true, false or omitted (got {kv_unified!r})",
            param="kv_unified",
        )


def _estimate_bytes_of(estimate: Any) -> dict[str, int]:
    """Every term of a :class:`VramEstimate` in bytes, plus ``total`` (D64/CR-5).

    The bytes twin of ``VramEstimate.breakdown_mb()`` -- whose "MB" are MiB,
    1024 * 1024 bytes -- so a client never has to know which unit a key is in.
    """
    data = {key: int(value) for key, value in estimate.model_dump().items()}
    data["total"] = int(estimate.total_bytes)
    return data


def _estimate_bytes(plan: LoadPlan) -> dict[str, int]:
    return _estimate_bytes_of(plan.estimate)


def _attempt_summary(attempt: Mapping[str, Any]) -> dict[str, Any]:
    """One mode of a ``load_recommended`` walk, as JSON (D64)."""
    return {
        "mode": attempt["mode"],
        "label": attempt["label"],
        "devices": list(attempt["devices"]),
        "fits": bool(attempt["fits"]),
        "reason": attempt.get("reason"),
        "largest_ctx_that_fits": attempt.get("max_ctx_that_fits"),
        "would_evict": list(attempt.get("would_evict") or []),
        "busy_models": list(attempt.get("busy_models") or []),
        "leased_devices": attempt.get("leased_devices"),
        "fits_once_lease_released": attempt.get("fits_once_lease_released"),
        # The most slots this mode holds at the asked context: on a fit, from
        # the slot table (D88); on a refusal, when a ``min_slots`` floor was
        # the obstacle (D72); None when not even one slot fits.
        "max_parallel_that_fits": attempt.get("max_parallel_that_fits"),
        # The slot count chosen on a fit, and how much room the fit (or how far
        # the refusal at the floor) leaves, in bytes (D88).
        "parallel": attempt.get("parallel"),
        "margin_bytes": (attempt.get("margin") or {}).get("margin_bytes"),
    }


def _with_in_flight(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """``busy_models`` rows with ``in_flight`` beside ``active_requests`` (D87).

    The B.0 fragile-item table: CrucibleForge falls back to the regex
    ``(\\S+) \\((\\d+) in flight\\) is serving`` when ``busy_models`` is absent; the
    rows now always carry the number under the word the prose uses.
    """
    out: list[dict[str, Any]] = []
    for row in rows:
        entry = dict(row)
        if "in_flight" not in entry:
            entry["in_flight"] = int(entry.get("active_requests") or 0)
        out.append(entry)
    return out


#: The planner's own slot advice, "reduce parallel from N to M" -- the phrase
#: CrucibleForge regex-matches today (B.0 fragile-item table).
_REDUCE_PARALLEL_RE = re.compile(r"reduce parallel from (\d+) to (\d+)")


def _requested_parallel(rejected: LoadRejected) -> int | None:
    """The slot count a 507 was refused at, when the refusal is about slots (D87).

    A planner refusal that carries the field (a later planner revision) is
    read directly; otherwise the number is the ``N`` of the planner's own
    "reduce parallel from N to M" suggestion -- the same words a client parses,
    so the field and the prose cannot disagree. ``None`` when the refusal says
    nothing about slots.
    """
    direct = getattr(rejected, "requested_parallel", None)
    if isinstance(direct, int) and not isinstance(direct, bool):
        return direct
    for line in [*rejected.suggestions, rejected.reason]:
        match = _REDUCE_PARALLEL_RE.search(str(line))
        if match is not None:
            return int(match.group(1))
    return None


def _lease_needs(
    min_free_gib: float | None,
    class_keys: Sequence[str],
    host_memory_gib: float | None,
    expected_duration_s: float | None,
) -> LeaseNeeds | None:
    """What the caller of an acquire said it needs (D116), or ``None``: nothing."""
    check_amount("host_memory_gib", host_memory_gib)
    check_amount("expected_duration_s", expected_duration_s)
    if min_free_gib is not None and not math.isfinite(min_free_gib):
        min_free_gib = None  # the placement answers it, as ever; here it is only kept
    if min_free_gib is None and not class_keys and not host_memory_gib and not expected_duration_s:
        return None
    return LeaseNeeds(
        min_free_gib=min_free_gib,
        class_keys=list(class_keys),
        host_memory_gib=host_memory_gib,
        expected_end_at=None if not expected_duration_s else time.time() + expected_duration_s,
    )


def _busy_rows(instances: Iterable[InstanceInfo]) -> list[dict[str, Any]]:
    """The ``busy_models`` rows a 503 ``model_busy`` carries for these instances (D87)."""
    return [
        {
            "model_id": i.model_id,
            "active_requests": int(i.active_requests),
            "in_flight": int(i.active_requests),
        }
        for i in instances
    ]


@dataclass
class LeaseGrant:
    """What a lease grant did (D87): the lease, what it evicted, how its cards were chosen.

    ``evicted`` rows are ``{model_id, reason, devices, priority}`` -- the idle
    residents the grant stopped (``reason: "lease"``), which before D87 only
    ``GET /api/evictions`` and a log line recorded (A-15). ``adopted`` are the
    resident copies of a named base the grant kept and named in the lease
    rather than evicting (A-1). ``placement`` is the ``devices: "auto"``
    decision, ``None`` for named cards.
    """

    lease: GpuLease
    evicted: list[dict[str, Any]] = field(default_factory=list)
    adopted: list[str] = field(default_factory=list)
    placement: AutoPlacement | None = None
    #: The instances the grant created (D91), as reply rows -- loaded, with the
    #: shape they actually run, when they asked to be.
    instances: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class LeaseRelease:
    """What releasing (or expiring) a lease did with the models it owned (D87, F-2).

    ``unloaded`` were stopped; ``kept`` stayed resident, each with the reason
    (``busy`` -- a release never cuts a stream; ``pinned``; ``leased`` --
    another standing lease names it; ``not_requested`` -- ``unload=false``).
    """

    lease: GpuLease
    unloaded: list[str] = field(default_factory=list)
    kept: list[dict[str, Any]] = field(default_factory=list)
    #: The lease's instances that ended with it (D91): unloaded, cut or not,
    #: and their records dropped.
    instances_ended: list[str] = field(default_factory=list)


def _margin_fields(margin: Mapping[str, Any] | None) -> dict[str, Any]:
    """The four numbers a slot-table row carries, off a planner margin (D88)."""
    margin = margin or {}
    return {
        "needs_bytes": margin.get("needs_bytes"),
        "usable_bytes": margin.get("usable_bytes"),
        "margin_bytes": margin.get("margin_bytes"),
        "observed_applied": bool(margin.get("observed_applied")),
    }


def _refused_load_numbers(exc: Any) -> dict[str, Any]:
    """``needs_bytes`` / ``usable_bytes`` / ``margin_bytes`` of a real load's 507 (D88).

    Read off the details :meth:`ModelManager._vram_error` always writes
    (``required_bytes``, ``available_bytes``). All three ``None`` when the
    refusal estimated nothing (a lease, an unknown placement).
    """
    details = getattr(exc, "details", None) or {}
    needs = details.get("required_bytes")
    usable = details.get("available_bytes")
    if not needs and not usable:
        return {"needs_bytes": None, "usable_bytes": None, "margin_bytes": None}
    return {
        "needs_bytes": int(needs or 0),
        "usable_bytes": int(usable or 0),
        "margin_bytes": int(usable or 0) - int(needs or 0),
    }


def _short_by(missed: Mapping[str, Any]) -> str:
    """``"by 0.03 GiB"`` -- how far a refused load missed, for a note or a message."""
    margin = missed.get("margin_bytes")
    if margin is None:
        return "(the refusal carried no VRAM figures)"
    if margin < 0:
        return f"by {-int(margin) / GB:.2f} GiB"
    return "although its estimate fit on paper"


@dataclass
class _RecommendedPrep:
    """A ``load_recommended`` request resolved and validated, before any planning."""

    record: ModelRecord
    ctx_size: int
    narrowed: frozenset[int] | None
    asked_tier: int | None
    tier: int
    #: The fewest slots this call accepts (D72); ``None`` = one, as before.
    min_slots: int | None = None
    #: ``True``: one shared pool of ``ctx_size``; ``False``: explicitly not;
    #: ``None``: the caller did not say (D72).
    kv_unified: bool | None = None
    #: The model's saved ``device_override``, in its saved order (D76): when
    #: set, the only placement the walk offers.
    saved_override: tuple[int, ...] | None = None
    #: The cards every mode is built from (D76): this call's ``allowed_devices``
    #: already narrowed by the model's saved one (``narrowed``), or the saved
    #: one alone when the call named none. ``None``: no bound.
    bound: frozenset[int] | None = None
    #: Where ``bound`` came from, for the words of a refusal (D76).
    bound_label: str = "this call's allowed_devices"
    #: The standing lease that names this model -- by the call's ``lease_id``
    #: or because the lease was taken for it (D87, A-2/B.6). When set and the
    #: model saves no ``device_override``, ``saved_override`` is the lease's
    #: cards: the holder's walk lands on its own cards, never elsewhere.
    lease: GpuLease | None = None


@dataclass
class RecommendedDecision:
    """What ``load_recommended`` would do right now (D64).

    Exactly one of three: ``refusal`` (the 503/507 the call would raise),
    ``already_loaded`` (the resident is returned as is), or ``winner`` (the
    mode walk's chosen attempt). Produced by
    :meth:`ModelManager._decide_recommended`, the one function both the real
    call and ``GET /api/models/{id}/plan-recommended`` use.
    """

    record: ModelRecord
    ctx_size: int
    tier: int
    asked_tier: int | None
    narrowed: frozenset[int] | None
    trained: int = 0
    #: The call's own slot floor and pool shape (D72), as asked.
    min_slots: int | None = None
    kv_unified: bool | None = None
    resident: InstanceInfo | None = None
    already_loaded: bool = False
    winner: dict[str, Any] | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)
    #: Modes before the winner that a lease took away.
    lease_skipped: list[dict[str, Any]] = field(default_factory=list)
    #: Lease-routing notes for the plan the caller gets back.
    notes: list[str] = field(default_factory=list)
    refusal: StudioForgeError | None = None
    #: The model's saved placement, as the walk applied it (D76).
    saved_override: tuple[int, ...] | None = None
    bound: frozenset[int] | None = None
    #: What the saved placement did to the walk, in words, for the plan's
    #: notes and the refusal (D76). Empty when the model saves none.
    placement_notes: list[str] = field(default_factory=list)
    #: The walk's planner (D88): it holds the D51 corrections the walk spent,
    #: which the dry run reports as ``formula_bytes`` / ``observed_bytes``.
    planner: Planner | None = None


class ModelManager:
    """Owns "which models are loaded, and why"."""

    def __init__(
        self,
        config: Config,
        *,
        registry: Registry,
        planner: Planner,
        supervisor: Supervisor,
        db: Database,
        version: str = "0.1.0",
        leases: LeaseBook | None = None,
    ) -> None:
        self.config = config
        self.registry = registry
        self.planner = planner
        self.supervisor = supervisor
        self.db = db
        self.version = version
        #: GPU leases (D43). Shared with the planner by the app so a lease
        #: granted here is honoured there; a manager built without one (tests)
        #: keeps a private, empty book.
        self.leases = leases if leases is not None else LeaseBook()
        if self.leases.store is None:
            # Mirror the book to the registry (D61). The app builds the book
            # before the manager so the planner can share it, and the manager
            # is the one holding the database, so the binding happens here.
            # A stub database (tests) has no lease table and gets no mirror.
            store = lease_store_for(db)
            if store is not None:
                self.leases.bind_store(store)
        #: In-flight vacate POSTs (D56), held so the loop cannot collect them;
        #: each is bounded by ``leases.vacate_callback_timeout_s``. The sender
        #: is an attribute so a test can swap in a recorder.
        self._vacate_tasks: set[asyncio.Task[None]] = set()
        self._vacate_sender: Any = send_vacate_request
        self._own_addresses: list[str] | None = None
        self._started_at = time.time()
        self._locks: dict[str, asyncio.Lock] = {}
        # D74: parsed mtp_draft_file heads, keyed on (path, size, mtime_ns).
        self._mtp_draft_cache: dict[tuple[str, int, int], ModelRecord] = {}
        self._locks_guard = asyncio.Lock()
        #: One load at a time, machine-wide. See :meth:`_load_locked` (D29):
        #: two cold loads planned side by side each see the VRAM the other has
        #: not allocated yet, both launch, one OOMs, the retry evicts the
        #: other, and the first client's request lands on a dead child.
        #: Priority-aware since D46: waiters are served best tier first, FIFO
        #: within a tier, so a chat load never queues behind background ones.
        self._load_gate = PriorityLock()
        #: model ids whose load is in flight behind the gate, for /health.busy.
        #: The supervisor's "loading" state only appears once a child exists;
        #: this covers the planning window too, which is where two callers used
        #: to collide.
        self._loading: set[str] = set()
        #: model id -> the cards its in-flight load PLANNED onto, from the
        #: moment the plan exists until the load settles (D87, A-10). A lease
        #: grant refuses only a load whose cards overlap the ones it wants; a
        #: load still waiting at the gate has no plan yet and will read the
        #: lease book when it plans, so it is not in the way of any grant.
        self._loading_devices: dict[str, frozenset[int]] = {}
        #: Unloads a lease's release or expiry started (F-2), held so the loop
        #: cannot collect them; the sweep is sync and spawns these.
        self._lease_unload_tasks: set[asyncio.Task[Any]] = set()
        #: One smoke test at a time, and never while the server is busy (D36).
        #: `test_model` loads a model to poke it and unloads it afterwards; two
        #: of those at once, or one during somebody's stream, is the opposite of
        #: a health check.
        self._test_gate = asyncio.Lock()
        self._testing: str | None = None
        #: Set by :class:`~studioforge.core.benchmark.Benchmarker` when one is
        #: constructed, so `busy` can see a run in progress. The benchmarker
        #: lives on the app state, which this object cannot reach.
        self.benchmarker: Any = None
        self._ttl_task: asyncio.Task[None] | None = None
        #: The live run monitor (D95): per-model state for the runs that opted in.
        self.monitor = MonitorRunner(self)
        self._autoload_task: asyncio.Task[None] | None = None
        #: The reconcile pass keeping pinned models resident (D41). Spawned by
        #: the TTL loop so a multi-minute cold load never stalls the sweeper,
        #: and held by reference for the same reason as the autoload task.
        self._reconcile_task: asyncio.Task[None] | None = None
        #: Serving ids a caller *explicitly* unloaded. A pin means "keep this
        #: loaded", but a deliberate unload outranks it until the model is
        #: loaded or pinned again -- otherwise "Unload" on a pinned model is a
        #: 15-second illusion and the panic button frees nothing (D41).
        self._pin_suppressed: set[str] = set()
        #: serving id -> (next_attempt_ts, current_delay_s): exponential
        #: backoff for pinned reloads that keep failing, so a model that no
        #: longer fits is retried politely instead of every sweep.
        self._pin_retry: dict[str, tuple[float, float]] = {}
        #: The placement-rebalance pass (D42): single-flight, like the pin
        #: reconciler, and for the same reason -- a reload takes minutes and
        #: the sweeper must keep sweeping underneath it.
        self._rebalance_task: asyncio.Task[None] | None = None
        #: model id -> when it was last rebalanced (or last suggested), so one
        #: model is never shuffled -- or logged about -- more than once per
        #: cooldown window.
        self._rebalance_last: dict[str, float] = {}
        #: When the rebalancer last scanned, and per model the layout it
        #: scanned against -- so the planner is asked once per changed world,
        #: not once per sweep (D42, amended).
        self._rebalance_checked_at = 0.0
        self._rebalance_seen: dict[str, tuple[Any, float]] = {}
        #: model id -> the tier its last explicit load asked for (D46), so a
        #: JIT reload of the chat model keeps being the chat model. In-memory
        #: on purpose: tiers describe what the clients are doing right now, so
        #: this memo sits ABOVE the persisted ``settings.priority`` floor and
        #: below an explicit request tier. A restart clears it and the model
        #: falls back to its setting rather than to a clean slate -- D48
        #: revising D46, whose "a restart is the demotion path" left a chat
        #: model silently background until something explicitly re-tiered it.
        self._model_priority: dict[str, int] = {}
        #: model id -> tier, for chat/agent loads currently in flight (gate
        #: wait included). While any hold stands, new inference and new loads
        #: for models of a *worse* tier are refused with a 503 + Retry-After,
        #: so they drain off the cards instead of competing with the load.
        self._priority_holds: dict[str, int] = {}
        #: model id -> what it takes to bring back a recently-active model a
        #: priority load displaced (D46); consumed by the single-flight
        #: restore task right after the displacing load settles.
        self._restore_entries: dict[str, _RestoreEntry] = {}
        self._restore_task: asyncio.Task[None] | None = None
        #: Ring of eviction events, newest last: "why did that model
        #: disappear?" used to need log archaeology once the evicting plan
        #: scrolled out of /api/status. Served by GET /api/evictions.
        self._evictions: deque[dict[str, Any]] = deque(maxlen=EVICTION_HISTORY)
        #: ``(ts, client, model_id)`` per inference request, for the
        #: who-used-this rollup in /api/status. The open :1234 trade means
        #: attribution is the whole defence until a key is set.
        self._client_events: deque[tuple[float, str, str]] = deque(maxlen=CLIENT_EVENT_HISTORY)
        #: What a broker that decides has to say about loads and calls (D112); ``None``: there is
        #: none, or it only watches. See :mod:`studioforge.core.broker_gate`.
        self.broker_gate: BrokerGate | None = None
        #: The broker's bookings, asked by :meth:`_booked`; ``None`` without a broker.
        self.bookings: Callable[..., dict[int, int]] | None = None
        #: Free commit charge of the system in GiB, ``None`` when it has no such limit. Set by the
        #: app; without it no load is refused for memory.
        self.commit_free_gib: Callable[[], float | None] | None = None
        self._draining = False
        #: Set by the app to the boot's "done" event (D33): a JIT load that
        #: arrives while the library is still being scanned or the engine is
        #: still installing waits for that instead of answering "unknown
        #: model" / "no engine" from a half-built state. None means "no boot
        #: to wait for" (tests, the stdio MCP server).
        self.boot_gate: asyncio.Event | None = None
        self._load_waiters: dict[str, int] = {}
        #: model_id -> (ts, counters) the next throughput delta is measured from.
        self._throughput_baseline: dict[str, tuple[float, dict[str, float]]] = {}
        #: ``(built_at, full_catalog)``; see :meth:`catalog`.
        self._catalog_cache: tuple[float, dict[str, Any]] | None = None
        #: model_id -> the newest raw gauge scrape, for /api/status. Kept
        #: separate from the baseline because status wants "right now" while
        #: calibration wants "averaged over a long enough window to mean
        #: something".
        self._throughput_gauges: dict[str, dict[str, Any]] = {}
        #: Launches that already died because the build did not know the model
        #: (D66, core.arch_support). In memory by design: a restart clears it
        #: and the library probe answers again at the next load.
        self._arch_rejections = StartupRejectionMemo()
        #: Which installed build each model uses (D98). Late-bound by
        #: ``api.app.build_state``; without it, the model's pin or the default.
        self.engine_library: EngineLibrary | None = None
        #: (model, build, name) the background passes -- pin reconciler,
        #: rebalancer, boot autoload -- already logged as unloadable, so a
        #: standing refusal is one WARNING rather than one per sweep (D66).
        self._arch_skip_logged: set[tuple[str, str | None, str]] = set()
        #: serving id -> ``{at, code, message, engine_tag}`` of its last launch
        #: that died (D66): the supervisor drops a failed child from its table,
        #: and a listing that says only ``stopped`` hides why. Cleared by the
        #: next successful load of that model.
        self._last_load_failure: dict[str, dict[str, Any]] = {}
        # Models waiting out the pause before a crashed launch's second try (D99).
        self._crash_retries: set[str] = set()
        # Deliberate unloads per serving id (D99): a request that queued for a load
        # before one of them must not start the model again afterwards.
        self._unload_marks: dict[str, int] = {}
        # The same count as it was when the load now running for an id was asked for.
        self._load_marks: dict[str, int] = {}
        # The last on-demand load of an id that failed to start, for the requests that
        # were waiting for it. Dropped with the last of them.
        self._shared_failures: dict[str, ModelLoadError] = {}
        #: instance id -> ``{at, lease_id, why}`` for lease instances that ended
        #: (D91), newest last, bounded: what a request naming one is told.
        self._released_instances: OrderedDict[str, dict[str, Any]] = OrderedDict()
        #: base model id -> the highest ``<model>:<n>`` number handed out or
        #: restored this run (D91). Numbered ids are never reused while the
        #: server runs, so a late request for a released ``X:2`` is always a 404
        #: and never reaches a new holder's copy.
        self._instance_numbers: dict[str, int] = {}

    # -- lifecycle --------------------------------------------------------

    async def start(self) -> None:
        """Start background work: the TTL sweeper and any pinned auto-loads.

        The standing leases come back first (D61), before the sweeper that
        expires them and the autoload that must honour them.
        """
        self._calibrate_from_history()
        self._restore_leases()
        self._ttl_task = asyncio.create_task(self._ttl_loop(), name="studioforge-ttl-sweep")
        if self.config.models.auto_load_pinned or self.config.models.preload_default_model:
            # Held by reference: the event loop keeps only weak refs to tasks,
            # and stop() must be able to cancel a preload still in flight --
            # otherwise a slow cold load continues after shutdown and can
            # spawn llama-server children with nobody left to stop them.
            self._autoload_task = asyncio.create_task(
                self._autoload_pinned(), name="studioforge-autoload"
            )

    async def stop(self, *, drain_timeout_s: float | None = None) -> None:
        """Drain in-flight requests, then stop every child."""
        self._draining = True
        if self._ttl_task is not None:
            self._ttl_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._ttl_task
            self._ttl_task = None
        if self._autoload_task is not None:
            # A preload mid-flight must not keep starting children while (or
            # after) we drain and stop everything.
            self._autoload_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._autoload_task
            self._autoload_task = None
        if self._reconcile_task is not None:
            # Same reason: a pinned reload in flight must not race the drain.
            self._reconcile_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reconcile_task
            self._reconcile_task = None
        if self._rebalance_task is not None:
            self._rebalance_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._rebalance_task
            self._rebalance_task = None
        if self._restore_task is not None:
            # A restore reload in flight must not spawn children into the drain.
            self._restore_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._restore_task
            self._restore_task = None
        self._restore_entries.clear()
        await self.monitor.stop()

        deadline = time.time() + (
            drain_timeout_s if drain_timeout_s is not None else self.config.server.drain_timeout_s
        )
        while time.time() < deadline:
            in_flight = sum(i.active_requests for i in self.supervisor.list())
            if in_flight <= 0:
                break
            log.info("draining in-flight requests", in_flight=in_flight)
            await asyncio.sleep(0.25)
        else:
            remaining = sum(i.active_requests for i in self.supervisor.list())
            if remaining:
                log.warning("drain timeout expired, stopping anyway", in_flight=remaining)

        await self.supervisor.stop_all()

    async def resume(self) -> None:
        """Undo a drain that did not end in a shutdown.

        ``stop()`` is written for "this process is going away", so it latches
        ``_draining`` and cancels the TTL sweeper. A restart that *fails* --
        the replacement process could not start, so we stay up -- left both in
        that state forever: ``/health`` reported ``draining: true`` on a server
        that went on happily serving and loading models for hours, and nothing
        was ever evicted again because the sweeper was dead. A drain flag that
        cannot come back down is worse than no flag, because it is the one
        signal an operator uses to decide whether a process is safe to kill.

        Children are not restarted here: ``stop()`` already unloaded them and
        they reload on demand, which is the normal cold-start behaviour.
        """
        was_draining = self._draining
        self._draining = False
        if self._ttl_task is None or self._ttl_task.done():
            self._ttl_task = asyncio.create_task(self._ttl_loop(), name="studioforge-ttl-sweep")
        if was_draining:
            log.info("drain cancelled; the server stays up")

    @property
    def draining(self) -> bool:
        return self._draining

    # -- JIT loading ------------------------------------------------------

    def serving_record(self, record: ModelRecord) -> ModelRecord:
        """The record whose ``llama-server`` instance serves this model.

        A virtual model whose only differences from its base are *request-time*
        (system prompt, sampler defaults -- see
        :class:`~studioforge.types.VirtualPreset`) shares the base's instance:
        that sharing is the entire efficiency point of presets, and it is what
        keeps ten personas over one 30B base from costing ten loads. Any
        launch-time delta -- adapters, a ctx/kv override, anything at all in
        :class:`ModelSettings` -- means a different child argv, so the virtual
        model keeps its own dedicated instance exactly as before. The
        exceptions are the fields listed in ``_NON_LAUNCH_SETTINGS``, which are
        normalised out of both sides first.
        """
        if not record.is_virtual or record.base_model_id is None or record.ephemeral:
            # A lease instance (D91) always has its own child: that is its point.
            return record
        if record.settings.model_copy(update=_NON_LAUNCH_SETTINGS) != _DEFAULT_SETTINGS.model_copy(
            update=_NON_LAUNCH_SETTINGS
        ):
            return record
        base = self.registry.get(record.base_model_id)
        return base if base is not None else record

    async def _await_boot(self) -> None:
        """Wait (bounded by the load timeout) for the app's boot to finish.

        A caller that arrives mid-boot -- OpenClaw reconnecting the moment the
        port answers, an agent's first ``load_model`` -- would otherwise be told
        the model does not exist because the scan has not run yet. Bounded so
        a boot that hangs cannot hang every request with it: after the wait
        the ordinary errors apply.
        """
        gate = self.boot_gate
        if gate is None:
            return
        if not gate.is_set():
            log.info("waiting for startup to finish before loading", model="pending")
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(
                    gate.wait(), timeout=float(self.config.gateway.load_timeout_s)
                )

    async def _lock_for(self, model_id: str) -> asyncio.Lock:
        async with self._locks_guard:
            lock = self._locks.get(model_id)
            if lock is None:
                lock = asyncio.Lock()
                self._locks[model_id] = lock
            return lock

    def _prune_lock(self, model_id: str) -> None:
        """Drop a per-model lock nobody is holding or waiting on.

        Without this the lock table grows by one entry per model id ever
        requested and never shrinks -- harmless for a static library, a slow
        leak once virtual models can be created and deleted through the API.
        Only called when the waiter count for ``model_id`` has hit zero; a
        caller that raced past that check simply creates a fresh lock, which is
        safe because nobody can hold the discarded one.
        """
        lock = self._locks.get(model_id)
        if lock is not None and not lock.locked():
            self._locks.pop(model_id, None)

    def _settings_priority(self, model_id: str) -> int:
        """The standing tier persisted in a model's settings, else background.

        The bottom of the D48 ladder, and the reason a tier now outlives a
        restart. Deliberately forgiving about the id: it is reached from
        admission checks and TTL arithmetic, which run on serving ids that may
        no longer be in the registry (a model deleted while a memo or an
        instance outlived it), and "unknown" must answer background rather
        than raise inside a request path.
        """
        record = self.registry.resolve(model_id)
        if record is None:
            return PRIORITY_BACKGROUND
        tier = record.settings.priority
        return PRIORITY_BACKGROUND if tier is None else int(tier)

    def _effective_priority(self, model_id: str) -> int:
        """The tier a model is serving (or would load) at (D46, D48).

        A running instance carries the truth; then the memo of the tier its
        last explicit load asked for, so the chat model stays the chat model
        across a TTL unload and its JIT reload; then the standing
        ``settings.priority``, which is what a restart falls back to; a model
        nobody ever tiered is background.
        """
        instance = self.supervisor.get(model_id)
        if instance is not None:
            return instance.priority
        memo = self._model_priority.get(model_id)
        if memo is not None:
            return memo
        return self._settings_priority(model_id)

    def _resolve_tier(self, model_id: str, priority: int | None) -> int:
        """The tier this load runs at: explicit ask, memo, setting, background.

        The same ladder :meth:`_effective_priority` walks, minus the running
        instance -- a load is about to replace it (D48).
        """
        tier = normalise_priority(priority)
        if tier is not None:
            return tier
        memo = self._model_priority.get(model_id)
        standing = memo if memo is not None else self._settings_priority(model_id)
        if self.broker_gate is None:
            return standing
        lease = self.leases.for_model(model_id)
        return self.broker_gate.class_of_load(
            model_id, standing, lease.priority if lease is not None else None
        )

    def _current_hold(self) -> tuple[str, int] | None:
        """The winning hold -- best tier, model id as the tiebreak -- or None.

        One implementation on purpose: the 503's named holder and
        ``busy.priority_hold`` must be the same answer.
        """
        holds = self._priority_holds
        if not holds:
            return None
        holder = min(holds, key=lambda mid: (holds[mid], mid))
        return holder, holds[holder]

    def admission_check(self, model_id: str, *, priority: int | None = None) -> None:
        """Raise the D46 hold refusal this model's traffic would get right now.

        For the API layer: the streaming endpoints call this *before* the 200
        and the SSE stream begin, so a held request is a real HTTP 503 with
        ``Retry-After`` instead of an in-band error frame most clients treat
        as fatal. ``ensure_loaded`` runs the same check as the backstop.

        ``priority`` is the tier the *request* claimed (D48's per-request
        tier): it gates this request's own admission, so a tier-1 turn is let
        through a hold that a background turn for the same model would meet.
        Omitted -- every pre-D48 caller -- the model's effective tier decides,
        exactly as before. An invalid value is a 400 naming the parameter.
        """
        tier = normalise_priority(priority)
        self._refuse_if_held(
            model_id,
            priority=tier if tier is not None else self._effective_priority(model_id),
        )
        if self.broker_gate is not None:
            self.broker_gate.admit(model_id, tier, self._effective_priority(model_id))

    def lease_check(self, model_id: str) -> None:
        """Raise the 507 a *load* of this model would meet on GPU leases (D53).

        The streaming twin of :meth:`admission_check`. A streaming request
        loads inside the SSE body, so a lease refusal used to arrive as an
        error frame inside an HTTP 200 -- invisible to any client that branches
        on the status code, which is exactly the client a lease refusal is for.

        Deliberately conservative: it refuses only where the answer is certain
        no matter what the planner would have done, so it can never turn a load
        that would have succeeded into a refusal.

        * a model that is already serving is never refused -- no load is
          needed, so no card has to be found;
        * otherwise it refuses only when the planner is certain to: a
          ``device_override`` that names ANY blocked card (an override is "all
          of these cards", so the planner refuses the moment one is leased --
          ``forced & blocked`` in ``Planner.plan_load``), or, with no override,
          every card the probe reports being leased away.

        Anything less certain returns silently and the in-stream backstop --
        ``ensure_loaded`` raising through ``_stream_with_jit_load`` -- emits the
        error frame it always did, now carrying ``code: "gpu_leased"``.

        D65: this used to require the override to sit WHOLLY inside the blocked
        set, the rule for a set the planner may choose among. A saved override
        of [0, 1] with only CUDA 0 leased therefore passed here, and every
        streaming on-demand load met the refusal as an error frame inside an
        HTTP 200 -- for four and a half hours on 2026-09-13.

        D66: an architecture the build cannot load is refused here first, with
        its 400 -- a certain, permanent answer that must never reach a client as
        an error frame, nor hide behind a lease refusal that invites a wait.
        """
        instance = self.supervisor.get(model_id)
        if instance is not None and instance.state in ("ready", "loading"):
            return
        record_for_arch = self.registry.resolve(model_id)
        if record_for_arch is not None:
            self._refuse_unsupported(self.serving_record(record_for_arch))
        gate = self.broker_gate
        if gate is None:
            blocked = self.leases.blocked_for(model_id)
        else:
            with gate.placing(model_id, self._effective_priority(model_id), "jit"):
                blocked = self.leases.blocked_for(model_id)
        if not blocked:
            return
        record = self.registry.resolve(model_id)
        forced = set(record.settings.device_override or ()) if record is not None else set()
        if forced:
            if not forced & set(blocked):
                return
            candidates: set[int] = forced & set(blocked)
        else:
            known = self._known_devices()
            if not known:
                return
            candidates = set(known)
            if not candidates <= set(blocked):
                return
        if forced:
            reason = (
                f"this model is not loaded and its saved device_override {sorted(forced)} "
                f"names CUDA {sorted(candidates)}, which is leased to someone else; an "
                f"override means all of those cards, so no on-demand load can succeed until "
                f"the lease ends -- clear the override (or save allowed_devices instead) to "
                f"let the planner place it elsewhere"
            )
        else:
            reason = (
                f"CUDA {sorted(candidates)} is leased to someone else and this model is not "
                f"loaded, so serving this request would need a card nobody is offering; "
                f"a lease is not a default to override, it is a promise to its holder"
            )
        rejected = LoadRejected(
            model_id=model_id,
            reason=reason,
            reason_code="gpu_leased",
            leases=[
                lease_view(lease)
                for lease in self.leases.all()
                if set(lease.devices) & set(blocked)
            ],
        )
        if gate is not None:
            if not rejected.leases:
                raise self._spoken_for(model_id)
            size = record.size_bytes if record is not None else None
            gate.hint_room(model_id, self._effective_priority(model_id), size)
        raise self._vram_error(rejected)

    # -- architecture preflight (D66) -------------------------------------

    def _arch_table_for(
        self, tag: str | None, memo: dict[Any, Any] | None
    ) -> tuple[Any, str | None]:
        """``(architecture table or None, resolved tag)`` for a load asking for ``tag``.

        Asked of the supervisor, which resolves the binary a spawn would run, so
        the answer is about that very build (the pin, else the active engine). A
        stand-in supervisor without the accessor -- tests, the catalog's
        throwaway objects -- answers "cannot tell", which never refuses.
        """
        if memo is not None and tag in memo:
            cached: tuple[Any, str | None] = memo[tag]
            return cached
        table: Any = None
        lookup = getattr(self.supervisor, "architecture_table", None)
        if lookup is not None:
            try:
                table = lookup(tag)
            except Exception as exc:  # noqa: BLE001 - "cannot tell" never refuses
                log.debug("architecture table unavailable", engine_tag=tag, error=str(exc))
                table = None
        resolved: str | None = tag
        resolver = getattr(self.supervisor, "resolved_engine_tag", None)
        if resolver is not None:
            try:
                resolved = resolver(tag) or tag
            except Exception:  # noqa: BLE001 - naming the build is never fatal
                resolved = tag
        result = (table, resolved)
        if memo is not None:
            memo[tag] = result
        return result

    def _scan_marker(self) -> float | None:
        """The registry's last scan time: a rescan forgets remembered rejections (D66)."""
        marker = getattr(self.registry, "last_scan_at", None)
        if callable(marker):  # a property on the real registry, a method on some doubles
            try:
                marker = marker()
            except Exception:  # noqa: BLE001 - bookkeeping only
                return None
        return float(marker) if isinstance(marker, int | float) else None

    def engine_choice(
        self, record: ModelRecord, memo: dict[Any, Any] | None = None
    ) -> EngineChoice:
        """Which build the next load of ``record`` uses, and why (D98).

        Without an engine library (tests, the catalog's throwaway objects) that is
        what it always was: the model's pin, else the default build.
        """
        pin = record.settings.engine_tag
        if self.engine_library is not None:
            try:
                return self.engine_library.choose(record, memo=memo)
            except Exception as exc:  # noqa: BLE001 - fall back to pin-or-default
                log.warning("engine choice failed", model_id=record.id, error=str(exc))
        if pin:
            return EngineChoice(pin, pin, "pin", "this model is pinned to it")
        return EngineChoice(None, None, "default", "it uses the default engine")

    def _expected_engine_tag(self, model_id: str) -> str | None:
        """The build a reload of ``model_id`` would land on; ``None`` = cannot tell."""
        record = self.registry.get(model_id) if self.engine_library is not None else None
        if record is not None:
            chosen = self.engine_choice(record).tag
            if chosen is not None:
                return chosen
        return self._active_engine_tag()

    def _engine_suggestion(
        self, record: ModelRecord, memo: dict[Any, Any] | None = None
    ) -> dict[str, Any] | None:
        if self.engine_library is None:
            return None
        try:
            return self.engine_library.suggestion(record, memo=memo)
        except Exception as exc:  # noqa: BLE001 - a hint must not replace the refusal
            log.debug("engine suggestion failed", model_id=record.id, error=str(exc))
            return None

    def arch_verdict(
        self, record: ModelRecord, *, memo: dict[Any, Any] | None = None
    ) -> ArchVerdict:
        """Can the build that would serve ``record`` load its architecture? (D66)

        The build is the one a spawn would use: the serving record's
        ``settings.engine_tag`` pin, else the active engine. ``False`` when that
        build's ``llama`` library does not name the architecture (``source:
        "binary"``), or when a launch of this model file on it already died of
        "unknown model architecture" / "unknown pre-tokenizer type" and nothing
        has changed since (``source: "runtime"``); ``True`` when the library
        names it; ``None`` when nothing can be told. ``memo`` (any dict, fresh
        per listing) shares the per-build lookups across the rows of one answer.
        """
        serving = self.serving_record(record)
        arch = serving.architecture
        if (not arch or arch == "unknown") and serving.meta is not None:
            arch = serving.meta.architecture
        pin = serving.settings.engine_tag
        table, tag = self._arch_table_for(self.engine_choice(serving, memo).tag, memo)
        known = table.knows(arch) if table is not None else None
        rejection = None
        if known is not False and len(self._arch_rejections):
            rejection = self._arch_rejections.lookup(
                serving.path,
                tag,
                engine_signature=table.signature if table is not None else None,
                scan_marker=self._scan_marker(),
            )
        if known is not False and rejection is None:
            return ArchVerdict(
                model_id=serving.id,
                architecture=arch,
                supported=known,
                engine_tag=tag,
                pinned=bool(pin),
            )
        active_tag: str | None = None
        active_known: bool | None = None
        if pin:
            active_table, active_tag = self._arch_table_for(None, memo)
            if rejection is not None and rejection.kind == "pre_tokenizer":
                active_known = None  # a library cannot answer for a pre-tokenizer
            elif active_table is not None:
                active_known = active_table.knows(rejection.name if rejection else arch)
        if rejection is not None:
            return ArchVerdict(
                model_id=serving.id,
                architecture=arch,
                supported=False,
                engine_tag=tag,
                pinned=bool(pin),
                source="runtime",
                rejected_kind=rejection.kind,
                rejected_name=rejection.name if rejection.name != arch else None,
                first_failed_at=rejection.first_failed_at,
                active_tag=active_tag,
                active_supports=active_known,
                suggestion=self._engine_suggestion(serving, memo),
            )
        return ArchVerdict(
            model_id=serving.id,
            architecture=arch,
            supported=False,
            engine_tag=tag,
            pinned=bool(pin),
            source="binary",
            active_tag=active_tag,
            active_supports=active_known,
            suggestion=self._engine_suggestion(serving, memo),
        )

    def arch_verdicts(self, records: Iterable[ModelRecord]) -> dict[str, ArchVerdict]:
        """:meth:`arch_verdict` for many records, each build looked up once."""
        memo: dict[Any, Any] = {}
        out: dict[str, ArchVerdict] = {}
        for record in records:
            try:
                out[record.id] = self.arch_verdict(record, memo=memo)
            except Exception as exc:  # noqa: BLE001 - a listing must survive one bad row
                log.debug("architecture verdict failed", model_id=record.id, error=str(exc))
        return out

    def unsupported_reason(self, record: ModelRecord) -> str | None:
        """A short reason this model cannot be loaded, or ``None`` (D66).

        ``None`` when it is loadable *or* when that cannot be told -- only a
        certain "no" earns a reason. The GUI's Chat tab disables Load on it and
        skips such models when it defaults to the newest download.
        """
        try:
            return self.arch_verdict(record).note()
        except Exception as exc:  # noqa: BLE001 - a display question, never an error
            log.debug("architecture verdict failed", model_id=record.id, error=str(exc))
            return None

    def load_support_fields(
        self, record: ModelRecord, *, memo: dict[Any, Any] | None = None
    ) -> dict[str, Any]:
        """What a listing row says about loading this model (D66).

        ``arch_supported`` (``true`` / ``false`` / ``null``) with ``arch_note``
        when false; for a certain no also ``engine_supported: false`` and
        ``unsupported_reason`` (the full refusal); and ``last_load_failure``
        whenever the last launch of this model died -- the failed instance is
        gone from the supervisor's table, so this is the only place it shows.
        """
        verdict = self.arch_verdict(record, memo=memo)
        fields = verdict.fields()
        if verdict.supported is False:
            fields["engine_supported"] = False
            fields["unsupported_reason"] = verdict.message()
        serving = self.serving_record(record)
        failure = self._last_load_failure.get(serving.id) or self._crash_failure(serving)
        if failure is not None:
            fields["last_load_failure"] = dict(failure)
        return fields

    def _crash_failure(self, record: ModelRecord) -> dict[str, Any] | None:
        """The ``last_load_failure`` of a model that came up and later crashed for good (D99).

        No load failed, so nothing was noted, and a listing read "unloaded" with
        no reason for a model the supervisor had stopped restarting.
        """
        instance = self.supervisor.get(record.id)
        if instance is None or instance.state != "failed":
            return None
        finder = getattr(self.supervisor, "last_failure", None)
        failure = finder(record.id) if finder is not None else None
        if failure is None:
            return None
        return {
            "at": failure.at,
            "code": ModelLoadError.code,
            "message": redact_paths(failure.summary)[:LOAD_FAILURE_MESSAGE_CHARS],
            "engine_tag": instance.resolved_engine_tag,
            **_listed_failure_fields(failure.exit_code, failure.next_step, failure.retried),
        }

    def forget_arch_rejections(self, tag: str | None = None, what: str = "") -> int:
        """Forget every remembered startup rejection (D66); the engine changed.

        Wired to ``EngineManager.on_engine_change``, so an install or an
        activation -- by the route, the GUI or boot -- gives every model a fresh
        verdict from the build that will actually serve it.
        """
        dropped = self._arch_rejections.clear()
        self._arch_skip_logged.clear()
        self._catalog_cache = None
        forget = getattr(self.supervisor, "forget_features", None)
        if callable(forget):
            forget()
        if self.engine_library is not None:
            self.engine_library.forget()
        if dropped:
            log.info(
                "forgot remembered architecture rejections",
                count=dropped,
                engine_tag=tag,
                reason=what or None,
            )
        return dropped

    def arch_check(self, model_id: str) -> None:
        """Raise the 400 a load of this model would meet on its architecture (D66).

        The streaming twin of the refusal every load path makes, like
        :meth:`lease_check`: a streaming request loads inside the SSE body, and a
        refusal that is certain before the ``200`` must be a real HTTP status,
        not an error frame. A model already serving is never refused -- no load
        is needed -- and an unknown id returns silently for the caller's own
        resolution to answer with its 404.
        """
        record = self.registry.resolve(model_id)
        if record is None:
            return
        self._refuse_unsupported(self.serving_record(record), skip_if_ready=True)

    def _refuse_unsupported(self, record: ModelRecord, *, skip_if_ready: bool = False) -> None:
        """Raise :class:`UnsupportedArchitectureError` when the verdict is a certain no.

        The one helper every side-effecting entry calls first (D66): ``load``,
        ``ensure_loaded``, ``load_recommended``/``plan_recommended``,
        ``plan_preview``, ``lease_check``, ``acquire_lease``, ``_load_locked``
        and the D41/D42 background passes. ``skip_if_ready`` is for paths that
        return a ready resident untouched: no child is launched, so nothing can
        fail. A forced reload passes ``False`` -- it launches, on whatever build
        a launch uses *now*.
        """
        if skip_if_ready:
            instance = self.supervisor.get(record.id)
            if instance is not None and instance.state == "ready":
                return
        self._refuse_unavailable_files(record)
        verdict = self.arch_verdict(record)
        if verdict.supported is False:
            raise verdict.error()
        self._refuse_oversized_template(record)

    @staticmethod
    def _refuse_unavailable_files(record: ModelRecord) -> None:
        """503 ``model_files_unavailable`` for a model whose drive is away (D100).

        Only a record the last scan marked ``stale`` is looked at. Launching it
        anyway evicted idle models to make room and then died on a missing file;
        this says which folder is gone before anything is touched. The file is
        checked now, so a drive that came back needs no rescan first.
        """
        if not record.stale:
            return
        try:
            if record.path.is_file():
                return
        except OSError:
            pass
        raise ModelLoadError(
            f"'{record.id}' cannot be loaded: its file is not reachable "
            f"({record.stale_reason or 'the last scan could not read it'})",
            code="model_files_unavailable",
            param="model",
            status_code=503,
            details={"model_id": record.id, "stale_reason": record.stale_reason},
        )

    @staticmethod
    def _refuse_oversized_template(record: ModelRecord) -> None:
        """400 ``chat_template_too_large`` before any launch of an outsized embedded template (D93).

        The engine compiles the GGUF's ``tokenizer.chat_template`` at load; a
        file that carries megabytes there is refused before a child is spawned,
        so nothing is loaded and the server is untouched. A
        ``settings.chat_template_file`` override replaces the embedded template
        and lifts the refusal.
        """
        size = oversized_embedded_template(record)
        if size is None:
            return
        raise BadRequestError(
            f"'{record.id}' embeds a {size}-byte chat template; the limit is "
            f"{MAX_TEMPLATE_BYTES} bytes, so it was not loaded. Set an override "
            "(settings.chat_template_file, or the MCP set_model_template tool) to load it "
            "with another template.",
            code="chat_template_too_large",
            param="model",
            details={"model": record.id, "template_bytes": size, "limit_bytes": MAX_TEMPLATE_BYTES},
        )

    def _arch_skip(self, record: ModelRecord, *, what: str) -> bool:
        """True when a background pass must leave ``record`` alone (D66).

        Logs one WARNING per model, build and name -- the pin reconciler sweeps
        every 15 s, and a refusal that cannot change until a build is installed
        is worth saying once, not 5,760 times a day.
        """
        try:
            verdict = self.arch_verdict(record)
        except Exception as exc:  # noqa: BLE001 - a background pass must not die here
            log.debug("architecture verdict failed", model_id=record.id, error=str(exc))
            return False
        if verdict.supported is not False:
            return False
        key = (verdict.model_id, verdict.engine_tag, verdict.rejected_name or verdict.architecture)
        if key not in self._arch_skip_logged:
            self._arch_skip_logged.add(key)
            log.warning(
                "unsupported architecture: not loading",
                model_id=verdict.model_id,
                architecture=verdict.architecture,
                engine_tag=verdict.engine_tag,
                source=verdict.source,
                by=what,
                detail=verdict.message(),
            )
        return True

    def _note_load_failure(self, record: ModelRecord, exc: StudioForgeError) -> None:
        """Keep the last launch failure where a listing can show it (D66).

        ``Supervisor.start`` drops a child that failed to start from its table,
        so without this ``GET /api/models`` reads ``state: stopped`` with no
        trace of why. The message's first line only, with absolute paths
        reduced to basenames (D55: the listing is open to anyone who can reach
        the port) -- the stderr tail is in the model's log and in the error
        that was returned to whoever asked.
        """
        lines = (exc.message or "").strip().splitlines()
        first = (lines[0] if lines else "").removesuffix(" Last output:")
        _table, tag = self._arch_table_for(self.engine_choice(record).tag, None)
        self._last_load_failure[record.id] = {
            "at": time.time(),
            "code": exc.code,
            "message": redact_paths(first)[:LOAD_FAILURE_MESSAGE_CHARS],
            "engine_tag": tag,
            **_listed_failure_fields(
                exc.details.get("exit_code"),
                exc.details.get("next_step"),
                bool(exc.details.get("retried")),
            ),
        }
        # The one line to look for in the log: the error a caller got is in
        # there too, but as thirty lines of output folded into one field, and
        # a load nobody waited for (a pin, a restore) left only a warning (D99).
        output = exc.details.get("relevant_output")
        if output:
            log.error(
                "model did not load",
                model_id=record.id,
                reason=first,
                output=output,
                engine_tag=tag,
            )

    def _raise_if_rejected_at_startup(self, record: ModelRecord, exc: ModelLoadError) -> None:
        """Turn a launch that died of "unknown architecture" into the typed refusal (D66).

        The belt and braces for whatever the library probe could not answer. Only
        the two "this build does not know this model" markers count -- never a
        missing file or a bad flag. The rejection is remembered against ``(model
        path, mtime, build tag)``, so the next load of it is refused before it
        holds, plans, leases, evicts or spawns -- until the file or the build
        changes, the library is rescanned, or the process restarts. Returns (and
        the caller re-raises the original) for any other failure.
        """
        stderr = exc.details.get("stderr") if isinstance(exc.details, dict) else None
        tail = [str(line) for line in stderr] if isinstance(stderr, list) else []
        found = startup_rejection(tail)
        if found is None:
            return
        kind, name = found
        table, tag = self._arch_table_for(self.engine_choice(record).tag, None)
        signature = file_signature(record.path)
        # Remembered against THIS file only when the rejection is its own: a
        # different architecture name, or a pre-tokenizer when a draft model
        # rode along, may be the draft's -- and detaching the draft (a settings
        # change, not a file change) must not leave the model refused.
        arch = record.architecture
        if (not arch or arch == "unknown") and record.meta is not None:
            arch = record.meta.architecture
        own = name == arch if kind == "architecture" else not record.settings.draft_model_id
        if signature is not None and own:
            # A file that cannot be stat'ed cannot be keyed; the refusal below
            # still stands for this request.
            self._arch_rejections.record(
                StartupRejection(
                    path=str(record.path),
                    mtime_ns=signature[0],
                    engine_tag=tag,
                    model_id=record.id,
                    kind=kind,
                    name=name,
                    architecture=arch,
                    engine_signature=table.signature if table is not None else None,
                    scan_marker=self._scan_marker(),
                )
            )
            # The catalog recommends by the verdict; a cached one would keep
            # recommending this model for another CACHE_TTL_S.
            self._catalog_cache = None
        log.warning(
            "the engine rejected the model at startup",
            model_id=record.id,
            engine_tag=tag,
            kind=kind,
            name=name,
            remembered=signature is not None and own,
        )
        verdict = self.arch_verdict(record)
        if verdict.supported is not False:
            # Not remembered (the file could not be stat'ed, or the name may be
            # a draft's): refuse this request with the same words, only.
            verdict = ArchVerdict(
                model_id=record.id,
                architecture=arch,
                supported=False,
                engine_tag=tag,
                pinned=bool(record.settings.engine_tag),
                source="runtime",
                rejected_kind=kind,
                rejected_name=name if name != arch else None,
                first_failed_at=time.time(),
                remembered=False,
            )
        error = verdict.error()
        error.details["stderr"] = tail
        raise error from exc

    def _refuse_if_held(self, model_id: str, *, priority: int) -> None:
        """503 anything a standing chat/agent load outranks (D46).

        While a tier-1 or tier-2 load is in flight -- gate wait included --
        new inference for worse-tier models and new worse-tier loads are
        refused so those models drain, become evictable, and stop competing
        with the load for bandwidth. Traffic for the loading model itself
        queues as always (LM Studio parity), and equal-or-better tiers pass.
        """
        if model_id in self._priority_holds:
            return
        hold = self._current_hold()
        if hold is None:
            return
        holder, hold_p = hold
        if priority <= hold_p:
            return
        raise ModelBusyError(
            f"a priority {hold_p} model ('{holder}') is loading; requests and "
            f"loads for lower-priority models are held off until it is serving "
            f"so it gets the cards and the bandwidth. Retry shortly.",
            # A distinct code beside the class's own (the ``benchmark_busy``
            # precedent): every other ModelBusyError means "wait for a
            # request to finish", this one means "wait for a load", and a
            # client that wants to tell them apart had only prose to match on.
            code="priority_hold",
            details={
                "busy": self.busy_snapshot(),
                "retry_after_s": BUSY_RETRY_AFTER_S,
                "priority_hold": {"model_id": holder, "priority": hold_p},
            },
        )

    async def ensure_loaded(
        self, name: str, *, source: str = "jit", priority: int | None = None
    ) -> tuple[ModelRecord, InstanceInfo]:
        """Resolve a model name and make sure it is serving, loading if needed.

        Concurrent callers for the same model all wait on one lock, so a burst
        of requests against a cold model produces exactly one llama-server
        start and every request is served once it is up -- queuing, never
        erroring, which is what LM Studio's JIT behaviour looks like to a
        client.

        The returned record is the one the caller *named* (a virtual model
        keeps its identity); the returned instance may belong to its base --
        use ``instance.model_id`` for anything that talks to the supervisor.

        A JIT load inherits the tier of the model's last explicit load (D46)
        or its standing ``settings.priority`` (D48), so the chat model
        reloading mid-conversation gets the chat tier's rights; and while a
        better-tier load is in flight, requests for worse-tier models are
        refused here with a 503 + Retry-After rather than served -- they must
        drain, not compete.

        Args:
            name: model id or alias.
            source: who asked, stamped on the instance and the log lines.
            priority: the tier the *request* claimed (D48). It gates this
                request's own admission verbatim -- a tier-1 turn is let
                through a hold a background turn would meet -- and it tiers the
                load this request triggers, but only *upwards*: the cold load
                runs at the BETTER of this tier and the model's standing one,
                so ``priority: 3`` on the chat model cannot park it at
                background for its whole residency. Omitted, the model's
                effective tier decides, which is every pre-D48 caller's
                behaviour. It deliberately does NOT re-tier the model: it is
                never written to the tier memo, and a model already serving is
                returned untouched -- one request may not restamp what
                everyone else's traffic runs at (only an explicit
                ``load``/``load_recommended`` does that).
        """
        await self._await_boot()
        record = self.registry.resolve(name)
        if record is None:
            raise ModelNotFoundError(name, known=self.registry.known_ids())
        serving = self.serving_record(record)
        # D66: a build that cannot load this architecture refuses here -- before
        # the hold, the gate, the planner and any eviction. A JIT client retrying
        # such a model used to re-plan (and evict for) every single request.
        self._refuse_unsupported(serving, skip_if_ready=True)
        requested = normalise_priority(priority)
        tier = requested if requested is not None else self._effective_priority(serving.id)
        self._refuse_if_held(serving.id, priority=tier)
        if self.broker_gate is not None:
            self.broker_gate.admit(serving.id, requested, self._effective_priority(serving.id))

        instance = self.supervisor.get(serving.id)
        if instance is not None and instance.state == "ready":
            self.registry.touch(record.id)
            return record, instance
        if serving.ephemeral:
            # D91: a lease instance loads with exactly its stored shape -- never
            # the default ladder -- and only while its lease stands.
            standing = self._standing_load_tier(serving.id, requested)
            instance = await self._load_instance(serving, source=source, priority=standing)
            self.registry.touch(record.id)
            return record, instance

        unloads = self._unload_marks.get(serving.id, 0)
        failed_before = self._shared_failures.get(serving.id)
        lock = await self._lock_for(serving.id)
        self._load_waiters[serving.id] = self._load_waiters.get(serving.id, 0) + 1
        try:
            async with lock:
                # Re-check: another waiter may have completed the load.
                instance = self.supervisor.get(serving.id)
                if instance is not None and instance.state == "ready":
                    self.registry.touch(record.id)
                    return record, instance
                if self._unload_marks.get(serving.id, 0) != unloads:
                    # Unloaded by somebody while this request queued behind the load:
                    # loading it now would undo that with a request older than it.
                    raise self._unloaded_while_queued(serving.id)
                failure = self._shared_failures.get(serving.id)
                if failure is not None and failure is not failed_before:
                    # The very load this request was waiting for did not start. Each
                    # of a burst used to try again in turn: minutes apiece, with
                    # every other model's load held up behind them.
                    shared = ModelLoadError(failure.message, details=dict(failure.details))
                    shared.failure = failure.failure
                    raise shared
                # Re-resolved under the lock: an explicit load that tiered this
                # model while we queued must not be undone by a JIT reload
                # cold-loading it at the stale background tier.
                standing = self._effective_priority(serving.id)
                # The LOAD's tier is the better of the two, never the request's
                # verbatim: a request may claim urgency for itself (that is
                # what ``requested`` gates admission with, above), but it may
                # not demote the model below what an explicit load or the saved
                # setting established (D48). Otherwise one background-tagged
                # turn cold-loads the chat model at tier 3 and it stays there
                # for its whole residency, with no path back.
                load_tier = standing if requested is None else min(requested, standing)
                if self.broker_gate is not None:
                    # A program that the policy knows by its label need not say its class (D112).
                    named = self.broker_gate.class_of(serving.id, requested, load_tier)
                    load_tier = min(load_tier, named)
                try:
                    instance = await self._load_locked(
                        serving,
                        source=source,
                        priority=load_tier,
                        hold=load_tier < PRIORITY_BACKGROUND,
                    )
                except ModelLoadError as exc:
                    if not exc.details.get("cancelled"):
                        self._shared_failures[serving.id] = exc
                    raise
                self.registry.touch(record.id)
                return record, instance
        finally:
            remaining = self._load_waiters.get(serving.id, 1) - 1
            if remaining <= 0:
                self._load_waiters.pop(serving.id, None)
                self._shared_failures.pop(serving.id, None)
                self._prune_lock(serving.id)
            else:
                self._load_waiters[serving.id] = remaining

    async def load(
        self,
        name: str,
        *,
        ctx_size: int | None = None,
        kv_cache_type: Any = None,
        kv_cache_type_v: Any = None,
        parallel: int | None = None,
        devices: Sequence[int] | None = None,
        allowed_devices: Sequence[int] | None = None,
        force: bool = False,
        source: str = "api",
        evict_busy: bool | None = None,
        allow_evict: bool | None = None,
        require_resident: bool = False,
        priority: int | None = None,
        hold_traffic: bool = True,
        enforce_parallel_cap: bool = True,
        kv_unified: bool = False,
        lease_id: str | None = None,
        caller: Caller | None = None,
        monitor: Any = None,
    ) -> InstanceInfo:
        """Explicit load (GUI/CLI/MCP); every argument is :meth:`_load_body`'s.

        ``monitor`` (D95) opts this run into the live monitor: ``True`` for
        checks and reports only, or a :class:`~studioforge.core.monitor.MonitorSpec`
        (``{"fixes": ["drop_slots"], ...}``) to let it act on its own. ``None``
        (the default) leaves any monitoring already on the model as it is;
        ``False`` turns it off.

        ``caller`` (D91) is who asked, for the routes that know: a base id from
        a caller holding its own instance of the model loads that instance; a
        load bound to a lease (``lease_id``) whose model another holder holds
        gives the lease its own copy ``<model>:<n>`` on its cards instead of
        moving, reloading or taking theirs; an unbound forced reload of
        another holder's model is a 409 ``instance_held`` unless the caller is
        an admin. A lease instance with no shape arguments loads with exactly
        its stored spec (:meth:`_load_instance`). ``None`` (in-process callers)
        changes nothing.
        """
        monitor_spec = self._monitor_spec(monitor)
        created: str | None = None
        shaped = any(
            value is not None
            for value in (
                ctx_size,
                parallel,
                kv_cache_type,
                kv_cache_type_v,
                devices,
                allowed_devices,
            )
        )
        if caller is not None or lease_id is not None:
            name, lease_id, created = self._retarget_load(
                name,
                caller=caller,
                lease_id=lease_id,
                force=force,
                launch={
                    "ctx_size": ctx_size,
                    "parallel": parallel,
                    "kv_cache_type": kv_cache_type,
                    "kv_cache_type_v": kv_cache_type_v,
                },
                devices=devices,
                what=f"to load '{name}'",
                shaped=shaped,
            )
        record = self.registry.resolve(name)
        ephemeral = record is not None and bool(getattr(record, "ephemeral", False))
        if ephemeral and record is not None:
            cards = set(record.settings.device_override or ())
            if devices is not None and cards and not {int(d) for d in devices} <= cards:
                if created is not None:
                    self._drop_instance(created, record.lease_id)
                raise BadRequestError(
                    f"devices {sorted(int(d) for d in devices)} reach outside instance "
                    f"'{record.id}', which runs on CUDA {sorted(cards)} (its lease's cards)",
                    param="devices",
                    details={"instance_devices": sorted(cards)},
                )
            shapeless = (
                ctx_size is None
                and parallel is None
                and kv_cache_type is None
                and kv_cache_type_v is None
                and devices is None
                and allowed_devices is None
                and not force
            )
            if shapeless or created is not None:
                try:
                    loaded = await self._load_instance(record, source=source, priority=priority)
                except BaseException:
                    if created is not None:
                        self._drop_instance(created, record.lease_id)
                    raise
                self._apply_monitor(loaded, monitor, monitor_spec)
                return loaded
        instance = await self._load_body(
            name,
            ctx_size=ctx_size,
            kv_cache_type=kv_cache_type,
            kv_cache_type_v=kv_cache_type_v,
            parallel=parallel,
            devices=devices,
            allowed_devices=allowed_devices,
            force=force,
            source=source,
            evict_busy=evict_busy,
            allow_evict=allow_evict,
            require_resident=require_resident,
            priority=priority,
            hold_traffic=hold_traffic,
            enforce_parallel_cap=enforce_parallel_cap,
            kv_unified=kv_unified,
            lease_id=lease_id,
        )
        if ephemeral:
            await self._settle_instance_load(instance, caller=caller, in_process_is_owner=False)
        self._apply_monitor(instance, monitor, monitor_spec)
        return instance

    def _monitor_spec(self, monitor: Any) -> MonitorSpec | None:
        """Validate a load's ``monitor`` before anything loads (a 400, never a
        half-done load), and refuse it while ``monitor.enabled`` is off."""
        if monitor is None or monitor is False:
            return None
        try:
            spec = parse_monitor_spec(monitor)
        except (ValueError, TypeError) as exc:
            raise BadRequestError(f"invalid monitor: {exc}", param="monitor") from exc
        if spec is not None and not self.config.monitor.enabled:
            raise BadRequestError(
                "the live monitor is switched off on this server (monitor.enabled: false)",
                param="monitor",
            )
        return spec

    def _apply_monitor(
        self, instance: InstanceInfo, monitor: Any, spec: MonitorSpec | None
    ) -> None:
        if spec is not None:
            self.monitor.enable(instance.model_id, spec)
        elif monitor is False:
            self.monitor.disable(instance.model_id)

    async def _settle_instance_load(
        self, instance: InstanceInfo, *, caller: Caller | None, in_process_is_owner: bool
    ) -> None:
        """After a load of a lease instance: still standing? whose shape to keep? (D91)

        A load that waited at the gate while the instance's lease ended spawned a
        child nothing owns any more: it is stopped and the call answers ``410
        instance_released``. Otherwise the shape it runs with becomes the stored
        restore spec -- but only for the owner's own loads: a caller that is the
        lease's holder, or (``in_process_is_owner``) the server's own lifecycle
        load of the instance. An admin reshaping someone else's copy does not
        rewrite what the holder's restart brings back, and neither does the
        inner plain load a load-recommended walk makes (the walk decides).
        """
        found = self.instance_of(instance.model_id)
        if found is None:
            with contextlib.suppress(Exception):
                await self.supervisor.stop(instance.model_id)
            raise self.instance_released_error(instance.model_id) or instance_not_found(
                instance.model_id
            )
        lease = found[0]
        if (caller is None and in_process_is_owner) or (
            caller is not None and claims(caller, lease, self.leases.all())
        ):
            self._remember_instance(instance)

    async def _load_body(
        self,
        name: str,
        *,
        ctx_size: int | None = None,
        kv_cache_type: Any = None,
        kv_cache_type_v: Any = None,
        parallel: int | None = None,
        devices: Sequence[int] | None = None,
        allowed_devices: Sequence[int] | None = None,
        force: bool = False,
        source: str = "api",
        evict_busy: bool | None = None,
        allow_evict: bool | None = None,
        require_resident: bool = False,
        priority: int | None = None,
        hold_traffic: bool = True,
        enforce_parallel_cap: bool = True,
        kv_unified: bool = False,
        lease_id: str | None = None,
    ) -> InstanceInfo:
        """Explicit load (GUI/CLI/MCP). ``force`` reloads an already-running model.

        A preset-only virtual model loads its *base* instance -- launching a
        second copy of the same weights because the user clicked Load on the
        persona rather than the base would defeat the sharing.

        A forced reload **plans before it unloads** (D30). The planner is told
        which instance is being replaced and credits its footprint back, so a
        reload that fits is spawned after the resident child is stopped, and a
        reload that is refused -- the args no longer fit, VRAM moved to
        ComfyUI, the engine is gone -- raises with the numbers while the model
        that was serving a moment ago goes on serving. The old order (stop,
        then plan) turned every refused reload into an outage.

        ``devices`` is a **one-shot placement for this load only** (D36): the
        catalog's per-hardware-mode rows carry one in their ``load_args``, so
        "run this on the two 5090s" is a load argument rather than a settings
        edit. It is applied as a ``device_override`` on a *copy* of the record
        -- the persisted settings are never touched, so the next load without
        it goes back to letting the planner choose. ``kv_cache_type_v``
        likewise, for the ladder's asymmetric rung (q8_0 K with a q4_0 V).

        ``allowed_devices`` is the other half of that pair (D59) and the two
        are mutually exclusive: ``devices`` says *use exactly these cards*,
        ``allowed_devices`` says *choose among these* and leaves the ranking,
        the split and the arithmetic to the planner. It is applied onto the
        same throwaway copy, as ``settings.allowed_devices``, so the existing
        soft-restriction path plans it and nothing is persisted. It only ever
        narrows: :meth:`_effective_allowed_devices` intersects it with the
        model's own ``allowed_devices``, a ``device_override`` it contradicts
        is a 400 rather than a silent win, and ``planner.excluded_devices`` and
        standing leases (D43) still remove cards afterwards -- naming a card
        never buys access to it.

        ``evict_busy`` is whether the eviction ladder may stop a model that is
        serving a request (D36). ``None`` (the default) follows ``force``: a
        caller who can see what they are interrupting and says ``force=true``
        means it. The two are separable because ``force`` also means "reload
        the running instance", and four callers need the reload without the
        licence to interrupt a stream -- ``load_recommended``, the parallel
        benchmark, the placement benchmark and the D42 rebalancer all pass
        ``evict_busy=False``. That licence is re-checked *at the gate*, not
        only here: the wait behind another load can be minutes, and a resident
        that picked up a request meanwhile is refused with ``retry_after_s``
        rather than stopped mid-stream.

        ``allow_evict`` is the planner's eviction policy for this one load;
        ``None`` keeps ``planner.on_insufficient``. The rebalancer passes
        ``False`` so the real move carries the same no-evict rule as its
        preview (D42). ``require_resident`` makes the load a pure relocation:
        if the instance it was meant to move is no longer ``ready`` when the
        gate opens (a TTL unload, a crash), nothing is loaded -- a move must
        never resurrect a model nobody asked for.

        ``parallel`` above the model's ``settings.max_parallel_cap`` is a 400
        naming both numbers (D48), not a clamp: D14's "an explicit value is
        honoured verbatim" and a stated per-model ceiling cannot both be
        satisfied, so the conflict is refused loudly rather than resolved
        silently in either direction. ``enforce_parallel_cap=False`` skips that
        refusal, and is for the internal callers that **replay a shape this
        server already launched** -- the priority restore, the rebalancer, the
        parallel benchmark's teardown -- rather than a user stating a count.
        Those three reproduce an existing instance's ``plan.parallel``, so a
        cap lowered under a running model would otherwise turn every one of
        them into a failure to put back what was there: the same tolerance the
        legacy settings-row hole already grants a plain JIT load.

        ``priority`` is the load's tier (D46): 1 the active chat model, 2 a
        dispatched agent, 3 (or ``None``) background. An explicit tier is
        remembered per model, so the next load of the same model -- a JIT
        reload included -- keeps it. A tier-1 or tier-2 load plans as if idle
        lower-tier residents were gone (they are displaced from the cards it
        picks, and the recently-active ones reloaded afterwards where they
        fit), jumps the load queue, and -- unless ``hold_traffic`` is
        ``False``, the internal callers' setting -- holds new worse-tier
        traffic off with a 503 while it is in flight.

        A ``force`` that spent its wait queued behind an *identical* ``force``
        folds instead of restarting a child seconds old (D50) -- see
        :meth:`_reload_already_done` for exactly when, and for the double-click
        that made it necessary.

        ``kv_unified`` launches the slots as ONE shared KV pool of
        ``ctx_size`` tokens rather than ``ctx_size`` each (D72). It is how
        :meth:`load_recommended` builds the pool it chose, and how the restore
        and the rebalancer (:func:`reload_settings`) put one back; it is not a
        field of the ``/load`` route.

        ``lease_id`` binds this load to a standing lease (D87, B.6): the model
        is named in the lease (so it may be planned onto the lease's cards, no
        other model's ladder may stop it, and the release takes it down), and
        the lease's cards are the placement -- ``devices`` may name a subset of
        them, never another card. A resident standing off the lease's cards is
        reloaded onto them (never mid-stream unless ``force``). A failed load
        takes the binding back out. Whether the caller may use that lease is
        the route's check (D80).
        """
        validate_load_args(
            ctx_size=ctx_size,
            parallel=parallel,
            kv_cache_type=kv_cache_type,
            kv_cache_type_v=kv_cache_type_v,
            devices=list(devices) if devices is not None else None,
            allowed_devices=list(allowed_devices) if allowed_devices is not None else None,
            known_devices=self._known_devices(),
        )
        await self._await_boot()
        bound: GpuLease | None = None
        if lease_id is not None:
            bound, _joining = self.lease_for_binding(lease_id, name)
            self._lease_bounds_check(bound, devices=devices, allowed_devices=allowed_devices)
            if devices is None:
                devices = list(bound.devices)
        record = self.registry.resolve(name)
        if record is None:
            raise ModelNotFoundError(name, known=self.registry.known_ids())
        record = self.serving_record(record)
        if bound is not None and not force:
            # A resident somewhere else is not "already loaded" for a load bound
            # to these cards: it moves -- with the reload licence only, never
            # the licence to cut its streams (D36).
            resident = self.supervisor.get(record.id)
            if (
                resident is not None
                and resident.plan is not None
                and not {int(d) for d in resident.plan.devices} <= set(bound.devices)
            ):
                force = True
                if evict_busy is None:
                    evict_busy = False
        # D66, before anything is held, queued, planned or evicted. A ready
        # resident this call would hand back untouched is exempt; a forced
        # reload is not -- it launches on whatever build a launch uses now, and
        # a refusal here keeps the running child serving (the rebalancer, the
        # restore, the benchmarks and "activate + reload" all come through here).
        self._refuse_unsupported(record, skip_if_ready=not force)
        if devices is not None:
            record = record.model_copy(
                update={
                    "settings": record.settings.model_copy(
                        update={"device_override": [int(d) for d in devices]}
                    )
                }
            )
        narrowed = self._effective_allowed_devices(record, allowed_devices)
        if narrowed is not None:
            # Same copy-not-mutate rule as ``devices`` above (D36/D59): the
            # registry row is never touched, so the next load without the
            # argument goes back to whatever the model itself says.
            record = record.model_copy(
                update={
                    "settings": record.settings.model_copy(
                        update={"allowed_devices": sorted(narrowed)}
                    )
                }
            )
        # A stated ``max_parallel_cap`` is a hard ceiling since D48, not just
        # the estimator's bound: a request naming more slots is refused rather
        # than clamped, because D14 promises an explicit value is honoured
        # verbatim and honouring-a-smaller-number is the one thing that must
        # not happen quietly. Only the REQUEST argument is checked -- a legacy
        # settings row whose own ``parallel`` sits above a cap added later must
        # not brick this model's JIT loads (that hole is documented in D48;
        # the settings save path refuses new ones) -- and neither must a
        # server-side replay of a shape already running, which is what
        # ``enforce_parallel_cap=False`` is for.
        cap = record.settings.max_parallel_cap
        if (
            enforce_parallel_cap
            and parallel is not None
            and cap is not None
            and int(parallel) > int(cap)
        ):
            raise BadRequestError(
                f"'{record.id}' caps its slot count at {int(cap)} "
                f"(settings.max_parallel_cap) and this load asked for {int(parallel)}. "
                f"Ask for {int(cap)} slots or fewer, or raise the cap in the model's "
                f"settings -- an explicit parallel is never silently clamped.",
                param="parallel",
                details={"max_parallel_cap": int(cap), "requested": int(parallel)},
            )
        tier = self._resolve_tier(record.id, priority)
        if hold_traffic:
            self._refuse_if_held(record.id, priority=tier)
        # An explicit tier is the caller saying what this model *is*; it is
        # remembered so a TTL unload and JIT reload keep it (D46) -- but only
        # once this load has succeeded (D66, review item 19). Written here, before
        # the lock, it re-tiered the model for a load the hold, the planner or
        # the engine then refused.
        explicit_tier = normalise_priority(priority) is not None
        hold = tier < PRIORITY_BACKGROUND and hold_traffic
        # The child we are about to queue behind, identified by its launch
        # number rather than by its identity: the per-model lock can be held for
        # minutes by a cold load, and what matters when we finally get in is
        # whether the resident is still the one this request was aimed at (D50).
        # Read before the lock on purpose -- after it, the answer is already the
        # outcome we are trying to detect.
        queued_behind = self.supervisor.get(record.id)
        seq_before = queued_behind.spawn_seq if queued_behind is not None else -1
        # B.6: named in the lease before the plan, so the planner lets it onto
        # the lease's cards; taken back out below if this load does not land.
        newly_bound = self.leases.bind_models(bound.id, [record.id]) if bound is not None else []
        unloads = self._unload_marks.get(record.id, 0)
        lock = await self._lock_for(record.id)
        self._load_waiters[record.id] = self._load_waiters.get(record.id, 0) + 1
        try:
            async with lock:
                existing = self.supervisor.get(record.id)
                reload_of: str | None = None
                if existing is not None and existing.state == "ready":
                    if not force:
                        if explicit_tier:
                            self._model_priority[record.id] = tier
                            self._retier_resident(record, existing, tier)
                        return existing
                    if self._reload_already_done(
                        existing,
                        seq_before,
                        ctx_size=ctx_size,
                        kv_cache_type=kv_cache_type,
                        kv_cache_type_v=kv_cache_type_v,
                        parallel=parallel,
                        devices=devices,
                        allowed_devices=allowed_devices,
                        kv_unified=kv_unified,
                    ):
                        if explicit_tier:
                            # The reload folds; the tier the caller stated does
                            # not. Same re-stamp the un-forced path does (D46).
                            self._model_priority[record.id] = tier
                            self._retier_resident(record, existing, tier)
                        log.info(
                            "forced_reload_coalesced",
                            model_id=record.id,
                            source=source,
                            spawn_seq=existing.spawn_seq,
                            spawn_seq_queued_behind=seq_before,
                            engine_tag=existing.resolved_engine_tag,
                        )
                        return existing
                    reload_of = record.id
                elif self._unload_marks.get(record.id, 0) != unloads:
                    # The same as for a request that queued here (D99).
                    raise self._unloaded_while_queued(record.id)
                instance = await self._load_locked(
                    record,
                    ctx_size=ctx_size,
                    kv_cache_type=kv_cache_type,
                    kv_cache_type_v=kv_cache_type_v,
                    parallel=parallel,
                    reload_of=reload_of,
                    force=force,
                    source=source,
                    evict_busy=force if evict_busy is None else evict_busy,
                    allow_evict=allow_evict,
                    require_resident=require_resident,
                    priority=tier,
                    hold=hold,
                    kv_unified=kv_unified,
                )
                if explicit_tier:
                    self._model_priority[record.id] = tier
                return instance
        except BaseException:
            if bound is not None and newly_bound:
                self.leases.unbind_models(bound.id, newly_bound)
            raise
        finally:
            # The same waiter bookkeeping ensure_loaded keeps: without it,
            # _prune_lock can discard a lock this call is queued on, and two
            # tasks end up inside _load_locked for one model -- the first
            # finisher then pops the second's hold mid-load.
            remaining = self._load_waiters.get(record.id, 1) - 1
            if remaining <= 0:
                self._load_waiters.pop(record.id, None)
                self._shared_failures.pop(record.id, None)
                self._prune_lock(record.id)
            else:
                self._load_waiters[record.id] = remaining

    def _active_engine_tag(self) -> str | None:
        """The engine build a load that pins nothing would launch with (D50).

        Asked of the supervisor, which already owns the engine resolution this
        package injects, rather than of an engine manager core is not allowed to
        know about. ``None`` means "cannot be established" -- no engine
        installed, an unreadable ``active.json``, a supervisor double that does
        not answer the question -- and every caller reads ``None`` as *cannot
        prove this child is current*. That direction reloads rather than skips,
        because a redundant reload costs half a minute and a missed one leaves a
        superseded engine serving.
        """
        resolver = getattr(self.supervisor, "active_engine_tag", None)
        if resolver is None:
            return None
        try:
            tag = resolver()
        except Exception as exc:  # noqa: BLE001 - naming the engine is never fatal
            log.debug("active engine tag unavailable", error=str(exc))
            return None
        return str(tag) if tag else None

    def _effective_allowed_devices(
        self, record: ModelRecord, allowed_devices: Sequence[int] | None
    ) -> frozenset[int] | None:
        """What a one-shot ``allowed_devices`` really leaves to choose among (D59).

        ``None`` when the request named none -- the whole feature is off, and
        every caller below this line behaves exactly as it did before.

        Otherwise the rule is *narrow, never widen*, and it is a rule rather
        than a preference: this parameter exists so a tenant can keep a load
        off a card, and a one-shot that could open a card some persisted
        setting had closed would be a way for any client to overrule the
        operator by asking nicely. So the persisted ``allowed_devices`` is
        intersected, and the two contradictions are refused with the numbers
        instead of resolved in either direction -- a ``device_override``
        outranks every allow-list (planner.py, D53's forced-set reasoning), so
        a request that excludes a card the override names cannot be honoured at
        all, and silently honouring the override would put the load on exactly
        the card the caller asked it to avoid. ``planner.excluded_devices`` and
        standing leases are *not* consulted here: they narrow further, later,
        in the planner, and a set emptied by them is a 507 with the lease named
        (D43/D53), not a 400 -- it is a fact about right now, not about the
        request.
        """
        if allowed_devices is None:
            return None
        asked = {int(d) for d in allowed_devices}
        forced = {int(d) for d in record.settings.device_override or ()}
        outside = sorted(forced - asked)
        if outside:
            raise BadRequestError(
                f"'{record.id}' pins settings.device_override to CUDA {sorted(forced)}, and "
                f"this request's allowed_devices {sorted(asked)} excludes CUDA {outside}. A "
                f"device_override outranks every allow-list, so both cannot hold -- and "
                f"honouring the override quietly would place this load on exactly the card "
                f"the request asked it to avoid. Widen allowed_devices, or clear the model's "
                f"device_override.",
                param="allowed_devices",
                details={
                    "device_override": sorted(forced),
                    "allowed_devices": sorted(asked),
                    "excluded_by_request": outside,
                },
            )
        persisted = record.settings.allowed_devices
        if persisted is None:
            return frozenset(asked)
        narrowed = asked & {int(d) for d in persisted}
        if not narrowed:
            raise BadRequestError(
                f"'{record.id}' restricts settings.allowed_devices to CUDA "
                f"{sorted(int(d) for d in persisted)}, and this request's allowed_devices "
                f"{sorted(asked)} shares no card with it. A one-shot allowed_devices narrows "
                f"the model's own setting, never widens it, so there is nothing left to "
                f"choose among. Ask for a card the model is allowed to use, or widen the "
                f"model's setting.",
                param="allowed_devices",
                details={
                    "settings_allowed_devices": sorted(int(d) for d in persisted),
                    "allowed_devices": sorted(asked),
                },
            )
        return frozenset(narrowed)

    def _reload_already_done(
        self,
        instance: InstanceInfo,
        seq_before: int,
        *,
        ctx_size: int | None,
        kv_cache_type: Any,
        kv_cache_type_v: Any,
        parallel: int | None,
        devices: Sequence[int] | None,
        allowed_devices: Sequence[int] | None = None,
        kv_unified: bool = False,
    ) -> bool:
        """Did somebody already do the forced reload this call queued for? (D50)

        The failure it exists to prevent, from the 2026-08-30 log review: the
        GUI's "activate + reload" button fired twice 118 ms apart -- one
        double-click -- and each run force-reloaded every resident. Both models
        were therefore reloaded twice back to back, ~31 seconds of pure churn,
        and a 37 GB model was killed 3.6 seconds after it finished becoming
        ready. Nothing about the second round was *wrong*: it faithfully
        restarted a child that had just been restarted, because nothing in the
        stack could tell it that.

        ``spawn_seq`` can. The caller notes the resident's launch number before
        it starts queueing for the per-model lock; if the child holding the
        model when it finally gets in carries a HIGHER one, that child is not
        the one this request was aimed at -- somebody replaced it while we
        waited, and the restart has already happened.

        Everything below that clause is about never folding a reload that would
        have done something *different*:

        * The instance must be ``ready``. A ``failed`` or ``unloading`` child
          has not been reloaded, it has died, and that still needs fixing.
        * No explicit tuning argument may be present. ``ctx_size``,
          ``kv_cache_type``, ``kv_cache_type_v``, ``parallel``, ``devices`` and
          ``allowed_devices`` (D59) each make this load a different shape from
          the one that just ran, so it is not a duplicate of anything. The last
          one is in the list because the resident it would fold onto may be
          sitting on exactly the card the request asked to keep off.
          That test also excludes, for free,
          every internal caller that replays a placement -- the D42 rebalancer
          and the D46 restore both pass ``devices`` -- so a fold can never
          quietly cancel a move. ``kv_unified`` (D72) counts too: a shared
          pool is a shape of its own.
        * The child must already be on the active engine. An engine activation
          is precisely the reload that must never be swallowed: skipping it
          leaves a superseded build serving, which is a worse version of the bug
          this decision exists to fix. An unknown tag on either side is not a
          match.

        What this deliberately is not is a rate limiter. Two *deliberate*
        identical restarts cannot be issued closer together than one child
        restart takes to finish -- a human clicking twice, an agent retrying a
        call it believed had failed, both land inside that window and both mean
        one restart -- so a genuine "reload it again, I mean it" always arrives
        after the sequence number it is compared against has stopped moving, and
        always runs.
        """
        if instance.state != "ready" or instance.spawn_seq <= seq_before:
            return False
        if kv_unified or any(
            arg is not None
            for arg in (
                ctx_size,
                kv_cache_type,
                kv_cache_type_v,
                parallel,
                devices,
                allowed_devices,
            )
        ):
            return False
        expected = self._expected_engine_tag(instance.model_id)
        return expected is not None and instance.resolved_engine_tag == expected

    async def reload_resident(
        self, *, only_stale_engine: bool = False, source: str
    ) -> dict[str, Any]:
        """Recycle every resident llama-server child, keeping the API up.

        The single implementation of that operation. It existed twice before
        D50 -- inline in the GUI's "activate + reload" button and again in
        ``POST /api/restart/backend`` -- with different failure semantics, and
        the copy that fired twice on 2026-08-30 was the GUI's.

        The per-model try/except is the point of the loop, not defensive
        padding: a resident that no longer fits, or whose file has been moved,
        must not stop the other residents being moved onto the new engine. Those
        come back named in ``failed`` and the caller decides what it is worth.

        ``only_stale_engine=True`` is what "activate + reload" passes, and it is
        the thing that makes engine activation IDEMPOTENT. A child already
        running the active build has nothing to gain from a restart, so it is
        skipped and the reason is logged. Run the same request twice and the
        second run finds every child current and restarts nothing -- which is
        what a double-clicked button should cost. Without it the second run is a
        full second round of minute-long reloads over models that were correct
        already.

        Children still ``loading`` are skipped under either flag: their spawn
        resolves the active engine on the way through, so they are already
        becoming what a reload would make them, and force-reloading a load in
        flight is how one click becomes two cold loads of the same weights.

        An active engine that cannot be established reports ``active_engine:
        null`` and skips nobody -- see :meth:`_active_engine_tag` for why that
        is the safe direction.
        """
        active = self._active_engine_tag()
        restarted: list[str] = []
        skipped: list[dict[str, Any]] = []
        failed: list[dict[str, str]] = []
        # Snapshot first: each load below stops and respawns a child, which
        # mutates the supervisor's table underneath a live iteration.
        for instance in list(self.supervisor.list()):
            model_id = instance.model_id
            reason: str | None = None
            if instance.state == "loading":
                reason = "loading"
            elif instance.state != "ready":
                continue
            elif only_stale_engine:
                # Each model's own build (D98): one pinned elsewhere is not stale
                # because the default changed, and reloading it would change nothing.
                expected = self._expected_engine_tag(model_id)
                if expected is not None and instance.resolved_engine_tag == expected:
                    reason = (
                        "already on the active engine"
                        if expected == active
                        else f"already on its own engine {expected}"
                    )
            if reason is not None:
                skipped.append(
                    {
                        "model_id": model_id,
                        "engine_tag": instance.resolved_engine_tag,
                        "reason": reason,
                    }
                )
                log.info(
                    "reload_resident_skipped",
                    model_id=model_id,
                    reason=reason,
                    engine_tag=instance.resolved_engine_tag,
                    active_engine=active,
                    source=source,
                )
                continue
            try:
                await self.load(model_id, force=True, source=source)
                restarted.append(model_id)
            except Exception as exc:  # noqa: BLE001 - one model's failure is not the others'
                log.warning("could not restart model", model_id=model_id, error=str(exc))
                failed.append({"model_id": model_id, "error": str(exc)})
        return {
            "restarted": restarted,
            "skipped": skipped,
            "failed": failed,
            "count": len(restarted),
            "active_engine": active,
        }

    #: Contexts the "Load recommended" buttons offer, and the ones the MCP
    #: docstring names. Not a limit -- any integer up to the trained window is
    #: accepted -- but these four are what an agent asks for in practice, and
    #: naming them turns "how much context can I have" into a button.
    RECOMMENDED_CTX_TIERS: tuple[int, ...] = (65536, 131072, 262144, 524288)

    async def load_recommended(
        self,
        name: str,
        ctx_size: int,
        *,
        prefer_modes: Sequence[str] | None = None,
        kv_min: str | None = None,
        max_slots: int | None = None,
        allowed_devices: Sequence[int] | None = None,
        persist: bool = False,
        source: str = "api",
        priority: int | None = None,
        min_slots: int | None = None,
        kv_unified: bool | None = None,
        lease_id: str | None = None,
        caller: Caller | None = None,
    ) -> InstanceInfo:
        """Load at exactly ``ctx_size`` per slot (see :meth:`_load_recommended_body`).

        ``caller`` (D91) routes it as :meth:`load` does: the caller's own
        instance of the model, a copy for a lease whose model another holder
        holds, and a 409 ``instance_held`` for an unbound call that would reload
        another holder's resident at a different shape (admins excepted).
        """
        created: str | None = None
        if caller is not None or lease_id is not None:
            name, lease_id, created = self._retarget_load(
                name,
                caller=caller,
                lease_id=lease_id,
                force=False,
                launch={"ctx_size": ctx_size, "min_slots": min_slots, "max_slots": max_slots},
                devices=None,
                what=f"to load '{name}'",
                shaped=True,
            )
            if created is None and lease_id is None and caller is not None and not caller.admin:
                self._refuse_reshaping_held(
                    name, caller, ctx_size=ctx_size, min_slots=min_slots, max_slots=max_slots
                )
        target = self.registry.resolve(name)
        if persist and target is not None and getattr(target, "ephemeral", False):
            if created is not None:
                self._drop_instance(created, target.lease_id)
            raise BadRequestError(
                f"persist writes a model's saved settings, and '{target.id}' is an instance of "
                f"lease {target.lease_id} with none of its own: its shape is stored with the "
                f"lease. Drop persist, or persist on the base model '{target.base_model_id}'.",
                param="persist",
            )
        try:
            instance = await self._load_recommended_body(
                name,
                ctx_size,
                prefer_modes=prefer_modes,
                kv_min=kv_min,
                max_slots=max_slots,
                allowed_devices=allowed_devices,
                persist=persist,
                source=source,
                priority=priority,
                min_slots=min_slots,
                kv_unified=kv_unified,
                lease_id=lease_id,
            )
        except BaseException:
            if created is not None:
                record = self.registry.get(created)
                self._drop_instance(created, record.lease_id if record is not None else None)
            raise
        loaded_record = self.registry.get(instance.model_id)
        if (loaded_record is not None and getattr(loaded_record, "ephemeral", False)) or (
            target is not None and getattr(target, "ephemeral", False)
        ):
            await self._settle_instance_load(instance, caller=caller, in_process_is_owner=True)
        return instance

    def _refuse_reshaping_held(
        self,
        name: str,
        caller: Caller,
        *,
        ctx_size: int,
        min_slots: int | None,
        max_slots: int | None,
    ) -> None:
        """409 when an unbound load-recommended would reload another holder's resident (D91)."""
        record = self.registry.resolve(name)
        if record is None or getattr(record, "ephemeral", False):
            return
        serving = self.serving_record(record)
        resident = self.supervisor.get(serving.id)
        if resident is None or resident.plan is None:
            return
        plan = resident.plan
        same = int(plan.ctx_per_slot or plan.ctx_size) == int(ctx_size) and (
            (min_slots is None or int(plan.parallel) >= int(min_slots))
            and (max_slots is None or int(plan.parallel) <= int(max_slots))
        )
        if same:
            return
        held = self._held_by_other(serving.id, caller=caller)
        if held is not None:
            other, clients = held
            raise instance_held(serving.id, other, clients=clients, what=f"to reload '{name}'")

    async def _load_recommended_body(
        self,
        name: str,
        ctx_size: int,
        *,
        prefer_modes: Sequence[str] | None = None,
        kv_min: str | None = None,
        max_slots: int | None = None,
        allowed_devices: Sequence[int] | None = None,
        persist: bool = False,
        source: str = "api",
        priority: int | None = None,
        min_slots: int | None = None,
        kv_unified: bool | None = None,
        lease_id: str | None = None,
    ) -> InstanceInfo:
        """Load at **exactly** ``ctx_size`` per slot, letting the server pick the rest.

        The user's sentence this exists for: *"so it can simply specify the
        model and context needed, and the server works the rest, or returns an
        error if it can't load the requested context for some reason"*.

        So the caller names two things and nothing else. This walks the hardware
        modes in headline order (``dual_5090`` -> ``dual_3090`` -> ``all_gpus``
        -> ``single_5090`` on this rig, or ``prefer_modes``) and for each asks
        the planner for that exact context per slot under the quality-first KV
        ladder (D36: f16 -> q8_0/q8_0 -> q8_0 K + q4_0 V, never a q4_0 K) with
        ``parallel = recommended_parallel``. The first mode that fits **now**
        wins; if none does, the same walk runs with eviction of **idle** models
        allowed -- never a busy one (D36) -- and only then does it refuse.

        **The model's saved placement is honoured as ``/load`` honours it**
        (D76). A saved ``settings.device_override`` is the placement: the walk
        offers that exact device set alone (its key is the matching hardware
        mode's, else ``device_override``) and the plan's notes say so. A saved
        ``settings.allowed_devices`` bounds every mode, intersected with this
        call's ``allowed_devices`` when it names one. Before D76 every mode
        replaced both, so the path ClawChat loads through could put a model
        pinned to three cards on the fourth.

        **This is the one load path that is strict about context.** Everywhere
        else, a context that does not fit steps down a ladder (D14) because a
        roomier window is a nicety. Here the window is the request: an agent
        that asked for 262144 because its transcript is 200k long is not helped
        by silently getting 131072 and discovering it mid-conversation. So the
        refusal is structured and says, per mode, the largest context that
        *would* work and what is in the way.

        Args:
            name: model id or alias.
            ctx_size: tokens per slot, exactly. Above the model's
                ``n_ctx_train`` this is a 400 rather than an attempt -- serving
                past the trained window needs RoPE scaling and quietly degrades
                quality (D14), so it is refused with the number that would work.
            prefer_modes: hardware-mode keys to try, in this order, instead of
                the headline order. An unknown key is a 400 naming the ones this
                box has.
            kv_min: the lowest KV cache quality to accept -- ``"f16"`` means "do
                not quantize the cache to reach this window at all". Omitted,
                the full quality-first ladder is available.
            max_slots: ceiling on the slot count this call may choose. The
                estimator's answer is what a placement *could* sustain; a
                caller that knows it has three bots wanting one window each
                does not want the other five slots' KV cache priced in. Must
                be >= 1. Omitted, the estimator's own number stands. It caps
                the count the descent loop then verifies, so the winning plan
                really is planned at the capped slots rather than planned
                larger and launched smaller.
            allowed_devices: the cards this walk may use, for this call only
                (D59). Not a placement -- the mode walk still chooses, and
                still refuses honestly when nothing fits. It is applied where
                ``planner.excluded_devices`` is applied, as a narrowing of the
                card set :func:`placements.hardware_modes` builds the modes
                from, because every mode is planned as a ``device_override``
                copy of the record and an override is the one thing that beats
                an allow-list -- the same reason WP22 had to filter exclusions
                there rather than later. So the modes offered are the real ones
                over the permitted cards, ``prefer_mode`` names one of those,
                and a card outside the set is unreachable rather than merely
                unpreferred. Narrows only: it is intersected with the model's
                own ``settings.allowed_devices`` and contradicts a
                ``device_override`` loudly (a 400 naming the excluded card),
                exactly as in :meth:`load`.
            persist: write the *resolved* profile -- context per slot, both KV
                cache types and the slot count -- into the model's saved
                settings once the load succeeds, so the next plain load (a JIT
                reload included) reproduces it. ``settings.priority`` is
                written only when this call named a ``priority`` of its own:
                the resolved tier can come from the in-memory memo (what some
                other client is doing right now) or be a materialised
                background default, and neither is a standing decision this
                caller made. Omitted, whatever tier the row already had is
                left alone. The trade: it freezes
                the KV ladder and the slot estimator for this model, which
                then stop responding to a changed machine; clear the fields
                (``PATCH /api/models/{id}/settings`` with nulls) to hand the
                decision back. Devices are deliberately not persisted -- a
                placement is a one-shot load argument (D36). Refused for a
                preset-only virtual model (it would rewrite the base and every
                persona) and while the model is being benchmarked.
            source: who asked, stamped on the instance and the log lines (D36).
            priority: the load's tier (D46): 1 the active chat model, 2 a
                dispatched agent, 3 (or omitted) background. A tier-1/2 load
                walks the modes with eviction of worse-tier idle models allowed
                from the first round, so the best mode wins even when
                background models must be displaced for it; the recently
                active ones are reloaded afterwards where they fit.
            min_slots: the fewest slots this load may have (D72). The walk
                sizes the slot count as always and raises it to this floor;
                the fit, the KV rung and the refusal are all judged AT the
                floor, so a mode that only reaches the window with fewer slots
                is refused with the largest context the floor fits in
                (``max_ctx_that_fits``) and the most slots that fit
                (``max_parallel_that_fits``) rather than loaded short. Must be
                within ``max_slots`` and the model's ``max_parallel_cap``.
            kv_unified: ``True`` loads the slots as ONE shared KV pool of
                ``ctx_size`` tokens (D72): ``--ctx-size ctx_size --parallel N
                --kv-unified``, each slot may use the whole pool, and the pool
                costs one slot of ``ctx_size`` plus each extra slot's sliding
                window and recurrent state -- where partitioned slots cost
                ``ctx_size`` of KV each. ``False`` or omitted keeps partitioned
                slots of ``ctx_size`` each. The "already exactly that" answer
                compares the pool shape when the caller names one (a resident
                pool is not "exactly" a partitioned ask, nor the reverse), and
                ``persist`` is refused with it: the saved ``kv_unified``
                setting keeps ``ctx_size`` per slot, so a later plain load
                would build a pool as many times larger as there are slots.
            lease_id: bind this load to a standing lease (D87, B.6): the model
                is named in it and the walk offers the lease's cards alone,
                over a saved ``device_override`` too. Without it, a lease that
                already names the model does the same unless the model saves a
                ``device_override`` (which wins, as on ``/load``) -- the
                holder's load lands on its own cards (A-2), never on the
                headline mode while the leased cards sit empty.
        """
        _validate_recommended_args(
            ctx_size=ctx_size,
            max_slots=max_slots,
            allowed_devices=allowed_devices,
            known_devices=self._known_devices(),
            min_slots=min_slots,
            kv_unified=kv_unified,
        )
        await self._await_boot()
        prep = self._recommended_prep(
            name,
            ctx_size,
            allowed_devices=allowed_devices,
            persist=persist,
            priority=priority,
            min_slots=min_slots,
            kv_unified=kv_unified,
            lease_id=lease_id,
        )
        record = prep.record
        prefer_modes = self._lease_prefer_modes(prep, prefer_modes)
        self._refuse_if_held(record.id, priority=prep.tier)
        # Same rule as load(): an explicit tier is remembered only once the
        # load has succeeded (D46; D66 review item 19) -- the already-loaded
        # branch below writes it, and the inner load() writes it on success.

        hold = prep.tier < PRIORITY_BACKGROUND
        # B.6: named before the walk, so the walk's planner lets it onto the
        # lease's cards; taken back out if nothing lands.
        newly_bound = (
            self.leases.bind_models(prep.lease.id, [record.id])
            if lease_id is not None and prep.lease is not None
            else []
        )
        try:
            # Two passes, and only a lease granted between the walk and the
            # load can use the second: the walk plans against the lease book
            # (D64), so the only way its own choice meets a lease at commit is a
            # lease acquired in the moments between. Walking again sees it and
            # takes the next mode -- the fallback the 2026-09-12 incident never
            # got, where the same refused placement was retried for 7 minutes.
            for walk_pass in (1, 2):
                if hold:
                    # D46: the hold must span the mode walk too, not only the
                    # final load -- otherwise a worse-tier load can take the D29
                    # gate while this one is still choosing its placement. The
                    # inner self.load() re-registers the same key and pops it
                    # (so a second pass re-arms it); the outer pop is the
                    # backstop for every refusal path out of the walk.
                    self._priority_holds[record.id] = prep.tier
                decision = self._lease_bound_decision(
                    prep,
                    self._decide_recommended(
                        prep, prefer_modes=prefer_modes, kv_min=kv_min, max_slots=max_slots
                    ),
                )
                if decision.refusal is not None:
                    raise decision.refusal
                resident = decision.resident
                if decision.already_loaded and resident is not None:
                    log.info(
                        "already loaded at the requested context",
                        model_id=record.id,
                        ctx_size=int(ctx_size),
                        devices=resident.plan.devices if resident.plan is not None else None,
                        source=source,
                    )
                    if prep.asked_tier is not None:
                        # The same re-tier load() does on its ready instance,
                        # and for the same reason -- so the two explicit load
                        # routes agree, and so the refresh_ttl inside the
                        # persist below prices the tier this call just asked
                        # for rather than the stale one still stamped on the
                        # child.
                        self._model_priority[record.id] = prep.tier
                        self._retier_resident(record, resident, prep.tier)
                    if persist:
                        # The caller asked for this profile to become the
                        # model's own; that it was already resident at it is
                        # not a reason to skip the write, or
                        # "load-recommended --persist" would be a no-op
                        # precisely when it is run twice.
                        self._persist_load_profile(record, resident, prep.asked_tier)
                    return resident

                winner = decision.winner
                assert winner is not None  # a decision is a refusal, a resident or a winner
                log.info(
                    "loading at the requested context",
                    model_id=record.id,
                    ctx_size=int(ctx_size),
                    mode=winner["mode"],
                    devices=winner["devices"],
                    kv_cache_type=winner["kv_cache_type"],
                    parallel=winner["parallel"],
                    kv_unified=bool(winner.get("kv_unified")),
                    evicting=winner["would_evict"],
                    skipped_for_leases=[a["mode"] for a in decision.lease_skipped],
                    source=source,
                )
                # force=True is the RELOAD half of force (the model may be
                # resident at another context); evict_busy=False keeps D36's
                # rule -- a model that is serving is never a candidate, and
                # this path has no override for that by design.
                try:
                    instance = await self.load(
                        record.id,
                        ctx_size=int(ctx_size),
                        kv_cache_type=winner["kv_cache_type"],
                        kv_cache_type_v=winner["kv_cache_type_v"],
                        parallel=winner["parallel"],
                        devices=winner["devices"],
                        force=True,
                        source=source,
                        evict_busy=False,
                        priority=prep.tier,
                        kv_unified=bool(winner.get("kv_unified")),
                    )
                except InsufficientVramError as exc:
                    if exc.code != "gpu_leased":
                        # D88 (B.5): the real load refused what the walk chose
                        # -- free VRAM moved, or a measurement landed in
                        # between. One fewer slot is re-walked once rather
                        # than failing a load that fits with it.
                        instance = await self._step_down_after_refusal(
                            prep,
                            winner,
                            exc,
                            prefer_modes=prefer_modes,
                            kv_min=kv_min,
                            source=source,
                            hold=hold,
                        )
                    elif walk_pass == 1:
                        log.info(
                            "the walk's placement was leased away before the load began; "
                            "walking again",
                            model_id=record.id,
                            mode=winner["mode"],
                            devices=winner["devices"],
                        )
                        continue
                    else:
                        raise self._walk_placement_leased(record, winner, exc) from exc
                if instance.plan is not None:
                    # The real load re-plans onto the chosen devices, so it
                    # knows nothing of the modes the walk passed over; say so
                    # on the plan the caller gets back, as the dry run does.
                    for note in decision.notes:
                        if note not in instance.plan.notes:
                            instance.plan.notes.append(note)
                if persist:
                    # After the load, not before: what gets written is what
                    # actually launched (instance.plan), never what the walk
                    # hoped for -- the two differ whenever the planner had to
                    # step down on the way in.
                    self._persist_load_profile(record, instance, prep.asked_tier)
                return instance
            raise AssertionError("unreachable: the second walk pass returns or raises")
        except BaseException:
            if newly_bound and prep.lease is not None:
                self.leases.unbind_models(prep.lease.id, newly_bound)
            raise
        finally:
            if hold:
                self._priority_holds.pop(record.id, None)

    async def plan_recommended(
        self,
        name: str,
        ctx_size: int,
        *,
        prefer_modes: Sequence[str] | None = None,
        kv_min: str | None = None,
        max_slots: int | None = None,
        allowed_devices: Sequence[int] | None = None,
        priority: int | None = None,
        min_slots: int | None = None,
        kv_unified: bool | None = None,
        lease_id: str | None = None,
    ) -> dict[str, Any]:
        """What :meth:`load_recommended` would do right now, without doing it (D64).

        The decision is :meth:`_decide_recommended` -- the very function the
        real call walks with -- over the same inputs, validated by the same
        helpers with the same 400s. Nothing is loaded, evicted, leased, held,
        re-tiered, remembered or persisted: the D46 admission hold and the
        per-model tier memo are the real call's side effects and are skipped
        here, so a dry run never refuses ``priority_hold`` (the real call may,
        for as long as a better-tier load is in flight).

        The answer is the fit or the refusal the real call would produce:
        ``fits: true`` with the mode, devices, context, KV types, slot count,
        ``evict_model_ids``, ``notes`` (the lease a walk routed around
        included) and ``estimate_bytes``; or ``fits: false`` with
        ``status_code`` and ``error`` -- exactly the body the real call would
        have answered with -- plus ``shortfall_bytes``, ``largest_term`` and
        ``max_ctx_that_fits`` lifted to the top.

        Since D88 the walk reads the same D51 history the real load applies
        (A-3), so ``estimate_bytes`` is what the load will reserve, and the
        body says how much room that leaves: ``needs_bytes``, ``usable_bytes``
        (after ``headroom_fraction``, with any eviction credit),
        ``usable_bytes_per_gpu``, ``margin_bytes``, ``observed_applied``,
        ``formula_bytes`` / ``observed_bytes`` when a measurement moved the
        estimate, ``max_parallel_that_fits`` and ``alternatives`` -- every slot
        count from the floor to the most that fit plus the first that does
        not, most first, each with ``fits``, ``needs_bytes``,
        ``usable_bytes`` and ``margin_bytes`` (negative: refused by that
        much). A refusal carries the closest mode's miss the same way, and its
        ``alternatives`` are the fewer-slot loads that do fit.

        ``min_slots`` and ``kv_unified`` (D72) are the real call's, with the
        same 400s; a fit reports ``kv_unified``, ``ctx_per_slot`` and
        ``ctx_total`` -- all three equal to ``ctx_size`` for a shared pool.

        The model's saved placement shapes the walk exactly as it shapes the
        real call's (D76): ``device_override`` echoes a saved override that
        pinned the walk to its one placement, ``allowed_devices`` is the bound
        every mode was built from (the call's, narrowed by the saved one, or
        the saved one alone), and ``notes`` say which, on a fit and a refusal.

        ``lease_id`` (D87, B.6) answers for the load bound to that lease: the
        model is counted as named in it for this one decision -- nothing is
        written to the book -- and the walk offers the lease's cards alone. A
        lease that already names the model shapes the answer the same way
        without it; either way ``lease_id``/``lease_devices`` say so.
        """
        _validate_recommended_args(
            ctx_size=ctx_size,
            max_slots=max_slots,
            allowed_devices=allowed_devices,
            known_devices=self._known_devices(),
            min_slots=min_slots,
            kv_unified=kv_unified,
        )
        await self._await_boot()
        prep = self._recommended_prep(
            name,
            ctx_size,
            allowed_devices=allowed_devices,
            persist=False,
            priority=priority,
            min_slots=min_slots,
            kv_unified=kv_unified,
            lease_id=lease_id,
        )
        prefer_modes = self._lease_prefer_modes(prep, prefer_modes)
        # The decision is synchronous, so naming the model for its length is
        # invisible to everything else on the loop -- and never persisted.
        with self.leases.provisionally_named(
            prep.lease.id if lease_id is not None and prep.lease is not None else None,
            prep.record.id,
        ):
            decision = self._lease_bound_decision(
                prep,
                self._decide_recommended(
                    prep, prefer_modes=prefer_modes, kv_min=kv_min, max_slots=max_slots
                ),
            )
        rendered = self._render_recommended_decision(decision)
        if prep.lease is not None:
            rendered["lease_id"] = prep.lease.id
            rendered["lease_devices"] = sorted(int(d) for d in prep.lease.devices)
        return rendered

    def _recommended_prep(
        self,
        name: str,
        ctx_size: int,
        *,
        allowed_devices: Sequence[int] | None,
        persist: bool,
        priority: int | None,
        min_slots: int | None = None,
        kv_unified: bool | None = None,
        lease_id: str | None = None,
    ) -> _RecommendedPrep:
        """Resolve the model and the call's own settings; raise the 400s/404 (D64).

        Pure: shared by the real call and the dry run, so both refuse a bad
        request with the same error before anything is planned.

        The lease placement (D87): with ``lease_id`` the lease's cards are the
        only placement (404/409 per :meth:`lease_for_binding`); without it, a
        lease that already names the model supplies its cards unless the model
        saves a ``device_override``. A call ``allowed_devices`` that excludes a
        card of that lease is a 400 naming both.
        """
        if persist and kv_unified:
            # Before the model is even resolved: nothing about which model it
            # is changes the answer (D72).
            raise BadRequestError(
                "persist cannot save a shared KV pool: the saved kv_unified setting keeps "
                "ctx_size PER SLOT, so the next plain load would build a pool as many "
                "times larger as there are slots. Send kv_unified without persist; a "
                "caller that wants the pool names it on every load-recommended call.",
                param="persist",
            )
        requested = self.registry.resolve(name)
        if requested is None:
            raise ModelNotFoundError(name, known=self.registry.known_ids())
        record = self.serving_record(requested)
        own = getattr(self.registry, "without_default_shape", None)
        if own is not None:
            record = own(record)  # D115: this call works the shape out itself
        cap = record.settings.max_parallel_cap
        if min_slots is not None and cap is not None and int(min_slots) > int(cap):
            # D48: a stated per-model ceiling is an answer, not advice, and an
            # explicit count above it is refused rather than clamped.
            raise BadRequestError(
                f"'{record.id}' caps its slot count at {int(cap)} "
                f"(settings.max_parallel_cap) and this load asked for at least "
                f"{int(min_slots)}. Ask for {int(cap)} slots or fewer, or raise the cap "
                f"in the model's settings.",
                param="min_slots",
                details={"max_parallel_cap": int(cap), "min_slots": int(min_slots)},
            )
        # D66: before the mode walk, the hold and any eviction -- and the dry
        # run refuses identically. A ready resident is exempt here because the
        # walk may hand it back as already loaded; a walk that reloads it goes
        # through load(force=True), which checks again before it plans.
        self._refuse_unsupported(record, skip_if_ready=True)
        # Before anything expensive, for the same reason ``persist`` is checked
        # here: a contradiction between this call and the model's saved
        # settings is knowable immediately, and a 400 the caller could have had
        # at once is worse the later it arrives (D59).
        narrowed = self._effective_allowed_devices(record, allowed_devices)
        if persist:
            # Checked before the load rather than after it: this walk can take
            # minutes, and a refusal the caller could have had immediately is
            # worse the later it arrives.
            self._refuse_unpersistable(requested, record)
        # The model's own saved placement, honoured the way /load honours it
        # (D76). A saved device_override IS the placement -- the walk offers
        # that set alone -- and a saved allowed_devices bounds every mode
        # whether or not this call named a bound of its own. Until D76 both
        # were replaced per mode, so this path alone could put a model on the
        # card its owner had kept it off.
        saved = record.settings
        saved_override = (
            tuple(int(d) for d in saved.device_override) if saved.device_override else None
        )
        saved_allowed = (
            frozenset(int(d) for d in saved.allowed_devices)
            if saved.allowed_devices is not None
            else None
        )
        # A-2: the lease's cards are this model's placement, the way /load's
        # lease profile makes them (D43) -- before D87 the walk treated a lease
        # only as a block for OTHERS, so the holder's own model went to the
        # headline mode while its leased cards sat empty.
        lease: GpuLease | None = None
        if lease_id is not None:
            lease, _joining = self.lease_for_binding(lease_id, name)
        elif saved_override is None:
            lease = self.leases.for_model(record.id)
        if lease is not None:
            cards = sorted(int(d) for d in lease.devices)
            if narrowed is not None and not set(cards) <= narrowed:
                raise BadRequestError(
                    f"'{record.id}' runs on the cards of lease {lease.id} (CUDA {cards}), and "
                    f"this call's allowed_devices {sorted(narrowed)} excludes CUDA "
                    f"{sorted(set(cards) - narrowed)}; a lease's cards are its models' "
                    f"placement. Widen allowed_devices to them, or release the lease.",
                    param="allowed_devices",
                    details={
                        "lease_id": lease.id,
                        "lease_devices": cards,
                        "allowed_devices": sorted(narrowed),
                    },
                )
            saved_override = tuple(cards)
        bound = narrowed if narrowed is not None else saved_allowed
        if narrowed is not None and saved_allowed is not None:
            bound_label = (
                "this call's allowed_devices, narrowed by the model's saved allowed_devices"
            )
        elif saved_allowed is not None:
            bound_label = "the model's saved allowed_devices"
        else:
            bound_label = "this call's allowed_devices"
        return _RecommendedPrep(
            record=record,
            ctx_size=int(ctx_size),
            narrowed=narrowed,
            asked_tier=normalise_priority(priority),
            tier=self._resolve_tier(record.id, priority),
            min_slots=int(min_slots) if min_slots is not None else None,
            kv_unified=kv_unified,
            saved_override=saved_override,
            bound=bound,
            bound_label=bound_label,
            lease=lease,
        )

    def _lease_prefer_modes(
        self, prep: _RecommendedPrep, prefer_modes: Sequence[str] | None
    ) -> Sequence[str] | None:
        """A ``prefer_mode`` on a lease-bound walk may only name the lease's own placement (D87)."""
        lease = prep.lease
        if lease is None or prefer_modes is None or prep.saved_override is None:
            return prefer_modes
        from studioforge.core import placements as placements_mod

        mode = placements_mod.saved_override_mode(
            list(self.planner.probe.list_gpus()), prep.saved_override
        )
        unknown = [key for key in prefer_modes if key != mode.key]
        if unknown:
            raise BadRequestError(
                f"unknown hardware mode(s) for this call: {', '.join(unknown)}. "
                f"'{prep.record.id}' runs on the cards of lease {lease.id} (CUDA "
                f"{list(prep.saved_override)}), so the only placement load-recommended walks is "
                f"'{mode.key}'; omit prefer_mode, or release the lease to choose among the "
                f"hardware modes",
                param="prefer_modes",
                details={"lease_id": lease.id, "modes": [mode.key]},
            )
        return prefer_modes

    @staticmethod
    def _lease_bound_decision(
        prep: _RecommendedPrep, decision: RecommendedDecision
    ) -> RecommendedDecision:
        """Tell a lease-bound walk as the lease's, not as a saved ``device_override`` (D87).

        The walk machinery describes a single-placement walk in D76's words
        ("the model's saved device_override"); for a lease that is the wrong
        setting to send a caller to, so the labels, the refusal sentence and
        the refusal details are re-worded here, in one place.
        """
        lease = prep.lease
        if lease is None:
            return decision
        theirs = f"lease {lease.id}'s cards"
        for attempt in decision.attempts:
            label = attempt.get("label")
            if isinstance(label, str):
                attempt["label"] = label.replace("the model's saved device_override", theirs)
        decision.saved_override = None
        refusal = decision.refusal
        if isinstance(refusal, InsufficientVramError):
            refusal.message = refusal.message.replace(
                "the placement its saved device_override names",
                f"the cards lease {lease.id} ({lease.holder}) holds for it",
            )
            refusal.details.pop("device_override", None)
            refusal.details["lease_id"] = lease.id
            refusal.details["lease_devices"] = sorted(int(d) for d in lease.devices)
        return decision

    @staticmethod
    def _saved_placement_notes(prep: _RecommendedPrep) -> list[str]:
        """What the model's saved placement did to the walk, in words (D76).

        Without a line the caller sees a placement that is not the headline
        mode -- or a refusal on fewer cards than the box has -- with no reason
        attached, and the reason is a setting it may never have read.
        """
        record = prep.record
        if prep.lease is not None and prep.saved_override is not None:
            lease = prep.lease
            return [
                f"'{record.id}' is named by lease {lease.id} ({lease.holder}) on CUDA "
                f"{list(prep.saved_override)}, so load-recommended walked those cards alone: a "
                f"lease's cards are its models' placement, as on /load. Release the lease to "
                f"let the walk choose among the hardware modes."
            ]
        if prep.saved_override is not None:
            return [
                f"'{record.id}' saves settings.device_override = CUDA "
                f"{list(prep.saved_override)}, so load-recommended walked that placement "
                f"alone, as /load and an on-demand load would: the hardware modes were not "
                f"considered. Clear the override to let the walk choose among them."
            ]
        saved_allowed = record.settings.allowed_devices
        if saved_allowed is not None and prep.bound is not None:
            return [
                f"'{record.id}' saves settings.allowed_devices = CUDA "
                f"{sorted(int(d) for d in saved_allowed)}, so every hardware mode was built "
                f"from CUDA {sorted(prep.bound)} only."
            ]
        return []

    def _decide_recommended(
        self,
        prep: _RecommendedPrep,
        *,
        prefer_modes: Sequence[str] | None,
        kv_min: str | None,
        max_slots: int | None,
    ) -> RecommendedDecision:
        """The ``load_recommended`` decision, with no side effects (D64).

        The one implementation of "which placement would this call take": the
        real call acts on it and ``GET /api/models/{id}/plan-recommended``
        reports it, so the two cannot diverge -- the 2026-09-12 incident was
        exactly two paths answering one question two ways. Request-shaped
        errors (400, 404, 502) raise; the answers a real call would turn into a
        503 or a 507 come back as ``refusal`` so a dry run can report them.
        """
        from studioforge.core import catalog as catalog_mod
        from studioforge.core import placements as placements_mod

        record = prep.record
        ctx_size = prep.ctx_size
        min_slots = prep.min_slots
        unified = bool(prep.kv_unified)
        decision = RecommendedDecision(
            record=record,
            ctx_size=ctx_size,
            tier=prep.tier,
            asked_tier=prep.asked_tier,
            narrowed=prep.narrowed,
            min_slots=min_slots,
            kv_unified=prep.kv_unified,
            saved_override=prep.saved_override,
            bound=prep.bound,
            placement_notes=self._saved_placement_notes(prep),
        )
        if record.meta is None:
            raise ModelLoadError(
                f"'{record.id}' has no readable GGUF metadata, so its trained context "
                f"window and KV geometry are unknown and a load at an exact context "
                f"cannot be planned. Rescan the library; if the file is damaged, "
                f"re-download it.",
                details={"model_id": record.id, "stale_reason": record.stale_reason},
            )

        trained = int(getattr(record.meta, "n_ctx_train", 0) or 0)
        decision.trained = trained
        if trained > 0 and ctx_size > trained:
            raise BadRequestError(
                f"'{record.id}' is trained to {trained} tokens; ask for {trained} or "
                f"fewer. Serving past the trained window needs RoPE scaling and "
                f"degrades quality, so this server will not do it silently.",
                param="ctx_size",
                code="context_exceeds_training",
                details={"n_ctx_train": trained, "requested_ctx": ctx_size},
            )

        try:
            modes = self._modes_for_recommendation(
                prefer_modes,
                allowed=prep.bound,
                saved_override=prep.saved_override,
                allowed_label=prep.bound_label,
                model_id=record.id,
            )
        except InsufficientVramError as exc:
            decision.refusal = exc
            return decision
        # The cards a resident may stand on for the shortcut below: the saved
        # override's when there is one (it IS the placement), else the bound.
        permitted: frozenset[int] | None = (
            frozenset(prep.saved_override) if prep.saved_override is not None else prep.bound
        )
        observations = self.parallel_observations(record.id)

        # A model that is already resident is about to be RELOADED at the new
        # context (the load is a forced reload), so the walk must see the
        # machine the way that reload will: with this instance's own footprint
        # credited back (D30's reload_of credit, D36's CreditedProbe -- the same
        # figure). Without the credit the walk planned against VRAM the model
        # itself was holding, refused "not enough VRAM" for a window the reload
        # one line later would have fitted, and under-reported the slot count.
        # And a resident model that is mid-conversation is not reloaded at all:
        # a load never interrupts a stream (D36), this one included.
        resident = self.supervisor.get(record.id)
        if resident is not None and resident.state != "ready":
            resident = None
        decision.resident = resident
        if resident is not None:
            # The "already exactly that" shortcut is judged BEFORE the busy
            # refusal below, because it reloads nothing and so interrupts
            # nothing. Judged after it (until 2026-09-29), a resident serving
            # somebody else's stream answered 503 model_busy to a caller that
            # asked for precisely the window it already had -- ClawChat asks
            # for the resident's own ctx_per_slot on every send -- and kept
            # answering it for as long as the other client's run lasted.
            plan_now = resident.plan
            if (
                plan_now is not None
                and int(plan_now.ctx_per_slot or plan_now.ctx_size) == ctx_size
                and (
                    kv_min is None
                    or _kv_rank(plan_now.kv_cache_type, plan_now.kv_cache_type_v)
                    <= _kv_rank(kv_min, kv_min)
                )
                # ...and within the slot ceiling this call named. Without this,
                # a caller capping at two slots was handed back an eight-slot
                # resident -- and, with persist, stored eight as the model's
                # own profile. An over-cap resident falls through to a real
                # reload, which is what max_slots asked for.
                and (max_slots is None or int(plan_now.parallel) <= int(max_slots))
                # ...and at or above the slot floor (D72): a one-slot resident
                # is not "exactly" an ask for two.
                and (min_slots is None or int(plan_now.parallel) >= int(min_slots))
                # ...and in the pool shape this call named, when it named one
                # (D72): a shared pool is not a partitioned ask, nor the
                # reverse. A caller that names none takes either, which keeps
                # every pre-D72 caller's answer where it was.
                and (prep.kv_unified is None or bool(plan_now.kv_unified) == unified)
                # ...and standing on cards this call is allowed to use (D59).
                # Without this the shortcut answered "already loaded at that
                # context" with an instance sitting on exactly the card the
                # request asked it to keep off -- the one outcome the
                # parameter exists to prevent, reached by the fastest path
                # through the function. A resident outside the set falls
                # through to the mode walk, which relocates it. Since D76 the
                # set includes the model's saved placement: a resident that
                # predates a saved override (or allowed_devices) and stands on
                # a card it excludes is moved, not handed back.
                and (permitted is None or set(plan_now.devices) <= permitted)
            ):
                # Already exactly that. Reloading would cost a cold start and
                # a window of "loading" for every client, to arrive where we are.
                decision.already_loaded = True
                return decision
            if resident.active_requests > 0:
                decision.refusal = ModelBusyError(
                    f"'{record.id}' is serving {resident.active_requests} request(s); "
                    f"loading it at {ctx_size} tokens would interrupt them. Wait for "
                    f"the stream(s) to finish, or pass force=true to load_model to do it "
                    f"anyway.",
                    details={
                        "busy": self.busy_snapshot(),
                        "busy_models": _busy_rows([resident]),
                        "retry_after_s": BUSY_RETRY_AFTER_S,
                        "loaded_by": resident.loaded_by,
                    },
                )
                return decision

        probe: Any = self.planner.probe
        if resident is not None:
            footprint = Planner.instance_footprint(resident)
            if footprint:
                probe = catalog_mod.CreditedProbe(self.planner.probe, footprint)
        # The walk's planner reads the SAME lease book the real load's planner
        # reads (D64). It used to be built without one, so every mode looked
        # lease-free: on 2026-09-12 the walk chose dual_5090 while CUDA 1 was
        # leased to an image-generation tenant, and the real load -- whose planner does read
        # the book -- refused that placement with gpu_leased, identically,
        # every retry, with dual_3090 free the whole time. With the book, a
        # mode that needs someone else's card is refused inside the walk and
        # the next fitting mode wins; a lease is still never overridden (D53).
        leases = getattr(self.planner, "leases", None)
        # ...and the SAME D51 history (D88, A-3). Built without the lookup,
        # the walk priced every mode on the formula while the real load --
        # planned by the main planner, which reads it -- applied the observed
        # correction on top: six slots "fit" in the walk and the load refused
        # them by 0.03 GiB. With it, the walk's verdict is the load's.
        planner = self._walk_planner(probe, leases=leases)
        decision.planner = planner
        loaded = [i for i in self.supervisor.list() if i.model_id != record.id]

        # A chat/agent load (D46) walks with eviction of worse-tier idle
        # models allowed from the FIRST round: the headline mode that fits by
        # displacing background models beats a lesser mode that fits beside
        # them, which is the whole point of the tier. Background keeps the
        # gentler two-round walk -- fit beside everyone first.
        rounds: tuple[bool, ...] = (True,) if prep.tier < PRIORITY_BACKGROUND else (False, True)
        attempts: list[dict[str, Any]] = []
        for allow_evict in rounds:
            attempts = [
                self._mode_attempt(
                    record,
                    mode,
                    ctx_size=ctx_size,
                    kv_min=kv_min,
                    planner=planner,
                    loaded=loaded,
                    observations=observations,
                    allow_evict=allow_evict,
                    catalog_mod=catalog_mod,
                    placements_mod=placements_mod,
                    priority=prep.tier,
                    max_slots=max_slots,
                    min_slots=min_slots,
                    kv_unified=unified,
                )
                for mode in modes
            ]
            winner = next((a for a in attempts if a["fits"]), None)
            if winner is None:
                continue
            decision.attempts = attempts
            decision.winner = winner
            before = attempts[: attempts.index(winner)]
            decision.lease_skipped = [a for a in before if a.get("leased_devices")]
            decision.notes = [
                *decision.placement_notes,
                *self._lease_skip_notes(planner, winner, decision.lease_skipped),
            ]
            return decision

        decision.attempts = attempts
        if any(a.get("leased_devices") for a in attempts):
            # Would a mode the lease took away have fitted without it? Asked
            # only on the refusal path, of a planner that reads no lease book,
            # so the refusal can say whether waiting for the release is what
            # changes the answer (gpu_leased) or the box is simply too small
            # either way (insufficient_vram, the lease named as context, D53).
            free_planner = self._walk_planner(probe)
            for attempt in attempts:
                if not attempt.get("leased_devices"):
                    continue
                mode = next(m for m in modes if m.key == attempt["mode"])
                unleased = self._mode_attempt(
                    record,
                    mode,
                    ctx_size=ctx_size,
                    kv_min=kv_min,
                    planner=free_planner,
                    loaded=loaded,
                    observations=observations,
                    allow_evict=rounds[-1],
                    catalog_mod=catalog_mod,
                    placements_mod=placements_mod,
                    priority=prep.tier,
                    max_slots=max_slots,
                    min_slots=min_slots,
                    kv_unified=unified,
                )
                attempt["fits_once_lease_released"] = bool(unleased["fits"])
        decision.refusal = self._recommendation_refused(
            record,
            ctx_size,
            attempts,
            trained=trained,
            planner=planner,
            min_slots=min_slots,
            kv_unified=unified,
            placement_notes=decision.placement_notes,
            saved_override=prep.saved_override,
        )
        return decision

    def _walk_planner(self, probe: Any, *, leases: Any = None) -> Planner:
        """A throwaway planner over ``probe`` that reads the main planner's history (D88).

        The load-recommended walk, its lease-free twin and ``/profiles`` each
        plan against their own view of the cards (credited, lease-free, per
        mode), and each used to be a bare ``Planner(config, probe)``: formula
        only, while the load that followed applied the D51 correction (A-3).
        Every such planner now gets the main planner's ``observation_lookup``
        and ``observation_sink``, so a placement the walk accepts is one the
        load accepts. Quiet (``log_plans=False``): planning is not loading.
        """
        main = self.planner
        return Planner(
            self.config,
            probe,
            log_plans=False,
            leases=leases,
            observation_lookup=getattr(main, "observation_lookup", None),
            observation_sink=getattr(main, "observation_sink", None),
        )

    @staticmethod
    def _lease_skip_notes(
        planner: Planner, winner: Mapping[str, Any], skipped: Sequence[Mapping[str, Any]]
    ) -> list[str]:
        """Say that the placement taken is not the one the walk would have led with (D64).

        The JIT path already writes the lease on its plan; a walk that passes
        over a better mode because of a lease has to say the same thing, or the
        caller gets a slower placement with no reason attached. One line naming
        the modes passed over and the mode taken, then the planner's own lease
        lines -- holder, lease id and how it ends.
        """
        if not skipped:
            return []
        leased = sorted({int(d) for a in skipped for d in a.get("leased_devices") or ()})
        passed = ", ".join(f"{a['mode']} (CUDA {list(a['devices'])})" for a in skipped)
        notes = [
            f"load-recommended passed over {passed} because CUDA {leased} "
            f"{'is' if len(leased) == 1 else 'are'} leased to someone else, and took "
            f"{winner['mode']} (CUDA {list(winner['devices'])}) instead; a lease is never "
            f"overridden, so the better placement comes back once it ends"
        ]
        notes.extend(planner.lease_lines(leased))
        return notes

    async def _step_down_after_refusal(
        self,
        prep: _RecommendedPrep,
        winner: Mapping[str, Any],
        exc: InsufficientVramError,
        *,
        prefer_modes: Sequence[str] | None,
        kv_min: str | None,
        source: str,
        hold: bool,
    ) -> InstanceInfo:
        """The real load refused the walk's slot count: walk once more with one fewer (D88).

        The walk and the load now price a placement from the same D51 history
        (A-3), so this is the race path: free VRAM moved between the walk and
        the load, or a measurement landed in between. The 2026-11-09 shape --
        six slots chosen, refused by 0.03 GiB -- used to end the call with a
        507 for a load that fitted at five.

        Exactly one re-walk, with ``max_slots = refused - 1`` (the walk's own
        descent then goes down to ``min_slots``), so the context, the KV rung
        rules, the lease book and the tier all decide again exactly as the
        first walk did; it may land on another mode. Never below the call's
        ``min_slots``: a floor is a requirement, and the refusal is surfaced
        instead. A refusal that is not a VRAM shortfall (another code) is
        re-raised untouched, and so is a lease refusal from the second load.

        The loaded plan's notes say what happened and by how much the first
        load missed; a refusal carries ``requested_parallel``,
        ``max_parallel_that_fits``, the miss's ``needs_bytes`` /
        ``usable_bytes`` / ``margin_bytes`` and the walk's ``alternatives``.
        """
        record = prep.record
        floor = max(1, int(prep.min_slots or 1))
        refused = int(winner["parallel"])
        missed = _refused_load_numbers(exc)
        if exc.code not in (None, InsufficientVramError.code):
            raise exc
        if refused - 1 < floor:
            raise self._slot_refusal(
                exc,
                requested=refused,
                missed=missed,
                alternatives=[a for a in winner.get("alternatives") or [] if a.get("fits")],
                most=exc.details.get("max_parallel_that_fits"),
                extra=(
                    f"load-recommended did not step down: {refused - 1} slot(s) would be "
                    f"below this call's min_slots ({floor})."
                ),
            ) from exc
        log.info(
            "the load refused the walk's slot count; walking again with one fewer",
            model_id=record.id,
            mode=winner["mode"],
            devices=winner["devices"],
            refused_parallel=refused,
            short_by_mb=(round(-missed["margin_bytes"] / MB) if missed["margin_bytes"] else None),
            source=source,
        )
        if hold:
            # The inner load() popped the D46 hold on its way out; re-arm it
            # for the second walk and load, exactly as a second walk pass does.
            self._priority_holds[record.id] = prep.tier
        # A lease-bound walk is told as the lease's on the second walk too (D87).
        retry = self._lease_bound_decision(
            prep,
            self._decide_recommended(
                prep, prefer_modes=prefer_modes, kv_min=kv_min, max_slots=refused - 1
            ),
        )
        if retry.refusal is not None:
            again = retry.refusal
            if not isinstance(again, InsufficientVramError):
                raise again from exc
            raise self._slot_refusal(
                again,
                requested=refused,
                missed=missed,
                alternatives=list(again.details.get("alternatives") or []),
                most=again.details.get("max_parallel_that_fits"),
                extra=(
                    f"The first load, at {refused} slot(s), was refused "
                    f"{_short_by(missed)}; walking again with at most {refused - 1} found "
                    f"no placement either."
                ),
            ) from exc
        if retry.already_loaded and retry.resident is not None:
            return retry.resident
        step = retry.winner
        assert step is not None  # a decision is a refusal, a resident or a winner
        try:
            instance = await self.load(
                record.id,
                ctx_size=int(prep.ctx_size),
                kv_cache_type=step["kv_cache_type"],
                kv_cache_type_v=step["kv_cache_type_v"],
                parallel=step["parallel"],
                devices=step["devices"],
                force=True,
                source=source,
                evict_busy=False,
                priority=prep.tier,
                kv_unified=bool(step.get("kv_unified")),
            )
        except InsufficientVramError as second:
            if second.code not in (None, InsufficientVramError.code):
                raise
            raise self._slot_refusal(
                second,
                requested=refused,
                missed=missed,
                alternatives=[a for a in step.get("alternatives") or [] if a.get("fits")],
                most=second.details.get("max_parallel_that_fits"),
                extra=(
                    f"load-recommended stepped down from {refused} to {step['parallel']} "
                    f"slot(s) after the first load was refused {_short_by(missed)}, and that "
                    f"load was refused too."
                ),
            ) from second
        if instance.plan is not None:
            stepped = (
                f"load-recommended stepped down from {refused} to {step['parallel']} slot(s): "
                f"the load at {refused} was refused {_short_by(missed)}"
                + (
                    f" ({missed['needs_bytes'] / GB:.2f} GiB needed, "
                    f"{missed['usable_bytes'] / GB:.2f} GiB usable)"
                    if missed["needs_bytes"] is not None and missed["usable_bytes"] is not None
                    else ""
                )
                + f", and {step['mode']} (CUDA {list(step['devices'])}) was walked again"
            )
            for note in [stepped, *retry.notes]:
                if note not in instance.plan.notes:
                    instance.plan.notes.append(note)
        return instance

    @staticmethod
    def _slot_refusal(
        exc: InsufficientVramError,
        *,
        requested: int,
        missed: Mapping[str, Any],
        alternatives: Sequence[Mapping[str, Any]],
        most: Any,
        extra: str,
    ) -> InsufficientVramError:
        """A load-recommended refusal after a real load missed, with its numbers (D88).

        The planner's own message and every detail it carried stay verbatim
        (clients match ``reduce parallel from N to M``); added beside them:
        ``requested_parallel``, ``max_parallel_that_fits``, the miss's
        ``needs_bytes`` / ``usable_bytes`` / ``margin_bytes`` and the
        ``alternatives`` the walk had priced.
        """
        details = dict(exc.details)
        details["requested_parallel"] = int(requested)
        details["max_parallel_that_fits"] = most
        details["refused_load"] = dict(missed)
        for key in ("needs_bytes", "usable_bytes", "margin_bytes"):
            if details.get(key) is None:
                details[key] = missed.get(key)
        details["alternatives"] = [dict(a) for a in alternatives]
        return InsufficientVramError(
            f"{exc.message} {extra}".strip(),
            code=exc.code,
            details=details,
        )

    def _walk_placement_leased(
        self, record: ModelRecord, winner: Mapping[str, Any], exc: InsufficientVramError
    ) -> InsufficientVramError:
        """The commit-time lease refusal, told as what it is (D64).

        Reached only when a lease was granted between the walk and the load
        twice running. The planner's refusal would say "the requested placement"
        and advise dropping a device override; this caller sent neither, so the
        advice is dropped and the placement is named as the walk's.
        """
        details = dict(exc.details)
        details["suggestions"] = [
            s for s in details.get("suggestions") or [] if "device override" not in s
        ]
        details["mode"] = winner["mode"]
        details["devices"] = list(winner["devices"])
        return InsufficientVramError(
            f"Cannot load '{record.id}' entirely in VRAM: the placement this call's mode "
            f"walk chose ({winner['mode']}, CUDA {list(winner['devices'])}) was leased to "
            f"someone else before the load could begin, twice; a lease is not a default to "
            f"override, it is a promise to its holder. " + " ".join(details["suggestions"]),
            code="gpu_leased",
            details=details,
        )

    def _render_recommended_decision(self, decision: RecommendedDecision) -> dict[str, Any]:
        """The dry run's JSON: the fit, or the refusal body the real call would send (D64)."""
        common: dict[str, Any] = {
            "dry_run": True,
            "model_id": decision.record.id,
            "requested_ctx": decision.ctx_size,
            "n_ctx_train": decision.trained or None,
            "priority": decision.tier,
            # The bound every mode was built from: this call's allowed_devices
            # narrowed by the model's saved one, or the saved one alone (D76).
            "allowed_devices": (sorted(decision.bound) if decision.bound is not None else None),
            # The model's saved device_override, when it pinned the walk to
            # that one placement (D76); None otherwise.
            "device_override": (
                list(decision.saved_override) if decision.saved_override is not None else None
            ),
            # The slot floor this call named, echoed (D72); None = one.
            "min_slots": decision.min_slots,
            "modes": [_attempt_summary(a) for a in decision.attempts],
        }
        if decision.refusal is not None:
            error = decision.refusal
            details = error.details
            return {
                **common,
                "fits": False,
                "status_code": error.status_code,
                "code": error.code,
                "message": error.message,
                "error": error.to_payload()["error"],
                "retry_after_s": details.get("retry_after_s"),
                "shortfall_bytes": details.get("shortfall_bytes"),
                "largest_term": details.get("largest_term"),
                "max_ctx_that_fits": details.get("max_ctx_that_fits"),
                # The shape the refusal was judged in, and the most slots any
                # mode holds at the window when a slot floor was the obstacle.
                "kv_unified": bool(decision.kv_unified),
                "max_parallel_that_fits": details.get("max_parallel_that_fits"),
                "evict_model_ids": [],
                "notes": list(decision.placement_notes),
                # How far the closest mode missed, in the numbers it was judged
                # on, and the fewer-slot loads that DO fit (D88).
                "needs_bytes": details.get("needs_bytes"),
                "usable_bytes": details.get("usable_bytes"),
                "margin_bytes": details.get("margin_bytes"),
                "observed_applied": bool(details.get("observed_applied")),
                "headroom_fraction": float(self.config.planner.headroom_fraction),
                "alternatives": list(details.get("alternatives") or []),
            }
        resident = decision.resident
        if decision.already_loaded and resident is not None and resident.plan is not None:
            standing = resident.plan
            return {
                **common,
                "fits": True,
                "already_loaded": True,
                "mode": None,
                "label": None,
                "devices": list(standing.devices),
                "ctx_size": int(standing.ctx_per_slot or standing.ctx_size),
                "ctx_per_slot": int(standing.ctx_per_slot or standing.ctx_size),
                "ctx_total": standing.ctx_total,
                "kv_unified": bool(standing.kv_unified),
                "kv_cache_type": standing.kv_cache_type,
                "kv_cache_type_v": standing.kv_cache_type_v,
                "parallel": standing.parallel,
                "recommended_parallel_basis": None,
                "evict_model_ids": [],
                "lease_skipped_modes": [],
                "notes": ["already loaded at the requested context; nothing would be reloaded"],
                "placement_tier": standing.placement_tier,
                "per_gpu_bytes": dict(standing.per_gpu_bytes),
                "estimate_bytes": _estimate_bytes(standing),
                # The resident's own numbers from when it was planned (D88);
                # nothing is re-walked, so no slot table.
                **self._fit_report(None, standing, None),
            }
        winner = decision.winner
        assert winner is not None
        walk_plan: LoadPlan | None = winner.get("plan")
        notes = list(walk_plan.notes) if walk_plan is not None else []
        for note in decision.notes:
            if note not in notes:
                notes.append(note)
        return {
            **common,
            "fits": True,
            "already_loaded": False,
            "mode": winner["mode"],
            "label": winner["label"],
            "devices": list(winner["devices"]),
            "ctx_size": winner["ctx_size"],
            # What each conversation may use, and what --ctx-size will be: the
            # same number for a shared pool, the window times the slots for
            # partitioned ones (D72).
            "ctx_per_slot": winner["ctx_size"],
            "ctx_total": (
                walk_plan.ctx_total
                if walk_plan is not None
                else int(winner["ctx_size"])
                * (1 if winner.get("kv_unified") else int(winner["parallel"]))
            ),
            "kv_unified": bool(winner.get("kv_unified")),
            "kv_cache_type": winner["kv_cache_type"],
            "kv_cache_type_v": winner["kv_cache_type_v"],
            "parallel": winner["parallel"],
            "recommended_parallel_basis": winner.get("recommended_parallel_basis"),
            "evict_model_ids": list(winner["would_evict"]),
            "lease_skipped_modes": [a["mode"] for a in decision.lease_skipped],
            "notes": notes,
            "placement_tier": walk_plan.placement_tier if walk_plan is not None else None,
            "per_gpu_bytes": dict(walk_plan.per_gpu_bytes) if walk_plan is not None else {},
            # The walk's estimate: since D88 the walk reads the D51 history, so
            # this is the corrected total the load will reserve (= needs_bytes).
            "estimate_bytes": _estimate_bytes(walk_plan) if walk_plan is not None else None,
            **self._fit_report(decision.planner, walk_plan, winner),
        }

    def _fit_report(
        self,
        planner: Planner | None,
        plan: LoadPlan | None,
        winner: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """The D88 margin block of a fit response (B.5).

        ``needs_bytes`` (what the load reserves, D51-corrected where a
        measurement of this configuration exists), ``usable_bytes`` and
        ``usable_bytes_per_gpu`` (what the cards offered when the fit was
        decided, after ``headroom_fraction`` and with any eviction credit),
        ``margin_bytes`` / ``margin_bytes_per_gpu`` (usable minus needs),
        ``observed_applied``, ``formula_bytes`` and ``observed_bytes`` (the
        estimate a correction replaced and the measurement it came from;
        ``observed_bytes`` is ``None`` on a formula-only plan),
        ``observed_legacy`` (the measurement is a pre-D88 row that could not
        name its card class), plus the walk's ``alternatives`` and
        ``max_parallel_that_fits``.
        """
        asker = (
            planner
            if planner is not None
            else Planner(self.config, self.planner.probe, log_plans=False)
        )
        report: dict[str, Any] = {
            "needs_bytes": None,
            "usable_bytes": None,
            "usable_bytes_per_gpu": None,
            "margin_bytes": None,
            "margin_bytes_per_gpu": None,
            "observed_applied": False,
            "headroom_fraction": float(self.config.planner.headroom_fraction),
            "formula_bytes": None,
            "observed_bytes": None,
            "observed_legacy": False,
            "alternatives": list((winner or {}).get("alternatives") or []),
            "max_parallel_that_fits": (winner or {}).get("max_parallel_that_fits"),
        }
        if plan is None:
            return report
        report.update(asker.fit_margin(plan))
        applied = asker.applied_correction_for(plan.model_id, plan) if planner else None
        if applied is not None:
            report["formula_bytes"] = int(applied.formula.total_bytes)
            report["observed_bytes"] = int(applied.correction.observed_bytes)
            report["observed_legacy"] = bool(applied.correction.legacy)
            report["observed_applied"] = True
        elif not report["observed_applied"]:
            # On the formula alone, the formula IS what is reserved. A plan
            # whose note says it was corrected by a planner that no longer
            # knows the formula (a resident) leaves it None, never a guess.
            report["formula_bytes"] = int(plan.estimate.total_bytes)
        return report

    def _modes_for_recommendation(
        self,
        prefer_modes: Sequence[str] | None,
        *,
        allowed: frozenset[int] | None = None,
        saved_override: Sequence[int] | None = None,
        allowed_label: str = "this call's allowed_devices",
        model_id: str | None = None,
    ) -> list[Any]:
        """The hardware modes to walk, in the order to walk them.

        ``allowed`` is the bound on the cards (D59, D76): a one-shot
        ``allowed_devices`` already narrowed by
        :meth:`_effective_allowed_devices`, or the model's saved
        ``allowed_devices`` when the call named none. It joins
        ``planner.excluded_devices`` as a card the mode builder never sees,
        rather than a filter over the modes it produced, so the walk is offered
        real modes over the permitted cards -- ``[1, 2, 3]`` on this rig yields
        the 3090 pair and the three-card set, not "the 5090 pair, minus one";
        no mode can come out empty or twice. The reason it has to happen here
        is WP22's: every mode is planned through a ``device_override`` copy of
        the record, and an override is precisely the thing that outranks an
        allow-list, so a card left in the mode list is a card this load can
        still land on. ``allowed_label`` names where the bound came from.

        ``saved_override`` is the model's saved ``device_override`` (D76), and
        it replaces the list: the one mode offered is that exact device set,
        in its saved order (:func:`placements.saved_override_mode`). It is the
        model's own explicit placement, so it outranks ``excluded_devices`` as
        it does on ``/load`` (D19, with the planner's note saying so) and an
        allow-list as it does in the planner (D59; a request bound that
        excludes one of its cards was already a 400). Leases still refuse it
        inside the walk (D43/D64). A ``prefer_mode`` naming anything else is a
        400 naming the override.
        """
        from studioforge.core import placements as placements_mod

        gpus = list(self.planner.probe.list_gpus())
        if saved_override is not None:
            modes = [placements_mod.saved_override_mode(gpus, saved_override)]
        else:
            excluded = set(self.config.planner.excluded_devices)
            if allowed is not None:
                excluded |= {g.index for g in gpus} - allowed
            modes = placements_mod.hardware_modes(gpus, excluded=excluded)
        if not modes:
            suggestions = [
                "check the driver and `nvidia-smi`",
                "planner.excluded_devices may be reserving every card",
            ]
            message = "no usable GPU was found, and this server is GPU-only"
            if allowed is not None:
                suggestions.insert(
                    0,
                    f"{allowed_label} ({sorted(allowed)}) leaves no card "
                    f"this server may place on -- widen it, or clear the exclusion "
                    f"standing on the cards it names",
                )
                message = (
                    f"no usable GPU is left once {allowed_label} "
                    f"({sorted(allowed)}) and planner.excluded_devices are both applied, "
                    f"and this server is GPU-only"
                )
            raise InsufficientVramError(message, details={"suggestions": suggestions})
        if prefer_modes is None:
            return modes
        by_key = {m.key: m for m in modes}
        unknown = [key for key in prefer_modes if key not in by_key]
        if unknown:
            if saved_override is not None:
                whose = f"'{model_id}'" if model_id else "this model"
                raise BadRequestError(
                    f"unknown hardware mode(s) for this call: {', '.join(unknown)}. "
                    f"{whose} saves settings.device_override = CUDA "
                    f"{[int(d) for d in saved_override]}, so the only placement "
                    f"load-recommended walks is '{modes[0].key}' ({modes[0].label}); omit "
                    f"prefer_mode, or clear the override to choose among the hardware modes",
                    param="prefer_modes",
                    details={
                        "device_override": [int(d) for d in saved_override],
                        "modes": list(by_key),
                    },
                )
            narrowed_note = (
                f" (narrowed to CUDA {sorted(allowed)} by {allowed_label})"
                if allowed is not None
                else ""
            )
            raise BadRequestError(
                f"unknown hardware mode(s): {', '.join(unknown)}; this box has"
                f"{narrowed_note}: " + ", ".join(by_key),
                param="prefer_modes",
            )
        return [by_key[key] for key in prefer_modes]

    def _mode_attempt(
        self,
        record: ModelRecord,
        mode: Any,
        *,
        ctx_size: int,
        kv_min: str | None,
        planner: Planner,
        loaded: Sequence[InstanceInfo],
        observations: Sequence[Mapping[str, Any]],
        allow_evict: bool,
        catalog_mod: Any,
        placements_mod: Any,
        priority: int = PRIORITY_BACKGROUND,
        max_slots: int | None = None,
        min_slots: int | None = None,
        kv_unified: bool = False,
    ) -> dict[str, Any]:
        """Can this mode hold ``ctx_size`` per slot, and if not, what is in the way?

        One planner call at one slot decides the fit and the KV rung (the ladder
        is the planner's, so this cannot drift from what an ordinary load would
        choose), then the slot count is worked out and the plan re-checked at it.
        Re-checked rather than assumed: the slot count comes from a capacity
        figure, and a placement that fits at one slot and not at four must come
        back as four-does-not-fit rather than as a load that fails.

        ``max_slots`` caps the capacity the recommendation is drawn from, so
        the descent loop verifies the capped count rather than a larger one.

        ``min_slots`` (D72) moves that first call from one slot to the floor:
        the fit and the KV rung are decided AT the floor -- a rung chosen at
        one slot could be one the second slot cannot afford -- the count is
        raised to it and the descent stops at it, and a mode that cannot hold
        the floor is a refusal carrying the largest context the floor fits in
        (``max_ctx_that_fits``) and the most slots that fit
        (``max_parallel_that_fits``). ``kv_unified`` plans every call as one
        shared pool of ``ctx_size``. With neither, the calls are exactly the
        pre-D72 ones.
        """
        from studioforge.core.kv_sensitivity import kv_quality_label, kv_quality_rank

        floor = max(1, int(min_slots)) if min_slots else 1
        pinned = placements_mod.forced_onto(record, mode.devices)
        # The override on ``pinned`` is this walk's candidate (D64) -- unless
        # the mode IS the model's saved device_override (D76), whose lease
        # refusal rightly tells the owner it is their override in the way.
        chosen_by_server = not bool(getattr(mode, "saved_override", False))
        attempt: dict[str, Any] = {
            "mode": mode.key,
            "label": mode.label,
            "devices": list(mode.devices),
            "fits": False,
            "would_evict": [],
        }
        result = planner.plan_load(
            pinned,
            ctx_size=ctx_size,
            parallel=floor,
            loaded=loaded,
            draft=self._draft_for(record),
            adapters=[a for a, _ in self._adapters_for(record)],
            allow_evict=allow_evict,
            priority=priority,
            override_chosen_by_server=chosen_by_server,
            kv_unified=kv_unified,
        )
        if not isinstance(result, LoadPlan):
            attempt["reason"] = result.reason
            attempt["max_ctx_that_fits"] = result.max_ctx_that_fits
            attempt["busy_models"] = list(result.busy_models)
            attempt["vram_holders"] = [h.model_dump() for h in result.vram_holders]
            attempt["rejected"] = result
            # How far the floor missed, in the numbers it was judged on (D88).
            attempt["margin"] = planner.refusal_margin(result)
            attempt["max_parallel_that_fits"] = None
            if result.reason_code == "gpu_leased":
                # Which of this mode's cards a lease holds for someone else:
                # the walk moves on, and says why it did (D64).
                held = {int(d) for lease in result.leases for d in lease.get("devices") or ()}
                attempt["leased_devices"] = sorted(held & set(mode.devices)) or list(mode.devices)
            elif floor > 1:
                # The most slots this mode DOES hold at the window, asked the
                # way the floor was -- the whole KV ladder, this call's kv_min
                # -- because the planner's own figure is taken at the
                # best-quality rung alone, where a pair that fits on a cheaper
                # cache reads as "not even one" (D72). Refusal path only.
                attempt["max_parallel_that_fits"] = None
                for fewer in range(floor - 1, 0, -1):
                    trial = planner.plan_load(
                        pinned,
                        ctx_size=ctx_size,
                        parallel=fewer,
                        loaded=loaded,
                        draft=self._draft_for(record),
                        adapters=[a for a, _ in self._adapters_for(record)],
                        allow_evict=allow_evict,
                        priority=priority,
                        override_chosen_by_server=chosen_by_server,
                        kv_unified=kv_unified,
                    )
                    if isinstance(trial, LoadPlan) and (
                        kv_min is None
                        or kv_quality_rank(trial.kv_cache_type, trial.kv_cache_type_v)
                        <= kv_quality_rank(kv_min, kv_min)
                    ):
                        attempt["max_parallel_that_fits"] = fewer
                        # The fewer-slot load that DOES fit, beside the floor
                        # that did not, both with their margins (D88).
                        attempt["alternatives"] = [
                            {
                                "parallel": floor,
                                "fits": False,
                                **_margin_fields(attempt["margin"]),
                                "chosen": False,
                            },
                            {
                                "parallel": fewer,
                                "fits": True,
                                **_margin_fields(planner.fit_margin(trial)),
                                "kv_cache_type": trial.kv_cache_type,
                                "kv_cache_type_v": trial.kv_cache_type_v,
                                "chosen": False,
                            },
                        ]
                        break
            return attempt

        if kv_min is not None and kv_quality_rank(
            result.kv_cache_type, result.kv_cache_type_v
        ) > kv_quality_rank(kv_min, kv_min):
            attempt["reason"] = (
                f"only reaches {ctx_size} tokens with a "
                f"{kv_quality_label(result.kv_cache_type, result.kv_cache_type_v)} KV "
                f"cache, below the {kv_min} minimum this call asked for"
            )
            attempt["max_ctx_that_fits"] = None
            attempt["busy_models"] = []
            attempt["vram_holders"] = []
            return attempt

        # Sized inside a planning pass, so every slot count is priced with the
        # D51 correction the load will apply, and against the capacity the fit
        # above was decided on -- eviction and preemption credit included
        # (D88; A-13: sized off the live probe alone, a mode that fits only
        # once its victims leave was given one slot).
        with planner.observation_pass():
            slots, _bound, _vram = catalog_mod.slots_for_plan(planner, pinned, result)
        if max_slots is not None:
            # Applied here rather than inside the planner's capacity sizing:
            # the catalog's concurrency numbers describe what a placement
            # could sustain and stay policy-free, so a per-call ceiling is
            # this walk's business alone.
            slots = min(slots, int(max_slots))
        wanted = catalog_mod.recommended_slots(record, result, slots, observations=observations)
        plan = result
        # Never below the floor (D72); ``min_slots <= max_slots`` is a 400
        # before any of this, so the ceiling cannot cut under it either.
        parallel = max(int(wanted["value"]), floor)
        if max_slots is not None:
            parallel = min(parallel, int(max_slots))
        refused_at: dict[int, LoadRejected] = {}
        while parallel > floor:
            candidate = planner.plan_load(
                pinned,
                ctx_size=ctx_size,
                kv_cache_type=result.kv_cache_type,
                kv_cache_type_v=result.kv_cache_type_v,
                parallel=parallel,
                loaded=loaded,
                draft=self._draft_for(record),
                adapters=[a for a, _ in self._adapters_for(record)],
                allow_evict=allow_evict,
                # Same tier as the fit decision above: the slot count must be
                # judged in the same world (preemption credit included), or a
                # tier load's re-check silently walks down to one slot (D46).
                priority=priority,
                override_chosen_by_server=chosen_by_server,
                kv_unified=kv_unified,
            )
            if isinstance(candidate, LoadPlan):
                plan = candidate
                break
            refused_at[parallel] = candidate
            parallel -= 1

        alternatives, most = self._slot_alternatives(
            planner,
            pinned,
            plan,
            parallel=parallel,
            floor=floor,
            ceiling=int(max_slots) if max_slots is not None else planner.parallel_cap(pinned),
            refused_at=refused_at,
        )
        attempt.update(
            fits=True,
            ctx_size=ctx_size,
            kv_cache_type=plan.kv_cache_type,
            kv_cache_type_v=plan.kv_cache_type_v,
            parallel=parallel,
            kv_unified=kv_unified,
            recommended_parallel_basis=wanted["basis"],
            devices=list(plan.devices),
            would_evict=list(plan.evict_model_ids),
            vram_mb=round(plan.estimate.total_bytes / MB),
            # The walk's own plan, for the dry run's notes and estimate (D64).
            plan=plan,
            # What the chosen count leaves, every count around it, and the most
            # this placement holds at the window (D88).
            margin=planner.fit_margin(plan),
            alternatives=alternatives,
            max_parallel_that_fits=most,
        )
        return attempt

    def _slot_alternatives(
        self,
        planner: Planner,
        pinned: ModelRecord,
        plan: LoadPlan,
        *,
        parallel: int,
        floor: int,
        ceiling: int,
        refused_at: Mapping[int, LoadRejected],
    ) -> tuple[list[dict[str, Any]], int]:
        """The slot counts around the chosen one, with what each leaves (D88, B.5).

        ``(alternatives, max_parallel_that_fits)``. Every count from the floor
        up to the most that fit, plus the first that does not -- the near miss
        a client otherwise meets as a refused load ("six slots, refused by
        0.03 GiB") -- most slots first, the chosen one marked. Priced by
        :meth:`Planner.slot_margins`: this placement, this context and KV
        rung, the D51 corrections a load would apply, against the capacity the
        chosen plan was decided on. The chosen count carries the plan's own
        numbers, and a count the descent's real planner call refused stays
        refused whatever the arithmetic says.
        """
        upper = max(int(parallel), int(ceiling))
        table = planner.slot_margins(
            pinned,
            plan,
            counts=list(range(int(floor), upper + 1)),
            draft=self._draft_for(pinned),
            adapters=[a for a, _ in self._adapters_for(pinned)],
        )
        chosen_margin = _margin_fields(planner.fit_margin(plan))
        for row in table:
            count = int(row["parallel"])
            if count == int(parallel):
                row.update(fits=True, **chosen_margin)
            elif count in refused_at:
                row["fits"] = False
                missed = planner.refusal_margin(refused_at[count])
                if missed.get("margin_bytes") is not None and (row["margin_bytes"] or 0) >= 0:
                    row.update(_margin_fields(missed))
            row["chosen"] = count == int(parallel)
        most = max(
            (int(r["parallel"]) for r in table if r["fits"]),
            default=int(parallel),
        )
        most = max(most, int(parallel))
        shown = [r for r in table if int(r["parallel"]) <= most + 1]
        shown.sort(key=lambda r: -int(r["parallel"]))
        return shown, most

    def _recommendation_refused(
        self,
        record: ModelRecord,
        ctx_size: int,
        attempts: Sequence[Mapping[str, Any]],
        *,
        trained: int,
        planner: Planner | None = None,
        min_slots: int | None = None,
        kv_unified: bool = False,
        placement_notes: Sequence[str] = (),
        saved_override: Sequence[int] | None = None,
    ) -> InsufficientVramError:
        """The structured "no", with the largest context each mode *would* take.

        A refusal here is terminal for the request (there is no CPU fallback and
        this path will not quietly shrink the window), so it has to be
        actionable in one read: per mode, the largest context that fits and what
        stands in the way; a ``retry_after_s`` only when something transient --
        a model that is serving right now -- is the cause, because "try again
        later" is bad advice when nothing is going to change (D36).

        Modes a lease took away (D64) are named with the lease. The refusal is
        ``gpu_leased`` -- with the lease records and its re-ask interval -- only
        when the lease is the cause: every mode needs a leased card, or a mode
        that needs one would have fitted without it. When the modes that avoid
        the lease are simply too small and the leased ones would be too, the
        lease is context and the code stays ``insufficient_vram`` (D53).

        With ``min_slots`` or ``kv_unified`` (D72) the largest context is the
        one the FLOOR fits in, in the pool shape asked for, and a floor that is
        the obstacle gets its own line: the most slots any mode holds at the
        requested window (``max_parallel_that_fits``).

        A walk the model's saved placement shaped (D76) says so: the
        ``placement_notes`` close the suggestions, the details carry
        ``device_override`` / ``settings_allowed_devices``, and a walk pinned
        to a saved override is described as that placement rather than as
        "any placement of this box".
        """
        busy: list[dict[str, Any]] = []
        for attempt in attempts:
            for entry in attempt.get("busy_models") or []:
                if entry not in busy:
                    busy.append(dict(entry))
        best_ctx = max(
            (int(a.get("max_ctx_that_fits") or 0) for a in attempts),
            default=0,
        )
        floor = int(min_slots) if min_slots else 1
        best_slots = max(
            (int(a.get("max_parallel_that_fits") or 0) for a in attempts),
            default=0,
        )
        modes = [
            {
                "mode": a["mode"],
                "label": a["label"],
                "devices": list(a["devices"]),
                "largest_ctx_that_fits": a.get("max_ctx_that_fits"),
                "reason": a.get("reason"),
                "busy_models": list(a.get("busy_models") or []),
            }
            for a in attempts
        ]
        if floor > 1:
            for entry, attempt in zip(modes, attempts, strict=True):
                entry["max_parallel_that_fits"] = attempt.get("max_parallel_that_fits")
        suggestions: list[str] = []
        if floor > 1 and best_slots:
            suggestions.append(
                f"ask for fewer slots: {best_slots} slot(s) at {ctx_size} tokens fit on one "
                f"of these placements right now, and this call asked for at least {floor}"
            )
        if best_ctx:
            what = ""
            if floor > 1:
                what = f" with {floor} slots" + (" sharing one pool" if kv_unified else "")
            suggestions.insert(
                0,
                f"ask for {best_ctx} tokens instead -- that is the largest context "
                f"that fits on any of these placements right now{what}",
            )
        leased_attempts = [a for a in attempts if a.get("leased_devices")]
        leased_devs = sorted({int(d) for a in leased_attempts for d in a["leased_devices"]})
        others = [a for a in attempts if not a.get("leased_devices")]
        once_released = [a for a in leased_attempts if a.get("fits_once_lease_released")]
        lease_is_cause = bool(leased_attempts) and (not others or bool(once_released))
        if busy:
            names = ", ".join(f"{b['model_id']} ({b['active_requests']} in flight)" for b in busy)
            suggestions.append(
                f"or wait for {names} to finish; a load never interrupts a stream, "
                f"so this context becomes available when they do"
            )
        elif not best_ctx and not lease_is_cause:
            suggestions.append(
                "unload something, or ask for a smaller context: no placement on this "
                "box reaches the requested window even with eviction allowed"
            )
        if trained:
            suggestions.append(f"this model's trained window is {trained} tokens")
        asker = planner if planner is not None else self.planner
        if leased_attempts:
            named = ", ".join(f"{a['mode']} (CUDA {list(a['devices'])})" for a in leased_attempts)
            verb = "is" if len(leased_devs) == 1 else "are"
            if others:
                lead = (
                    f"{named} need{'s' if len(leased_attempts) == 1 else ''} CUDA "
                    f"{leased_devs}, which {verb} leased to someone else, and no placement "
                    f"that avoids {'it' if len(leased_devs) == 1 else 'them'} reaches "
                    f"{ctx_size} tokens"
                )
            else:
                lead = (
                    f"every placement of this box ({named}) needs CUDA {leased_devs}, "
                    f"which {verb} leased to someone else"
                )
            lease_lines = [lead]
            if once_released:
                lease_lines.append(
                    ", ".join(a["mode"] for a in once_released)
                    + " would fit at this context once that lease ends; a lease is never "
                    "overridden, so this is a wait, not a shortfall"
                )
            lease_lines.extend(asker.lease_lines(leased_devs))
            suggestions[:0] = lease_lines
        suggestions.extend(note for note in placement_notes if note not in suggestions)

        estimated = next((a.get("rejected") for a in others if a.get("rejected") is not None), None)
        rejected = estimated or next(
            (a.get("rejected") for a in attempts if a.get("rejected") is not None), None
        )
        details: dict[str, Any] = {
            "requested_ctx": ctx_size,
            "n_ctx_train": trained or None,
            "modes": [
                {
                    **entry,
                    "leased_devices": attempt.get("leased_devices"),
                    "fits_once_lease_released": attempt.get("fits_once_lease_released"),
                    # How far this mode missed at the floor (D88).
                    "margin_bytes": (attempt.get("margin") or {}).get("margin_bytes"),
                }
                for entry, attempt in zip(modes, attempts, strict=True)
            ],
            "largest_ctx_that_fits": best_ctx or None,
            # The same number under the name /plan uses for it (D64), so a
            # client reads one key from the dry run and from the real refusal.
            "max_ctx_that_fits": best_ctx or None,
            "busy_models": busy,
            "retry_after_s": BUSY_RETRY_AFTER_S if busy else None,
            "suggestions": suggestions,
            "shortfall_bytes": None,
            "largest_term": None,
        }
        if min_slots or kv_unified:
            # The shape this refusal was judged in (D72); absent otherwise, so a
            # pre-D72 caller's refusal body is exactly what it was.
            details["min_slots"] = int(min_slots) if min_slots else None
            details["kv_unified"] = bool(kv_unified)
        # Always present since D88 (B.5): the most slots any mode holds at the
        # window, None when not even the floor's count does.
        details["max_parallel_that_fits"] = best_slots or None
        # How far the CLOSEST mode missed at the floor, in the numbers it was
        # judged on (negative margin_bytes: "refused by 0.03 GiB"), and every
        # fewer-slot load that does fit, per mode (D88).
        margins = [
            a["margin"] for a in attempts if (a.get("margin") or {}).get("margin_bytes") is not None
        ]
        closest = max(margins, key=lambda m: int(m["margin_bytes"]), default=None)
        details.update(
            needs_bytes=closest["needs_bytes"] if closest else None,
            usable_bytes=closest["usable_bytes"] if closest else None,
            margin_bytes=closest["margin_bytes"] if closest else None,
            observed_applied=bool(closest["observed_applied"]) if closest else False,
            headroom_fraction=float(self.config.planner.headroom_fraction),
            alternatives=[
                {"mode": a["mode"], "devices": list(a["devices"]), **alt}
                for a in attempts
                for alt in (a.get("alternatives") or [])
                if alt.get("fits")
            ],
        )
        # The model's saved placement, when it shaped the walk (D76); absent
        # otherwise, for the same reason.
        if saved_override is not None:
            details["device_override"] = [int(d) for d in saved_override]
        if record.settings.allowed_devices is not None:
            details["settings_allowed_devices"] = sorted(
                int(d) for d in record.settings.allowed_devices
            )
        code: str | None = None
        if rejected is not None:
            details.update(
                required_bytes=rejected.required_bytes,
                available_bytes=rejected.available_bytes,
                per_gpu_free=rejected.per_gpu_free,
                vram_holders=[h.model_dump() for h in rejected.vram_holders],
                estimate_mb=rejected.estimate.breakdown_mb(),
                estimate_bytes=_estimate_bytes_of(rejected.estimate),
            )
            if rejected.required_bytes or rejected.available_bytes:
                # Nothing estimated (a lease refusal) is not a shortfall of 0.
                details["shortfall_bytes"] = max(
                    0, rejected.required_bytes - rejected.available_bytes
                )
                term = rejected.largest_term()
                if term is not None:
                    details["largest_term"] = {"term": term[0], "bytes": term[1]}
            # The same discriminator the ordinary 507 carries (D53): this path
            # builds its own error, so it has to say it too or a lease refusal
            # would look like a shortfall depending on which endpoint asked.
            code = rejected.reason_code or None
            lease = rejected.leases[0] if rejected.leases and not leased_attempts else None
            if lease is not None:
                details["lease"] = lease
                details["leases"] = rejected.leases
                if details.get("retry_after_s") is None:
                    details["retry_after_s"] = (
                        lease.get("retry_after_s") or LEASE_OPEN_ENDED_RETRY_S
                    )
        if leased_attempts:
            if lease_is_cause:
                leases = asker.blocking_leases(leased_devs)
                code = "gpu_leased"
                if leases:
                    details["lease"] = leases[0]
                    details["leases"] = leases
                    if details.get("retry_after_s") is None:
                        details["retry_after_s"] = (
                            leases[0].get("retry_after_s") or LEASE_OPEN_ENDED_RETRY_S
                        )
            elif code == "gpu_leased":
                code = None
        if kv_unified and floor > 1:
            shape = f"as {floor} or more slots sharing one {ctx_size}-token pool"
        elif floor > 1:
            shape = f"at exactly {ctx_size} tokens per slot with at least {floor} slots"
        else:
            shape = f"at exactly {ctx_size} tokens per slot"
        where = (
            f"on CUDA {[int(d) for d in saved_override]}, the placement its saved "
            f"device_override names"
            if saved_override is not None
            else "on any placement of this box"
        )
        return InsufficientVramError(
            f"Cannot load '{record.id}' {shape} {where}. " + " ".join(suggestions),
            code=code,
            details=details,
        )

    def _known_devices(self) -> list[int] | None:
        """CUDA indices the probe reports, or ``None`` when it cannot be asked.

        ``None`` rather than ``[]``: a probe that failed says nothing about what
        the box has, and refusing every device because NVML was unavailable
        would turn a diagnostic problem into a serving outage.
        """
        try:
            return [g.index for g in self.planner.probe.list_gpus()]
        except Exception:  # noqa: BLE001 - validation must not fail on a sick probe
            return None

    async def _load_locked(
        self, record: ModelRecord, *, priority: int = PRIORITY_BACKGROUND, **how: Any
    ) -> InstanceInfo:
        """:meth:`_load_once`; and once more when the broker made room for it (D112).

        Without a deciding broker this is :meth:`_load_once` and nothing else. The gate is not
        held while it waits, so other loads go on. Every load of a model passes here, so this is
        where one is refused while nobody can say which cards are leased (D111).
        """
        self.leases.refuse_if_blocked()
        gate = self.broker_gate
        if gate is None:
            return await self._load_once(record, priority=priority, **how)
        lease = self.leases.for_model(record.id)
        gate.refuse_closing(lease.id if lease is not None else None)
        with gate.placing(record.id, priority, str(how.get("source") or "api")):
            try:
                return await self._load_once(record, priority=priority, **how)
            except (InsufficientVramError, InsufficientMemoryError, ModelBusyError) as exc:
                if self._draining or how.get("reload_of") is not None:
                    raise
                cards = record.settings.device_override
                if not await gate.make_room(
                    record.id,
                    priority,
                    exc,
                    devices=tuple(int(d) for d in cards) if cards else None,
                    size_bytes=record.size_bytes,
                ):
                    raise
                return await self._load_once(record, priority=priority, **how)
            finally:
                gate.room_used(record.id)

    async def _load_once(
        self,
        record: ModelRecord,
        *,
        ctx_size: int | None = None,
        kv_cache_type: Any = None,
        kv_cache_type_v: Any = None,
        parallel: int | None = None,
        reload_of: str | None = None,
        force: bool = False,
        source: str = "api",
        evict_busy: bool | None = None,
        allow_evict: bool | None = None,
        require_resident: bool = False,
        priority: int = PRIORITY_BACKGROUND,
        hold: bool = False,
        kv_unified: bool = False,
    ) -> InstanceInfo:
        """Plan, evict if needed, launch. Caller must hold the per-model lock.

        Loads are also serialised machine-wide behind ``_load_gate`` (D29).
        The planner decides against *live* free VRAM, and a child that is
        still loading has not yet taken the memory its plan says it will:
        two different cold models requested at once were each planned as if
        the other did not exist, both children launched onto the same cards,
        one died with ``CUDA error: out of memory``, its one transient retry
        evicted the other -- idle for the instant between "ready" and its
        client's first request -- and that client's request then hit a dead
        child. Behind the gate the second load plans after the first has
        actually allocated, and either fits beside it or is refused with the
        numbers. The per-model lock is taken first, then the gate, everywhere,
        so the two cannot deadlock.
        """
        # D66, before this load is marked in flight, holds worse-tier traffic
        # or queues at the gate: a doomed tier-1 load would otherwise 503 other
        # models' requests for as long as it took the engine to say no.
        self._refuse_unsupported(record)
        if self._load_gate.locked():
            log.info(
                "waiting for another model load to finish before planning",
                model_id=record.id,
                queued=sum(self._load_waiters.values()),
                priority=priority,
            )
        # Visible in /health.busy.loading from the moment the load is asked
        # for, gate wait included: a load queued behind another one is still a
        # load in flight, and "the box was idle when we looked" must not be
        # true only between the gate and the spawn.
        self._loading.add(record.id)
        self._load_marks[record.id] = self._unload_marks.get(record.id, 0)
        # The hold spans the same window (D46): from the moment a chat/agent
        # load is asked for -- its gate wait very much included -- until it
        # settles either way, worse-tier traffic is refused at admission.
        if hold:
            self._priority_holds[record.id] = priority
        try:
            await self._load_gate.acquire(priority)
            try:
                self._refuse_if_unloaded(record.id)
                return await self._load_gated(
                    record,
                    ctx_size=ctx_size,
                    kv_cache_type=kv_cache_type,
                    kv_cache_type_v=kv_cache_type_v,
                    parallel=parallel,
                    reload_of=reload_of,
                    force=force,
                    source=source,
                    evict_busy=force if evict_busy is None else evict_busy,
                    allow_evict=allow_evict,
                    require_resident=require_resident,
                    priority=priority,
                    kv_unified=kv_unified,
                )
            finally:
                self._load_gate.release()
        finally:
            self._loading.discard(record.id)
            self._load_marks.pop(record.id, None)
            self._loading_devices.pop(record.id, None)
            if hold:
                self._priority_holds.pop(record.id, None)
            # Bring back what this load displaced, where it still fits --
            # also on failure: the victims are already gone either way (D46).
            self._kick_restore()

    async def _load_gated(
        self,
        record: ModelRecord,
        *,
        ctx_size: int | None,
        kv_cache_type: Any,
        kv_cache_type_v: Any = None,
        parallel: int | None,
        reload_of: str | None = None,
        force: bool = False,
        source: str = "api",
        evict_busy: bool | None = None,
        allow_evict: bool | None = None,
        require_resident: bool = False,
        priority: int = PRIORITY_BACKGROUND,
        kv_unified: bool = False,
    ) -> InstanceInfo:
        teardowns = getattr(self.supervisor, "teardowns_finished", None)
        if teardowns is not None:
            # First, because nothing between the checks below and the stop of a
            # resident may yield.
            await teardowns()
            self._refuse_if_unloaded(record.id)
        existing = self.supervisor.get(record.id)
        if require_resident and (existing is None or existing.state != "ready"):
            # A relocation of a model that is no longer resident is not a
            # load: the rebalancer previewed a move for an idle child, and if
            # the TTL sweep unloaded it while the move waited at the gate,
            # the right outcome is "nothing" -- a cold load here would
            # resurrect a model nobody asked for, onto cards it was never
            # planned against (D42). Checked here rather than in the caller
            # because the gate wait *is* the window.
            raise ModelNotResidentError(
                f"'{record.id}' is no longer resident; there is nothing to relocate"
            )
        if reload_of is not None and (existing is None or existing.state != "ready"):
            # The resident child went away while we waited for the gate (a
            # crash, a TTL unload): there is nothing to replace, so this is an
            # ordinary load.
            reload_of = None
        interrupt_ok = force if evict_busy is None else evict_busy
        if (
            reload_of is not None
            and not interrupt_ok
            and existing is not None
            and existing.active_requests > 0
        ):
            # The box was idle when the caller looked, but that look was
            # before the per-model lock and the D29 gate -- a wait behind
            # another load is minutes, and ensure_loaded hands a ready
            # resident to requests with no lock at all. The reload licence
            # without the interrupt licence (D36/D42) has to be re-checked
            # here, where nothing between this line and supervisor.stop()
            # yields to the event loop; evict_busy alone cannot do it,
            # because the planner never sees the resident it is replacing.
            raise self._busy_reload(existing)
        if existing is not None and existing.state == "loading" and reload_of is None:
            # The supervisor is already bringing this child up -- its crash
            # watcher relaunching it after an exit. Planning again would launch
            # nothing (start() returns the in-flight instance) but could evict
            # bystanders for a placement that is already decided, and the
            # caller would then be handed a "loading" instance and forward a
            # request to a port nobody is listening on yet. Wait for that
            # start to settle instead; only a start that fails falls through
            # to a fresh plan.
            settled = await self._await_settled(record.id)
            if settled is not None:
                return settled
            # Unloaded meanwhile: say so before anybody is evicted for it.
            self._refuse_if_unloaded(record.id)
            still = self.supervisor.get(record.id)
            if still is not None and still.state == "loading":
                # Between two tries of a crash loop, or a load that hangs. A new
                # start would hand this very child back as if it were ready.
                raise ModelBusyError(
                    f"'{record.id}' crashed and is still being started again. Retry "
                    f"shortly, or unload it to give up on that.",
                    details={"busy": self.busy_snapshot(), "retry_after_s": BUSY_RETRY_AFTER_S},
                )

        # D66 backstop, behind the gate and before the lease profile, the planner
        # and any eviction: every internal caller (pin reconciler, rebalancer,
        # restore, autoload, smoke test, benchmarks) reaches the spawn through
        # here, and the build may have changed while this load queued.
        self._refuse_unsupported(record)
        record, parallel_auto = self._apply_lease_profile(record)
        harmony = record_uses_harmony(record)
        reasoning_format, reasoning_source = effective_reasoning_format(
            record.settings.reasoning_format,
            self.config.models.default_reasoning_format,
            harmony=harmony,
        )
        if harmony and reasoning_source == "harmony":
            # D82: said once per model so an operator reading the launch line
            # knows why this child got a flag the global default does not give.
            emit = log.info if first_time("harmony_reasoning", record.id) else log.debug
            emit(
                "harmony model extracts its analysis",
                model_id=record.id,
                reasoning_format=reasoning_format,
                detail=(
                    "gpt-oss/harmony under reasoning_format none returns raw channel "
                    "markup in content and breaks multi-turn chats (D82); set the "
                    "model's reasoning_format to override"
                ),
            )
        elif harmony and reasoning_format == "none":
            emit = log.warning if first_time("harmony_reasoning", record.id) else log.debug
            emit(
                "harmony model loads with reasoning_format none",
                model_id=record.id,
                detail=(
                    "content will carry raw harmony markup; a client that sends it back "
                    "as history gets 500s from the engine's gpt-oss parser a few turns "
                    "in. StudioForge repairs such history on the way in (D82), but "
                    "'deepseek' is the setting that avoids it"
                ),
            )
        elif record.capabilities.thinking and not (
            record.settings.reasoning_format
            or self.config.models.default_reasoning_format != "none"
        ):
            # The failure mode lands on the CLIENT: channel markers arrive
            # inline in message.content and look like model damage there, so
            # the one place that knows both facts -- thinking arch, no format
            # -- says so at load time (D12 keeps "none" as the default). It
            # describes a setting, not a load: WARNING once per model per
            # process, DEBUG after (136 identical lines 09-13..09-22, D69 §16).
            emit = log.warning if first_time("reasoning_format", record.id) else log.debug
            emit(
                "thinking model loads with no reasoning_format",
                model_id=record.id,
                detail=(
                    "thoughts will arrive inline in content; set the model's "
                    "reasoning_format (usually 'deepseek') to move them to "
                    "reasoning_content"
                ),
            )
        draft = self._draft_for(record)
        adapters = self._adapters_for(record)

        plan_result = self.planner.plan_load(
            record,
            ctx_size=ctx_size,
            kv_cache_type=kv_cache_type,
            kv_cache_type_v=kv_cache_type_v,
            parallel=parallel,
            loaded=self.supervisor.list(),
            draft=draft,
            adapters=[a for a, _ in adapters],
            reload_of=reload_of,
            parallel_auto=parallel_auto,
            # A model serving a request is never evicted to make room for
            # another one (D36); only an explicit force=true from a caller who
            # can see what they are interrupting overrides that, and a JIT load
            # can never set it. A caller that needs force's RELOAD half without
            # that licence passes evict_busy=False explicitly.
            evict_busy=interrupt_ok,
            # None defers to planner.on_insufficient; the rebalancer's move
            # carries its preview's allow_evict=False so that a world that
            # changed between preview and gate is refused, not evicted (D42).
            allow_evict=allow_evict,
            source=source,
            priority=priority,
            kv_unified=kv_unified,
        )

        if isinstance(plan_result, LoadRejected):
            if reload_of is not None:
                log.warning(
                    "forced reload refused; the running instance is kept",
                    model_id=record.id,
                    reason=plan_result.reason,
                )
                plan_result.suggestions.append(
                    f"the running instance of {reload_of} was left loaded with its "
                    f"previous settings; nothing was unloaded"
                )
            if plan_result.reason_code == "gpu_leased" and not plan_result.leases:
                raise self._spoken_for(record.id)
            raise self._vram_error(plan_result)

        plan: LoadPlan = plan_result
        self._refuse_without_memory(record, plan, reload_of=reload_of)
        # From here to the settle this load is headed for these cards and only
        # these (D87, A-10): a lease grant elsewhere need not wait for it.
        self._loading_devices[record.id] = frozenset(int(d) for d in plan.devices)
        victims = list(plan.evict_model_ids)
        if reload_of is not None:
            # Last: each stop yields, and a victim that became busy meanwhile refuses
            # the load below. A refusal must leave this model serving (D30).
            victims = [v for v in victims if v != reload_of] + [reload_of]
        for victim in victims:
            if victim == reload_of:
                resident = self.supervisor.get(victim)
                if resident is not None and resident.active_requests > 0 and not interrupt_ok:
                    raise self._busy_reload(resident)
                log.info("stopping the running instance for a forced reload", model_id=victim)
            else:
                # The plan chose this victim while it was idle, but each stop
                # above yields for a child teardown -- it may be serving by
                # now, and D36 says a stream is never killed to make room
                # without the explicit licence. Refusing here leaves earlier
                # victims stopped; their restore entries stand, and the
                # _kick_restore in _load_locked's finally brings the active
                # ones back.
                inst = self.supervisor.get(victim)
                if inst is not None and inst.active_requests > 0 and not interrupt_ok:
                    raise ModelBusyError(
                        f"'{victim}' picked up {inst.active_requests} request(s) after "
                        f"the plan chose it for eviction; loading '{record.id}' now "
                        f"would interrupt them. Retry shortly.",
                        details={
                            "busy": self.busy_snapshot(),
                            "busy_models": _busy_rows([inst]),
                            "retry_after_s": BUSY_RETRY_AFTER_S,
                        },
                    )
                self._note_displaced(record, victim, priority=priority)
                self._record_eviction(victim, reason="plan", evicted_by=record.id)
                log.info(
                    "evicting to make room", victim=victim, for_model=record.id, priority=priority
                )
            await self.supervisor.stop(victim)

        self._refuse_if_unloaded(record.id)
        engine = self.engine_choice(record)
        engine_tag = engine.tag
        if engine.source in ("rule", "automatic"):
            log.info(
                "engine chosen for the model",
                model_id=record.id,
                engine_tag=engine.tag,
                source=engine.source,
                reason=engine.reason,
            )
        try:
            instance = await self._start_with_retry(
                record,
                plan,
                engine_tag=engine_tag,
                draft=draft,
                adapters=adapters,
                ctx_size=ctx_size,
                kv_cache_type=kv_cache_type,
                kv_cache_type_v=kv_cache_type_v,
                parallel=parallel,
                source=source,
                parallel_auto=parallel_auto,
                allow_evict=allow_evict,
                priority=priority,
                kv_unified=kv_unified,
            )
        except ModelLoadError as exc:
            # D66: "unknown model architecture" / "unknown pre-tokenizer type"
            # becomes the typed 400 and is remembered for this file and build;
            # anything else propagates unchanged. Either way the failure is kept
            # for the listings, which would otherwise just say "stopped".
            try:
                self._raise_if_rejected_at_startup(record, exc)
            except UnsupportedArchitectureError as typed:
                self._note_load_failure(record, typed)
                raise
            if not exc.details.get("cancelled"):
                self._note_load_failure(record, exc)
            raise
        except StudioForgeError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            raise ModelLoadError(f"failed to start '{record.id}': {exc}") from exc

        if self.engine_library is not None:
            instance.engine_source = engine.source
        # A launch that worked supersedes the one that did not (D66).
        self._last_load_failure.pop(record.id, None)
        # The supervisor only knows the raw per-model setting, which is usually
        # None. The EFFECTIVE ttl -- global default folded in, and 0 for pinned --
        # lives here, and both the TTL sweeper and the planner's pinned check read
        # it off the instance. Without this, models.default_ttl_s never applied
        # (nothing idle-unloaded) and a pinned model was not recognised as
        # pinned, so the planner would happily evict it.
        self.apply_effective_ttl(record, instance)
        # Any successful load -- JIT, GUI, MCP, the reconciler itself -- means
        # the model is wanted up again: an earlier explicit unload no longer
        # holds the pin back, and a failing reload's backoff starts over (D41).
        self._pin_suppressed.discard(record.id)
        self._pin_retry.pop(record.id, None)
        # A fresh load of this model supersedes any pending restore of it.
        self._restore_entries.pop(record.id, None)
        self.registry.touch(record.id)
        # The instance carries the pid, and the pid is what makes the
        # observation about *this* child rather than about the whole card.
        actual = self._record_actual_vram(record, instance.plan or plan, instance)
        await self._enforce_post_load_headroom(record, instance.plan or plan, actual)
        return instance

    def _busy_reload(self, resident: InstanceInfo) -> ModelBusyError:
        return ModelBusyError(
            f"'{resident.model_id}' is serving {resident.active_requests} request(s); "
            f"reloading it now would interrupt them. Wait for the stream(s) to "
            f"finish, or pass force=true to load_model to do it anyway.",
            details={
                "busy": self.busy_snapshot(),
                "busy_models": _busy_rows([resident]),
                "retry_after_s": BUSY_RETRY_AFTER_S,
                "loaded_by": resident.loaded_by,
            },
        )

    async def _enforce_post_load_headroom(
        self, record: ModelRecord, plan: LoadPlan, actual_bytes: int | None
    ) -> None:
        """Unload and 507 a load that ran over its plan into a card's headroom (D92).

        The observation above is already recorded, so D51 plans the next load of
        this configuration from the measurement: a retry with the same shape is
        refused up front with "reduce parallel from N to M", and an auto-sized
        one gets the smaller slot count. Measurement failures never refuse a
        load -- no number is not evidence of an overrun.
        """
        if not actual_bytes or not self.config.planner.post_load_headroom_check:
            return
        try:
            gpus = list(self.planner.probe.list_gpus())
        except Exception as exc:  # pragma: no cover - a probe hiccup never fails a load
            log.debug("post-load headroom check skipped: no gpu snapshot", error=str(exc))
            return
        short = post_load_headroom_shortfall(
            plan,
            int(actual_bytes),
            gpus,
            headroom_fraction=float(self.config.planner.headroom_fraction),
        )
        if not short:
            return
        planned = int(plan.estimate.total_bytes)
        over_pct = (int(actual_bytes) - planned) / planned * 100.0 if planned else 0.0
        cards = ", ".join(
            f"CUDA{row['device']} {row['free_bytes'] / GB:.1f} GiB free "
            f"(headroom {row['headroom_bytes'] / GB:.1f} GiB)"
            for row in short
        )
        log.error(
            "load ran over its plan into the headroom; unloading it",
            model_id=record.id,
            planned_mb=round(planned / MB),
            actual_mb=round(int(actual_bytes) / MB),
            over_pct=round(over_pct, 1),
            ctx=plan.ctx_size,
            parallel=plan.parallel,
            devices=plan.devices,
            short=short,
            detail=(
                "an over-full card on Windows pages the child's memory and serves at a "
                "fraction of its speed with no error (D92); the measurement is kept, so "
                "the next plan of this configuration is sized from it"
            ),
        )
        await self.supervisor.stop(record.id)
        fewer = max(1, int(plan.parallel) - 1)
        raise InsufficientVramError(
            f"Loaded '{record.id}' measured {int(actual_bytes) / GB:.2f} GiB against "
            f"{planned / GB:.2f} GiB planned (+{over_pct:.1f}%), leaving {cards}; it was "
            f"unloaded rather than served from an over-full card, which runs many times "
            f"slower without an error. The measurement is recorded: retry and the plan "
            f"is sized from it (with {int(plan.parallel)} slots at this context, try "
            f"{fewer}).",
            details={
                "reason": "post_load_overrun",
                "planned_bytes": planned,
                "actual_bytes": int(actual_bytes),
                "over_pct": round(over_pct, 1),
                "short_devices": short,
                "requested_parallel": int(plan.parallel),
                "max_parallel_that_fits": None,
                "suggestions": [
                    f"reduce parallel from {int(plan.parallel)} to {fewer}",
                    "or reduce the context per slot",
                ],
            },
        )

    def _refuse_without_memory(
        self, record: ModelRecord, plan: LoadPlan, *, reload_of: str | None
    ) -> None:
        """507 ``insufficient_memory`` before anything is evicted, when the system's commit charge
        would not leave ``planner.min_commit_free_gb`` (D111).

        What a model takes on the cards counts against it on Windows, so the plan's own figures
        are the estimate, for this model and for those that make room for it.
        """
        reserve = self.config.planner.min_commit_free_gb
        free = self.commit_free_gib() if self.commit_free_gib is not None and reserve else None
        if free is None:
            return
        need = sum(plan.per_gpu_bytes.values()) / GIB + LOAD_OVERHEAD_GIB
        leaving = {*plan.evict_model_ids, *([reload_of] if reload_of is not None else [])}
        given = sum(
            sum(Planner.instance_footprint(i).values())
            for i in self.supervisor.list()
            if i.model_id in leaving
        )
        if free + given / GIB - need >= reserve:
            return
        log.warning(
            "load refused: the system would run out of memory",
            model_id=record.id,
            commit_free_gib=round(free, 1),
            needed_gib=round(need, 1),
            reserve_gib=reserve,
        )
        raise InsufficientMemoryError(
            f"Loading '{record.id}' takes about {need:.1f} GiB of system memory (commit charge); "
            f"{free:.1f} GiB is free and {reserve:g} GiB of it is kept free. The graphics cards "
            f"have room.",
            details={
                "required_bytes": int(sum(plan.per_gpu_bytes.values())),
                "required_commit_gib": round(need, 2),
                "commit_free_gib": round(free, 2),
                "reserve_gib": reserve,
                "retry_after_s": MEMORY_RETRY_AFTER_S,
            },
        )

    def _spoken_for(self, model_id: str) -> ModelBusyError:
        """No lease is in the way: the broker keeps the cards for somebody else for now (D112)."""
        return ModelBusyError(
            f"the cards that '{model_id}' could use are reserved, or kept for work that comes "
            f"first. Retry shortly.",
            code="priority_hold",
            details={
                "retry_after_s": BUSY_RETRY_AFTER_S,
                "priority_hold": {"model_id": model_id, "priority": PRIORITY_CHAT},
            },
        )

    def _note_displaced(self, for_record: ModelRecord, victim: str, *, priority: int) -> None:
        """Remember a recently-active victim of a chat/agent load, to bring back (D46).

        Only tier-1/2 loads restore their victims: background-vs-background
        eviction is the pre-D46 LRU world, where a reload would be churn. A
        victim that was not recently active stays unloaded -- that is the
        deal: the user's chat takes the cards, the idle background model has
        no standing claim on coming back.
        """
        if priority >= PRIORITY_BACKGROUND:
            return
        instance = self.supervisor.get(victim)
        if instance is None or instance.plan is None:
            return
        now = time.time()
        last = instance.last_activity_at or instance.started_at or 0.0
        active = instance.active_requests > 0 or (now - last) <= RESTORE_ACTIVE_WINDOW_S
        if not active:
            log.info(
                "displaced model was idle and stays unloaded",
                model_id=victim,
                idle_s=round(now - last),
                for_model=for_record.id,
            )
            return
        self._restore_entries[victim] = _RestoreEntry(
            model_id=victim,
            priority=instance.priority,
            evicted_at=now,
            **reload_settings(instance.plan),
        )
        log.info(
            "displaced model was recently active; it is reloaded after the "
            "priority load where it fits",
            model_id=victim,
            for_model=for_record.id,
        )

    def _record_eviction(
        self,
        victim: str,
        *,
        reason: str,
        evicted_by: str | None = None,
        decision: str | None = None,
    ) -> None:
        """Append one event to the eviction ring. Call BEFORE the stop.

        ``reason`` is a small closed set -- ``plan`` (a load's eviction/
        preemption), ``oom-retry``, ``ttl``, ``lease``, ``removed`` -- so a
        client can filter without parsing prose.
        """
        instance = self.supervisor.get(victim)
        self._evictions.append(
            {
                "ts": time.time(),
                "evicted": victim,
                "evicted_by": evicted_by,
                "reason": reason,
                "freed_bytes": (
                    sum(Planner.instance_footprint(instance).values())
                    if instance is not None
                    else 0
                ),
                "priority": instance.priority if instance is not None else None,
                # The broker's: ``ref`` in ``GET /api/broker/v1/decisions`` says why.
                **({"decision": decision} if decision is not None else {}),
            }
        )

    def evictions(self, since: float | None = None) -> list[dict[str, Any]]:
        """Eviction events, oldest first; ``since`` filters by timestamp."""
        return [dict(e) for e in self._evictions if since is None or e["ts"] >= since]

    def note_client(self, *, host: str | None, label: str | None, model_id: str) -> None:
        """Count one inference request against its source.

        ``label`` is the optional ``X-SF-Client`` header -- self-declared, so
        it names cooperating clients nicely and falls back to the peer address
        for the ones the attribution exists to catch.
        """
        who = (label or "").strip() or (host or "").strip() or "in-process"
        self._client_events.append((time.time(), who, model_id))

    def clients_snapshot(self, *, window_s: float = 3600.0) -> list[dict[str, Any]]:
        """Requests by source over the trailing window, busiest first."""
        cutoff = time.time() - window_s
        rollup: dict[str, dict[str, Any]] = {}
        for ts, who, model_id in self._client_events:
            if ts < cutoff:
                continue
            entry = rollup.setdefault(
                who, {"client": who, "requests": 0, "last_seen": 0.0, "models": {}}
            )
            entry["requests"] += 1
            entry["last_seen"] = max(entry["last_seen"], ts)
            entry["models"][model_id] = entry["models"].get(model_id, 0) + 1
        return sorted(rollup.values(), key=lambda e: -int(e["requests"]))

    def _kick_restore(self) -> None:
        """Start the single-flight restore pass when displaced models wait on it."""
        if not self._restore_entries or self._draining:
            # A load that was parked at the gate when stop() ran can finish
            # during the drain; its kick must not spawn a task into shutdown.
            return
        if self._restore_task is not None and not self._restore_task.done():
            return
        self._restore_task = asyncio.create_task(
            self._restore_evicted(), name="sf-priority-restore"
        )

    async def _restore_evicted(self) -> None:
        """Reload the recently-active models a priority load displaced (D46).

        One attempt per entry, best tier first and earliest eviction within a
        tier, each with the exact settings tuple it ran with before (the D42
        five-field reload) on whatever cards the planner now picks -- with no
        eviction licence at all, so a restore can never displace anything in
        turn. An entry that no longer fits is dropped, not retried: "if it
        fits, reload it" was the promise, and a wants-list that lingers is the
        pin reconciler's job, not this pass's.
        """
        while self._restore_entries:
            if self._draining:
                # A shutdown mid-window: do not spawn children into the drain.
                self._restore_entries.clear()
                return
            model_id = min(
                self._restore_entries,
                key=lambda mid: (
                    self._restore_entries[mid].priority,
                    self._restore_entries[mid].evicted_at,
                ),
            )
            entry = self._restore_entries.pop(model_id)
            if self.supervisor.get(model_id) is not None:
                continue  # already back -- a JIT request beat this pass to it
            if model_id in self._pin_suppressed:
                continue  # explicitly unloaded meanwhile; down stays down (D41)
            try:
                await self.load(
                    model_id,
                    ctx_size=entry.ctx_size,
                    kv_cache_type=entry.kv_cache_type,
                    kv_cache_type_v=entry.kv_cache_type_v,
                    parallel=entry.parallel,
                    kv_unified=entry.kv_unified,
                    source="priority-restore",
                    evict_busy=False,
                    allow_evict=False,
                    priority=entry.priority,
                    hold_traffic=False,
                    # The server reproducing a shape it already launched, not a
                    # user stating a count: a cap lowered under the resident
                    # must not be the reason a displaced model cannot be put
                    # back -- the same tolerance the legacy settings-row hole
                    # grants a plain JIT load (D48).
                    enforce_parallel_cap=False,
                )
                log.info(
                    "restored after a priority eviction",
                    model_id=model_id,
                    priority=entry.priority,
                    ctx_size=entry.ctx_size,
                )
            except (InsufficientVramError, ModelBusyError) as exc:
                log.info(
                    "displaced model stays unloaded: no room left after the priority load",
                    model_id=model_id,
                    reason=getattr(exc, "message", str(exc)),
                )
            except StudioForgeError as exc:
                log.warning(
                    "restore after a priority eviction failed",
                    model_id=model_id,
                    error=getattr(exc, "message", str(exc)),
                )
            except Exception:  # pragma: no cover - defensive
                log.exception("restore after a priority eviction crashed", model_id=model_id)

    #: How often a caller waiting on an in-flight start re-checks it.
    SETTLE_POLL_S = 0.25

    async def _await_settled(self, model_id: str) -> InstanceInfo | None:
        """Wait for an in-flight start of ``model_id`` to reach a terminal state.

        Returns the instance once it is ``ready``; ``None`` when it failed,
        vanished, or is still loading after the configured load timeout.
        """
        deadline = time.monotonic() + float(self.config.gateway.load_timeout_s) + 5.0
        while time.monotonic() < deadline:
            instance = self.supervisor.get(model_id)
            if instance is None or instance.state != "loading":
                return instance if instance is not None and instance.state == "ready" else None
            await asyncio.sleep(self.SETTLE_POLL_S)
        log.warning(
            "an in-flight start has not settled",
            model_id=model_id,
            waited_s=round(float(self.config.gateway.load_timeout_s) + 5.0),
        )
        return None

    def _vram_error(self, rejected: LoadRejected) -> InsufficientVramError:
        """Turn a planner refusal into the 507, keeping every number with it.

        Two machine-readable additions for prose clients match today (D87, the
        B.0 fragile-item table), the prose itself untouched: every refusal
        carries ``requested_parallel`` beside ``max_parallel_that_fits`` (the
        numbers inside "reduce parallel from N to M"; ``None`` when nothing was
        estimated), and a ``gpu_leased`` whose words are "a lease is not a
        default to override" carries ``reason: "lease_not_default"``.
        ``busy_models`` rows gain ``in_flight`` (= ``active_requests``).
        """
        lease = rejected.leases[0] if rejected.leases else None
        retry = rejected.retry_after_s
        if retry is None and lease is not None:
            # A lease with no TTL has no clock to count down, so fall back to a
            # short re-ask interval rather than "never retry" (D53).
            retry = lease.get("retry_after_s") or LEASE_OPEN_ENDED_RETRY_S
        message = rejected.message()
        reason = (
            {"reason": "lease_not_default"}
            if rejected.reason_code == "gpu_leased" and "a lease is not a default" in message
            else {}
        )
        return InsufficientVramError(
            message,
            # A lease is not a shortfall: the box has the VRAM, somebody else
            # has the promise. Same 507 -- clients already branch on it -- but
            # a code they can switch on instead of matching the word "leased".
            # ``None`` leaves the class default (``insufficient_vram``) intact.
            code=rejected.reason_code or None,
            details={
                **reason,
                "required_bytes": rejected.required_bytes,
                "available_bytes": rejected.available_bytes,
                "per_gpu_free": rejected.per_gpu_free,
                "max_ctx_that_fits": rejected.max_ctx_that_fits,
                "max_parallel_that_fits": rejected.max_parallel_that_fits,
                "requested_parallel": _requested_parallel(rejected),
                "suggestions": rejected.suggestions,
                "notes": rejected.notes,
                # Who is holding the VRAM: on a shared GPU box this is usually
                # the actual answer to "why did this stop working".
                "vram_holders": [h.model_dump() for h in rejected.vram_holders],
                # MiB; the bytes twin beside it (D64, CR-5).
                "estimate_mb": rejected.estimate.breakdown_mb(),
                "estimate_bytes": _estimate_bytes_of(rejected.estimate),
                # A box that is BUSY rather than full: these models would have
                # freed the VRAM but are serving right now, so the refusal is
                # worth retrying and says how long to wait (D36).
                "busy_models": _with_in_flight(rejected.busy_models),
                "retry_after_s": retry,
                # A box that is LEASED rather than full. ``lease`` is the one
                # standing in the way (the common case, and what a client
                # renders); ``leases`` is all of them.
                "lease": lease,
                "leases": rejected.leases,
            },
        )

    async def _start_with_retry(
        self,
        record: ModelRecord,
        plan: LoadPlan,
        *,
        engine_tag: str | None,
        draft: ModelRecord | None,
        adapters: Sequence[tuple[AdapterRecord, float]],
        ctx_size: int | None = None,
        kv_cache_type: Any = None,
        kv_cache_type_v: Any = None,
        parallel: int | None = None,
        source: str = "api",
        parallel_auto: bool = False,
        allow_evict: bool | None = None,
        priority: int = PRIORITY_BACKGROUND,
        kv_unified: bool = False,
    ) -> InstanceInfo:
        """Launch the child, retrying **once** after a transient OOM.

        Models intermittently die at launch with an allocation failure -- most
        often during a swap, while the outgoing model's VRAM is still being
        released by the driver -- and the identical load succeeds moments
        later. That is worth one retry.

        The retry only happens after evicting the LRU unpinned model, and only
        when there is one to evict. Retrying without changing anything is
        pointless: the same argv against the same hardware fails the same way,
        so the second attempt costs a load timeout and produces the same error.
        Freeing memory is what makes the second attempt a *different* attempt.

        A configuration error (bad flag, missing file, unsupported
        architecture) is never retried -- see :func:`classify_load_failure`.

        A **crash** that the eviction retry does not handle (:func:`startup_crash`)
        gets one more launch of the same plan, evicting nothing: see
        :meth:`_retry_after_crash` (D99). Either way a load launches at most
        twice.

        A load planned with ``allow_evict=False`` (the D42 relocation) does
        not evict to retry either: the retry's whole point is to change the
        conditions by freeing a bystander, and that is exactly the licence
        such a load does not have. The trade-off is honest -- the resident
        was already stopped for the reload (D30 plans before it unloads, but
        the launch itself failed), so the model stays down until the next JIT
        request or the pin reconciler, which is what any forced reload that
        dies at launch leaves behind today.
        """
        try:
            return await self.supervisor.start(
                record,
                plan,
                engine_tag=engine_tag,
                draft=draft,
                adapters=adapters,
                source=source,
                priority=priority,
            )
        except ModelLoadError as exc:
            if exc.details.get("cancelled"):
                raise  # it says itself that the model was unloaded while it was loading
            # Unloaded while the dead child was being cleared away: no second try.
            self._refuse_if_unloaded(record.id)
            stderr = exc.details.get("stderr")
            tail = [str(line) for line in stderr] if isinstance(stderr, list) else []
            kind = classify_load_failure(tail)
            crashed = startup_crash(exc.details)
            retry_crash = functools.partial(
                self._retry_after_crash,
                record,
                plan,
                exc,
                engine_tag=engine_tag,
                draft=draft,
                adapters=adapters,
                source=source,
                priority=priority,
            )
            if kind != "transient":
                if crashed:
                    return await retry_crash()
                raise
            if allow_evict is False:
                if crashed:
                    return await retry_crash()
                log.warning(
                    "transient load failure; a no-evict load does not evict to retry",
                    model_id=record.id,
                )
                raise
            victim = self._eviction_candidate(
                exclude=record.id, for_priority=priority, devices=plan.devices
            )
            if victim is None:
                if crashed:
                    return await retry_crash()
                log.warning(
                    "load failed transiently but nothing can be evicted; not retrying",
                    model_id=record.id,
                    reason="a retry with identical conditions would fail identically",
                )
                raise
            log.warning(
                "transient load failure; evicting and retrying once",
                model_id=record.id,
                victim=victim,
            )
            # Same restore promise as a planner-chosen victim (D46): a
            # recently-active model displaced by the retry comes back too.
            self._note_displaced(record, victim, priority=priority)
            self._record_eviction(victim, reason="oom-retry", evicted_by=record.id)
            await self.supervisor.stop(victim)
            # The first plan is protected by _gpus_as_if_gone credit; this
            # re-plan is not -- the victim is already out of supervisor.list()
            # -- and it reads live NVML, which hands memory back a beat after
            # the process is gone. Without the settle a re-plan on an empty
            # card was a 507 insufficient_vram (audit 2026-09-09, F6).
            await self._settle_vram()
            self._refuse_if_unloaded(record.id)

        # Re-plan: free VRAM has changed, so placement and context may too.
        # The caller's explicit overrides (ctx_size/kv/parallel) must survive
        # the retry -- replanning without them would silently load the model
        # with a different context than the one the user asked for -- and so
        # must a shared pool (D72), or the retry would launch ctx_size per slot.
        replanned = self.planner.plan_load(
            record,
            ctx_size=ctx_size,
            kv_cache_type=kv_cache_type,
            kv_cache_type_v=kv_cache_type_v,
            parallel=parallel,
            loaded=self.supervisor.list(),
            draft=draft,
            adapters=[a for a, _ in adapters],
            parallel_auto=parallel_auto,
            allow_evict=allow_evict,
            priority=priority,
            kv_unified=kv_unified,
        )
        if isinstance(replanned, LoadRejected):
            raise self._vram_error(replanned)
        if record.id in self._loading_devices:
            # The retry may land elsewhere; a grant must judge the new cards (A-10).
            self._loading_devices[record.id] = frozenset(int(d) for d in replanned.devices)
        # The replan may carry victims of its own -- routinely so for a
        # tier-1/2 load, whose preemption credit lists the lower-tier
        # residents on its chosen cards (D46). Launching without stopping
        # them spawns the child into VRAM the plan only imagined free.
        for victim in replanned.evict_model_ids:
            inst = self.supervisor.get(victim)
            if inst is None:
                continue
            if inst.active_requests > 0:
                # As for the first plan's victims: idle when the plan chose it, and
                # each stop yields (D36). This plan never had the licence to interrupt.
                raise ModelBusyError(
                    f"'{victim}' picked up {inst.active_requests} request(s) after "
                    f"the plan chose it for eviction; loading '{record.id}' now "
                    f"would interrupt them. Retry shortly.",
                    details={
                        "busy": self.busy_snapshot(),
                        "busy_models": _busy_rows([inst]),
                        "retry_after_s": BUSY_RETRY_AFTER_S,
                    },
                )
            self._note_displaced(record, victim, priority=priority)
            self._record_eviction(victim, reason="oom-retry", evicted_by=record.id)
            log.info("evicting to make room on the retry", victim=victim, for_model=record.id)
            await self.supervisor.stop(victim)
        self._refuse_if_unloaded(record.id)
        instance = await self.supervisor.start(
            record,
            replanned,
            engine_tag=engine_tag,
            draft=draft,
            adapters=adapters,
            source=source,
            priority=priority,
        )
        log.info("load succeeded on retry", model_id=record.id)
        return instance

    async def _retry_after_crash(
        self,
        record: ModelRecord,
        plan: LoadPlan,
        crash: ModelLoadError,
        *,
        engine_tag: str | None,
        draft: ModelRecord | None,
        adapters: Sequence[tuple[AdapterRecord, float]],
        source: str,
        priority: int,
    ) -> InstanceInfo:
        """Launch the same plan once more after the engine crashed starting it (D99).

        2026-12-22: a child died with ``0xC0000409`` on a failed ``GGML_ASSERT``
        that had nothing to do with the card, the caller got a 502, and its own
        retry of the load worked 0.2 s later. ``start`` has confirmed the dead
        child is gone; this waits for its VRAM to come back, then launches the
        plan it already has. Nothing is evicted or re-planned, and the second
        failure is final: its message says there were two.
        """
        code = crash.details.get("exit_code")
        log.warning(
            "the engine crashed while loading; starting it once more",
            model_id=record.id,
            exit_code=code,
            reason=exit_code_words(code),
            output=crash.details.get("relevant_output"),
        )
        self._crash_retries.add(record.id)
        try:
            settle = getattr(self.supervisor, "settle_after_crash", None)
            if settle is not None:
                await settle(plan.devices)
            else:
                await self._settle_vram()
            if self._draining or record.id not in self._crash_retries:
                # Shut down, or unloaded by somebody, while it waited.
                raise crash
        finally:
            self._crash_retries.discard(record.id)
        try:
            instance = await self.supervisor.start(
                record,
                plan,
                engine_tag=engine_tag,
                draft=draft,
                adapters=adapters,
                source=source,
                priority=priority,
            )
        except ModelLoadError as exc:
            if not exc.details.get("cancelled"):
                mark_retried(exc)
            raise
        log.info("load succeeded on the second try after a crash", model_id=record.id)
        return instance

    async def _settle_vram(self) -> None:
        """Give the driver the supervisor's VRAM-settle beat after an eviction.

        A stand-in supervisor without ``vram_settle_s`` (tests, the catalog's
        throwaway managers) settles nothing: the wait is a courtesy to NVML, not
        a correctness step anything else depends on.
        """
        settle = float(getattr(self.supervisor, "vram_settle_s", 0.0) or 0.0)
        if settle > 0:
            await asyncio.sleep(settle)

    def _eviction_candidate(
        self,
        *,
        exclude: str,
        for_priority: int | None = None,
        devices: Sequence[int] | None = None,
    ) -> str | None:
        """Best eviction victim -- worst tier, LRU within it -- or None.

        ``for_priority`` keeps the D46 rule on the transient-OOM retry path
        too: a background load's retry may not free the chat model. A model a
        GPU lease names is never the victim of another model's retry, and with
        ``devices`` only a resident on those cards qualifies -- one elsewhere
        would be stopped for nothing (D87, A-9).
        """
        protected: set[str] = set()
        for lease in self.leases.all():
            if exclude not in lease.model_ids:
                protected.update(lease.model_ids)
        for instance in self.planner._evictable(self.supervisor.list(), for_priority=for_priority):
            if instance.model_id == exclude or instance.model_id in protected:
                continue
            if devices is not None and not Planner._frees_on(instance, devices):
                continue
            return instance.model_id
        return None

    def apply_effective_ttl(self, record: ModelRecord, instance: InstanceInfo) -> None:
        """Stamp the effective TTL onto a running instance (0 == pinned).

        The instance's own tier is passed explicitly rather than re-derived:
        it is the truth about what this child is serving as, and the fallback
        walk would only round-trip through the registry for an answer already
        in hand (D48).
        """
        instance.ttl_s = self.ttl_for(record, priority=instance.priority)

    def _retier_resident(self, record: ModelRecord, instance: InstanceInfo, tier: int) -> None:
        """Apply an explicit tier to a model that is already serving (D46/D48).

        Re-tiering a running model must reach the live instance: the planner's
        candidacy and :meth:`_effective_priority` read the tier there, so a
        memo the instance contradicts is a silent no-op and the "chat" model
        stays evictable as background.

        The TTL is restamped with it because the tier can change the effective
        TTL (``models.ttl_by_priority``). That deliberately discards any
        per-request ttl override standing on the instance -- a re-tier is a
        statement about what the model *is*, and the tier's TTL outranks one
        request's opinion about how long it should live -- which is why it is
        skipped while the map is empty (the shipped default): there the
        restamp cannot change the answer, and would throw the override away
        for nothing.

        Both explicit load routes go through here, so ``load`` and
        ``load_recommended`` agree about what an already-resident model looks
        like after a re-tier -- including for ``_persist_load_profile``'s
        ``refresh_ttl``, which then prices the tier that was just asked for
        rather than the stale one.
        """
        instance.priority = tier
        # Under D75 the tier no longer prices the timer, so a re-tier must not
        # throw away a duration a request stated.
        if self.config.models.ttl_by_priority and self.config.models.auto_unload_idle_s is None:
            self.apply_effective_ttl(record, instance)

    def effective_priority(self, model_id: str) -> int:
        """The tier this model is serving at, or would load at next (D46/D48).

        The public reading of the D48 ladder -- a running instance, then the
        memo of the last explicit load, then ``settings.priority``, then
        background -- for the API and GUI surfaces that report a model's tier.

        A **soft** answer for anything not currently loaded: it is what the
        next load would run at if nothing said otherwise, and an explicit
        ``priority`` on that load (or a re-tier in between) still wins.
        """
        return self._effective_priority(model_id)

    def effective_priority_for(self, record: ModelRecord) -> int:
        """:meth:`effective_priority` for an already-resolved serving record.

        Callers that have walked :meth:`serving_record` themselves -- the model
        listing does it once per row -- should use this rather than resolving
        the id a second time. Pass the SERVING record: a preset-only virtual
        model has no tier of its own, because it has no instance of its own.
        The same soft next-load caveat applies.
        """
        return self._effective_priority(record.id)

    def refresh_ttl(self, model_id: str) -> int | None:
        """Re-apply the effective TTL after settings change while loaded.

        Toggling `pinned` on a resident model has to take effect immediately;
        otherwise the pin would only apply on the next load, which is exactly
        when the user does not need it.
        """
        record = self.registry.resolve(model_id)
        # A persona riding its base has no instance under its own id; the timer
        # that matters is the serving record's (A-17).
        serving = self.serving_record(record) if record else None
        instance = self.supervisor.get(serving.id) if serving else None
        if serving is None or instance is None:
            return None
        self.apply_effective_ttl(serving, instance)
        return instance.ttl_s

    def set_pinned(self, model_id: str, pinned: bool) -> tuple[ModelRecord, int]:
        """Persist the pin and make it bite now. One implementation for every surface.

        The HTTP route, the GUI toggle and the MCP tool all used to compose
        ``save_settings`` + ``refresh_ttl`` themselves, and the GUI forgot the
        second half -- a pin that only applied on the next load. Returns the
        updated record and the effective TTL (0 == pinned).

        Pinning also re-arms the reconciler (D41): an explicit unload's
        suppression and any retry backoff are cleared, so a freshly pinned
        model is brought up by the next sweep rather than whenever the old
        bookkeeping expires.
        """
        record = self.registry.resolve(model_id)
        if record is None:
            raise ModelNotFoundError(model_id, known=self.registry.known_ids())
        settings = record.settings.model_copy(update={"pinned": pinned})
        updated = self.registry.save_settings(record.id, settings)
        effective = self.refresh_ttl(updated.id)
        if pinned:
            serving_id = self.serving_record(updated).id
            self._pin_suppressed.discard(serving_id)
            self._pin_retry.pop(serving_id, None)
        return updated, effective if effective is not None else self.ttl_for(updated)

    def _benchmark_owns(self, model_id: str) -> bool:
        """Whether a benchmark run currently owns this model's settings row."""
        return getattr(self.benchmarker, "benchmarking", None) == model_id

    def _refuse_unpersistable(self, requested: ModelRecord, serving: ModelRecord) -> None:
        """Raise if this model's resolved load profile must not be written (D48).

        Two refusals, both of which would otherwise be silent damage:

        * a preset-only virtual model serves on its *base*'s instance, so the
          profile that was resolved describes the base -- persisting it would
          rewrite the base's settings and, through them, every other persona
          sharing it. The caller is told to name the base id instead.
        * a benchmark rewrites these very fields per mode and restores them at
          the end (the same hazard the settings routes guard), so a write
          landing mid-run reaches SQLite and is then reverted in memory.
        """
        if serving.id != requested.id:
            raise BadRequestError(
                f"'{requested.id}' is a preset over '{serving.id}' and serves on that "
                f"model's instance, so the profile this call resolved belongs to "
                f"'{serving.id}'. Persisting it here would rewrite the base model's "
                f"settings and every other preset sharing it -- call load_recommended "
                f"with persist on '{serving.id}' if that is what you meant.",
                param="persist",
                details={"requested_model_id": requested.id, "serving_model_id": serving.id},
            )
        if self._benchmark_owns(serving.id):
            raise BadRequestError(
                f"'{serving.id}' is being benchmarked right now; the run rewrites the "
                f"same settings this would persist and would overwrite it. Wait for "
                f"the run to finish, or cancel it, then load with persist again.",
                code="model_benchmarking",
                param="persist",
            )

    def _persist_load_profile(
        self, record: ModelRecord, instance: InstanceInfo, priority: int | None
    ) -> None:
        """Freeze what actually launched into the model's saved settings (D48).

        The :meth:`set_pinned` shape -- save through the registry, then
        ``refresh_ttl`` so the change bites the resident instance rather than
        only the next load. Idempotent: running it twice writes the same row.

        ``priority`` is the caller's **explicit ask**, not the resolved tier:
        given, it becomes the model's standing tier; ``None``, whatever the row
        already said is left untouched. Writing the resolved tier instead meant
        a persist could capture another client's in-memory memo as this model's
        permanent setting, or materialise the implicit background default as
        though somebody had chosen it -- neither of which the caller said.

        ``devices`` is deliberately absent from what is written, for the reason
        :func:`reload_settings` omits it too: a placement is a one-shot load
        argument (D36), and the cards that happened to be free this minute are
        not a standing property of the model.

        This is **best-effort bookkeeping after a load that already
        succeeded**, so any save-time failure is a logged skip, never a raise:
        the model is loaded either way, and turning a good load into an error
        over the bookkeeping half is the worse answer. The known skips are a
        benchmark that started *during* this (multi-minute) load, the registry
        refusing the save itself -- most plausibly a resident whose slot count
        predates a ``max_parallel_cap`` lowered under it, which the cap
        cross-check (D48) will not store -- the record having been deleted
        while the walk ran, and whatever the storage layer raises on a bad day.

        The hard refusals are the ones :meth:`_refuse_unpersistable` makes
        *before* the walk -- a preset-only virtual model, or a benchmark already
        running -- and they are unchanged: still a 400, still before anything
        is loaded.
        """
        plan = instance.plan
        if plan is None:  # pragma: no cover - a ready instance always has a plan
            log.warning("nothing to persist: the instance carries no plan", model_id=record.id)
            return
        if plan.kv_unified:
            # The saved settings cannot express a shared pool (D72): written
            # as ctx_size + parallel, the next plain load would launch the pool
            # once per slot. The call refuses persist with kv_unified up front;
            # this covers a pool reached any other way (a resident handed back
            # to a caller that did not name the shape).
            log.warning(
                "not persisting a shared-pool load profile: the saved settings keep "
                "ctx_size per slot",
                model_id=record.id,
                ctx_size=int(plan.ctx_size),
                parallel=int(plan.parallel),
            )
            return
        if self._benchmark_owns(record.id):
            # A benchmark that started during this (multi-minute) load. Skipped
            # rather than raised: the load itself succeeded, and turning a
            # successful load into an error over the bookkeeping half would be
            # the worse answer.
            log.warning(
                "not persisting a load profile while this model is benchmarked",
                model_id=record.id,
            )
            return
        per_slot = int(plan.ctx_per_slot or plan.ctx_size)
        update: dict[str, Any] = {
            # settings.ctx_size is PER SLOT while a plan's ctx_size can be
            # the total -- the same correction reload_settings makes, and
            # for the same reason: writing the total here would quadruple
            # a four-slot model's ask on its next load.
            "ctx_size": per_slot,
            "kv_cache_type": plan.kv_cache_type,
            "kv_cache_type_v": plan.kv_cache_type_v,
            "parallel": int(plan.parallel),
        }
        if priority is not None:
            # Only an explicit ask is written; the key is absent otherwise, so
            # model_copy carries the row's own tier through unchanged.
            update["priority"] = priority
        settings = record.settings.model_copy(update=update)
        try:
            updated = self.registry.save_settings(record.id, settings)
        except StudioForgeError as exc:
            # The save-time validation refused the row this load resolved (the
            # reachable case: the early return for a model already resident at
            # the requested context hands back a plan whose slot count predates
            # a max_parallel_cap lowered afterwards, and the cap cross-check
            # (D48) will not store parallel above the cap), or the record was
            # deleted while this multi-minute walk ran. The load itself is done
            # and correct, so this is a skip like the benchmark race above.
            log.warning(
                "not persisting a load profile the settings save refused",
                model_id=record.id,
                error=getattr(exc, "message", str(exc)),
            )
            return
        except Exception as exc:  # noqa: BLE001 - bookkeeping never fails a good load
            # Everything below the registry: a raw sqlite error, a disk that
            # filled up. The contract for this helper is best-effort, and it
            # applies to the storage layer too.
            log.warning(
                "not persisting a load profile: the settings save failed",
                model_id=record.id,
                error=str(exc),
            )
            return
        self.refresh_ttl(updated.id)
        log.info(
            "persisted the resolved load profile",
            model_id=record.id,
            ctx_size=per_slot,
            kv_cache_type=plan.kv_cache_type,
            kv_cache_type_v=plan.kv_cache_type_v,
            parallel=int(plan.parallel),
            priority=priority,
        )

    #: Observations read at startup to tune the planner's overhead fraction.
    #: Newest-first, so a factor that drifted a year ago cannot outvote how the
    #: box behaves today.
    CALIBRATION_WINDOW = 200

    def _calibrate_from_history(self) -> None:
        """Tune ``planner.compute_overhead_fraction`` from clean load history.

        The calibration loop was open: every load recorded predicted-vs-actual
        and ``suggest_overhead_fraction()`` existed, but nothing ever called it
        outside the tests, so the documentation's claim that the factor
        self-tunes was simply untrue. Closing it at startup (rather than after
        every load) keeps the number stable for the lifetime of a process --
        a planner whose arithmetic shifts under a running server is far harder
        to reason about than one that is wrong in a fixed way.
        """
        try:
            observations = self.db.load_observations(limit=self.CALIBRATION_WINDOW)
            self.planner.calibrate(observations)
        except Exception as exc:  # pragma: no cover - calibration must never stop a boot
            log.debug("could not calibrate overhead fraction", error=str(exc))

    def _record_actual_vram(
        self, record: ModelRecord, plan: LoadPlan, instance: InstanceInfo
    ) -> int | None:
        """Log predicted-vs-actual so the planner's fudge factor can be tuned.

        Returns the measured bytes (``None`` when nothing could attribute
        them), which the D92 post-load headroom check reads.

        Measures **our child's own** VRAM, per pid **and per device**, not the
        devices' total ``used_bytes``. The device total is whatever else happens
        to be on the card -- the desktop compositor, ComfyUI, another model of
        ours -- so it answered a question nobody asked and answered it
        differently every time. Over 540 historical rows it produced a median
        actual/predicted ratio of 2.97 against a documented 0.81-1.23.

        The per-device split matters as much as the pid (D40). The previous
        version summed :func:`vram_processes` rows over the plan's devices, and
        on Windows every one of those rows carries the *same* PDH per-process
        total -- so a two-GPU load was recorded at twice its footprint and a
        four-GPU load at four times, and D18's calibration pegged the overhead
        fraction at its ceiling on every boot. :func:`measure_child_vram`
        reads the per-adapter figure instead, and the observation carries both
        the plan's share and the measured bytes per card.

        Neither PDH nor NVML can attribute per process everywhere (containers,
        WSL, MIG). When nothing can, the observation is skipped rather than
        falling back to the device total: no data beats data that means
        something else.
        """
        try:
            pid = instance.pid
            if pid is None:
                return None
            actual, per_device = measure_child_vram(self.planner.probe, pid, plan.devices)
            if actual > 0:
                self.planner.observe(
                    model_id=record.id,
                    plan=plan,
                    actual_bytes=actual,
                    note=OBSERVATION_NOTE_PER_PID_DEVICE,
                    per_gpu_actual=per_device,
                    # The file is part of the D51 key since D88: a GGUF
                    # replaced under the same id starts its own history.
                    gguf_size=int(record.size_bytes or 0) or None,
                )
                return int(actual)
            log.debug(
                "no per-pid VRAM attribution available; skipping observation",
                model_id=record.id,
                pid=pid,
            )
        except Exception as exc:  # pragma: no cover - telemetry must never break a load
            log.debug("could not record vram observation", error=str(exc))
        return None

    # -- unloading --------------------------------------------------------

    def leases_holding(self, model_ids: Sequence[str]) -> list[GpuLease]:
        """Standing leases that an unload of ``model_ids`` would take apart (D55).

        A lease is the promise that these cards belong to this work for now
        (D43) -- but until D55 that promise was enforced only by the *planner*:
        nothing could be placed onto a leased card, and anything already there
        could still be taken away by ``POST /api/models/unload-all``. On an open
        install that is an unauthenticated way to kill an eight-stream benchmark
        from the far side of the tailnet, which is the most plausible mechanism
        behind the 2026-08-26 "something starved the benchmark for four hours".

        Two ways a model is held, both reported:

        * the lease **names** it (``model_ids``) -- it is the owner the lease was
          taken out for, and unloading it is exactly what the lease forbids;
        * the model is **resident on leased cards** without being named -- a
          squatter the grant did not catch, whose teardown still disturbs the
          holder's cards mid-run.

        Returns the leases, newest-last, with no duplicates. Empty means the
        unload is nobody's business but the caller's, which is the overwhelmingly
        common case: with no lease standing this costs one empty-dict check.
        """
        if not len(self.leases):
            return []
        found: dict[str, GpuLease] = {}
        for name in model_ids:
            record = self.registry.resolve(name)
            model_id = record.id if record is not None else name
            owning = self.leases.for_model(model_id)
            if owning is not None:
                found[owning.id] = owning
                continue
            instance = self.supervisor.get(model_id)
            devices = list(instance.plan.devices) if instance and instance.plan else []
            for lease in self.leases.conflicts(devices):
                found[lease.id] = lease
        return list(found.values())

    def require_lease_clear(self, model_ids: Sequence[str], what: str) -> None:
        """Raise :class:`LeaseConflictError` if a standing lease holds any of ``model_ids``.

        The refusal names every lease in the way and how it ends, the way every
        other D53 lease refusal does, so a client that hits it can wait for the
        right thing instead of retrying blind.
        """
        held = self.leases_holding(model_ids)
        if not held:
            return
        names = "; ".join(
            f"lease {lease.id} ({lease.holder}) holds CUDA {sorted(lease.devices)}"
            for lease in held
        )
        raise LeaseConflictError(
            f"Refusing {what}: {names}. A lease means those cards belong to that work until "
            f"it is released or idles out (D43). Release the lease first "
            f"(DELETE /api/leases/{{id}}), identify yourself as the holder (X-SF-Client, from "
            f"the address the lease was registered from or with its vacate_token in "
            f"X-SF-Vacate-Token), or send an admin credential -- this server accepts a caller "
            f"on this machine or the MCP pairing PIN when server.api_key is unset.",
            details={"leases": [lease_view(lease) for lease in held]},
        )

    async def unload(
        self,
        name: str,
        *,
        deliberate: bool = True,
        force: bool = False,
        source: str | None = None,
        client: str | None = None,
        peer: str | None = None,
        lease_ok: bool | None = None,
        caller: Caller | None = None,
    ) -> bool:
        """Stop the child serving ``name``; a deliberate unload sticks (D41).

        The stopped id is marked so the pin reconciler leaves it down: whoever
        called this could see the model was pinned and asked anyway. Loading
        or re-pinning the model lifts the mark; the pin *setting* is untouched.

        ``deliberate=False`` is for housekeeping teardown -- the benchmarks'
        fresh-process-per-mode and leave-as-found unloads, ``test_model``
        putting the rig back -- where nobody chose to take the model down.
        Those stop without the mark, like the lease eviction and the TTL sweep
        do, so a pinned model that was benchmarked or tested is brought back
        by the reconciler instead of staying down until a restart.

        ``force=True`` waives the D55 lease guard: a deliberate unload of a
        model a standing lease holds is refused with 409 ``lease_conflict``
        unless the caller proved it is the holder or an admin. Housekeeping
        (``deliberate=False``) is never guarded -- it only ever puts back what
        it took, and the lease grant's own eviction runs through the supervisor,
        not through here.

        Every deliberate unload is logged with who asked (D70): ``source`` is
        the entry point (``rest``, ``mcp``, ``gui``...; ``in-process`` when the
        caller did not say), ``client`` the ``X-SF-Client`` label (else peer
        address) the request carried, ``peer`` the address it came from, plus
        ``active_requests`` and the in-flight clients at the moment of the
        stop. WARNING when that count is above zero: this path does not drain,
        so those requests are about to be cut -- on 2026-09-20 an explicit
        unload cut six live streams and nothing recorded who called it. The
        behaviour is unchanged; refusing a busy unload is a separate decision.

        D91 (8a) separates the two things ``force`` used to mean, for the routes
        that pass them apart: ``lease_ok`` is the D55 waiver (the caller proved
        it holds the lease, or is an admin) and ``force`` is the caller saying
        explicitly that requests may be cut -- never derived from a waiver.
        With ``lease_ok`` given, an unload of a lease-held model that is serving
        another client's requests is a 409 ``instance_in_use`` naming them,
        unless ``force``. ``caller`` picks the target: a base id from a holder
        means its own instance; another holder's instance only on its exact id,
        by an admin, with ``force`` (:meth:`unload_target`). Callers passing
        ``force`` alone (the GUI and MCP operator surfaces, housekeeping) keep
        the old meaning.
        """
        if deliberate and caller is not None:
            name = self.unload_target(name, caller, force=force)
        waived = force if lease_ok is None else bool(lease_ok)
        record = self.registry.resolve(name)
        # A persona is served by its base's instance, and loading one loads that: so
        # does unloading one unload it, instead of answering "was not loaded" about a
        # model every listing shows as loaded.
        model_id = self.serving_record(record).id if record is not None else name
        if deliberate and not waived:
            self.require_lease_clear([model_id], f"to unload '{name}'")
        if deliberate and lease_ok is not None and not force:
            self._refuse_cutting_others(model_id, caller)
        if deliberate:
            # An explicit unload also cancels a pending priority restore:
            # whoever called this wants the model DOWN, not down-for-a-moment.
            self._restore_entries.pop(model_id, None)
            if record is not None or self.supervisor.get(model_id) is not None:
                # Not for a name nobody knows: the marks are kept for good.
                self._mark_unloaded([model_id])
        instance = self.supervisor.get(model_id)
        if instance is None and model_id in self._crash_retries:
            # Between a crashed launch and its second try there is no child to
            # stop; the second try is what the caller does not want (D99).
            self._crash_retries.discard(model_id)
            if deliberate:
                self._pin_suppressed.add(model_id)
            return True
        if instance is None and deliberate and model_id in self._loading:
            # Queued behind another load, or making room: no child yet, and the mark
            # above keeps it from getting one.
            self._pin_suppressed.add(model_id)
            return True
        if instance is None:
            return False
        if deliberate:
            self._pin_suppressed.add(model_id)
            self._log_explicit_unload(
                instance, source=source, client=client, peer=peer, force=force
            )
        await self.supervisor.stop(model_id)
        return True

    @staticmethod
    def _log_explicit_unload(
        instance: InstanceInfo,
        *,
        source: str | None,
        client: str | None,
        peer: str | None,
        force: bool,
        what: str = "explicit unload",
    ) -> None:
        """Who took a model down, and what it was doing at that moment (D70).

        INFO for an idle model; WARNING when requests are in flight, because
        ``supervisor.stop`` does not drain and they are about to be cut. The
        event name is fixed per entry point (``explicit unload`` /
        ``explicit unload-all``) so the log can be grepped for either.
        """
        active = int(instance.active_requests)
        fields: dict[str, Any] = {
            "model_id": instance.model_id,
            "source": source or "in-process",
            "client": client,
            "peer": peer,
            "force": force,
            "active_requests": active,
            "in_flight_clients": sorted(
                {str(entry.client) for entry in instance.in_flight if entry.client}
            ),
            "loaded_by": instance.loaded_by,
        }
        if active > 0:
            log.warning(f"{what} cuts live requests", **fields)
        else:
            log.info(what, **fields)

    @staticmethod
    def _unloaded_while_queued(model_id: str) -> ModelLoadError:
        return ModelLoadError(
            f"'{model_id}' was unloaded while this request was waiting for it to load. Send the "
            "request again to load it.",
            details={"cancelled": True},
        )

    def _refuse_if_unloaded(self, model_id: str) -> None:
        """End a load that has no child yet when somebody unloaded the model meanwhile (D99).

        A shutdown is the same wish for every model: its drain has stopped, or is
        about to stop, every child, and a load behind the gate then started one more.
        """
        if self._draining:
            raise ModelLoadError(
                f"'{model_id}' was not loaded: the server is shutting down.",
                details={"cancelled": True},
            )
        now = self._unload_marks.get(model_id, 0)
        if self._load_marks.get(model_id, now) != now:
            raise self._unloaded_while_queued(model_id)

    def awaiting_retry(self) -> list[str]:
        """Models between a crashed launch and its second try: loading, with no child (D99)."""
        return sorted(self._crash_retries)

    def _mark_unloaded(self, model_ids: Iterable[str]) -> None:
        for model_id in model_ids:
            self._unload_marks[model_id] = self._unload_marks.get(model_id, 0) + 1

    async def unload_all(
        self,
        *,
        force: bool = False,
        source: str | None = None,
        client: str | None = None,
        peer: str | None = None,
    ) -> list[str]:
        """Stop every child. Pinned ones stay down until loaded or re-pinned (D41).

        Refused wholesale (409 ``lease_conflict``) when *any* resident is held by
        a standing GPU lease and ``force`` is not set (D55): "free all the VRAM"
        is never worth silently taking a benchmark's cards out from under it, and
        a partial unload-all would be a worse answer than a refusal that names
        the lease.

        Raises :class:`~studioforge.errors.ModelUnloadError` (500 ``unload_failed``)
        naming every child that outlived the teardown; ``details.unloaded`` lists
        the ones that did go. Until 2026-09-09 this returned the pre-computed id
        list unconditionally and the route answered 200 for children still alive.
        """
        residents = list(self.supervisor.list())
        ids = [i.model_id for i in residents]
        # Between a crashed launch and its second try there is no child to list (D99).
        retrying = [model_id for model_id in self.awaiting_retry() if model_id not in ids]
        if not force:
            self.require_lease_clear([*ids, *retrying], "to unload every model")
        self._crash_retries.clear()
        # Those queued behind a load as well: "every model" includes the next one.
        self._mark_unloaded({*ids, *retrying, *self._loading, *self._load_waiters})
        self._pin_suppressed.update([*ids, *retrying, *self._loading, *self._load_waiters])
        # And the pinned ones that are down: whoever loads the pinned models one after
        # the other would go on with the next.
        self._pin_suppressed.update(
            self.serving_record(r).id for r in self.registry.all() if r.settings.pinned
        )
        self._restore_entries.clear()
        for instance in residents:
            # One line per resident (D70): the busy ones say what they are
            # about to cut, and every line names the caller.
            self._log_explicit_unload(
                instance,
                source=source,
                client=client,
                peer=peer,
                force=force,
                what="explicit unload-all",
            )
        results = await self.supervisor.stop_all()
        unloaded = [model_id for model_id, failure in results.items() if failure is None]
        unloaded += [model_id for model_id in retrying if model_id not in unloaded]
        failed = {model_id: failure for model_id, failure in results.items() if failure is not None}
        if failed:
            # A survivor keeps its CUDA context, i.e. all of its VRAM, and the
            # supervisor keeps it in the table as ``failed`` so it stays visible.
            # Reporting the ids we *meant* to unload as unloaded is the lie every
            # later plan would then be computed against (errors.ModelUnloadError).
            names = ", ".join(
                f"{model_id} (pid {getattr(failure, 'details', {}).get('pid')})"
                for model_id, failure in failed.items()
            )
            raise ModelUnloadError(
                f"unload-all could not verify {len(failed)} of {len(results)} unload(s): "
                f"{names} still alive, VRAM still held. Kill them manually before loading "
                "anything else.",
                details={
                    "unloaded": unloaded,
                    "failed": {
                        model_id: {
                            "pid": getattr(failure, "details", {}).get("pid"),
                            "error": getattr(failure, "message", str(failure)),
                        }
                        for model_id, failure in failed.items()
                    },
                },
            )
        return unloaded

    # -- lease instances (D91) ----------------------------------------------

    def _standing_load_tier(self, model_id: str, requested: int | None) -> int:
        """The tier a JIT load runs at: the better of the request's and the model's (D48)."""
        standing = self._effective_priority(model_id)
        return standing if requested is None else min(requested, standing)

    def _remember_released(self, instance_id: str, *, lease_id: str, why: str) -> None:
        """Note an ended instance (D91): later requests 404, in-flight ones end ``410``."""
        self._released_instances.pop(instance_id, None)
        self._released_instances[instance_id] = {
            "at": time.time(),
            "lease_id": lease_id,
            "why": why,
        }
        while len(self._released_instances) > RELEASED_INSTANCE_MEMORY:
            self._released_instances.popitem(last=False)

    def released_instance(self, model_id: str) -> dict[str, Any] | None:
        """``{at, lease_id, why}`` when ``model_id`` names an instance that ended, else ``None``."""
        found = self._released_instances.get(model_id)
        return dict(found) if found is not None else None

    def instance_gone_error(self, name: str) -> StudioForgeError | None:
        """The 404 for a request naming an instance id with nothing behind it (D91, item 7).

        ``instance_not_found`` for a released instance (with when and why) and for
        any ``<model>:<n>`` whose model exists -- the numbered grammar names a
        copy, and a copy only a lease can create is never JIT-loaded on the
        default ladder. ``None`` when ``name`` is not such an id.
        """
        released = self._released_instances.get(name)
        if released is not None:
            return instance_not_found(name, released=released)
        parsed = parse_numbered_id(name)
        if parsed is not None and self.registry.resolve(parsed[0]) is not None:
            return instance_not_found(name)
        return None

    def instance_released_error(self, model_id: str) -> StudioForgeError | None:
        """The ``410 instance_released`` for a request whose instance ended under it."""
        released = self._released_instances.get(model_id)
        if released is None:
            return None
        return instance_released(model_id, released)

    def live_instances(self, lease: GpuLease) -> dict[str, InstanceInfo | None]:
        """``{instance id: its running child or None}`` for :func:`lease_view` (D91)."""
        return {spec.id: self.supervisor.get(spec.id) for spec in lease.instances}

    def instance_rows(self, lease: GpuLease) -> list[dict[str, Any]]:
        """The reply rows of a lease's instances, with their live state (runner requirement 4)."""
        return [instance_row(lease, spec, self.supervisor.get(spec.id)) for spec in lease.instances]

    def instance_of(self, model_id: str) -> tuple[GpuLease, LeaseInstance] | None:
        """The lease and spec behind instance ``model_id``, if one stands."""
        finder = getattr(self.leases, "instance", None)
        return finder(model_id) if finder is not None else None

    def _caller_for_holder(self, holder: str, holder_key: str | None) -> Caller:
        """A new lease's holder as a :class:`Caller` (the grant has no request to read).

        By its holder name only: a new lease is not yet in the book, so a key it
        shares with a standing lease would otherwise make it that lease's holder
        -- the 2026-11-14 mistake (8a). ``holder_key`` is accepted for the
        symmetry of the call and deliberately unused.
        """
        del holder_key
        return Caller(client=holder or None)

    def _claimed_candidates(self, base_id: str, caller: Caller | None) -> dict[str, list[str]]:
        """Per claimed lease, the instances of ``base_id`` it holds (the base when it names it)."""
        if caller is None or caller.anonymous or not len(self.leases):
            return {}
        standing = self.leases.all()
        out: dict[str, list[str]] = {}
        for lease in standing:
            if not claims(caller, lease, standing):
                continue
            ids: list[str] = []
            if base_id in lease.model_ids and self.instance_of(base_id) is None:
                ids.append(base_id)
            ids.extend(spec.id for spec in lease.instances if spec.base_model_id == base_id)
            if ids:
                out[lease.id] = ids
        return out

    def _least_busy(self, ids: Sequence[str]) -> str:
        """Of ``ids``, the one with the fewest requests in flight (ties: the first)."""
        order = list(ids)

        def load_of(model_id: str) -> tuple[int, int]:
            instance = self.supervisor.get(model_id)
            busy = instance.active_requests if instance is not None else 0
            return busy, order.index(model_id)

        return min(order, key=load_of)

    def route_for(self, record: ModelRecord, caller: Caller | None) -> ModelRecord:
        """Which instance serves this request (D91, item 6).

        An exact instance id routes exactly. A base id from a caller that holds
        its own instance of it -- matched by the lease it names, its
        ``X-SF-Client`` label against the lease's holder, or the key that took
        the lease -- goes to that instance (the least busy of its own, if it
        holds several). Anyone else, and a caller whose identity matches leases
        of two different holders, gets the base resident exactly as before, or
        a JIT load of it.
        """
        if record.ephemeral:
            return record
        candidates = self._claimed_candidates(record.id, caller)
        if len(candidates) != 1:
            return record
        (ids,) = candidates.values()
        chosen = self._least_busy(ids)
        if chosen == record.id:
            return record
        routed = self.registry.get(chosen)
        return routed if routed is not None else record

    def _held_by_other(
        self,
        model_id: str,
        *,
        caller: Caller | None,
        lease: GpuLease | None = None,
        cards: Sequence[int] | None = None,
    ) -> tuple[GpuLease | None, list[str]] | None:
        """Whether ``model_id`` belongs to someone other than ``caller`` (D91, item 2).

        ``(lease, [])`` when another standing lease names it (``lease`` is the
        caller's own, never "another"); ``(None, clients)`` when it is resident
        -- off ``cards`` when cards are given, i.e. a load would MOVE it -- with
        requests in flight from other clients. ``None``: nobody else's.

        For a load bound to ``lease`` every OTHER lease is another holder's,
        whatever the caller's key also matches: the binding says whose this load
        is, and a key shared by two holders must not make the other's lease
        this caller's.
        """
        standing = self.leases.all() if len(self.leases) else []
        other = self.leases.for_model(model_id) if standing else None
        if other is not None and (
            (lease is not None and other.id != lease.id)
            or (lease is None and not claims(caller, other, standing))
        ):
            return other, []
        instance = self.supervisor.get(model_id)
        if instance is None or instance.plan is None:
            return None
        if cards is not None and {int(d) for d in instance.plan.devices} <= {int(d) for d in cards}:
            return None
        clients = other_clients(instance, caller)
        if clients:
            return None, clients
        return None

    def _instance_taken(self, candidate: str, reserved: set[str]) -> bool:
        """Whether an instance id is in use: a record, an alias, a standing instance, this call."""
        if candidate in reserved:
            return True
        holder = getattr(self.registry, "name_holder", None)
        if holder is not None and holder(candidate) is not None:
            return True
        if holder is None and self.registry.resolve(candidate) is not None:
            return True
        return self.instance_of(candidate) is not None

    def _validate_launch(self, source: ModelRecord, launch: Mapping[str, Any], where: str) -> None:
        """The checks a load of these launch values would make, before anything is created."""
        validate_load_args(
            ctx_size=launch.get("ctx_size"),
            parallel=launch.get("parallel"),
            kv_cache_type=launch.get("kv_cache_type"),
            kv_cache_type_v=launch.get("kv_cache_type_v"),
            known_devices=self._known_devices(),
        )
        cap = source.settings.max_parallel_cap
        slots = launch.get("parallel")
        if slots is not None and cap is not None and int(slots) > int(cap):
            raise BadRequestError(
                f"{where}.parallel asks for {slots} slots and '{source.id}' caps its slot count "
                f"at {cap} (settings.max_parallel_cap); an instance copies its base's cap",
                param=f"{where}.parallel",
                details={"max_parallel_cap": int(cap), "requested": int(slots)},
            )
        bounded = launch.get("min_slots") is not None or launch.get("max_slots") is not None
        if bounded and slots is None:
            ctx = launch.get("ctx_size") or source.settings.ctx_size
            if not ctx:
                raise BadRequestError(
                    f"{where}: min_slots/max_slots size the slots for a stated window, and "
                    f"'{source.id}' saves no ctx_size; add {where}.ctx_size (tokens per slot), "
                    f"or send parallel for an exact slot count",
                    param=f"{where}.ctx_size",
                )
            _validate_recommended_args(
                ctx_size=int(ctx),
                max_slots=launch.get("max_slots"),
                allowed_devices=None,
                known_devices=self._known_devices(),
                min_slots=launch.get("min_slots"),
            )

    def _instance_source(self, name: str, where: str) -> ModelRecord:
        """The record an instance copies: the serving record of ``name``, never an instance."""
        record = self.registry.resolve(name)
        if record is None:
            raise ModelNotFoundError(name, known=self.registry.known_ids())
        if record.ephemeral:
            raise BadRequestError(
                f"{where}: '{record.id}' is itself an instance of lease {record.lease_id}; an "
                f"instance copies a model -- name '{record.base_model_id}'",
                param=f"{where}.model",
            )
        return self.serving_record(record)

    def _plan_instances(
        self,
        requests: Sequence[InstanceRequest],
        sources: Sequence[ModelRecord],
        *,
        cards: Sequence[int],
    ) -> list[tuple[InstanceRequest, ModelRecord, list[str | None], list[int]]]:
        """Ids and cards for every requested instance, all checked before anything is made.

        A tagged id already in use -- an id, an alias, a persistent copy such as
        the judge's ``...@b``, a standing instance -- is a 409
        ``instance_id_conflict``; a ``gpus`` set outside the lease's cards is a
        400. A numbered copy gets its id only when it is made
        (:meth:`_make_instance`), so ``None`` stands in for it here: an await
        between planning and making (an eviction) can never hand two grants the
        same ``<model>:<n>``.
        """
        reserved: set[str] = set()
        out: list[tuple[InstanceRequest, ModelRecord, list[str | None], list[int]]] = []
        held = {int(d) for d in cards}
        for request, source in zip(requests, sources, strict=True):
            where = f"instances[{request.index}]"
            gpus = list(request.gpus) if request.gpus is not None else sorted(held)
            outside = sorted(set(gpus) - held)
            if outside:
                raise BadRequestError(
                    f"{where}.gpus {gpus} reach outside the lease's cards {sorted(held)}: an "
                    f"instance runs on its lease's cards (CUDA {outside} is not one). Drop gpus, "
                    f"or name a subset of the lease's devices.",
                    param=f"{where}.gpus",
                    details={"lease_devices": sorted(held), "outside": outside},
                )
            ids: list[str | None]
            if request.tag is not None:
                tagged = instance_ids_for(request, source.id, lambda _c: False, set())
                for candidate in tagged:
                    if self._instance_taken(candidate, reserved):
                        raise self._id_taken(candidate, source.id, param=f"{where}.tag")
                    reserved.add(candidate)
                ids = list(tagged)
            else:
                ids = [None] * request.count
            out.append((request, source, ids, gpus))
        return out

    def _id_taken(self, candidate: str, base_id: str, *, param: str) -> StudioForgeError:
        """409 ``instance_id_conflict`` for a tag whose id is already in use."""
        name_holder = getattr(self.registry, "name_holder", None)
        holder = name_holder(candidate) if name_holder is not None else None
        found = self.instance_of(candidate)
        return StudioForgeError(
            f"the instance id '{candidate}' is taken"
            + (
                f" (by '{holder}')"
                if holder
                else f" (by lease {found[0].id})"
                if found is not None
                else ""
            )
            + f"; pick another tag, or omit tag for a numbered id ('{base_id}:<n>')",
            code="instance_id_conflict",
            status_code=409,
            param=param,
            details={"id": candidate, "colliding_model_id": holder or candidate},
        )

    def _next_instance_id(self, base_id: str) -> str:
        """The next ``<base>:<n>`` -- above every number handed out or restored this run.

        Synchronous on purpose: it is called inside :meth:`_make_instance`, with
        no await before the record and spec are in, so two grants (or a grant and
        a bound load) can never take the same id. Released numbers are not
        reused while the server runs: a late request for one is a 404.
        """
        highest = self._instance_numbers.get(base_id, 1)
        for model_id in self._standing_instance_ids():
            parsed = parse_numbered_id(model_id)
            if parsed is not None and parsed[0] == base_id:
                highest = max(highest, parsed[1])
        number = highest + 1
        while self._instance_taken(numbered_id(base_id, number), set()) or (
            numbered_id(base_id, number) in self._released_instances
        ):
            number += 1
        self._instance_numbers[base_id] = number
        return numbered_id(base_id, number)

    def _standing_instance_ids(self) -> list[str]:
        """Every instance id a lease holds, plus every lease-instance record."""
        ids = [spec.id for _lease, spec in self.leases.instances()] if len(self.leases) else []
        records = getattr(self.registry, "ephemeral_records", None)
        if records is not None:
            ids.extend(record.id for record in records())
        return ids

    def _note_instance_number(self, model_id: str) -> None:
        """Keep the counter above an id that exists (a restored spec), even a dropped one."""
        parsed = parse_numbered_id(model_id)
        if parsed is not None:
            base_id, number = parsed
            self._instance_numbers[base_id] = max(self._instance_numbers.get(base_id, 1), number)

    def _make_instance(
        self,
        lease: GpuLease,
        source: ModelRecord,
        *,
        instance_id: str | None,
        devices: Sequence[int],
        launch: Mapping[str, Any],
        tag: str | None,
        load: bool,
        origin: str,
    ) -> ModelRecord:
        """Create one instance: its spec on the lease (persisted), its record in the registry.

        ``instance_id`` ``None`` assigns the next numbered id here; a given (tagged)
        id is re-checked here -- 409 ``instance_id_conflict`` if something took it
        since it was planned. Nothing awaits between the check and the two
        writes, so the id is this lease's alone.
        """
        if instance_id is None:
            instance_id = self._next_instance_id(source.id)
        elif self._instance_taken(instance_id, set()):
            raise self._id_taken(instance_id, source.id, param="tag")
        spec = LeaseInstance(
            id=instance_id,
            base_model_id=source.id,
            devices=[int(d) for d in devices],
            tag=tag,
            launch=dict(launch),
            load=load,
            origin=origin,  # type: ignore[arg-type]
        )
        record = ephemeral_record(
            source,
            instance_id=instance_id,
            lease_id=lease.id,
            devices=spec.devices,
            launch=spec.launch,
            created_at=spec.created_at,
        )
        self.registry.add_ephemeral(record)
        try:
            self.leases.attach_instances(lease.id, [spec])
        except BaseException:
            self.registry.drop_ephemeral(instance_id)
            raise
        # A reused id is a new instance: what the old one's tombstone said is history.
        self._released_instances.pop(instance_id, None)
        log.info(
            "lease instance created",
            instance_id=instance_id,
            base_model_id=source.id,
            lease_id=lease.id,
            holder=lease.holder,
            devices=spec.devices,
            launch=spec.launch or None,
            origin=origin,
        )
        return record

    def _drop_instance(self, instance_id: str, lease_id: str | None) -> None:
        """Undo :meth:`_make_instance` (a rollback): record and spec out, no tombstone."""
        with contextlib.suppress(Exception):
            self.registry.drop_ephemeral(instance_id)
        if lease_id is not None:
            self.leases.detach_instances(lease_id, [instance_id])

    def _make_second_holder_instance(
        self,
        lease: GpuLease,
        source: ModelRecord,
        *,
        launch: Mapping[str, Any],
        devices: Sequence[int] | None,
        held: tuple[GpuLease | None, list[str]],
        what: str,
    ) -> ModelRecord:
        """A load bound to ``lease`` named a model another holder holds: make this lease a copy."""
        cards = [int(d) for d in (devices if devices is not None else lease.devices)]
        self._lease_bounds_check(lease, devices=cards)
        clean = {k: v for k, v in launch.items() if v is not None}
        self._validate_launch(source, clean, "load")
        other, clients = held
        record = self._make_instance(
            lease,
            source,
            instance_id=None,
            devices=cards,
            launch=clean,
            tag=None,
            load=True,
            origin="second_holder",
        )
        log.info(
            "a second holder named a model another holder holds; it gets its own instance",
            model_id=source.id,
            instance_id=record.id,
            lease_id=lease.id,
            holder=lease.holder,
            held_by=other.holder if other is not None else None,
            held_lease=other.id if other is not None else None,
            in_flight_clients=clients or None,
            what=what,
        )
        return record

    def _remember_instance(self, instance: InstanceInfo) -> None:
        """Store what an instance ACTUALLY loaded with, for the restore (D91)."""
        noter = getattr(self.leases, "note_instance_loaded", None)
        shape = loaded_shape(instance)
        if noter is not None and shape is not None and self.instance_of(instance.model_id):
            noter(instance.model_id, shape)

    async def _load_instance(
        self, record: ModelRecord, *, source: str, priority: int | None = None
    ) -> InstanceInfo:
        """Load a lease instance with exactly its spec (D91, item 7).

        The shape it last ran with -- devices, context per slot, slots, KV types --
        when it has one (a restore, or a reload after an idle unload); else its
        ``launch``: an exact ``parallel`` (or none) is a plain load on its cards,
        a ``min_slots``/``max_slots`` pair is the strict load-recommended walk
        over its cards alone. Never the default context ladder for a shape it
        already had. A gone lease is ``410 instance_released`` / ``404``.
        """
        found = self.instance_of(record.id)
        if found is None:
            raise self.instance_released_error(record.id) or instance_not_found(record.id)
        lease, spec = found
        shape = spec.loaded_spec
        launch = spec.launch
        if shape:
            instance = await self.load(
                record.id,
                ctx_size=int(shape["ctx_per_slot"]),
                parallel=int(shape["parallel"]),
                kv_cache_type=shape.get("kv_cache_type"),
                kv_cache_type_v=shape.get("kv_cache_type_v"),
                devices=[int(d) for d in shape.get("devices") or spec.devices],
                kv_unified=bool(shape.get("kv_unified")),
                source=source,
                priority=priority,
                enforce_parallel_cap=False,
            )
        elif launch.get("parallel") is None and (
            launch.get("min_slots") is not None or launch.get("max_slots") is not None
        ):
            ctx = launch.get("ctx_size") or record.settings.ctx_size
            instance = await self.load_recommended(
                record.id,
                int(ctx or 0),
                min_slots=launch.get("min_slots"),
                max_slots=launch.get("max_slots"),
                source=source,
                priority=priority,
            )
        else:
            instance = await self.load(
                record.id,
                ctx_size=launch.get("ctx_size"),
                parallel=launch.get("parallel"),
                kv_cache_type=launch.get("kv_cache_type"),
                kv_cache_type_v=launch.get("kv_cache_type_v"),
                devices=list(spec.devices),
                source=source,
                priority=priority,
            )
        if self.instance_of(record.id) is None:
            # The lease ended while the child came up: it is not to serve.
            with contextlib.suppress(Exception):
                await self.supervisor.stop(record.id)
            raise self.instance_released_error(record.id) or instance_not_found(record.id)
        self._remember_instance(instance)
        log.info(
            "lease instance loaded",
            instance_id=record.id,
            lease_id=lease.id,
            holder=lease.holder,
            shape=loaded_shape(instance),
            restored_shape=bool(shape),
        )
        return instance

    def _end_instances(self, lease: GpuLease, *, why: str) -> list[str]:
        """The synchronous half of ending a lease's instances: no new request can reach one.

        Each id is remembered (a later request is a 404 ``instance_not_found``
        saying when and why; one in flight ends ``410 instance_released``) and
        its record leaves the registry, so nothing JIT-loads it again.
        """
        ids = [spec.id for spec in lease.instances]
        for instance_id in ids:
            self._remember_released(instance_id, lease_id=lease.id, why=why)
            dropper = getattr(self.registry, "drop_ephemeral", None)
            if dropper is not None:
                dropper(instance_id)
        return ids

    async def _stop_instances(self, ids: Sequence[str], *, lease: GpuLease, why: str) -> list[str]:
        """Stop the children of ended instances -- in flight or not: they were the lease's."""
        stopped: list[str] = []
        for instance_id in ids:
            instance = self.supervisor.get(instance_id)
            if instance is None:
                continue
            fields = {
                "instance_id": instance_id,
                "lease_id": lease.id,
                "holder": lease.holder,
                "active_requests": int(instance.active_requests),
                "in_flight_clients": sorted(
                    {str(entry.client) for entry in instance.in_flight if entry.client}
                )
                or None,
            }
            message = f"unloading a lease instance: the lease was {why}"
            if instance.active_requests > 0:
                log.warning(message + "; its requests in flight end instance_released", **fields)
            else:
                log.info(message, **fields)
            self._record_eviction(instance_id, reason=f"lease_{why}", evicted_by=lease.holder)
            try:
                await self.supervisor.stop(instance_id)
            except ModelUnloadError as exc:
                log.error(
                    "a lease instance outlived its unload",
                    instance_id=instance_id,
                    lease_id=lease.id,
                    error=exc.message,
                )
                continue
            stopped.append(instance_id)
        return stopped

    def _claimed_instance_for(
        self, record: ModelRecord, caller: Caller | None, *, what: str
    ) -> str | None:
        """The caller's own instance of ``record``'s model, for an unload or a load (item 8).

        ``None`` when it holds none (the base id then means the base). Two or
        more is a 409 ``instance_ambiguous``: taking the wrong one down is the
        very accident this exists to prevent, so the caller names the exact id.
        """
        serving = self.serving_record(record)
        candidates = self._claimed_candidates(serving.id, caller)
        ids = [model_id for group in candidates.values() for model_id in group]
        if not ids:
            return None
        if len(ids) == 1:
            return ids[0]
        raise StudioForgeError(
            f"Refusing {what}: '{serving.id}' names {len(ids)} instances this caller holds "
            f"({', '.join(ids)}); name the exact instance id.",
            code="instance_ambiguous",
            status_code=409,
            param="model",
            details={"model_id": serving.id, "instances": ids},
        )

    def unload_target(self, name: str, caller: Caller | None, *, force: bool = False) -> str:
        """The instance an unload of ``name`` by ``caller`` takes down (D91, item 8).

        A base id from a caller that holds its own instance of it means that
        instance; an exact instance id means that instance -- and another
        holder's only when the call is admin AND force (409 ``instance_held``
        otherwise). Anything else is ``name`` as given.
        """
        record = self.registry.resolve(name)
        if record is None:
            return name
        if record.ephemeral:
            found = self.instance_of(record.id)
            if found is None or caller is None:
                return record.id
            lease = found[0]
            if claims(caller, lease, self.leases.all()) or (caller.admin and force):
                return record.id
            raise instance_held(record.id, lease, what=f"to unload '{record.id}'")
        own = self._claimed_instance_for(record, caller, what=f"to unload '{name}'")
        if own is not None:
            return own
        return self.serving_record(record).id if record.is_virtual else name

    def _refuse_cutting_others(self, model_id: str, caller: Caller | None) -> None:
        """409 ``instance_in_use`` when an unload would cut another client's requests (8a).

        Only for a model a lease holds (named, an instance, or resident on leased
        cards): a holder's right to take down its own model is not a right to
        cut somebody else's stream. ``force=true`` says it explicitly.
        """
        instance = self.supervisor.get(model_id)
        if instance is None or instance.active_requests <= 0:
            return
        if not self.leases_holding([model_id]) and self.instance_of(model_id) is None:
            return
        clients = other_clients(instance, caller)
        if not clients:
            return
        raise StudioForgeError(
            f"Refusing to unload '{model_id}': it is serving {instance.active_requests} "
            f"request(s), from {', '.join(clients)} -- not from this caller. An unload cuts them; "
            f"wait for them to finish (Retry-After), or send force=true to cut them anyway.",
            code="instance_in_use",
            status_code=409,
            param="force",
            details={
                "model_id": model_id,
                "in_flight": int(instance.active_requests),
                "in_flight_clients": clients,
                "retry_after_s": BUSY_RETRY_AFTER_S,
            },
        )

    @staticmethod
    def _may_reshape_copy(
        caller: Caller | None, lease: GpuLease, standing: Sequence[GpuLease]
    ) -> bool:
        """Whether a forced or shaped load of ``lease``'s copy is this caller's to make (D91).

        In-process (no caller) and admins may; otherwise the caller must be the
        lease's holder -- and on the MCP plane (``copy_needs_lease``), where no
        label tells two holders sharing one key apart, it must name the lease.
        """
        if caller is None or caller.admin:
            return True
        if not claims(caller, lease, standing):
            return False
        return not caller.copy_needs_lease or lease.id in caller.lease_ids

    def _refuse_reloading_labelled(self, model_id: str, caller: Caller, *, what: str) -> None:
        """409 ``instance_in_use`` before a non-admin forced reload cuts others' labelled requests.

        A forced reload stops the running child, and every request on it with
        it. Requests their senders labelled as someone else's (``X-SF-Client``)
        are never cut that way -- even by the copy's own lease (a key may be
        shared, D91 R3); an admin may.
        """
        clients = labelled_others(self.supervisor.get(model_id), caller)
        if not clients:
            return
        instance = self.supervisor.get(model_id)
        raise StudioForgeError(
            f"Refusing {what}: '{model_id}' is serving requests labelled by {', '.join(clients)}, "
            f"and a forced reload would cut them. Wait for them to finish (Retry-After); only an "
            f"admin may cut another client's requests.",
            code="instance_in_use",
            status_code=409,
            param="force",
            details={
                "model_id": model_id,
                "in_flight": int(instance.active_requests) if instance is not None else 0,
                "in_flight_clients": clients,
                "retry_after_s": BUSY_RETRY_AFTER_S,
            },
        )

    def _retarget_load(
        self,
        name: str,
        *,
        caller: Caller | None,
        lease_id: str | None,
        force: bool,
        launch: Mapping[str, Any],
        devices: Sequence[int] | None,
        what: str,
        shaped: bool = False,
    ) -> tuple[str, str | None, str | None]:
        """What a load of ``name`` by ``caller`` means (D91, items 2 and 6).

        Returns ``(name, lease_id, created)``: the id to load, the lease to bind
        it to (``None`` once the target is an instance, which is bound already)
        and the id of an instance this call created (the caller rolls it back
        if the load fails).

        * an exact instance id is that instance; reloading or reshaping another
          holder's (``force``, or any shape argument) is admin-only;
        * a load bound to a lease (``lease_id``) means that lease's own instance
          of the model when it has one; when another holder holds the model --
          another lease names it, or it is serving their streams elsewhere --
          the lease gets its own copy ``<model>:<n>`` on its cards instead of
          the other holder's being moved, reloaded or taken;
        * an unbound load from a caller that holds its own instance means it;
        * an unbound forced reload of a model another holder holds is a 409
          ``instance_held`` unless the caller is an admin.
        """
        record = self.registry.resolve(name)
        if record is None:
            return name, lease_id, None
        standing = self.leases.all() if len(self.leases) else []
        if record.ephemeral:
            found = self.instance_of(record.id)
            if found is None:
                return record.id, None, None
            lease = found[0]
            if lease_id is not None and lease_id != lease.id:
                raise BadRequestError(
                    f"'{record.id}' is an instance of lease {lease.id}, not of lease {lease_id}; "
                    f"an instance belongs to the lease that created it. Drop lease_id.",
                    param="lease_id",
                    details={"instance_lease_id": lease.id},
                )
            if (force or shaped) and not self._may_reshape_copy(caller, lease, standing):
                raise instance_held(record.id, lease, what=what)
            if force and caller is not None and not caller.admin:
                self._refuse_reloading_labelled(record.id, caller, what=what)
            return record.id, None, None
        serving = self.serving_record(record)
        if lease_id is not None:
            bound = self.leases.get(lease_id)
            if bound is None:
                return name, lease_id, None  # lease_for_binding answers the 404
            own = [spec.id for spec in bound.instances if spec.base_model_id == serving.id]
            if own:
                chosen = self._least_busy(own)
                if (force or shaped) and not self._may_reshape_copy(caller, bound, standing):
                    raise instance_held(chosen, bound, what=what)
                if force and caller is not None and not caller.admin:
                    self._refuse_reloading_labelled(chosen, caller, what=what)
                return chosen, None, None
            held = self._held_by_other(
                serving.id, caller=caller, lease=bound, cards=devices or bound.devices
            )
            if held is not None:
                created = self._make_second_holder_instance(
                    bound, serving, launch=launch, devices=devices, held=held, what=what
                )
                return created.id, None, created.id
            return name, lease_id, None
        own_id = self._claimed_instance_for(record, caller, what=what)
        if own_id is not None and own_id != serving.id:
            found = self.instance_of(own_id)
            if found is not None and (force or shaped):
                # A base id the caller's key resolved to a copy: the copy's rules.
                if not self._may_reshape_copy(caller, found[0], standing):
                    raise instance_held(own_id, found[0], what=what)
                if force and caller is not None and not caller.admin:
                    self._refuse_reloading_labelled(own_id, caller, what=what)
            return own_id, None, None
        if force and caller is not None and not caller.admin and own_id is None:
            held = self._held_by_other(serving.id, caller=caller)
            if held is not None:
                other, clients = held
                raise instance_held(serving.id, other, clients=clients, what=what)
        return name, None, None

    # -- GPU leases (D43) --------------------------------------------------

    async def acquire_lease(
        self,
        devices: Sequence[int] | str | None,
        *,
        holder: str,
        model_ids: Sequence[str] = (),
        reason: str = "",
        idle_ttl_s: float | None = DEFAULT_IDLE_TTL_S,
        force: bool = False,
        priority: int | None = None,
        vacate_url: str | None = None,
        vacate_token: str | None = None,
        holder_peer: str | None = None,
        holder_key: str | None = None,
        min_free_gib: float | None = None,
        prefer: Sequence[int] = (),
        avoid: Sequence[int] = (),
        count: int | None = None,
    ) -> GpuLease:
        """Give ``devices`` to ``model_ids`` (or to nobody) until released or idle.

        :meth:`grant_lease` without the report: the lease alone, for the
        in-process callers (the benchmarks) that never needed to know what the
        grant evicted. Every argument and refusal is :meth:`grant_lease`'s.
        """
        grant = await self.grant_lease(
            devices,
            holder=holder,
            model_ids=model_ids,
            reason=reason,
            idle_ttl_s=idle_ttl_s,
            force=force,
            priority=priority,
            vacate_url=vacate_url,
            vacate_token=vacate_token,
            holder_peer=holder_peer,
            holder_key=holder_key,
            min_free_gib=min_free_gib,
            prefer=prefer,
            avoid=avoid,
            count=count,
        )
        return grant.lease

    async def grant_lease(
        self,
        devices: Sequence[int] | str | None,
        *,
        holder: str,
        model_ids: Sequence[str] = (),
        reason: str = "",
        idle_ttl_s: float | None = DEFAULT_IDLE_TTL_S,
        force: bool = False,
        priority: int | None = None,
        vacate_url: str | None = None,
        vacate_token: str | None = None,
        holder_peer: str | None = None,
        holder_key: str | None = None,
        min_free_gib: float | None = None,
        prefer: Sequence[int] = (),
        avoid: Sequence[int] = (),
        count: int | None = None,
        instances: Sequence[Any] | None = None,
        holder_label: str | None = None,
        class_keys: Sequence[str] = (),
        host_memory_gib: float | None = None,
        expected_duration_s: float | None = None,
    ) -> LeaseGrant:
        """Give ``devices`` to ``model_ids`` (or to nobody) until released or idle.

        ``instances`` (D91) asks the grant for copies of models on its cards:
        ``[{model, count?, gpus?, tag?, launch?, load?}]``. Each copy is
        ``<model>:<n>`` (numbered from 2, never reused while the server runs) or
        ``<model>@<tag>``, a deep copy of the model's settings with only
        ``launch``'s context, slots and KV types changed, on ``gpus`` (the
        lease's cards by default), owned by this lease. Copies asking to load
        (the default) are loaded before the call returns, and the grant is all
        or nothing: one that fails unloads the ones already up, drops every
        record, releases the lease and raises one error whose
        ``details.instances[]`` says what happened to each.

        **A second holder never replaces the first** (D91, item 2): a model in
        ``model_ids`` that another holder holds -- another lease names it, or it
        is serving another client's requests on other cards -- is not named in
        this lease (the next bound load would move it off its holder); the
        lease gets its own copy ``<model>:<n>`` instead, reserved and unloaded
        like any named model, listed in ``instances`` with ``origin:
        second_holder``. A resident another lease names, sitting on these
        cards, refuses the grant with 409 ``instance_held``.

        ``devices`` may be ``"auto"`` (or ``None``) to have the card(s) chosen
        (D78): :meth:`auto_lease_placement` picks them the way this grant would
        judge them -- ``count`` cards of one class (default one; D87) off
        ``planner.excluded_devices`` and inside the named models' saved
        placement -- and the lease is then taken on exactly those; the
        placement's ``considered`` rows ride on any refusal and on the
        returned :class:`LeaseGrant`. Explicit devices behave exactly as before.

        **A grant reserves; it does not load.** The named models may be planned
        onto these cards and nothing else may; their next load -- an explicit
        one, ``load_recommended`` (which walks the lease's cards alone, D87),
        a load bound with ``lease_id`` (B.6) or a JIT request -- lands there in
        the measured-fastest shape (:meth:`_apply_lease_profile`). Until then
        the cards are simply held.

        Idle residents on those cards that are not the new owners are unloaded
        -- that is what "the card is yours" means -- and listed in the grant's
        ``evicted`` (A-15). A resident COPY of a named base (a virtual
        ``<base>@<tag>`` with its own server) is not a stranger: it is kept and
        named in the lease beside its base (A-1), so its holder's cards are not
        emptied of the very model they were taken for. A resident mid-request
        is never interrupted: the call refuses with ``retry_after_s`` (D36). A
        *pinned* idle resident refuses too unless ``force`` is set, because a
        pin is a standing wish; with ``force`` it is evicted and the pin
        reconciler brings it back on other cards if they fit, or on these once
        the lease ends. An idle resident of a *better* tier than this claim
        (D46) refuses the same way: a lease grant does not outrank the tiers
        without ``force``. A card already leased is a conflict, never a
        takeover -- but a strictly better ``priority`` may ASK a holder that
        registered a ``vacate_url`` to leave (D56): one POST, the lease is
        marked ``vacating``, and the answer is 409 ``lease_vacating`` with a
        re-ask interval until the holder releases or the window lapses.

        ``class_keys`` are the card classes the holder can run on: an automatic
        placement keeps to them. With ``min_free_gib``, ``host_memory_gib`` and
        ``expected_duration_s`` they are kept on the lease (D116), for the plan
        and for the day the holder is asked to move.

        Every 409 keeps ``error.code: lease_conflict`` and its words; the
        specific refusal is ``details.code`` (D87): ``resident_pinned``,
        ``resident_outranks``, ``lease_outranked`` (the holder's class is equal
        or better, so it could not be asked to leave) or ``lease_conflict``.
        A load in flight refuses the grant only when its planned cards overlap
        these (A-10).
        """
        self.leases.refuse_if_blocked()  # before any holder is asked to leave
        tier = normalise_priority(priority)
        if tier is None:
            tier = PRIORITY_BACKGROUND
        # D91: every instance entry is checked -- shape, launch keys, the model,
        # the values a load would refuse -- before a card is chosen.
        requests = parse_instance_requests(list(instances) if instances is not None else None)
        sources: list[ModelRecord] = []
        for request in requests:
            where = f"instances[{request.index}]"
            source = self._instance_source(request.model, where)
            self._refuse_unsupported(source, skip_if_ready=True)
            self._validate_launch(source, request.launch, f"{where}.launch")
            sources.append(source)
        needs = _lease_needs(min_free_gib, class_keys, host_memory_gib, expected_duration_s)
        placement: AutoPlacement | None = None
        if devices is None or isinstance(devices, str):
            placement = self.auto_lease_placement(
                devices,
                priority=tier,
                model_ids=model_ids,
                force=force,
                min_free_gib=min_free_gib,
                prefer=prefer,
                avoid=avoid,
                count=count,
                class_keys=class_keys,
                booked=self._booked(holder, holder_key, holder_label, expected_duration_s),
            )
            wanted = list(placement.devices or [])
            log.info(
                "gpu lease placed automatically",
                devices=wanted,
                count=placement.count,
                priority=tier,
                prefer=list(prefer) or None,
                avoid=list(avoid) or None,
                min_free_gib=min_free_gib,
                class_keys=list(class_keys) or None,
            )
        else:
            if min_free_gib is not None or prefer or avoid:
                raise BadRequestError(
                    "min_free_gib, prefer and avoid steer an automatic placement; with explicit "
                    'devices they have nothing to decide -- send devices "auto" or drop them',
                    param="devices",
                )
            wanted = sorted({int(d) for d in devices})
            if count is not None and (isinstance(count, bool) or int(count) != len(wanted)):
                raise BadRequestError(
                    f'count steers an automatic placement ("auto" picks that many cards of '
                    f"one class); these devices name {len(wanted)} card(s) and count says "
                    f'{count} -- drop count, or send devices "auto" with it',
                    param="count",
                )
        if not wanted:
            raise BadRequestError("a lease must name at least one CUDA device", param="devices")
        if vacate_url is not None:
            vacate_url = validate_vacate_url(vacate_url)
            if await self._vacate_url_is_ours(vacate_url):
                host, port = vacate_url_target(vacate_url)
                raise BadRequestError(
                    f"vacate_url points at this StudioForge's own listener ({host}:{port}); a "
                    f"vacate request is POSTed from this box with no credential, so a URL onto "
                    f"its own routes is refused. Register the HOLDER's endpoint.",
                    param="vacate_url",
                )
        known = self._known_devices()
        if known is not None:
            unknown = [d for d in wanted if d not in known]
            if unknown:
                raise BadRequestError(
                    f"unknown CUDA device(s) {unknown}; this box has {known}", param="devices"
                )
        owners: list[str] = []
        #: Named models that are bases: their resident copies belong with them (A-1).
        owner_bases: set[str] = set()
        for name in model_ids:
            record = self.registry.resolve(name)
            if record is None:
                raise ModelNotFoundError(name, known=self.registry.known_ids())
            serving = self.serving_record(record)
            # D66: cards granted to a model that cannot load would be taken from
            # their residents for nothing -- CrucibleForge leased [0, 1] for
            # K2-Horizon benchmarks whose load then died 0.3 s into startup.
            # Refused before the conflict scan and before any eviction.
            self._refuse_unsupported(serving, skip_if_ready=True)
            serving_id = serving.id
            if serving_id not in owners:
                owners.append(serving_id)
            if not serving.is_virtual:
                owner_bases.add(serving_id)
        # D91 (item 2): a named model another holder holds is not taken from
        # them -- this lease gets its own copy of it instead.
        me = self._caller_for_holder(holder, holder_key)
        for serving_id in list(owners):
            record_now = self.registry.get(serving_id)
            if record_now is None or getattr(record_now, "ephemeral", False):
                continue
            held = self._held_by_other(serving_id, caller=me, cards=wanted)
            if held is None:
                continue
            other, clients = held
            owners.remove(serving_id)
            log.info(
                "a lease named a model another holder holds; it gets its own instance",
                model_id=serving_id,
                holder=holder,
                held_by=other.holder if other is not None else None,
                held_lease=other.id if other is not None else None,
                in_flight_clients=clients or None,
            )
            requests.append(
                InstanceRequest(
                    model=serving_id,
                    load=False,
                    origin="second_holder",
                    index=len(requests),
                )
            )
            sources.append(record_now)
        planned = self._plan_instances(requests, sources, cards=wanted)
        clash = self.leases.conflicts(wanted)
        if clash:
            # Ask a worse-class holder to leave (D56) or let the book phrase
            # today's conflict -- either way this raises.
            self._vacate_or_conflict(wanted, clash, holder=holder, priority=tier)
        in_flight = self._loads_onto(wanted)
        if in_flight:
            # Only a load whose PLAN overlaps these cards (A-10): one elsewhere
            # cannot land here, and one still queued for the gate has no plan
            # yet -- it reads the lease book when it plans, so it routes around
            # this grant by itself.
            names = ", ".join(f"{mid} on CUDA {sorted(devs)}" for mid, devs in in_flight.items())
            raise ModelBusyError(
                f"a model load is in flight ({names}) and may land on these cards; retry "
                f"once it settles",
                details={
                    "retry_after_s": BUSY_RETRY_AFTER_S,
                    "loading": sorted(in_flight),
                    "loading_devices": {mid: sorted(devs) for mid, devs in in_flight.items()},
                },
            )
        busy: list[InstanceInfo] = []
        pinned: list[InstanceInfo] = []
        tiered: list[InstanceInfo] = []
        #: Chat models whose own idle time is not over: a deciding broker's rule (D112).
        kept: list[InstanceInfo] = []
        victims: list[InstanceInfo] = []
        adopted: list[str] = []
        held_elsewhere: list[tuple[InstanceInfo, GpuLease]] = []
        for instance in self.supervisor.list():
            if instance.model_id in owners or instance.plan is None:
                continue
            if not (set(instance.plan.devices) & set(wanted)):
                continue
            named_by = self.leases.for_model(instance.model_id)
            if named_by is not None and not self._is_copy_of(instance.model_id, owner_bases):
                # D91: another lease's model on these cards is that holder's --
                # never evicted for a second holder, whatever its state.
                held_elsewhere.append((instance, named_by))
                continue
            if self._is_copy_of(instance.model_id, owner_bases):
                # A-1: ``base@b`` on the cards a lease for ``base`` just claimed
                # is the holder's own model, not a squatter -- stopping it was
                # the "loaded, gone 6 s later" of 2026-11-09. It is kept, and
                # named in the lease so it may be planned here again, its
                # activity keeps the lease alive and the release takes it down
                # with the rest -- unless another lease already names it (a
                # model belongs to at most one).
                if self.leases.for_model(instance.model_id) is None:
                    adopted.append(instance.model_id)
                continue
            if instance.state == "loading" or instance.active_requests > 0:
                busy.append(instance)
            elif self.broker_gate is not None and self.broker_gate.keeps(instance.model_id, tier):
                kept.append(instance)
            elif instance.ttl_s == 0 and not force:
                pinned.append(instance)
            elif instance.priority < tier and not force:
                # A better-tier resident is a standing claim the way a pin is
                # (D46): "a load may displace only equal-or-worse tiers" must
                # hold for the lease plane too, or reserve_gpus is an end-run
                # around the tier rule. The claim's own class (D56) is what it
                # is measured against -- the default class 3 keeps the pre-D56
                # rule to the byte. force works exactly as it does for a pin.
                tiered.append(instance)
            else:
                victims.append(instance)
        if held_elsewhere:
            first, named_by = held_elsewhere[0]
            raise instance_held(
                first.model_id, named_by, what=f"to lease CUDA {wanted} to {holder}"
            )
        if busy:
            names = ", ".join(f"{i.model_id} ({i.active_requests} in flight)" for i in busy)
            raise ModelBusyError(
                f"{names} is serving on CUDA {wanted}; a lease never interrupts a stream "
                f"(D36). Retry when it is idle.",
                details={"retry_after_s": BUSY_RETRY_AFTER_S, "busy_models": _busy_rows(busy)},
            )
        if kept:
            names = ", ".join(i.model_id for i in kept)
            raise LeaseConflictError(
                f"{names} on CUDA {wanted} belongs to a program that has not agreed to be moved, "
                f"or to an interactive one that has not been idle for long enough, force or not. "
                f"Retry later, or lease other cards",
                details={
                    "code": "resident_outranks",
                    "priority_models": [i.model_id for i in kept],
                    "priority": tier,
                    "retry_after_s": BUSY_RETRY_AFTER_S,
                },
            )
        if pinned:
            names = ", ".join(i.model_id for i in pinned)
            raise LeaseConflictError(
                f"pinned model(s) {names} are resident on CUDA {wanted}; pass force=true to "
                f"evict them -- the pin reconciler brings them back on other cards if they "
                f"fit, or on these once the lease ends",
                param="force",
                details={"code": "resident_pinned", "pinned": [i.model_id for i in pinned]},
            )
        if tiered:
            names = ", ".join(f"{i.model_id} (priority {i.priority})" for i in tiered)
            raise LeaseConflictError(
                f"higher-priority model(s) {names} are resident on CUDA {wanted}; a lease "
                f"grant at priority {tier} does not outrank a better tier (D46). Pass "
                f"force=true to evict them anyway, or lease other cards",
                param="force",
                details={
                    "code": "resident_outranks",
                    "priority_models": [i.model_id for i in tiered],
                    "priority": tier,
                },
            )
        # Book first, evict second. The planner reads the book, and every
        # supervisor.stop() below yields to the event loop for the length of a
        # child teardown: with the entry written afterwards, a JIT load (or
        # the pin reconciler, or the rebalancer) planning during those awaits
        # saw the cards unblocked and landed on the VRAM the victim had just
        # freed, and two overlapping grants both passed conflicts() and both
        # evicted before one of them lost at the book. Nothing between the
        # checks above and this line awaits, so the scan and the entry are one
        # atomic step; a failed eviction takes the entry back out because every
        # caller only ever releases a lease it was handed.
        lease = self.leases.acquire(
            wanted,
            holder=holder,
            model_ids=[*owners, *adopted],
            reason=reason,
            idle_ttl_s=idle_ttl_s,
            priority=tier,
            vacate_url=vacate_url,
            vacate_token=vacate_token,
            holder_peer=holder_peer,
            holder_key=holder_key,
            holder_label=holder_label,
            needs=needs,
        )
        evicted: list[dict[str, Any]] = []
        try:
            for victim in victims:
                current = self.supervisor.get(victim.model_id)
                if current is None:
                    continue  # gone on its own while an earlier victim was torn down
                if current.active_requests > 0:
                    # Idle at the scan, busy now: the stop has no busy guard of
                    # its own, and D36 holds across the whole grant.
                    raise ModelBusyError(
                        f"{current.model_id} picked up {current.active_requests} request(s) "
                        f"on CUDA {wanted} while the lease was being granted; a lease never "
                        f"interrupts a stream (D36). Retry when it is idle.",
                        details={
                            "retry_after_s": BUSY_RETRY_AFTER_S,
                            "busy_models": _busy_rows([current]),
                        },
                    )
                log.info(
                    "evicting for a gpu lease",
                    victim=victim.model_id,
                    devices=wanted,
                    holder=holder,
                    for_models=owners,
                )
                self._record_eviction(victim.model_id, reason="lease", evicted_by=holder)
                await self.supervisor.stop(victim.model_id)
                evicted.append(
                    {
                        "model_id": victim.model_id,
                        "reason": "lease",
                        "devices": sorted(
                            int(d) for d in (victim.plan.devices if victim.plan else ())
                        ),
                        "priority": victim.priority,
                    }
                )
        except BaseException:
            # CancelledError included: a cancelled benchmark must not leave a
            # lease standing that nobody holds a handle to.
            self.leases.release(lease.id)
            raise
        if evicted:
            # The holder starts allocating the moment it has the lease; give the
            # driver the same beat the supervisor gives its own VRAM sample, or
            # the holder allocates into memory that has not been handed back.
            await self._settle_vram()
        instance_rows: list[dict[str, Any]] = []
        if planned:
            instance_rows = await self._grant_instances(lease, planned, evicted=evicted)
        # The host:port only -- a path or query is the holder's business, and
        # the token never reaches a log line at all (D6, D56).
        vacate_target = None
        if vacate_url:
            vacate_host, vacate_port = vacate_url_target(vacate_url)
            vacate_target = f"{vacate_host}:{vacate_port}"
        log.info(
            "gpu lease acquired",
            lease_id=lease.id,
            devices=wanted,
            holder=holder,
            model_ids=list(lease.model_ids),
            adopted=adopted or None,
            evicted=[row["model_id"] for row in evicted] or None,
            idle_ttl_s=idle_ttl_s,
            reason=reason or None,
            priority=tier,
            vacate_target=vacate_target,
            instances=[row["id"] for row in instance_rows] or None,
        )
        return LeaseGrant(
            lease=lease,
            evicted=evicted,
            adopted=adopted,
            placement=placement,
            instances=instance_rows,
        )

    async def _grant_instances(
        self,
        lease: GpuLease,
        planned: Sequence[tuple[InstanceRequest, ModelRecord, list[str | None], list[int]]],
        *,
        evicted: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Create (and load) a grant's instances, all or nothing (D91, runner requirement 2).

        Every record and spec is made first; then each instance asking to load
        is loaded, one at a time, on its cards. Any failure unloads what came
        up, drops every record and spec, releases the lease and raises ONE
        error -- the first failure's status and code -- whose
        ``details.instances[]`` gives each instance's ``state`` (``loaded`` /
        ``failed`` / ``not_attempted`` / ``not_loaded``) and, for the failure,
        its ``code`` and ``reason``. The idle residents the grant evicted are
        not brought back (``details.evicted``).
        """
        made: list[ModelRecord] = []
        report: dict[str, dict[str, Any]] = {}
        source_tag = f"api:/api/leases/{lease.id}"
        try:
            for request, source, ids, gpus in planned:
                for planned_id in ids:
                    tag = (
                        planned_id[len(source.id) + 1 :]
                        if request.tag is not None and planned_id is not None
                        else None
                    )
                    record = self._make_instance(
                        lease,
                        source,
                        instance_id=planned_id,
                        devices=gpus,
                        launch=request.launch,
                        tag=tag,
                        load=request.load,
                        origin=request.origin,
                    )
                    made.append(record)
                    instance_id = record.id
                    report[instance_id] = {
                        "id": instance_id,
                        "model": instance_id,
                        "base_model_id": source.id,
                        "devices": list(gpus),
                        "state": "not_attempted" if request.load else "not_loaded",
                    }
            for record in made:
                found = self.instance_of(record.id)
                if found is None or not found[1].load:
                    continue
                try:
                    await self._load_instance(
                        record,
                        source=attributed_source(source_tag, lease.holder),
                        priority=lease.priority,
                    )
                except StudioForgeError as exc:
                    report[record.id].update(
                        {
                            "state": "failed",
                            "code": exc.code,
                            "status": exc.status_code,
                            "reason": exc.message,
                        }
                    )
                    raise
                report[record.id]["state"] = "loaded"
        except BaseException as exc:
            await self._roll_back_grant(lease, made, report)
            if isinstance(exc, StudioForgeError):
                raise self._grant_failure(lease, exc, report, evicted) from exc
            raise
        return self.instance_rows(lease)

    async def _roll_back_grant(
        self, lease: GpuLease, made: Sequence[ModelRecord], report: dict[str, dict[str, Any]]
    ) -> None:
        """Undo a failed grant: stop what came up, drop records and specs, release the lease."""
        for record in made:
            instance = self.supervisor.get(record.id)
            if instance is not None:
                with contextlib.suppress(Exception):
                    await self.supervisor.stop(record.id)
                if report.get(record.id, {}).get("state") == "loaded":
                    report[record.id]["state"] = "rolled_back"
            self._drop_instance(record.id, lease.id)
        if self.leases.get(lease.id) is not None:
            self.leases.release(lease.id)
        log.warning(
            "lease grant rolled back: an instance could not be created or loaded",
            lease_id=lease.id,
            holder=lease.holder,
            instances={key: row.get("state") for key, row in report.items()},
        )

    @staticmethod
    def _grant_failure(
        lease: GpuLease,
        exc: StudioForgeError,
        report: Mapping[str, Mapping[str, Any]],
        evicted: Sequence[Mapping[str, Any]],
    ) -> StudioForgeError:
        """The one error a failed all-or-nothing grant answers with (runner requirement 2)."""
        failed = [row for row in report.values() if row.get("state") == "failed"]
        what = (
            f"instance {failed[0]['id']} could not be loaded: {exc.message}"
            if failed
            else f"its instances could not be created: {exc.message}"
        )
        details = dict(exc.details or {})
        details.update(
            {
                "code": exc.code,
                "lease_rolled_back": True,
                "lease_id": lease.id,
                "instances": [dict(row) for row in report.values()],
                "evicted": [dict(row) for row in evicted],
            }
        )
        error = StudioForgeError(
            f"lease not granted -- {what}. Nothing was kept: the instances already up were "
            f"unloaded and lease {lease.id} was released. details.instances says what became "
            f"of each.",
            code=exc.code,
            param=exc.param,
            status_code=exc.status_code,
            details=details,
        )
        error.error_type = exc.error_type
        return error

    def _loads_onto(self, devices: Iterable[int]) -> dict[str, frozenset[int]]:
        """In-flight loads whose PLANNED cards overlap ``devices`` (D87, A-10)."""
        wanted = {int(d) for d in devices}
        return {
            model_id: planned
            for model_id, planned in self._loading_devices.items()
            if model_id in self._loading and planned & wanted
        }

    def _is_copy_of(self, model_id: str, bases: set[str]) -> bool:
        """Whether ``model_id`` is a virtual copy (``<base>@<tag>``) of one of ``bases`` (A-1)."""
        if not bases:
            return False
        record = self.registry.get(model_id)
        return (
            record is not None
            and bool(getattr(record, "is_virtual", False))
            and getattr(record, "base_model_id", None) in bases
        )

    async def acquire_lease_auto(self, **kwargs: Any) -> tuple[GpuLease, AutoPlacement]:
        """:meth:`grant_lease` with the card chosen, returning the placement too (D78).

        Takes :meth:`grant_lease`'s keyword arguments except ``devices``. The
        placement is computed once and the grant is made on its cards; a
        resident that became busy between the two is the grant's usual 503.
        """
        grant = await self.grant_lease("auto", **kwargs)
        assert grant.placement is not None  # an auto grant always carries its placement
        return grant.lease, grant.placement

    def auto_lease_placement(
        self,
        devices: str | None,
        *,
        priority: int,
        model_ids: Sequence[str] = (),
        force: bool = False,
        min_free_gib: float | None = None,
        prefer: Sequence[int] = (),
        avoid: Sequence[int] = (),
        count: int | None = None,
        class_keys: Sequence[str] = (),
        booked: Mapping[int, int] | None = None,
    ) -> AutoPlacement:
        """Choose the card(s) for an automatic lease, or raise the refusal (D78).

        The decision is :func:`choose_auto_devices` over the probe's cards, the
        supervisor's residents and the lease book. Since D87 (A-14) it also
        honours ``planner.excluded_devices`` (no model is planned there, so no
        automatic lease lands there either) and the named models' own saved
        placement -- a ``device_override`` or ``allowed_devices`` the lease's
        cards must fall inside -- and ``count`` asks for that many cards of one
        class (``class_key``); more than the box has is a 400. Nothing fitting
        raises the code a tenant already knows how to read, chosen by what
        stood in the way: ``model_busy`` (503) when a busy resident did and
        waiting may help; ``lease_conflict`` (409, the book's own phrasing)
        when leases did; ``lease_conflict`` on ``force`` when only pins or
        better tiers did; ``insufficient_vram`` (507) when ``min_free_gib``
        did; else a 400. Every refusal carries ``details.considered``.
        """
        if devices is not None and str(devices).strip().lower() != "auto":
            raise BadRequestError(
                'devices must be a list of CUDA indices, "auto", or omitted', param="devices"
            )
        for name, values in (("prefer", prefer), ("avoid", avoid)):
            if any(isinstance(v, bool) or not isinstance(v, int) for v in values):
                raise BadRequestError(f"{name} must be a list of CUDA indices", param=name)
        if min_free_gib is not None and (
            isinstance(min_free_gib, bool) or float(min_free_gib) <= 0
        ):
            raise BadRequestError("min_free_gib must be a positive number", param="min_free_gib")
        if count is not None and (
            isinstance(count, bool) or not isinstance(count, int) or count < 1
        ):
            raise BadRequestError("count must be a whole number of cards, 1 or more", param="count")
        try:
            gpus = list(self.planner.probe.list_gpus())
        except Exception as exc:  # noqa: BLE001 - a sick probe cannot place anything
            raise BadRequestError(
                f"automatic placement needs the GPU probe and it did not answer "
                f"({type(exc).__name__}); name the devices explicitly",
                code="placement_unavailable",
                param="devices",
            ) from exc
        if not gpus:
            raise BadRequestError(
                "automatic placement found no GPUs on this box",
                code="placement_unavailable",
                param="devices",
            )
        known = {int(g.index) for g in gpus}
        for name, values in (("prefer", prefer), ("avoid", avoid)):
            unknown = sorted({int(v) for v in values} - known)
            if unknown:
                raise BadRequestError(
                    f"{name} names unknown CUDA device(s) {unknown}; this box has {sorted(known)}",
                    param=name,
                )
        if count is not None and count > len(known):
            raise BadRequestError(
                f"count {count} asks for more cards than this box has ({len(known)}); ask for "
                f"{len(known)} or fewer",
                param="count",
            )
        owners: list[str] = []
        allowed: set[int] | None = None
        why: list[str] = []
        for name in model_ids:
            record = self.registry.resolve(name)
            if record is None:
                continue
            serving = self.serving_record(record)
            owners.append(serving.id)
            saved = serving.settings
            if saved.device_override:
                cards = {int(d) for d in saved.device_override}
                why.append(f"'{serving.id}' saves device_override {sorted(cards)}")
            elif saved.allowed_devices is not None:
                cards = {int(d) for d in saved.allowed_devices}
                why.append(f"'{serving.id}' saves allowed_devices {sorted(cards)}")
            else:
                continue
            allowed = cards if allowed is None else allowed & cards
        if class_keys:
            cards = {int(g.index) for g in gpus if card_class_key(g) in class_keys}
            why.append(f"the request accepts {', '.join(class_keys)}")
            allowed = cards if allowed is None else allowed & cards
        gate = self.broker_gate
        placement = choose_auto_devices(
            gpus,
            self.supervisor.list(),
            self.leases,
            priority=priority,
            owners=owners,
            force=force,
            min_free_gib=min_free_gib,
            prefer=prefer,
            avoid=avoid,
            excluded=self.config.planner.excluded_devices,
            allowed=allowed,
            allowed_reason="; ".join(why) or None,
            count=count or 1,
            keeps=None if gate is None else functools.partial(gate.keeps, against=priority),
            booked=booked,
        )
        if not placement.refused:
            return placement
        raise self._auto_placement_refusal(placement, priority=priority)

    def _auto_placement_refusal(
        self, placement: AutoPlacement, *, priority: int
    ) -> StudioForgeError:
        verdicts = placement.verdicts()
        considered: dict[str, Any] = {"considered": list(placement.considered), "placement": "auto"}
        rows = placement.considered
        want = placement.count
        # The pre-D87 sentences, word for word, for a one-card ask; a count names itself.
        none_free = "no card is free" if want == 1 else f"no {want} cards of one class are free"
        if VERDICT_BUSY in verdicts:
            busy = [row for row in rows if row["verdict"] == VERDICT_BUSY]
            busy_devices = {int(row["device"]) for row in busy}
            busy_instances = [
                i
                for i in self.supervisor.list()
                if i.plan is not None
                and {int(d) for d in i.plan.devices} & busy_devices
                and (i.state == "loading" or i.active_requests > 0)
            ]
            return ModelBusyError(
                f"{none_free} for an automatic lease: "
                + "; ".join(f"CUDA {row['device']}: {row['detail']}" for row in busy)
                + ". A lease never interrupts a stream (D36); retry when one is idle, or "
                "name a card.",
                details={
                    **considered,
                    "retry_after_s": BUSY_RETRY_AFTER_S,
                    "busy_models": _busy_rows(busy_instances),
                },
            )
        if VERDICT_LEASED in verdicts:
            leased = [int(row["device"]) for row in rows if row["verdict"] == VERDICT_LEASED]
            error = self.leases.conflict_error(leased, self.leases.conflicts(leased))
            error.message = (
                f"{none_free} for an automatic lease; the ones not otherwise ruled out are "
                "leased: " + error.message + " Automatic placement never asks a holder to "
                "vacate -- name the card to invoke D56."
            )
            error.details.update(considered)
            return error
        if VERDICT_PINNED in verdicts or VERDICT_BETTER_TIER in verdicts:
            held = [
                f"CUDA {row['device']}: {row['detail']} ({row['verdict']})"
                for row in rows
                if row["verdict"] in (VERDICT_PINNED, VERDICT_BETTER_TIER)
            ]
            return LeaseConflictError(
                f"{none_free} for an automatic lease without evicting a pinned or "
                f"better-tier resident: {'; '.join(held)}. Pass force=true to evict them "
                f"(the pin reconciler brings a pinned one back elsewhere), or lease other "
                f"cards; the claim's class is {priority}.",
                param="force",
                details={
                    **considered,
                    "code": (
                        "resident_pinned" if VERDICT_PINNED in verdicts else "resident_outranks"
                    ),
                    "priority": priority,
                },
            )
        if VERDICT_TOO_LITTLE_FREE in verdicts:
            short = [
                f"CUDA {row['device']}: {row['detail']}"
                for row in rows
                if row["verdict"] == VERDICT_TOO_LITTLE_FREE
            ]
            return InsufficientVramError(
                "no card would have the free VRAM asked for: " + "; ".join(short),
                param="min_free_gib",
                details=considered,
            )
        if VERDICT_CANDIDATE in verdicts:
            # Free cards exist, just not ``want`` of one class (D87).
            classes: dict[str, list[int]] = {}
            for row in rows:
                if row["verdict"] == VERDICT_CANDIDATE:
                    classes.setdefault(str(row["class_key"]), []).append(int(row["device"]))
            spread = "; ".join(f"{key}: CUDA {cards}" for key, cards in sorted(classes.items()))
            return BadRequestError(
                f"{none_free} for an automatic lease: the free cards are {spread}. An automatic "
                f"lease of {want} cards takes them from ONE class, because a split runs at the "
                f"slower card's pace; name the cards to mix classes, or ask for fewer.",
                code="placement_unavailable",
                param="count",
                details=considered,
            )
        if verdicts <= {VERDICT_AVOIDED}:
            return BadRequestError(
                "no card is left to place onto: every GPU is named in avoid",
                param="avoid",
                details=considered,
            )
        return BadRequestError(
            "no card is left to place onto: "
            + "; ".join(f"CUDA {row['device']}: {row['detail']}" for row in rows)
            + ". Clear the exclusion or the model's saved placement, or name the cards.",
            code="placement_unavailable",
            param="devices",
            details=considered,
        )

    def _booked(
        self,
        holder: str,
        holder_key: str | None,
        holder_label: str | None,
        for_s: float | None,
    ) -> dict[int, int]:
        """Who has booked which card for the time this holder wants one (``booked`` of
        :func:`choose_auto_devices`); empty unless ``leases.plan_ahead`` is on (D116)."""
        if self.bookings is None or not self.config.leases.plan_ahead:
            return {}
        return self.bookings(holder, holder_key, holder_label, for_s)

    def cards_to_move_to(self, lease: GpuLease, wanted: Iterable[int]) -> list[dict[str, Any]]:
        """Free cards that fit the holder of ``lease``, which is asked to leave ``wanted`` (D116).

        As many as it has now, placed as an automatic lease of its own would be. What it can run on
        is what it said (``needs``); a holder that said nothing gets cards of the class it is on.
        Cards already named to another holder on its way out are left alone, and so are those that
        somebody else has booked for the time it still needs (any booking to come, when it did
        not say how long or is over its time). ``[{index, class_key, free_gib}]``, measured now;
        empty when there are none, and while ``leases.plan_ahead`` is off.
        """
        if not self.config.leases.plan_ahead:
            return []
        needs = lease.needs or LeaseNeeds()
        taken = {*wanted, *lease.devices}
        for other in self.leases.all():
            if other.id != lease.id and other.vacating():
                taken |= {card["index"] for card in other.vacate_move_to}
        left_s = None if needs.expected_end_at is None else needs.expected_end_at - time.time()
        if left_s is not None and left_s <= 0:
            left_s = None
        booked = self._booked(lease.holder, lease.holder_key, lease.holder_label, left_s)
        taken |= {device for device, mark in booked.items() if mark > 0}
        try:
            classes = needs.class_keys
            if not classes and needs.min_free_gib is None:
                gpus = self.planner.probe.list_gpus()
                classes = sorted({card_class_key(g) for g in gpus if g.index in lease.devices})
            placement = self.auto_lease_placement(
                None,
                priority=lease.priority,
                model_ids=lease.model_ids,
                min_free_gib=needs.min_free_gib,
                avoid=sorted(taken),
                count=len(lease.devices),
                class_keys=classes,
                booked=booked,
            )
            return [
                {"index": r["device"], "class_key": r["class_key"], "free_gib": r["free_gib"]}
                for r in placement.considered
                if r["device"] in (placement.devices or [])
            ]
        except Exception as exc:  # noqa: BLE001 - a hint: the request to leave goes out without it
            log.info("no card to move to", lease_id=lease.id, reason=type(exc).__name__)
            return []

    def _vacate_or_conflict(
        self, wanted: list[int], clash: list[GpuLease], *, holder: str, priority: int
    ) -> None:
        """A better class may ask a worse-class holder to leave; nobody is made to (D56).

        Always raises. ``lease_vacating`` (409, ``retry_after_s``) when EVERY
        clashing lease is strictly worse than ``priority`` and registered a
        ``vacate_url``; the request is POSTed once per lease per window and
        the requester re-asks on the interval it was given. Otherwise -- an
        equal or better class in the way, a holder that cannot be asked, or a
        window that lapsed without a release -- the book's plain
        ``lease_conflict``, exactly as before. ``force`` never enters here: a
        standing lease is never overridden, vacating or not. Nothing awaits
        between the scan and the stamps, so two askers cannot both send.
        """
        now = time.time()
        askable = [lease for lease in clash if lease.priority > priority and lease.vacate_url]
        if len(askable) != len(clash):
            error = self.leases.conflict_error(wanted, clash, now=now)
            if any(lease.priority <= priority for lease in clash):
                # The requester's class does not outrank a holder in the way, so
                # no vacate could ever be asked: waiting is the only path (D87).
                error.details.update({"code": "lease_outranked"})
            raise error
        window_s = float(self.config.leases.vacate_timeout_s)
        sent: list[str] = []
        for lease in askable:
            if not vacate_reaskable(lease, now):
                continue  # in flight (dedupe) or inside the post-lapse quiet period
            self.leases.mark_vacating(
                lease.id,
                requested_by=holder,
                deadline_s=window_s,
                now=now,
                move_to=self.cards_to_move_to(lease, wanted),
            )
            body = vacate_request_body(
                lease, requester=holder, requester_priority=priority, deadline_s=window_s
            )
            self._spawn_vacate(lease, body)
            sent.append(lease.id)
        vacating = [lease for lease in askable if lease.vacating(now)]
        if len(vacating) != len(askable):
            # At least one holder let its window lapse and is not to be
            # nagged yet: the honest answer is today's conflict, with
            # details.vacate saying "asked, and refused".
            raise self.leases.conflict_error(wanted, clash, now=now)
        deadline = min(lease.vacate_deadline or now for lease in vacating)
        retry_after = max(
            1, int(min(float(self.config.leases.vacate_retry_after_s), max(1.0, deadline - now)))
        )
        names = "; ".join(
            f"lease {lease.id} ({lease.holder}, priority {lease.priority}) holds "
            f"CUDA {sorted(set(lease.devices) & set(wanted))}"
            for lease in vacating
        )
        raise LeaseConflictError(
            f"CUDA {wanted} is leased by a worse class and the holder has been asked to "
            f"vacate: {names}. Re-ask in {retry_after}s; the cards are yours once the holder "
            f"releases, or the answer becomes lease_conflict at the deadline.",
            code="lease_vacating",
            param="devices",
            details={
                "leases": [lease_view(lease, now=now) for lease in clash],
                "vacate": {
                    "state": "vacating",
                    "leases": [lease.id for lease in vacating],
                    "requested": sent,
                    "requester": holder,
                    "requester_priority": priority,
                    "deadline": deadline,
                },
                "retry_after_s": retry_after,
            },
        )

    def _spawn_vacate(self, lease: GpuLease, body: dict[str, Any]) -> None:
        """Fire the vacate POST without parking the acquire behind it."""
        task = asyncio.create_task(
            self._send_vacate(lease, body), name=f"studioforge-vacate-{lease.id}"
        )
        self._vacate_tasks.add(task)
        task.add_done_callback(self._vacate_tasks.discard)

    async def _send_vacate(self, lease: GpuLease, body: dict[str, Any]) -> None:
        host, port = vacate_url_target(lease.vacate_url or "")
        target = f"{host}:{port}"
        log.info(
            "gpu lease vacate requested",
            lease_id=lease.id,
            holder=lease.holder,
            devices=list(lease.devices),
            requester=body.get("requester"),
            requester_priority=body.get("requester_priority"),
            deadline_s=body.get("deadline_s"),
            target=target,
        )
        try:
            delivered, status = await self._vacate_sender(
                lease, body, timeout_s=float(self.config.leases.vacate_callback_timeout_s)
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - the sender promised not to raise; belt and braces
            delivered, status = False, type(exc).__name__
        # Mark the lease only if it is still the one in the book: a release or
        # a sweep while the POST was in flight means the protocol worked.
        marked = self.leases.mark_vacate_delivery(
            lease.id,
            delivered=delivered,
            status=status,
            quiet_s=float(self.config.leases.vacate_timeout_s),
        )
        if delivered:
            log.info("gpu lease vacate delivered", lease_id=lease.id, target=target, status=status)
        else:
            # Never str(exc): a header h11 disliked is quoted back verbatim.
            log.warning(
                "gpu lease vacate not delivered; the window is closed and the next re-ask is "
                "answered lease_conflict (vacate.state undeliverable)",
                lease_id=lease.id,
                holder=lease.holder,
                target=target,
                status=status,
                reask_at=marked.vacate_reask_at if marked is not None else None,
            )

    async def _vacate_url_is_ours(self, url: str) -> bool:
        """Whether a ``vacate_url`` lands on this server's own listeners (D56)."""
        own_ports = {self.config.server.port, self.config.gui.port, self.config.watchdog.port}
        _host, port = vacate_url_target(url)
        if port not in own_ports:
            return False  # the common case, decided without any I/O
        own_addresses = self._own_addresses
        if own_addresses is None:
            try:
                from studioforge.core.netinfo import local_addresses

                found = await asyncio.to_thread(local_addresses)
                own_addresses = [entry.ip for entry in found]
                self._own_addresses = own_addresses
            except Exception as exc:  # noqa: BLE001 - loopback is still refused without this
                # Not cached: one transient failure of the address walk used to
                # write ``[]`` for the life of the process, silently disabling
                # the same-host check for every later lease. This call falls
                # back to the loopback-only rule and the next one asks again.
                own_addresses = []
                log.warning(
                    "could not enumerate this host's addresses for the vacate_url "
                    "same-host check; loopback is still refused, other own addresses "
                    "are not, and the walk is retried on the next lease",
                    error=repr(exc),
                )
        return await vacate_url_targets_self(url, own_ports=own_ports, own_addresses=own_addresses)

    def release_lease(self, lease_id: str) -> GpuLease:
        """Take the lease out of the book; its models stay resident.

        The book half of a release, and all of it for the in-process callers
        whose leases must keep their pre-D87 behaviour -- the benchmark and the
        parallel benchmark put back what they found themselves. Every API
        surface releases through :meth:`release_and_unload` instead (F-2).

        A lease's own instances (D91) never outlive it, whichever path ends
        it: their records go now and their children are stopped by a task.
        """
        lease = self._release_book(lease_id)
        ended = self._end_instances(lease, why="released")
        if ended:
            self._spawn_instance_stop(lease, ended, why="released")
        return lease

    def _spawn_instance_stop(self, lease: GpuLease, ids: Sequence[str], *, why: str) -> None:
        """Stop ended instances' children off a synchronous caller (D91)."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            log.warning(
                "no running loop; a released lease's instances stay up until their idle TTL",
                lease_id=lease.id,
                instances=list(ids),
            )
            return
        task = loop.create_task(
            self._stop_instances(list(ids), lease=lease, why=why),
            name=f"studioforge-lease-instances-{lease.id}",
        )
        self._lease_unload_tasks.add(task)
        task.add_done_callback(self._lease_unload_tasks.discard)

    def _release_book(self, lease_id: str) -> GpuLease:
        """The book entry out, logged; nothing else."""
        lease = self.leases.release(lease_id)
        log.info(
            "gpu lease released",
            lease_id=lease.id,
            devices=list(lease.devices),
            holder=lease.holder,
            # A release inside the window is the vacate protocol working.
            vacated_for=lease.vacate_requested_by if lease.vacate_deadline else None,
        )
        return lease

    async def release_and_unload(self, lease_id: str, *, unload_owned: bool = True) -> LeaseRelease:
        """Release a lease and unload the models it owns (D87, lead decision F-2).

        A lease is the resource boundary: the models it names -- the ones it
        was taken for, the copies the grant adopted, the ones a ``lease_id``
        load bound to it -- go down with it, so the cards come back clean
        instead of carrying an ordinary idle resident the next tenant must
        evict. ``unload_owned=False`` (``DELETE /api/leases/{id}?unload=false``)
        keeps them resident, the pre-D87 behaviour. Never cut: a model serving
        a request (or still loading), a pinned one, one another standing lease
        names, or one resident off the lease's cards stays up and is listed in
        ``kept`` with the reason -- the idle TTL takes a busy one down later.
        """
        standing = self.leases.get(lease_id)
        if standing is None:
            self.leases.release(lease_id)  # the book's own 404
        assert standing is not None
        # D91: the lease's instances first -- unreachable at once, their children
        # stopped (requests in flight end instance_released), records gone --
        # and only then the lease, so nothing else is planned onto the cards
        # while they empty. ``unload_owned`` never keeps an instance: it was
        # the lease's, not a model the holder found there.
        ended = self._end_instances(standing, why="released")
        stopped = await self._stop_instances(ended, lease=standing, why="released")
        lease = self._release_book(lease_id)
        result = await self._unload_lease_models(lease, unload=unload_owned, why="released")
        result.instances_ended = ended
        for instance_id in stopped:
            if instance_id not in result.unloaded:
                result.unloaded.append(instance_id)
        return result

    async def _unload_lease_models(
        self, lease: GpuLease, *, unload: bool, why: str
    ) -> LeaseRelease:
        """Unload a just-ended lease's idle, unpinned, no-longer-leased models (F-2)."""
        result = LeaseRelease(lease=lease)
        instance_ids = {spec.id for spec in lease.instances}
        for model_id in lease.model_ids:
            if model_id in instance_ids:
                continue  # D91: ended with the lease, before this
            instance = self.supervisor.get(model_id)
            if instance is None:
                continue
            keep: str | None = None
            on_cards = instance.plan is not None and bool(
                {int(d) for d in instance.plan.devices} & {int(d) for d in lease.devices}
            )
            if not unload:
                keep = "not_requested"
            elif not on_cards:
                # Named, but resident elsewhere (loaded before the lease and never
                # moved onto it): the lease's boundary is its cards, and a release
                # must not become a way to unload a model off them.
                keep = "elsewhere: resident off the lease's cards"
            elif (other := self.leases.for_model(model_id)) is not None:
                keep = f"leased: lease {other.id} ({other.holder}) names it"
            elif instance.ttl_s == 0:
                keep = "pinned"
            elif instance.state == "loading" or instance.active_requests > 0:
                keep = "busy"
            elif self.broker_gate is not None and self.broker_gate.stays_after(model_id, lease):
                keep = "busy: a benchmark loaded it and may be using it"
            if keep is not None:
                result.kept.append(
                    {"model_id": model_id, "reason": keep.split(":")[0], "detail": keep}
                )
                continue
            log.info(
                f"unloading a gpu lease's model: the lease was {why}",
                model_id=model_id,
                lease_id=lease.id,
                holder=lease.holder,
                devices=list(instance.plan.devices) if instance.plan else None,
            )
            self._record_eviction(model_id, reason=f"lease_{why}", evicted_by=lease.holder)
            # Housekeeping, not a deliberate unload: a pin reconciler or a
            # restore entry is not this release's business (it never reaches a
            # pinned model anyway).
            await self.unload(model_id, deliberate=False, source=f"lease:{lease.id}")
            result.unloaded.append(model_id)
        if result.unloaded or result.kept:
            log.info(
                "gpu lease models after the lease ended",
                lease_id=lease.id,
                ended=why,
                unloaded=result.unloaded or None,
                kept=[row["model_id"] for row in result.kept] or None,
            )
        return result

    def _spawn_lease_unload(self, lease: GpuLease, *, why: str) -> None:
        """Unload an expired lease's models without making the sweep step async (F-2).

        Skipped for this server's own benchmark leases (their runs put back
        what they found) and when nothing it names is resident; without a
        running loop (a synchronous caller) nothing is spawned.
        """
        if holder_family(lease.holder) in OWN_HOLDER_FAMILIES:
            return
        if not any(self.supervisor.get(model_id) is not None for model_id in lease.model_ids):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            log.debug("no running loop; an expired lease's models stay up", lease_id=lease.id)
            return
        task = loop.create_task(
            self._unload_lease_models(lease, unload=True, why=why),
            name=f"studioforge-lease-unload-{lease.id}",
        )
        self._lease_unload_tasks.add(task)
        task.add_done_callback(self._lease_unload_tasks.discard)

    def touch_lease(self, lease_id: str) -> GpuLease:
        """Restart a lease's idle clock -- the legacy name of :meth:`renew_lease`."""
        return self.leases.touch(lease_id)

    def renew_lease(self, lease_id: str) -> GpuLease:
        """Renew a lease: ``renew_time`` (= ``last_activity_at``) becomes this server's now.

        The Kubernetes Lease verb (D87): a holder renews by updating
        ``renew_time``; the server stamps its own clock whatever the holder
        sent, so a skewed client clock can neither shorten nor stretch a lease.
        """
        return self.leases.touch(lease_id)

    def lease_for_binding(self, lease_id: str, name: str) -> tuple[GpuLease, ModelRecord]:
        """The lease a ``lease_id`` load names, and the record that would join it (B.6).

        Read-only: 404 ``lease_not_found`` for an unknown lease, 404 for an
        unknown model, and 409 ``lease_conflict`` when ANOTHER standing lease
        already names the model -- a model belongs to at most one lease
        (:meth:`LeaseBook.for_model`), and quietly moving it would change the
        other holder's cards. Whether the caller may use the lease is the
        route's question (D80 ownership).
        """
        lease = self.leases.get(lease_id)
        if lease is None:
            raise LeaseNotFoundError(
                f"no lease '{lease_id}'; GET /api/leases (or server_status.leases) lists the "
                f"standing ones",
                param="lease_id",
            )
        record = self.registry.resolve(name)
        if record is None:
            raise ModelNotFoundError(name, known=self.registry.known_ids())
        serving = self.serving_record(record)
        other = self.leases.for_model(serving.id)
        if other is not None and other.id != lease.id:
            raise LeaseConflictError(
                f"'{serving.id}' is already named by lease {other.id} ({other.holder}) on CUDA "
                f"{sorted(other.devices)}; a model belongs to at most one lease. Release that "
                f"lease first, or load without lease_id.",
                param="lease_id",
                details={"code": "lease_conflict", "leases": [lease_view(other)]},
            )
        return lease, serving

    @staticmethod
    def _lease_bounds_check(
        lease: GpuLease,
        *,
        devices: Sequence[int] | None = None,
        allowed_devices: Sequence[int] | None = None,
    ) -> None:
        """A ``lease_id`` load's one-shot placement must stay on the lease's cards (B.6)."""
        held = {int(d) for d in lease.devices}
        if devices is not None and not {int(d) for d in devices} <= held:
            raise BadRequestError(
                f"devices {sorted(int(d) for d in devices)} reach outside lease {lease.id}, "
                f"which holds CUDA {sorted(held)}; a load bound to a lease runs on its cards. "
                f"Drop devices (the lease's cards are the placement) or name a subset of them.",
                param="devices",
                details={"lease_id": lease.id, "lease_devices": sorted(held)},
            )
        if allowed_devices is not None and not held <= {int(d) for d in allowed_devices}:
            raise BadRequestError(
                f"allowed_devices {sorted(int(d) for d in allowed_devices)} excludes cards of "
                f"lease {lease.id} (CUDA {sorted(held)}), and a load bound to a lease runs on "
                f"exactly its cards; drop allowed_devices, or widen it to the lease's cards.",
                param="allowed_devices",
                details={"lease_id": lease.id, "lease_devices": sorted(held)},
            )

    def restore_leases(self) -> bool:
        """The leases from before the restart; early in the boot, before anybody is answered
        (:meth:`start` does it again, which changes nothing). ``False``: they could not be read,
        which is not the same as "there are none": try again."""
        self._restore_leases()
        return not self.leases.blocked

    async def check_leases(self) -> bool:
        """Look at the lease table, now and then: is it (still, again) there? ``False``: every card
        counts as leased. The reading itself is done off the event loop."""
        book = self.leases
        answers = await asyncio.to_thread(book.look)
        if answers and not book.known and not book.declared:
            return self.restore_leases()
        if book.known or book.declared:
            book.looked(answers)
        if answers and book.mended():
            return self.restore_leases()
        return not book.blocked

    def _restore_leases(self) -> None:
        """Re-enter the leases the registry holds from before the restart (D61).

        The book decides what a restart keeps (:meth:`LeaseBook.restore`:
        not a row idle past its TTL, not this server's own benchmark's); this
        adds the one check only the manager can make -- a lease naming a CUDA
        device this box no longer has is released, because the planner could
        never honour it and a holder re-asking would be told the same. Never
        raises: a restore that fails leaves a traceback and a book that says
        it does not know (:attr:`LeaseBook.blocked`).
        """
        try:
            restored = self.leases.restore(grace_s=RESTART_GRACE_S)
            known = self._known_devices()
            now = time.time()
            kept = 0
            for lease in restored:
                unknown = [d for d in lease.devices if known is not None and d not in known]
                if unknown and lease.id in self.leases.damaged:
                    self.leases.cards_unknown(lease.id)
                    continue
                if unknown:
                    self.leases.release(lease.id)
                    log.warning(
                        "gpu lease dropped at restore: it names a CUDA device this box does "
                        "not have",
                        lease_id=lease.id,
                        holder=lease.holder,
                        devices=list(lease.devices),
                        unknown_devices=unknown,
                        known_devices=known,
                    )
                    continue
                expires = lease.expires_at
                self._restore_instances(lease)
                log.info(
                    "gpu lease restored",
                    lease_id=lease.id,
                    holder=lease.holder,
                    devices=list(lease.devices),
                    model_ids=list(lease.model_ids),
                    priority=lease.priority,
                    idle_s=round(max(0.0, now - lease.last_activity_at)),
                    expires_in=None if expires is None else round(max(0.0, expires - now)),
                    vacate_registered=bool(lease.vacate_url),
                )
                kept += 1
            log.info(
                "gpu leases restored from the registry",
                restored=kept,
                dropped=len(restored) - kept,
            )
        except Exception as exc:  # noqa: BLE001 - a boot never fails on the mirror
            self.leases.known = False
            log.exception(
                "gpu leases could not be restored; every GPU counts as leased", error=repr(exc)
            )

    def _restore_instances(self, lease: GpuLease) -> None:
        """Rebuild a restored lease's instance records, unloaded (D91, item 7).

        Each comes back as a copy of its base's settings today, on its stored
        cards with its stored launch; its first request loads it with exactly
        the shape it last ran with. One whose base is gone, or whose id a model
        has meanwhile taken, is dropped from the lease with a warning.
        """
        for spec in list(lease.instances):
            self._note_instance_number(spec.id)
            source = self.registry.get(spec.base_model_id)
            if source is None:
                log.warning(
                    "lease instance not restored: its base model is not in the library",
                    lease_id=lease.id,
                    instance_id=spec.id,
                    base_model_id=spec.base_model_id,
                )
                self.leases.detach_instances(lease.id, [spec.id])
                continue
            record = ephemeral_record(
                source,
                instance_id=spec.id,
                lease_id=lease.id,
                devices=spec.devices,
                launch=spec.launch,
                created_at=spec.created_at,
            )
            try:
                self.registry.add_ephemeral(record)
            except StudioForgeError as exc:
                log.warning(
                    "lease instance not restored: its id is taken",
                    lease_id=lease.id,
                    instance_id=spec.id,
                    error=exc.message,
                )
                self.leases.detach_instances(lease.id, [spec.id])
                continue
            log.info(
                "lease instance restored unloaded",
                lease_id=lease.id,
                instance_id=spec.id,
                base_model_id=spec.base_model_id,
                devices=list(spec.devices),
                loads_with=spec.loaded_spec or spec.launch or None,
            )

    def _expire_leases(self) -> None:
        """Release leases idle past their ttl; an owner's own activity counts as a touch.

        A handful of dict lookups per sweep; the touches reach the registry
        on the book's coalescing clock (D61), so a lease with a resident
        model costs one small write per sweep, not per request.
        """
        if not len(self.leases):
            return
        for lease in self.leases.all():
            for model_id in lease.model_ids:
                instance = self.supervisor.get(model_id)
                if instance is None:
                    continue
                if instance.state == "loading":
                    self.leases.touch(lease.id)
                    continue
                last = instance.last_activity_at or instance.started_at
                if last:
                    self.leases.touch(lease.id, at=last)
        for lease in self.leases.expired():
            if self.broker_gate is not None and self.broker_gate.owns_lease(lease.id):
                continue  # the broker ends its own, with a successor where one is due
            # D91: the lease's instances become unreachable before the book entry
            # goes; their children stop in the task below, busy or not.
            ended = self._end_instances(lease, why="expired")
            self.leases.release(lease.id)
            log.info(
                "gpu lease released by the system: idle past its ttl",
                lease_id=lease.id,
                holder=lease.holder,
                devices=list(lease.devices),
                model_ids=list(lease.model_ids),
                idle_ttl_s=lease.idle_ttl_s,
                vacate_pending_for=lease.vacate_requested_by if lease.vacating() else None,
            )
            # F-2: an expiry ends the lease the way a release does -- its idle
            # models go down with it (off the loop's own task, the sweep is sync).
            if ended:
                self._spawn_instance_stop(lease, ended, why="expired")
            self._spawn_lease_unload(lease, why="expired")

    def _apply_lease_profile(self, record: ModelRecord) -> tuple[ModelRecord, bool]:
        """Steer a leased model onto its cards in the measured-fastest shape (D43).

        Returns ``(record, parallel_auto)``. A lease naming this model means
        the cards are its alone, so: the placement is forced onto the lease's
        devices; the split mode (and micro-batch) come from the model's latest
        benchmark *on exactly those devices* when one exists -- tensor split
        measured slower than layer on this rig for a small model (D38) and
        faster at decode but slower at prefill for 27-31B ones (D83), so only
        a measurement may pick it;
        and the slot count is sized by the estimator even when
        ``models.default_parallel`` is an integer. An explicit per-model
        ``device_override``, ``split_mode`` or ``parallel`` still wins.
        """
        lease = self.leases.for_model(record.id)
        if lease is None:
            return record, False
        settings = record.settings
        updates: dict[str, Any] = {}
        basis = "default"
        if settings.device_override is None:
            updates["device_override"] = list(lease.devices)
        if settings.split_mode is None:
            best = self._measured_best_mode(record.id, lease.devices)
            if best is not None:
                updates["split_mode"] = best.get("split_mode") or "layer"
                if best.get("ubatch") and settings.ubatch_size is None:
                    updates["ubatch_size"] = int(best["ubatch"])
                basis = f"measured: {best.get('mode')}"
        parallel_auto = settings.parallel is None
        if updates:
            record = record.model_copy(update={"settings": settings.model_copy(update=updates)})
        log.info(
            "lease performance profile",
            model_id=record.id,
            lease_id=lease.id,
            devices=list(lease.devices),
            split_mode=record.settings.split_mode or "layer",
            split_basis=basis,
            parallel="auto" if parallel_auto else record.settings.parallel,
        )
        return record, parallel_auto

    def _measured_best_mode(self, model_id: str, devices: Sequence[int]) -> dict[str, Any] | None:
        """The winning generation mode of the latest benchmark on exactly ``devices``."""
        reader = getattr(self.db, "latest_benchmark", None)
        if reader is None:
            return None
        try:
            row = reader(model_id)
        except Exception:  # noqa: BLE001 - a missing table is not a load failure
            return None
        report = row.get("report") if isinstance(row, dict) else None
        if not isinstance(report, dict):
            return None
        best = report.get("best_generation_mode")
        for result in report.get("results") or []:
            if not isinstance(result, dict) or result.get("mode") != best:
                continue
            if sorted(int(d) for d in result.get("devices") or []) == sorted(devices):
                return result
        return None

    # -- TTL --------------------------------------------------------------

    def ttl_for(self, record: ModelRecord, *, priority: int | None = None) -> int:
        """Effective TTL in seconds; 0 means pinned (never idle-unload).

        Four steps: a pin wins outright; then the model's own ``ttl_s``; then
        ``models.ttl_by_priority`` for its load tier (D48), so a chat model can
        outlive background work without either one carrying a per-model
        override; then ``models.default_ttl_s``.

        ``priority`` names the tier to price. Omitted, it is resolved the D46
        way -- the running instance, the memo, the standing setting -- which
        keeps every existing call site source-compatible and lets an *unloaded*
        model still report a coherent ``effective_ttl_s``. The lookup is
        skipped entirely while ``ttl_by_priority`` is empty (the shipped
        default), so nothing about the pre-D48 answer changes on an upgrade.
        """
        if record.settings.pinned:
            return 0
        if record.settings.ttl_s is not None:
            return record.settings.ttl_s
        # D75: one timer for every model nobody gave a duration -- it outranks
        # the tier map and the default, both of which are defaults too.
        auto = self.config.models.auto_unload_idle_s
        if auto is not None:
            return int(auto)
        by_tier = self.config.models.ttl_by_priority
        if by_tier:
            tier = (
                priority
                if priority is not None
                else self._effective_priority(self.serving_record(record).id)
            )
            ttl = by_tier.get(int(tier))
            if ttl is not None:
                return int(ttl)
        return self.config.models.default_ttl_s

    def request_ttl_cap(self, model_id: str) -> int | None:
        """The longest idle timer a request may set on this model; ``None`` = no cap (D61).

        A request's ``ttl`` may shorten its model's idle timer and never
        lengthen it past its tier's: ``models.ttl_by_priority`` prices the
        tier the instance is serving at, and that price is the ceiling. No
        cap when the map is empty (the pre-D60 world, where the request's
        number was the only opinion), when the map does not price the tier,
        when the model carries its own ``settings.ttl_s`` (the owner's
        opinion, which outranks the tier's in :meth:`ttl_for` too), when it
        is pinned, or when the tier is priced ``0`` -- never-idle-unload is
        not a ceiling, and the instance is stamped ``0`` and protected on the
        write side anyway.

        Live consequence this closes: on 2026-09-10 a background turn sent
        ``ttl: 3600`` with no priority; the model was JIT-loaded at tier 3 and
        got an hour of idle timer instead of the policy's ten minutes.
        """
        resolved = self.registry.resolve(model_id)
        record = self.serving_record(resolved) if resolved else None
        instance = self.supervisor.get(record.id) if record else None
        if record is None or instance is None:
            return None
        if self.config.models.auto_unload_idle_s is not None:
            # D75: a duration the caller states overrides the auto-unload
            # default, in both directions -- there is no tier price to cap at.
            return None
        if record.settings.pinned or record.settings.ttl_s is not None:
            return None
        by_tier = self.config.models.ttl_by_priority
        if not by_tier or by_tier.get(int(instance.priority)) is None:
            return None
        cap = self.ttl_for(record, priority=instance.priority)
        return cap if cap > 0 else None

    async def _ttl_loop(self) -> None:
        interval = self.config.gateway.ttl_sweep_interval_s
        while True:
            await asyncio.sleep(interval)
            # One guard per step. A single try around all five meant a throw
            # inside the TTL sweep skipped lease expiry, the pin reconciler,
            # the rebalancer and the throughput sample for that iteration --
            # so a persistently failing sweep kept every lease standing
            # forever, evidenced by one repeating warning whose ``str(exc)``
            # was empty for half the exception types that cause it.
            await self._sweep_step("sweep_ttl", self._sweep_ttl)
            await self._sweep_step("expire_leases", self._expire_leases)
            await self._sweep_step("reconcile_pinned", self._maybe_reconcile_pinned)
            await self._sweep_step("rebalance", self._maybe_rebalance)
            await self._sweep_step("sample_throughput", self._sample_throughput)
            await self._sweep_step("monitor", self.monitor.tick)

    async def _sweep_step(self, name: str, step: Callable[[], Any]) -> None:
        """Run one sweep step; a failure is logged with its traceback and skipped."""
        try:
            result = step()
            if asyncio.iscoroutine(result):
                await result
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - the sweeper must never die
            log.exception("ttl sweep step failed", step=name, error=repr(exc))

    async def _sweep_ttl(self) -> None:
        now = time.time()
        for instance in self.supervisor.list():
            if instance.state != "ready" or instance.active_requests > 0:
                continue
            if self._model_was_removed(instance.model_id):
                # The file is gone (its directory was walked and it was not
                # there): on Linux the child keeps serving from the unlinked
                # inode while /v1/models 404s it and /api/status lists it, and a
                # pinned one holds its VRAM until restart. A model that is
                # merely *unreachable* (its drive dropped) is kept stale by the
                # registry and is not touched here (WP17 R3).
                log.warning(
                    "unloading a model whose file was removed",
                    model_id=instance.model_id,
                    pid=instance.pid,
                    port=instance.port,
                )
                self._record_eviction(instance.model_id, reason="removed")
                await self.supervisor.stop(instance.model_id)
                continue
            ttl = instance.ttl_s
            if not ttl:  # None or 0 -> pinned / no TTL
                continue
            last = instance.last_activity_at or instance.started_at or now
            idle = now - last
            if idle >= ttl:
                log.info(
                    "unloading idle model",
                    model_id=instance.model_id,
                    idle_s=round(idle),
                    ttl_s=ttl,
                )
                self._record_eviction(instance.model_id, reason="ttl")
                await self.supervisor.stop(instance.model_id)

    # -- pinned-model reconciler (D41) --------------------------------------

    #: First retry delay after a pinned reload fails, and its ceiling. The
    #: sweep runs every ~15s; retrying a load that just failed on the very
    #: next sweep would mostly re-measure the same full rig.
    PIN_RETRY_BASE_S = 60.0
    PIN_RETRY_CAP_S = 900.0

    def _maybe_reconcile_pinned(self) -> None:
        """Spawn one reconcile pass when a pinned model is down and wanted up.

        A task rather than an await: a cold load takes minutes, and the TTL
        sweeper must keep sweeping while it runs. At most one pass is in
        flight; the pass itself serialises behind the load gate like any
        other caller (D29).
        """
        if self._draining or not self.config.models.auto_load_pinned:
            return
        if self._autoload_task is not None and not self._autoload_task.done():
            return  # boot warm-up still owns the job
        if self._reconcile_task is not None and not self._reconcile_task.done():
            return
        wanted = self._pinned_needing_load()
        if not wanted:
            return
        self._reconcile_task = asyncio.create_task(
            self._reconcile_pinned(wanted), name="studioforge-pin-reconcile"
        )

    def _pinned_needing_load(self) -> list[str]:
        """Serving ids of pinned models that should be resident but are not.

        Skips a model that is already up or coming up, one a caller
        deliberately unloaded (:meth:`unload` marks those), one whose load is
        in flight, one inside its failure backoff window, and one under a
        smoke test or a benchmark -- those runs unload and reload the model
        themselves (without the deliberate-unload mark, D41), and a reconcile
        load spawned in their unload->lease->load gap would race the run and
        fail its next grant with "a model load is in flight".
        """
        now = time.time()
        under_test = {self._testing, getattr(self.benchmarker, "benchmarking", None)}
        wanted: list[str] = []
        for record in self.registry.all():
            if not record.settings.pinned:
                continue
            serving = self.serving_record(record)
            serving_id = serving.id
            if serving_id in wanted or serving_id in self._loading or serving_id in under_test:
                continue
            instance = self.supervisor.get(serving_id)
            if instance is not None and instance.state in ("ready", "loading"):
                continue
            if serving_id in self._pin_suppressed:
                continue
            if self.broker_gate is not None and self.broker_gate.is_away(serving_id):
                continue  # the broker moved it, and brings it back when there is room
            next_at, _delay = self._pin_retry.get(serving_id, (0.0, 0.0))
            if now < next_at:
                continue
            if self._arch_skip(serving, what="pin reconciler"):
                # D66: skipped, not backed off -- no amount of waiting loads it,
                # and the check is a cached lookup. Logged once; picked up again
                # the sweep after a build that includes it becomes the one used.
                continue
            wanted.append(serving_id)
        return wanted

    async def _reconcile_pinned(self, wanted: list[str]) -> None:
        """Reload each missing pinned model, backing off per model on failure.

        Loads carry no special licence: the planner treats them like the boot
        autoload (idle unpinned models may be evicted per policy, a busy model
        never -- D36), and a refusal is a WARNING plus a longer wait, not a
        crash of the sweep.
        """
        for serving_id in wanted:
            if self._draining:
                return
            if serving_id in self._pin_suppressed:
                continue  # unloaded by somebody since the list was made
            try:
                await self.load(serving_id, source="pin-reconcile", hold_traffic=False)
                log.info("reloaded pinned model", model_id=serving_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - one model must not block the rest
                _next, delay = self._pin_retry.get(serving_id, (0.0, 0.0))
                delay = min(max(delay * 2, self.PIN_RETRY_BASE_S), self.PIN_RETRY_CAP_S)
                self._pin_retry[serving_id] = (time.time() + delay, delay)
                log.warning(
                    "pinned model failed to reload; backing off",
                    model_id=serving_id,
                    retry_in_s=round(delay),
                    error=str(exc),
                )

    # -- placement rebalancer (D42) ------------------------------------------

    #: How long a model must have been idle before it may be relocated. A
    #: relocation is a reload, and a reload drops the child's prompt cache --
    #: on an agent/RP workload that cache is a ~100k-token reprocess, so a
    #: model is only moved when its conversation has plausibly gone away.
    REBALANCE_MIN_IDLE_S = 300.0
    #: Per-model floor between relocations (and between "suggest" log lines).
    #: The win is removing a *standing* misplacement; anything that needs to
    #: move more often than this is churn, not optimisation.
    REBALANCE_COOLDOWN_S = 1800.0
    #: How often the rebalancer *looks* at all, and how long an unchanged
    #: layout's answer is trusted before the planner is asked again. The
    #: sweep runs every 15 s; a planner preview is NVML plus estimate
    #: arithmetic, and the steady state must cost nothing.
    REBALANCE_CHECK_S = 60.0
    REBALANCE_RECHECK_S = 600.0

    def _maybe_rebalance(self) -> None:
        """Spawn one relocation when a resident model has a strictly better home.

        Placements accrete: each plan was optimal for the instant it was made,
        and nothing used to revisit it when the world changed. Measured on this
        rig -- a 27B placed on [1, 3] because a 31B held [1, 0, 2], still
        sharing GPU1 long after the 31B's reload shrank it to [0, 1], while
        both 3090s sat free. This pass re-asks the planner's question for idle
        residents, on a quiet box, and acts only on a strict improvement.
        """
        mode = getattr(self.config.planner, "rebalance", "off")
        if mode not in ("suggest", "auto") or self._draining:
            return
        if self._rebalance_task is not None and not self._rebalance_task.done():
            return
        if self._reconcile_task is not None and not self._reconcile_task.done():
            return
        if self._busy_reason() is not None:
            # Any in-flight request, load, test or benchmark: a relocation
            # would compete with it for PCIe and CPU, and the layout it was
            # computed against is about to change anyway.
            return
        now = time.time()
        if now - self._rebalance_checked_at < self.REBALANCE_CHECK_S:
            return
        self._rebalance_checked_at = now
        found = self._rebalance_opportunity()
        if found is None:
            return
        model_id, plan, reason = found
        self._rebalance_last[model_id] = time.time()
        if mode == "suggest":
            log.info(
                "rebalance available (planner.rebalance=suggest; not acting)",
                model_id=model_id,
                to_devices=list(plan.devices),
                reason=reason,
            )
            return
        self._rebalance_task = asyncio.create_task(
            self._rebalance(model_id, plan, reason), name="studioforge-rebalance"
        )

    def _rebalance_opportunity(self) -> tuple[str, LoadPlan, str] | None:
        """The first idle resident with a strictly better no-evict placement.

        "Strictly better" is deliberately narrow -- two triggers, both about
        standing costs, neither about chasing throughput estimates:

        * the model shares a card with another resident and a placement with
          no sharing exists at the same context, KV type and slot count;
        * a placement on strictly fewer cards exists at the same settings
          (every extra card in a layer split is a synchronisation hop).

        The candidate plan must evict nothing (its own footprint is credited
        back, D30), the model must have been idle for REBALANCE_MIN_IDLE_S,
        and a persisted ``device_override`` -- the user said "run it here" --
        is never second-guessed. Neither is a lease owner (D43): it sits on
        exactly its lease's cards by construction, so there is nothing to
        re-ask.
        """
        now = time.time()
        loaded = self.supervisor.list()
        layout = self._layout_fingerprint(loaded)
        for instance in loaded:
            if instance.state != "ready" or instance.active_requests > 0:
                continue
            plan = instance.plan
            if plan is None or not plan.devices:
                continue
            last = instance.last_activity_at or instance.started_at or now
            if now - last < self.REBALANCE_MIN_IDLE_S:
                continue
            if now - self._rebalance_last.get(instance.model_id, 0.0) < self.REBALANCE_COOLDOWN_S:
                continue
            record = self.registry.get(instance.model_id)
            if record is None or record.settings.device_override is not None:
                continue
            if self._arch_skip(record, what="rebalancer"):
                # D66: a move is a reload on the build a launch uses now; if
                # that build cannot load it, the resident stays where it is.
                continue
            if plan.allowed_devices is not None:
                # The load was bounded by a one-shot ``allowed_devices`` (D59).
                # The throwaway record copy that carried it is gone, so the
                # bound lives on the plan; previewing from the registry's own
                # record would offer the very card the caller asked the model
                # to stay off -- the `rebalanced model devices=[3, 2]` line
                # D59's own problem statement quotes.
                record = record.model_copy(
                    update={
                        "settings": record.settings.model_copy(
                            update={"allowed_devices": list(plan.allowed_devices)}
                        )
                    }
                )
            if self.broker_gate is not None and self.broker_gate.keeps(instance.model_id, 0):
                continue  # its tenant did not agree to have it moved (D112)
            if self.leases.for_model(instance.model_id) is not None:
                # A lease owner's placement is forced onto the lease's cards on
                # a COPY of the record at load time (_apply_lease_profile), so
                # the persisted-override gate above cannot see it. Previewing
                # the raw record offers "[0] alone suffices" for a model leased
                # onto [2, 3], and the reload's one-shot devices would then
                # outrank the lease in _apply_lease_profile: the owner moved
                # off the cards that were reserved for it. Never a candidate.
                continue
            neighbours: set[int] = set()
            for other in loaded:
                if other.model_id != instance.model_id and other.plan is not None:
                    neighbours.update(other.plan.devices)
            overlap = set(plan.devices) & neighbours
            if not overlap and len(plan.devices) <= 1:
                continue  # alone on one card: no move could improve it, no planner call
            seen = self._rebalance_seen.get(instance.model_id)
            if seen is not None and seen[0] == layout and now - seen[1] < self.REBALANCE_RECHECK_S:
                continue  # the same world as last time; the answer has not changed
            self._rebalance_seen[instance.model_id] = (layout, now)
            candidate = self.planner.plan_load(
                record,
                **reload_settings(plan),
                loaded=loaded,
                draft=self._draft_for(record),
                adapters=[a for a, _ in self._adapters_for(record)],
                reload_of=instance.model_id,
                allow_evict=False,
                evict_busy=False,
                source="rebalance-preview",
            )
            if not isinstance(candidate, LoadPlan):
                continue
            if set(candidate.evict_model_ids) - {instance.model_id}:
                continue  # defensive: a no-evict preview must not name victims
            new_devices = set(candidate.devices)
            new_overlap = new_devices & neighbours
            if overlap and not new_overlap:
                return (
                    instance.model_id,
                    candidate,
                    f"shares GPU{sorted(overlap)} with another resident; "
                    f"{sorted(new_devices)} is free of it",
                )
            if not (new_overlap - overlap) and len(candidate.devices) < len(plan.devices):
                return (
                    instance.model_id,
                    candidate,
                    f"spread over {len(plan.devices)} cards; "
                    f"{len(candidate.devices)} suffice at the same settings",
                )
        return None

    def _layout_fingerprint(self, loaded: Sequence[InstanceInfo]) -> tuple[Any, ...]:
        """What the rebalance answer depends on: who sits where, and what is leased."""
        residents = tuple(
            sorted((i.model_id, tuple(i.plan.devices)) for i in loaded if i.plan is not None)
        )
        leases = tuple(sorted((lease.id, tuple(lease.devices)) for lease in self.leases.all()))
        return (residents, leases)

    async def _rebalance(self, model_id: str, plan: LoadPlan, reason: str) -> None:
        """Force-reload one model onto the previewed placement (D30/D36 rules).

        ``force=True`` for the reload half only; ``evict_busy=False`` keeps the
        no-interrupt rule, and the gate re-checks it after the wait, so a
        resident that picked up a request meanwhile is refused, not stopped.
        ``allow_evict=False`` carries the preview's no-evict rule into the
        real plan, and ``require_resident`` keeps the move a move: a refusal
        -- the world changed between preview and gate -- leaves the resident
        child serving exactly as a refused forced reload always has, and a
        resident that vanished meanwhile is not reloaded cold.

        A refusal is not the only failure. D30 plans before it unloads, so
        a plan that no longer fits leaves the resident serving -- but a
        launch that dies AFTER the stop leaves nothing serving, and until
        D70 this path then logged "the model keeps its placement" over a
        model that was down. That case now relaunches the previous plan on
        the previous devices (:meth:`_restore_after_failed_rebalance`), and
        says so truthfully when even that fails.
        """
        if self.leases.for_model(model_id) is not None:
            # Granted between the preview and now: the cards are its alone.
            log.info(
                "rebalance skipped: the model was leased cards after the preview", model_id=model_id
            )
            return
        # What the model was before the move: the plan to fall back to if the
        # relaunch dies after the resident has already been stopped.
        before = self.supervisor.get(model_id)
        try:
            instance = await self.load(
                model_id,
                **reload_settings(plan),
                devices=plan.devices,
                force=True,
                evict_busy=False,
                allow_evict=False,
                require_resident=True,
                source="rebalance",
                hold_traffic=False,
                # The server reproducing a shape it already launched, not a
                # user stating a count: this is the resident's own
                # ``plan.parallel`` going back up on different cards, so a cap
                # lowered under it must not turn a move into an outage -- the
                # same tolerance the legacy settings-row hole grants (D48).
                enforce_parallel_cap=False,
            )
            log.info(
                "rebalanced model",
                model_id=model_id,
                devices=list(instance.plan.devices) if instance.plan else list(plan.devices),
                reason=reason,
            )
        except asyncio.CancelledError:
            raise
        except ModelBusyError as exc:
            # A move that never happened should not burn the 30-minute
            # cooldown: the next quiet look may find the model idle again.
            self._rebalance_last.pop(model_id, None)
            log.info(
                "rebalance deferred; the model became busy while the move waited",
                model_id=model_id,
                error=str(exc),
            )
        except ModelNotResidentError as exc:
            log.info(
                "rebalance skipped; the model is no longer resident",
                model_id=model_id,
                error=str(exc),
            )
        except Exception as exc:  # noqa: BLE001 - a failed move must not end the sweep
            if self.supervisor.get(model_id) is not None:
                # Refused before the resident was stopped (the plan no longer
                # fits, the world moved): it is still serving, so this is true.
                log.warning(
                    "rebalance failed; the model keeps its placement",
                    model_id=model_id,
                    error=f"{type(exc).__name__}: {exc}",
                )
                return
            if isinstance(exc, ModelLoadError) and exc.details.get("cancelled"):
                log.info("rebalance ended: the model was unloaded during it", model_id=model_id)
                return
            await self._restore_after_failed_rebalance(model_id, before, reason, exc)

    async def _restore_after_failed_rebalance(
        self, model_id: str, before: InstanceInfo | None, reason: str, exc: BaseException
    ) -> None:
        """Bring a model back after a rebalance launch died (D70, item 10).

        D30 plans before it unloads, which covers a refusal but not a launch
        that crashes: on 2026-09-15 12:24 the D42 move of a 27B to [3, 2]
        stopped the resident, the relaunch died at startup (0xC0000409), the
        no-evict rule rightly declined to retry by evicting a bystander, and
        the log said "the model keeps its placement" while the model was
        down until its next JIT request. The safe completion is to relaunch
        the PREVIOUS plan on the PREVIOUS devices with no eviction licence:
        the only thing the move changed was the cards, and the old cards
        were vacated by this very model moments ago. If that fails too the
        model is down, and the log and the eviction book (``reason:
        rebalance-failed``) say so instead of the opposite; the next JIT
        request or the pin reconciler brings it back, as before.
        """
        error = f"{type(exc).__name__}: {exc}"
        previous = before.plan if before is not None else None
        if previous is None or not previous.devices:
            log.error(
                "rebalance failed and the model is DOWN; no previous placement to relaunch",
                model_id=model_id,
                error=error,
            )
            self._record_eviction(model_id, reason="rebalance-failed", evicted_by="rebalance")
            return
        devices = list(previous.devices)
        log.warning(
            "rebalance launch failed; relaunching the previous placement",
            model_id=model_id,
            devices=devices,
            reason=reason,
            error=error,
        )
        try:
            instance = await self.load(
                model_id,
                **reload_settings(previous),
                devices=devices,
                evict_busy=False,
                allow_evict=False,
                source="rebalance-restore",
                priority=before.priority if before is not None else None,
                hold_traffic=False,
                enforce_parallel_cap=False,
            )
        except asyncio.CancelledError:
            raise
        except Exception as restore_exc:  # noqa: BLE001 - only the truth is left to report
            log.error(
                "rebalance failed and the relaunch of the previous placement failed too; "
                "the model is DOWN until its next load",
                model_id=model_id,
                devices=devices,
                error=f"{type(restore_exc).__name__}: {restore_exc}",
            )
            self._record_eviction(model_id, reason="rebalance-failed", evicted_by="rebalance")
            return
        log.info(
            "rebalance rolled back; the model is back on its previous placement",
            model_id=model_id,
            devices=list(instance.plan.devices) if instance.plan else devices,
            error=error,
        )

    def _model_was_removed(self, model_id: str) -> bool:
        """True only when the registry has scanned and no longer knows ``model_id``.

        Never true before the first scan has completed (a cold registry knows
        nothing), and never true for a stale record (unreachable is not
        removed).
        """
        try:
            if getattr(self.registry, "last_scan_at", None) is None:
                return False
            return self.registry.get(model_id) is None
        except Exception:  # noqa: BLE001 - a registry hiccup is not a removal
            return False

    # -- measured throughput ----------------------------------------------

    #: Minimum span between two recorded throughput observations for one
    #: model. The TTL sweeper runs every ~15s, which is far too often: a busy
    #: model would write thousands of rows a day, and a 15-second window on an
    #: agent workload measures whatever one request happened to be doing. Two
    #: minutes is long enough to average over several requests and short enough
    #: that a model unloaded after ten minutes still contributes data.
    THROUGHPUT_RECORD_MIN_S = 120.0

    #: Rows kept per model. Calibration reads a median over a recent window, so
    #: older rows cost storage and buy nothing.
    THROUGHPUT_KEEP_PER_MODEL = 200

    async def _sample_throughput(self) -> None:
        """Scrape ``/metrics`` from every ready child; record real tokens/sec.

        Runs on the existing TTL sweeper rather than on the request-completion
        path. Hooking completion was the first choice and was rejected: the
        gateway streams responses, so "complete" is several places (normal
        return, client disconnect, upstream error), and every one of them would
        pay an HTTP round-trip to the child *inside* the request path to read
        counters that only mean something averaged over a window anyway. On the
        timer, the same numbers cost one localhost GET per loaded model per
        sweep and cannot slow a single request down.

        Nothing here may raise: it is a background timer, and a metrics
        endpoint that has changed shape, a child mid-restart or a locked
        database must all degrade to "no observation this round".
        """
        now = time.time()
        for instance in self.supervisor.list():
            if instance.state != "ready":
                self._throughput_baseline.pop(instance.model_id, None)
                self._throughput_gauges.pop(instance.model_id, None)
                continue
            try:
                await self._sample_one(instance, now)
            except Exception as exc:  # noqa: BLE001 - telemetry, never a failure
                log.debug("throughput sample failed", model_id=instance.model_id, error=str(exc))

    async def _sample_one(self, instance: InstanceInfo, now: float) -> None:
        """One model's window: measure, predict at the same reference, record both.

        The prediction stored beside the measurement is deliberately taken at
        :data:`throughput.REFERENCE_FILL_TOKENS` -- **the same fill the
        catalog's ``est_gen_tps`` column is quoted at** -- rather than at this
        child's actual KV occupancy, which we cannot see from ``/metrics``
        anyway. That makes the learned factor exactly "what real traffic does
        divided by what we would have promised", so applying it to the catalog
        column corrects the number a user is actually shown. Predicting at some
        other fill and correcting a differently-quoted column with the result
        would leave a systematic offset that no amount of data removes.

        The row is stamped with :data:`throughput.ESTIMATOR_VERSION`, because a
        calibration factor is a correction to one specific formula: carrying
        ratios across a formula change teaches the estimator the difference
        between two dead arithmetics (D22). An unstamped row is never used for
        calibration -- so this stamp is not optional decoration, it is what
        keeps calibration alive across this and every future estimator change.
        """
        from studioforge.core import throughput
        from studioforge.core.planner import kv_read_bytes_per_slot

        model_id = instance.model_id
        text = await self.supervisor.metrics(model_id)
        counters = throughput.parse_metrics(text)
        if not counters:
            log.debug("no metrics from child", model_id=model_id)
            return

        self._throughput_gauges[model_id] = {
            "sampled_at": now,
            # Which child these numbers belong to, so a relaunch faster than
            # one sweep cannot serve the dead child's lifetime totals as the
            # new one's (`throughput.prompt_cache_block` compares it).
            "started_at": instance.started_at,
            **{name: counters[name] for name in throughput.GAUGE_METRICS if name in counters},
            # Raw lifetime totals, kept so /api/status can render a
            # prompt-cache hit ratio without a second scrape (D54). They
            # reset with the child; a consumer diffing two snapshots must
            # treat a drop as a restart, not as negative work.
            **{name: counters[name] for name in throughput.CACHE_COUNTERS if name in counters},
        }

        baseline = self._throughput_baseline.get(model_id)
        if baseline is None:
            self._throughput_baseline[model_id] = (now, counters)
            return
        elapsed = now - baseline[0]
        if elapsed < self.THROUGHPUT_RECORD_MIN_S:
            return

        sample = throughput.sample_between(baseline[1], counters, elapsed_s=elapsed)
        # Either way the window is spent: keep measuring forward from here so a
        # long idle stretch cannot dilute the next average.
        self._throughput_baseline[model_id] = (now, counters)
        if sample is None:
            return

        plan = instance.plan
        record = self.registry.get(model_id)
        if plan is None or record is None or record.meta is None:
            return

        gpus = {g.index: g for g in self.planner.probe.list_gpus()}
        predicted = throughput.estimate(
            record.meta,
            plan.estimate.weights_bytes,
            plan.per_gpu_bytes or {},
            kv_read_bytes_per_slot=kv_read_bytes_per_slot(
                record.meta,
                kv_k=plan.kv_cache_type,
                kv_v=plan.kv_cache_type_v,
                ctx_fill=min(int(plan.ctx_size), throughput.REFERENCE_FILL_TOKENS),
            ),
            parallel=plan.parallel,
            gpus=gpus,
        )
        self.db.record_throughput_observation(
            model_id=model_id,
            ts=now,
            devices=",".join(str(d) for d in sorted(plan.devices)),
            gpu_class=throughput.gpu_class([gpus[d] for d in plan.devices if d in gpus]),
            ctx_size=plan.ctx_size,
            parallel=plan.parallel,
            kv_cache_type=plan.kv_cache_type,
            prompt_tps=sample["prompt_tps"],
            gen_tps=sample["gen_tps"],
            est_prompt_tps=predicted["prompt_tps"],
            est_gen_tps=predicted["gen_tps"],
            estimator_version=throughput.ESTIMATOR_VERSION,
            n_busy_slots=sample["n_busy_slots"],
            requests_deferred=sample["requests_deferred"],
            sample_s=sample["sample_s"],
        )
        log.debug(
            "throughput observed",
            model_id=model_id,
            gen_tps=sample["gen_tps"],
            est_gen_tps=predicted["gen_tps"],
            window_s=sample["sample_s"],
        )
        with contextlib.suppress(Exception):
            self.db.prune_throughput_observations(keep_per_model=self.THROUGHPUT_KEEP_PER_MODEL)

    def metrics_snapshot(self) -> dict[str, dict[str, Any]]:
        """Newest ``/metrics`` gauges per loaded model, for ``/api/status``.

        Beside the gauges sit the two prompt-token counters
        (:data:`throughput.CACHE_COUNTERS`), cumulative since the child
        started; ``throughput.prompt_cache_block`` turns them into the
        ``prompt_cache`` row, and is ``None`` when the engine has no cached
        counter rather than a block of zeros.

        Read from the collector's cache rather than scraped on demand: status
        is polled continuously by the GUI, and adding a fan-out of HTTP calls
        to every child on every poll would make the dashboard the heaviest
        client on the box. A gauge up to one sweep old is the right trade.
        """
        return dict(self._throughput_gauges)

    async def _autoload_pinned(self) -> None:
        """Warm pinned models, and optionally the configured default.

        Preloading the default turns the very first client request from a
        multi-minute cold load into a normal one -- the difference between
        "the server is broken" and "the server is fast" on first contact.
        """
        wanted: list[str] = []
        if self.config.models.auto_load_pinned:
            wanted.extend(r.id for r in self.registry.all() if r.settings.pinned)
        default = self.config.models.default_model
        if self.config.models.preload_default_model and default:
            record = self.registry.resolve(default)
            if record is None:
                log.warning("default model not found, cannot preload", default_model=default)
            elif record.id not in wanted:
                wanted.append(record.id)

        for model_id in wanted:
            record = self.registry.resolve(model_id)
            if record is not None and self.serving_record(record).id in self._pin_suppressed:
                continue  # everything was unloaded while the ones before it loaded
            if record is not None and self._arch_skip(self.serving_record(record), what="autoload"):
                continue  # D66: logged once; the reconciler keeps skipping it quietly
            try:
                await self.load(model_id, source="autoload", hold_traffic=False)
                log.info("preloaded model", model_id=model_id)
            except Exception as exc:
                # Seed the reconciler's backoff (D41): the very next sweep
                # re-attempting a load that failed seconds ago would only
                # repeat the refusal.
                self._pin_retry[model_id] = (
                    time.time() + self.PIN_RETRY_BASE_S,
                    self.PIN_RETRY_BASE_S,
                )
                log.warning("failed to preload model", model_id=model_id, error=str(exc))

    # -- helpers ----------------------------------------------------------

    def _draft_for(self, record: ModelRecord) -> ModelRecord | None:
        draft_id = record.settings.draft_model_id
        if not draft_id:
            if record.settings.mtp_draft_file is not None:
                return self._mtp_draft_record(record, record.settings.mtp_draft_file)
            return None
        draft = self.registry.resolve(draft_id)
        if draft is None:
            log.warning(
                "draft model not found, loading without speculative decoding",
                model_id=record.id,
                draft_model_id=draft_id,
            )
        return draft

    def _mtp_draft_record(self, record: ModelRecord, path: Path) -> ModelRecord | None:
        """The ``mtp_draft_file`` head as a draft record nobody else can see (D74).

        Built from the file's own header rather than the registry, which keeps
        draft-head files out of the library on purpose. Memoised on (path,
        size, mtime) so the planner's per-rung estimates do not re-parse it. A
        head that went missing or stopped being one after it was saved loads
        the model without it, as a missing ``draft_model_id`` does.
        """
        try:
            st = path.stat()
            key = (str(path), st.st_size, st.st_mtime_ns)
            cached = self._mtp_draft_cache.get(key)
            if cached is not None:
                return cached
            meta = gguf.read_meta(path)
        except Exception as exc:  # noqa: BLE001 - a broken head must not break the load
            log.warning(
                "MTP draft head unreadable, loading without it",
                model_id=record.id,
                mtp_draft_file=str(path),
                error=str(exc),
            )
            return None
        if not gguf.is_mtp_draft(meta):
            log.warning(
                "mtp_draft_file is not an MTP-only head, loading without it",
                model_id=record.id,
                mtp_draft_file=str(path),
            )
            return None
        draft = ModelRecord(
            id=f"mtp-draft:{path.name}",
            name=path.stem,
            path=path,
            size_bytes=int(st.st_size),
            architecture=meta.architecture,
            meta=meta,
        )
        self._mtp_draft_cache[key] = draft
        return draft

    def _adapters_for(self, record: ModelRecord) -> list[tuple[AdapterRecord, float]]:
        out: list[tuple[AdapterRecord, float]] = []
        for attachment in record.settings.adapters:
            adapter = self.registry.get_adapter(attachment.adapter_id)
            if adapter is None:
                log.warning(
                    "attached adapter missing from registry, skipping",
                    model_id=record.id,
                    adapter_id=attachment.adapter_id,
                )
                continue
            out.append((adapter, attachment.scale))
        return out

    # -- status -----------------------------------------------------------

    def status(self, *, engine: Any = None, active_downloads: int = 0) -> ServerStatus:
        from studioforge.core.gpu import system_ram

        total_ram, used_ram = system_ram()
        loaded = self.supervisor.list()
        return ServerStatus(
            version=self.version,
            uptime_s=time.time() - self._started_at,
            gpus=self.planner.probe.list_gpus(),
            system_ram_total_bytes=total_ram,
            system_ram_used_bytes=used_ram,
            loaded=loaded,
            model_count=len(self.registry.all()),
            # Who holds VRAM, ours and foreign. Free-VRAM numbers alone cannot
            # explain a load that started failing because something else on the
            # box (ComfyUI, a training run) took the memory.
            vram_processes=vram_processes(
                self.planner.probe, own_pids=[i.pid for i in loaded if i.pid is not None]
            ),
            engine=engine,
            queue_depth=sum(self._load_waiters.values()),
            active_downloads=active_downloads,
            draining=self._draining,
            leases=self.leases.all(),
        )

    def parallel_observations(self, model_id: str, *, limit: int = 64) -> list[dict[str, Any]]:
        """Measured slot sweeps for one model, or ``[]``.

        Wrapped rather than called inline because four callers want it (the
        catalog, the placements, ``load_recommended`` and the observations
        route) and none of them should fail when the table is missing (an older
        data directory, a manager built with ``db=None`` in a test): a missing
        measurement means ``recommended_parallel`` falls back to the estimate
        and says so, which is a worse answer, not a broken surface.
        """
        if self.db is None:
            return []
        try:
            return list(self.db.parallel_observations(model_id, limit=limit))
        except Exception as exc:  # noqa: BLE001 - measurements are a bonus
            log.debug("parallel observations unavailable", model_id=model_id, error=str(exc))
            return []

    def placement_profiles(self, name: str) -> dict[str, Any]:
        """Optimal settings for this model on every hardware mode of this box.

        Answers "which GPUs should I give this model, and what do I get" in one
        call. Each mode is judged **with its own cards idle** -- the user's
        "assume you can fill them both" -- and what stands in the way right now
        travels beside it as ``fits_now`` / ``would_evict``.

        Three things this used to get wrong, all fixed by delegating to
        :func:`studioforge.core.placements.placement_report` (D36):

        * the modes were the literals ``(0, 1)``, ``(2, 3)`` and "all", so a box
          with other hardware was described wrongly and the single-best-card
          mode the user asks about did not exist;
        * each mode was planned against **live** free VRAM, which answers a
          different question from the one the endpoint's own name asks;
        * it asked the planner for the largest context that fits, a *second*
          recommendation rule, so this endpoint and ``/api/catalog`` could
          recommend different loads for the same model on the same hardware.
          Both now call :func:`studioforge.core.catalog.choose_row`.

        The pre-D36 keys (``mode``, ``gpus``, ``fits``, ``ctx_size``,
        ``load_args``) are kept inside each entry so an existing caller is not
        broken by the richer shape; ``fits`` now means "fits on this mode with
        its cards idle", which is what the mode was always meant to describe.
        """
        from studioforge.core import catalog as catalog_mod
        from studioforge.core import placements as placements_mod

        record = self.registry.resolve(name)
        if record is None:
            raise ModelNotFoundError(name, known=self.registry.known_ids())

        # Planning is not loading (D16/D20), and /profiles is pure planning: at
        # INFO one call would log a line per model per mode per rung, which is
        # exactly the flood the 2026-08-19 log review found when an external
        # client fetched profiles for the whole library.
        # Both read the main planner's D51 history (D88): a mode's verdict here
        # is the one load-recommended and the real load would reach.
        planner = self._walk_planner(self.planner.probe)
        instance = self.supervisor.get(record.id)
        loaded = [i for i in self.supervisor.list() if i.model_id != record.id]
        live = planner
        if instance is not None:
            footprint = Planner.instance_footprint(instance)
            if footprint:
                live = self._walk_planner(catalog_mod.CreditedProbe(self.planner.probe, footprint))

        entries = placements_mod.placement_report(
            record,
            planner=planner,
            live_planner=live,
            loaded=loaded,
            floor=catalog_mod.recommendation_floor(self.config, record),
            preference=str(getattr(self.config.planner, "preference", "quality")),
            parallel_observations=self.parallel_observations(record.id),
        )
        for entry in entries:
            optimal = entry.get("optimal")
            entry["gpus"] = list(entry["devices"])
            entry["fits"] = optimal is not None
            if optimal is not None:
                entry["ctx_size"] = optimal["ctx_per_slot"]
                entry["load_args"] = optimal["load_args"]

        usable = [e for e in entries if e.get("optimal")]
        best = max(usable, key=lambda e: int(e["optimal"]["ctx_per_slot"]), default=None)
        cheapest = next((e for e in usable if "cheapest" in e.get("ranking", [])), None)
        return {
            "model_id": record.id,
            "n_ctx_train": record.meta.n_ctx_train if record.meta else None,
            "size_gib": round(record.size_bytes / (1024**3), 2),
            "floor": catalog_mod.recommendation_floor(self.config, record),
            "modes": entries,
            # The pre-D36 name for the same list.
            "profiles": entries,
            "best_mode": usable[0]["mode"] if usable else None,
            "cheapest_mode": cheapest["mode"] if cheapest else None,
            "max_ctx": int(best["optimal"]["ctx_per_slot"]) if best else None,
            "recommended_mode": usable[0]["mode"] if usable else None,
            "quality_notes": catalog_mod.quality_notes(record),
        }

    # -- catalog ----------------------------------------------------------

    def catalog(
        self,
        *,
        model: str | None = None,
        compact: bool = False,
        refresh: bool = False,
    ) -> dict[str, Any]:
        """The model catalog, cached for a few seconds.

        The full table is built once and the ``model``/``compact`` views are
        *derived* from it rather than rebuilt. Building costs a planner walk
        per model per context tier; filtering costs a list comprehension. An
        agent that calls ``list_models`` and then ``model_options`` for three
        candidates should pay for one build, not four.

        The cache is deliberately short (:data:`catalog.CACHE_TTL_S`): ``fits``
        is a claim about free VRAM at this instant, and a stale yes sends an
        agent into a load that will be refused.
        """
        from studioforge.core.catalog import CACHE_TTL_S, build_catalog, compact_entry

        now = time.time()
        cached = self._catalog_cache
        if refresh or cached is None or now - cached[0] > CACHE_TTL_S:
            # One lookup per build for the whole table (D66): every row names
            # whether the build that would serve it can load its architecture.
            arch_memo: dict[Any, Any] = {}
            full = build_catalog(
                registry=self.registry,
                planner=self.planner,
                supervisor=self.supervisor,
                db=self.db,
                load_support=lambda record: self.load_support_fields(record, memo=arch_memo),
            )
            self._catalog_cache = (now, full)
        else:
            full = cached[1]

        entries = full["models"]
        if model:
            record = self.registry.resolve(model)
            if record is None:
                raise ModelNotFoundError(model, known=self.registry.known_ids())
            entries = [e for e in entries if e["id"] == record.id]
        if compact:
            entries = [compact_entry(e) for e in entries]
        return {**full, "models": entries, "count": len(entries), "compact": compact}

    def plan_preview(
        self,
        name: str,
        *,
        ctx_size: int | None = None,
        kv_cache_type: Any = None,
        kv_cache_type_v: Any = None,
        parallel: int | None = None,
        devices: Sequence[int] | None = None,
        allowed_devices: Sequence[int] | None = None,
        priority: int | None = None,
    ) -> dict[str, Any]:
        """Fit verdict without loading anything -- the dry-run planner.

        Powers the GUI's live check, ``GET /api/models/{id}/plan`` and the
        MCP ``plan_load`` tool: "what would happen if I loaded X at Y" answered
        by the same planner, through the same record copies a real load makes
        (a one-shot ``devices`` places, a one-shot ``allowed_devices`` bounds,
        D36/D59) and at the tier the real load would run at, without touching
        VRAM. Arguments are validated exactly as the load route validates them,
        so a preview refuses what a load would refuse with the same 400.

        Units (D64, CR-5): ``estimate_mb`` is the estimate breakdown in **MiB**
        (1024 * 1024 bytes, floats) under the terms' own ``*_bytes`` key names
        plus ``total`` -- kept exactly as it was, because clients read it.
        ``estimate_bytes`` is the same breakdown in bytes, the unit of
        ``per_gpu_bytes``, ``shortfall_bytes`` and ``LoadPlan.estimate``.
        """
        validate_load_args(
            ctx_size=ctx_size,
            parallel=parallel,
            kv_cache_type=kv_cache_type,
            kv_cache_type_v=kv_cache_type_v,
            devices=devices,
            allowed_devices=allowed_devices,
            known_devices=self._known_devices(),
        )
        record = self.registry.resolve(name)
        if record is None:
            raise ModelNotFoundError(name, known=self.registry.known_ids())
        if devices is not None:
            record = record.model_copy(
                update={
                    "settings": record.settings.model_copy(
                        update={"device_override": [int(d) for d in devices]}
                    )
                }
            )
        narrowed = self._effective_allowed_devices(record, allowed_devices)
        if narrowed is not None:
            record = record.model_copy(
                update={
                    "settings": record.settings.model_copy(
                        update={"allowed_devices": sorted(narrowed)}
                    )
                }
            )
        # The preview must answer for the load the Load button would run, and
        # that load runs at the model's remembered tier (D46) -- a tier-blind
        # preview says "does not fit" for a chat model whose real load would
        # displace background residents and land fine. Read off the SERVING
        # record, because that is where every load route reads it: a
        # preset-only persona has no instance and no memo of its own, so
        # asking under its own id answered background for a preview of a load
        # that would run at the base's tier. An explicit ``priority`` is
        # resolved the way the load route resolves it.
        serving_id = self.serving_record(record).id
        tier = (
            self._resolve_tier(serving_id, priority)
            if priority is not None
            else self.effective_priority_for(self.serving_record(record))
        )
        verdict = self.arch_verdict(record)
        if verdict.supported is False:
            # D66: "fits" would be a lie -- the arithmetic may well work out, and
            # the next request would still be refused before it planned. The
            # refusal a real load would meet, in the dry run's own shape.
            refusal = verdict.error()
            return {
                "fits": False,
                "model_id": record.id,
                "priority": tier,
                "allowed_devices": sorted(narrowed) if narrowed is not None else None,
                "dry_run": True,
                "reason": verdict.note(),
                "reason_code": refusal.code,
                "message": refusal.message,
                "status_code": refusal.status_code,
                "error": refusal.to_payload()["error"],
                "architecture": verdict.architecture,
                "engine_tag": verdict.engine_tag,
                "shortfall_bytes": None,
                "largest_term": None,
                "required_bytes": None,
                "available_bytes": None,
                "per_gpu_free": {},
                "max_ctx_that_fits": None,
                "max_parallel_that_fits": None,
                "suggestions": [],
                "notes": [],
                "vram_holders": [],
                "estimate_mb": {},
                "estimate_bytes": {},
            }
        result = self.planner.plan_load(
            record,
            ctx_size=ctx_size,
            kv_cache_type=kv_cache_type,
            kv_cache_type_v=kv_cache_type_v,
            parallel=parallel,
            loaded=self.supervisor.list(),
            draft=self._draft_for(record),
            adapters=[a for a, _ in self._adapters_for(record)],
            priority=tier,
        )
        common: dict[str, Any] = {
            "model_id": record.id,
            "priority": tier,
            "allowed_devices": sorted(narrowed) if narrowed is not None else None,
            "dry_run": True,
            # D94: weight bytes a load puts on GPUs vs keeps in host memory.
            **resident_weight_bytes(record),
        }
        if isinstance(result, LoadRejected):
            term = result.largest_term()
            largest_term = {"term": term[0], "bytes": term[1]} if term is not None else None
            return {
                "fits": False,
                **common,
                "reason": result.reason,
                "reason_code": result.reason_code,
                "shortfall_bytes": max(0, result.required_bytes - result.available_bytes),
                "largest_term": largest_term,
                "message": result.message(),
                "required_bytes": result.required_bytes,
                "available_bytes": result.available_bytes,
                "per_gpu_free": result.per_gpu_free,
                "max_ctx_that_fits": result.max_ctx_that_fits,
                "max_parallel_that_fits": result.max_parallel_that_fits,
                "suggestions": result.suggestions,
                # Notes matter as much on a refusal as on a plan: "you asked
                # for more context than this model was trained for" is often
                # the reason the fit preview says no.
                "notes": result.notes,
                "vram_holders": [h.model_dump() for h in result.vram_holders],
                # MiB (1024 * 1024 bytes), each key keeping the term's
                # ``*_bytes`` name; ``estimate_bytes`` is the same breakdown in
                # bytes (D64, CR-5). Both stay: clients read the first.
                "estimate_mb": result.estimate.breakdown_mb(),
                "estimate_bytes": _estimate_bytes_of(result.estimate),
                # How far it missed, in the numbers it was judged on (D88):
                # needs_bytes / usable_bytes / margin_bytes (negative).
                **self._preview_margin(result),
            }
        return {
            "fits": True,
            **common,
            "devices": result.devices,
            "tensor_split": result.tensor_split,
            "split_mode": result.split_mode,
            "ctx_size": result.ctx_size,
            "parallel": result.parallel,
            "kv_cache_type": result.kv_cache_type,
            "kv_cache_type_v": result.kv_cache_type_v,
            "flash_attn": result.flash_attn,
            "per_gpu_bytes": result.per_gpu_bytes,
            "evict_model_ids": result.evict_model_ids,
            "notes": result.notes,
            # MiB, despite the ``*_bytes`` keys inside; see the refusal branch.
            "estimate_mb": result.estimate.breakdown_mb(),
            "estimate_bytes": _estimate_bytes_of(result.estimate),
            "single_gpu": result.fits_single_gpu,
            "mixed_generation": any("mixed-generation split" in n for n in result.notes),
            "last_observation": self._last_vram_observation(serving_id),
            # What the load reserves against what the cards offered when the
            # fit was decided, and the gap (D88).
            **self._preview_margin(result),
        }

    def _preview_margin(self, result: Any) -> dict[str, Any]:
        """The D88 margin block of ``GET /api/models/{id}/plan`` (B.5).

        Read off the main planner, which made the plan: ``needs_bytes``,
        ``usable_bytes``, ``usable_bytes_per_gpu``, ``margin_bytes``,
        ``observed_applied``, ``headroom_fraction`` (plus the per-card margins
        on a fit). A planner stand-in without the methods yields nothing, so
        the body is exactly the pre-D88 one.
        """
        planner = self.planner
        if isinstance(result, LoadPlan):
            measure = getattr(planner, "fit_margin", None)
        else:
            measure = getattr(planner, "refusal_margin", None)
        if not callable(measure):
            return {}
        try:
            found = measure(result)
        except Exception:  # noqa: BLE001 - a report must never fail the preview
            return {}
        return dict(found) if isinstance(found, dict) else {}

    @staticmethod
    def load_route_for(
        *,
        context_length: int | None,
        devices: Sequence[int] | None = None,
        parallel: int | None = None,
        kv_cache_type: Any = None,
        kv_cache_type_v: Any = None,
        force: bool = False,
    ) -> str:
        """Which load a ``/models/load`` body is: ``"load"`` or ``"load_recommended"`` (D88).

        The one rule both the real ``POST /models/load`` and its
        ``?dryRun=true`` must apply (B.0, B.5), so the dry run is the same
        decision as the load. A body that places the model itself -- names
        ``devices``, ``parallel`` or a KV cache type, or asks to ``force`` a
        reload (an explicit-load licence the walk does not take) -- or names no
        ``context_length`` is an explicit load (``POST /api/models/{id}/load``
        and its dry run ``GET /api/models/{id}/plan``); a body that names only
        the window (plus ``min_slots``, ``max_slots``, ``kv_unified``,
        ``allowed_devices``, ``priority``) is the strict-context mode walk
        (``load-recommended`` and ``plan-recommended``).
        """
        explicit = (
            devices is not None
            or parallel is not None
            or kv_cache_type is not None
            or kv_cache_type_v is not None
            or bool(force)
        )
        if explicit or context_length is None:
            return "load"
        return "load_recommended"

    async def load_dry_run(
        self,
        name: str,
        *,
        context_length: int | None = None,
        devices: Sequence[int] | None = None,
        parallel: int | None = None,
        kv_cache_type: Any = None,
        kv_cache_type_v: Any = None,
        allowed_devices: Sequence[int] | None = None,
        priority: int | None = None,
        min_slots: int | None = None,
        max_slots: int | None = None,
        kv_unified: bool | None = None,
        prefer_modes: Sequence[str] | None = None,
        kv_min: str | None = None,
        force: bool = False,
        lease_id: str | None = None,
    ) -> dict[str, Any]:
        """``POST /models/load?dryRun=true``: the load's decision, nothing started (D88, B.5).

        The plumbing for the canonical dry run (k8s ``?dryRun`` semantics,
        B.0): routed by :meth:`load_route_for` exactly as the real load is, it
        returns :meth:`plan_recommended`'s body for a window-only request and
        :meth:`plan_preview`'s for an explicit one, each with ``dry_run: true``
        and the D88 margin fields; ``dry_run_of`` names which. Nothing is
        loaded, evicted, held or persisted, and a bad request is the same 400
        the load would answer. ``GET /api/models/{id}/plan`` and
        ``/plan-recommended`` keep working as the deprecated aliases (E.4).

        ``lease_id`` (D87, B.6) answers for the load bound to that lease, with
        the same 404/409/400 the load would raise: the walk offers the lease's
        cards alone (:meth:`plan_recommended`), and an explicit load is planned
        on the lease's cards (or the subset ``devices`` names) with the model
        provisionally named in the lease for the length of the synchronous
        preview -- nothing is bound. Whether the caller may use that lease is
        the route's check (D80).
        """
        route = self.load_route_for(
            context_length=context_length,
            devices=devices,
            parallel=parallel,
            kv_cache_type=kv_cache_type,
            kv_cache_type_v=kv_cache_type_v,
            force=force,
        )
        if route == "load_recommended":
            assert context_length is not None
            body = await self.plan_recommended(
                name,
                int(context_length),
                prefer_modes=prefer_modes,
                kv_min=kv_min,
                max_slots=max_slots,
                allowed_devices=allowed_devices,
                priority=priority,
                min_slots=min_slots,
                kv_unified=kv_unified,
                # Only when sent: a dry run without a lease forwards exactly what it did.
                **({"lease_id": lease_id} if lease_id is not None else {}),
            )
        elif lease_id is not None:
            # The explicit load's lease rules (load(lease_id=...)), read-only.
            bound, serving = self.lease_for_binding(lease_id, name)
            self._lease_bounds_check(bound, devices=devices, allowed_devices=allowed_devices)
            with self.leases.provisionally_named(bound.id, serving.id):
                body = self.plan_preview(
                    name,
                    ctx_size=context_length,
                    kv_cache_type=kv_cache_type,
                    kv_cache_type_v=kv_cache_type_v,
                    parallel=parallel,
                    devices=list(devices) if devices is not None else list(bound.devices),
                    allowed_devices=allowed_devices,
                    priority=priority,
                )
            body = {**body, "lease_id": bound.id, "lease_devices": sorted(bound.devices)}
        else:
            body = self.plan_preview(
                name,
                ctx_size=context_length,
                kv_cache_type=kv_cache_type,
                kv_cache_type_v=kv_cache_type_v,
                parallel=parallel,
                devices=devices,
                allowed_devices=allowed_devices,
                priority=priority,
            )
        return {**body, "dry_run": True, "dry_run_of": route}

    def _last_vram_observation(self, model_id: str) -> dict[str, Any] | None:
        """The planner's last predicted-vs-actual record, or ``None``.

        Tolerates a planner stand-in without the accessor (tests, the catalog's
        throwaway planners): the record is telemetry, never a decision input.
        """
        lookup = getattr(self.planner, "last_observation", None)
        if not callable(lookup):
            return None
        found = lookup(model_id)
        return found if isinstance(found, dict) else None

    #: What a caller is told to wait when the server is too busy to smoke-test.
    #: One agent turn, roughly; short enough that a poll is not a stall.
    TEST_RETRY_AFTER_S = 15.0

    def busy_snapshot(self) -> dict[str, Any]:
        """What this server is in the middle of, cheaply (D36).

        ``/health`` is polled constantly by the watchdog, so this reads only
        in-memory state: no NVML, no HTTP to a child, no planner. Three
        independent kinds of busy, because they have different remedies -- an
        in-flight request clears itself, a load in flight means the VRAM answer
        is about to change, and a test in flight means another caller has taken
        the one-at-a-time smoke-test slot.
        """
        loaded = self.supervisor.list()
        current = self._current_hold()
        hold = None if current is None else {"model_id": current[0], "priority": current[1]}
        return {
            "active_requests": sum(i.active_requests for i in loaded),
            "busy_models": [
                {"model_id": i.model_id, "active_requests": i.active_requests}
                for i in loaded
                if i.active_requests > 0
            ],
            "loading": sorted(self._loading | {i.model_id for i in loaded if i.state == "loading"}),
            "testing": self._testing,
            # The chat/agent load currently holding worse-tier traffic off
            # (D46), or None -- the reason behind any 503 a client just got.
            "priority_hold": hold,
        }

    def _busy_reason(self) -> str | None:
        """Why a smoke test must not start right now, or ``None``.

        No exemption for the model being tested. An earlier draft ignored its
        own instance on the theory that "its own idle instance is not a reason
        to refuse a test of itself" -- but an *idle* instance never appears here
        (it has no in-flight requests), so the exemption could only ever fire
        for a model that was **busy**, which is precisely the case that must be
        refused. Testing a model that is mid-conversation measures the queue.
        """
        busy = self.busy_snapshot()
        if busy["busy_models"]:
            names = ", ".join(
                f"{b['model_id']} ({b['active_requests']} in flight)" for b in busy["busy_models"]
            )
            return f"{names} is serving requests"
        if busy["loading"]:
            return f"a model load is in flight ({', '.join(busy['loading'])})"
        benchmarking = getattr(self.benchmarker, "benchmarking", None)
        if benchmarking:
            return f"a benchmark of {benchmarking} is running"
        return None

    async def test_model(
        self,
        name: str,
        prompt: str | None = None,
        *,
        keep_loaded: bool = False,
    ) -> dict[str, Any]:
        """Smoke-test one model on an otherwise idle server, and leave it as found.

        This is a **health check**, not a way to pre-warm a model, and D36 made
        it behave like one. Live evidence, 2026-08-19: an external client walked
        the library testing models, and each test was an ordinary load -- at the
        planner's full target context, on whatever cards were free, evicting
        whatever was in the way, concurrently with everything else. A tool whose
        job is to answer "does this model work" must not be able to rearrange a
        server that several agents are using.

        So:

        * **One at a time.** A second concurrent ``test_model`` is refused
          rather than queued: a queued smoke test is a smoke test whose answer
          arrives after the state it described has changed.
        * **Idle only.** Any instance serving a request, any load in flight, or
          a running benchmark refuses the call with ``retry_after_s``. It also
          takes the D29 load gate for the load itself, so it cannot race one.
        * **Small.** If the model is not already loaded it is loaded at
          ``min(models.default_ctx, n_ctx_train)`` with **one** slot: a canned
          one-sentence prompt needs no 262144-token window, and sizing one costs
          VRAM the rest of the box wanted.
        * **Left as found.** A model this call loaded is unloaded again, unless
          ``keep_loaded=True``. A model that was already resident is never
          touched.

        The result says what it did (``loaded_for_test``, ``unloaded_after``,
        ``ctx_size_used``) so a caller can tell a test of a warm model from a
        test that cost a cold load.
        """
        import httpx

        record = self.registry.resolve(name)
        if record is None:
            raise ModelNotFoundError(name, known=self.registry.known_ids())
        serving = self.serving_record(record)

        if self._testing is not None:
            raise ModelBusyError(
                f"a test of '{self._testing}' is already running; test_model is "
                f"one-at-a-time so its answer describes a server that is not moving",
                details={"testing": self._testing, "retry_after_s": self.TEST_RETRY_AFTER_S},
            )

        async with self._test_gate:
            resident = self.supervisor.get(serving.id)
            was_loaded = resident is not None and resident.state == "ready"
            reason = self._busy_reason()
            if reason is not None:
                raise ModelBusyError(
                    f"the server is busy ({reason}); a smoke test must run on an idle "
                    f"server or it measures the queue instead of the model",
                    details={
                        "busy": self.busy_snapshot(),
                        "retry_after_s": self.TEST_RETRY_AFTER_S,
                    },
                )
            self._testing = record.id
            try:
                return await self._run_test(
                    record,
                    serving,
                    prompt,
                    was_loaded=was_loaded,
                    keep_loaded=keep_loaded,
                    httpx=httpx,
                )
            finally:
                self._testing = None

    async def _run_test(
        self,
        record: ModelRecord,
        serving: ModelRecord,
        prompt: str | None,
        *,
        was_loaded: bool,
        keep_loaded: bool,
        httpx: Any,
    ) -> dict[str, Any]:
        ctx_used: int | None = None
        if not was_loaded:
            ctx_used = self.smoke_test_ctx(serving)
            await self.load(
                serving.id,
                ctx_size=ctx_used,
                parallel=1,
                source="mcp:test_model",
                hold_traffic=False,
            )
        put_back = not was_loaded and not keep_loaded
        instance = self.supervisor.get(serving.id)
        if instance is None or instance.state != "ready":
            raise ModelLoadError(f"model '{record.id}' is not serving")
        # A preset-only virtual model serves from its base's instance, so the
        # URL and request accounting key off instance.model_id, not record.id.
        serving_id = instance.model_id
        base = self.supervisor.base_url(serving_id)
        if base is None:
            raise ModelLoadError(f"model '{record.id}' is not serving")
        if was_loaded and instance.plan is not None:
            ctx_used = instance.plan.ctx_per_slot or instance.plan.ctx_size

        started = time.perf_counter()
        if record.kind == "embedding":
            payload: dict[str, Any] = {"input": prompt or "StudioForge test embedding."}
            url = f"{base}/v1/embeddings"
        else:
            payload = {
                "model": record.id,
                "messages": [
                    {"role": "user", "content": prompt or "Reply with one short sentence."}
                ],
                "max_tokens": 64,
                "stream": False,
            }
            url = f"{base}/v1/chat/completions"

        request_id = self.supervisor.mark_request_start(serving_id)
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
        except BaseException:
            self.supervisor.mark_request_end(serving_id, request_id=request_id)
            if put_back:
                await self._end_test_load(serving_id)
            raise
        self.supervisor.mark_request_end(serving_id, request_id=request_id)

        elapsed = time.perf_counter() - started
        # Leave the rig as found. Only ever unloads what this call loaded, and
        # only when the caller did not ask to keep it.
        unloaded = await self._end_test_load(serving_id) if put_back else False

        result: dict[str, Any] = {
            "model_id": record.id,
            "latency_s": round(elapsed, 3),
            "loaded_for_test": not was_loaded,
            "unloaded_after": unloaded,
            "ctx_size_used": ctx_used,
        }
        if record.kind == "embedding":
            vectors = data.get("data", [])
            dims = len(vectors[0]["embedding"]) if vectors else 0
            result["ok"] = dims > 0
            result["embedding_dims"] = dims
            return result

        usage = data.get("usage") or {}
        completion_tokens = int(usage.get("completion_tokens") or 0)
        text = ""
        choices = data.get("choices") or []
        if choices:
            text = (choices[0].get("message") or {}).get("content") or ""
        result.update(
            ok=bool(text),
            completion_tokens=completion_tokens,
            tokens_per_second=round(completion_tokens / elapsed, 2) if elapsed > 0 else None,
            text=text[:400],
        )
        result.update(draft_stats(data.get("timings")))
        return result

    async def _end_test_load(self, serving_id: str) -> bool:
        """Unload what a smoke test loaded, unless somebody is being answered by it."""
        instance = self.supervisor.get(serving_id)
        if instance is not None and instance.active_requests > 0:
            log.info(
                "the tested model stays loaded: it is serving a request",
                model_id=serving_id,
                active_requests=instance.active_requests,
            )
            return False
        # Housekeeping, not a choice to take the model down: a pinned
        # model found unloaded (reconcile backoff, a fresh pin) must stay
        # wanted by the reconciler after the test (D41).
        return await self.unload(serving_id, deliberate=False)

    def smoke_test_ctx(self, record: ModelRecord) -> int:
        """Context a smoke test loads at: the server floor, capped at the window.

        Deliberately not the planner's target: a canned one-sentence prompt
        proves the model generates at 4096 tokens exactly as well as at 262144,
        and the difference is tens of gigabytes of KV cache taken from whatever
        else the box is doing. An explicit per-model ``ctx_size`` still wins,
        because an explicit value always does.
        """
        pinned = record.settings.ctx_size
        if pinned:
            return int(pinned)
        floor = int(self.config.models.default_ctx)
        trained = int(getattr(record.meta, "n_ctx_train", 0) or 0) if record.meta else 0
        return min(floor, trained) if trained > 0 else floor

    async def introspect(self, model_id: str) -> dict[str, Any]:
        """Actual running settings as llama-server reports them, plus slot state."""
        record = self.registry.resolve(model_id)
        if record is not None:
            # A preset-only virtual model runs inside its base's instance.
            model_id = self.serving_record(record).id
        instance = self.supervisor.get(model_id)
        if instance is None:
            return {"loaded": False}
        props = await self.supervisor.props(model_id)
        slots = await self.supervisor.slots(model_id)
        actual: dict[str, Any] = {}
        if props:
            defaults = props.get("default_generation_settings") or {}
            actual = {
                "n_ctx": defaults.get("n_ctx"),
                "total_slots": props.get("total_slots"),
                "model_path": props.get("model_path"),
                "model_alias": props.get("model_alias"),
                "chat_format": (defaults.get("params") or {}).get("chat_format"),
                "lora": (defaults.get("params") or {}).get("lora"),
                "modalities": props.get("modalities"),
                "build_info": props.get("build_info"),
                # Whether speculative decoding is actually armed comes from
                # /slots, NOT /props: verified against b10425, where
                # default_generation_settings.params["speculative.types"] stays
                # "none" even with a draft model loaded and drafting (it
                # describes per-request defaults, not the server's config). The
                # per-slot "speculative" flag is the truthful signal.
                "speculative": _slots_speculative(slots),
            }
        return {
            "loaded": True,
            "instance": instance.model_dump(mode="json"),
            "requested": instance.plan.model_dump(mode="json") if instance.plan else None,
            "actual": actual,
            "activity": slot_activity(slots),
            # Predicted-vs-actual VRAM for the last measured load of this
            # model: the plan's total, what the child really holds, and the
            # error against the 5% bar (2026-09-09 review).
            "vram_prediction": self._last_vram_observation(model_id),
            "props": props,
            "slots": slots,
        }

    def evictable_ids(self) -> Sequence[str]:
        return [i.model_id for i in self.planner._evictable(self.supervisor.list())]


def _slots_speculative(slots: list[dict[str, Any]] | None) -> bool | None:
    """Whether speculative decoding is armed, per llama-server's own report.

    Read from ``/slots``, not ``/props``. Verified against b10425: with a draft
    model loaded and demonstrably drafting (completion ``timings`` showed
    ``draft_n: 64, draft_n_accepted: 64``), ``/props`` still reported
    ``speculative.types: "none"`` -- that field describes per-request sampling
    defaults, not the server's speculative configuration. The per-slot
    ``speculative`` boolean is the only truthful signal the engine exposes.
    """
    if not slots:
        return None
    return any(bool(slot.get("speculative")) for slot in slots)


def slot_activity(slots: list[dict[str, Any]] | None) -> dict[str, Any]:
    """LM Studio-style live activity, derived from llama-server's slot state.

    Gives the Dashboard the same detail LM Studio surfaces -- whether a slot is
    ingesting the prompt (with progress) or generating (with a running token
    count) -- rather than a bare busy/idle flag. Field names differ across
    llama.cpp releases, so every read is defensive: a renamed field degrades one
    number to ``None`` instead of breaking the whole panel.
    """
    if not slots:
        return {"slots": [], "busy": 0, "idle": 0, "state": "idle", "tokens_generated": 0}

    entries: list[dict[str, Any]] = []
    busy = 0
    total_generated = 0
    for slot in slots:
        processing = bool(slot.get("is_processing"))
        prompt_total = _as_int(slot.get("n_prompt_tokens"))
        prompt_done = _as_int(slot.get("n_prompt_tokens_processed"))
        cached = _as_int(slot.get("n_prompt_tokens_cache"))
        generated = _as_int(slot.get("n_decoded")) or _as_int(slot.get("n_tokens_predicted"))

        if not processing:
            state = "idle"
        elif prompt_total and prompt_done is not None and prompt_done < prompt_total:
            state = "processing_prompt"
        else:
            state = "generating"

        if processing:
            busy += 1
        total_generated += generated or 0

        entries.append(
            {
                "id": slot.get("id"),
                "state": state,
                "label": _activity_label(state, prompt_done, prompt_total, generated),
                "n_ctx": slot.get("n_ctx"),
                "prompt_tokens": prompt_total,
                "prompt_tokens_processed": prompt_done,
                "prompt_tokens_cached": cached,
                "tokens_generated": generated,
                "speculative": slot.get("speculative"),
                "task_id": slot.get("id_task"),
            }
        )

    overall = "idle"
    if any(e["state"] == "generating" for e in entries):
        overall = "generating"
    elif any(e["state"] == "processing_prompt" for e in entries):
        overall = "processing_prompt"

    return {
        "slots": entries,
        "busy": busy,
        "idle": len(entries) - busy,
        "state": overall,
        "label": next(
            (e["label"] for e in entries if e["state"] != "idle"),
            "Idle",
        ),
        "tokens_generated": total_generated,
    }


def _activity_label(
    state: str, prompt_done: int | None, prompt_total: int | None, generated: int | None
) -> str:
    if state == "processing_prompt":
        if prompt_total:
            pct = int(100 * (prompt_done or 0) / prompt_total)
            return f"Processing prompt {prompt_done or 0}/{prompt_total} ({pct}%)"
        return "Processing prompt"
    if state == "generating":
        if generated:
            return f"Generating - {generated} tokens"
        return "Generating"
    return "Idle"


def _as_int(value: Any) -> int | None:
    return value if isinstance(value, int) else None


def draft_stats(timings: Any) -> dict[str, Any]:
    """Speculative-decoding acceptance stats from a completion's ``timings``.

    ``draft_n`` / ``draft_n_accepted`` are the only place llama-server reports
    whether drafting actually happened for a request, and their ratio is the
    acceptance rate that decides whether a draft pairing is worth keeping -- a
    poorly matched draft can make generation *slower*, so surfacing this is what
    makes a bad pairing visible instead of mysterious.
    """
    if not isinstance(timings, dict):
        return {}
    drafted = timings.get("draft_n")
    accepted = timings.get("draft_n_accepted")
    if not isinstance(drafted, int) or drafted <= 0:
        return {"speculative_used": False}
    rate = None
    if isinstance(accepted, int):
        rate = round(accepted / drafted, 4)
    return {
        "speculative_used": True,
        "draft_tokens": drafted,
        "draft_tokens_accepted": accepted,
        "draft_acceptance_rate": rate,
        "engine_predicted_per_second": timings.get("predicted_per_second"),
        "engine_prompt_per_second": timings.get("prompt_per_second"),
    }
