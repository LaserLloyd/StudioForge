"""What this box can actually run.

Answers "what backend am I on, what kinds of model does it support, what does my
hardware allow, and is there a newer one?" -- a question that is otherwise only
answerable by reading llama.cpp release notes and doing VRAM arithmetic by hand.

The architecture and quantization lists are **extracted from llama.cpp's own
source at the pinned tag**, not hand-maintained. A hand-written list would be
wrong within a release or two: `b10425` alone knows 142 architectures, and new
ones land constantly. Extraction happens against a checkout when one is
available and otherwise falls back to a snapshot shipped with the package, and
the report always says which of the two it used -- a stale list presented as
authoritative would be worse than no list.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from studioforge.config import Config
from studioforge.logging import get_logger
from studioforge.types import GB, GpuInfo, ModelRecord

log = get_logger(__name__)

#: Quant families that run everywhere but are meaningfully faster on newer
#: hardware. Measured, not assumed -- see DECISIONS.md D9.
QUANT_HARDWARE_NOTES: dict[str, str] = {
    "NVFP4": (
        "runs on any supported GPU, but only Blackwell (sm_120+) has native FP4 "
        "tensor cores; measured ~6x faster prefill there vs ~3x for Q4_0"
    ),
    "MXFP4": "FP4 variant; same Blackwell acceleration caveat as NVFP4",
}

#: Feature -> the llama.cpp mechanism behind it, so the panel is explanatory
#: rather than a list of ticks.
FEATURE_NOTES: dict[str, str] = {
    "vision": "multimodal projector (mmproj) loaded alongside the model",
    "embeddings": "dedicated instance launched with --embedding",
    "reranking": "rerank endpoint, for models built for it",
    "tools": "function calling, when the model's chat template handles tools",
    "thinking": "reasoning models; thoughts stay inline in content by default",
    "lora": "GGUF LoRA adapters, with runtime scale changes where supported",
    "speculative": (
        "speculative decoding, chosen per model: the model's own MTP heads "
        "(--spec-type draft-mtp) when it has them, a draft model "
        "(draft-simple) when one is attached, n-gram drafting (ngram-mod) for "
        "thinking and MoE models. Distribution-preserving: speed, not a trade"
    ),
    "multi_part": "sharded GGUFs (-00001-of-0000N) treated as one model",
    "prompt_cache": (
        "prompt-cache reuse (--cache-reuse) plus a host-RAM cache (--cache-ram) "
        "for prefixes that left the slot -- the big agent-workload win"
    ),
    "tensor_split": (
        "opt-in tensor parallelism (--split-mode tensor): weights and KV shard "
        "across GPUs. Dense and hybrid models with an unquantized KV cache: about "
        "1.5x faster decode and about 25% slower prefill for 27-31B models on two "
        "5090s, slower for small and MoE models, so it is something to benchmark, "
        "not a default"
    ),
}

#: The newest ``DECISIONS.md`` entry this build includes (D64, CR-2).
#:
#: ``/api/version`` names the last *release*, and a server running a commit past
#: its tag reports the tag -- on 2026-09-12 a live server answered
#: ``1.26-09-04-3`` while serving D61-D63, and the only way a client could tell
#: was matching route text in ``openapi.json``. This list is what a client gates
#: on instead. **Bump it in the same commit that appends a decision**:
#: ``tests/unit/test_capabilities_implemented.py`` reads the headings of
#: ``DECISIONS.md`` and fails until the two agree.
LATEST_DECISION = 116
#: Numbers kept free for work on another branch; none of them is in this build.
RESERVED_DECISIONS = frozenset(range(105, 110))

#: Every decision number this build includes, ``"D1"`` .. ``"D<LATEST_DECISION>"``.
IMPLEMENTED_DECISIONS: tuple[str, ...] = tuple(
    f"D{n}" for n in range(1, LATEST_DECISION + 1) if n not in RESERVED_DECISIONS
)

#: Named, client-visible behaviours a client may feature-gate on, each with the
#: decision that introduced it (D64, CR-2). Additive only: an identifier is never
#: renamed or removed while the behaviour exists, so ``"x" in features`` stays a
#: stable test. Add one when a change gives clients something new to branch on.
SERVER_FEATURES: dict[str, str] = {
    "load_priority_tiers": "D46",
    "model_gate": "D52",
    "gpu_leased_code": "D53",
    "context_exceeded_code": "D53",
    "lease_vacate": "D56",
    "loaded_alias": "D58",
    "allowed_devices": "D59",
    "plan_dry_run": "D60",
    "mixed_generation_split": "D60",
    "lease_persistence": "D61",
    "request_ttl_cap": "D61",
    "engine_stable_channel": "D62",
    "load_recommended_lease_aware": "D64",
    "plan_recommended": "D64",
    "sse_error_frame": "D64",
    "capabilities_implemented": "D64",
    "estimate_bytes": "D64",
    "stream_lease_refusal_on_override": "D65",
    "request_attribution": "D70",
    "build_identity": "D70",
    "unsupported_architecture_refusal": "D66",
    "quant_mtp_detection": "D67",
    # load-recommended / plan-recommended take min_slots and kv_unified, and
    # /v1/models reports kv_unified. A server without this ignores the two
    # body fields and answers 200 with its usual slots -- gate on the name.
    "shared_kv_pool": "D72",
    "context_checkpoint_settings": "D72",
    "host_resident_tensors": "D73",
    "mtp_draft_file": "D74",
    "auto_unload_idle": "D75",
    # load-recommended / plan-recommended / MCP load_recommended walk the
    # model's saved device_override (alone) and saved allowed_devices; a
    # refusal's max_ctx_that_fits is a ladder window below the one asked for
    # that the planner accepts, corrections included.
    "load_recommended_saved_placement": "D76",
    "max_ctx_that_fits_walk": "D76",
    # The VRAM Tenant Protocol vt.1 (docs/TENANTS.md): the tenant registry
    # (/api/tenants, self-registration, health polling, the warm relay) and
    # the MCP read-only gpu_tenants / gpu_leases tools.
    "tenant_registry": "D77",
    "tenant_protocol_vt1": "D77",
    # POST /api/leases takes devices "auto" (or none) with min_free_gib,
    # prefer, avoid; a refusal carries details.considered.
    "lease_auto_placement": "D78",
    # `studioforge users add|delete`, the <data>/RESET_LOGIN lockout sentinel read
    # once at `serve` start, `config check`, and a Config.save() that refuses a
    # file `serve` could not load. Local operator tooling; no route changed.
    "login_reset_sentinel": "D81",
    "config_save_validated": "D81",
    # Harmony (gpt-oss) models launch with --reasoning-format deepseek unless the
    # model's own setting says otherwise, and harmony markup in assistant history
    # is cut back to the answer before it reaches the engine.
    "harmony_reasoning_default": "D82",
    "harmony_history_repair": "D82",
    # An array tool parameter with no `items` is sent on with `items: {}`.
    "tool_array_items_guard": "D82",
    # MCP get_model_template / set_model_template (admin).
    "model_template_tools": "D82",
    # MCP check_updates (read) / update_engine (admin, confirm): an agent can ask
    # for a newer official prebuilt llama.cpp build to be installed, tested, and
    # (with activate) used for new loads.
    "engine_update_tools": "D82",
    # gpt-oss is planned as iSWA (every other layer windowed), as the engine runs it.
    "gpt_oss_swa_sizing": "D82",
    # split_mode tensor (and auto) accepts a hybrid model (Qwen3.5/3.6/3.8) when
    # the active engine is b12110 or newer; older servers refuse it as before.
    "tensor_split_hybrid": "D83",
    # leases.holder_kinds: an operator's own holder families for the lease kind.
    "lease_holder_kinds": "D84",
    # A virtual id equal to any existing id or alias is refused with 409
    # model_id_conflict (an older server accepts it and the alias is shadowed).
    "model_id_conflict_code": "D86",
    # POST /api/virtual-models takes every launch setting (top level or
    # settings{}) and lists unknown names in ignored_fields; an older server
    # reads ctx_size / kv_cache_type only and drops the rest.
    "virtual_model_launch_fields": "D86",
    # A lease's named models are its holder's: a grant adopts a resident copy,
    # no other load's eviction stops them, and only victims on the target
    # cards are stopped. The grant reply lists evicted and adopted.
    "lease_ownership": "D87",
    # lease_id on load / load-recommended / plan-recommended (and the MCP load
    # tools) binds the load to a lease the caller holds.
    "lease_bound_loads": "D87",
    # Release and expiry unload the lease's idle models; ?unload=false keeps them.
    "lease_release_unloads": "D87",
    # holder_identity, lease_duration_seconds, acquire_time, renew_time,
    # lease_transitions, allocation.devices; PATCH /api/leases/{id} renews.
    "lease_k8s_fields": "D87",
    # devices "auto" takes count (cards of one class_key) and honours
    # excluded_devices and the named models' saved placement.
    "lease_auto_count": "D87",
    # A lease 409 names its case in error.studioforge.code (lease_outranked,
    # resident_outranks, resident_pinned, lease_conflict).
    "lease_refusal_codes": "D87",
    # Fit and refusal bodies carry needs/usable/margin bytes (per card too),
    # observed_applied, formula/observed bytes, max_parallel_that_fits and
    # alternatives; the walk prices the same D51 history the load applies.
    "plan_margin": "D88",
    # A real-load insufficient_vram re-walks load-recommended once with one
    # slot fewer (never below min_slots) instead of failing.
    "load_recommended_step_down": "D88",
    # The D51 observation key names the card classes, split mode and GGUF size.
    "observation_class_key": "D88",
    # GPU records carry the GFD names (uuid, product, memory_mib, compute_major,
    # family, pci_bus_id, ...) and studioforge{class_key, memory_bandwidth_gbps,
    # class_label}; group cards by studioforge.class_key, never by name.
    "gpu_card_facts": "D89",
    # hardware_modes: dual_<class> per class with two cards, a three-card mode,
    # a single for a lone card of another class; unknown cards keyed by class_key.
    "hardware_mode_families": "D89",
    # /metrics hw_gpu_memory_{usage_bytes,limit_bytes,utilization_ratio}.
    "hw_gpu_memory_metrics": "D89",
    # Stock llama-server superset (D90): the router vocabulary at the root
    # (GET /models, POST /models/load|unload, ?dryRun, ?autoload), the native
    # per-model routes (/props, /slots, /tokenize, /detokenize, /apply-template,
    # /completion, /embedding, /infill, /reranking) with the model selector,
    # KServe /v2 probes, the Server / X-SF-Model / X-SF-Engine / X-Request-Id
    # headers, /health.product, the public brief capabilities, RFC 9457
    # problem+json by Accept negotiation on management routes.
    "router_models_api": "D90",
    "native_routes": "D90",
    "model_selector": "D90",
    "identity_headers": "D90",
    "health_product": "D90",
    "capabilities_brief": "D90",
    "kserve_v2_health": "D90",
    "problem_json": "D90",
    "autoload_param": "D90",
    "deprecation_headers": "D90",
    # Several instances of one model (D91): POST /api/leases (and MCP
    # reserve_gpus) take instances[{model, count, gpus, tag, launch, load}];
    # each copy is <model>:<n> or <model>@<tag>, addressable in "model"
    # everywhere, granted all or nothing, ended with its lease (410
    # instance_released in flight, 404 instance_not_found after), restored
    # unloaded and reloaded with its exact stored shape.
    "lease_instances": "D91",
    # A second holder never replaces the first: a lease or a lease-bound load
    # naming a model another holder holds gets its own copy; base-id requests,
    # loads and unloads mean the caller's own instance (X-SF-Lease, X-SF-Client,
    # the lease's key); an unload never cuts another client's requests without
    # an explicit force (409 instance_in_use).
    "multi_instance_default": "D91",
    # A load that measured over its plan and left a card inside the headroom is
    # unloaded and answered 507 (details.reason "post_load_overrun") instead of
    # served from an over-full card (D92).
    "post_load_headroom_check": "D92",
    # POST /api/downloads: include_mmproj defaults to false (send true for the
    # projector) and takes revision (a 40-hex commit, or "main"); every file is
    # fetched from the commit the listing named, reported as "revision".
    "download_revision_pin": "D93",
    "download_mmproj_opt_in": "D93",
    # GET /api/models rows carry file_integrity[{file, role, sha256, verified,
    # revision}].
    "model_file_integrity": "D93",
    # A "models" key scope: inference plus the download queue (D93).
    "models_key_scope": "D93",
    # GET /api/models rows and the plan answer carry gpu_bytes / cpu_bytes.
    "resident_weight_bytes": "D94",
    # The opt-in live run monitor: load arg `monitor`, /api/monitor,
    # /api/models/{id}/monitor (GET/PUT/DELETE, POST .../check), MCP
    # monitor_status / set_monitor, status rows' `monitor`, /health
    # `monitor_issues`.
    "live_monitor": "D95",
    # Looped stacks (inkling2_loop): --tensor-split rescaled to the unrolled
    # layer count; the loop on one card only with planner.loop_contained_split.
    "loop_aware_split": "D95",
    # qwen4exp sizing: attention layers from attention.recurrent_layers (MTP
    # layer included), the indexer key in the KV cell, and the indexer's
    # score buffers in compute on every card.
    "indexer_aware_planner": "D96",
    # GET /api/tested-configs: every configuration measured here with its memory use and
    # speed, for the models in the library; benchmark results carry `config`.
    "tested_configs": "D114",
    # GET/PUT/DELETE /api/model-defaults, GET /api/models/{id}/default; MCP model_defaults,
    # set_model_default, verify_model_default: launch settings for models without saved ones.
    "model_defaults": "D115",
    # Leases say what they need (class_keys, host_memory_gib, expected_duration_s), reservations
    # may start later and name a number of cards; GET /api/broker/v1/plan; `move_to` in a vacate
    # request with leases.plan_ahead; `disk_low` in replies about a lease; MCP gpu_plan.
    "gpu_plan": "D116",
    # Monitor: slow_generation against the run's pre-monitor speed
    # (`pre_monitor`, `history_tps`), `memory_ok` on the issue, fix `restart`.
    "monitor_restart_fix": "D97",
    # /api/engines: several installed builds, one default. Without it a model runs
    # on its settings' engine_tag or the active build, and nothing says why.
    "engine_library": "D98",
    "custom_engines": "D98",
    "engine_rules": "D98",
    # GET|PUT /api/models/{id}/engine, and engine_source on a loaded instance.
    "model_engine_choice": "D98",
    # A model server that crashes while starting is launched once more; a failed
    # model says why (last_failure on GET /api/logs/models/{id}).
    "crash_retry": "D99",
    "load_failure_report": "D99",
    "model_verify": "D100",
    "model_notes": "D100",
    "library_disk": "D100",
    # POST /api/keys/{id}/rotate and PATCH /api/keys/{id}; X-SF-Key-Notice.
    "key_rotation": "D101",
    "key_update": "D101",
    "key_renewal": "D101",
    "held_secrets": "D101",
    # GET /api/whoami: which key am I, and what may I do?
    "whoami": "D101",
    "usage_per_key": "D102",
    "settings_backup": "D102",
    "notices": "D104",
}


def brief_report() -> dict[str, Any]:
    """The public form of ``GET /api/capabilities`` (``?brief=true``, D90, lead decision F-5).

    Product, version, feature names and decision numbers -- nothing about the
    hardware, the engine, the library or any path, so it is safe to serve without a
    credential. ``features`` / ``decisions`` are the same lists as
    :func:`implemented_report`, which stays the gating contract.
    """
    from studioforge import __version__

    implemented = implemented_report()
    return {
        "product": "StudioForge",
        "version": __version__,
        "latest_decision": implemented["latest_decision"],
        "features": implemented["features"],
        "decisions": implemented["decisions"],
        "feature_decisions": implemented["feature_decisions"],
    }


def implemented_report() -> dict[str, Any]:
    """The ``implemented`` block of ``GET /api/capabilities`` (D64, CR-2).

    ``decisions`` -- every DECISIONS.md number this build includes;
    ``features`` -- the named behaviours, sorted; ``feature_decisions`` -- which
    decision brought each one. A client gates with ``"D61" in decisions`` or
    ``"plan_recommended" in features`` and never parses a version string.
    """
    return {
        "latest_decision": f"D{LATEST_DECISION}",
        "decisions": list(IMPLEMENTED_DECISIONS),
        "features": sorted(SERVER_FEATURES),
        "feature_decisions": dict(sorted(SERVER_FEATURES.items())),
    }


#: The optional-feature keys the Setup tab's Engine card shows, in the order it
#: shows them, with the one-line explanation each needs. Lives here rather than
#: in the GUI so the CLI's ``studioforge capabilities`` and the card cannot
#: disagree about what a feature is.
ENGINE_FEATURE_LABELS: tuple[tuple[str, str, str], ...] = (
    ("split_modes", "Split modes", "how a multi-GPU placement shards the model"),
    ("spec_types", "Speculative types", "drafting strategies --spec-type accepts"),
    ("flash_attn_values", "Flash attention", "values -fa accepts; StudioForge passes 'on'"),
    ("backend_sampling", "GPU sampling", "--backend-sampling (experimental, opt-in)"),
    ("cache_ram", "Host prompt cache", "--cache-ram, host RAM, no VRAM, on by default"),
    ("kv_unified", "Unified KV switch", "--kv-unified / --no-kv-unified"),
    ("ctx_checkpoints", "Context checkpoints", "--ctx-checkpoints, per slot"),
    ("fit", "Engine auto-fit", "--fit; StudioForge always passes 'off' (D11)"),
)


def engine_feature_rows(features: Mapping[str, Any]) -> list[dict[str, str]]:
    """``[{"name", "value", "note"}]`` for the Engine card and the CLI.

    Renders "not advertised" rather than "off" for anything a build does not
    declare: those are different facts, and conflating them is how a missing
    feature reads as a disabled one.
    """
    rows: list[dict[str, str]] = []
    known = bool(features.get("known"))
    for key, name, note in ENGINE_FEATURE_LABELS:
        raw = features.get(key)
        if not known:
            value = "unknown"
        elif isinstance(raw, list):
            value = ", ".join(str(item) for item in raw) or "none"
        elif isinstance(raw, bool):
            value = "yes" if raw else "not advertised"
        else:
            value = str(raw) if raw else "not advertised"
        rows.append({"name": name, "value": value, "note": note})
    return rows


@dataclass
class EngineCapabilities:
    """What the pinned engine build supports."""

    tag: str
    variant: str
    version_string: str | None
    smoke_tested: bool
    installed_at: float | None
    architectures: list[str]
    quant_types: list[str]
    ggml_types: list[str]
    source: str  # "checkout" | "snapshot"
    source_detail: str
    #: The tag the architecture list actually describes: the snapshot's
    #: ``source_tag``, or the running tag for a checkout (a checkout is
    #: resolved from the pinned tag, so it is the build's own source tree).
    #: Empty when unknown, which counts as "does not describe this engine".
    source_tag: str = ""
    #: What this *build* advertises, read from its own ``--help``
    #: (:class:`studioforge.core.engine.EngineFeatures`). Distinct from the
    #: architecture/quant lists above, which come from llama.cpp's source at the
    #: pinned tag: those say what the project supports, this says what the
    #: binary on this disk will actually accept.
    features: dict[str, Any] = field(default_factory=dict)
    #: The ``llama`` library this build's architecture verdicts are read from
    #: (D66), e.g. ``llama.dll``; ``None`` when there is none to read -- then
    #: the list above is all there is.
    architecture_library: str | None = None

    def supports_architecture(self, arch: str) -> bool:
        return arch.lower() in {a.lower() for a in self.architectures}

    @property
    def describes_active_engine(self) -> bool:
        """Whether the architecture list is this build's, or somebody else's.

        The shipped snapshot is pinned to one tag (``b10425``) and the engine
        moves independently of it, so "this engine does not support X" was a
        claim about a build the user may not be running -- stated as fact, in
        the one place that decides whether a model gets flagged unrunnable. A
        checkout is resolved from the running tag, so it counts; a snapshot only
        counts when its ``source_tag`` matches. Anything else is advisory
        (D49-8). A ``binary`` list (D66) is read from the build's own library and
        carries the running tag, so it always counts.
        """
        return self.source == "checkout" or (bool(self.source_tag) and self.source_tag == self.tag)


@dataclass
class HardwareCapabilities:
    gpus: list[dict[str, Any]]
    total_vram_bytes: int
    largest_gpu_bytes: int
    usable_largest_bytes: int
    usable_total_bytes: int
    blackwell_present: bool
    driver_version: str | None
    cuda_driver_version: str | None


@dataclass
class CapabilityReport:
    engine: EngineCapabilities
    hardware: HardwareCapabilities
    features: dict[str, str]
    library: dict[str, Any]
    update: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": {
                "tag": self.engine.tag,
                "variant": self.engine.variant,
                "version_string": self.engine.version_string,
                "smoke_tested": self.engine.smoke_tested,
                "installed_at": self.engine.installed_at,
                "architecture_count": len(self.engine.architectures),
                "architectures": self.engine.architectures,
                "quant_types": self.engine.quant_types,
                "ggml_types": self.engine.ggml_types,
                "capability_source": self.engine.source,
                "capability_source_detail": self.engine.source_detail,
                "capability_source_tag": self.engine.source_tag,
                "capability_describes_engine": self.engine.describes_active_engine,
                "architecture_library": self.engine.architecture_library,
                "features": self.engine.features,
                "feature_rows": engine_feature_rows(self.engine.features),
            },
            "hardware": {
                "gpus": self.hardware.gpus,
                "total_vram_bytes": self.hardware.total_vram_bytes,
                "largest_gpu_bytes": self.hardware.largest_gpu_bytes,
                "usable_largest_bytes": self.hardware.usable_largest_bytes,
                "usable_total_bytes": self.hardware.usable_total_bytes,
                "blackwell_present": self.hardware.blackwell_present,
                "driver_version": self.hardware.driver_version,
                "cuda_driver_version": self.hardware.cuda_driver_version,
            },
            "features": self.features,
            "quant_hardware_notes": QUANT_HARDWARE_NOTES,
            "library": self.library,
            "update": self.update,
        }


# ---------------------------------------------------------------------------
# Engine capability extraction
# ---------------------------------------------------------------------------

_ARCH_RE = re.compile(r'\{\s*LLM_ARCH_[A-Z0-9_]+,\s*"([a-z0-9._-]+)"\s*\}')
_FTYPE_RE = re.compile(r"LLAMA_FTYPE_MOSTLY_([A-Z0-9_]+)\s*=")
_GGML_TYPE_RE = re.compile(r'\.type_name\s*=\s*"([a-z0-9_]+)"')


def snapshot_path() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "engine_capabilities.json"


def checkout_candidates(config: Config) -> list[Path]:
    """Where a llama.cpp source tree might be, most specific first."""
    import os

    candidates: list[Path] = []
    env = os.environ.get("SF_VENDOR_LLAMA_CPP")
    if env:
        candidates.append(Path(env))
    # A source-build engine keeps its checkout next to the installed binaries.
    candidates.append(config.engines_dir / f"src-{config.engine.pinned_tag}")
    # The dev layout: <project>/vendor/llama.cpp alongside <project>/studioforge.
    candidates.append(config.data_dir.parent / "vendor" / "llama.cpp")
    candidates.append(Path.cwd().parent / "vendor" / "llama.cpp")
    return candidates


def extract_from_checkout(root: Path) -> dict[str, list[str]] | None:
    """Pull the arch/quant tables out of a llama.cpp source tree."""
    arch_file = root / "src" / "llama-arch.cpp"
    header = root / "include" / "llama.h"
    if not arch_file.is_file() or not header.is_file():
        return None
    try:
        arch_text = arch_file.read_text(encoding="utf-8", errors="replace")
        header_text = header.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    architectures = sorted({m for m in _ARCH_RE.findall(arch_text) if m != "unknown"})
    file_types = sorted(set(_FTYPE_RE.findall(header_text)))
    ggml_types: list[str] = []
    ggml_file = root / "ggml" / "src" / "ggml.c"
    if ggml_file.is_file():
        try:
            ggml_types = sorted(
                set(_GGML_TYPE_RE.findall(ggml_file.read_text(encoding="utf-8", errors="replace")))
            )
        except OSError:
            ggml_types = []
    if not architectures:
        return None
    return {
        "architectures": architectures,
        "file_types": file_types,
        "ggml_types": ggml_types,
    }


def load_snapshot() -> dict[str, list[str]]:
    path = snapshot_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("engine capability snapshot unreadable", error=str(exc))
        return {"architectures": [], "file_types": [], "ggml_types": []}
    return {
        "architectures": list(data.get("architectures") or []),
        "file_types": list(data.get("file_types") or []),
        "ggml_types": list(data.get("ggml_types") or []),
        "source_tag": data.get("source_tag", ""),
    }


def _quant_labels(file_types: list[str]) -> list[str]:
    """The quantizations a user would recognise, from the ftype enum."""
    skip = {"ALL_F32", "F16", "BF16", "COPY", "GUESSED"}
    return sorted(t for t in file_types if t not in skip)


def detect_engine_features(config: Config, tag: str) -> dict[str, Any]:
    """The pinned build's advertised feature surface, from the on-disk cache.

    Deliberately the *cached* reader: this runs inside an async route and a GUI
    refresh, and a cold cache would otherwise spawn ``llama-server --help``
    there. Boot warms the cache (``EngineManager.ensure_engine``), so a miss
    here means the engine is not installed -- which is worth reporting as
    "unknown", not worth blocking a page for.
    """
    from studioforge.core.engine import cached_engine_features

    try:
        return cached_engine_features(config.engines_dir / tag, tag).to_dict()
    except Exception as exc:  # noqa: BLE001 - a report must never fail on this
        log.warning("engine feature detection failed", tag=tag, error=str(exc))
        return {"tag": tag, "known": False}


def engine_capabilities(config: Config, engine_manager: Any = None) -> EngineCapabilities:
    tag = config.engine.pinned_tag
    variant = "unknown"
    version_string = None
    smoke_tested = False
    installed_at = None
    if engine_manager is not None:
        try:
            info = engine_manager.get(tag) or engine_manager.active()
        except Exception:
            info = None
        if info is not None:
            tag = info.tag
            variant = info.variant
            version_string = info.version_string
            smoke_tested = info.smoke_tested
            installed_at = info.installed_at

    features = detect_engine_features(config, tag)
    table = _architecture_table(engine_manager, tag)
    architecture_library = str(table.library) if table is not None else None

    for root in checkout_candidates(config):
        extracted = extract_from_checkout(root)
        if extracted is not None:
            if table is not None:
                return _binary_capabilities(
                    table,
                    tag=tag,
                    variant=variant,
                    version_string=version_string,
                    smoke_tested=smoke_tested,
                    installed_at=installed_at,
                    listed=extracted["architectures"],
                    listed_from=f"the checkout at {root.name}",
                    file_types=extracted["file_types"],
                    ggml_types=extracted["ggml_types"],
                    features=features,
                )
            return EngineCapabilities(
                tag=tag,
                variant=variant,
                version_string=version_string,
                smoke_tested=smoke_tested,
                installed_at=installed_at,
                architectures=extracted["architectures"],
                quant_types=_quant_labels(extracted["file_types"]),
                ggml_types=extracted["ggml_types"],
                source="checkout",
                source_detail=str(root),
                source_tag=tag,
                features=features,
                architecture_library=architecture_library,
            )

    snapshot = load_snapshot()
    snap_tag = str(snapshot.get("source_tag") or "")
    if table is not None:
        return _binary_capabilities(
            table,
            tag=tag,
            variant=variant,
            version_string=version_string,
            smoke_tested=smoke_tested,
            installed_at=installed_at,
            listed=list(snapshot["architectures"]),
            listed_from=f"the bundled {snap_tag or 'snapshot'} list",
            file_types=list(snapshot["file_types"]),
            ggml_types=list(snapshot["ggml_types"]),
            features=features,
        )
    detail = f"bundled snapshot for {snap_tag or 'an unknown tag'}"
    if snap_tag != tag:
        # Say so plainly: the running engine is not the one the list came from.
        # ``scripts/refresh_engine_capabilities.py`` regenerates the snapshot.
        detail += f"; the active engine is {tag}, so this list may be out of date"
    return EngineCapabilities(
        tag=tag,
        variant=variant,
        version_string=version_string,
        smoke_tested=smoke_tested,
        installed_at=installed_at,
        architectures=list(snapshot["architectures"]),
        quant_types=_quant_labels(list(snapshot["file_types"])),
        ggml_types=list(snapshot["ggml_types"]),
        source="snapshot",
        source_detail=detail,
        source_tag=snap_tag,
        features=features,
        architecture_library=architecture_library,
    )


def _architecture_table(engine_manager: Any, tag: str) -> Any:
    """The report's build's architecture table (D66), or ``None``."""
    lookup = getattr(engine_manager, "architecture_table", None)
    if lookup is None:
        return None
    try:
        return lookup(tag)
    except Exception:  # noqa: BLE001 - a report must never fail on this
        return None


def _binary_capabilities(
    table: Any,
    *,
    tag: str,
    variant: str,
    version_string: str | None,
    smoke_tested: bool,
    installed_at: float | None,
    listed: list[str],
    listed_from: str,
    file_types: list[str],
    ggml_types: list[str],
    features: dict[str, Any],
) -> EngineCapabilities:
    """The report when the build's own library could be read (D66).

    The library is the authority on architectures, so the list becomes the
    names of the source list (a checkout or the bundled snapshot) that this
    build's table actually contains, and ``source`` is ``binary`` -- it
    describes the running build by construction. The library holds literals,
    not a labelled table, so a name newer than the source list cannot be
    enumerated here; every model is still judged individually from the same
    library (``library.unsupported_by_engine``). The quantization and
    ggml-type names stay the source list's.
    """
    names = [name for name in listed if table.knows(name)]
    return EngineCapabilities(
        tag=tag,
        variant=variant,
        version_string=version_string,
        smoke_tested=smoke_tested,
        installed_at=installed_at,
        architectures=names,
        quant_types=_quant_labels(file_types),
        ggml_types=ggml_types,
        source="binary",
        source_detail=(
            f"{table.library} of {tag}: the {len(names)} of {len(listed)} names in "
            f"{listed_from} that this build contains; newer architectures are judged "
            f"per model from the same library"
        ),
        source_tag=tag,
        features=features,
        architecture_library=str(table.library),
    )


# ---------------------------------------------------------------------------
# Hardware + library
# ---------------------------------------------------------------------------


def hardware_capabilities(
    config: Config, gpus: list[GpuInfo], probe: Any = None
) -> HardwareCapabilities:
    headroom = config.planner.headroom_fraction
    usable = [max(0, g.free_bytes - int(g.total_bytes * headroom)) for g in gpus]
    driver = cuda = None
    if probe is not None:
        try:
            driver = probe.driver_version()
            version = probe.cuda_driver_version()
            cuda = f"{version[0]}.{version[1]}" if version else None
        except Exception:
            pass
    return HardwareCapabilities(
        gpus=[
            {
                "index": g.index,
                "name": g.name,
                "total_bytes": g.total_bytes,
                "free_bytes": g.free_bytes,
                "compute_capability": g.cc_str,
                "sm_arch": g.sm_arch,
            }
            for g in gpus
        ],
        total_vram_bytes=sum(g.total_bytes for g in gpus),
        largest_gpu_bytes=max((g.total_bytes for g in gpus), default=0),
        usable_largest_bytes=max(usable, default=0),
        usable_total_bytes=sum(usable),
        blackwell_present=any((g.compute_capability or (0, 0)) >= (12, 0) for g in gpus),
        driver_version=driver,
        cuda_driver_version=cuda,
    )


#: ``record -> (verdict, engine tag)`` from the build's own ``llama`` library
#: (D66): ``True`` / ``False`` when the library answered, ``None`` when it could
#: not be read. See :func:`engine_library_probe`.
ArchitectureProbe = Callable[[ModelRecord], tuple[bool | None, str | None]]


def engine_library_probe(engine_manager: Any) -> ArchitectureProbe | None:
    """Per-model verdicts from the library of the build that would serve each model (D66).

    The model's ``settings.engine_tag`` pin, else the active build -- the same
    resolution a load makes -- each build looked up once per report. ``None``
    when there is no engine manager to ask.
    """
    if engine_manager is None or not hasattr(engine_manager, "architecture_table"):
        return None
    tables: dict[str | None, tuple[Any, str | None]] = {}

    def lookup(tag: str | None) -> tuple[Any, str | None]:
        if tag not in tables:
            try:
                table = engine_manager.architecture_table(tag)
            except Exception:  # noqa: BLE001 - "cannot tell" is never a verdict
                table = None
            resolved = tag
            if resolved is None:
                try:
                    info = engine_manager.active()
                    resolved = info.tag if info is not None else None
                except Exception:  # noqa: BLE001
                    resolved = None
            tables[tag] = (table, resolved)
        return tables[tag]

    def probe(record: ModelRecord) -> tuple[bool | None, str | None]:
        table, tag = lookup(record.settings.engine_tag)
        return (table.knows(record.architecture) if table is not None else None), tag

    return probe


def library_summary(
    records: list[ModelRecord],
    engine: EngineCapabilities,
    probe: ArchitectureProbe | None = None,
) -> dict[str, Any]:
    """What is in the library, grouped the way a user thinks about it.

    Also flags any architecture the engine does not know -- that is the one case
    where a model in the library genuinely cannot be run, and it is invisible
    until the load fails.

    **The build's own library decides when it can** (D66). ``probe`` reads the
    ``llama`` library of the build that would serve each model -- its pin, else
    the active build -- and a name that library does not contain is certain to
    fail, so that model is ``unsupported_by_engine`` with ``source: "binary"``
    whatever the list below says; a name it does contain is supported, even
    when the list is too old to know it.

    **Otherwise the list decides, and only when it describes the running
    build** (D49-8). The list ships as a snapshot pinned to one tag and the
    engine moves on its own, so a model using an architecture added *after*
    the snapshot was taken was being reported as unsupported by an engine that
    supports it perfectly well -- a hard "cannot run this" derived from a list
    about a different build. When the list does not describe the active engine
    those models go to ``unknown_to_architecture_list`` instead, and
    ``architecture_list_describes_engine`` says which of the two happened so a
    caller can word it honestly. ``architecture_verdict_source`` says where the
    per-model verdicts came from: ``binary``, ``architecture_list`` or
    ``mixed``.
    """
    by_arch: dict[str, int] = {}
    by_quant: dict[str, int] = {}
    caps = {"vision": 0, "tools": 0, "thinking": 0, "embedding": 0, "multi_part": 0}
    unsupported: list[dict[str, Any]] = []
    advisory: list[dict[str, str]] = []
    authoritative = engine.describes_active_engine
    from_library = from_list = 0

    for record in records:
        by_arch[record.architecture] = by_arch.get(record.architecture, 0) + 1
        by_quant[record.quant] = by_quant.get(record.quant, 0) + 1
        for key in caps:
            if getattr(record.capabilities, key, False):
                caps[key] += 1
        verdict, tag = probe(record) if probe is not None else (None, None)
        if verdict is not None:
            from_library += 1
            if verdict is False:
                unsupported.append(
                    {
                        "model_id": record.id,
                        "architecture": record.architecture,
                        "engine_tag": tag,
                        "source": "binary",
                    }
                )
            continue
        from_list += 1
        if engine.architectures and not engine.supports_architecture(record.architecture):
            row = {"model_id": record.id, "architecture": record.architecture}
            (unsupported if authoritative else advisory).append(row)

    if from_library and from_list:
        source = "mixed"
    elif from_library:
        source = "binary"
    else:
        source = "architecture_list"
    return {
        "model_count": len(records),
        "total_bytes": sum(r.size_bytes for r in records),
        "by_architecture": dict(sorted(by_arch.items(), key=lambda kv: (-kv[1], kv[0]))),
        "by_quant": dict(sorted(by_quant.items(), key=lambda kv: (-kv[1], kv[0]))),
        "capabilities": caps,
        "unsupported_by_engine": unsupported,
        "unknown_to_architecture_list": advisory,
        "architecture_list_describes_engine": authoritative,
        "architecture_list_source": engine.source,
        "architecture_list_detail": engine.source_detail,
        "architecture_verdict_source": source,
        "architecture_verdicts_from_binary": from_library,
        "architecture_verdicts_from_list": from_list,
    }


def size_verdicts(records: list[ModelRecord], hardware: HardwareCapabilities) -> dict[str, Any]:
    """How much of the library this hardware can actually load.

    Weights only -- a real fit check needs the planner and a context length.
    This is the honest coarse answer to "what can this box handle?", and says so.
    """
    single = hardware.usable_largest_bytes
    total = hardware.usable_total_bytes
    fits_one = [r for r in records if r.size_bytes <= single]
    fits_split = [r for r in records if single < r.size_bytes <= total]
    too_big = [r for r in records if r.size_bytes > total]
    return {
        "fits_one_gpu": len(fits_one),
        "needs_multiple_gpus": len(fits_split),
        "too_big": len(too_big),
        "too_big_models": [
            {"model_id": r.id, "size_bytes": r.size_bytes}
            for r in sorted(too_big, key=lambda r: r.size_bytes)[:10]
        ],
        "largest_runnable_bytes": total,
        "note": (
            "weights only, at current free VRAM; the KV cache for your context "
            "length is extra. Use the per-model fit check for an exact verdict."
        ),
    }


def build_report(
    config: Config,
    *,
    gpus: list[GpuInfo],
    records: list[ModelRecord],
    engine_manager: Any = None,
    probe: Any = None,
) -> CapabilityReport:
    engine = engine_capabilities(config, engine_manager)
    hardware = hardware_capabilities(config, gpus, probe)
    library = library_summary(records, engine, engine_library_probe(engine_manager))
    library["sizing"] = size_verdicts(records, hardware)
    return CapabilityReport(
        engine=engine, hardware=hardware, features=dict(FEATURE_NOTES), library=library
    )


def format_bytes(value: int) -> str:
    return f"{value / GB:.1f} GiB"
