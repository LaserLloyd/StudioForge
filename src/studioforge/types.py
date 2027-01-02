"""Shared domain types.

This module is the vocabulary the whole system speaks: the registry stores
these, the planner returns these, the supervisor launches from these, and the
API/GUI/MCP layers render these. It deliberately has no dependencies beyond
pydantic and config so every layer can import it without cycles.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

from studioforge.config import FlashAttn, KvCacheType, SplitMode

ModelKind = Literal["chat", "embedding", "rerank"]
InstanceState = Literal["stopped", "loading", "ready", "failed", "unloading"]

#: What stopped the parallel estimator from offering more slots.
#: ``"explicit"`` means nobody asked it -- a caller pinned the slot count.
#: ``"unknown"`` means the model had no usable metadata to estimate from.
ParallelBound = Literal["vram", "knee", "cap", "explicit", "unknown"]

MB = 1024 * 1024
GB = 1024 * 1024 * 1024


# ---------------------------------------------------------------------------
# GGUF metadata
# ---------------------------------------------------------------------------


class GgufMeta(BaseModel):
    """The subset of GGUF metadata the planner and capability detection need."""

    architecture: str = "unknown"
    n_layer: int = 0
    n_embd: int = 0
    n_head: int = 0
    n_head_kv: int = 0
    n_ctx_train: int = 0
    n_vocab: int = 0
    n_embd_head_k: int = 0
    n_embd_head_v: int = 0
    rope_freq_base: float = 0.0
    n_expert: int = 0
    n_expert_used: int = 0
    file_type: int | None = None
    quant_label: str = "unknown"
    param_count: int | None = None
    tensor_bytes: int = 0
    tokenizer_model: str = ""
    chat_template: str | None = None
    has_vision_tensors: bool = False
    is_mmproj: bool = False
    is_adapter: bool = False
    # mmproj-specific
    vision_n_patch: int | None = None
    vision_image_size: int | None = None
    vision_patch_size: int | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    @property
    def head_dim_k(self) -> int:
        """Per-head K dimension, falling back to n_embd/n_head when absent.

        Models with explicit ``attention.key_length`` (e.g. Gemma, DeepSeek MLA)
        must use that value: deriving it from n_embd/n_head is wrong for them and
        silently mis-sizes the KV cache.
        """
        if self.n_embd_head_k > 0:
            return self.n_embd_head_k
        if self.n_head > 0 and self.n_embd > 0:
            return self.n_embd // self.n_head
        return 0

    @property
    def head_dim_v(self) -> int:
        if self.n_embd_head_v > 0:
            return self.n_embd_head_v
        return self.head_dim_k

    @property
    def supports_thinking(self) -> bool:
        """Whether the chat template drives a reasoning/thinking mode.

        Detected from the template rather than the name because the naming is
        chaotic (R1, QwQ, "-thinking", Gemma/Qwen variants that expose an
        ``enable_thinking`` switch). It matters to a user for two practical
        reasons: thoughts land inline in ``content`` under our default
        ``--reasoning-format none`` (DECISIONS.md D12), and a stop sequence can
        trip on text the model narrates while thinking.
        """
        if not self.chat_template:
            return False
        template = self.chat_template
        return any(
            marker in template
            for marker in ("<think>", "</think>", "enable_thinking", "reasoning_content")
        )

    @property
    def supports_tools(self) -> bool:
        """Whether the embedded chat template appears to handle tool calling."""
        if not self.chat_template:
            return False
        template = self.chat_template
        return "tools" in template or "tool_calls" in template


# ---------------------------------------------------------------------------
# Per-model settings (the three-tier flag surface)
# ---------------------------------------------------------------------------


class ModelSettings(BaseModel):
    """Saved per-model launch settings.

    ``None`` means "inherit the global default / let the planner decide", which
    is what keeps "Auto" meaningful: the planner runs against *current* free
    VRAM at load time rather than baking a decision in at save time.
    """

    # --- Tier 1: basic -------------------------------------------------
    ctx_size: int | None = None
    #: Refuse any load whose planned window per slot would land BELOW this,
    #: instead of quietly serving a smaller one. For a model that is a
    #: fallback link in someone's chain: a 61k window that "works" per turn
    #: and then shreds a 51k-prompt session through compaction is worse than
    #: a structured 507 the client can route around. Only applied when the
    #: request itself names no ctx_size -- an explicit ask is honoured (D14).
    min_ctx: int | None = None
    kv_cache_type: KvCacheType | None = None
    kv_cache_type_v: KvCacheType | None = None
    ttl_s: int | None = None
    pinned: bool = False
    #: The standing load tier for this model: 1 active chat, 2 dispatched
    #: agent, 3 background (D46's vocabulary, core/priority.py). ``None`` = no
    #: standing opinion, so the model falls through to background like every
    #: pre-D46 load. It is the LAST word, not the first: an explicit tier on
    #: the load request wins, and so does the in-memory memo of what clients
    #: are doing right now -- this is the default a restart falls back to,
    #: which is what makes a tier outlive one (D48).
    #: NOT a launch-time delta: it never reaches llama-server's argv, so the
    #: three places that compare whole settings against the defaults to decide
    #: whether a preset-only model may share its base's instance must exclude
    #: it (D13; the exclusions live in core/manager.py and gui/state.py).
    priority: int | None = None
    draft_model_id: str | None = None
    #: A multi-token-prediction draft head in its own GGUF (D74): the MTP block,
    #: the token embedding and the LM head, and no trunk -- the shape unsloth
    #: and others publish under ``MTP/`` for a model whose quants were made
    #: without their heads. Loaded as ``--spec-draft-model`` under
    #: ``--spec-type draft-mtp``; ``spec_type`` ``auto`` picks that whenever the
    #: engine offers it. A path, not a registry id, because the scanner keeps
    #: these files out of the library on purpose (they cannot serve on their
    #: own). Checked at save time by :func:`studioforge.core.gguf.validate_mtp_draft_file`
    #: against this model's architecture, width and vocabulary; exclusive with
    #: ``draft_model_id``.
    mtp_draft_file: Path | None = None
    device_override: list[int] | None = None
    #: The set of CUDA devices the planner MAY choose among for this model --
    #: softer than ``device_override``, which forces an exact placement. A
    #: big dense model with null settings otherwise sprawls across whatever
    #: cards are free, mixed generations included. ``None`` = any card.
    allowed_devices: list[int] | None = None
    #: Per-model override of ``planner.prefer_single_gpu``. ``None`` = inherit
    #: the global setting. Only the primary placement walk honours it: the
    #: eviction-fallback round tries single-card placements first regardless,
    #: because there the alternative is refusing the load outright.
    prefer_single_gpu: bool | None = None
    engine_tag: str | None = None  # per-model engine pin

    # --- Tier 2: advanced ----------------------------------------------
    batch_size: int | None = None
    ubatch_size: int | None = None
    threads: int | None = None
    threads_batch: int | None = None
    parallel: int | None = None
    cont_batching: bool | None = None
    flash_attn: FlashAttn | None = None
    split_mode: SplitMode | None = None
    main_gpu: int | None = None
    mlock: bool = False
    no_mmap: bool | None = None
    rope_freq_base: float | None = None
    rope_freq_scale: float | None = None
    rope_scaling: str | None = None
    cache_reuse: int | None = None
    # Reasoning/thinking models. Default comes from models.default_reasoning_format
    # ("none"), which keeps thoughts inline in message.content -- llama.cpp's own
    # default ("auto") can leave content EMPTY. See DECISIONS.md D12.
    reasoning_format: Literal["none", "deepseek", "deepseek-legacy"] | None = None
    reasoning: Literal["on", "off", "auto"] | None = None
    reasoning_budget: int | None = None
    no_context_shift: bool | None = None
    #: DEPRECATED and inert. ``--defrag-thold`` is marked deprecated by b10425
    #: and the supervisor no longer emits it, so setting this changes nothing
    #: about the launched child. The field is kept (rather than deleted) purely
    #: so stored settings, the GUI's settings form and older API clients keep
    #: round-tripping; it will be removed once those stop reading it.
    defrag_thold: float | None = None
    #: Upper bound on the slot count for THIS model, on top of the global
    #: ``MAX_PARALLEL_CAP``. It bounds what the parallel estimator may choose
    #: while ``models.default_parallel`` is ``"auto"``, and since D48 it is a
    #: hard ceiling rather than an estimator-only hint: a load request naming a
    #: ``parallel`` above it is REFUSED (400), and saving settings whose own
    #: ``parallel`` exceeds it is refused too. D14 still holds -- an explicit
    #: value is honoured verbatim, never silently clamped -- but a cap the user
    #: stated is now an answer rather than advice, so the two are reconciled by
    #: refusing loudly instead of picking one (D14/D17/D48).
    max_parallel_cap: int | None = None
    #: Emit ``--kv-unified``: one shared KV pool across slots rather than an
    #: equal slice each. Same total VRAM, but a single long request can then use
    #: the whole pool instead of ``ctx_size``. Default off (``None``) because
    #: llama.cpp only defaults it on when ``--parallel`` is auto, and we always
    #: pass an explicit slot count -- so turning it on is a real behaviour
    #: change that must be verified by a real load before it is recommended.
    #:
    #: This switch keeps ``ctx_size`` PER SLOT, so the pool it launches is
    #: ``ctx_size * parallel`` tokens. It is not the shared pool
    #: ``load_recommended(kv_unified=true)`` builds, where ``ctx_size`` IS the
    #: pool (D72); that one is a property of one load and lives on the plan.
    kv_unified: bool | None = None
    #: ``--ctx-checkpoints``: how many context checkpoints each slot keeps (D72).
    #: Only a model whose cache cannot be rolled back -- a sliding-window
    #: ("iswa") or hybrid (recurrent) one -- ever makes them, and each is a copy
    #: of the slot's sliding-window cells (or recurrent state) in HOST RAM:
    #: about 800 MiB at f16 for a Gemma-4-shaped 31B. ``None`` = the automatic
    #: default (``models.auto_ctx_checkpoints``, 8, for those models; the
    #: engine's own 32 for the rest). ``0`` turns checkpoints off.
    ctx_checkpoints: int | None = None
    #: ``--checkpoint-min-step``: the fewest tokens between two checkpoints made
    #: at user-message starts (D72). The engine always checkpoints the LAST user
    #: message and the end of the prompt whatever this says, which is why the
    #: automatic default keeps the engine's 8192. ``None`` = automatic
    #: (``models.auto_checkpoint_min_step``); ``0`` = no minimum.
    checkpoint_min_step: int | None = None
    #: Start the child with ``LLAMA_SERVER_SLOTS_DEBUG=1`` and
    #: ``LLAMA_SERVER_SLOTS_N_DIFF=32`` (D72): the engine then logs, at warning
    #: level, the tokens on both sides of the point where a new prompt stopped
    #: matching the slot's cache -- the answer to "why did this turn re-read
    #: the whole prompt". The cost is privacy, not speed: the child's log then
    #: holds conversation text around every divergence, and the child's
    #: ``/slots`` report shows prompts; both are readable through this
    #: server's log and introspection routes. Off by default; turn it on while
    #: debugging and off again after.
    slots_debug: bool = False
    # Default sampler params, applied by llama-server when a request omits them.
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repeat_penalty: float | None = None
    # --- speculative decoding (b10425 flag names; gated on engine features) ---
    #: Which drafting strategy to launch with. StudioForge's own sentinel
    #: ``"auto"`` (the default) resolves at launch, in this order:
    #:
    #: 1. ``draft-mtp`` when the GGUF carries ``nextn_predict_layers >= 1`` --
    #:    the model's own multi-token-prediction head, no draft model, no extra
    #:    VRAM. Measured on Qwen3.8-27B Q5_K_S: 37.8 -> 50.7 tok/s (+34%) at
    #:    53% draft acceptance (DECISIONS.md D38).
    #: 2. ``draft-mtp`` when an ``mtp_draft_file`` is attached and the engine
    #:    offers it (D74); never ``draft-simple`` for such a file, which the
    #:    engine cannot run as an ordinary draft.
    #: 3. ``draft-simple`` when a ``draft_model_id`` is set (the pre-WP20
    #:    behaviour).
    #: 4. ``ngram-mod`` for thinking and MoE models -- llama.cpp recommends it
    #:    for output that repeats itself (reasoning, code iteration). Measured
    #:    free on unseen prose (+0.4%, and it emits no drafts at all there).
    #: 5. ``none`` otherwise.
    #:
    #: Every value is distribution-preserving: speculative decoding proposes
    #: tokens and the full model verifies them, so the sampled distribution is
    #: unchanged. This is a speed knob with no quality cost.
    #: Any explicit value (``none``, ``draft-mtp``, ``ngram-mod``, or a comma
    #: list) is honoured verbatim -- and refused with a clear error if the
    #: active engine does not advertise it.
    spec_type: str = "auto"
    spec_draft_n_max: int | None = None
    spec_draft_n_min: int | None = None
    spec_draft_p_min: float | None = None
    draft_device_override: list[int] | None = None
    draft_ctx_size: int | None = None

    #: Per-model chat-template override (a Jinja file passed to
    #: ``--chat-template-file``). ``None`` means "use the template embedded in
    #: the GGUF", which is the default and the right answer almost always.
    #: The override exists because a *baked-in* template can be unusable: a
    #: template using Jinja's ``raise_exception`` that the engine cannot compile
    #: makes certain request shapes fail with a 400 and leaves the user no way
    #: out short of re-quantising the model. Never hardcode a template here --
    #: this is opt-in, per model, and validated at save time by
    #: :func:`validate_chat_template_file`.
    chat_template_file: Path | None = None

    # --- Tier 3: expert escape hatch -----------------------------------
    extra_flags: str = ""
    #: Off-by-default opt-in to a partial CPU offload (``--n-cpu-moe`` /
    #: ``--no-kv-offload`` in ``extra_flags``). Honoured ONLY while
    #: ``engine.strict_gpu`` is false; with the shipped ``strict_gpu: true``
    #: this flag does nothing and the offload flags stay refused. See
    #: ``docs/ENGINES.md``. ``-ngl 999`` and ``--fit off`` are always passed.
    allow_partial_cpu_offload: bool = False

    # --- adapters ------------------------------------------------------
    adapters: list[AdapterAttachment] = Field(default_factory=list)

    @field_validator("ctx_size")
    @classmethod
    def _positive_ctx(cls, v: int | None) -> int | None:
        if v is not None and v <= 0:
            raise ValueError("ctx_size must be positive")
        return v

    @field_validator("spec_type", mode="before")
    @classmethod
    def _spec_type_default(cls, v: Any) -> Any:
        # Rows saved before WP20 carry ``null`` here, and ``null`` meant "the
        # supervisor's own default", which is what "auto" now spells. Coercing
        # rather than widening the annotation keeps exactly one sentinel: a
        # settings object read back from SQLite must not resolve differently
        # from one built in code.
        if v is None or (isinstance(v, str) and not v.strip()):
            return "auto"
        return v

    @field_validator("ttl_s")
    @classmethod
    def _nonneg_ttl(cls, v: int | None) -> int | None:
        if v is not None and v < 0:
            raise ValueError("ttl_s must be >= 0 (0 means never unload)")
        return v

    @field_validator("priority", mode="before")
    @classmethod
    def _known_priority(cls, v: Any) -> Any:
        # The tier set is hardcoded rather than imported from
        # core/priority.py: this module imports nothing from core by design
        # (see the module docstring), so the two must be kept in step by hand.
        # ``mode="before"`` because pydantic coerces ``True`` to ``1`` in lax
        # mode, and tier 1 is the one tier that must never be reached by
        # accident -- by the time an "after" validator ran the bool would
        # already have become a valid-looking chat tier.
        # ``not isinstance(v, int)`` rather than membership alone: ``1.0 in
        # (1, 2, 3)`` is True by float equality, so a JSON body carrying
        # ``"priority": 1.0`` used to be stored as a float this model then
        # handed to code that compares tiers -- while the request-level
        # ``normalise_priority`` refuses the very same value. One tier
        # vocabulary, one answer.
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, int) or v not in (1, 2, 3):
            raise ValueError(
                "priority must be 1 (active chat), 2 (dispatched agent), "
                "3 (background) or null (no standing tier)"
            )
        return v

    @field_validator("max_parallel_cap")
    @classmethod
    def _positive_parallel_cap(cls, v: int | None) -> int | None:
        if v is not None and v < 1:
            raise ValueError("max_parallel_cap must be >= 1")
        return v

    @field_validator(
        "parallel",
        "batch_size",
        "ubatch_size",
        "threads",
        "threads_batch",
        "draft_ctx_size",
        "reasoning_budget",
        "spec_draft_n_max",
        "spec_draft_n_min",
    )
    @classmethod
    def _positive_counts(cls, v: int | None, info: Any) -> int | None:
        # These all become llama-server flags verbatim; a 0 or a negative
        # value dies as an opaque child exit instead of a message naming the
        # field. (reasoning_budget -1 is llama.cpp's "unlimited"; allowed.)
        if v is None:
            return v
        if info.field_name == "reasoning_budget" and v == -1:
            return v
        if v < 1:
            raise ValueError(f"{info.field_name} must be >= 1")
        return v

    @field_validator("main_gpu", "cache_reuse", "ctx_checkpoints", "checkpoint_min_step")
    @classmethod
    def _non_negative(cls, v: int | None, info: Any) -> int | None:
        if v is not None and v < 0:
            raise ValueError(f"{info.field_name} must be >= 0")
        return v

    @field_validator("rope_freq_base", "rope_freq_scale", "spec_draft_p_min")
    @classmethod
    def _positive_floats(cls, v: float | None, info: Any) -> float | None:
        if v is not None and v <= 0:
            raise ValueError(f"{info.field_name} must be > 0")
        return v

    @field_validator("device_override", "draft_device_override")
    @classmethod
    def _device_indices(cls, v: list[int] | None, info: Any) -> list[int] | None:
        if v is None:
            return v
        if any(index < 0 for index in v):
            raise ValueError(f"{info.field_name} entries must be CUDA indices >= 0")
        return v

    @field_validator("engine_tag")
    @classmethod
    def _plain_tag(cls, v: str | None) -> str | None:
        # Becomes a directory name under engines/; one path component only.
        if v is None:
            return None
        cleaned = v.strip()
        if not cleaned:
            return None
        if any(sep in cleaned for sep in ("/", "\\", "..", ":")) or cleaned in {".", ".."}:
            raise ValueError("engine_tag must be a plain build tag such as 'b10425'")
        return cleaned


class AdapterAttachment(BaseModel):
    """A LoRA adapter attached to a model at a given scale."""

    adapter_id: str
    scale: float = 1.0

    @field_validator("scale")
    @classmethod
    def _sane_scale(cls, v: float) -> float:
        if not -10.0 <= v <= 10.0:
            raise ValueError("adapter scale must be within [-10, 10]")
        return v


def validate_chat_template_file(value: Path | str | None) -> Path | None:
    """Check a ``chat_template_file`` override at *save* time.

    Deliberately a plain function rather than a pydantic ``field_validator``:
    the check touches the filesystem, and a validator would run on every
    hydration of stored settings too. A template file that was deleted after it
    was saved would then make the whole ``ModelSettings`` row invalid, and the
    registry would silently fall back to defaults -- turning a fixable "that
    file is gone" into an invisible behaviour change. Saving is the moment the
    user can act on the error, so that is where it is raised.

    Returns the resolved path (or ``None``), and raises ``ValueError`` with a
    message naming the path when the file is missing, is not a file, or cannot
    be read.
    """
    if value is None:
        return None
    path = Path(value).expanduser()
    if not path.exists():
        raise ValueError(f"chat_template_file {path} does not exist")
    if not path.is_file():
        raise ValueError(f"chat_template_file {path} is not a file")
    if not os.access(path, os.R_OK):
        raise ValueError(f"chat_template_file {path} is not readable")
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            handle.read(1)
    except OSError as exc:
        raise ValueError(f"chat_template_file {path} could not be read: {exc}") from exc
    return path


#: Preset sampler fields applied to a request payload when (and only when) the
#: request omits them. ``repeat_penalty`` is handled separately because clients
#: may spell it ``repetition_penalty``; ``max_tokens`` because of its
#: ``max_completion_tokens`` alias.
PRESET_SAMPLER_FIELDS: tuple[str, ...] = ("temperature", "top_p", "top_k", "min_p")


class VirtualPreset(BaseModel):
    """Request-time behaviour a virtual model carries: the Ollama ``Modelfile``
    idea grafted onto virtual models.

    Everything here is applied **per request by the gateway**, never at
    ``llama-server`` launch. That distinction is load-bearing: because none of
    these fields changes the child's argv, any number of presets over one base
    can share a single instance -- which is the whole efficiency win over
    "one process per persona". Launch-time overrides (ctx_size, kv cache,
    adapters) live in :class:`ModelSettings` instead and *do* cost a dedicated
    instance.

    Every sampler default yields to an explicit request value; the system
    prompt is prepended, never replacing a client's own system message.
    """

    system_prompt: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repeat_penalty: float | None = None
    max_tokens: int | None = None

    @field_validator("temperature")
    @classmethod
    def _nonneg_temperature(cls, v: float | None) -> float | None:
        if v is not None and v < 0:
            raise ValueError("temperature must be >= 0")
        return v

    @field_validator("top_p", "min_p")
    @classmethod
    def _probability(cls, v: float | None) -> float | None:
        if v is not None and not 0.0 <= v <= 1.0:
            raise ValueError("must be within [0, 1]")
        return v

    @field_validator("top_k")
    @classmethod
    def _nonneg_top_k(cls, v: int | None) -> int | None:
        if v is not None and v < 0:
            raise ValueError("top_k must be >= 0")
        return v

    @field_validator("repeat_penalty")
    @classmethod
    def _positive_penalty(cls, v: float | None) -> float | None:
        if v is not None and v <= 0:
            raise ValueError("repeat_penalty must be > 0")
        return v

    @field_validator("max_tokens")
    @classmethod
    def _positive_max_tokens(cls, v: int | None) -> int | None:
        if v is not None and v <= 0:
            raise ValueError("max_tokens must be > 0")
        return v

    def is_empty(self) -> bool:
        """True when no field is set, so an all-null preset stores as absent."""
        return all(v is None for v in self.model_dump().values())

    def apply_to_payload(self, payload: dict[str, Any], *, chat: bool) -> None:
        """Fold this preset into an OpenAI request payload, in place.

        The system prompt is prepended as a leading ``system`` message; a
        client's own system message is kept after it, never discarded --
        silently dropping a client's instructions would make the same request
        behave differently against the base and the preset in a way the client
        cannot see. Sampler defaults fill only *absent* fields, including the
        alias spellings (``repetition_penalty``, ``max_completion_tokens``):
        an alias the client sent counts as the client having chosen.
        """
        if chat and self.system_prompt:
            messages = payload.get("messages")
            if isinstance(messages, list):
                payload["messages"] = [
                    {"role": "system", "content": self.system_prompt},
                    *messages,
                ]
        # An explicit JSON null means "unset" in OpenAI semantics, so it is
        # treated the same as an absent key: the preset default applies.
        for name in PRESET_SAMPLER_FIELDS:
            value = getattr(self, name)
            if value is not None and payload.get(name) is None:
                payload[name] = value
        if (
            self.repeat_penalty is not None
            and payload.get("repeat_penalty") is None
            and payload.get("repetition_penalty") is None
        ):
            payload["repeat_penalty"] = self.repeat_penalty
        if (
            self.max_tokens is not None
            and payload.get("max_tokens") is None
            and payload.get("max_completion_tokens") is None
        ):
            payload["max_tokens"] = self.max_tokens


class AdapterRecord(BaseModel):
    """A GGUF LoRA adapter tracked in the registry."""

    id: str
    name: str
    path: Path
    size_bytes: int = 0
    base_architecture: str | None = None
    base_model_hint: str | None = None
    publisher: str | None = None
    repo: str | None = None
    n_layer: int | None = None
    rank: int | None = None


class ModelCapabilities(BaseModel):
    vision: bool = False
    embedding: bool = False
    tools: bool = False
    thinking: bool = False
    multi_part: bool = False


# ---------------------------------------------------------------------------
# Registry records
# ---------------------------------------------------------------------------


class ModelRecord(BaseModel):
    """One logical model: a base GGUF (possibly sharded) plus optional mmproj.

    A *virtual* model (``is_virtual``) shares the base file of another record
    but carries its own adapter set/scales, which is how a LoRA combination is
    selectable by name through the OpenAI API.
    """

    id: str
    name: str
    kind: ModelKind = "chat"
    path: Path
    shards: list[Path] = Field(default_factory=list)
    mmproj_path: Path | None = None
    # Recorded at scan time so the planner needs no filesystem I/O to size
    # the projector (and so tests need no multi-hundred-MB fixture files).
    mmproj_bytes: int = 0
    size_bytes: int = 0
    quant: str = "unknown"
    publisher: str | None = None
    repo: str | None = None
    architecture: str = "unknown"
    capabilities: ModelCapabilities = Field(default_factory=ModelCapabilities)
    meta: GgufMeta | None = None
    settings: ModelSettings = Field(default_factory=ModelSettings)
    is_virtual: bool = False
    base_model_id: str | None = None
    #: Request-time preset (system prompt / sampler defaults); virtual only.
    preset: VirtualPreset | None = None
    added_at: float = Field(default_factory=time.time)
    last_used_at: float | None = None
    mtime: float = 0.0
    #: True when the newest scan could not re-read this model's file but the
    #: file is still there, so the record was carried over from the previous
    #: scan rather than dropped. A transient read error (a file mid-write, an
    #: antivirus lock, flaky I/O) must not make a configured model vanish from
    #: a client's catalogue.
    stale: bool = False
    #: Why the record is stale (the parse error), for the GUI/logs.
    stale_reason: str | None = None
    #: An instance a GPU lease created (D91): ``<base>:<n>`` or ``<base>@<tag>``,
    #: a copy of ``base_model_id`` on the lease's cards. Held in memory only
    #: (the lease row persists its spec), never in the virtual-model table,
    #: reachable by its full id only, and gone when its lease ends.
    ephemeral: bool = False
    #: The lease an ephemeral instance belongs to; ``None`` for every other record.
    lease_id: str | None = None

    @property
    def all_files(self) -> list[Path]:
        files = list(self.shards) if self.shards else [self.path]
        if self.mmproj_path is not None:
            files.append(self.mmproj_path)
        return files

    def openai_dict(self) -> dict[str, Any]:
        """The ``GET /v1/models`` entry.

        Keeps OpenAI's required keys and adds a ``studioforge`` block plus the
        LM Studio-ish top-level hints (``type``/``quantization``) that some
        clients display. Extra keys are ignored by the openai client.
        """
        return {
            "id": self.id,
            "object": "model",
            "created": int(self.added_at),
            "owned_by": self.publisher or "studioforge",
            "type": "embeddings" if self.kind == "embedding" else "llm",
            "quantization": self.quant,
            "arch": self.architecture,
            "capabilities": [k for k, v in self.capabilities.model_dump().items() if v],
            "studioforge": {
                "kind": self.kind,
                "vision": self.capabilities.vision,
                "tools": self.capabilities.tools,
                "size_bytes": self.size_bytes,
                "n_ctx_train": self.meta.n_ctx_train if self.meta else None,
                "is_virtual": self.is_virtual,
                "base_model_id": self.base_model_id,
                "adapters": [a.model_dump() for a in self.settings.adapters],
                "pinned": self.settings.pinned,
                "stale": self.stale,
                "preset": (
                    self.preset.model_dump(exclude_none=True) if self.preset is not None else None
                ),
                # D91: an instance a lease created, and the lease it belongs to.
                "ephemeral": self.ephemeral,
                "lease_id": self.lease_id,
            },
        }


# ---------------------------------------------------------------------------
# GPU + planner
# ---------------------------------------------------------------------------


_NVIDIA_FAMILIES: tuple[tuple[tuple[int, int], str], ...] = (
    ((12, 0), "blackwell"),
    ((10, 0), "blackwell"),
    ((9, 0), "hopper"),
    ((8, 9), "ada-lovelace"),
    ((8, 0), "ampere"),
    ((7, 5), "turing"),
    ((7, 0), "volta"),
    ((6, 0), "pascal"),
    ((5, 0), "maxwell"),
    ((3, 0), "kepler"),
)


def _nvidia_family(major: int, minor: int) -> str | None:
    """GFD ``family`` for an NVIDIA compute capability (newest first)."""
    for floor, family in _NVIDIA_FAMILIES:
        if (major, minor) >= floor:
            return family
    return None


_VENDOR_PREFIXES = frozenset({"nvidia", "geforce", "quadro", "amd", "intel", "intel(r)"})


def _class_label(name: str) -> str:
    """``"NVIDIA GeForce RTX 5090"`` -> ``"RTX 5090"``; display only."""
    words = (name or "").split()
    while words and words[0].lower() in _VENDOR_PREFIXES:
        words.pop(0)
    return " ".join(words) or (name or "unknown GPU")


class GpuInfo(BaseModel):
    index: int
    name: str
    total_bytes: int
    free_bytes: int
    used_bytes: int = 0
    utilization_pct: float | None = None
    temperature_c: float | None = None
    compute_capability: tuple[int, int] | None = None
    #: Which GPU API reported this device: ``"cuda"``, ``"rocm"``, ``"vulkan"``
    #: or ``"metal"`` (``None`` for a fake/legacy record, treated as "infer
    #: from the name"). The engine manager picks its archive from this, not
    #: from the product name.
    backend: str | None = None
    #: ``"nvidia"``, ``"amd"``, ``"intel"``, ``"apple"`` or ``None`` (unknown).
    vendor: str | None = None
    #: AMD ISA target as the driver names it (``gfx1100``), never guessed from
    #: the marketing name. Feeds ``-DAMDGPU_TARGETS`` for a source build.
    gfx_target: str | None = None
    #: True when the device has no memory of its own and draws from system RAM
    #: (APUs such as Strix Halo, Apple silicon). The budget formula is the
    #: driver-reported figure with no bonus; see ``core/gpu.py``.
    unified_memory: bool = False
    #: NVML board UUID (``GPU-...``); stable across reboots and re-ordering.
    uuid: str | None = None
    #: ``domain:bus:device.function`` as NVML reports it (``00000000:01:00.0``).
    pci_bus_id: str | None = None
    #: Peak memory bandwidth in GB/s: NVML bus width x max memory clock x 2 / 8
    #: when the driver reports both, else ``None`` (never guessed from the name
    #: here; ``core/throughput.py`` falls back to its nominal table).
    memory_bandwidth_gbps: float | None = None
    #: Driver version as the probe's vendor tool reports it, per device (the
    #: GFD ``driver-version`` label); ``None`` when unknown.
    driver_version: str | None = None

    # -- NVIDIA GPU Feature Discovery vocabulary (WP5b, B.3) ------------------
    # Canonical card facts, all derived from the fields above so a GpuInfo
    # built by any probe (or a test) carries them. Legacy fields stay.

    @computed_field  # type: ignore[prop-decorator]
    @property
    def product(self) -> str:
        """GFD ``product``: the device name the driver reports."""
        return self.name

    @computed_field  # type: ignore[prop-decorator]
    @property
    def memory_mib(self) -> int:
        """GFD ``memory``: total device memory in MiB."""
        return int(self.total_bytes) // (1024 * 1024)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def memory_free_mib(self) -> int:
        return int(self.free_bytes) // (1024 * 1024)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def compute_major(self) -> int | None:
        return self.compute_capability[0] if self.compute_capability else None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def compute_minor(self) -> int | None:
        return self.compute_capability[1] if self.compute_capability else None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def arch(self) -> str | None:
        """``sm_120`` from the compute capability; AMD ``gfx_target``; else ``None``."""
        if self.compute_capability is not None:
            return f"sm_{self.compute_capability[0]}{self.compute_capability[1]}"
        return self.gfx_target or None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def family(self) -> str | None:
        """GFD ``family`` (``blackwell``, ``ada-lovelace``, ``ampere``...) or ``None``."""
        if self.compute_capability is None:
            return None
        return _nvidia_family(*self.compute_capability)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def class_key(self) -> str:
        """Portable grouping key ``<arch>-<GiB>g`` (``sm_120-32g``).

        Never a marketing name: two cards with the same key are interchangeable
        for placement. ``unknown`` stands in for the arch when none is known.
        """
        gib = round(int(self.total_bytes) / (1024**3))
        return f"{self.arch or 'unknown'}-{gib}g"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def class_label(self) -> str:
        """Human label derived from the name (``RTX 5090``); display only."""
        return _class_label(self.name)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def studioforge(self) -> dict[str, Any]:
        """StudioForge's own card facts (no standard exists for these)."""
        return {
            "class_key": self.class_key,
            "memory_bandwidth_gbps": self.memory_bandwidth_gbps,
            "class_label": self.class_label,
        }

    @property
    def cc_str(self) -> str:
        if self.compute_capability is None:
            return "unknown"
        return f"{self.compute_capability[0]}.{self.compute_capability[1]}"

    @property
    def sm_arch(self) -> str:
        """CMake-style arch string, e.g. ``120`` for Blackwell sm_120."""
        if self.compute_capability is None:
            return ""
        return f"{self.compute_capability[0]}{self.compute_capability[1]}"


class VramProcess(BaseModel):
    """A process holding VRAM on one GPU, as reported by NVML.

    Exists so a rejected load can name *who* took the memory. On a box that
    also runs ComfyUI/training jobs, "insufficient VRAM" with no attribution is
    an unactionable message: the numbers are right and the user still cannot
    tell whether to close something or buy something.
    """

    gpu_index: int
    pid: int
    name: str = "unknown"
    used_bytes: int = 0
    #: True when the pid belongs to one of our own llama-server children, so a
    #: rejection can distinguish "your own models" from foreign contention.
    is_ours: bool = False

    def describe(self) -> str:
        return (
            f"{self.used_bytes / GB:.2f} GiB held by {self.name} "
            f"(pid {self.pid}) on CUDA{self.gpu_index}"
        )


class VramEstimate(BaseModel):
    """Breakdown of projected VRAM for one load, in bytes."""

    weights_bytes: int = 0
    kv_bytes: int = 0
    compute_bytes: int = 0
    mmproj_bytes: int = 0
    mmproj_compute_bytes: int = 0
    adapter_bytes: int = 0
    draft_weights_bytes: int = 0
    draft_kv_bytes: int = 0
    cuda_context_bytes: int = 0

    @property
    def total_bytes(self) -> int:
        return (
            self.weights_bytes
            + self.kv_bytes
            + self.compute_bytes
            + self.mmproj_bytes
            + self.mmproj_compute_bytes
            + self.adapter_bytes
            + self.draft_weights_bytes
            + self.draft_kv_bytes
            + self.cuda_context_bytes
        )

    def breakdown_mb(self) -> dict[str, float]:
        data = {k: v / MB for k, v in self.model_dump().items()}
        data["total"] = self.total_bytes / MB
        return data


class LoadPlan(BaseModel):
    """An accepted placement decision. GPU-only: n_gpu_layers is always all."""

    model_id: str
    devices: list[int]
    tensor_split: list[float] | None = None
    #: What ``tensor_split``'s fractions are over (D95). ``"layers"`` (every
    #: plan before D95, and every non-looped model): each card's share of the
    #: model, translated at launch by ``planner.engine_tensor_split``.
    #: ``"engine"``: already llama.cpp's own fractions over the unrolled layers
    #: -- a looped model placed with the whole loop on one card -- and passed
    #: verbatim.
    tensor_split_space: Literal["layers", "engine"] = "layers"
    split_mode: SplitMode = "layer"
    main_gpu: int = 0
    ctx_size: int = 8192
    parallel: int = 1
    kv_cache_type: KvCacheType = "f16"
    kv_cache_type_v: KvCacheType = "f16"
    flash_attn: FlashAttn = "auto"
    estimate: VramEstimate = Field(default_factory=VramEstimate)
    per_gpu_bytes: dict[int, int] = Field(default_factory=dict)
    evict_model_ids: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    #: The ``allowed_devices`` bound this placement was chosen within (D59):
    #: the model's persisted setting narrowed by the request's one-shot, or
    #: ``None`` when nothing bounded it. Kept on the plan because the record
    #: copy that carried the one-shot is discarded after the load, and the
    #: rebalancer (D42) must not relocate the model outside it.
    allowed_devices: list[int] | None = None
    #: What each card offered when this fit was decided (D88): free VRAM minus
    #: the headroom and reservations, plus whatever the eviction or priority
    #: preemption this plan counts on frees there. ``usable - estimate`` is the
    #: margin a fit response reports, and the slot sizer reads its capacity
    #: here so it counts the same eviction credit the fit did. Empty on plans
    #: from before D88.
    usable_bytes_per_gpu: dict[int, int] = Field(default_factory=dict)

    # --- concurrency (DECISIONS.md D17) --------------------------------
    #: Slots the estimator judged this placement could sustain. Equal to
    #: :attr:`parallel` on an automatic plan; on an explicit one it simply
    #: repeats the number the caller pinned, because nothing was estimated.
    max_parallel: int = 1
    #: Which bound produced :attr:`max_parallel`.
    parallel_limited_by: ParallelBound = "explicit"
    #: Context each slot gets. Equal to :attr:`ctx_size` -- ``--ctx-size`` is
    #: the TOTAL across slots (D4), so the child is launched with
    #: ``ctx_per_slot * parallel``. Named separately because "context" means
    #: the per-conversation number to every client, and an API payload that
    #: says only ``ctx_size`` next to ``parallel`` is genuinely ambiguous.
    #: On a shared pool (:attr:`kv_unified`) it is still :attr:`ctx_size`: the
    #: most one conversation may use, which is the whole pool.
    ctx_per_slot: int = 0
    #: The slots share ONE KV pool of :attr:`ctx_size` tokens (D72): launched
    #: as ``--ctx-size ctx_size --parallel N --kv-unified``, so each slot may
    #: use up to ``ctx_size`` and all of them together may not exceed it. The
    #: pool costs what one slot of ``ctx_size`` costs, plus each extra slot's
    #: sliding-window cells and recurrent state. ``False`` -- every plan before
    #: D72 and every load that does not ask -- keeps D4: ``ctx_size`` per slot,
    #: ``ctx_size * parallel`` in all. Set only by a load that asked for it
    #: (``load_recommended(kv_unified=true)``); the per-model
    #: ``settings.kv_unified`` switch keeps its older meaning and leaves this
    #: ``False``.
    kv_unified: bool = False
    #: Bytes of state one token of context costs, at this model's shape, KV
    #: type and :attr:`ctx_per_slot`. The single number every concurrency and
    #: context estimate divides by.
    #:
    #: This is the *effective* cost -- allocated bytes divided by the context
    #: they cover -- not the uniform ``n_layer * n_head_kv * head_dim``
    #: product. The two are identical for an ordinary model and differ by more
    #: than an order of magnitude for the rest: Gemma-4 31B holds a 1024-token
    #: window on five layers in six, so it costs ~80 KB/token against a uniform
    #: 1.9 MB, and Qwen3.5 caches only every fourth layer. It therefore depends
    #: on the context: a sliding window costs the same at 16k as at 262k, so
    #: the per-token average falls as the window grows. See
    #: ``planner.effective_kv_bytes_per_token``.
    kv_bytes_per_token: int = 0

    # --- launch-time feature resolution (DECISIONS.md D38) --------------
    #: What speculative decoding this launch actually asked the engine for::
    #:
    #:     {"type": "draft-mtp", "draft_n_max": 3, "reason": "...", "draft_model_id": None}
    #:
    #: ``None`` until the supervisor resolves it (the planner does not know the
    #: engine's feature list). ``{"type": "none", ...}`` is a real answer and
    #: means drafting was considered and declined, which is a different thing
    #: from "not yet decided" -- the catalog's `speculative` column needs to be
    #: able to tell those apart.
    speculative: dict[str, Any] | None = None
    #: Why :attr:`split_mode` is not what was asked for, if it is not. Set by
    #: the supervisor when ``auto`` (or an ineligible ``tensor``) is downgraded
    #: to ``layer``; also appended to :attr:`notes`.
    split_mode_reason: str | None = None
    #: How good this placement is, judged structurally at plan time:
    #: ``"optimal"`` (one card, or a same-generation split) or ``"degraded"``
    #: (a split across mixed compute generations -- measured ~half generation
    #: speed on this rig's 5090+3090 splits). ``None`` on plans from before
    #: the field existed. A ranking, not a promise: the benchmark history is
    #: the measured truth.
    placement_tier: Literal["optimal", "degraded"] | None = None

    @property
    def fits_single_gpu(self) -> bool:
        return len(self.devices) == 1

    @property
    def ctx_total(self) -> int:
        """What actually reaches ``--ctx-size``: per-slot context x slots (D4),
        or the pool itself when the slots share one (D72)."""
        if self.kv_unified:
            return max(1, self.ctx_size)
        return max(1, self.ctx_size) * max(1, self.parallel)


class LoadRejected(BaseModel):
    """A refusal to load, with the numbers and actionable next steps.

    Because there is no CPU fallback, a rejection is terminal for the current
    settings -- so it must always carry something the user can *do*.
    """

    model_id: str
    reason: str
    estimate: VramEstimate = Field(default_factory=VramEstimate)
    required_bytes: int = 0
    available_bytes: int = 0
    per_gpu_free: dict[int, int] = Field(default_factory=dict)
    max_ctx_that_fits: int | None = None
    #: When an explicit ``parallel`` above 1 was refused: the largest slot
    #: count that DOES fit at the requested context, or ``None`` if not even
    #: one does. The window outranks the second slot (D22), so this is the
    #: first lever an agent should reach for.
    max_parallel_that_fits: int | None = None
    suggestions: list[str] = Field(default_factory=list)
    #: Planner notes that also apply to a refusal (e.g. "you asked for more
    #: context than this model was trained for"). Same field name and meaning
    #: as :attr:`LoadPlan.notes` so the GUI renders both the same way.
    notes: list[str] = Field(default_factory=list)
    #: Processes holding VRAM when the refusal was computed. Empty when NVML
    #: cannot enumerate them (containers, WSL, older drivers).
    vram_holders: list[VramProcess] = Field(default_factory=list)
    #: ``[{"model_id": ..., "active_requests": N}]`` -- models the eviction
    #: ladder skipped because they are serving somebody (D36). This is the
    #: difference between "the box is full" and "the box is busy": the first
    #: needs a smaller load, the second needs a wait, and only the second has a
    #: ``retry_after_s``.
    busy_models: list[dict[str, Any]] = Field(default_factory=list)
    #: Seconds worth waiting before retrying, when a *busy* model is what stood
    #: in the way. ``None`` for every other refusal, because "try again later"
    #: is bad advice when nothing is going to change.
    retry_after_s: float | None = None
    #: Stable machine code for WHY this refusal happened, when the cause is
    #: structural rather than arithmetic. ``None`` means the ordinary "it does
    #: not fit" refusal, which the 507's own ``insufficient_vram`` already
    #: names. ``"gpu_leased"`` when a D43 lease is the cause -- the box has the
    #: VRAM, somebody else has the promise, and those need opposite client
    #: responses (D53).
    reason_code: str | None = None
    #: ``lease_view`` projections of every lease standing in the way, so a
    #: client can back off against a fact (``expires_at``, ``retry_after_s``)
    #: instead of substring-matching prose.
    leases: list[dict[str, Any]] = Field(default_factory=list)

    def largest_term(self) -> tuple[str, int] | None:
        """The estimate term that dominates the bill, named.

        A refusal has to say *which* number blew the budget, not only that one
        did: "the KV cache at 41.5 GiB" sends the caller to the context knob,
        "the model weights at 73 GiB" to a smaller quant. ``None`` when nothing
        was estimated (a lease refusal, D53).
        """
        est = self.estimate
        terms = [
            ("model weights", est.weights_bytes),
            ("KV cache", est.kv_bytes),
            ("compute buffers", est.compute_bytes),
            ("vision projector", est.mmproj_bytes + est.mmproj_compute_bytes),
            ("adapters", est.adapter_bytes),
            ("draft model", est.draft_weights_bytes + est.draft_kv_bytes),
            ("CUDA contexts", est.cuda_context_bytes),
        ]
        label, size = max(terms, key=lambda term: term[1])
        return (label, size) if size > 0 else None

    def message(self) -> str:
        text = f"Cannot load '{self.model_id}' entirely in VRAM: "
        # A lease refusal has no arithmetic behind it: nothing was estimated,
        # because the cards were never on offer. Rendering the zeros anyway
        # said "needs 0.00 GiB, 0.00 GiB usable", which reads as a sizing bug
        # and buries the real reason (D53).
        if self.required_bytes or self.available_bytes:
            text += (
                f"needs {self.required_bytes / GB:.2f} GiB, "
                f"{self.available_bytes / GB:.2f} GiB usable"
            )
            # Name the shortfall and the term that caused it: a caller can act
            # on "short by 6.3 GiB, the KV cache is 41.5 GiB of it" and cannot
            # act on two totals.
            shortfall = self.required_bytes - self.available_bytes
            term = self.largest_term()
            if shortfall > 0:
                text += f" (short by {shortfall / GB:.2f} GiB"
                if term is not None:
                    text += f"; the largest term is the {term[0]} at {term[1] / GB:.2f} GiB"
                text += ")"
            text += ". "
        text += self.reason
        if self.suggestions:
            text += " Suggestions: " + "; ".join(self.suggestions)
        return text


PlanResult = LoadPlan | LoadRejected


# ---------------------------------------------------------------------------
# Running instances
# ---------------------------------------------------------------------------


class EffectiveLaunch(BaseModel):
    """What the child is REALLY running with (D54).

    Parsed from the child's final argv -- last occurrence wins, exactly as
    llama.cpp reads a repeated flag -- with the engine's documented defaults
    filled in for anything the argv does not mention. It exists because a
    saved per-model setting of ``null`` means "inherit", and a client read it
    as "off": SPEC A1 asked for prefix caching to be "enabled" on a launch that
    already carried ``--cache-reuse 256 --cache-ram 32603
    --slot-prompt-similarity 0.3`` and continuous batching. ``sources`` says,
    per field, whether the value came from the argv (settings, config, plan and
    ``extra_flags`` alike -- the argv is the only thing the engine sees) or is
    the engine's own default.
    """

    #: Server-wide prompt caching (``--cache-prompt``). The longest-common-
    #: prefix reuse path needs nothing else to be on.
    cache_prompt: bool = True
    #: ``--cache-reuse``: minimum chunk length reused by KV shifting AFTER the
    #: point of divergence. 0 = chunk reuse off; the prefix path is still on.
    cache_reuse: int = 0
    #: ``--cache-ram`` in MiB; ``None`` when the engine has no such flag,
    #: 0 = off, -1 = unlimited.
    cache_ram_mib: int | None = None
    #: Idle slots are snapshotted into the host cache when a new task lands.
    #: Reported False whenever ``cache_ram_mib`` is 0 or absent -- the engine
    #: disables it without a host cache to save into.
    cache_idle_slots: bool = True
    cont_batching: bool = True
    kv_unified: bool = False
    #: ``--slot-prompt-similarity``; 0.0 = no prefix-aware slot routing.
    slot_prompt_similarity: float = 0.10
    parallel: int = 1
    ctx_per_slot: int = 0
    ctx_total: int = 0
    batch_size: int = 2048
    ubatch_size: int = 512
    ctx_checkpoints: int | None = None
    checkpoint_min_step: int | None = None
    #: Where the two checkpoint values came from (D72), finer than
    #: :attr:`sources`: ``"model"`` (the per-model setting), ``"auto"`` (the
    #: automatic default for a sliding-window or hybrid model), ``"extra_flags"``
    #: (a hand-written flag won), or ``"engine_default"`` (nothing was passed).
    checkpoint_sources: dict[str, str] = Field(default_factory=dict)
    #: The child was started with ``LLAMA_SERVER_SLOTS_DEBUG`` set (D72): its log
    #: names the tokens at every prompt divergence -- conversation text.
    slots_debug: bool = False
    spec_type: str = "none"
    flash_attn: str = "auto"
    # --- the GPU-only policy, as launched (2026-09-09 review) ----------------
    #: ``--n-gpu-layers`` as launched. StudioForge always passes ``999``; any
    #: other value means an operator flag or an inherited ``LLAMA_ARG_*``
    #: variable won the argument. ``None`` until the argv has been parsed.
    n_gpu_layers: str | None = None
    #: ``--fit`` as launched; StudioForge always passes ``off``.
    fit: str | None = None
    #: ``--device`` as launched (``CUDA0,CUDA1``); ``none`` is the whole model
    #: on the CPU.
    device: str | None = None
    split_mode: str | None = None
    #: ``--load-mode`` when the engine has the flag; ``None`` = engine default.
    load_mode: str | None = None
    #: ``--kv-offload``: ``False`` means the KV cache lives in host RAM.
    kv_offload: bool = True
    #: Every launched flag (or inherited variable) that contradicts the
    #: GPU-only policy, named -- ``["--cpu-moe", "--device none"]``. Empty on
    #: every launch StudioForge composes itself; non-empty is a bug report.
    policy_violations: list[str] = Field(default_factory=list)
    #: field -> ``"argv"`` | ``"engine_default"``.
    sources: dict[str, str] = Field(default_factory=dict)
    #: Saved settings the child cannot see -- e.g. ``cont_batching: false`` on
    #: an engine that has no ``--no-cont-batching``. Empty when every setting
    #: reached the argv. The load also logs ``setting_inert`` for each.
    inert: list[str] = Field(default_factory=list)
    #: One human line for the Dashboard and MCP, e.g. "prefix cache on (reuse
    #: 256, host 32603 MiB, routing 0.3), continuous batching on, 3 slots x
    #: 131072, partitioned KV, spec draft-mtp".
    summary: str = ""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def gpu_only(self) -> bool:
        """True when nothing in the final argv or environment offloads to CPU.

        A computed field, not a bare property (D61; the 2026-09-09 review's
        finding 4): ``model_dump()`` is what ``GET /api/status``,
        ``GET /api/models`` and ``introspect`` return for ``effective``, and a
        bare property is invisible to it -- so the surfaces ENGINE-FEATURES.md
        documents as carrying ``gpu_only`` carried only ``policy_violations``,
        and only ``compact()`` (MCP, ``/v1/models``) had the one-word answer.
        Derived on every dump, never read as input: a dump fed back to the
        constructor is ignored on this key, as any extra key is.
        """
        return not self.policy_violations

    def compact(self) -> dict[str, Any]:
        """The subset an agent needs to answer "is the prompt cache on?"."""
        return {
            "summary": self.summary,
            "gpu_only": self.gpu_only,
            "policy_violations": list(self.policy_violations),
            "cache_prompt": self.cache_prompt,
            "cache_reuse": self.cache_reuse,
            "cache_ram_mib": self.cache_ram_mib,
            "cont_batching": self.cont_batching,
            "kv_unified": self.kv_unified,
            "slot_prompt_similarity": self.slot_prompt_similarity,
            "parallel": self.parallel,
            "ctx_per_slot": self.ctx_per_slot,
            "spec_type": self.spec_type,
            "inert": list(self.inert),
        }


class InFlightRequest(BaseModel):
    """One inference request in flight against an instance (D70, S6).

    ``active_requests`` is a bare count: it says six streams are running and
    nothing about whether they are two-second calls or forty-minute stories,
    or whose they are -- which is what a bench that wants to wait politely,
    and the log line that names who cut them, both need. ``client`` is the
    ``X-SF-Client`` label when the caller sent one, else its peer address,
    else ``None`` for an in-process caller.
    """

    id: str
    started_at: float
    client: str | None = None
    #: Its class, while a broker decides (D112): what may cut it. Not part of any answer.
    priority: int | None = Field(default=None, exclude=True)
    #: ... and its tenant, for the same purpose.
    tenant: str | None = Field(default=None, exclude=True)


class InstanceInfo(BaseModel):
    """Public view of a loaded llama-server child."""

    model_id: str
    state: InstanceState
    port: int | None = None
    pid: int | None = None
    engine_tag: str | None = None
    #: The build this child was ACTUALLY launched with. ``engine_tag`` above is
    #: the per-model pin *request*, and it is ``None`` for almost every load
    #: because "whatever is active" is what almost every load asks for -- so on
    #: 2026-08-30 a log review trying to answer "is this resident already on the
    #: engine I just activated?" found every ``model_ready`` line saying
    #: ``engine_tag=None`` and could not tell. Nothing could, which is why
    #: "activate + reload" reloaded every child unconditionally and a
    #: double-clicked button reloaded them all twice (D50). Filled at spawn from
    #: the engine the binary was resolved out of; ``None`` only when the engine
    #: could not be identified at all, which every reader must treat as "cannot
    #: prove this child is current" rather than as a match.
    resolved_engine_tag: str | None = None
    #: Why that build (D98): ``default``, ``pin`` (the model's own setting),
    #: ``rule`` (the owner's rule) or ``automatic`` (the default build does not
    #: include the model's architecture and this one does). ``None`` for a child
    #: started without an engine library to ask.
    engine_source: str | None = None
    #: Monotonic launch counter, stamped by the supervisor when this child was
    #: deliberately started. It exists so a forced reload that spent minutes
    #: queued behind an *identical* forced reload can prove the child serving
    #: now is NEWER than its own request -- i.e. that somebody already did the
    #: restart it was about to do -- and fold instead of restarting a child that
    #: is seconds old (D50). A crash relaunch deliberately does not bump it: a
    #: reload queued behind a crash is a human asking for a clean child, and the
    #: relaunch was not what they asked for.
    spawn_seq: int = 0
    #: MiB of host RAM this child was granted for its ``--cache-ram`` prompt
    #: cache, or ``None`` when the engine has no such flag. Recorded because
    #: under ``cache_ram_mb: "auto"`` the grant comes out of a machine-wide pool
    #: (D50) -- before that, N residents each promised 25% of system RAM and the
    #: "this cache can never be the reason the box swaps" claim only held for
    #: one of them -- and a pool nobody can see the shares of is unauditable.
    cache_ram_mib: int | None = None
    #: The resolved launch settings, parsed from the argv the child was
    #: really started with (D54). ``None`` until the spawn has built that
    #: argv. Read this, not ``settings``, to answer "is X on for this child":
    #: a ``null`` setting inherits, and inherit is not off.
    effective: EffectiveLaunch | None = None
    #: That argv, redacted: every absolute path is reduced to its basename
    #: and the value after ``--api-key`` / ``--api-key-file`` /
    #: ``--ssl-key-file`` (which ``extra_flags`` could carry) is replaced.
    #: The exact command line lived only in the child's log file before this.
    launch_args: list[str] | None = None
    plan: LoadPlan | None = None
    started_at: float | None = None
    last_activity_at: float | None = None
    ttl_s: int | None = None
    active_requests: int = 0
    total_requests: int = 0
    #: WHO asked for this load: ``"mcp:load_model"``, ``"jit:/v1/chat/completions"``,
    #: ``"gui"``, ``"autoload"``, ``"benchmark"``... On a box several clients
    #: share, "a 262144-token model appeared on three GPUs" is not a diagnosable
    #: event without a requester, and the 2026-08-19 log review could not tell
    #: an OpenClaw load from the GUI's (D36).
    loaded_by: str | None = None
    #: The client label behind ``loaded_by`` (D70, X2): the ``X-SF-Client``
    #: header the loading request carried, else its peer address, else
    #: ``None`` -- an MCP tool, the GUI or the reconciler. ``loaded_by`` keeps
    #: its route literal in front (``jit:/v1/chat/completions (clawchat)``),
    #: so a reader matching on the prefix is unaffected; this is the label
    #: alone for the readers that want it without parsing.
    loaded_by_client: str | None = None
    #: The requests in flight right now, oldest first (D70, S6): ``id``,
    #: ``started_at`` and ``client``. A bounded window beside the unbounded
    #: ``active_requests`` count -- never longer than the count, capped at
    #: ``supervisor.IN_FLIGHT_RECORDS_MAX`` -- and every record leaves when its
    #: request ends, however it ends.
    in_flight: list[InFlightRequest] = Field(default_factory=list)
    #: Load-priority tier (D46): 1 = the active chat model, 2 = a dispatched
    #: agent, 3 = background. Lower outranks higher when models compete for
    #: VRAM; a load that never said is background, so every pre-D46 instance
    #: behaves exactly as it always did.
    priority: int = 3
    restarts: int = 0
    last_error: str | None = None
    log_path: Path | None = None
    last_tokens_per_second: float | None = None
    #: The resolved speculative-decoding block for this child, mirroring
    #: :attr:`LoadPlan.speculative`. Carried on the instance too because that is
    #: what the Dashboard and ``GET /api/models`` render, and "is this model
    #: drafting?" is not answerable from ``/props`` -- the truthful runtime
    #: signals are ``/slots[].speculative`` (configured) and
    #: ``timings.draft_n`` / ``draft_n_accepted`` (actually working). See
    #: DECISIONS.md D38.
    speculative: dict[str, Any] | None = None

    @property
    def ttl_remaining_s(self) -> float | None:
        """Seconds until idle-unload, or None when pinned/not applicable."""
        if not self.ttl_s or self.state != "ready":
            return None
        if self.active_requests > 0:
            return float(self.ttl_s)
        last = self.last_activity_at or self.started_at
        if last is None:
            return None
        return max(0.0, self.ttl_s - (time.time() - last))


class EngineInfo(BaseModel):
    tag: str
    path: Path
    server_binary: Path
    variant: str = "unknown"  # e.g. "cuda-13.3", "source-local"
    version_string: str | None = None
    smoke_tested: bool = False
    smoke_tested_at: float | None = None
    active: bool = False
    installed_at: float = Field(default_factory=time.time)
    flags: list[str] = Field(default_factory=list)
    build_log: Path | None = None
    #: GPU API this build targets: ``cuda``, ``rocm``, ``vulkan``, ``metal`` or
    #: ``""`` when it cannot be told (a hand-placed directory with no ggml
    #: backend library).
    backend: str = ""
    #: Archive checksum verdict. ``True``: the downloaded archive matched a
    #: published SHA-256. ``False``: no checksum was published (or the build is
    #: a local source build) so the archive was installed unverified, with a
    #: warning. ``None``: installed before verification existed (legacy).
    verified: bool | None = None
    #: Where the expected digest came from (``github-digest``,
    #: ``sha256-sidecar``, ``sha256sums``) or why none was available.
    verified_by: str = ""
    #: Smoke-test outcome: ``passed``, ``partial`` (``--version`` only, no
    #: model for a micro-load), ``failed`` or ``not_run``.
    smoke_result: str = "not_run"
    #: Warnings recorded at install time (e.g. "installed WITHOUT checksum").
    warnings: list[str] = Field(default_factory=list)
    #: SHA-256 of the archive that was installed (``None`` for a source build or
    #: a legacy install).
    archive_sha256: str | None = None


class LeaseInstance(BaseModel):
    """One model instance a GPU lease holds (D91): a copy of a model on the lease's cards.

    Stored WITH its lease (``gpu_leases.instances_json``, migration 012) so a
    restart brings it back: the record is rebuilt unloaded, and the first
    request loads it with exactly ``loaded_spec`` -- the devices, context,
    slots and KV it last ran with -- never the default context ladder.

    ``id`` is the string a client puts in ``model``: ``<base>:<n>`` (LM Studio's
    instance identifier, numbered from 2 and never reused while the server runs) or
    ``<base>@<tag>`` when the client asked for a tag. ``launch`` holds only the
    keys a client may change (``ctx_size``, ``parallel``, ``min_slots``,
    ``max_slots``, ``kv_cache_type``, ``kv_cache_type_v``); everything else is
    the base's settings, copied. ``origin`` says why it exists: ``requested``
    (the lease's ``instances[]``) or ``second_holder`` (the lease or a load
    named a model another holder already held, so the server made a copy
    rather than move, reload or unload theirs).
    """

    id: str
    base_model_id: str
    devices: list[int]
    tag: str | None = None
    launch: dict[str, Any] = Field(default_factory=dict)
    load: bool = True
    origin: Literal["requested", "second_holder"] = "requested"
    created_at: float = Field(default_factory=time.time)
    #: The shape it last ACTUALLY loaded with: ``devices``, ``ctx_per_slot``,
    #: ``parallel``, ``kv_cache_type``, ``kv_cache_type_v``, ``kv_unified``,
    #: ``engine_tag``. ``None`` until its first load.
    loaded_spec: dict[str, Any] | None = None


class LeaseNeeds(BaseModel):
    """What the holder of a lease said it needs (D116), so that other cards can be found for it."""

    # No JSON has a word for infinity: one in a stored row would break every reply that shows it.
    model_config = ConfigDict(allow_inf_nan=False)

    #: GiB free per card, as asked for (``min_free_gib``).
    min_free_gib: float | None = None
    #: Card classes the program can run on; empty: any.
    class_keys: list[str] = Field(default_factory=list)
    #: System memory the program will use, in GiB.
    host_memory_gib: float | None = None
    #: When it expects to be done, in Unix seconds. Shown and planned with, never enforced.
    expected_end_at: float | None = None


class GpuLease(BaseModel):
    """A claim on specific CUDA devices that the planner honours (D43).

    Only the models in ``model_ids`` may be planned onto ``devices`` while the
    lease stands; an empty ``model_ids`` means *nobody* may -- the cards are
    held for something outside this server (a ComfyUI run, a training job).
    ``idle_ttl_s`` is the safety net: a lease nobody has touched for that long
    is released by the sweep, so a crashed benchmark or a forgotten reservation
    cannot hold a card forever. ``None`` means held until released.
    """

    id: str
    devices: list[int]
    holder: str
    model_ids: list[str] = Field(default_factory=list)
    reason: str = ""
    created_at: float
    last_activity_at: float
    idle_ttl_s: float | None = 3600.0
    #: The D46 tier of the CLAIM (D56): 1 chat, 2 dispatched agent, 3
    #: background -- the default, so a lease that never said behaves exactly
    #: as before the field existed. A strictly better class may ASK a lease
    #: that registered ``vacate_url`` to leave; it never takes the cards.
    priority: int = 3
    #: Holder-registered endpoint the server POSTs to when a better class
    #: wants these cards. ``None`` = this holder cannot be asked.
    vacate_url: str | None = None
    #: Bearer the holder minted, sent back only in the vacate request's
    #: ``X-SF-Vacate-Token`` header. Excluded from every dump and repr on
    #: purpose: a token in ``/api/leases`` is a token on the LAN.
    vacate_token: str | None = Field(default=None, exclude=True, repr=False)
    #: Set when a vacate was sent; the window ends at ``vacate_deadline``.
    vacate_requested_at: float | None = None
    vacate_requested_by: str | None = None
    vacate_deadline: float | None = None
    #: When the holder may be asked again after a window that lapsed, or one
    #: that could not be delivered (D56): stamped by the book, never derived
    #: from the deadline alone, because an undeliverable ask collapses the
    #: deadline to "now" and the quiet period must still be a full window.
    vacate_reask_at: float | None = None
    #: What became of the one vacate POST: ``None`` (never asked), ``pending``
    #: (spawned, no answer yet), ``delivered`` (any 2xx) or ``failed`` (a
    #: transport error, a timeout, a redirect or a non-2xx). A failed delivery
    #: ends the window at once: the asker is told ``undeliverable`` on its next
    #: re-ask instead of waiting the whole window for a holder that never heard.
    vacate_delivery: str | None = None
    #: The HTTP status or the exception's CLASS NAME behind ``vacate_delivery``.
    #: Never the exception text, which can quote the header (D6).
    vacate_delivery_status: str | None = None
    #: The free cards named in the last vacate request (D116), each as it was then:
    #: ``{index, class_key, free_gib}``.
    vacate_move_to: list[dict[str, Any]] = Field(default_factory=list, exclude=True)
    #: ``None``: the holder said nothing about it. :func:`lease_view` shows it when it did.
    needs: LeaseNeeds | None = Field(default=None, exclude=True)
    #: When this lease was re-entered from the registry after a restart (D61),
    #: else ``None``. Surfaced so a reader can tell a lease the running server
    #: granted from one it inherited -- whose holder may not have been heard
    #: from since the restart, though the idle TTL still bounds that.
    restored_at: float | None = None
    #: The peer address the lease was registered from over HTTP, when it was
    #: (D55). Proof of holdership for the open unload routes: the caller that
    #: took the lease is the caller that may take its models down. Excluded
    #: from every dump -- a LAN peer's address is nobody else's business and
    #: not part of the lease contract.
    holder_peer: str | None = Field(default=None, exclude=True, repr=False)
    #: The scoped key that took the lease (``key:<id>``), when one did. The
    #: tenant protocol is open to ``inference`` keys (2.0.1), so this is what
    #: keeps one tenant's key from renewing or releasing another tenant's
    #: lease: a non-admin key may touch only a lease it created. ``None`` (an
    #: owner or local caller, or a lease from before this field) means only an
    #: ``admin`` caller may touch it. Excluded from every dump.
    holder_key: str | None = Field(default=None, exclude=True, repr=False)
    #: The ``X-SF-Client`` label the lease was taken with (D91, migration 013),
    #: when it differs from nothing: a holder that leases as ``openclaw`` and
    #: labels its requests ``openclaw-main`` is that holder by this exact label.
    #: ``None`` for a lease taken without one, or restored from an older row.
    #: Excluded from every dump, like ``holder_peer``.
    holder_label: str | None = Field(default=None, exclude=True, repr=False)
    #: The instances this lease created (D91). Each id is also in
    #: ``model_ids``, so the planner, the eviction ladders and the release
    #: treat it as the lease's own model.
    instances: list[LeaseInstance] = Field(default_factory=list)

    @property
    def idle_s(self) -> float:
        return max(0.0, time.time() - self.last_activity_at)

    def vacating(self, now: float | None = None) -> bool:
        """Inside an open vacate window: asked to leave, deadline not yet passed."""
        if self.vacate_deadline is None:
            return False
        stamp = time.time() if now is None else now
        return stamp < self.vacate_deadline

    @property
    def expires_at(self) -> float | None:
        if self.idle_ttl_s is None:
            return None
        return self.last_activity_at + self.idle_ttl_s


class ServerStatus(BaseModel):
    version: str
    uptime_s: float
    gpus: list[GpuInfo]
    system_ram_total_bytes: int = 0
    system_ram_used_bytes: int = 0
    loaded: list[InstanceInfo] = Field(default_factory=list)
    model_count: int = 0
    #: Every process NVML reports as holding VRAM, ours and foreign alike, so
    #: contention with (say) a ComfyUI run on the same box is visible before a
    #: load is attempted rather than only after it is refused.
    vram_processes: list[VramProcess] = Field(default_factory=list)
    engine: EngineInfo | None = None
    queue_depth: int = 0
    active_downloads: int = 0
    draining: bool = False
    #: Standing GPU leases (D43): which cards are held, by whom, for which
    #: models, and when the sweep will release an idle one.
    leases: list[GpuLease] = Field(default_factory=list)


# Resolve forward references (ModelSettings <-> AdapterAttachment).
ModelSettings.model_rebuild()
ModelRecord.model_rebuild()
