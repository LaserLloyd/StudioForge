"""VRAM planner and memory guard.

**GPU-only, always.** ``n_gpu_layers`` is unconditionally "all layers"; the
planner's job is not deciding *how much* goes to GPU but *whether it fits and
where*. There is no CPU-offload path anywhere in this module (or the codebase)
and none should be added -- a partially-offloaded model is exactly the silent
degradation this project exists to avoid.

The estimate is deliberately explicit about being an estimate: every load
records predicted-vs-actual through :meth:`Planner.observe`, and
:func:`suggest_overhead_fraction` turns that history into a tuned fudge factor.

Two feedback loops read that history, and they must not be confused (D63):

* **D51, per configuration.** The next plan of the *same* model at the same
  context, slots, cache types and device count is sized from what it measured
  last time: the formula's weights as they are, plus :data:`OBS_SAFETY` on
  everything the measurement holds above them (D76). A plan corrected that
  way is expected to land under its own estimate on every repeat by
  ``(OBS_SAFETY - 1) * (measured - weights)`` -- a few percent for a model
  whose weights dominate, at most ``1 - 1/OBS_SAFETY`` (9.1%) when the
  measurement is below the weights and the whole total carries the margin.
  That is the safety band, not an error, and :meth:`Planner.observe` never
  warns about it.
* **Calibration, global.** ``compute_overhead_fraction`` is tuned once per
  process from the FORMULA's misses. So every observation carries the formula
  estimate the plan started from -- its ``predicted_bytes`` and
  ``weights_bytes`` are the formula's, and ``per_gpu_planned["formula"]``
  says so and adds the overhead fraction it was computed with and the total
  the plan really reserved -- whether or not D51 then moved the plan. The
  planner's error is always formula-vs-actual; a corrected plan additionally
  reports corrected-vs-actual as its *margin*. The calibrator can lower the
  fraction as well as raise it (:func:`suggest_overhead_fraction`, bounded
  per boot by :data:`CALIBRATION_MAX_STEP_DOWN`), and every row's "need" is
  absolute (the fraction that would have made the formula meet the
  measurement), so the same rows give the same answer on every boot.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from studioforge.config import Config, FlashAttn, KvCacheType, QuantAffinity, SplitMode
from studioforge.core.gguf import is_mtp_draft
from studioforge.core.gpu import vram_processes
from studioforge.core.kv_sensitivity import KV_QUALITY_LADDER
from studioforge.core.leases import LeaseBook, lease_view
from studioforge.core.priority import PRIORITY_BACKGROUND
from studioforge.logging import first_time, get_logger
from studioforge.types import (
    GB,
    MB,
    AdapterRecord,
    GpuInfo,
    InstanceInfo,
    LoadPlan,
    LoadRejected,
    ModelRecord,
    PlanResult,
    VramEstimate,
    VramProcess,
)

if TYPE_CHECKING:
    from studioforge.core.gpu import GpuProbe

log = get_logger(__name__)

# Bytes per element for each KV cache type, straight from ggml's block layouts.
# The quantized entries are fractional because they store a whole block of 32
# elements in a fixed number of bytes (e.g. q8_0 = 34 bytes per 32 values).
KV_BYTES_PER_ELEMENT: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q5_1": 24.0 / 32.0,
    "q5_0": 22.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "q4_0": 18.0 / 32.0,
}

# Ordered cheapest-context-first, for the "try a smaller KV cache" suggestion.
#: q5_1/q5_0/q4_1 are deliberately absent: the prebuilt CUDA engines are not
#: built with GGML_CUDA_FA_ALL_QUANTS, so flash attention cannot run those KV
#: types. With --flash-attn on, llama.cpp silently places attention on the CPU
#: -- which would break the GPU-only promise without failing loudly. Only types
#: this engine can actually run in VRAM belong here.
KV_DOWNGRADE_ORDER: tuple[KvCacheType, ...] = ("f16", "q8_0", "q4_0")

#: How long a caller is told to wait when a *busy* model is what blocked a
#: load. Long enough that an ordinary agent turn has finished, short enough that
#: a retry loop is not a stall. It is advice attached to a refusal, never a
#: sleep this process takes.
BUSY_RETRY_AFTER_S = 15.0

#: A load whose measured footprint differs from the FORMULA's estimate by more
#: than this many percent is a WARNING naming both numbers and the estimate's
#: breakdown (2026-09-09 review). D51 already corrects the *next* plan of the
#: same configuration from the measurement; the warning exists because a
#: persistent miss means a term the formula does not model, and that is a bug
#: to fix in the formula, not to keep absorbing from history.
#:
#: It is the formula's error that is measured, never a corrected plan's (D63):
#: a plan D51 sized from the last measurement plus its :data:`OBS_SAFETY`
#: margin lands under its own total on every repeat by construction (up to
#: 9.1%; less since D76 held the weights out of the margin), and 12 of 12
#: repeat loads on the reference rig were "warned" at exactly -9.1% before the
#: distinction existed. A corrected plan's formula error is still recorded
#: (:meth:`Planner.last_observation` says ``corrected: true``); the only
#: warning a corrected plan can earn is the child holding MORE than even the
#: corrected total by this bar, which is the direction the band exists for.
PREDICTION_ERROR_WARN_PCT = 5.0

#: The bar for an OVER-estimate, where the child holds less than the formula
#: said. It is wider than the bar for an under-estimate on purpose (D69 §6).
#: An over-estimate costs headroom, never an OOM, and up to
#: ``1 - 1/OBS_SAFETY`` (9.1%) of headroom is what D51 reserves deliberately
#: on a corrected plan: a formula that far over already sits where a measured
#: plan would put the load. With one bar, that band was also a trap.
#: :func:`observed_correction` makes no correction when the factor lands
#: within :data:`OBS_NOOP_TOLERANCE` of 1, which under the whole-total rule is
#: every over-estimate between 8.6% and 9.5%, so a model in that band was
#: warned on EVERY load and could never be corrected: 52 warnings between
#: 2026-09-13 and 09-22 (Hy-MT2 at -8.9%, Precog-123B -9.2%, Dark-Scarlett
#: Q5_K_M -9.1%, Orion-26B -9.4%). Since D76 holds the weights out of the
#: margin, that uncorrectable band sits at ``(1 - w/F)`` of the old one for a
#: weights share ``w/F`` -- closer to zero, never past its far edge. 10% covers
#: it either way. ``test_planner_prediction_error.py`` pins it against
#: ``OBS_SAFETY`` and ``OBS_NOOP_TOLERANCE`` across weight shares, so the three
#: constants cannot drift apart. An under-estimate, the direction that OOMs,
#: keeps the 5% bar and stays loud.
PREDICTION_OVER_ESTIMATE_WARN_PCT = 10.0

# Context sizes we are willing to suggest as a fallback, descending.
_CTX_LADDER = (
    262144,
    131072,
    98304,
    65536,
    49152,
    32768,
    24576,
    16384,
    12288,
    8192,
    6144,
    4096,
    3072,
    2048,
    1024,
    512,
)


#: Context preferred for a *thinking* model that has no explicit ``ctx_size``.
#: A reasoning model spends its budget thinking before it answers, so the
#: ordinary 8192 default truncates the chain of thought and the visible answer
#: with it -- the failure looks like a model that stops mid-sentence, not like
#: a context that is too small. Always clamped to the model's trained window
#: and to what actually fits; overridden by any explicit per-model ``ctx_size``.
#: Overridable via ``models.thinking_default_ctx``; this is the fallback for
#: a config object that predates the field.
THINKING_DEFAULT_CTX = 32768


class PlannerError(Exception):
    """Raised only for programmer error (e.g. a model with no metadata)."""


def kv_bytes_per_element(kv_type: str) -> float:
    try:
        return KV_BYTES_PER_ELEMENT[kv_type]
    except KeyError:
        pass
    if kv_type == "auto":
        # "auto" asks for the quality ladder (:meth:`Planner._kv_options`); it
        # is not a cache type. A caller that sizes it without fanning it out
        # -- the download-fit preview passes models.default_kv_cache_type
        # straight through -- gets the ladder's first rung, f16, silently: the
        # most expensive rung, so the answer can only err toward refusing.
        # It used to be the WARNING below, 54 times since 2026-09-13 (D69 §14).
        return KV_BYTES_PER_ELEMENT["f16"]
    # Unknown/new cache type: assume f16 rather than guessing low, because
    # under-estimating the KV cache is what produces an OOM at load. Once per
    # type per process at WARNING: every rung of every placement asks again,
    # and the repeats say nothing the first line did not.
    emit = log.warning if first_time("kv_cache_type", kv_type) else log.debug
    emit("unknown kv cache type, assuming f16", kv_cache_type=kv_type)
    return 2.0


#: llama.cpp sizes the sliding-window cache as
#: ``GGML_PAD(min(full_ctx, n_swa * n_seq_max + n_ubatch), 256)``
#: (llama-kv-cache-iswa.cpp). A flat multiplier was wrong in the dangerous
#: direction: at window=1024 it gave 1280 cells against a real 1536, and it
#: ignored ``parallel`` entirely -- 3.6x under at 4 slots. Under-estimating KV
#: is an OOM at load, so this mirrors the real formula instead.
SWA_CELL_ALIGN = 256
DEFAULT_UBATCH = 512

#: Slot count above which the automatic ``-ub`` raise applies. The same "many
#: slots" line the batch size uses (supervisor.BATCH_SIZE_MANY_SLOTS): a
#: single-stream or lightly-concurrent load keeps the engine's 512 and stays
#: byte-identical, while a heavy concurrent prefill gets the larger micro-batch
#: that D38 §5 measured as faster.
UBATCH_MANY_SLOTS_THRESHOLD = 4


def effective_ubatch(
    *,
    settings_ubatch: int | None,
    engine_ubatch: int | None,
    engine_ubatch_many_slots: int | None,
    slots: int,
) -> int | None:
    """The ``-ub`` for a launch, or ``None`` to keep the engine default (512).

    One precedence, shared by the planner (which charges its VRAM, D40) and the
    supervisor (which emits it), so the micro-batch the estimate assumes is
    always the one the child runs with:

    1. an explicit per-model ``ubatch_size`` -- the operator chose it;
    2. an explicit ``engine.ubatch_size`` -- the rig-wide choice;
    3. ``engine.ubatch_many_slots`` when the launch runs more than
       :data:`UBATCH_MANY_SLOTS_THRESHOLD` slots -- the automatic raise;
    4. otherwise ``None`` (the flag is omitted; the engine keeps 512).
    """
    if settings_ubatch is not None:
        return int(settings_ubatch)
    if engine_ubatch is not None:
        return int(engine_ubatch)
    if engine_ubatch_many_slots is not None and slots > UBATCH_MANY_SLOTS_THRESHOLD:
        return int(engine_ubatch_many_slots)
    return None


#: Compute-buffer growth per extra micro-batch token, per unit of ``n_embd``,
#: per device. The activation scratch every device keeps for a forward pass
#: scales with ``n_ubatch * n_embd``; measured on the scratch rig (D40, two
#: Qwen2.5 sizes, ``-ub`` 512 -> 2048): 76-94 bytes per token per ``n_embd``
#: on a single card, 113-126 on each card of a two-way layer split (each holds
#: the full micro-batch plus the cross-device copy buffers). 128 covers the
#: split case with a little room, and errs toward refusing rather than OOM.
UBATCH_SCRATCH_BYTES_PER_TOKEN_PER_EMBD = 128

#: Bits per weight assumed for the output projection when the GGUF does not
#: declare ``general.parameter_count``. Quantizers keep the embedding/output
#: tensors at Q6_K/Q8_0 even in a Q4 file, so this is deliberately above the
#: body's typical density.
OUTPUT_LAYER_DEFAULT_BPW = 6.5


def output_layer_bytes(meta: Any) -> int:
    """Weight bytes of the output projection (``lm_head``), or 0 when unknown.

    llama.cpp assigns the output layer -- and the scratch that goes with it --
    to the **last** device of a ``--split-mode layer`` placement, on top of
    that device's proportional share of the blocks (``llama_model::load_tensors``
    puts ``dev_output`` on the device holding layer ``n_layer``, which the
    split arithmetic always makes the last one). Measured here (D40): the last
    device of a 0.5,0.5 split held 104 MiB (0.5B) and 110 MiB (1.5B) more than
    the first, independent of ``-ub``; on the live rig a 27B planned at
    ``0.5079,0.4921`` landed 0.76 GiB *more* on the card the split gave less to.
    The planner charges this figure to the last device so that card is not the
    one that OOMs on a tight fit.

    Derived from ``n_vocab * n_embd`` at the file's average bytes per weight
    when ``general.parameter_count`` is declared, else at
    :data:`OUTPUT_LAYER_DEFAULT_BPW`. A model with tied embeddings still pays
    it: llama.cpp duplicates ``token_embd`` onto the output device.
    """
    n_vocab = int(getattr(meta, "n_vocab", 0) or 0)
    n_embd = int(getattr(meta, "n_embd", 0) or 0)
    if n_vocab <= 0 or n_embd <= 0:
        return 0
    weights = int(getattr(meta, "tensor_bytes", 0) or 0)
    params = int(getattr(meta, "param_count", 0) or 0)
    bpw = (weights * 8 / params) if weights > 0 and params > 0 else OUTPUT_LAYER_DEFAULT_BPW
    return int(n_vocab * n_embd * bpw / 8)


def ubatch_scratch_bytes(meta: Any, *, ubatch: int, n_devices: int = 1) -> int:
    """Extra compute-buffer bytes a micro-batch above the engine's 512 costs.

    Zero at or below :data:`DEFAULT_UBATCH`; grows linearly above it by
    :data:`UBATCH_SCRATCH_BYTES_PER_TOKEN_PER_EMBD` per token per ``n_embd``
    **on every device** of the placement, because each device runs its layers
    over the whole micro-batch. This is what makes ``-ub`` safe to raise: the
    planner's compute term used to be calibrated against 512 only (D38).
    """
    n_embd = int(getattr(meta, "n_embd", 0) or 0)
    extra_tokens = max(0, int(ubatch) - DEFAULT_UBATCH)
    if n_embd <= 0 or extra_tokens <= 0:
        return 0
    return extra_tokens * UBATCH_SCRATCH_BYTES_PER_TOKEN_PER_EMBD * n_embd * max(1, n_devices)


# ---------------------------------------------------------------------------
# Per-layer KV geometry
# ---------------------------------------------------------------------------
#
# "Every layer holds the full context" is true of a plain llama and of nothing
# else on this rig. Four shapes have to be told apart, and getting it wrong is
# never harmless: it either refuses contexts that fit (iSWA, 10-40x over) or
# advertises concurrency that does not exist. The per-layer list below is the
# one place that knowledge lives; every KV number in the codebase is a fold
# over it.


@dataclass(frozen=True)
class KvLayer:
    """What one transformer block costs in cache, in llama.cpp's terms.

    ``kind`` is the only field callers branch on:

    * ``"full"`` -- ordinary attention, ``ctx_total`` cells.
    * ``"swa"`` -- sliding window, ``GGML_PAD(min(ctx, window*slots+ubatch), 256)``
      cells at (usually) half the head dimension.
    * ``"none"`` -- no KV cache at all: a Gated-DeltaNet/SSM recurrent layer, a
      layer whose per-layer ``head_count_kv`` entry is zero, or an MTP head.
      Its state, if it has one, is counted by
      :func:`recurrent_state_bytes_per_slot` because it is per *sequence*
      rather than per token.
    """

    kind: Literal["full", "swa", "none"]
    n_head_kv: int
    head_k: int
    head_v: int
    window: int = 0  # swa only
    #: Extra K-typed elements per cell beyond the heads: the sparse-attention
    #: indexer key qwen4exp caches next to each attention layer (D96).
    extra_k: int = 0


#: The shared singleton for a layer that caches nothing. Frozen, so one
#: instance can be repeated across a whole layer list without copying.
_NO_KV = KvLayer(kind="none", n_head_kv=0, head_k=0, head_v=0)


def kv_layers(meta: Any) -> list[KvLayer]:
    """Per-layer KV geometry for one model, in block order.

    Four architectures share this function because each breaks the uniform
    assumption differently, and all four are in this library:

    * **iSWA** (Gemma 3/4): ``attention.sliding_window_pattern`` marks five
      sliding-window layers per full-attention one, and the window layers use
      ``key_length_swa``/``value_length_swa`` -- half the head dimension.
    * **hybrid** (``qwen3next``/``qwen35``/``qwen35moe``): layer ``il`` has a KV
      cache only when ``(il + 1) % full_attention_interval == 0``; the rest are
      Gated-DeltaNet recurrent layers holding a fixed per-sequence state. The
      planner used to charge full KV for every layer, a straight 4x over --
      enough to spread a 27B across four GPUs it did not need and to force the
      122B onto a q4_0 cache at 262k.
    * **per-layer GQA arrays** (Gemma-3n, LFM2, Nemotron-H): an entry of zero
      means that layer has no cache.
    * everything else: ``n_layer`` uniform full-attention layers.

    Returns ``[]`` when the metadata cannot support a per-layer answer (no
    layer count, no head dimension, no head count anywhere). Callers must read
    that as "cannot estimate" and never as "free" -- summing an empty list into
    a zero-byte KV cache would report a fit for a model nobody has measured.
    """
    extra = getattr(meta, "extra", None) or {}
    pattern = [bool(x) for x in (extra.get("swa_pattern") or [])]
    window = int(extra.get("swa_window") or 0)

    n_layer = int(getattr(meta, "n_layer", 0) or 0)
    if n_layer <= 0:
        # A GGUF with a sliding-window pattern but no block_count still has a
        # usable layer count: the pattern is one entry per layer.
        n_layer = len(pattern)
    head_k = int(getattr(meta, "head_dim_k", 0) or 0)
    head_v = int(getattr(meta, "head_dim_v", 0) or 0) or head_k
    if n_layer <= 0 or head_k <= 0:
        return []

    per_layer = [int(x) for x in (extra.get("head_count_kv_values") or [])]
    default_heads = int(getattr(meta, "n_head_kv", 0) or 0) or int(getattr(meta, "n_head", 0) or 0)
    if not per_layer and default_heads <= 0:
        return []

    def heads_at(index: int) -> int:
        return per_layer[index % len(per_layer)] if per_layer else default_heads

    if pattern and window > 0:
        swa_k = int(extra.get("swa_key_length") or head_k)
        swa_v = int(extra.get("swa_value_length") or head_v)
        layers: list[KvLayer] = []
        for il in range(n_layer):
            n_kv = heads_at(il)
            if n_kv <= 0:
                layers.append(_NO_KV)
            elif pattern[il % len(pattern)]:
                layers.append(KvLayer("swa", n_kv, swa_k, swa_v, window))
            else:
                layers.append(KvLayer("full", n_kv, head_k, head_v))
        return layers

    indexer_k = int(extra.get("indexer_key_length") or 0)
    recurrent = extra.get("recurrent_layers")
    if isinstance(recurrent, list) and len(recurrent) == n_layer:
        # D96: the GGUF says which layers attend, MTP layer included (qwen4exp:
        # 11 of 41, where the interval rule finds 10), and each one caches an
        # indexer key per cell next to its heads.
        marked: list[KvLayer] = []
        for il in range(n_layer):
            n_kv = heads_at(il)
            if n_kv <= 0 or recurrent[il]:
                marked.append(_NO_KV)
            else:
                marked.append(KvLayer("full", n_kv, head_k, head_v, extra_k=indexer_k))
        return marked

    interval = int(extra.get("full_attention_interval") or 0)
    if interval > 0:
        # Position decides, including for the trailing ``nextn_predict_layers``
        # MTP head: llama.cpp gives it no KV cache either way, and treating it
        # by position is what keeps this a one-line rule instead of a table of
        # per-architecture exceptions.
        hybrid: list[KvLayer] = []
        for il in range(n_layer):
            n_kv = heads_at(il)
            if n_kv <= 0 or (il + 1) % interval != 0:
                hybrid.append(_NO_KV)
            else:
                hybrid.append(KvLayer("full", n_kv, head_k, head_v))
        return hybrid

    uniform: list[KvLayer] = []
    for il in range(n_layer):
        n_kv = heads_at(il)
        uniform.append(KvLayer("full", n_kv, head_k, head_v) if n_kv > 0 else _NO_KV)
    return uniform


#: The cache type a :func:`fallback_kv_layers` estimate is charged at, whatever
#: type the load asked for. The geometry behind a fallback is a guess, and a
#: quantized cache would only make the guess cheaper (D69 §11).
FALLBACK_KV_CACHE_TYPE = "f16"


def fallback_kv_layers(meta: Any) -> list[KvLayer]:
    """A pessimistic layer list for a model :func:`kv_layers` cannot describe.

    ``kv_layers`` returns ``[]`` when the GGUF lacks a head dimension or every
    head count. :func:`kv_alloc_bytes` used to sum that into a zero-byte cache,
    :meth:`Planner.estimate` added the zero, and the slot sizer answered one
    slot "unknown", so such a model was planned from its weights alone and
    "fit" wherever they did (D69 §11). The load would then find out otherwise.

    When the layer count and the model width are known, every layer is charged
    as full multi-head attention with no GQA: K and V each ``n_embd`` wide per
    token, which is as wide as ordinary attention gets. Where heads and head
    dimensions are both known, :func:`kv_layers` already answered and this is
    never consulted. :func:`kv_alloc_bytes` prices it at
    :data:`FALLBACK_KV_CACHE_TYPE`.

    Returns ``[]`` when there is no layer count or no width either. Nothing is
    known then, and the planner refuses the load (``KV geometry unknown``)
    rather than plan a cache of zero bytes.
    """
    extra = getattr(meta, "extra", None) or {}
    n_layer = int(getattr(meta, "n_layer", 0) or 0) or len(extra.get("swa_pattern") or [])
    per_layer = [int(x) for x in (extra.get("head_count_kv_values") or [])]
    heads = (
        int(getattr(meta, "n_head_kv", 0) or 0)
        or int(getattr(meta, "n_head", 0) or 0)
        or max(per_layer, default=0)
    )
    head_k = int(getattr(meta, "head_dim_k", 0) or 0)
    head_v = int(getattr(meta, "head_dim_v", 0) or 0) or head_k
    n_embd = int(getattr(meta, "n_embd", 0) or 0)
    width_k = max(n_embd, heads * head_k)
    width_v = max(n_embd, heads * head_v)
    if n_layer <= 0 or width_k <= 0 or width_v <= 0:
        return []
    return [KvLayer("full", 1, width_k, width_v)] * n_layer


def kv_geometry_unknown(meta: Any) -> bool:
    """Whether not even :func:`fallback_kv_layers` can size this model's KV cache."""
    return not kv_layers(meta) and not fallback_kv_layers(meta)


def kv_geometry_rejection(record: ModelRecord) -> LoadRejected:
    """The refusal for a model whose KV cache nothing can size (D69 §11).

    A 507 with a reason that names the problem rather than a shortfall: there
    is no arithmetic to show, and "does not fit" would send the caller to a
    smaller context that cannot help. The estimate still carries the weights,
    so the refusal says how big the file is.
    """
    meta = record.meta
    weights = int(getattr(meta, "tensor_bytes", 0) or 0) or int(record.size_bytes)
    if meta is None:
        what = "it has no parsed GGUF metadata at all"
    else:
        heads = int(getattr(meta, "n_head", 0) or 0) or int(getattr(meta, "n_head_kv", 0) or 0)
        missing = [
            name
            for name, value in (
                ("block_count", int(getattr(meta, "n_layer", 0) or 0)),
                ("embedding_length", int(getattr(meta, "n_embd", 0) or 0)),
                ("attention.head_count", heads),
                # Only when the head dimension could not be derived either.
                ("attention.key_length", int(getattr(meta, "head_dim_k", 0) or 0)),
            )
            if value <= 0
        ]
        what = f"its GGUF metadata lacks {', '.join(missing) or 'a usable layer description'}"
    return LoadRejected(
        model_id=record.id,
        reason=(
            f"KV geometry unknown: {what}, so the size of its KV cache cannot be "
            f"estimated. Planning it as zero bytes would report a fit that the load "
            f"then contradicts, so the load is refused instead."
        ),
        estimate=VramEstimate(weights_bytes=weights),
        suggestions=[
            "re-download the file, or convert it again with a current llama.cpp "
            "(a complete GGUF declares <arch>.block_count, <arch>.embedding_length "
            "and <arch>.attention.head_count), then rescan the library",
        ],
    )


def attention_kind(meta: Any) -> str:
    """``"full"`` | ``"iswa"`` | ``"hybrid"`` | ``"unknown"`` -- a catalog column.

    Derived from :func:`kv_layers` rather than from ``general.architecture``,
    because the architecture string is not a reliable predictor: ``gemma4``
    covers both a dense iSWA model and a MoE one, and a new hybrid arch name
    lands upstream every few weeks. ``"unknown"`` means the metadata could not
    support a per-layer answer at all, which is a reason to distrust every KV
    number for that model -- not a reason to assume the cheap case.
    """
    layers = kv_layers(meta)
    if not layers:
        return "unknown"
    kinds = {layer.kind for layer in layers}
    if "swa" in kinds:
        return "iswa"
    if "none" in kinds:
        return "hybrid"
    return "full"


def recurrent_state_bytes_per_slot(meta: Any) -> int:
    """Bytes of Gated-DeltaNet/SSM state one sequence needs, all layers summed.

    llama.cpp's recurrent memory (llama-memory-recurrent.cpp) allocates two f32
    buffers per recurrent layer per sequence::

        n_embd_r = (ssm_d_conv - 1) * (ssm_d_inner + 2 * ssm_n_group * ssm_d_state)
        n_embd_s = ssm_d_state * ssm_d_inner

    Unlike a KV cache this does not grow with context -- that is the whole point
    of the architecture -- but it does grow with ``n_seq_max``, so it is charged
    per slot. 157 MB for the Qwen3.5-27B and 156 MB for the 122B-A10B: trivial
    next to the 65 GB of KV those models were being over-charged, and large
    enough that dropping it would under-estimate an 8-slot load by more than a
    gigabyte. Returns 0 when the model has no SSM keys, i.e. for everything that
    is not hybrid.

    ``nextn_predict_layers`` are excluded from the count. An MTP head is neither
    an attention block nor a recurrent mixer and llama.cpp does not run it
    during ordinary decoding, so it holds neither kind of state.
    :func:`kv_layers` still lists it as ``none`` (it has no KV either), which is
    why the recurrent count is derived here rather than read off that list.
    ``ssm.time_step_rank`` is deliberately unused: it sizes weights, not state.
    """
    return _recurrent_state_bytes(meta, kv_layers(meta))


def _recurrent_state_bytes(meta: Any, layers: Sequence[KvLayer]) -> int:
    """:func:`recurrent_state_bytes_per_slot` with the layer list already built.

    Every caller of the public function has just built that list, and building
    it twice per estimate is pure waste in the middle of a ladder walk.
    """
    extra = getattr(meta, "extra", None) or {}
    d_conv = int(extra.get("ssm_conv_kernel") or 0)
    d_inner = int(extra.get("ssm_inner_size") or 0)
    d_state = int(extra.get("ssm_state_size") or 0)
    n_group = max(0, int(extra.get("ssm_group_count") or 0))
    if min(d_conv, d_inner, d_state) <= 0 or not layers:
        return 0
    recurrent = extra.get("recurrent_layers")
    if isinstance(recurrent, list) and len(recurrent) == len(layers):
        # D96: the explicit mask counts the MTP layer as attention, not as "none".
        n_recurrent = sum(1 for flag in recurrent if flag)
    else:
        nextn = max(0, int(extra.get("nextn_predict_layers") or 0))
        n_recurrent = sum(1 for layer in layers if layer.kind == "none") - nextn
    if n_recurrent <= 0:
        return 0
    n_embd_r = (d_conv - 1) * (d_inner + 2 * n_group * d_state)
    n_embd_s = d_state * d_inner
    return n_recurrent * (n_embd_r + n_embd_s) * 4


def _alloc_bytes(
    layers: Sequence[KvLayer],
    *,
    ctx_total: int,
    kv_type_k: str,
    kv_type_v: str,
    parallel: int,
    ubatch: int,
) -> int:
    """Sum the KV cells llama.cpp really allocates over a layer list.

    The single implementation of the cell arithmetic. Every public KV-size
    function folds over this, so the uniform, iSWA and hybrid answers cannot
    drift apart -- which is what happened when the planner carried two of them.
    """
    bytes_k = kv_bytes_per_element(kv_type_k)
    bytes_v = kv_bytes_per_element(kv_type_v)
    total = 0.0
    for layer in layers:
        if layer.kind == "none":
            continue
        if layer.kind == "swa":
            # GGML_PAD(min(full, n_swa * n_seq_max + n_ubatch), 256)
            cells = min(ctx_total, layer.window * max(1, parallel) + max(0, ubatch))
            depth = -(-int(cells) // SWA_CELL_ALIGN) * SWA_CELL_ALIGN
        else:
            depth = ctx_total
        total += depth * (
            layer.n_head_kv * (layer.head_k * bytes_k + layer.head_v * bytes_v)
            + layer.extra_k * bytes_k
        )
    return int(total)


def kv_alloc_bytes(
    meta: Any,
    *,
    ctx_total: int,
    kv_k: str,
    kv_v: str,
    parallel: int = 1,
    ubatch: int = DEFAULT_UBATCH,
) -> int:
    """VRAM llama.cpp reserves for cache + recurrent state, for any shape.

    Full layers take ``ctx_total`` cells, sliding-window layers
    ``GGML_PAD(min(ctx_total, window*parallel + ubatch), 256)``, no-KV layers
    nothing, plus :func:`recurrent_state_bytes_per_slot` once per slot. This is
    the number :meth:`Planner.estimate` charges, and it replaces the
    uniform/iSWA pair the planner used to pick between -- a pair that had no
    branch at all for a hybrid model and so charged Qwen3.5 four times over.

    ``ctx_total`` is what reaches ``--ctx-size``: the total shared across slots
    (D4), not the per-slot window. A model :func:`kv_layers` cannot describe
    is charged :func:`fallback_kv_layers` at :data:`FALLBACK_KV_CACHE_TYPE`,
    never zero (D69 §11). Returns 0 only when nothing about the geometry is
    known, which callers must treat as "cannot estimate" -- the planner
    refuses such a load outright.
    """
    if ctx_total <= 0:
        return 0
    layers = kv_layers(meta)
    if not layers:
        fallback = fallback_kv_layers(meta)
        if not fallback:
            return 0
        return _alloc_bytes(
            fallback,
            ctx_total=ctx_total,
            kv_type_k=FALLBACK_KV_CACHE_TYPE,
            kv_type_v=FALLBACK_KV_CACHE_TYPE,
            parallel=parallel,
            ubatch=ubatch,
        )
    cache = _alloc_bytes(
        layers,
        ctx_total=ctx_total,
        kv_type_k=kv_k,
        kv_type_v=kv_v,
        parallel=parallel,
        ubatch=ubatch,
    )
    return cache + _recurrent_state_bytes(meta, layers) * max(1, parallel)


def kv_read_bytes_per_slot(meta: Any, *, kv_k: str, kv_v: str, ctx_fill: int) -> int:
    """Bytes one slot reads from cache per decode step, holding ``ctx_fill`` tokens.

    Decode is memory-bandwidth bound, so this -- not the allocation -- is what
    belongs in a throughput estimate and in the concurrency knee. The two
    numbers differ by two orders of magnitude on the models that matter:

    * a **full** layer reads everything it has cached, ``ctx_fill`` tokens;
    * a **swa** layer reads at most its window, 1024 tokens, however long the
      conversation is;
    * a **none** layer reads its recurrent state once -- a fixed cost that does
      not grow with the transcript at all.

    Gemma-4 31B at a 131k fill reads ~1.9 GB per step. Charging it the uniform
    ``131072 x 1.9 MB/token = 258 GB`` is what produced ``est_gen_tps: 1.9`` for
    a 31B on two 5090s that really runs at 39.
    """
    if ctx_fill <= 0:
        return 0
    layers = kv_layers(meta)
    if not layers:
        return 0
    bytes_k = kv_bytes_per_element(kv_k)
    bytes_v = kv_bytes_per_element(kv_v)
    total = 0.0
    for layer in layers:
        if layer.kind == "none":
            continue
        depth = min(ctx_fill, layer.window) if layer.kind == "swa" else ctx_fill
        total += depth * (
            layer.n_head_kv * (layer.head_k * bytes_k + layer.head_v * bytes_v)
            + layer.extra_k * bytes_k
        )
    return int(total) + _recurrent_state_bytes(meta, layers)


def effective_kv_bytes_per_token(meta: Any, *, kv_k: str, kv_v: str, ctx_per_slot: int) -> int:
    """Allocated KV bytes per token of context, averaged over the real geometry.

    ``kv_alloc_bytes(ctx_total=ctx_per_slot, parallel=1) // ctx_per_slot``: the
    honest version of :func:`kv_bytes_per_token` for a model whose layers do not
    all cost the same. Identical to it for a uniform model; ~80-155 KB/token
    rather than 1.9 MB for Gemma-4 31B, and a quarter of the uniform figure for
    the Qwen3.5 hybrids.

    It depends on ``ctx_per_slot`` because the cheap layers do not scale with
    context: a sliding window costs the same 1024 cells at 16k as at 262k, so
    the average per-token cost *falls* as the window grows. That is why this
    takes a context instead of being a constant of the model.
    """
    if ctx_per_slot <= 0:
        return 0
    return (
        kv_alloc_bytes(meta, ctx_total=ctx_per_slot, kv_k=kv_k, kv_v=kv_v, parallel=1)
        // ctx_per_slot
    )


def estimate_kv_bytes(
    *,
    n_layer: int,
    n_head_kv: int,
    head_dim_k: int,
    head_dim_v: int,
    ctx_total: int,
    kv_type_k: str,
    kv_type_v: str,
) -> int:
    """KV cache size for a full context, uniform layers.

    K and V are sized separately: some architectures use different key/value
    head dimensions (Gemma's ``attention.key_length``, DeepSeek MLA), and
    llama.cpp allows a different quantization for each side. Treating them as
    one symmetric term mis-sizes both.

    ``ctx_total`` is the value passed to ``--ctx-size``, i.e. the *total*
    context shared across slots -- see DECISIONS.md D4.

    Kept for callers that have loose numbers rather than a ``GgufMeta`` (the
    draft-model term, the downloader's what-if sizing). Anything holding real
    metadata wants :func:`kv_alloc_bytes`, which knows about the layers that do
    not cost this.
    """
    if min(n_layer, n_head_kv, head_dim_k, ctx_total) <= 0:
        return 0
    return _alloc_bytes(
        [KvLayer("full", n_head_kv, head_dim_k, head_dim_v)] * n_layer,
        ctx_total=ctx_total,
        kv_type_k=kv_type_k,
        kv_type_v=kv_type_v,
        parallel=1,
        ubatch=0,
    )


def estimate_kv_bytes_iswa(
    *,
    meta: Any,
    ctx_total: int,
    kv_type_k: str,
    kv_type_v: str,
    parallel: int = 1,
    ubatch: int = DEFAULT_UBATCH,
) -> int | None:
    """KV size for interleaved sliding-window attention, or None if N/A.

    Gemma 3/4 keep only a short window of KV on most layers and the full
    context on every Nth layer. Sizing every layer at full context -- correct
    for ordinary attention -- over-estimates these models by 10-40x and refuses
    contexts that fit easily (D15).

    Now a thin wrapper over :func:`kv_layers`: same arithmetic, byte for byte,
    reached through the one per-layer description every other KV function uses.
    ``None`` still means "not an iSWA model", which is the signal callers built
    their uniform fallback on.
    """
    extra = getattr(meta, "extra", None) or {}
    if not extra.get("swa_pattern") or not extra.get("swa_window") or ctx_total <= 0:
        return None
    layers = kv_layers(meta)
    if not layers:
        return None
    return _alloc_bytes(
        layers,
        ctx_total=ctx_total,
        kv_type_k=kv_type_k,
        kv_type_v=kv_type_v,
        parallel=parallel,
        ubatch=ubatch,
    )


def max_ctx_for_budget(
    *,
    budget_bytes: int,
    n_layer: int,
    n_head_kv: int,
    head_dim_k: int,
    head_dim_v: int,
    kv_type_k: str,
    kv_type_v: str,
    parallel: int = 1,
) -> int:
    """Largest per-slot context whose KV cache fits in ``budget_bytes``."""
    if budget_bytes <= 0 or min(n_layer, n_head_kv, head_dim_k) <= 0:
        return 0
    per_token = n_layer * (
        n_head_kv * head_dim_k * kv_bytes_per_element(kv_type_k)
        + n_head_kv * head_dim_v * kv_bytes_per_element(kv_type_v)
    )
    if per_token <= 0:
        return 0
    total = int(budget_bytes // per_token)
    return max(0, total // max(1, parallel))


def max_ctx_for_budget_geometry(
    meta: Any,
    *,
    budget_bytes: int,
    kv_k: str,
    kv_v: str,
    parallel: int = 1,
    kv_unified: bool = False,
) -> int:
    """Largest ladder context per slot whose *real* allocation fits ``budget_bytes``.

    The per-layer answer to the question :func:`max_ctx_for_budget` answers
    uniformly. Walks :data:`_CTX_LADDER` from the top and asks
    :func:`kv_alloc_bytes` -- the same arithmetic a load is charged -- at each
    rung, so the number a refusal offers is one the next load will accept. For
    an iSWA or hybrid model the uniform figure under-offers by 4-40x (D22: the
    window layers do not grow with context), which sent users to a 4k window
    when 65k fit. Returns 0 when nothing on the ladder fits or the geometry is
    unknown; callers fall back to the uniform figure for the latter. A model
    sized by :func:`fallback_kv_layers` is walked against that same fallback,
    so the context a refusal offers is one the next plan accepts (D69 §11).

    ``kv_unified`` asks the question of a shared pool (D72): the rung is the
    POOL, which every slot may use, so the cache holds ``ctx`` cells rather
    than ``ctx * parallel`` -- plus each slot's sliding window and state.
    """
    if budget_bytes <= 0 or kv_geometry_unknown(meta):
        return 0
    slots = max(1, int(parallel))
    for ctx in _CTX_LADDER:
        total = ctx if kv_unified else ctx * slots
        needed = kv_alloc_bytes(meta, ctx_total=total, kv_k=kv_k, kv_v=kv_v, parallel=slots)
        if 0 < needed <= budget_bytes:
            return ctx
    return 0


def _round_ctx_down(ctx: int) -> int:
    """Snap to a friendly context size from the ladder (multiples users expect)."""
    for candidate in _CTX_LADDER:
        if candidate <= ctx:
            return candidate
    return 0


# ---------------------------------------------------------------------------
# Parallel slots (DECISIONS.md D17)
# ---------------------------------------------------------------------------

#: Hard ceiling on the slot count the estimator will ever propose. Past this
#: the per-slot context each conversation gets is small enough that a long
#: agent transcript no longer fits, and llama.cpp's per-slot context
#: checkpoints (32 each, unmodelled here) start to matter. A user who really
#: wants more sets ``parallel`` explicitly, which this module never clamps.
#: Not to be confused with the per-model ``settings.max_parallel_cap``: since
#: D48 that one is a hard ceiling the manager enforces, refusing an explicit
#: ``parallel`` above it with a 400 rather than silently clamping it (D14 --
#: explicit is honoured verbatim or refused loudly, never quietly rewritten).
MAX_PARALLEL_CAP = 8

#: How full a slot's context is assumed to be when sizing the knee. Slots
#: rarely sit at their maximum; assuming they do would put the knee at a
#: pessimistic 1-2 slots for every model. Half is the deliberate middle.
CTX_FILL_FRACTION = 0.5

#: MoE knee derate. Experts fan out with batch size -- at batch N roughly
#: min(N * n_expert_used, n_expert) experts are touched per step -- so a MoE's
#: weight traffic grows with N until N ~ n_expert/n_expert_used instead of
#: staying flat like a dense model's. The knee therefore arrives sooner than
#: the dense formula says. 0.5 is a deliberate approximation, not a
#: measurement: it is the safe direction (fewer slots), and the real curve
#: needs a benchmark this rig has not run yet.
MOE_KNEE_DERATE = 0.5


def kv_bytes_per_token(meta: Any, kv_k: str, kv_v: str) -> int:
    """Bytes of KV cache one token of context costs, K and V together.

    The atom every concurrency and context calculation is built from:
    ``n_layer * n_head_kv * (head_dim_k * bpe(k) + head_dim_v * bpe(v))``.
    Returns 0 when the metadata cannot support the calculation, which callers
    read as "cannot estimate" rather than as "free".

    This is the *uniform* per-token cost, and it is wrong for half this
    library: an iSWA model (Gemma 3/4) pays it on one layer in six, and a
    hybrid (Qwen3.5) on one in four. It over-estimates, which is safe for a
    context ladder and *not* safe for anything downstream -- a slot count
    divided by it collapsed to 1 with 34 GB free, and a throughput estimate
    multiplied by it claimed 258 GB of KV traffic per token. Use
    :func:`effective_kv_bytes_per_token` unless the caller genuinely wants the
    uniform figure.
    """
    n_layer = int(getattr(meta, "n_layer", 0) or 0)
    n_head_kv = int(getattr(meta, "n_head_kv", 0) or 0) or int(getattr(meta, "n_head", 0) or 0)
    head_k = int(getattr(meta, "head_dim_k", 0) or 0)
    head_v = int(getattr(meta, "head_dim_v", 0) or 0) or head_k
    if min(n_layer, n_head_kv, head_k) <= 0:
        return 0
    return int(
        n_layer
        * n_head_kv
        * (head_k * kv_bytes_per_element(kv_k) + head_v * kv_bytes_per_element(kv_v))
    )


def is_moe(meta: Any) -> bool:
    """Whether this is a mixture-of-experts model, per its GGUF metadata."""
    n_expert = int(getattr(meta, "n_expert", 0) or 0)
    n_used = int(getattr(meta, "n_expert_used", 0) or 0)
    return n_expert > 1 and n_used > 0


def active_weight_bytes(meta: Any, weights_bytes: int) -> int:
    """Weight bytes actually read per decoded token.

    Dense: all of them. MoE: only the routed experts, approximated as
    ``weights * n_expert_used / n_expert``. That approximation charges the
    shared/dense tensors (attention, embeddings, the shared expert if there is
    one) at the same discount as the routed experts, so it runs a little low
    for a model with a large dense trunk. Low here means a *nearer* knee and
    so fewer slots, which is the direction that cannot hurt.
    """
    weights = max(0, int(weights_bytes))
    n_expert = int(getattr(meta, "n_expert", 0) or 0)
    n_used = int(getattr(meta, "n_expert_used", 0) or 0)
    if n_expert > 1 and 0 < n_used < n_expert:
        return max(1, int(weights * n_used / n_expert))
    return weights


def device_weight_bytes(meta: Any, weights_bytes: int) -> int:
    """The weight bytes a load puts on GPUs: the file minus its host tables (D73).

    ``meta.extra['host_tensor_bytes']`` is what llama.cpp keeps in host memory
    whatever ``-ngl`` says (:data:`studioforge.core.gguf.HOST_RESIDENT_TENSOR_NAMES`).
    Without a sane count -- none recorded, not an integer, or not smaller than
    the weights -- the answer is the whole file: the old, conservative charge.
    """
    weights = max(0, int(weights_bytes))
    extra = getattr(meta, "extra", None)
    if not isinstance(extra, Mapping):
        return weights
    raw = extra.get("host_tensor_bytes")
    if isinstance(raw, int) and not isinstance(raw, bool) and 0 < raw < weights:
        return weights - raw
    return weights


def resident_weight_bytes(record: Any) -> dict[str, int]:
    """Where a model's weight bytes live on a load: ``gpu_bytes`` / ``cpu_bytes`` (D94).

    ``cpu_bytes`` is the host-resident tensors llama.cpp never puts on a GPU
    (:data:`studioforge.core.gguf.HOST_RESIDENT_TENSOR_NAMES`, D73: the per-layer
    token-embedding / n-gram lookup table), read from the GGUF tensor table;
    ``gpu_bytes`` is the rest of ``size_bytes``. Same rule as
    :func:`device_weight_bytes`, so a client sizing a card pair from
    ``gpu_bytes`` agrees with the planner. The projector (``mmproj_bytes``) and
    the KV cache are not included. Without a tensor count the whole file is
    ``gpu_bytes``, the conservative answer.
    """
    size = max(0, int(getattr(record, "size_bytes", 0) or 0))
    meta = getattr(record, "meta", None)
    gpu = device_weight_bytes(meta, size) if meta is not None else size
    return {"gpu_bytes": gpu, "cpu_bytes": size - gpu}


def unrolled_layer_count(meta: Any) -> int:
    """How many layers llama.cpp deals out to devices: ``n_layer`` unrolled (D95).

    A looped stack (``inkling2_loop``) runs layers ``loop_start..loop_end``
    (inclusive) ``loop_count`` times, and llama.cpp splits layers across
    devices against that unrolled count, not against ``block_count``. For every
    other model this is ``n_layer``.
    """
    n_layer = int(getattr(meta, "n_layer", 0) or 0)
    extra = getattr(meta, "extra", None)
    if n_layer <= 0 or not isinstance(extra, Mapping):
        return n_layer
    try:
        start = int(extra.get("loop_start"))  # type: ignore[arg-type]
        end = int(extra.get("loop_end"))  # type: ignore[arg-type]
        count = int(extra.get("loop_count"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return n_layer
    if count <= 1 or not 0 <= start <= end < n_layer:
        return n_layer
    return n_layer + (end - start + 1) * (count - 1)


def engine_tensor_split(
    meta: Any,
    split: Sequence[float],
    *,
    weights_bytes: int = 0,
    kv_bytes: int = 0,
) -> list[float]:
    """``--tensor-split`` that lands a plan's split where the plan put it (D95).

    The plan's fractions are each card's share of the model. llama.cpp assigns
    layer ``il`` to the device whose cumulative fraction first exceeds
    ``il / n_unrolled``. For a looped stack (more unrolled layers than real
    ones) that means two things, both measured with llama-fit-params (b13342,
    Inkling-2-Mini-26B Q8_0, 24 real / 50 unrolled layers, 2026-12-16):

    * the WEIGHTS of real layer ``il`` go to the card owning index ``il``: a
      0.5,0.5 split put all 24 real layers on the first card (25.0 GiB) and the
      output layer alone on the second -- 98% full on one 5090, 4 GiB on the
      other, ~14 tok/s a stream;
    * the KV CACHE of unrolled layer ``v`` goes to the card owning ``v``: the
      repeats (``v >= n_layer``) all land on the last card, 3x the first
      card's cache at a weights-balanced split.

    So each boundary is placed where the cumulative weights + cache reach the
    card's share: ``weights/n_layer`` per real index below ``n_layer``,
    ``kv/n_unrolled`` per unrolled index everywhere. Without byte figures the
    cache is ignored (weights-only rescale). Unchanged for every non-looped
    model.
    """
    fractions = [max(0.0, float(f)) for f in split]
    total = sum(fractions)
    n_layer = int(getattr(meta, "n_layer", 0) or 0) if meta is not None else 0
    unrolled = unrolled_layer_count(meta) if meta is not None else 0
    if len(fractions) < 2 or total <= 0 or n_layer <= 0 or unrolled <= n_layer:
        return list(split)
    w = max(0, int(weights_bytes)) / n_layer if weights_bytes > 0 else 1.0
    k = max(0, int(kv_bytes)) / unrolled
    whole = w * n_layer + k * unrolled
    bounds: list[float] = []
    cum = 0.0
    for f in fractions[:-1]:
        cum += f / total * whole
        if cum <= (w + k) * n_layer:
            x = cum / (w + k)
        else:
            x = n_layer + ((cum - (w + k) * n_layer) / k if k > 0 else 0.0)
        bounds.append(min(float(unrolled), x) / unrolled)
    out: list[float] = []
    prev = 0.0
    for bound in bounds:
        out.append(max(0.0, bound - prev))
        prev = max(prev, bound)
    out.append(max(0.0, 1.0 - prev))
    return [round(f, 4) for f in out]


def loop_contained_split(
    meta: Any,
    devices: Sequence[int],
    capacities: Mapping[int, int],
    estimate: Any,
) -> tuple[list[float], dict[int, int]] | None:
    """The fastest layer split for a looped stack, or ``None`` if it does not fit (D95).

    Every layer boundary that falls inside (or after) the loop makes each
    repeat cross cards: the repeats' KV and compute live on the card owning
    their *unrolled* index, their weights on the card owning the real layer.
    Measured on the 3090 pair (Inkling-2-Mini-26B Q8_0, llama-batched-bench,
    b13342, 2026-12-16), decode tok/s at 1 / 3 / 6 streams:

    * boundary at the loop start (prefix on the first card, the loop and all
      after it on the last): **39.6 / 71.3 / 89.5**, prompt 1163 tok/s at 3;
    * an even split (boundary mid-loop): 23.4 / 53.4 / 79.4;
    * the loop on the first card, the repeats' cache on the second: 14.9 /
      29.0 / 70.9, and pipeline parallelism no longer fit.

    So the layers before ``loop_start`` go to the leading cards (in proportion
    to their capacity) and everything from the loop on -- its repeats' cache
    and the output layer included -- to the last card, when that fits. Each
    card also carries an equal share of the non-weight, non-KV terms (compute
    buffers, CUDA context). Returns llama.cpp's own fractions (over the
    unrolled layers) and the bytes per card.
    """
    n_layer = int(getattr(meta, "n_layer", 0) or 0)
    unrolled = unrolled_layer_count(meta)
    extra = getattr(meta, "extra", None)
    if len(devices) < 2 or n_layer <= 0 or unrolled <= n_layer or not isinstance(extra, Mapping):
        return None
    start = int(extra.get("loop_start") or 0)
    if start <= 0:
        return None
    weights = int(getattr(estimate, "weights_bytes", 0) or 0)
    kv = int(getattr(estimate, "kv_bytes", 0) or 0)
    total = int(getattr(estimate, "total_bytes", 0) or 0)
    if weights <= 0 or total <= 0:
        return None
    out_bytes = min(output_layer_bytes(meta), weights)
    per_layer = (weights - out_bytes) / n_layer
    overhead = max(0, total - weights - kv) / len(devices)
    lead, last = list(devices[:-1]), devices[-1]
    prefix = per_layer * start + kv * start / unrolled
    lead_cap = sum(max(0, int(capacities.get(d, 0))) for d in lead)
    if lead_cap <= 0:
        return None
    per_gpu: dict[int, int] = {}
    fractions: list[float] = []
    for dev in lead:
        share = max(0, int(capacities.get(dev, 0))) / lead_cap
        per_gpu[dev] = int(prefix * share + overhead)
        fractions.append(start / unrolled * share)
    per_gpu[last] = int(
        per_layer * (n_layer - start) + out_bytes + kv * (unrolled - start) / unrolled + overhead
    )
    fractions.append(1.0 - sum(fractions))
    if any(per_gpu[d] > int(capacities.get(d, 0)) for d in devices):
        return None
    return [round(f, 4) for f in fractions], per_gpu


def compute_basis_bytes(meta: Any, weights_bytes: int) -> int:
    """The weight bytes the compute term is a fraction of (D71).

    Dense: all of them, as always. MoE: the dense trunk plus the share of
    the routed experts a token actually runs -- ``trunk + experts *
    n_expert_used / n_expert``. The compute buffer tracks the width of what
    runs, and an expert that is not selected adds bytes but no width: a
    122B-A10B is ~95% routed experts, so a fraction of *all* of it charged
    12.4 GB for graph buffers the child measured at under 1 GB.

    Needs ``meta.extra['expert_tensor_bytes']`` from the GGUF tensor table
    (:func:`studioforge.core.gguf.expert_tensor_bytes`). Without it -- a
    header read over HTTP, a table that could not be summed -- the answer is
    the whole weights: the old, conservative charge.
    """
    weights = max(0, int(weights_bytes))
    n_expert = int(getattr(meta, "n_expert", 0) or 0)
    n_used = int(getattr(meta, "n_expert_used", 0) or 0)
    extra = getattr(meta, "extra", None)
    experts = 0
    if isinstance(extra, Mapping):
        raw = extra.get("expert_tensor_bytes")
        if isinstance(raw, int) and not isinstance(raw, bool):
            experts = raw
    if n_expert > 1 and 0 < n_used < n_expert and 0 < experts <= weights:
        return (weights - experts) + experts * n_used // n_expert
    return weights


def kq_mask_bytes(ctx_cells: int, ubatch: int) -> int:
    """The f16 attention mask one device reserves: ``[n_kv, n_ubatch]`` (D71).

    Every device that runs attention layers gets its own copy, and it grows
    with the context -- 256 MiB per card at 262k. A dense model's compute
    fraction has always had room for it; a MoE's, sized from far fewer
    bytes, has to charge it.
    """
    return max(0, int(ctx_cells)) * max(DEFAULT_UBATCH, int(ubatch or 0)) * 2


#: Bytes per (total cell x micro-batch token) the sparse-attention indexer's
#: f32 score buffers take on EVERY device (D96), measured with llama-fit-params
#: on Swift-Qwen4-35B-A3B Q8_0 (b13342, 2 cards, ub 1024, q8_0 KV): 4.0 for one
#: slot, 5.5 with more (per-sequence copies). It grows with the TOTAL context,
#: not the slot's: 11.5 GiB of compute at 1048576 x 8 where the kq-mask
#: charge said 1.5.
INDEXER_SCORE_BYTES_ONE_SLOT = 4.0
INDEXER_SCORE_BYTES_MULTI_SLOT = 5.5


def indexer_compute_bytes(meta: Any, *, ctx_total: int, ubatch: int, parallel: int) -> int:
    """Per-device compute a sparse-attention indexer adds; 0 for other models (D96)."""
    extra = getattr(meta, "extra", None) or {}
    if not int(extra.get("indexer_key_length") or 0) or ctx_total <= 0:
        return 0
    per = INDEXER_SCORE_BYTES_MULTI_SLOT if parallel > 1 else INDEXER_SCORE_BYTES_ONE_SLOT
    return int(ctx_total * max(DEFAULT_UBATCH, int(ubatch or 0)) * per)


def max_parallel_for(
    *,
    kv_budget_bytes: int,
    kv_per_token: int,
    ctx_per_slot: int,
    active_weight_bytes: int,
    is_moe: bool = False,
    cap: int = MAX_PARALLEL_CAP,
    kv_read_bytes_per_slot: int | None = None,
) -> tuple[int, str]:
    """How many slots this placement can sustain, and what limits it.

    Two independent bounds, and the smaller wins:

    * **VRAM** -- ``--ctx-size`` is the total across slots (D4), so N slots at
      ``ctx_per_slot`` cost N times the KV cache. ``kv_budget_bytes`` is what
      is left for KV after the weights, compute buffers and CUDA contexts are
      paid for, so ``by_vram = kv_budget // (ctx_per_slot * kv_per_token)``.
    * **Knee** -- decode is memory-bandwidth bound. Each step reads the active
      weights once regardless of batch size, plus every busy slot's KV. Once
      the KV traffic matches the weight traffic, another slot stops buying
      throughput and only costs latency and VRAM. That crossover is
      ``active_weight_bytes / kv_read_per_slot``, derated for MoE.

    ``kv_read_bytes_per_slot`` is that KV traffic, measured properly by
    :func:`kv_read_bytes_per_slot`. Without it the knee falls back to
    ``ctx_per_slot * CTX_FILL_FRACTION * kv_per_token``, which assumes every
    layer re-reads the whole transcript -- 135x too much for Gemma-4, and the
    reason a 31B was told it could serve one conversation.

    Returns ``(slots, bound)`` where bound is ``"vram"``, ``"knee"``, ``"cap"``
    or ``"unknown"``. Never returns less than 1: one slot is what a load
    already does today, so this can only ever *add* concurrency, never turn a
    working load into a rejection.
    """
    cap = max(1, int(cap))
    if kv_per_token <= 0 or ctx_per_slot <= 0:
        # No usable metadata. One slot is what happens today; say so honestly
        # rather than inventing a bound.
        return 1, "unknown"

    per_slot_bytes = ctx_per_slot * kv_per_token
    by_vram = int(max(0, kv_budget_bytes) // per_slot_bytes)

    if kv_read_bytes_per_slot and kv_read_bytes_per_slot > 0:
        read_per_slot = float(kv_read_bytes_per_slot)
    else:
        read_per_slot = max(1.0, ctx_per_slot * CTX_FILL_FRACTION) * kv_per_token
    if active_weight_bytes > 0:
        by_knee_exact = active_weight_bytes / read_per_slot
        if is_moe:
            by_knee_exact *= MOE_KNEE_DERATE
        by_knee = int(round(by_knee_exact))
    else:
        by_knee = cap

    chosen = min(by_vram, by_knee)
    if chosen >= cap:
        return cap, "cap"
    # A tie reports "vram": when both bounds land on the same number, the one
    # the user can actually act on (free memory, or lower the context) is the
    # more useful thing to name.
    bound = "vram" if by_vram <= by_knee else "knee"
    return max(1, chosen), bound


def parallel_options(
    meta: Any,
    weights_bytes: int,
    kv_budget_bytes: int,
    ctx_tiers: Sequence[int],
    kv_types: Sequence[str],
    *,
    cap: int = MAX_PARALLEL_CAP,
) -> list[dict[str, Any]]:
    """The (context, KV type) -> slots table, as pure arithmetic.

    Built for the model catalog: one row per ``(ctx_per_slot, kv_cache_type)``
    pair carrying the slot count, which bound produced it, and the KV bytes
    involved. No hardware is touched and nothing is loaded -- the caller
    supplies ``kv_budget_bytes`` for whatever placement it is asking about.
    """
    active = active_weight_bytes(meta, weights_bytes)
    moe = is_moe(meta)
    rows: list[dict[str, Any]] = []
    for ctx in ctx_tiers:
        for kv_type in kv_types:
            per_token = kv_bytes_per_token(meta, kv_type, kv_type)
            slots, bound = max_parallel_for(
                kv_budget_bytes=kv_budget_bytes,
                kv_per_token=per_token,
                ctx_per_slot=int(ctx),
                active_weight_bytes=active,
                is_moe=moe,
                cap=cap,
            )
            rows.append(
                {
                    "ctx_per_slot": int(ctx),
                    "kv_cache_type": kv_type,
                    "kv_bytes_per_token": per_token,
                    "kv_bytes_per_slot": per_token * int(ctx),
                    "kv_bytes": per_token * int(ctx) * slots,
                    "max_parallel": slots,
                    "parallel_limited_by": bound,
                }
            )
    return rows


class Planner:
    """Turns a model + requested settings into a placement decision."""

    def __init__(
        self,
        config: Config,
        probe: GpuProbe,
        *,
        observation_sink: Callable[[dict[str, object]], None] | None = None,
        observation_lookup: Callable[..., dict[str, Any] | None] | None = None,
        log_plans: bool = True,
        leases: LeaseBook | None = None,
    ) -> None:
        self.config = config
        self.probe = probe
        #: Where a model's curated default wants it (D115); set by the server.
        self.card_wish: Callable[[ModelRecord], dict[str, Any]] | None = None
        self._observation_sink = observation_sink
        #: The other half of the loop the sink opens (D51): "what did this
        #: exact configuration of this model really weigh last time?". Without
        #: it the planner writes observations nothing ever reads back, which is
        #: what shipped until 2026-08-30. ``None`` in every planner that has no
        #: database behind it (tests, the catalog's throwaway instances) and
        #: the whole feature is then inert.
        self._observation_lookup = observation_lookup
        #: Per-``plan_load`` lookup cache; ``None`` outside a planning pass.
        #: See :class:`_ObservationMemo`. Surfaces that ask the planner
        #: hypothetical questions without loading anything -- ``fits_on`` for
        #: the pre-download context matrix, the catalog's per-tier sweep --
        #: run with it unset and stay formula-only: they ask about models that
        #: have often never been loaded here at all, and they ask dozens of
        #: times per repo, which is the one shape this cache cannot absorb.
        self._obs_memo: _ObservationMemo | None = None
        #: Standing GPU leases (D43). A card leased to someone other than the
        #: model being planned is absent from every placement; ``None`` (tests,
        #: the catalog's throwaway planners) means no leases exist.
        self.leases = leases
        #: ``keeps(model_id, priority)``: a load of that class may not evict it (a deciding broker's
        #: rule about chat models, D112).
        self.keeps: Callable[[str, int], bool] | None = None
        #: Whether an accepted or refused plan is worth an INFO line. False for
        #: a planner that exists only to *ask* questions -- the catalog runs one
        #: plan per model per context tier per hardware state, which at INFO
        #: would be several hundred lines describing loads nobody requested.
        #: D16 removed exactly this class of spam; a new surface must not
        #: reintroduce it. The lines are still emitted at DEBUG.
        self._log_plans = log_plans
        #: The last predicted-vs-actual observation per model id, kept so a
        #: status surface can show "the plan said 35.7 GB, the child holds
        #: 37.3 GB (+4.2%)" without a database round trip. See
        #: :meth:`last_observation`.
        self._last_observations: dict[str, dict[str, Any]] = {}
        #: Every D51 correction this process has spent on an estimate, keyed
        #: by the configuration it was spent on, with the formula estimate it
        #: replaced (D63). :meth:`observe` needs the formula back: a plan
        #: carries only the corrected numbers and a sentence, and measuring
        #: the child against the corrected total would report D51's own
        #: safety band as the planner's error on every repeat load. Bounded
        #: (:data:`_APPLIED_CORRECTIONS_CAP`); a plan whose correction has
        #: been forgotten is observed as "corrected, formula unknown", never
        #: as uncorrected.
        self._applied_corrections: dict[_CorrectionKey, AppliedCorrection] = {}

    def last_observation(self, model_id: str) -> dict[str, Any] | None:
        """The most recent predicted-vs-actual VRAM record for ``model_id``.

        ``None`` until a load of that model has been measured in this process.
        ``within_bar`` says whether the miss stayed inside the bar for its
        direction, ``bar_pct``: :data:`PREDICTION_ERROR_WARN_PCT` for an
        under-estimate, :data:`PREDICTION_OVER_ESTIMATE_WARN_PCT` for an
        over-estimate (D69 §6).
        """
        found = self._last_observations.get(model_id)
        return dict(found) if found is not None else None

    # -- the walk's planners share this one's history (D88) ----------------

    @property
    def observation_lookup(self) -> Callable[..., dict[str, Any] | None] | None:
        """The D51 lookup this planner reads; ``None`` when it has no database."""
        return self._observation_lookup

    @property
    def observation_sink(self) -> Callable[[dict[str, object]], None] | None:
        """Where :meth:`observe` writes rows; ``None`` when it has no database."""
        return self._observation_sink

    def sibling(
        self,
        probe: GpuProbe,
        *,
        leases: LeaseBook | None = None,
        log_plans: bool = False,
    ) -> Planner:
        """A planner over another view of the cards that reads THIS one's history (D88).

        The load-recommended walk plans against a credited probe, a lease-free
        probe or a mode's card set, and each of those used to be a bare
        ``Planner(config, probe)`` with no ``observation_lookup``: the walk
        priced every placement on the formula while the real load, planned by
        the main planner, applied the D51 correction on top -- so a walk could
        choose six slots that the load then refused by 0.03 GiB. A sibling
        asks the same lookup and writes to the same sink, so the walk and the
        load answer from one history.
        """
        return Planner(
            self.config,
            probe,
            observation_sink=self._observation_sink,
            observation_lookup=self._observation_lookup,
            log_plans=log_plans,
            leases=leases,
        )

    @contextlib.contextmanager
    def observation_pass(self) -> Iterator[None]:
        """One planning pass for a caller outside :meth:`plan_load` (D88).

        :meth:`plan_load` opens its own; a caller that sizes slots for a plan
        it already holds (:func:`catalog.slots_for_plan` in the load-recommended
        walk) wraps the sizing in this so the slot count is priced with the
        same D51 corrections the load will apply.
        """
        with self._observation_pass():
            yield

    def parallel_cap(self, record: ModelRecord) -> int:
        """The most slots this planner will ever size ``record`` to (D48 cap)."""
        return self._parallel_cap(record)

    # -- device generations (mixed Blackwell/Ampere splits) ---------------

    @staticmethod
    def _generation_of(gpu: GpuInfo) -> tuple[int, int] | str:
        """What makes two cards "the same generation" for a layer split.

        Compute capability when the probe reports it (12.0 for a 5090, 8.6 for
        a 3090); the product name otherwise. Two identical cards always share
        a generation; a 5090 and a 3090 never do.
        """
        return gpu.compute_capability or gpu.name

    def _split_candidates(
        self, pool: Sequence[int], gpu_map: dict[int, GpuInfo], width: int
    ) -> list[tuple[list[int], bool]]:
        """``(devices, mixed)`` combinations of ``width`` cards from ``pool``.

        ``mixed`` is True when the cards span more than one generation. The
        order is ``planner.mixed_generation_split``'s: same-generation
        combinations first and mixed ones after (``fallback``), mixed ones
        dropped entirely (``never``), or the plain candidate order (``any`` --
        the pre-2026-09-09 walk, in which a 5090+3090 pair was tried before
        the 3090 pair because the candidate order sorts by compute capability
        and then by free VRAM, and a mixed pair sorts ahead of the slower
        pair on both keys).
        """
        policy = self.config.planner.mixed_generation_split
        combos: list[tuple[list[int], bool]] = []
        for combo in _combinations(pool, width):
            generations = {self._generation_of(gpu_map[d]) for d in combo if d in gpu_map}
            combos.append((list(combo), len(generations) > 1))
        if policy == "any":
            return combos
        same = [entry for entry in combos if not entry[1]]
        if policy == "never":
            return same
        return same + [entry for entry in combos if entry[1]]

    def _mixed_note(self, devices: Sequence[int], gpu_map: dict[int, GpuInfo]) -> str:
        names = ", ".join(f"CUDA{d} ({gpu_map[d].name})" for d in devices if d in gpu_map)
        why = (
            "no same-generation placement fit"
            if self.config.planner.mixed_generation_split != "any"
            else "same-generation placements were not preferred "
            "(planner.mixed_generation_split: any)"
        )
        return (
            f"mixed-generation split across {names}: a layer split runs at its "
            f"slowest card's pace plus a sync hop per token, measured here at roughly "
            f"half the speed of a same-generation pair; {why}. Set "
            f"planner.mixed_generation_split to 'never' to refuse such a placement."
        )

    def _pools_span_generations(
        self, pools: Sequence[tuple[list[int], str | None]], gpu_map: dict[int, GpuInfo]
    ) -> bool:
        return any(
            len({self._generation_of(gpu_map[d]) for d in pool if d in gpu_map}) > 1
            for pool, _note in pools
        )

    # -- VRAM accounting -------------------------------------------------

    def estimate(
        self,
        record: ModelRecord,
        *,
        ctx_size: int,
        parallel: int,
        kv_cache_type: KvCacheType,
        kv_cache_type_v: KvCacheType,
        n_devices: int = 1,
        draft: ModelRecord | None = None,
        draft_ctx_size: int | None = None,
        adapters: Sequence[AdapterRecord] = (),
        ubatch: int | None = None,
        kv_unified: bool = False,
    ) -> VramEstimate:
        """Project VRAM for one load.

        Terms, all of which are real allocations on the device:

        * weights -- summed tensor bytes across every shard
        * KV cache + recurrent state -- sized per layer on the *total* context
          (``ctx_size * parallel``); see :func:`kv_alloc_bytes`. With
          ``kv_unified`` (D72) the slots share ONE pool of ``ctx_size`` cells:
          the full-attention layers hold ``ctx_size`` whatever the slot count,
          and what each extra slot adds is its sliding window
          (``window * parallel + ubatch`` cells, as llama.cpp sizes a unified
          SWA cache) and its recurrent state
        * compute/graph buffers -- scratch that scales with model width, plus
          the growth a micro-batch above the engine's 512 costs on every
          device (:func:`ubatch_scratch_bytes`, D40); for a MoE, sized from
          the weights that run plus a per-device floor and attention mask
          (:func:`compute_basis_bytes`, :func:`kq_mask_bytes`, D71)
        * mmproj weights + the image-encoding buffer, for vision models
        * adapter weights
        * draft model weights + its own KV cache
        * a per-GPU CUDA context/cuBLAS workspace charge

        ``ubatch`` is the ``-ub`` the child will be launched with; omitted, it
        is resolved from the record's settings and ``engine.ubatch_size`` (the
        same precedence the supervisor uses), so every caller that does not
        know about micro-batches still gets the right answer.
        """
        meta = record.meta
        if meta is None:
            raise PlannerError(
                f"model '{record.id}' has no parsed GGUF metadata; cannot plan a load"
            )

        planner_cfg = self.config.planner
        # One pool (D72): --ctx-size IS the pool every slot shares. Otherwise
        # --ctx-size is the per-slot window times the slots (D4).
        ctx_total = max(1, ctx_size) if kv_unified else max(1, ctx_size) * max(1, parallel)
        micro_batch = (
            int(ubatch) if ubatch is not None else self.ubatch_for(record, max(1, parallel))
        )

        # A host-resident table (D73) never reaches a GPU: it is neither
        # weights on a device nor part of the width the compute term tracks.
        weights = device_weight_bytes(meta, int(meta.tensor_bytes) or int(record.size_bytes))
        # One call for all four shapes: uniform, iSWA, hybrid, per-layer array.
        # Picking between two formulas here is what let the hybrid case fall
        # through the gap and be charged as if it were uniform.
        kv = kv_alloc_bytes(
            meta,
            ctx_total=ctx_total,
            kv_k=kv_cache_type,
            kv_v=kv_cache_type_v,
            parallel=max(1, parallel),
            ubatch=micro_batch,
        )

        # Graph/activation buffers track model width and batch size far more than
        # depth. A fraction of the weight size is a crude but stable proxy, with a
        # floor so tiny models still get room for their scratch buffers. Above the
        # engine's default micro-batch the scratch grows with -ub on every device,
        # and that growth is charged explicitly rather than folded into the
        # fraction (which is calibrated against loads at the default).
        basis = compute_basis_bytes(meta, weights)
        if basis < weights:
            # A MoE (D71): the fraction applies to the weights that run, not
            # to every expert. What that smaller proxy no longer covers is
            # charged as the allocations it really is: each device's own
            # compute buffer (the floor, per device) and each device's copy
            # of the attention mask, which grows with the context.
            n_dev = max(1, n_devices)
            if kv_unified:
                # A shared pool's mask spans the whole pool (D72): the same
                # [n_kv, n_ubatch] one slot of ctx_size would reserve.
                mask_cells = ctx_total
            else:
                mask_cells = max(1, ctx_size) * (
                    max(1, parallel) if record.settings.kv_unified else 1
                )
            per_dev = kq_mask_bytes(mask_cells, micro_batch)
            indexer = indexer_compute_bytes(
                meta, ctx_total=ctx_total, ubatch=micro_batch, parallel=parallel
            )
            compute = (
                max(
                    planner_cfg.compute_overhead_floor_mb * MB * n_dev,
                    int(basis * planner_cfg.compute_overhead_fraction),
                )
                + max(per_dev, indexer) * n_dev
            )
        else:
            compute = max(
                planner_cfg.compute_overhead_floor_mb * MB,
                int(weights * planner_cfg.compute_overhead_fraction),
            ) + indexer_compute_bytes(
                meta, ctx_total=ctx_total, ubatch=micro_batch, parallel=parallel
            ) * max(1, n_devices)
        compute += ubatch_scratch_bytes(meta, ubatch=micro_batch, n_devices=n_devices)

        mmproj_bytes = 0
        mmproj_compute = 0
        if record.capabilities.vision and record.mmproj_path is not None:
            mmproj_bytes = int(record.mmproj_bytes or 0)
            if mmproj_bytes <= 0:
                # Fallback for records built outside a scan; the registry
                # normally fills mmproj_bytes in.
                try:
                    mmproj_bytes = record.mmproj_path.stat().st_size
                except OSError:
                    mmproj_bytes = 0
            mmproj_compute = planner_cfg.mmproj_compute_mb * MB

        adapter_bytes = 0
        for adapter in adapters:
            adapter_bytes += int(adapter.size_bytes or 0)

        draft_weights = 0
        draft_kv = 0
        if draft is not None and draft.meta is not None:
            # A draft with its own host table (D73) is charged like the target:
            # the table stays in host memory whichever model it belongs to.
            draft_weights = device_weight_bytes(
                draft.meta, int(draft.meta.tensor_bytes) or int(draft.size_bytes)
            )
            # The draft shares the target's context window in practice; sizing its
            # KV on the same total is the conservative choice. llama-server gives
            # the draft the target's slot layout, a shared pool included (D72).
            draft_ctx_total = (draft_ctx_size or ctx_size) * (1 if kv_unified else max(1, parallel))
            # An MTP-only draft head (D74) caches its MTP block(s) alone: the
            # engine's MTP context filters its KV to the layers past the trunk
            # (llama-model.cpp, ``il >= n_layer()``). Its header still says
            # block_count = trunk + nextn, which priced a 49-block head at 49
            # full layers (~20 GB at 200k) for ~0.4 GB of real cache.
            draft_layers = int(draft.meta.n_layer)
            if is_mtp_draft(draft.meta):
                draft_layers = int((draft.meta.extra or {}).get("nextn_predict_layers") or 1)
            draft_kv = estimate_kv_bytes(
                n_layer=draft_layers,
                n_head_kv=draft.meta.n_head_kv or draft.meta.n_head,
                head_dim_k=draft.meta.head_dim_k,
                head_dim_v=draft.meta.head_dim_v,
                ctx_total=draft_ctx_total,
                kv_type_k=kv_cache_type,
                kv_type_v=kv_cache_type_v,
            )

        cuda_context = planner_cfg.cuda_context_mb * MB * max(1, n_devices)

        return VramEstimate(
            weights_bytes=weights,
            kv_bytes=kv,
            compute_bytes=compute,
            mmproj_bytes=mmproj_bytes,
            mmproj_compute_bytes=mmproj_compute,
            adapter_bytes=adapter_bytes,
            draft_weights_bytes=draft_weights,
            draft_kv_bytes=draft_kv,
            cuda_context_bytes=cuda_context,
        )

    # -- capacity ---------------------------------------------------------

    def usable_bytes(self, gpu: GpuInfo, *, forced: bool = False) -> int:
        """Free VRAM minus the configured headroom, exclusions and reservations.

        Headroom is a fraction of *total* rather than of free, so the guard
        means the same thing whether the card is empty or nearly full.

        ``planner.reserved_mb`` is subtracted on top, and always -- it describes
        memory a *neighbour* process needs (ComfyUI, a training job), which does
        not stop being true because someone forced a placement.

        ``planner.excluded_devices`` is different: it is our own placement
        policy, so ``forced=True`` (a per-model ``device_override``) ignores it.
        An explicit choice by the user outranks a default written in config.
        """
        planner_cfg = self.config.planner
        if not forced and gpu.index in planner_cfg.excluded_devices:
            return 0
        headroom = int(gpu.total_bytes * planner_cfg.headroom_fraction)
        reserved = int(planner_cfg.reserved_mb.get(gpu.index, 0)) * MB
        return max(0, gpu.free_bytes - headroom - reserved)

    def _gpu_map(self) -> dict[int, GpuInfo]:
        return {gpu.index: gpu for gpu in self.probe.list_gpus()}

    def _candidate_order(self, gpus: Sequence[GpuInfo]) -> list[int]:
        """GPUs best-first: highest compute capability, then most free VRAM.

        Excluded devices are dropped entirely rather than sorted last: they are
        not a worse option, they are not an option. A ``device_override`` that
        names one still reaches :meth:`_plan_on_devices` directly.
        """
        excluded = set(self.config.planner.excluded_devices)
        return [
            gpu.index
            for gpu in sorted(
                gpus,
                key=lambda g: (
                    -(g.compute_capability or (0, 0))[0],
                    -(g.compute_capability or (0, 0))[1],
                    -self.usable_bytes(g),
                    g.index,
                ),
            )
            if gpu.index not in excluded
        ]

    # -- quantization/hardware affinity -----------------------------------

    def _affinity_for(self, record: ModelRecord) -> QuantAffinity | None:
        """Hardware affinity for this model's quantization family, if any.

        FP4 quants are the motivating case: NVFP4 runs everywhere but only gets
        native tensor-core acceleration on Blackwell, where it is ~6x faster
        than on Ampere (vs ~3x for a plain Q4_0). See
        :func:`studioforge.config.default_quant_affinity` for the measurements.
        """
        table = self.config.planner.quant_affinity
        if not table:
            return None
        quant = (record.quant or "").upper()
        meta_quant = (record.meta.quant_label if record.meta else "").upper()
        for family, affinity in table.items():
            key = family.upper()
            if key and (key in quant or key in meta_quant):
                return affinity
        return None

    def _eligible_for(self, gpu: GpuInfo, affinity: QuantAffinity) -> bool:
        cc = gpu.compute_capability
        if cc is None:
            # Unknown capability: treat as ineligible for a *required* affinity
            # (fail loudly rather than launch something that may not run) but
            # allow it as a fallback when the affinity is only a preference.
            return False
        return cc >= affinity.min_cc_tuple

    def _device_pools(
        self,
        order: list[int],
        gpu_map: dict[int, GpuInfo],
        affinity: QuantAffinity | None,
    ) -> list[tuple[list[int], str | None]]:
        """Candidate device pools, most-preferred first.

        With no affinity there is one pool: every GPU. With a ``prefer``
        affinity, capable GPUs are tried first and the full set second, so a
        model still loads on slower hardware rather than failing. With
        ``require``, only capable GPUs are ever offered.
        """
        if affinity is None:
            return [(order, None)]

        eligible = [i for i in order if self._eligible_for(gpu_map[i], affinity)]
        if affinity.mode == "require":
            if not eligible:
                return []
            return [
                (eligible, f"restricted to compute capability >= {affinity.min_compute_capability}")
            ]

        pools: list[tuple[list[int], str | None]] = []
        if eligible:
            pools.append((eligible, None))
        if len(eligible) != len(order):
            pools.append(
                (
                    order,
                    f"placed on a GPU below compute capability "
                    f"{affinity.min_compute_capability}: this quantization runs but "
                    f"without native acceleration, so expect notably slower prompt "
                    f"processing",
                )
            )
        return pools

    # -- the main entry point ---------------------------------------------

    def plan_load(self, record: ModelRecord, **asked: Any) -> PlanResult:
        """:meth:`_plan_where`, first on the cards the model's curated default is for (D115).

        Those cards are a wish, not a limit: when it cannot go there without unloading
        another model, it is planned as if there were none.
        """
        where = self.card_wish(record) if self.card_wish is not None else {}
        if where:
            settings = record.settings.model_copy(update=where)
            wished = self._plan_where(
                record.model_copy(update={"settings": settings}), **{**asked, "allow_evict": False}
            )
            if isinstance(wished, LoadPlan):
                return wished
        return self._plan_where(record, **asked)

    def _plan_where(
        self,
        record: ModelRecord,
        *,
        ctx_size: int | None = None,
        kv_cache_type: KvCacheType | None = None,
        kv_cache_type_v: KvCacheType | None = None,
        parallel: int | None = None,
        loaded: Sequence[InstanceInfo] = (),
        draft: ModelRecord | None = None,
        adapters: Sequence[AdapterRecord] = (),
        allow_evict: bool | None = None,
        reload_of: str | None = None,
        evict_busy: bool = False,
        source: str | None = None,
        parallel_auto: bool = False,
        priority: int = PRIORITY_BACKGROUND,
        override_chosen_by_server: bool = False,
        kv_unified: bool = False,
    ) -> PlanResult:
        """Decide where (and whether) a model can be loaded.

        Returns a :class:`LoadPlan` on success or a :class:`LoadRejected`
        carrying the numbers and concrete next steps. Because there is no CPU
        fallback, a rejection is terminal for the requested settings -- so it
        must always be actionable.

        When the model is a *thinking* model and nobody asked for a specific
        context, a larger default is tried first (see
        :attr:`THINKING_DEFAULT_CTX`) and the ordinary default is used if it
        does not fit. Preferring a bigger window must never turn a load that
        would have worked into a rejection.

        ``reload_of`` names a model whose running instance is about to be
        replaced by this plan (a forced reload, D30). The plan is made *as if
        that child were already gone*: its planned footprint is credited back
        to the GPUs it sits on, it is neither an eviction candidate nor a
        pinned obstacle, and its pid still counts as ours in the VRAM-holder
        attribution. The returned plan lists it first in
        ``evict_model_ids`` so the caller stops it on the way to spawning --
        which means a refusal leaves the resident child running, instead of
        the old unload-then-plan order that left the model unloaded whenever
        the reload was refused.

        Cards leased to someone other than this model (D43) are absent from
        every placement, and a ``device_override`` naming one is refused with
        the lease named. ``parallel_auto`` -- set for a leased model -- treats
        an integer ``models.default_parallel`` as ``auto``: the cards are that
        model's alone, so the estimator sizes its slots.

        ``priority`` is the load's tier (D46). A chat or agent load (1 or 2)
        plans *as if every idle lower-tier resident were already gone* -- the
        same credit ``reload_of`` gets -- so it takes the placement an idle
        box would have given it instead of squeezing in beside background
        models; the lower-tier residents actually sitting on the chosen cards
        land in ``evict_model_ids``, and the ones elsewhere stay loaded. It
        also makes eviction first-class for this load regardless of
        ``planner.on_insufficient`` (an explicit ``allow_evict`` still wins),
        and restricts every eviction ladder to equal-or-lower tiers.

        ``override_chosen_by_server`` says the ``device_override`` on
        ``record`` is a candidate this server put there -- a
        ``load_recommended`` mode (:func:`placements.forced_onto`) -- rather
        than one the caller or the model's saved settings supplied. It changes
        only the words of a lease refusal: "load without the device override"
        is advice for a caller who sent one, and addressed to one who did not
        it cost the 2026-09-12 incident most of its diagnosis time (D64).

        ``kv_unified`` plans the slots as ONE shared KV pool of ``ctx_size``
        tokens rather than ``ctx_size`` each (D72): the plan carries
        ``kv_unified=True``, the child is launched with ``--ctx-size ctx_size
        --kv-unified``, and the estimate charges one pool plus each extra
        slot's sliding window and recurrent state. Off, nothing changes.
        """
        blocked = self._leased_away(record)
        forced = set(record.settings.device_override or ())
        if forced & blocked:
            return self._leased_rejection(
                record,
                sorted(forced & blocked),
                placement=sorted(forced),
                chosen_by_server=override_chosen_by_server,
            )

        evict_allowed = (
            allow_evict
            if allow_evict is not None
            else (priority < PRIORITY_BACKGROUND or self.config.planner.on_insufficient == "evict")
        )

        resident = (
            next((i for i in loaded if i.model_id == reload_of), None)
            if reload_of is not None
            else None
        )
        others = [i for i in loaded if resident is None or i.model_id != reload_of]

        # D46 preemption: the lower-tier idle residents this load may displace
        # for the fastest placement. Strictly lower tiers only -- an equal-tier
        # resident is displaced by the ordinary ladder when the fit demands it,
        # never just for a nicer split.
        preempt: list[InstanceInfo] = []
        if priority < PRIORITY_BACKGROUND and evict_allowed:
            # Idle-only, always -- even under force. Preemption displaces for a
            # *nicer placement*; D36 allows interrupting a stream only when the
            # fit genuinely demands it, and that path is the eviction ladder
            # below, which still honours ``evict_busy``.
            preempt = self._evictable(
                others, include_busy=False, for_priority=priority + 1, for_model=record.id
            )
        preempt_ids = {i.model_id for i in preempt}

        credited = ([resident] if resident is not None else []) + preempt
        gpus_view = self._gpus_as_if_gone(credited) if credited else None
        if blocked:
            live = gpus_view if gpus_view is not None else list(self.probe.list_gpus())
            gpus_view = [g for g in live if g.index not in blocked]
        allowed = record.settings.allowed_devices
        if allowed is not None and not forced:
            # The soft cousin of device_override: a SET the planner may choose
            # within, so a big model with otherwise-null settings cannot
            # sprawl onto cards its owner never meant for it. An explicit
            # device_override outranks it, the same way it outranks
            # planner.excluded_devices (explicit beats policy).
            #
            # Two things arrive here and the wording below belongs to neither
            # in particular: the model's own saved setting, and a one-shot
            # ``allowed_devices`` on this load request, which the manager
            # narrows and stamps onto a throwaway copy of the record (D59).
            # Same set, same rules, so the messages say "allowed_devices"
            # rather than "the model's" -- naming a saved setting the caller
            # may not have written is the kind of small lie that sends someone
            # editing the wrong thing.
            allowed_set = {int(d) for d in allowed}
            live = gpus_view if gpus_view is not None else list(self.probe.list_gpus())
            gpus_view = [g for g in live if g.index in allowed_set]
            if not gpus_view:
                return self._note_leases(
                    LoadRejected(
                        model_id=record.id,
                        reason=(
                            f"allowed_devices {sorted(allowed_set)} matches no "
                            f"usable GPU right now (leases or planner.excluded_devices may "
                            f"have taken them)"
                        ),
                        suggestions=[
                            "widen or clear allowed_devices -- the model's setting, or "
                            "this request's own -- or free one of the cards it names"
                        ],
                        # Only when no lease is involved: _note_leases stamps
                        # ``gpu_leased`` over this when one of the cards
                        # allowed_devices names is leased away, because that is
                        # the more specific -- and waitable -- cause.
                        reason_code="allowed_devices_unavailable",
                    ),
                    blocked,
                    allowed=allowed_set,
                )
        own = [i.pid for i in credited if i.pid is not None]
        with self._observation_pass():
            result = self._plan_load(
                record,
                ctx_size=ctx_size,
                kv_cache_type=kv_cache_type,
                kv_cache_type_v=kv_cache_type_v,
                parallel=parallel,
                loaded=[i for i in others if i.model_id not in preempt_ids],
                draft=draft,
                adapters=adapters,
                allow_evict=evict_allowed,
                gpus=gpus_view,
                extra_own_pids=own,
                evict_busy=evict_busy,
                source=source,
                parallel_auto=parallel_auto,
                priority=priority,
                kv_unified=kv_unified,
            )
        if isinstance(result, LoadPlan):
            if reload_of is not None and resident is not None:
                if reload_of not in result.evict_model_ids:
                    result.evict_model_ids.insert(0, reload_of)
                credit = sum(self.instance_footprint(resident).values())
                result.notes.append(
                    f"forced reload: planned as if the running instance of {reload_of} "
                    f"were already unloaded ({round(credit / MB)} MB credited back)"
                )
            if preempt:
                chosen = set(result.devices)
                displaced = [
                    i
                    for i in preempt
                    if any(
                        dev in chosen and amount > 0
                        for dev, amount in self.instance_footprint(i).items()
                    )
                ]
                for victim in displaced:
                    if victim.model_id not in result.evict_model_ids:
                        result.evict_model_ids.append(victim.model_id)
                if displaced:
                    result.notes.append(
                        f"priority {priority} load: displacing lower-priority "
                        + ", ".join(i.model_id for i in displaced)
                        + f" from CUDA {sorted(chosen)} for the fastest placement; "
                        f"recently active ones are reloaded afterwards where they fit"
                    )
            if allowed is not None and not forced:
                result.notes.append(
                    f"placement restricted to CUDA {sorted({int(d) for d in allowed})} "
                    f"by allowed_devices"
                )
            self._grade_placement(result, gpus_view)
        # The cards this load could have used, for the gpu_leased verdict: a
        # device_override IS that set (it outranks allowed_devices and
        # excluded_devices alike, and a clash was already refused above), so a
        # forced placement that simply does not fit is never blamed on a
        # lease standing on cards it was never going to touch.
        if forced:
            usable: set[int] | None = forced
        elif allowed is not None:
            usable = {int(d) for d in allowed}
        else:
            usable = None
        return self._note_leases(result, blocked, allowed=usable)

    def _grade_placement(self, plan: LoadPlan, gpus_view: Sequence[GpuInfo] | None) -> None:
        """Stamp ``placement_tier`` and say so when a split mixes generations.

        Measured on this rig: a 5090+3090 split generates at roughly half the
        pace of a same-generation placement, and nothing used to warn -- the
        load "worked" and the slowness surfaced as a different complaint.
        """
        gpus = list(gpus_view) if gpus_view is not None else list(self.probe.list_gpus())
        caps: dict[int, tuple[int, int]] = {
            g.index: g.compute_capability for g in gpus if g.compute_capability is not None
        }
        majors = {caps[d][0] for d in plan.devices if d in caps}
        if len(plan.devices) > 1 and len(majors) > 1:
            plan.placement_tier = "degraded"
            named = ", ".join(
                f"CUDA{d} sm_{caps[d][0]}{caps[d][1]}" for d in plan.devices if d in caps
            )
            plan.notes.append(
                f"mixed-generation split ({named}): expect roughly the slower "
                f"card's generation speed -- about half, measured on this rig"
            )
        else:
            plan.placement_tier = "optimal"

    # -- GPU leases (D43) --------------------------------------------------

    def _leased_away(self, record: ModelRecord) -> frozenset[int]:
        """Devices a standing lease holds for someone other than ``record``."""
        if self.leases is None:
            return frozenset()
        return frozenset(self.leases.blocked_for(record.id))

    def _gpus_without(self, blocked: frozenset[int]) -> list[GpuInfo] | None:
        """The live GPU list minus leased-away cards; ``None`` (= live) when none are."""
        if not blocked:
            return None
        return [g for g in self.probe.list_gpus() if g.index not in blocked]

    def _lease_lines(self, blocked: frozenset[int]) -> list[str]:
        """One actionable line per lease standing in the way."""
        if self.leases is None or not blocked:
            return []
        lines: list[str] = []
        for lease in self.leases.all():
            held = sorted(set(lease.devices) & blocked)
            if not held:
                continue
            who = lease.holder
            if lease.model_ids:
                who += f" for {', '.join(lease.model_ids)}"
            if lease.reason:
                who += f" ({lease.reason})"
            ends = (
                f"it is released automatically once idle for {int(lease.idle_ttl_s)} s"
                if lease.idle_ttl_s is not None
                else "it stands until released"
            )
            lines.append(
                f"CUDA {held} is leased to {who} -- lease {lease.id}; {ends}, or now via "
                f"DELETE /api/leases/{lease.id} (the release_gpus tool)"
            )
        return lines

    def _blocking_leases(self, blocked: frozenset[int]) -> list[dict[str, Any]]:
        """The ``lease_view`` of every lease holding one of ``blocked``.

        Attached to a refusal so a client backs off against a fact -- an
        ``expires_at`` and a ``retry_after_s`` -- rather than substring-matching
        the word "leased" out of the prose (D53).
        """
        if self.leases is None or not blocked:
            return []
        return [lease_view(lease) for lease in self.leases.all() if set(lease.devices) & blocked]

    def _lease_candidates(self, allowed: set[int] | frozenset[int] | None) -> set[int]:
        """The cards this load could have used if no lease stood.

        Live cards, narrowed by the model's ``allowed_devices`` when it has one
        and by ``planner.excluded_devices`` when it does not (an explicit
        allow-list outranks the policy exclusion, exactly as it does in
        placement). Empty when the probe cannot be asked -- which makes the
        caller stamp nothing, the right answer when we do not know.
        """
        try:
            live = {g.index for g in self.probe.list_gpus()}
        except Exception:  # noqa: BLE001 - a sick probe must not break a refusal
            return set()
        if allowed is not None:
            return live & {int(d) for d in allowed}
        return live - set(self.config.planner.excluded_devices)

    def _note_leases(
        self,
        result: PlanResult,
        blocked: frozenset[int],
        *,
        allowed: set[int] | frozenset[int] | None = None,
    ) -> PlanResult:
        """Say which cards a lease took away, on a plan and on a refusal alike.

        On a refusal it also stamps the machine-readable half -- ``gpu_leased``
        plus the lease records -- but **only when the leases took every card
        this load could have used**. A lease standing on some other card while
        a model genuinely does not fit is context, not cause, and calling that
        refusal ``gpu_leased`` would send a client away to wait for a release
        that will not change the answer.
        """
        if not blocked:
            return result
        lines = self._lease_lines(blocked)
        if isinstance(result, LoadRejected):
            result.suggestions.extend(lines)
            candidates = self._lease_candidates(allowed)
            if candidates and candidates <= blocked:
                result.leases = self._blocking_leases(frozenset(candidates))
                # A lease outranks whatever coarser code got there first: it is
                # the specific, waitable cause, and the only one with a clock.
                result.reason_code = "gpu_leased"
        else:
            result.notes.extend(lines)
        return result

    def lease_lines(self, devices: Sequence[int]) -> list[str]:
        """One actionable line per lease holding one of ``devices`` for someone else.

        The public face of the note the planner already writes on a plan that
        lost cards to a lease, for a caller that needs the same sentence about a
        placement it chose itself (``load_recommended``'s walk, D64).
        """
        return self._lease_lines(frozenset(int(d) for d in devices))

    def blocking_leases(self, devices: Sequence[int]) -> list[dict[str, Any]]:
        """The ``lease_view`` of every lease holding one of ``devices`` (D53/D64)."""
        return self._blocking_leases(frozenset(int(d) for d in devices))

    def _leased_rejection(
        self,
        record: ModelRecord,
        clash: list[int],
        *,
        placement: list[int] | None = None,
        chosen_by_server: bool = False,
    ) -> LoadRejected:
        """A forced placement onto someone else's leased card is refused, not honoured.

        The "load without the device override" advice is given only when the
        override was the caller's (or the model's saved setting): a placement
        this server chose for itself has no override the caller could drop
        (D64).
        """
        if chosen_by_server:
            reason = (
                f"the placement on CUDA {placement or clash} needs CUDA {clash}, which is "
                f"leased to someone else; a lease is not a default to override, it is a "
                f"promise to its holder"
            )
            suggestions = self._lease_lines(frozenset(clash))
        else:
            reason = (
                f"the requested placement names CUDA {clash}, which is leased to someone "
                f"else; a lease is not a default to override, it is a promise to its holder"
            )
            suggestions = [
                *self._lease_lines(frozenset(clash)),
                "load without the device override and let the planner place it elsewhere",
            ]
        rejection = LoadRejected(
            model_id=record.id,
            reason=reason,
            suggestions=suggestions,
            reason_code="gpu_leased",
            leases=self._blocking_leases(frozenset(clash)),
        )
        # A server-chosen candidate refused here is one mode of a walk that
        # goes on to the next one -- an INFO line per mode per round would be
        # the D16 flood; the walk logs its own decision. A preview planner
        # (log_plans=False) refuses the same saved override on every catalog
        # build, so it says it at DEBUG too (D69 §8).
        (log.debug if chosen_by_server or not self._log_plans else log.info)(
            "load rejected: device leased to another holder",
            model_id=record.id,
            devices=clash,
        )
        return rejection

    def _gpus_as_if_gone(self, residents: Sequence[InstanceInfo]) -> list[GpuInfo]:
        """The live GPU list with the planned footprints credited as free.

        The footprint is each instance's own plan (:meth:`instance_footprint`),
        the same figure the eviction ladder credits for a victim; the truth is
        whatever the driver releases when the child exits, and a plan made on
        the estimate meets the same one-retry OOM path a post-eviction plan
        does. One instance for a forced reload (D30); the reload target plus
        every preemptable lower-tier resident for a priority load (D46).
        """
        gpus = list(self.probe.list_gpus())
        footprint: dict[int, int] = {}
        for resident in residents:
            for dev, amount in self.instance_footprint(resident).items():
                footprint[dev] = footprint.get(dev, 0) + amount
        if not footprint:
            return gpus
        view: list[GpuInfo] = []
        for gpu in gpus:
            credit = int(footprint.get(gpu.index, 0))
            if credit <= 0:
                view.append(gpu)
                continue
            view.append(
                gpu.model_copy(
                    update={
                        "free_bytes": min(gpu.total_bytes, gpu.free_bytes + credit),
                        "used_bytes": max(0, gpu.used_bytes - credit),
                    }
                )
            )
        return view

    def _plan_load(
        self,
        record: ModelRecord,
        *,
        ctx_size: int | None,
        kv_cache_type: KvCacheType | None,
        kv_cache_type_v: KvCacheType | None,
        parallel: int | None,
        loaded: Sequence[InstanceInfo],
        draft: ModelRecord | None,
        adapters: Sequence[AdapterRecord],
        allow_evict: bool,
        gpus: Sequence[GpuInfo] | None = None,
        extra_own_pids: Sequence[int] = (),
        evict_busy: bool = False,
        source: str | None = None,
        parallel_auto: bool = False,
        priority: int = PRIORITY_BACKGROUND,
        kv_unified: bool = False,
    ) -> PlanResult:
        """:meth:`plan_load` proper; ``gpus``/``extra_own_pids`` are the reload view."""
        if kv_geometry_unknown(record.meta):
            # Every rung has a context, and a context with no KV cache is a
            # weights-only "fit" the load would then contradict (D69 §11).
            return kv_geometry_rejection(record)
        settings = record.settings
        defaults = self.config.models

        requested_ctx = ctx_size or settings.ctx_size
        slots, auto_parallel = self._resolve_parallel(record, parallel, force_auto=parallel_auto)
        kv_k: KvCacheType = (
            kv_cache_type or settings.kv_cache_type or defaults.default_kv_cache_type
        )
        kv_v: KvCacheType = kv_cache_type_v or settings.kv_cache_type_v or kv_k
        # Resolved by plan_load -- the ONE place the default (config policy,
        # plus D46's tier clause) lives; a second lookalike resolution here
        # would silently diverge on the priority rule.
        evict_allowed = allow_evict

        ladder = self._context_ladder(record, requested_ctx)
        min_ctx = settings.min_ctx if ctx_size is None else None
        if min_ctx:
            # The floor a fallback model must not serve below: a window that
            # "works" per turn and then shreds a long session through
            # compaction is worse than a refusal the client can route around.
            # Only when the request named no ctx_size -- an explicit ask is
            # honoured verbatim (D14).
            ladder = [c for c in ladder if c >= int(min_ctx)] or [int(min_ctx)]
        aim = ladder[0]
        floor = ladder[-1]
        thinking = bool(record.capabilities.thinking)
        # Context first, then KV quality. At each rung the best-quality cache
        # that still fits is used, so a model only pays for quantization when
        # the window it wants genuinely cannot be afforded any other way.
        kv_options = self._kv_options(kv_k, kv_v)
        tried: list[str] = []

        # Pass 1: the whole ladder with eviction DISABLED, floor included. A
        # roomier context is a nicety and must never be the reason another
        # model gets unloaded (D14) -- so nothing here may evict, not even the
        # floor. Aiming high therefore cannot turn a load that would have
        # worked into a rejection.
        for ctx in ladder:
            for cand_k, cand_v in kv_options:
                tried.append(f"{ctx}/{cand_k}")
                attempt = self._plan_at_ctx(
                    record,
                    ctx=ctx,
                    slots=slots,
                    kv_k=cand_k,
                    kv_v=cand_v,
                    loaded=loaded,
                    draft=draft,
                    adapters=adapters,
                    evict_allowed=False,
                    auto_parallel=auto_parallel,
                    terminal=False,
                    gpus=gpus,
                    extra_own_pids=extra_own_pids,
                    evict_busy=evict_busy,
                    priority=priority,
                    kv_unified=kv_unified,
                    extra_notes=self._rung_notes(
                        ctx, aim, floor, thinking=thinking, kv_k=cand_k, kv_options=kv_options
                    ),
                )
                if isinstance(attempt, LoadPlan):
                    self._log_plan(record, attempt, tried, source=source)
                    return attempt

        if not evict_allowed:
            return self._min_ctx_noted(
                min_ctx,
                self._terminal_rejection(
                    record,
                    ctx=floor,
                    slots=slots,
                    kv_k=kv_options[0][0],
                    kv_v=kv_options[0][1],
                    loaded=loaded,
                    draft=draft,
                    adapters=adapters,
                    evict_allowed=False,
                    auto_parallel=auto_parallel,
                    aim=aim,
                    floor=floor,
                    tried=tried,
                    gpus=gpus,
                    extra_own_pids=extra_own_pids,
                    evict_busy=evict_busy,
                    source=source,
                    priority=priority,
                    kv_unified=kv_unified,
                ),
            )

        # Pass 2 (DECISIONS.md D16): even the floor does not fit, so eviction is
        # now DECIDED -- the choice is no longer "evict or not" but "having
        # evicted, what context do we get?". Re-walk the same ladder against
        # available + reclaimable and take the highest rung that fits. Loading
        # at the 8192 floor after freeing 19 GB, when 65536 would have fitted
        # for the identical cost, is the defect this pass exists to fix.
        reclaimable = self._reclaimable_bytes(
            loaded, evict_busy=evict_busy, for_priority=priority, for_model=record.id
        )
        for ctx in ladder:
            for cand_k, cand_v in kv_options:
                tried.append(f"{ctx}/{cand_k}+evict")
                attempt = self._plan_at_ctx(
                    record,
                    ctx=ctx,
                    slots=slots,
                    kv_k=cand_k,
                    kv_v=cand_v,
                    loaded=loaded,
                    draft=draft,
                    adapters=adapters,
                    evict_allowed=True,
                    auto_parallel=auto_parallel,
                    terminal=False,
                    gpus=gpus,
                    extra_own_pids=extra_own_pids,
                    evict_busy=evict_busy,
                    priority=priority,
                    kv_unified=kv_unified,
                    extra_notes=self._rung_notes(
                        ctx, aim, floor, thinking=thinking, kv_k=cand_k, kv_options=kv_options
                    ),
                )
                if isinstance(attempt, LoadPlan):
                    victims = ", ".join(attempt.evict_model_ids) or "nothing"
                    freed_mb = round(reclaimable / MB)
                    attempt.notes.append(
                        f"re-planned after eviction: freeing {victims} released "
                        f"{freed_mb} MB, which reaches {attempt.ctx_size} tokens "
                        f"rather than the {floor} floor"
                    )
                    # Through the log_plans flag like "load planned" (D69 §8): a
                    # catalog, placements or fit preview plans every model against
                    # hypothetical victims, and at INFO those lines read like real
                    # evictions (560 of 1585 lines on 2026-09-20).
                    emit = log.info if self._log_plans else log.debug
                    emit(
                        "re-planned after eviction",
                        model_id=record.id,
                        evicting=attempt.evict_model_ids,
                        frees_mb=freed_mb,
                        ctx=attempt.ctx_size,
                        kv=attempt.kv_cache_type,
                        parallel=attempt.parallel,
                        floor_ctx=floor,
                        devices=attempt.devices,
                        detail=(
                            f"evicting {victims} frees {freed_mb} MB -> re-planned "
                            f"ctx={attempt.ctx_size} kv={attempt.kv_cache_type}"
                        ),
                    )
                    self._log_plan(record, attempt, tried, source=source)
                    return attempt

        return self._min_ctx_noted(
            min_ctx,
            self._terminal_rejection(
                record,
                ctx=floor,
                slots=slots,
                kv_k=kv_options[0][0],
                kv_v=kv_options[0][1],
                loaded=loaded,
                draft=draft,
                adapters=adapters,
                evict_allowed=True,
                auto_parallel=auto_parallel,
                aim=aim,
                floor=floor,
                tried=tried,
                gpus=gpus,
                extra_own_pids=extra_own_pids,
                evict_busy=evict_busy,
                source=source,
                priority=priority,
                kv_unified=kv_unified,
            ),
        )

    @staticmethod
    def _min_ctx_noted(min_ctx: int | None, result: PlanResult) -> PlanResult:
        """Name ``settings.min_ctx`` in a refusal it caused.

        Without the line, "not even the floor fits" reads as a VRAM problem
        when the actual obstacle is the model's own configured floor.
        """
        if min_ctx and isinstance(result, LoadRejected):
            result.suggestions.append(
                f"the model's settings.min_ctx = {int(min_ctx)} refuses any smaller "
                f"window; lower or clear it to let the context ladder step down, or "
                f"free VRAM until {int(min_ctx)} fits"
            )
        return result

    # -- plan_load helpers -------------------------------------------------

    def _resolve_parallel(
        self, record: ModelRecord, parallel: int | None, *, force_auto: bool = False
    ) -> tuple[int, bool]:
        """``(slots, auto)`` for this load.

        An explicit slot count from anywhere -- the request, the per-model
        settings, or an integer ``models.default_parallel`` -- is used verbatim
        and switches the estimator off entirely (the D14 "explicit value is
        honoured" invariant). Only ``models.default_parallel: auto`` hands the
        decision to :meth:`Planner.size_slots`, and even then the fit is decided
        at the requested count *before* any slot is added and the walk floors at
        one slot -- so auto can never reject a load that a single slot would
        have allowed.
        """
        explicit = parallel or record.settings.parallel
        if explicit:
            return int(explicit), False
        if force_auto:
            # A leased model (D43): the cards are its alone, so an integer
            # models.default_parallel -- a rig-wide caution -- does not apply.
            return 1, True
        configured = self.config.models.default_parallel
        if isinstance(configured, str):  # "auto"
            return 1, True
        return max(1, int(configured)), False

    def _parallel_cap(self, record: ModelRecord) -> int:
        per_model = record.settings.max_parallel_cap
        if per_model is not None and per_model >= 1:
            return min(MAX_PARALLEL_CAP, int(per_model))
        return MAX_PARALLEL_CAP

    def _rung_notes(
        self,
        ctx: int,
        aim: int,
        floor: int,
        *,
        thinking: bool,
        kv_k: KvCacheType,
        kv_options: Sequence[tuple[KvCacheType, KvCacheType]],
    ) -> list[str]:
        notes: list[str] = []
        if ctx != floor:
            notes.append(self._ctx_note(ctx, aim, floor, thinking=thinking))
        elif aim > floor:
            notes.append(
                f"wanted up to {aim} tokens of context but only {floor} fits in the "
                f"VRAM available right now"
            )
        if len(kv_options) > 1 and kv_k != KV_QUALITY_LADDER[0][0]:
            notes.append(
                f"KV cache set to {kv_k} automatically: the best-quality cache "
                f"that reaches {ctx} tokens here."
            )
        return notes

    def _reclaimable_bytes(
        self,
        loaded: Sequence[InstanceInfo],
        *,
        evict_busy: bool = False,
        for_priority: int | None = None,
        for_model: str | None = None,
    ) -> int:
        """VRAM the planner is allowed to take back by evicting idle models."""
        total = 0
        for instance in self._evictable(
            loaded, include_busy=evict_busy, for_priority=for_priority, for_model=for_model
        ):
            total += sum(self.instance_footprint(instance).values())
        return total

    def _terminal_rejection(
        self,
        record: ModelRecord,
        *,
        ctx: int,
        slots: int,
        kv_k: KvCacheType,
        kv_v: KvCacheType,
        loaded: Sequence[InstanceInfo],
        draft: ModelRecord | None,
        adapters: Sequence[AdapterRecord],
        evict_allowed: bool,
        auto_parallel: bool,
        aim: int,
        floor: int,
        tried: Sequence[str],
        gpus: Sequence[GpuInfo] | None = None,
        extra_own_pids: Sequence[int] = (),
        evict_busy: bool = False,
        source: str | None = None,
        priority: int = PRIORITY_BACKGROUND,
        kv_unified: bool = False,
    ) -> PlanResult:
        """Recompute the floor rung as the *terminal* refusal, and log it.

        The ladder walk rejects a dozen rungs on the way down; those are
        working notes, not answers, so they are computed cheaply and logged at
        DEBUG. Exactly one refusal reaches the caller, and that one pays for
        the full diagnosis -- the VRAM-holder enumeration in particular, which
        costs an NVML process walk per call and is the actual answer to "why
        did this stop working" on a shared box.
        """
        result = self._plan_at_ctx(
            record,
            ctx=ctx,
            slots=slots,
            kv_k=kv_k,
            kv_v=kv_v,
            loaded=loaded,
            draft=draft,
            adapters=adapters,
            evict_allowed=evict_allowed,
            auto_parallel=auto_parallel,
            terminal=True,
            gpus=gpus,
            extra_own_pids=extra_own_pids,
            priority=priority,
            kv_unified=kv_unified,
            extra_notes=(
                [
                    f"wanted up to {aim} tokens of context but not even the {floor} "
                    f"floor fits in the VRAM available right now"
                ]
                if aim > floor
                else []
            ),
        )
        if isinstance(result, LoadPlan):  # pragma: no cover - VRAM freed mid-walk
            # Something released memory between the ladder walk and this
            # recomputation. Take it: refusing a load that now fits, because an
            # earlier arithmetic pass said otherwise, would be a lie about the
            # present state of the machine.
            self._log_plan(record, result, tried)
            return result
        emit = log.info if self._log_plans else log.debug
        emit(
            "load rejected",
            model_id=record.id,
            required_mb=round(result.required_bytes / MB),
            available_mb=round(result.available_bytes / MB),
            ctx=ctx,
            rungs_tried=len(tried),
            rungs=list(tried),
            evict_allowed=evict_allowed,
            breakdown=result.estimate.breakdown_mb(),
        )
        return result

    def _log_plan(
        self,
        record: ModelRecord,
        plan: LoadPlan,
        tried: Sequence[str],
        source: str | None = None,
    ) -> None:
        """One INFO line per plan: what was tried, and what was chosen.

        Replaces the per-rung ``load rejected`` spam (fifteen INFO lines for one
        ordinary ladder walk, none of them the answer). The rejected rungs are
        still in the record -- as one ``rungs`` field on the line that matters.
        """
        emit = log.info if self._log_plans else log.debug
        emit(
            "load planned",
            model_id=record.id,
            # WHO asked. The 2026-08-19 log review could not tell an OpenClaw
            # load from the GUI's from a JIT one, on a box several clients
            # share; "a 262144-token model appeared on three GPUs" with no
            # requester is not a diagnosable event.
            source=source,
            chosen=(
                f"ctx={plan.ctx_size} kv={plan.kv_cache_type} parallel={plan.parallel}"
                # A shared pool reads differently from N slots of ctx (D72).
                + (" kv_unified" if plan.kv_unified else "")
            ),
            devices=plan.devices,
            rungs_tried=len(tried),
            rungs=list(tried),
            max_parallel=plan.max_parallel,
            parallel_limited_by=plan.parallel_limited_by,
            evicting=plan.evict_model_ids,
            estimate_mb=round(plan.estimate.total_bytes / MB),
        )

    def _kv_options(
        self, kv_k: KvCacheType, kv_v: KvCacheType
    ) -> list[tuple[KvCacheType, KvCacheType]]:
        """KV cache types to try, best quality first.

        An explicit type is used verbatim -- one option, no substitution. Only
        ``"auto"`` fans out, and it fans out over
        :data:`~studioforge.core.kv_sensitivity.KV_QUALITY_LADDER`::

            f16/f16  ->  q8_0/q8_0  ->  q8_0 K + q4_0 V

        The symmetric ``q4_0/q4_0`` rung this used to end on is **gone** (D36).
        K and V are not equally sensitive: a q4_0 **K** cache alone drops
        Qwen2.5-7B to 11.7% token agreement with its f16 self, while a q4_0
        **V** cache alone is nearly free (llama.cpp #23470). Fanning out over
        matched pairs therefore skipped the one useful cheap rung and offered
        the one rung that ruins the model -- and because a q4_0 cache reaches
        the biggest window, that was the rung the catalog then recommended. A
        q4_0 K cache is still reachable by setting it explicitly, which this
        method honours verbatim like every other explicit value.
        """
        if kv_k != "auto" and kv_v != "auto":
            return [(kv_k, kv_v)]
        return list(KV_QUALITY_LADDER)

    def _ctx_note(self, ctx: int, aim: int, floor: int, *, thinking: bool) -> str:
        why = (
            "this is a thinking model and reasons before answering, so a small "
            "window truncates the chain of thought and the answer with it"
            if thinking
            else "agent workloads carry long tool transcripts"
        )
        return (
            f"context set to {ctx} rather than the {floor} floor because {why}. "
            f"The aim is {aim}; the largest size that fits in VRAM is used. "
            f"Set a per-model ctx_size to pin an exact value."
        )

    def _context_ladder(self, record: ModelRecord, requested_ctx: int | None) -> list[int]:
        """Candidate contexts, largest first, ending at the floor.

        An explicit request is honoured exactly -- asking for 4096 must give
        4096, not a silent upgrade. Otherwise the ladder starts at
        ``models.target_ctx`` (clamped to the model's trained window, because
        going past it needs RoPE scaling and quietly degrades quality) and
        halves down to ``models.default_ctx``.
        """
        defaults = self.config.models
        floor = max(1, int(defaults.default_ctx))
        trained_window = record.meta.n_ctx_train if record.meta else 0
        if trained_window and trained_window > 0:
            # Hardware tuning raises default_ctx on a big rig, which could push
            # the FLOOR past a small model's trained window and launch it
            # beyond what it was trained for without anyone asking.
            floor = min(floor, int(trained_window))
        if requested_ctx:
            return [int(requested_ctx)]

        aim = int(getattr(defaults, "target_ctx", 0) or 0)
        if record.capabilities.thinking:
            aim = max(aim, int(getattr(defaults, "thinking_default_ctx", 0) or 0))
        trained = record.meta.n_ctx_train if record.meta else 0
        if trained > 0:
            aim = min(aim, trained) if aim else trained
        if aim <= floor:
            return [floor]

        rungs: list[int] = []
        ctx = aim
        while ctx > floor:
            rungs.append(ctx)
            ctx //= 2
        rungs.append(floor)
        return rungs

    def _thinking_ctx(self, record: ModelRecord) -> int | None:
        """The elevated default context for a thinking model, or ``None``.

        ``None`` whenever the boost would be pointless or wrong: a non-thinking
        model, a global default that is already at least as large, or a model
        whose trained window is smaller than the boost (in which case the
        clamped value is used, and only if it still beats the default).
        """
        if not record.capabilities.thinking:
            return None
        wanted = int(
            getattr(self.config.models, "thinking_default_ctx", THINKING_DEFAULT_CTX)
            or THINKING_DEFAULT_CTX
        )
        trained = record.meta.n_ctx_train if record.meta else 0
        if trained > 0:
            wanted = min(wanted, trained)
        if wanted <= self.config.models.default_ctx:
            return None
        return wanted

    def _plan_at_ctx(
        self,
        record: ModelRecord,
        *,
        ctx: int,
        slots: int,
        kv_k: KvCacheType,
        kv_v: KvCacheType,
        loaded: Sequence[InstanceInfo],
        draft: ModelRecord | None,
        adapters: Sequence[AdapterRecord],
        evict_allowed: bool,
        extra_notes: Sequence[str] = (),
        auto_parallel: bool = False,
        terminal: bool = True,
        gpus: Sequence[GpuInfo] | None = None,
        extra_own_pids: Sequence[int] = (),
        evict_busy: bool = False,
        priority: int = PRIORITY_BACKGROUND,
        kv_unified: bool = False,
    ) -> PlanResult:
        """Plan a load at one specific context size.

        ``gpus`` is the live probe unless a caller hands in a view (the forced
        reload credits the resident child's footprint back, see
        :meth:`plan_load`); ``extra_own_pids`` are pids that count as ours in
        the holder attribution beyond those in ``loaded``.

        ``prefer_single_gpu`` (per-model setting, falling back to
        ``planner.prefer_single_gpu``) governs the primary placement walk only.
        The eviction-fallback round below still tries single-card placements
        before splits regardless of the flag: there the alternative is refusing
        the load outright, so the cheap option is always worth a try.

        ``kv_unified`` plans the slots as one shared pool of ``ctx`` (D72).
        """
        settings = record.settings

        gpus = list(gpus) if gpus is not None else self.probe.list_gpus()
        if not gpus:
            estimate = self._safe_estimate(
                record,
                ctx,
                slots,
                kv_k,
                kv_v,
                1,
                draft,
                settings.draft_ctx_size,
                adapters,
                kv_unified=kv_unified,
            )
            return LoadRejected(
                model_id=record.id,
                reason=(
                    "No CUDA GPUs were detected. This server is GPU-only: it never "
                    "falls back to CPU inference."
                ),
                estimate=estimate,
                required_bytes=estimate.total_bytes,
                available_bytes=0,
                suggestions=[
                    "check that the NVIDIA driver is installed and nvidia-smi works",
                    "confirm the engine build matches your GPU architecture",
                ],
            )

        notes: list[str] = list(extra_notes)
        notes.extend(self._trained_context_notes(record, ctx))
        notes.extend(self._context_budget_notes(record, ctx, slots))

        # Honour an explicit device override exactly -- the user asked for it.
        if settings.device_override:
            forced_notes = [*notes, "device placement forced by per-model device_override"]
            clashing = sorted(
                set(settings.device_override) & set(self.config.planner.excluded_devices)
            )
            if clashing:
                # Explicit beats policy, loudly. Silently honouring the override
                # would hide a real contradiction (someone reserved CUDA3 for
                # ComfyUI and then pinned a model to it); silently honouring the
                # exclusion would ignore what the user actually asked for.
                log.warning(
                    "device_override overrides planner.excluded_devices",
                    model_id=record.id,
                    devices=list(settings.device_override),
                    excluded=clashing,
                    detail=(
                        "an explicit per-model device_override outranks the exclusion "
                        "list; clear one of the two if this was not intended"
                    ),
                )
                forced_notes.append(
                    f"device_override uses CUDA {clashing}, which planner."
                    f"excluded_devices reserves for other software: the explicit "
                    f"override wins"
                )
            return self._plan_on_devices(
                record,
                devices=list(settings.device_override),
                gpus=gpus,
                ctx=ctx,
                slots=slots,
                kv_k=kv_k,
                kv_v=kv_v,
                draft=draft,
                adapters=adapters,
                loaded=loaded,
                evict_allowed=evict_allowed,
                notes=forced_notes,
                forced=True,
                auto_parallel=auto_parallel,
                terminal=terminal,
                extra_own_pids=extra_own_pids,
                evict_busy=evict_busy,
                priority=priority,
                kv_unified=kv_unified,
            )

        order = self._candidate_order(gpus)
        gpu_map = {gpu.index: gpu for gpu in gpus}
        affinity = self._affinity_for(record)
        pools = self._device_pools(order, gpu_map, affinity)

        # Per-model override of the global policy; None = inherit (D48).
        per_model_single = settings.prefer_single_gpu
        prefer_single = (
            per_model_single
            if per_model_single is not None
            else self.config.planner.prefer_single_gpu
        )

        for pool, pool_note in pools:
            # Policy: the cheapest placement that fits. A single GPU avoids
            # tensor-split overhead and all cross-GPU traffic, so every
            # single-GPU option is tried (best card first) before any split.
            if prefer_single:
                for index in pool:
                    result = self._try_devices(
                        record,
                        [index],
                        gpu_map,
                        ctx,
                        slots,
                        kv_k,
                        kv_v,
                        draft,
                        settings.draft_ctx_size,
                        adapters,
                        extra_free={},
                        auto_parallel=auto_parallel,
                        kv_unified=kv_unified,
                    )
                    if result is None:
                        continue
                    # ...unless spreading buys real concurrency. A split costs
                    # cross-device traffic; doubling the slot count is worth
                    # that, a marginal gain is not.
                    wider = self._wider_split_for_parallel(
                        record,
                        result,
                        pool,
                        gpu_map,
                        ctx,
                        slots,
                        kv_k,
                        kv_v,
                        draft,
                        adapters,
                        auto_parallel=auto_parallel,
                        kv_unified=kv_unified,
                    )
                    chosen = wider if wider is not None else result
                    chosen.notes.extend(notes)
                    if pool_note:
                        chosen.notes.append(pool_note)
                    return chosen

            # Then multi-GPU splits, narrowest first: two cards beat four
            # because each added device adds a CUDA context and more
            # cross-device traffic. Within one width, same-generation pairs
            # before mixed ones (planner.mixed_generation_split): the 5090
            # pair, then the 3090 pair, and only then a 5090+3090 split that
            # runs at the 3090's pace.
            for width in range(2, len(pool) + 1):
                for combo, mixed in self._split_candidates(pool, gpu_map, width):
                    result = self._try_devices(
                        record,
                        combo,
                        gpu_map,
                        ctx,
                        slots,
                        kv_k,
                        kv_v,
                        draft,
                        settings.draft_ctx_size,
                        adapters,
                        extra_free={},
                        auto_parallel=auto_parallel,
                        kv_unified=kv_unified,
                    )
                    if result is not None:
                        result.notes.extend(notes)
                        result.notes.append(
                            f"split across {width} GPUs: did not fit on any single device"
                        )
                        if mixed:
                            result.notes.append(self._mixed_note(combo, gpu_map))
                        if pool_note:
                            result.notes.append(pool_note)
                        return result

        # Nothing fits as-is. Try again with unpinned models evicted, worst
        # tier first (D46) and least-recently-used within one; a tier the
        # asking load does not outrank or match is never a candidate.
        if evict_allowed:
            evictable = self._evictable(
                loaded, include_busy=evict_busy, for_priority=priority, for_model=record.id
            )
            if evictable:
                freed: dict[int, int] = {}
                evicted: list[InstanceInfo] = []
                for instance in evictable:
                    evicted.append(instance)
                    for dev, amount in self.instance_footprint(instance).items():
                        freed[dev] = freed.get(dev, 0) + amount
                    for pool, pool_note in pools:
                        candidates: list[tuple[list[int], bool]] = [([idx], False) for idx in pool]
                        for width in range(2, len(pool) + 1):
                            candidates.extend(self._split_candidates(pool, gpu_map, width))
                        for devices, mixed in candidates:
                            result = self._try_devices(
                                record,
                                devices,
                                gpu_map,
                                ctx,
                                slots,
                                kv_k,
                                kv_v,
                                draft,
                                settings.draft_ctx_size,
                                adapters,
                                extra_free=freed,
                                auto_parallel=auto_parallel,
                                kv_unified=kv_unified,
                            )
                            if result is not None:
                                # Only the victims sitting on the chosen cards
                                # (D87, A-9): the ladder is cumulative across
                                # every candidate set, and one that frees
                                # nothing here would be stopped for nothing.
                                victims = [
                                    i.model_id for i in evicted if self._frees_on(i, devices)
                                ]
                                result.evict_model_ids = victims
                                result.notes.extend(notes)
                                result.notes.append(
                                    "evicting unpinned models, lowest priority tier "
                                    "first and least-recently-used within one: "
                                    + ", ".join(victims)
                                )
                                if mixed:
                                    result.notes.append(self._mixed_note(devices, gpu_map))
                                if pool_note:
                                    result.notes.append(pool_note)
                                return result

        if self.config.planner.mixed_generation_split == "never" and self._pools_span_generations(
            pools, gpu_map
        ):
            notes.append(
                "mixed-generation splits were not considered (planner.mixed_generation_split: "
                "never); a placement spanning both GPU generations needs 'fallback'"
            )

        return self._reject(
            record,
            gpus=gpus,
            ctx=ctx,
            slots=slots,
            kv_k=kv_k,
            kv_v=kv_v,
            draft=draft,
            adapters=adapters,
            loaded=loaded,
            evict_allowed=evict_allowed,
            notes=notes,
            affinity=affinity,
            terminal=terminal,
            extra_own_pids=extra_own_pids,
            evict_busy=evict_busy,
            priority=priority,
            kv_unified=kv_unified,
        )

    def _wider_split_for_parallel(
        self,
        record: ModelRecord,
        single: LoadPlan,
        pool: Sequence[int],
        gpu_map: dict[int, GpuInfo],
        ctx: int,
        slots: int,
        kv_k: KvCacheType,
        kv_v: KvCacheType,
        draft: ModelRecord | None,
        adapters: Sequence[AdapterRecord],
        *,
        auto_parallel: bool,
        kv_unified: bool = False,
    ) -> LoadPlan | None:
        """A split placement worth taking over ``single``, or ``None``.

        ``prefer_single_gpu`` is right almost always: a split pays cross-device
        traffic on every token and buys nothing back. It stops being right in
        exactly one case -- a model whose KV cache is so large that one card
        serves a *single* conversation, where a second card is the difference
        between one client and four. Three conditions, all necessary:

        * the single-GPU placement is genuinely starved (one slot). If one card
          already sustains two, the split is paying a real per-token cost for a
          marginal gain.
        * the split at least doubles the slot count.
        * every added device is at least as capable as the one the single-GPU
          placement chose. A split runs at its slowest member's pace, so
          dragging a 5090-resident model onto a 3090 to buy slots trades
          latency everyone feels for throughput only a batch would notice.

        Only consulted when the slot count is automatic. With an explicit
        ``parallel`` there is nothing to buy: the count is fixed, so the
        cheapest placement that fits it stays the right answer.
        """
        if not auto_parallel or single.parallel != 1:
            return None
        base_cc = gpu_map[single.devices[0]].compute_capability or (0, 0)
        for width in range(2, len(pool) + 1):
            for combo, mixed in self._split_candidates(pool, gpu_map, width):
                if any((gpu_map[d].compute_capability or (0, 0)) < base_cc for d in combo):
                    continue
                if mixed:
                    # Buying slots by dragging a model across generations pays
                    # the mixed-split tax on every token of every slot; that is
                    # never the cheap concurrency this method exists to find.
                    continue
                candidate = self._try_devices(
                    record,
                    list(combo),
                    gpu_map,
                    ctx,
                    slots,
                    kv_k,
                    kv_v,
                    draft,
                    record.settings.draft_ctx_size,
                    adapters,
                    extra_free={},
                    auto_parallel=True,
                    kv_unified=kv_unified,
                )
                if candidate is None or candidate.parallel < 2:
                    continue
                candidate.notes.append(
                    f"split across {width} GPUs rather than a single card: it "
                    f"sustains {candidate.parallel} concurrent slots against "
                    f"{single.parallel} on CUDA{single.devices[0]}"
                )
                return candidate
        return None

    # -- placement helpers ------------------------------------------------

    @contextlib.contextmanager
    def _observation_pass(self) -> Iterator[None]:
        """Give one planning pass its own observed-footprint lookup cache (D51).

        Entered once per :meth:`plan_load`, around the whole ladder, so every
        rung of one load shares one set of answers and the next load asks the
        database again. Saved and restored rather than simply cleared: a
        planner is not guaranteed to be planning one load at a time, and a
        nested or concurrent pass must not leave the outer one without a cache.
        """
        previous = self._obs_memo
        self._obs_memo = _ObservationMemo()
        try:
            yield
        finally:
            self._obs_memo = previous

    def _safe_estimate(
        self,
        record: ModelRecord,
        ctx: int,
        slots: int,
        kv_k: KvCacheType,
        kv_v: KvCacheType,
        n_devices: int,
        draft: ModelRecord | None,
        draft_ctx: int | None,
        adapters: Sequence[AdapterRecord],
        *,
        kv_unified: bool = False,
        devices: Sequence[int] | None = None,
    ) -> VramEstimate:
        """The formula estimate, corrected by what this configuration measured (D51).

        ``devices`` names the cards the estimate is for, so the correction is
        looked up under their card classes and split mode (D88) rather than
        their count alone; ``None`` (no placement in hand) keys by count, as
        before D88.

        This is where the correction lands because this is the one funnel every
        candidate estimate flows through -- the fit check in
        :meth:`_try_devices`, the slot walk in :meth:`max_slots_by_vram`, the
        forced placement in :meth:`_plan_on_devices`, and the numbers a
        :class:`LoadRejected` reports. Correcting anywhere further downstream
        would leave those disagreeing with each other: a plan sized against a
        measured footprint but refused against a formula one, or the reverse.

        It is applied BEFORE any fit or refusal decision and before the
        per-device split is taken, so each card's share is a share of the
        corrected total rather than of a number the last load disproved.

        The metadata-less fallback is deliberately left alone: an on-disk file
        size is not a formula, so there is no band to clamp a measurement
        against and nothing the correction could honestly say about it.

        ``kv_unified`` prices a shared pool (D72) and keys the correction
        apart: a pool of ``ctx`` at two slots weighs about what ONE slot of
        ``ctx`` does, and roughly half a partitioned pair, so a measurement of
        either shape must never be spent on the other.

        The safety margin is spent on the measured bytes above THIS estimate's
        weights term (D76), never on the weights themselves and never on a
        stored row's weights figure (pre-D73 rows count the host-resident
        table the child never held); :func:`corrected_estimate` keeps the
        weights exact and moves the other terms.
        """
        try:
            estimate = self.estimate(
                record,
                ctx_size=ctx,
                parallel=slots,
                kv_cache_type=kv_k,
                kv_cache_type_v=kv_v,
                n_devices=n_devices,
                draft=draft,
                draft_ctx_size=draft_ctx,
                adapters=adapters,
                kv_unified=kv_unified,
            )
        except PlannerError:
            # No metadata: fall back to the on-disk size so the rejection still
            # carries a number rather than zeros.
            return VramEstimate(weights_bytes=int(record.size_bytes))
        correction = self._observed_correction(
            record,
            ctx=ctx,
            slots=slots,
            kv_k=kv_k,
            kv_v=kv_v,
            n_devices=n_devices,
            formula_bytes=estimate.total_bytes,
            weights_bytes=estimate.weights_bytes,
            kv_unified=kv_unified,
            devices=devices,
        )
        if correction is None:
            return estimate
        corrected = corrected_estimate(estimate, correction)
        # Remembered for :meth:`observe` (D63): the plan will carry only the
        # corrected numbers, and the formula they replaced is what the
        # planner's error and the calibrator are measured against.
        class_key, split_mode = self._placement_shape(record, devices)
        self._remember_applied(
            _correction_key(
                record.id, ctx, slots, kv_k, kv_v, n_devices, kv_unified, class_key, split_mode
            ),
            AppliedCorrection(correction=correction, formula=estimate, corrected=corrected),
        )
        return corrected

    def _device_classes(self) -> dict[int, str]:
        """``{cuda index: class key}`` for every card the probe reports (D88).

        Cached on the planning pass when one is open (one probe read per
        ``plan_load``, not one per rung); read fresh otherwise -- that is
        :meth:`observe`, once per load. A probe that cannot answer yields an
        empty map, and the correction then keys by device count alone.
        """
        memo = self._obs_memo
        if memo is not None and memo.classes is not None:
            return memo.classes
        try:
            classes = {int(g.index): device_class_key(g) for g in self.probe.list_gpus()}
        except Exception:  # noqa: BLE001 -- a sick probe costs the class, never a plan
            classes = {}
        if memo is not None:
            memo.classes = classes
        return classes

    def _placement_shape(
        self, record: ModelRecord, devices: Sequence[int] | None
    ) -> tuple[str | None, str | None]:
        """``(class_key, split_mode)`` the D51 key names for ``devices`` (D88).

        ``class_key`` is the cards' classes, sorted and joined
        (:func:`placement_class_key`), or ``None`` when a card is unknown to the
        probe. ``split_mode`` is ``"none"`` on one card -- what the engine is
        launched with -- else the model's split mode, and ``None`` for
        ``auto``: the supervisor resolves that at launch (to ``layer`` or
        ``tensor``) and the row stores what it resolved to, so a plan that
        cannot yet say which must not filter on it.
        """
        if not devices:
            return None, None
        classes = self._device_classes()
        keys = [classes.get(int(d)) for d in devices]
        class_key = "+".join(sorted(k for k in keys if k)) if all(keys) else None
        if len(devices) == 1:
            return class_key, "none"
        mode = str(self._split_mode_for(record))
        return class_key, (None if mode == "auto" else mode)

    def applied_correction_for(self, model_id: str, plan: LoadPlan) -> AppliedCorrection | None:
        """The D51 correction this planner spent on ``plan``'s estimate, if any (D88).

        What a fit response reports as ``formula_bytes`` / ``observed_bytes``:
        the formula the correction replaced and the measurement it came from.
        ``None`` for a plan on the formula alone, or one this planner did not
        make.
        """
        return self._correction_spent_on(model_id, plan)

    def fit_margin(self, plan: LoadPlan) -> dict[str, Any]:
        """How much room a plan leaves, in the numbers its fit was judged on (D88).

        ``needs_bytes`` is what the plan reserves -- the corrected total when
        D51 moved it (``observed_applied``) -- and ``usable_bytes`` what its
        cards offered when the fit was decided: free VRAM minus
        ``headroom_fraction`` of each card's total and ``reserved_mb``, plus
        whatever an eviction or a priority preemption the plan counts on would
        free. ``margin_bytes = usable - needs``, never negative on a plan that
        fits; per card the same for each device. A plan made before D88, or by
        a planner that recorded no capacities, reports ``usable`` and the
        margins as ``None`` rather than a guess.
        """
        needs = int(plan.estimate.total_bytes)
        per_gpu = {int(d): int(b) for d, b in (plan.usable_bytes_per_gpu or {}).items()}
        usable = sum(per_gpu.values()) if per_gpu else None
        return {
            "needs_bytes": needs,
            "usable_bytes": usable,
            "usable_bytes_per_gpu": per_gpu or None,
            "margin_bytes": (usable - needs) if usable is not None else None,
            "margin_bytes_per_gpu": (
                {d: per_gpu[d] - int(plan.per_gpu_bytes.get(d, 0) or 0) for d in sorted(per_gpu)}
                if per_gpu
                else None
            ),
            "observed_applied": plan_observed_applied(plan),
            "headroom_fraction": float(self.config.planner.headroom_fraction),
        }

    def slot_margins(
        self,
        record: ModelRecord,
        plan: LoadPlan,
        *,
        counts: Sequence[int],
        draft: ModelRecord | None = None,
        adapters: Sequence[AdapterRecord] = (),
    ) -> list[dict[str, Any]]:
        """``plan``'s placement at other slot counts: what each needs and leaves (D88).

        For every count in ``counts``, the estimate a load at that count would
        be charged -- the formula, corrected by D51 where this exact
        configuration (card classes included) was measured -- against the
        capacity ``plan``'s fit was decided on (:attr:`LoadPlan.usable_bytes_per_gpu`,
        its evictions and preemptions included). Same placement, same context,
        same KV rung, same pool shape; only the slot count moves. Pure
        arithmetic in one planning pass: no placement is re-walked and no
        process table is read, so a fit response can carry the whole table.

        Each row: ``parallel``, ``fits``, ``needs_bytes``, ``usable_bytes``,
        ``margin_bytes`` (negative = refused by that much) and
        ``observed_applied``. A plan that recorded no capacities (made before
        D88) is judged against the live probe's usable VRAM on its cards.
        """
        recorded = plan.usable_bytes_per_gpu or {}
        if recorded and all(int(d) in recorded for d in plan.devices):
            capacity = sum(int(recorded[int(d)]) for d in plan.devices)
        else:
            gpu_map = self._gpu_map()
            forced = bool(record.settings.device_override)
            capacity = sum(
                self.usable_bytes(gpu_map[d], forced=forced) for d in plan.devices if d in gpu_map
            )
        rows: list[dict[str, Any]] = []
        devices = list(plan.devices)
        with self._observation_pass():
            for count in counts:
                slots = max(1, int(count))
                estimate = self._safe_estimate(
                    record,
                    int(plan.ctx_size),
                    slots,
                    plan.kv_cache_type,
                    plan.kv_cache_type_v,
                    len(devices) or 1,
                    draft,
                    record.settings.draft_ctx_size,
                    adapters,
                    kv_unified=bool(plan.kv_unified),
                    devices=devices,
                )
                corrected = (
                    self._memoized_correction(
                        record,
                        ctx=int(plan.ctx_size),
                        slots=slots,
                        kv_k=plan.kv_cache_type,
                        kv_v=plan.kv_cache_type_v,
                        n_devices=len(devices) or 1,
                        kv_unified=bool(plan.kv_unified),
                        devices=devices,
                    )
                    is not None
                )
                needs = int(estimate.total_bytes)
                rows.append(
                    {
                        "parallel": slots,
                        "fits": needs <= capacity,
                        "needs_bytes": needs,
                        "usable_bytes": int(capacity),
                        "margin_bytes": int(capacity) - needs,
                        "observed_applied": corrected,
                    }
                )
        return rows

    def refusal_margin(self, rejected: LoadRejected) -> dict[str, Any]:
        """:meth:`fit_margin` for a refusal: how far it missed (D88).

        ``margin_bytes`` is negative -- the "refused by 0.03 GiB" a client can
        see coming. ``None`` when nothing was estimated (a lease refusal).
        """
        needs = int(rejected.required_bytes or 0)
        usable = int(rejected.available_bytes or 0)
        estimated = bool(needs or usable)
        return {
            "needs_bytes": needs if estimated else None,
            "usable_bytes": usable if estimated else None,
            "usable_bytes_per_gpu": (
                {int(d): int(b) for d, b in sorted(rejected.per_gpu_free.items())}
                if estimated and rejected.per_gpu_free
                else None
            ),
            "margin_bytes": (usable - needs) if estimated else None,
            # A refusal carries no correction note (its notes are the rung's),
            # so whether D51 moved its estimate is read off the corrections
            # this planner spent: the refused estimate IS one of them if so.
            "observed_applied": estimated
            and any(
                applied.corrected == rejected.estimate
                for applied in self._applied_corrections.values()
            ),
            "headroom_fraction": float(self.config.planner.headroom_fraction),
        }

    def _remember_applied(self, key: _CorrectionKey, applied: AppliedCorrection) -> None:
        """Keep the newest correction per configuration, bounded (D63).

        Re-inserting moves a key to the newest position, so what is evicted
        first is the configuration this process planned longest ago.
        """
        store = self._applied_corrections
        store.pop(key, None)
        store[key] = applied
        while len(store) > _APPLIED_CORRECTIONS_CAP:
            store.pop(next(iter(store)))

    def _correction_spent_on(self, model_id: str, plan: LoadPlan) -> AppliedCorrection | None:
        """The correction whose corrected estimate IS this plan's estimate (D63).

        Looked up by the plan's own configuration and then *verified* term by
        term against the plan's estimate, so a plan whose numbers came from
        anywhere else -- a stored plan adopted after a restart, a configuration
        this process planned under a different row, an estimate something
        mutated on the way to the child -- can never borrow another plan's
        formula. The slot count is allowed to differ: the auto-parallel sizer
        can hand back the estimate it was given, corrected at the requested
        count, under the count it finally chose (the same fallback the plan's
        note takes in :meth:`_try_devices`).

        The card classes are part of the key (D88); the split mode is compared
        only on the exact lookup, because the supervisor rewrites an ``auto``
        split on the plan to what it resolved at launch, and the term-by-term
        check is what actually guards against a borrowed formula.
        """
        estimate = plan.estimate
        unified = bool(plan.kv_unified)
        class_key, _split = self._placement_shape_of_plan(plan)
        split_now: str | None = "none" if len(plan.devices) == 1 else str(plan.split_mode)
        for candidate in dict.fromkeys((model_id, plan.model_id)):
            exact = self._applied_corrections.get(
                _correction_key(
                    candidate,
                    plan.ctx_size,
                    plan.parallel,
                    plan.kv_cache_type,
                    plan.kv_cache_type_v,
                    len(plan.devices),
                    unified,
                    class_key,
                    split_now,
                )
            )
            if exact is not None and exact.corrected == estimate:
                return exact
            for key, applied in self._applied_corrections.items():
                same_shape = (
                    key[0] == candidate
                    and key[1] == int(plan.ctx_size)
                    and key[3] == str(plan.kv_cache_type)
                    and key[4] == str(plan.kv_cache_type_v)
                    and key[5] == len(plan.devices)
                    and key[6] == unified
                    and key[7] == class_key
                )
                if same_shape and applied.corrected == estimate:
                    return applied
        return None

    def _placement_shape_of_plan(self, plan: LoadPlan) -> tuple[str | None, str | None]:
        """``(class_key, split_mode)`` of a plan already made (D88).

        The split mode is the plan's own -- after a launch, what the child was
        really started with (the supervisor writes the resolved mode back) --
        and ``"none"`` on one card.
        """
        if not plan.devices:
            return None, None
        classes = self._device_classes()
        keys = [classes.get(int(d)) for d in plan.devices]
        class_key = "+".join(sorted(k for k in keys if k)) if all(keys) else None
        if len(plan.devices) == 1:
            return class_key, "none"
        mode = str(plan.split_mode)
        return class_key, (None if mode == "auto" else mode)

    def _history_fallback_id(self, record: ModelRecord) -> str | None:
        """Whose history a copy with none of its own may borrow (D88, A-12).

        A virtual copy -- persistent (``X@b``) or a lease's ephemeral instance
        (B.1) -- is the base's file under a new id, so it starts with no D51
        history even when the base was measured at exactly this configuration.
        The match key names the file's size and the cards' classes now, so the
        base's row describes the copy's footprint -- unless the copy launches
        with something the base's row did not: adapters or a draft model. Those
        copies keep their own history only.
        """
        base = record.base_model_id
        if not record.is_virtual or not base or base == record.id:
            return None
        settings = record.settings
        if settings.adapters or getattr(settings, "draft_model_id", None):
            return None
        return str(base)

    def _observed_correction(
        self,
        record: ModelRecord,
        *,
        ctx: int,
        slots: int,
        kv_k: KvCacheType,
        kv_v: KvCacheType,
        n_devices: int,
        formula_bytes: int,
        weights_bytes: int = 0,
        kv_unified: bool = False,
        devices: Sequence[int] | None = None,
    ) -> ObservedCorrection | None:
        """Look up what this configuration last really weighed, and by how much
        the formula should move because of it (D51).

        Since D88 the configuration includes WHERE: ``devices`` gives the
        lookup the cards' classes and the split mode
        (:meth:`_placement_shape`), plus the file's size, so a measurement on
        two 5090s is never spent on two 3090s of the same count. A virtual copy
        with no row of its own asks its base's history next
        (:meth:`_history_fallback_id`).

        ``weights_bytes`` is the formula's own weights term for this
        configuration, held out of the safety margin (D76). The row's stored
        ``weights_bytes`` is deliberately never read.

        Inert -- returning ``None`` without touching the database -- unless all
        three are true: ``planner.observed_correction`` is on, a lookup is
        wired in, and this call is inside a planning pass (see
        :attr:`_obs_memo`). Every result is memoized for the rest of the pass,
        including "there is nothing", because the ladder asks the same question
        once per placement per context rung.

        A lookup that raises disables itself for the rest of the pass after one
        warning. The correction is an accuracy improvement; a broken database
        must never be able to turn it into a refused load.

        A shared pool (D72) is its own configuration: ``kv_unified=True`` is
        passed to the lookup only for such a plan, so every partitioned lookup
        keeps the exact call shape it always had.
        """
        memo = self._obs_memo
        if memo is None or memo.failed:
            return None
        if self._observation_lookup is None:
            return None
        if not self.config.planner.observed_correction:
            return None
        class_key, split_mode = self._placement_shape(record, devices)
        key = _correction_key(
            record.id, ctx, slots, kv_k, kv_v, n_devices, kv_unified, class_key, split_mode
        )
        if key in memo.rows:
            return memo.rows[key]
        shape: dict[str, Any] = {"kv_unified": True} if kv_unified else {}
        # The D88 key: only what is known is sent, so a lookup never filters
        # on a value the planner could not determine.
        if class_key is not None:
            shape["class_key"] = class_key
        if split_mode is not None:
            shape["split_mode"] = split_mode
        if int(record.size_bytes or 0) > 0:
            shape["gguf_size"] = int(record.size_bytes)
        source_id = record.id
        try:
            row = self._observation_lookup(
                record.id,
                ctx_size=int(ctx),
                parallel=int(slots),
                kv_cache_type=kv_k,
                kv_cache_type_v=kv_v,
                device_count=int(n_devices),
                **shape,
            )
            fallback = self._history_fallback_id(record) if row is None else None
            if fallback is not None:
                row = self._observation_lookup(
                    fallback,
                    ctx_size=int(ctx),
                    parallel=int(slots),
                    kv_cache_type=kv_k,
                    kv_cache_type_v=kv_v,
                    device_count=int(n_devices),
                    **shape,
                )
                source_id = fallback
        except Exception as exc:  # noqa: BLE001 -- any failure means "no history"
            memo.failed = True
            log.warning(
                "observed-footprint lookup failed; planning from the formula alone",
                model_id=record.id,
                error=str(exc),
                detail=(
                    "a database that cannot answer must cost accuracy, never a load: "
                    "the correction is skipped for the rest of this planning pass"
                ),
            )
            return None
        correction: ObservedCorrection | None = None
        actual = row.get("actual_bytes") if row is not None else None
        if isinstance(actual, (int, float)) and actual > 0:
            correction = observed_correction(
                formula_bytes=formula_bytes,
                observed_bytes=int(actual),
                weights_bytes=int(weights_bytes),
            )
        if correction is not None and row is not None:
            legacy = row.get("legacy_match") is True
            borrowed = source_id != record.id
            if legacy or borrowed:
                extra = ""
                if borrowed:
                    extra += f"; measured as '{source_id}', the same file this copy runs"
                if legacy:
                    extra += (
                        "; a row recorded before D88 that cannot name its card class, "
                        "split mode or file size"
                    )
                correction = replace(
                    correction,
                    note=correction.note + extra,
                    legacy=legacy,
                    source_model_id=source_id,
                )
        memo.rows[key] = correction
        if correction is not None:
            # DEBUG, not INFO: the ladder applies this once per placement per
            # context rung and only one of those becomes a load. The note on
            # the chosen plan is the line a human is meant to see.
            log.debug(
                "estimate corrected from the last load of this configuration",
                model_id=record.id,
                ctx=ctx,
                parallel=slots,
                devices=n_devices,
                formula_mb=round(correction.formula_bytes / MB),
                observed_mb=round(correction.observed_bytes / MB),
                weights_held_mb=round(correction.weights_bytes / MB),
                corrected_mb=round(correction.corrected_bytes / MB),
                factor=round(correction.factor, 3),
                clamped=correction.clamped,
            )
        return correction

    def _memoized_correction(
        self,
        record: ModelRecord,
        *,
        ctx: int,
        slots: int,
        kv_k: KvCacheType,
        kv_v: KvCacheType,
        n_devices: int,
        kv_unified: bool = False,
        devices: Sequence[int] | None = None,
    ) -> ObservedCorrection | None:
        """The correction already spent on this configuration's estimate, for the note.

        Read-only on purpose. :meth:`_safe_estimate` has already decided and
        cached; re-deriving it here would mean recomputing a factor against an
        estimate that is itself already corrected, which is how a correction
        turns into a compounding one.
        """
        memo = self._obs_memo
        if memo is None:
            return None
        class_key, split_mode = self._placement_shape(record, devices)
        return memo.rows.get(
            _correction_key(
                record.id, ctx, slots, kv_k, kv_v, n_devices, kv_unified, class_key, split_mode
            )
        )

    def _try_devices(
        self,
        record: ModelRecord,
        devices: list[int],
        gpu_map: dict[int, GpuInfo],
        ctx: int,
        slots: int,
        kv_k: KvCacheType,
        kv_v: KvCacheType,
        draft: ModelRecord | None,
        draft_ctx: int | None,
        adapters: Sequence[AdapterRecord],
        *,
        extra_free: dict[int, int],
        forced: bool = False,
        auto_parallel: bool = False,
        kv_unified: bool = False,
    ) -> LoadPlan | None:
        """Return a plan if the model fits on exactly ``devices``, else None.

        ``kv_unified`` plans the slots as one shared pool of ``ctx`` (D72).
        """
        gpus = [gpu_map[d] for d in devices if d in gpu_map]
        if len(gpus) != len(devices):
            return None

        estimate = self._safe_estimate(
            record,
            ctx,
            slots,
            kv_k,
            kv_v,
            len(devices),
            draft,
            draft_ctx,
            adapters,
            kv_unified=kv_unified,
            devices=devices,
        )

        capacities = {
            gpu.index: self.usable_bytes(gpu, forced=forced) + extra_free.get(gpu.index, 0)
            for gpu in gpus
        }
        total_capacity = sum(capacities.values())
        # Fit is decided at the requested slot count FIRST. Sizing concurrency
        # before knowing the model fits at all would let the estimator turn a
        # working single-slot load into a rejection, which auto must never do.
        if total_capacity < estimate.total_bytes:
            return None

        # The *effective* cost: what a token of context really adds on this
        # model's layer geometry, not the uniform figure. It reaches clients as
        # LoadPlan.kv_bytes_per_token and is what the catalog divides by.
        per_token = (
            effective_kv_bytes_per_token(record.meta, kv_k=kv_k, kv_v=kv_v, ctx_per_slot=ctx)
            if record.meta
            else 0
        )
        chosen_slots = slots
        bound = "explicit"
        max_parallel = slots
        if auto_parallel:
            estimate, chosen_slots, max_parallel, bound = self._size_parallel(
                record,
                ctx=ctx,
                kv_k=kv_k,
                kv_v=kv_v,
                devices=devices,
                draft=draft,
                draft_ctx=draft_ctx,
                adapters=adapters,
                base_estimate=estimate,
                total_capacity=total_capacity,
                kv_unified=kv_unified,
            )

        total_needed = estimate.total_bytes
        shared: dict[str, Any] = {
            "model_id": record.id,
            "ctx_size": ctx,
            "parallel": chosen_slots,
            "kv_cache_type": kv_k,
            "kv_cache_type_v": kv_v,
            "flash_attn": self._flash_attn_for(record),
            "estimate": estimate,
            "max_parallel": max_parallel,
            "parallel_limited_by": bound,
            # On a shared pool (D72) still ``ctx``: the most one conversation
            # may use is the whole pool.
            "ctx_per_slot": ctx,
            "kv_unified": kv_unified,
            "kv_bytes_per_token": per_token,
            # The bound this placement was chosen within (D59). It travels on
            # the plan because the record copy that carried it is thrown away
            # after the load, and the rebalancer (D42) previews from the
            # registry's own record -- without this it would relocate the
            # model onto exactly the card the caller asked it to stay off.
            "allowed_devices": (
                sorted(int(d) for d in record.settings.allowed_devices)
                if record.settings.allowed_devices is not None
                else None
            ),
            # What each card offered when this fit was decided (D88): free
            # minus headroom and reservations, plus whatever the eviction or
            # preemption this plan counts on frees there. The fit response's
            # margin is read off it, and so is the slot sizer's capacity
            # (catalog.slots_for_plan), which is how slot sizing gets the
            # eviction credit the fit decision already had (A-13).
            "usable_bytes_per_gpu": {int(d): int(b) for d, b in capacities.items()},
        }

        # Whatever history moved this estimate travels with the plan (D51). A
        # placement whose numbers came from a measurement rather than from the
        # formula has to say so, or the `load planned` line and the API
        # response describe a calculation nobody can reproduce. Asked at
        # ``chosen_slots``, which is what the estimate above was finally sized
        # at once auto-parallel had its say.
        # ``chosen_slots`` first, then the count originally asked for: when the
        # slot sizer bails early (no usable KV geometry) it hands back the
        # estimate it was given, which was corrected at ``slots``. Falling back
        # keeps the note describing the estimate actually in ``shared`` rather
        # than going quiet about a correction that was really applied.
        correction: ObservedCorrection | None = None
        for candidate_slots in dict.fromkeys((chosen_slots, slots)):
            correction = self._memoized_correction(
                record,
                ctx=ctx,
                slots=candidate_slots,
                kv_k=kv_k,
                kv_v=kv_v,
                n_devices=len(devices),
                kv_unified=kv_unified,
                devices=devices,
            )
            if correction is not None:
                break
        obs_notes = [correction.note] if correction is not None else []

        if len(devices) == 1:
            index = devices[0]
            return LoadPlan(
                devices=[index],
                tensor_split=None,
                split_mode="none",
                main_gpu=index,
                per_gpu_bytes={index: total_needed},
                notes=[
                    f"single-GPU placement on CUDA{index} (no tensor-split overhead)",
                    *obs_notes,
                ],
                **shared,
            )

        # A looped stack (D95) runs fastest with the whole loop on one card. Off by
        # default: the last card's compute buffer at long context is far larger
        # than the estimate (a 3x89960 Inkling load OOM'd on a 5090 at 0.12/0.88),
        # so until that is measured the balanced engine-space split below is used.
        if self._split_mode_for(record) == "layer" and self.config.planner.loop_contained_split:
            looped = loop_contained_split(record.meta, devices, capacities, estimate)
            if looped is not None:
                fractions, loop_per_gpu = looped
                return LoadPlan(
                    devices=list(devices),
                    tensor_split=fractions,
                    tensor_split_space="engine",
                    split_mode="layer",
                    main_gpu=devices[0],
                    per_gpu_bytes=loop_per_gpu,
                    notes=[
                        "looped model: the loop and everything after it on "
                        f"CUDA{devices[-1]}, the layers before it on "
                        f"CUDA{list(devices[:-1])} (no cross-card hop per repeat, D95)",
                        *obs_notes,
                    ],
                    **shared,
                )

        # Proportional split by usable capacity. Every device must actually be
        # able to hold its share, otherwise the split is not viable even though
        # the totals add up.
        #
        # The output layer is not split: llama.cpp puts it on the LAST device of
        # the list, beyond that device's share of the blocks (D40). So the last
        # device's capacity is reduced by that layer before the fractions are
        # taken -- which both charges it where it really lands and tilts the
        # tensor-split a little away from that card -- and the bytes are added
        # back onto it in per_gpu_bytes. Measured 0.5,0.5 splits here landed
        # 104-110 MiB more on the last card of two small models; the live rig
        # saw 0.76 GiB on a 27B.
        output_shift = min(output_layer_bytes(record.meta), total_needed)
        last = devices[-1]
        effective = dict(capacities)
        effective[last] = max(0, effective[last] - output_shift)
        effective_total = sum(effective.values())
        body = total_needed - output_shift
        if effective_total <= 0 or body > effective_total:
            return None
        split = [effective[d] / effective_total for d in devices]
        per_gpu = {d: int(body * frac) for d, frac in zip(devices, split, strict=True)}
        per_gpu[last] += output_shift
        for dev, want in per_gpu.items():
            if want > capacities[dev]:
                return None

        return LoadPlan(
            devices=list(devices),
            tensor_split=[round(f, 4) for f in split],
            split_mode=self._split_mode_for(record),
            main_gpu=devices[0],
            per_gpu_bytes=per_gpu,
            notes=list(obs_notes),
            **shared,
        )

    def fits_on(
        self,
        record: ModelRecord,
        *,
        devices: Sequence[int],
        ctx_size: int,
        parallel: int = 1,
        kv_cache_type: KvCacheType = "f16",
        kv_cache_type_v: KvCacheType | None = None,
        forced: bool = False,
    ) -> VramEstimate | None:
        """ "Would this model fit on exactly these GPUs?" -- the estimate, or None.

        A read-only question, asked by surfaces that are *not* loading anything:
        the pre-download context matrix (:mod:`studioforge.core.hf_meta`) asks it
        a few dozen times per repo to build its tier table.

        It exists so those surfaces cannot re-implement the fit rule and drift
        from it. Everything that decides a placement lives in
        :meth:`_try_devices` -- the per-layer KV geometry, the per-device CUDA
        context charge, and in particular the proportional-split viability check
        that stops a 60 GB model being declared fine on 32+32 when one card can
        only hold its share. A picker that promised a context the loader then
        refuses is worse than one that says nothing, because the user finds out
        after the download.

        No eviction, no auto-parallel, no fallback to another device set: this
        answers about the device set it was handed, at the slot count it was
        handed. ``None`` means "not at these settings", never "never" -- except
        for a model whose KV cache nothing can size, which fits nowhere (D69 §11).
        """
        if kv_geometry_unknown(record.meta):
            return None
        return_plan = self._try_devices(
            record,
            list(devices),
            self._gpu_map(),
            max(1, int(ctx_size)),
            max(1, int(parallel)),
            kv_cache_type,
            kv_cache_type_v or kv_cache_type,
            None,
            None,
            (),
            extra_free={},
            forced=forced,
            auto_parallel=False,
        )
        return return_plan.estimate if return_plan is not None else None

    def max_slots_by_vram(
        self,
        record: ModelRecord,
        *,
        ctx: int,
        kv_k: KvCacheType,
        kv_v: KvCacheType,
        n_devices: int,
        capacity_bytes: int,
        cap: int,
        draft: ModelRecord | None = None,
        draft_ctx: int | None = None,
        adapters: Sequence[AdapterRecord] = (),
        kv_unified: bool = False,
        devices: Sequence[int] | None = None,
    ) -> tuple[int, VramEstimate]:
        """Largest slot count in ``[1, cap]`` that really fits, and its estimate.

        ``devices`` (D88) names the placement so a D51 correction is looked up
        under its card classes; omitted, by ``n_devices`` alone.

        The exact VRAM bound, replacing ``kv_budget // (ctx * kv_per_token)``.
        That quotient assumed the KV cache scales linearly with slots, which no
        interesting model obeys: an iSWA model's window layers grow with
        ``n_swa * n_seq_max`` and its global layers not at all, and a hybrid
        model's recurrent state is flat per slot. Walking down from the cap and
        asking :meth:`estimate` -- the same function a load asks -- costs at
        most ``cap`` (8) pure-arithmetic calls and cannot disagree with itself.

        Never returns less than 1. One slot is what a load does today, so this
        can only ever add concurrency (D17), never turn a working load into a
        rejection; the one-slot estimate comes back with it so the caller always
        has a number to report.

        ``kv_unified`` walks a shared pool of ``ctx`` (D72), where a slot costs
        its window and state rather than ``ctx`` tokens of KV.
        """
        cap = max(1, int(cap))
        floor_estimate = self._safe_estimate(
            record,
            ctx,
            1,
            kv_k,
            kv_v,
            n_devices,
            draft,
            draft_ctx,
            adapters,
            kv_unified=kv_unified,
            devices=devices,
        )
        for slots in range(cap, 1, -1):
            candidate = self._safe_estimate(
                record,
                ctx,
                slots,
                kv_k,
                kv_v,
                n_devices,
                draft,
                draft_ctx,
                adapters,
                kv_unified=kv_unified,
                devices=devices,
            )
            if candidate.total_bytes <= capacity_bytes:
                return slots, candidate
        return 1, floor_estimate

    def size_slots(
        self,
        record: ModelRecord,
        *,
        ctx: int,
        kv_k: KvCacheType,
        kv_v: KvCacheType,
        devices: Sequence[int],
        capacity_bytes: int,
        base_estimate: VramEstimate,
        draft: ModelRecord | None = None,
        draft_ctx: int | None = None,
        adapters: Sequence[AdapterRecord] = (),
        kv_unified: bool = False,
    ) -> tuple[VramEstimate, int, int, str]:
        """Pick the slot count for a placement already known to fit as requested.

        Returns ``(estimate_at_slots, slots, max_parallel, bound)`` with bound
        in ``{"vram", "knee", "cap", "unknown"}``. Still the two D17 bounds with
        the smaller winning, but both halves were wrong for half the library:

        * **VRAM** is now :meth:`max_slots_by_vram`, an exact walk down from the
          cap. The analytic quotient divided by a *uniform* per-token cost --
          1.9 MB/token for Gemma-4 31B against an effective ~80 KB -- so every
          row of the catalog said ``max_parallel: 1 (vram)`` with 34 GB free.
        * **Knee** still compares weight traffic against KV traffic per decode
          step, but the KV side is the bytes a slot really reads
          (:func:`kv_read_bytes_per_slot`): global layers plus 1024-token
          windows, not the whole transcript on every layer.

        The knee is evaluated at ``ctx * CTX_FILL_FRACTION`` because slots
        rarely sit at their maximum; assuming they do puts the knee at one or
        two slots for every model on the box.

        On a shared pool (``kv_unified``, D72) a slot does not cost ``ctx``
        tokens of KV, so the analytic VRAM quotient -- partitioned arithmetic
        -- is not a bound at all: the exact walk (priced as a pool) is the VRAM
        answer and the knee the only other one.
        """
        meta = record.meta
        n_devices = len(devices) or 1
        per_token = (
            effective_kv_bytes_per_token(meta, kv_k=kv_k, kv_v=kv_v, ctx_per_slot=ctx)
            if meta is not None
            else 0
        )
        if per_token <= 0:
            # No usable geometry. The walk would happily return the cap off a
            # weights-only estimate, which would be an invention rather than an
            # estimate; one slot is what happens today, so say that.
            return base_estimate, 1, 1, "unknown"

        cap = self._parallel_cap(record)
        by_vram, estimate = self.max_slots_by_vram(
            record,
            ctx=ctx,
            kv_k=kv_k,
            kv_v=kv_v,
            n_devices=n_devices,
            capacity_bytes=capacity_bytes,
            cap=cap,
            draft=draft,
            draft_ctx=draft_ctx,
            adapters=adapters,
            kv_unified=kv_unified,
            devices=devices,
        )
        fixed = base_estimate.total_bytes - base_estimate.kv_bytes
        kv_budget = max(0, capacity_bytes - fixed)
        if kv_unified:
            # Room for every slot at the partitioned price, so the analytic
            # quotient never binds: by_vram above already priced the pool.
            kv_budget = max(kv_budget, per_token * ctx * cap)
        wanted, bound = max_parallel_for(
            kv_budget_bytes=kv_budget,
            kv_per_token=per_token,
            ctx_per_slot=ctx,
            active_weight_bytes=active_weight_bytes(meta, base_estimate.weights_bytes),
            is_moe=is_moe(meta),
            cap=cap,
            kv_read_bytes_per_slot=kv_read_bytes_per_slot(
                meta, kv_k=kv_k, kv_v=kv_v, ctx_fill=int(ctx * CTX_FILL_FRACTION)
            ),
        )
        slots = max(1, min(by_vram, wanted))
        if slots < wanted:
            # The exact walk beat the analytic bound, so VRAM is what actually
            # limits this placement whatever the arithmetic said.
            bound = "vram"
        elif slots != by_vram:
            estimate = self._safe_estimate(
                record,
                ctx,
                slots,
                kv_k,
                kv_v,
                n_devices,
                draft,
                draft_ctx,
                adapters,
                kv_unified=kv_unified,
                devices=devices,
            )
        return estimate, slots, slots, bound

    def _size_parallel(
        self,
        record: ModelRecord,
        *,
        ctx: int,
        kv_k: KvCacheType,
        kv_v: KvCacheType,
        devices: Sequence[int],
        draft: ModelRecord | None,
        draft_ctx: int | None,
        adapters: Sequence[AdapterRecord],
        base_estimate: VramEstimate,
        total_capacity: int,
        kv_unified: bool = False,
    ) -> tuple[VramEstimate, int, int, str]:
        """Internal alias for :meth:`size_slots`, which is the public surface."""
        return self.size_slots(
            record,
            ctx=ctx,
            kv_k=kv_k,
            kv_v=kv_v,
            devices=devices,
            capacity_bytes=total_capacity,
            base_estimate=base_estimate,
            draft=draft,
            draft_ctx=draft_ctx,
            adapters=adapters,
            kv_unified=kv_unified,
        )

    def _plan_on_devices(
        self,
        record: ModelRecord,
        *,
        devices: list[int],
        gpus: Sequence[GpuInfo],
        ctx: int,
        slots: int,
        kv_k: KvCacheType,
        kv_v: KvCacheType,
        draft: ModelRecord | None,
        adapters: Sequence[AdapterRecord],
        loaded: Sequence[InstanceInfo],
        evict_allowed: bool,
        notes: list[str],
        forced: bool,
        evict_busy: bool = False,
        auto_parallel: bool = False,
        terminal: bool = True,
        extra_own_pids: Sequence[int] = (),
        priority: int = PRIORITY_BACKGROUND,
        kv_unified: bool = False,
    ) -> PlanResult:
        gpu_map = {gpu.index: gpu for gpu in gpus}
        unknown = [d for d in devices if d not in gpu_map]
        if unknown:
            estimate = self._safe_estimate(
                record,
                ctx,
                slots,
                kv_k,
                kv_v,
                len(devices),
                draft,
                None,
                adapters,
                kv_unified=kv_unified,
            )
            return LoadRejected(
                model_id=record.id,
                reason=(
                    f"device_override names GPU(s) {unknown} that do not exist "
                    f"(available: {sorted(gpu_map)})"
                ),
                estimate=estimate,
                required_bytes=estimate.total_bytes,
                available_bytes=0,
                suggestions=["clear the per-model device override to use automatic placement"],
            )

        result = self._try_devices(
            record,
            devices,
            gpu_map,
            ctx,
            slots,
            kv_k,
            kv_v,
            draft,
            record.settings.draft_ctx_size,
            adapters,
            extra_free={},
            forced=forced,
            auto_parallel=auto_parallel,
            kv_unified=kv_unified,
        )
        if result is not None:
            result.notes.extend(notes)
            return result

        if evict_allowed:
            freed: dict[int, int] = {}
            evicted: list[str] = []
            for instance in self._evictable(
                loaded, include_busy=evict_busy, for_priority=priority, for_model=record.id
            ):
                if not self._frees_on(instance, devices):
                    # A victim off these cards frees nothing for this placement
                    # and would be stopped for nothing (D87, A-9).
                    continue
                evicted.append(instance.model_id)
                for dev, amount in self.instance_footprint(instance).items():
                    freed[dev] = freed.get(dev, 0) + amount
                result = self._try_devices(
                    record,
                    devices,
                    gpu_map,
                    ctx,
                    slots,
                    kv_k,
                    kv_v,
                    draft,
                    record.settings.draft_ctx_size,
                    adapters,
                    extra_free=freed,
                    forced=forced,
                    auto_parallel=auto_parallel,
                    kv_unified=kv_unified,
                )
                if result is not None:
                    result.evict_model_ids = list(evicted)
                    result.notes.extend(notes)
                    return result

        rejection = self._reject(
            record,
            gpus=[gpu_map[d] for d in devices],
            ctx=ctx,
            slots=slots,
            kv_k=kv_k,
            kv_v=kv_v,
            kv_unified=kv_unified,
            draft=draft,
            adapters=adapters,
            loaded=loaded,
            evict_allowed=evict_allowed,
            notes=notes,
            terminal=terminal,
            forced=forced,
            extra_own_pids=extra_own_pids,
            evict_busy=evict_busy,
            priority=priority,
        )
        if forced:
            rejection.suggestions.append(
                "clear the per-model device override so the planner can use other GPUs"
            )
        return rejection

    def _largest_ctx_that_fits(
        self,
        record: ModelRecord,
        *,
        below: int,
        slots: int,
        kv_k: KvCacheType,
        kv_v: KvCacheType,
        n_devices: int,
        draft: ModelRecord | None,
        adapters: Sequence[AdapterRecord],
        available: int,
        kv_unified: bool = False,
        devices: Sequence[int] | None = None,
    ) -> int:
        """The largest ladder context under ``below`` this placement would accept (D76).

        Walks :data:`_CTX_LADDER` down from the rung under the refused window
        and asks, at each rung, for the estimate a load there would really be
        charged: :meth:`_safe_estimate`, which is the formula unless a
        measurement of that exact configuration exists (D51). The first rung
        whose total fits ``available`` is the answer; 0 when none does.

        It replaces ``budget = available - (total - kv)`` at the REFUSED
        window, which went wrong twice once D51 had corrected that window: the
        fixed cost it subtracted was the corrected one -- under the
        whole-total rule it carried 10% on the weights, so for a 177B on three
        cards the weights term alone was 78.4 GiB against 77.65 usable and the
        refusal named no window at all (ClawChat's one re-ask at
        ``max_ctx_that_fits`` then never fired) -- and the rung it named was
        then planned on whatever estimate that rung really gets, which the
        arithmetic had not asked about.

        Only rungs below the refused window: a refusal answers "what smaller
        window would load", and a measurement at one exact window can leave a
        LARGER rung fitting on the formula -- naming that would hand the
        caller a window bigger than the one just refused. A rung whose formula
        is beyond what even the band's floor (:data:`OBS_BAND_MIN`) could bring
        inside ``available`` is skipped without a lookup, so the walk touches
        the observation table only for rungs a correction could decide.
        """
        if available <= 0:
            return 0
        draft_ctx = record.settings.draft_ctx_size
        for rung in _CTX_LADDER:
            if rung >= below:
                continue
            try:
                formula = self.estimate(
                    record,
                    ctx_size=rung,
                    parallel=slots,
                    kv_cache_type=kv_k,
                    kv_cache_type_v=kv_v,
                    n_devices=n_devices,
                    draft=draft,
                    draft_ctx_size=draft_ctx,
                    adapters=adapters,
                    kv_unified=kv_unified,
                )
            except PlannerError:
                return 0
            if formula.total_bytes * OBS_BAND_MIN > available:
                continue
            charged = self._safe_estimate(
                record,
                rung,
                slots,
                kv_k,
                kv_v,
                n_devices,
                draft,
                draft_ctx,
                adapters,
                kv_unified=kv_unified,
                devices=devices,
            )
            if charged.total_bytes <= available:
                return rung
        return 0

    def _reject(
        self,
        record: ModelRecord,
        *,
        gpus: Sequence[GpuInfo],
        ctx: int,
        slots: int,
        kv_k: KvCacheType,
        kv_v: KvCacheType,
        draft: ModelRecord | None,
        adapters: Sequence[AdapterRecord],
        loaded: Sequence[InstanceInfo],
        evict_allowed: bool,
        notes: list[str],
        affinity: QuantAffinity | None = None,
        terminal: bool = True,
        forced: bool = False,
        extra_own_pids: Sequence[int] = (),
        evict_busy: bool = False,
        priority: int = PRIORITY_BACKGROUND,
        kv_unified: bool = False,
    ) -> LoadRejected:
        placement = [int(gpu.index) for gpu in gpus]
        estimate = self._safe_estimate(
            record,
            ctx,
            slots,
            kv_k,
            kv_v,
            len(gpus) or 1,
            draft,
            record.settings.draft_ctx_size,
            adapters,
            kv_unified=kv_unified,
            devices=placement or None,
        )
        per_gpu_free = {gpu.index: self.usable_bytes(gpu, forced=forced) for gpu in gpus}
        available = sum(per_gpu_free.values())
        best_single = max(per_gpu_free.values()) if per_gpu_free else 0

        suggestions: list[str] = []
        meta = record.meta

        # 0. Fewer slots at the SAME window. An explicit `parallel` -- usually a
        #    catalog row's load_args, computed against the VRAM free at that
        #    instant -- that no longer fits is more often a slot problem than a
        #    context problem, and the recommendation rule (D22) is that the
        #    window outranks the second slot. So this is offered first, and it
        #    is the exact walk a load runs (max_slots_by_vram), not arithmetic.
        max_parallel: int | None = None
        if slots > 1 and meta is not None:
            # Two placements, the way a load would try them: the best single
            # card, then the whole usable pool (each device costs a CUDA
            # context, so the pool is not simply "more room").
            usable_gpus = [g for g in gpus if per_gpu_free.get(g.index, 0) > 0]
            best_index = max(per_gpu_free, key=lambda d: per_gpu_free[d]) if per_gpu_free else None
            placements: list[tuple[int, int, list[int] | None]] = [
                (1, best_single, [int(best_index)] if best_index is not None else None)
            ]
            if len(usable_gpus) > 1:
                placements.append(
                    (len(usable_gpus), available, [int(g.index) for g in usable_gpus])
                )
            for n_devices, capacity, on_devices in placements:
                fewer, at_fewer = self.max_slots_by_vram(
                    record,
                    ctx=ctx,
                    kv_k=kv_k,
                    kv_v=kv_v,
                    n_devices=n_devices,
                    capacity_bytes=capacity,
                    cap=slots - 1,
                    draft=draft,
                    draft_ctx=record.settings.draft_ctx_size,
                    adapters=adapters,
                    kv_unified=kv_unified,
                    devices=on_devices,
                )
                if at_fewer.total_bytes <= capacity and fewer > (max_parallel or 0):
                    max_parallel = fewer
            if max_parallel is not None:
                shape = f"sharing a {ctx}-token pool" if kv_unified else f"at {ctx} tokens"
                suggestions.append(
                    f"reduce parallel from {slots} to {max_parallel}: {max_parallel} slot(s) "
                    f"{shape} fit in the VRAM usable right now (a catalog row's parallel is "
                    f"the most that placement sustained when the row was built, not a "
                    f"requirement)"
                )

        # 1. A smaller context that would actually fit, walked down the ladder
        #    with the estimate a load at each rung is really charged -- the
        #    per-layer geometry (D22), corrected where a measurement of that
        #    exact configuration exists (D51) and the formula elsewhere (D76).
        #    The uniform formula only when the metadata cannot support a
        #    per-layer answer.
        max_ctx: int | None = None
        if meta is not None:
            raw = 0
            if not kv_geometry_unknown(meta):
                raw = self._largest_ctx_that_fits(
                    record,
                    below=ctx,
                    slots=slots,
                    kv_k=kv_k,
                    kv_v=kv_v,
                    n_devices=len(gpus) or 1,
                    draft=draft,
                    adapters=adapters,
                    available=available,
                    kv_unified=kv_unified,
                    devices=placement or None,
                )
            if raw <= 0 and not kv_layers(meta):
                budget = available - (estimate.total_bytes - estimate.kv_bytes)
                raw = _round_ctx_down(
                    max_ctx_for_budget(
                        budget_bytes=budget,
                        n_layer=meta.n_layer,
                        n_head_kv=meta.n_head_kv or meta.n_head,
                        head_dim_k=meta.head_dim_k,
                        head_dim_v=meta.head_dim_v,
                        kv_type_k=kv_k,
                        kv_type_v=kv_v,
                        # A shared pool divides by nothing: every slot may use it.
                        parallel=1 if kv_unified else slots,
                    )
                )
            max_ctx = raw or None
            if max_ctx and max_ctx < ctx:
                suggestions.append(
                    f"reduce context from {ctx} to {max_ctx} tokens (KV cache is "
                    f"{estimate.kv_bytes / (1024**3):.2f} GiB at {ctx})"
                )

        # 2. A cheaper KV cache type, when the KV term is what is hurting.
        if estimate.kv_bytes > estimate.weights_bytes * 0.25 and kv_k == "f16":
            suggestions.append(
                "set KV cache type to q8_0 (roughly halves KV cache VRAM for a small quality cost)"
            )

        # 3. Weights alone too big -> only a smaller quant can help.
        if estimate.weights_bytes > available:
            repo = f"{record.publisher}/{record.repo}" if record.repo else record.id
            suggestions.append(
                f"the weights alone need {estimate.weights_bytes / (1024**3):.2f} GiB -- "
                f"download a smaller quantization of {repo}"
            )

        # 4. Drop the draft model if that is what tipped it over.
        draft_total = estimate.draft_weights_bytes + estimate.draft_kv_bytes
        if draft_total > 0 and (estimate.total_bytes - draft_total) <= available:
            suggestions.append(
                f"remove the draft model '{draft.id if draft else '?'}' -- without it "
                f"({draft_total / (1024**3):.2f} GiB) this load would fit"
            )

        # 5. Pinned models are holding VRAM the planner is not allowed to reclaim.
        pinned = [i.model_id for i in loaded if self._is_pinned(i)]
        if pinned:
            suggestions.append(f"unpin or unload pinned model(s): {', '.join(pinned)}")
        elif not evict_allowed and loaded:
            suggestions.append(
                "planner.on_insufficient is 'reject'; set it to 'evict' to auto-unload idle models"
            )
        # 5b. Higher-tier models this load may not displace (D46). Without the
        # line, an empty eviction list beside "does not fit" reads as "pinned
        # or busy", which would be the wrong diagnosis here.
        outranked = [i for i in loaded if not self._is_pinned(i) and i.priority < priority]
        if outranked:
            held = ", ".join(f"{i.model_id} (priority {i.priority})" for i in outranked)
            suggestions.append(
                f"VRAM is held by higher-priority models this load does not outrank: "
                f"{held}; load with a better priority tier, or unload them"
            )

        reason_parts = [
            f"largest single GPU offers {best_single / (1024**3):.2f} GiB usable "
            f"(headroom {self.config.planner.headroom_fraction:.0%} reserved)"
        ]
        if len(gpus) > 1:
            reason_parts.append(
                f"and {available / (1024**3):.2f} GiB across {len(gpus)} GPUs combined"
            )
        # 6. A 'require' affinity may be what excluded otherwise-usable GPUs.
        if affinity is not None and affinity.mode == "require":
            capable = [g.index for g in gpus if self._eligible_for(g, affinity)]
            if not capable:
                suggestions.insert(
                    0,
                    f"no GPU meets the compute capability {affinity.min_compute_capability} "
                    f"required for {record.quant}; set planner.quant_affinity."
                    f"{record.quant}.mode to 'prefer' to allow slower hardware",
                )

        # 7. Who actually took the VRAM. On a box that also runs ComfyUI or a
        # training job, "not enough VRAM" without attribution is unactionable:
        # the numbers are right and the user still cannot tell what to close.
        # Silently empty when NVML cannot enumerate processes (containers/WSL).
        # Only for the refusal that actually reaches the caller: this walks
        # every process on every GPU, and a ladder walk asks for a dozen
        # rejections it will throw away.
        holders = self._vram_holders(loaded, extra_own_pids) if terminal else []
        foreign = [h for h in holders if not h.is_ours and h.used_bytes > 0]
        if foreign:
            top = sorted(foreign, key=lambda h: -h.used_bytes)[:4]
            suggestions.append(
                "VRAM is held by other processes: " + "; ".join(h.describe() for h in top)
            )

        # 8. Our own policy may be what is holding the memory back.
        excluded = sorted(set(self.config.planner.excluded_devices) & {g.index for g in gpus})
        if excluded and not forced:
            suggestions.append(
                f"planner.excluded_devices reserves CUDA {excluded} for other software; "
                f"remove an index there to let the planner use it"
            )
        reserved = {
            index: mb
            for index, mb in self.config.planner.reserved_mb.items()
            if mb > 0 and index in {g.index for g in gpus}
        }
        if reserved:
            suggestions.append(
                "planner.reserved_mb holds back "
                + ", ".join(f"{mb} MiB on CUDA{index}" for index, mb in sorted(reserved.items()))
            )

        # 9. The box may be BUSY rather than full. A model serving a request is
        # not an eviction candidate (D36) -- killing a child mid-stream fails a
        # live request to save a future one -- so a refusal that would have
        # succeeded against an idle machine must say so, and say it is worth
        # waiting. "Not enough VRAM" for a condition that clears itself in
        # seconds is the least actionable message this planner can produce.
        busy: list[dict[str, Any]] = []
        retry_after: float | None = None
        if evict_allowed and not evict_busy:
            blocked = [
                i
                for i in self.busy_instances(loaded)
                if not self._is_pinned(i) and i.model_id != record.id
            ]
            if blocked:
                busy = [
                    {"model_id": i.model_id, "active_requests": i.active_requests} for i in blocked
                ]
                retry_after = BUSY_RETRY_AFTER_S
                names = ", ".join(
                    f"{i.model_id} ({i.active_requests} in flight)"
                    if i.active_requests
                    else f"{i.model_id} (still loading)"
                    for i in blocked
                )
                suggestions.insert(
                    0,
                    f"wait ~{BUSY_RETRY_AFTER_S:.0f}s: {names} would free the VRAM but is "
                    f"serving right now and is never evicted mid-request; pass force=true "
                    f"to evict it anyway",
                )

        if not suggestions:
            suggestions.append("free VRAM on the box, or choose a smaller model")

        rejected = LoadRejected(
            model_id=record.id,
            reason=", ".join(reason_parts) + ".",
            estimate=estimate,
            required_bytes=estimate.total_bytes,
            available_bytes=available,
            per_gpu_free=per_gpu_free,
            busy_models=busy,
            retry_after_s=retry_after,
            max_ctx_that_fits=max_ctx,
            max_parallel_that_fits=max_parallel,
            suggestions=suggestions,
            notes=list(notes),
            vram_holders=holders,
        )
        # A rung the ladder walked past is not news: fifteen INFO lines per
        # ordinary load, none of which was the outcome, buried the one that
        # was. The terminal refusal is logged by the caller, with the ladder
        # summary attached.
        log.debug(
            "load rejected",
            model_id=record.id,
            required_mb=round(estimate.total_bytes / MB),
            available_mb=round(available / MB),
            ctx=ctx,
            kv=kv_k,
            terminal=terminal,
            breakdown=estimate.breakdown_mb(),
        )
        for note in notes:
            log.debug("planner note", model_id=record.id, note=note)
        return rejected

    def _vram_holders(
        self, loaded: Sequence[InstanceInfo], extra_own_pids: Sequence[int] = ()
    ) -> list[VramProcess]:
        """Processes holding VRAM, with our own children marked as ours.

        The pids of our llama-server children come from the instance table, so
        a rejection can say "2.1 GiB held by python.exe (pid 1234)" about a
        foreign process without blaming the models we loaded on purpose.
        ``extra_own_pids`` covers a child deliberately left out of ``loaded``
        (the resident instance of a forced reload).
        """
        own = [i.pid for i in loaded if i.pid is not None] + list(extra_own_pids)
        return vram_processes(self.probe, own_pids=own)

    # -- eviction ---------------------------------------------------------

    @staticmethod
    def _is_pinned(instance: InstanceInfo) -> bool:
        """A TTL of 0 means pinned; that is the wire representation everywhere."""
        return instance.ttl_s == 0

    def _lease_protected(self, for_model: str | None) -> frozenset[str]:
        """Model ids a standing lease names that ``for_model``'s load may not evict (D87)."""
        if self.leases is None or not len(self.leases):
            return frozenset()
        protected: set[str] = set()
        for lease in self.leases.all():
            if for_model is not None and for_model in lease.model_ids:
                continue  # the holder's own load: its lease-mates are its business
            protected.update(lease.model_ids)
        return frozenset(protected)

    @staticmethod
    def _frees_on(instance: InstanceInfo, devices: Iterable[int]) -> bool:
        """Whether evicting ``instance`` frees anything on ``devices`` (D87, A-9)."""
        wanted = {int(d) for d in devices}
        footprint = Planner.instance_footprint(instance)
        if footprint:
            return any(int(d) in wanted and amount > 0 for d, amount in footprint.items())
        plan = instance.plan
        return plan is not None and bool(wanted & {int(d) for d in plan.devices})

    def _evictable(
        self,
        loaded: Sequence[InstanceInfo],
        *,
        include_busy: bool = False,
        for_priority: int | None = None,
        for_model: str | None = None,
    ) -> list[InstanceInfo]:
        """Unpinned, idle instances, worst tier first, least-recently-used within one.

        Instances with in-flight requests are never evicted -- killing a child
        mid-stream fails a live request to save a future one, which is the
        wrong trade on a server several agents share. Nor is one that is still
        ``loading``: it has not taken the VRAM its plan promises, so evicting it
        frees a figure that does not exist yet (the same reasoning D29 used to
        serialise loads in the first place).

        ``include_busy`` is the ONE override, reached only by an explicit
        ``force=True`` from a human-driven caller (D36). A JIT load never sets
        it: an inference request that arrives mid-stream for somebody else must
        queue or be refused, never win by killing the stream.

        ``for_priority`` is the asking load's tier (D46): only instances at the
        same or a lower tier (an equal or higher number) are candidates, so a
        background load can never displace the chat model to make room for
        itself. ``None`` applies no tier rule -- the informational surfaces
        that predate tiers.

        A model a standing GPU lease NAMES is never a candidate for anyone but
        that lease's own models (D87, A-9): the lease is its holder's promise,
        and an outsider's ladder stopping the holder's model -- wherever it
        happens to sit -- broke it as surely as a load onto the leased card
        would. ``for_model`` is the model asking; a model named by the same
        lease may displace its lease-mate (the holder rearranging its own
        cards). ``None`` (the informational surfaces) exempts every owner.
        ``force`` does not lift this: ``include_busy`` is about streams, and a
        lease is released, never evicted around.
        """
        protected = self._lease_protected(for_model)
        keeps = self.keeps if for_priority is not None else None
        candidates = [
            i
            for i in loaded
            if not self._is_pinned(i)
            and i.state == "ready"
            and (include_busy or i.active_requests == 0)
            and (for_priority is None or i.priority >= for_priority)
            and i.model_id not in protected
            and not (keeps is not None and keeps(i.model_id, for_priority or 0))
        ]
        return sorted(
            candidates,
            key=lambda i: (-i.priority, i.last_activity_at or i.started_at or 0.0),
        )

    @staticmethod
    def busy_instances(loaded: Sequence[InstanceInfo]) -> list[InstanceInfo]:
        """Instances a load must not disturb: serving a request, or still loading."""
        return [i for i in loaded if i.active_requests > 0 or i.state == "loading"]

    @staticmethod
    def instance_footprint(instance: InstanceInfo) -> dict[int, int]:
        """Per-GPU bytes an instance is believed to hold (from its own plan).

        Public because three surfaces need the same figure and a second
        definition of "how much is this child holding" is how two of them start
        disagreeing: the eviction ladder credits it for a victim, ``reload_of``
        (D30) credits it for the child being replaced, and the catalog credits
        it to a *loaded* model when computing that model's own rows (D36) --
        otherwise every row of a resident model is judged against VRAM the row
        itself would release.
        """
        if instance.plan is None:
            return {}
        return dict(instance.plan.per_gpu_bytes)

    # -- misc -------------------------------------------------------------

    def _flash_attn_for(self, record: ModelRecord) -> FlashAttn:
        return record.settings.flash_attn or self.config.models.default_flash_attn

    def ubatch_for(self, record: ModelRecord, slots: int = 1) -> int:
        """The ``-ub`` a launch of ``record`` at ``slots`` gets, as a real number.

        Shares :func:`effective_ubatch` with the supervisor, so the VRAM the
        planner charges for the micro-batch is the micro-batch the child really
        runs with -- including the automatic many-slots raise (D38 §5 / D40),
        which is why ``slots`` matters: the estimate for an eight-slot rung must
        include the bigger compute buffer that rung will actually allocate.
        ``None`` from the shared policy means "engine default", i.e. 512.
        """
        ub = effective_ubatch(
            settings_ubatch=record.settings.ubatch_size,
            engine_ubatch=getattr(self.config.engine, "ubatch_size", None),
            engine_ubatch_many_slots=getattr(self.config.engine, "ubatch_many_slots", None),
            slots=slots,
        )
        return ub if ub is not None else DEFAULT_UBATCH

    def _split_mode_for(self, record: ModelRecord) -> SplitMode:
        return record.settings.split_mode or "layer"

    def _trained_context_notes(self, record: ModelRecord, ctx: int) -> list[str]:
        """Warn when the requested context exceeds the model's trained window.

        Asking for 256K on a 128K model is not an error and is not clamped
        here: with RoPE scaling it is a legitimate (if lossy) thing to want, and
        silently reducing it would be its own kind of lie. What is *not*
        acceptable is for it to be invisible -- the failure mode is a user who
        believes they have 256K, gets whatever the engine decides, and sees only
        degraded output. So the mismatch is stated, with the knob that makes it
        real (``rope_freq_scale``, already a per-model setting).
        """
        meta = record.meta
        if meta is None or meta.n_ctx_train <= 0 or ctx <= meta.n_ctx_train:
            return []
        return [
            f"requested context {ctx} exceeds this model's trained context window of "
            f"{meta.n_ctx_train}: going beyond it needs RoPE scaling (set the per-model "
            f"rope_freq_scale, e.g. {meta.n_ctx_train / ctx:.3f}, or rope_scaling) -- "
            f"without it quality degrades past {meta.n_ctx_train} tokens"
        ]

    def _context_budget_notes(self, record: ModelRecord, ctx: int, slots: int) -> list[str]:
        """Warn when a vision model's context cannot hold the images it will get.

        Images do not add VRAM beyond the KV cache already reserved for
        ``ctx_size`` -- llama.cpp allocates the full KV up front. What they do
        is *consume* that context, hundreds to thousands of tokens each. An
        agent workload that pastes screenshots into an 8k window will fail on
        context, not on memory, so this is a budgeting warning rather than a
        VRAM term.
        """
        notes: list[str] = []
        if not record.capabilities.vision:
            return notes
        per_image = self._image_tokens(record)
        max_images = self.config.gateway.max_images_per_request
        needed = per_image * max_images
        if needed + 2048 > ctx:
            notes.append(
                f"vision model: {per_image} tokens/image x {max_images} max images = "
                f"{needed} tokens, which leaves little of the {ctx}-token context for "
                f"text; consider raising context"
            )
        return notes

    def _image_tokens(self, record: ModelRecord) -> int:
        """Context tokens one image consumes, from mmproj metadata when available."""
        default = self.config.planner.image_tokens_default
        meta = record.meta
        if meta is None:
            return default
        patches = meta.vision_n_patch
        if patches:
            return int(patches)
        if meta.vision_image_size and meta.vision_patch_size:
            side = meta.vision_image_size // max(1, meta.vision_patch_size)
            return max(1, side * side)
        return default

    # -- calibration ------------------------------------------------------

    def calibrate(self, observations: Sequence[dict[str, object]]) -> float | None:
        """Apply a tuned ``compute_overhead_fraction`` from load history.

        Returns the new value, or ``None`` when nothing changed. Mutates the
        live config in memory only -- config.yaml is never rewritten, so a
        calibration that turns out badly is undone by a restart rather than by
        editing a file. Called once at startup; see
        :func:`calibrated_overhead_fraction` for the guards.
        """
        current = float(self.config.planner.compute_overhead_fraction)
        tuned = calibrated_overhead_fraction(observations, current=current)
        clean = clean_observations(observations)
        formula_rows = formula_observations(observations)
        if tuned is None:
            log.debug(
                "compute overhead fraction left as configured",
                current=round(current, 4),
                rows=len(clean),
                formula_rows=len(formula_rows),
                min_rows=CALIBRATION_MIN_ROWS,
            )
            return None
        self.config.planner.compute_overhead_fraction = tuned
        log.info(
            "calibrated compute overhead fraction from load history",
            previous=round(current, 4),
            tuned=round(tuned, 4),
            direction="down" if tuned < current else "up",
            rows=len(clean),
            formula_rows=len(formula_rows),
            clamp=[OVERHEAD_FRACTION_MIN, OVERHEAD_FRACTION_MAX],
            max_step_down=CALIBRATION_MAX_STEP_DOWN,
            detail=(
                "in memory only, once per process: config.yaml is the anchor, and the "
                "next boot calibrates from its value again (D18, D63)"
            ),
        )
        return tuned

    def observe(
        self,
        *,
        model_id: str,
        plan: LoadPlan,
        actual_bytes: int,
        ok: bool = True,
        note: str | None = None,
        per_gpu_actual: Mapping[int, int] | None = None,
        gguf_size: int | None = None,
    ) -> None:
        """Record predicted-vs-actual VRAM so the fudge factor can be tuned.

        Since D88 the stored row also names WHERE and WHAT it measured, the
        columns migration 011 added to the D51 match key: ``class_key`` (the
        plan's cards' classes, from the probe), ``split_mode`` (``"none"`` on
        one card, else what the child was launched with -- the supervisor
        writes the resolved mode back onto the plan) and ``gguf_size``, which
        the caller passes because a plan does not carry its file.

        Logged at INFO with the ratio, and forwarded to the observation sink
        (the SQLite table) when one is wired in.

        A plan has up to two estimates, and this is where they are kept apart
        (D63). The *formula* estimate is what the planner computed from GGUF
        geometry and ``compute_overhead_fraction``; the *planned* total is
        what the plan reserved, which D51 may have sized from the last
        measurement of the same configuration: the weights exact plus
        :data:`OBS_SAFETY` on the rest (D76). The planner's error --
        ``error_pct``, the bar, the warning -- is always formula-vs-actual. A
        corrected plan reports actual-vs-planned as its ``margin_pct``; a
        negative margin of ``(OBS_SAFETY - 1)`` times the measured bytes above
        the weights (a few percent for a weights-heavy model, at most ``-9.1%``
        under the whole-total rule) is the band working as designed and is
        never warned about, while a child holding more than the corrected
        total by the bar is, because that is the direction the band exists to
        cover. A corrected plan whose correction this process cannot
        account for (:meth:`_correction_spent_on`) is recorded with the formula
        unknown rather than with the corrected total dressed up as it.

        The stored row's ``note`` is the caller's provenance marker, untouched,
        so D51's match rule (which keys on that literal) reads the row back
        unchanged. Its ``predicted_bytes`` and ``weights_bytes`` are the
        FORMULA's -- what the columns meant before D51 started reserving a
        corrected total -- and the row says so by carrying the formula under
        ``per_gpu_planned[OBSERVATION_FORMULA_KEY]`` (see :func:`formula_terms`),
        with ``planned_bytes`` beside it for what the plan really reserved. A
        row without that key is a legacy row whose ``predicted_bytes`` may be a
        corrected total, which is why the calibrator reads it only in the
        direction that cannot be the band; a plan whose formula is unknown is
        stored exactly as a legacy row.

        ``per_gpu_actual`` is what the child really holds on each of the plan's
        devices (D39's per-adapter measurement). It is stored beside the plan's
        own ``per_gpu_bytes`` (D40) and compared here: a device that ended up
        holding more than :data:`PER_DEVICE_OVERRUN_WARN` times its planned
        share is a WARNING naming the card and both numbers, because that is
        the delta a tight placement OOMs on -- and it was invisible while the
        observation was one total.
        """
        planned = plan.estimate.total_bytes
        class_key, split_mode = self._placement_shape_of_plan(plan)
        applied = self._correction_spent_on(model_id, plan)
        corrected = applied is not None or any(
            n.startswith(CORRECTION_NOTE_PREFIX) for n in plan.notes
        )
        formula: VramEstimate | None
        if applied is not None:
            formula = applied.formula
        elif corrected:
            formula = None
        else:
            formula = plan.estimate
        fraction = float(self.config.planner.compute_overhead_fraction)
        predicted = formula.total_bytes if formula is not None else None
        error_pct = ((actual_bytes - predicted) / predicted * 100.0) if predicted else None
        margin_pct = ((actual_bytes - planned) / planned * 100.0) if corrected and planned else None
        reference = predicted if predicted else planned
        ratio = (actual_bytes / reference) if reference else 0.0
        log.info(
            "load observation",
            model_id=model_id,
            predicted_mb=round(predicted / MB) if predicted is not None else None,
            planned_mb=round(planned / MB),
            actual_mb=round(actual_bytes / MB),
            ratio=round(ratio, 3),
            error_pct=round(error_pct, 1) if error_pct is not None else None,
            corrected=corrected,
            margin_pct=round(margin_pct, 1) if margin_pct is not None else None,
            correction_factor=(
                round(applied.correction.factor, 3) if applied is not None else None
            ),
            ctx=plan.ctx_size,
            devices=plan.devices,
            per_device_mb=(
                {str(d): round(b / MB) for d, b in sorted(per_gpu_actual.items())}
                if per_gpu_actual
                else None
            ),
        )
        overruns = per_device_overruns(plan, per_gpu_actual)
        if overruns:
            log.warning(
                "a device holds more than its planned share",
                model_id=model_id,
                devices=plan.devices,
                overruns={
                    f"CUDA{d}": {"planned_mb": round(p / MB), "actual_mb": round(a / MB)}
                    for d, p, a in overruns
                },
                detail=(
                    "llama.cpp places the output layer on the last device of the list; "
                    "the planner now charges it there (D40), so a persistent overrun "
                    "means the charge is too small for this model"
                ),
            )
        # One bar per direction (D69 §6): an under-estimate (the child holds
        # more than the formula said) is the OOM direction and keeps the 5%
        # bar; an over-estimate is measured against the wider band D51 would
        # reserve anyway. See PREDICTION_OVER_ESTIMATE_WARN_PCT.
        bar_pct = (
            PREDICTION_OVER_ESTIMATE_WARN_PCT
            if error_pct is not None and error_pct < 0
            else PREDICTION_ERROR_WARN_PCT
        )
        within_bar: bool | None = abs(error_pct) <= bar_pct if error_pct is not None else None
        if not corrected and error_pct is not None and not within_bar:
            log.warning(
                "vram prediction error exceeds the bar",
                model_id=model_id,
                predicted_mb=round(predicted / MB) if predicted is not None else None,
                actual_mb=round(actual_bytes / MB),
                error_pct=round(error_pct, 1),
                bar_pct=bar_pct,
                ctx=plan.ctx_size,
                parallel=plan.parallel,
                kv=f"{plan.kv_cache_type}/{plan.kv_cache_type_v}",
                devices=plan.devices,
                breakdown_mb=plan.estimate.breakdown_mb(),
                detail=(
                    "the formula for this model is off by more than the bar; D51 corrects "
                    "the next plan of this exact configuration from this measurement, but "
                    "a persistent miss is a term the formula does not model"
                ),
            )
        elif corrected and margin_pct is not None and margin_pct > PREDICTION_ERROR_WARN_PCT:
            log.warning(
                "measured footprint exceeds the corrected estimate",
                model_id=model_id,
                planned_mb=round(planned / MB),
                actual_mb=round(actual_bytes / MB),
                margin_pct=round(margin_pct, 1),
                bar_pct=PREDICTION_ERROR_WARN_PCT,
                formula_mb=round(predicted / MB) if predicted is not None else None,
                correction_factor=(
                    round(applied.correction.factor, 3) if applied is not None else None
                ),
                ctx=plan.ctx_size,
                parallel=plan.parallel,
                kv=f"{plan.kv_cache_type}/{plan.kv_cache_type_v}",
                devices=plan.devices,
                detail=(
                    "D51 sized this plan from the last measurement of this configuration "
                    f"(the weights exact, {round((OBS_SAFETY - 1) * 100)}% on the rest), and "
                    "the child holds more than even that: the earlier measurement did not "
                    "describe this placement (the device set or split moved) or the "
                    "footprint grew; the next plan of this configuration is corrected from "
                    "this measurement"
                ),
            )
        self._last_observations[model_id] = {
            "model_id": model_id,
            "predicted_bytes": int(predicted) if predicted is not None else None,
            "planned_bytes": int(planned),
            "actual_bytes": int(actual_bytes),
            "error_pct": round(error_pct, 2) if error_pct is not None else None,
            "within_bar": within_bar,
            # The bar this miss was held to: 5% under, 10% over (D69 §6).
            "bar_pct": bar_pct,
            "over_bar_pct": PREDICTION_OVER_ESTIMATE_WARN_PCT,
            "corrected": corrected,
            "correction_factor": (
                round(applied.correction.factor, 4) if applied is not None else None
            ),
            "margin_pct": round(margin_pct, 2) if margin_pct is not None else None,
            "overhead_fraction": fraction,
            "ctx_size": plan.ctx_size,
            "parallel": plan.parallel,
            "kv_unified": bool(plan.kv_unified),
            "kv_cache_type": plan.kv_cache_type,
            "kv_cache_type_v": plan.kv_cache_type_v,
            "devices": list(plan.devices),
            "class_key": class_key,
            "split_mode": split_mode,
            "per_gpu_planned_mb": {
                str(d): round(b / MB) for d, b in sorted(plan.per_gpu_bytes.items())
            },
            "per_gpu_actual_mb": (
                {str(d): round(b / MB) for d, b in sorted(per_gpu_actual.items())}
                if per_gpu_actual
                else None
            ),
            "ok": ok,
            "note": note,
        }
        if self._observation_sink is not None:
            # The plan's per-card shares, plus the formula the plan started
            # from (D63). The formula rides in this JSON column rather than in
            # a new column or a new note marker: D51's match rule keys on the
            # literal note and reads the same row back, and D40 made the
            # column JSON precisely so a row could grow without a schema
            # change. Absent when the formula is unknown, so the row then
            # reads exactly as a legacy one.
            planned_shares: dict[str, Any] = {
                str(d): int(b) for d, b in sorted(plan.per_gpu_bytes.items())
            }
            if plan.kv_unified:
                # A shared pool (D72) is its own configuration: this metadata
                # key is what keeps db.matching_observation from spending the
                # row on a partitioned plan of the same (ctx, slots), or one of
                # those on a pool. Absent -- not false -- on every other row,
                # so those read exactly as before.
                planned_shares[OBSERVATION_KV_UNIFIED_KEY] = True
            if formula is not None:
                planned_shares[OBSERVATION_FORMULA_KEY] = {
                    "total_bytes": int(formula.total_bytes),
                    "weights_bytes": int(formula.weights_bytes),
                    "compute_bytes": int(formula.compute_bytes),
                    "planned_bytes": int(planned),
                    "overhead_fraction": fraction,
                    "corrected": corrected,
                    "factor": (
                        round(applied.correction.factor, 6) if applied is not None else None
                    ),
                }
            self._observation_sink(
                {
                    "model_id": model_id,
                    "ctx_size": plan.ctx_size,
                    "parallel": plan.parallel,
                    "kv_cache_type": plan.kv_cache_type,
                    # The V half too (migration 007). Calibration never needed
                    # it -- it averages ratios across every model. Reading ONE
                    # row back as an estimate (D51) does: K and V are set
                    # independently and a quantized V cache is roughly half the
                    # V bytes, so a row that cannot name its V type cannot
                    # safely describe the placement that asks for it.
                    "kv_cache_type_v": plan.kv_cache_type_v,
                    "devices": ",".join(str(d) for d in plan.devices),
                    # The FORMULA's total and weights whenever the formula is
                    # known -- what these columns meant under D18, before D51
                    # started reserving a corrected total -- so actual over
                    # predicted in this table is the formula's error again and
                    # never the band. The block above says which it is; a plan
                    # whose formula is unknown stores what it reserved, exactly
                    # as a legacy row does.
                    "predicted_bytes": int(predicted) if predicted is not None else int(planned),
                    "actual_bytes": actual_bytes,
                    "weights_bytes": (
                        int(formula.weights_bytes)
                        if formula is not None
                        else int(plan.estimate.weights_bytes)
                    ),
                    "ok": 1 if ok else 0,
                    "note": note,
                    "per_gpu_planned": json.dumps(planned_shares),
                    "per_gpu_actual": (
                        json.dumps({str(d): int(b) for d, b in sorted(per_gpu_actual.items())})
                        if per_gpu_actual
                        else None
                    ),
                    # The D88 half of the match key (migration 011): which
                    # kind of cards, which split, which file. NULL where this
                    # process cannot say, which reads back as a legacy row.
                    "class_key": class_key,
                    "split_mode": split_mode,
                    "gguf_size": int(gguf_size) if gguf_size else None,
                }
            )


#: A device holding more than this multiple of its planned share is worth a
#: WARNING in the load observation (D40). 15%: below the 10% headroom plus the
#: CUDA context charge the planner already keeps per card, a smaller overrun
#: is noise; above it the card was genuinely planned too tight.
PER_DEVICE_OVERRUN_WARN = 1.15


def per_device_overruns(
    plan: LoadPlan, per_gpu_actual: Mapping[int, int] | None
) -> list[tuple[int, int, int]]:
    """``(device, planned_bytes, actual_bytes)`` for every device over the bar.

    Only devices the plan named and measured are compared; a card with no
    planned share (``0``) is skipped rather than reported as infinitely over.
    """
    if not per_gpu_actual:
        return []
    out: list[tuple[int, int, int]] = []
    for device in plan.devices:
        planned = int(plan.per_gpu_bytes.get(device, 0) or 0)
        actual = int(per_gpu_actual.get(device, 0) or 0)
        if planned <= 0 or actual <= 0:
            continue
        if actual > planned * PER_DEVICE_OVERRUN_WARN:
            out.append((device, planned, actual))
    return out


def post_load_headroom_shortfall(
    plan: LoadPlan,
    actual_bytes: int,
    gpus: Sequence[GpuInfo],
    *,
    headroom_fraction: float,
    bar_pct: float = PREDICTION_ERROR_WARN_PCT,
) -> list[dict[str, int]]:
    """The cards a load that ran over its plan left inside their headroom (D92).

    2026-11-25: an 8-slot load of an 8B model was planned at 54,356 MB and
    measured 59,831 MB (+10.1%). The planner warned and served it anyway; GPU0
    was left with ~1.4 GB of 32.6, WDDM paged the child's working set, and every
    decode step waited on the bus -- about 5 tok/s per request instead of
    ~120, for ten hours, with no error anywhere. The same model at 7 slots with
    4.5 GB left on the card ran at 125.

    A load is refused after the fact only when BOTH hold, so a placement the
    planner sized correctly is never second-guessed:

    * it measured more than ``bar_pct`` over what the plan reserved (the OOM
      direction of the prediction bar), and
    * some card of the plan now has less free VRAM than the headroom the
      planner promised to keep (``headroom_fraction`` of its total).

    Returns one row per such card -- ``{"device", "free_bytes",
    "headroom_bytes", "total_bytes"}`` -- or ``[]``. ``headroom_fraction`` 0
    (the operator gave up the reserve) never refuses.
    """
    planned = int(plan.estimate.total_bytes or 0)
    if headroom_fraction <= 0 or planned <= 0 or actual_bytes <= 0:
        return []
    if actual_bytes <= planned * (1.0 + bar_pct / 100.0):
        return []
    wanted = {int(d) for d in plan.devices}
    out: list[dict[str, int]] = []
    for gpu in gpus:
        if int(gpu.index) not in wanted or gpu.total_bytes <= 0:
            continue
        headroom = int(gpu.total_bytes * headroom_fraction)
        if int(gpu.free_bytes) < headroom:
            out.append(
                {
                    "device": int(gpu.index),
                    "free_bytes": int(gpu.free_bytes),
                    "headroom_bytes": headroom,
                    "total_bytes": int(gpu.total_bytes),
                }
            )
    return out


#: --- observed-footprint correction (D51) --------------------------------
#:
#: What the measured bytes ABOVE the model's weights are multiplied by before
#: the planner will spend a measurement as an estimate (D51, narrowed by D76).
#: The observation is one sample of a placement the planner is about to make
#: again but not identically: tensor-split proportions are recomputed from live
#: free VRAM on every load, so the same model on the same cards can land a
#: little differently, and the compute buffers move with the batch the child
#: happens to be serving when it is measured. 10% is the price of keeping the
#: error direction pointed at "refuse", which costs a load that would have fit,
#: rather than at "OOM", which costs a child mid-request.
#:
#: The weights are exempt (D76): they are the summed tensor bytes of the file
#: (less D73's host-resident table), the one term that does not move between
#: loads. Until D76 the margin multiplied the WHOLE measurement, so a 177B
#: whose ~71 GiB of weights sat on three cards was charged ~7 GiB of margin on
#: bytes that cannot grow, and any load measured above ~91% of usable capacity
#: (``1 / OBS_SAFETY`` of it) could never be planned again. A measurement below
#: the formula's own weights keeps the whole-total rule: the formula's weights
#: are then the term the measurement disproves, not one it can lean on.
OBS_SAFETY = 1.10

#: A correction whose factor is this close to 1 is no correction at all, and
#: :func:`observed_correction` returns ``None`` for it: the plan then stays on
#: the formula and is observed as uncorrected. Named because
#: :data:`PREDICTION_OVER_ESTIMATE_WARN_PCT` has to cover the over-estimates it
#: leaves uncorrected (D69 §6).
OBS_NOOP_TOLERANCE = 0.005

#: The floor the correction may pull the estimate down to, as a fraction of the
#: formula's own answer. A row that is a fluke -- or contaminated in some way
#: the note check has not yet learned to spot -- can talk the estimate down by
#: at most 40%. The live Gemma-4-E4B case lands at 0.674, comfortably inside
#: it; anything claiming a model is less than 60% of its computed size is more
#: likely a measurement that missed an allocation than a discovery.
OBS_BAND_MIN = 0.60

#: And the ceiling. A load that measured far ABOVE its estimate is real
#: information -- Dark-Scarlett-27B came in at 1.042 -- and the correction
#: raises the estimate for it, which is the direction that prevents OOM. But
#: past 30% over, the formula is not slightly stale, it is missing a term, and
#: quietly padding every plan of that model would hide the bug instead of
#: fixing it. The clamp is the point, not a detail: exactly as with
#: :data:`OVERHEAD_FRACTION_MIN`, a feedback loop with no bound is a way to
#: make the planner slowly wrong with nobody noticing.
OBS_BAND_MAX = 1.30


#: How every D51 correction note begins. :meth:`Planner.observe` reads it
#: back off the plan (D63): a plan carrying this sentence was sized from a
#: measurement, whether or not this process still remembers which one, and
#: must never be measured against as if its total were the formula's.
CORRECTION_NOTE_PREFIX = "estimate corrected x"


@dataclass(frozen=True)
class ObservedCorrection:
    """A measured footprint the planner has decided to trust, and by how much.

    ``factor`` is the corrected total over the formula's total; ``note`` is
    the sentence the chosen plan carries into the ``load planned`` log and the
    API response, because a plan whose numbers were silently overridden by
    history is a plan nobody can debug.

    ``weights_bytes`` is what the safety margin was NOT applied to (D76): the
    current formula's weights term when the measurement covers it, else ``0``
    (the whole-total rule). :func:`corrected_estimate` keeps exactly that many
    bytes as the corrected estimate's weights and spends the correction on the
    other terms; with ``0`` every term is scaled by ``factor``, as before D76.
    """

    factor: float
    observed_bytes: int
    formula_bytes: int
    clamped: bool
    note: str
    weights_bytes: int = 0
    #: The row predates D88's card-class key and was matched as a legacy row
    #: (owner decision F-6): it cannot say on which kind of card it measured.
    legacy: bool = False
    #: Whose measurement this is when it is not the planned record's own: a
    #: virtual copy borrowing its base's history (D88). ``None`` = its own.
    source_model_id: str | None = None

    @property
    def corrected_bytes(self) -> int:
        """The total the planner charges for this configuration."""
        return int(round(self.formula_bytes * self.factor))


@dataclass(frozen=True)
class AppliedCorrection:
    """A correction as it was spent on one estimate (D63).

    ``formula`` is the estimate the formula produced and ``corrected`` is what
    :func:`corrected_estimate` made of it -- the estimate the plan then carried.
    :meth:`Planner.observe` matches a plan against ``corrected`` term by term
    before it will report ``formula`` as the number the child was predicted
    from.
    """

    correction: ObservedCorrection
    formula: VramEstimate
    corrected: VramEstimate


#: ``(model_id, ctx, slots, kv_k, kv_v, n_devices, kv_unified, class_key,
#: split_mode)``: one configuration as the D51 lookup and
#: :attr:`Planner._applied_corrections` key it.
_CorrectionKey = tuple[str, int, int, str, str, int, bool, str | None, str | None]


def _correction_key(
    model_id: str,
    ctx: int,
    slots: int,
    kv_k: str,
    kv_v: str,
    n_devices: int,
    kv_unified: bool = False,
    class_key: str | None = None,
    split_mode: str | None = None,
) -> _CorrectionKey:
    # ``kv_unified`` after the count (D72): a shared pool and a partitioned
    # load of the same (ctx, slots) are different footprints and never share a
    # correction. The card classes and the split mode last (D88): one planning
    # pass walks several same-count device sets (the 5090 pair, then the 3090
    # pair), and keyed by count alone the first set's answer was memoized for
    # the second.
    return (
        model_id,
        int(ctx),
        int(slots),
        str(kv_k),
        str(kv_v),
        int(n_devices),
        bool(kv_unified),
        class_key,
        split_mode,
    )


def device_class_key(gpu: GpuInfo) -> str:
    """The portable class of one card, ``"<arch>-<GiB>g"`` (D88, B.3).

    ``sm_86-24g`` for a 24 GiB Ampere card, ``sm_120-32g`` for a 32 GiB
    Blackwell one, ``gfx1100-24g`` for an AMD card that names its ISA. Built
    from facts the driver reports -- compute capability (or the AMD ISA) and
    total memory -- never from the product name, so two cards that differ only
    in branding share a class and a 48 GB workstation card is not mistaken for
    a 32 GB one. A probe that already supplies ``class_key`` on the card (the
    card-facts work, B.3) is trusted as is, so both always agree.
    """
    supplied = getattr(gpu, "class_key", None)
    if isinstance(supplied, str) and supplied:
        return supplied
    if gpu.compute_capability is not None:
        arch = f"sm_{gpu.compute_capability[0]}{gpu.compute_capability[1]}"
    elif gpu.gfx_target:
        arch = str(gpu.gfx_target)
    else:
        arch = "unknown"
    return f"{arch}-{round(int(gpu.total_bytes) / GB)}g"


def placement_class_key(gpus: Sequence[GpuInfo]) -> str | None:
    """The classes of a placement's cards, sorted and joined with ``+`` (D88).

    Order-blind on purpose: D42 moves a model between same-class sets and the
    tensor split is recomputed every load, so ``[2, 3]`` and ``[3, 2]`` are one
    configuration. ``None`` for no cards.
    """
    if not gpus:
        return None
    return "+".join(sorted(device_class_key(g) for g in gpus))


def plan_observed_applied(plan: LoadPlan) -> bool:
    """Whether a D51 measurement moved this plan's estimate (its note says so)."""
    return any(str(n).startswith(CORRECTION_NOTE_PREFIX) for n in plan.notes)


#: How many configurations' corrections a planner remembers for
#: :meth:`Planner.observe`. One load spends one correction, and a box plans a
#: few dozen distinct configurations in a long process; the bound exists so a
#: caller hammering the dry-run route with novel shapes cannot grow the map
#: without limit, not because anything near it is expected.
_APPLIED_CORRECTIONS_CAP = 4096


def observed_correction(
    *, formula_bytes: int, observed_bytes: int, weights_bytes: int = 0
) -> ObservedCorrection | None:
    """Trust a measured footprint over the formula, within a band (D51, D76).

    ``corrected = clamp(weights + (observed - weights) * OBS_SAFETY,
    formula * OBS_BAND_MIN, formula * OBS_BAND_MAX)``, and the returned
    ``factor`` is ``corrected / formula``.

    ``weights_bytes`` is the CURRENT formula's weights term -- never a stored
    row's: rows written before D73 carry the host-resident table in their
    ``weights_bytes`` (32.8 GiB on the 177B), which the child never held. The
    margin is spent only on what the measurement says sits above those bytes
    (D76). When the measurement is below the weights (or they are unknown,
    ``0``), the rule is D51's original whole-total one,
    ``observed * OBS_SAFETY``: a child that holds less than the formula's own
    weights has disproved that term, so it cannot be held exact.

    On the reference rig (2026-10-04), the 177B on three cards at 2 slots
    sharing a 122880-token pool: weights 71.3 GiB, measured 79.2 GiB. The
    whole-total rule charged 87.1 GiB against 77.65 GiB usable (86.42 GiB raw
    free) for a load that had just run in 79.2, and its 78.4 GiB of
    margin-inflated weights alone exceeded the cards. This rule charges
    ``71.3 + 7.9 * 1.1`` = 80.0 GiB.

    The formula is a good general estimator and a poor specific one. It is
    built from GGUF geometry that every architecture reports slightly its own
    way, so it is systematically wrong per *model family* while being roughly
    right across the library -- and one global ``compute_overhead_fraction``
    (:func:`calibrated_overhead_fraction`) cannot be two signs at once. The
    live rig on 2026-08-30 had both signs open simultaneously (figures under
    the whole-total rule D51 shipped with):

    * Dark-Scarlett-27B: formula 35742 MB, measured 37258 MB. Corrected to
      40984 MB, a factor of 1.147 -- MORE conservative, which is this model's
      real risk direction, since it was already over its estimate.
    * Gemma-4-E4B: formula 13377 MB, measured 8202 MB. Corrected to 9022 MB, a
      factor of 0.674, releasing ~4.3 GB of phantom. The formula does not model
      per-layer embeddings or the KV sharing this architecture uses, and no
      amount of global calibration was going to teach it: the planner predicted
      13377 again twelve seconds after that observation landed.

    A 5 GB phantom on a 24 GB 3090 is not a rounding error -- it refuses a
    co-residency that fits, or pushes the model onto a mixed-generation split
    this project's own measurements put at half the speed.

    Returns ``None`` when there is nothing to do: a non-positive formula total
    (no band to clamp against), a non-positive measurement, or a correction
    that rounds to no change at all.
    """
    if formula_bytes <= 0 or observed_bytes <= 0:
        return None
    weights = int(weights_bytes or 0)
    # Held exact only when the measurement covers them (D76); otherwise the
    # whole-total rule, which is this same expression with nothing held.
    exact = weights if 0 < weights <= min(int(observed_bytes), int(formula_bytes)) else 0
    trusted = exact + (observed_bytes - exact) * OBS_SAFETY
    low = formula_bytes * OBS_BAND_MIN
    high = formula_bytes * OBS_BAND_MAX
    corrected = min(high, max(low, trusted))
    clamped = corrected != trusted
    factor = corrected / formula_bytes
    if abs(factor - 1.0) < OBS_NOOP_TOLERANCE:
        return None
    margin_pct = round((OBS_SAFETY - 1) * 100)
    note = (
        f"{CORRECTION_NOTE_PREFIX}{factor:.2f} from the last load of this exact "
        f"configuration (observed {round(observed_bytes / MB)} MB against a formula "
        f"estimate of {round(formula_bytes / MB)} MB"
    )
    if exact:
        note += (
            f"; the {margin_pct}% margin covers the {round((observed_bytes - exact) / MB)} MB "
            f"above the {round(exact / MB)} MB of weights, which are exact)"
        )
    elif weights:
        note += (
            f"; it is below the formula's {round(weights / MB)} MB of weights, so the "
            f"{margin_pct}% margin covers all of it)"
        )
    else:
        note += ")"
    if clamped:
        note += (
            f"; clamped to the {OBS_BAND_MIN:.2f}-{OBS_BAND_MAX:.2f} band around the "
            f"formula, so the measurement was only partly trusted"
        )
    return ObservedCorrection(
        factor=factor,
        observed_bytes=int(observed_bytes),
        formula_bytes=int(formula_bytes),
        clamped=clamped,
        note=note,
        weights_bytes=exact,
    )


def corrected_estimate(estimate: VramEstimate, correction: ObservedCorrection) -> VramEstimate:
    """``estimate`` moved to ``correction``'s total (D51), its weights kept exact (D76).

    When the correction held the weights out of its margin
    (``correction.weights_bytes`` equal to this estimate's weights term), the
    weights stay the formula's own bytes and the rest of the correction is
    spread over the OTHER terms in proportion -- KV, compute, CUDA context,
    mmproj, draft. That keeps every number downstream honest: a refusal's
    "the weights alone need X GiB" is the file's real figure rather than a
    margin-inflated one, the slot sizer's weight traffic is the real traffic,
    and ``_reject``'s context walk is not starting from a fixed cost that
    already contains 10% of the weights.

    Otherwise -- the whole-total rule -- every term is scaled uniformly, as
    :func:`scaled_estimate` always did.
    """
    held = int(correction.weights_bytes)
    rest = estimate.total_bytes - estimate.weights_bytes
    if held <= 0 or held != estimate.weights_bytes or rest <= 0:
        return scaled_estimate(estimate, correction.factor)
    target = estimate.total_bytes * correction.factor
    rest_factor = max(0.0, (target - held) / rest)
    return VramEstimate(
        **{
            field_name: (
                int(value)
                if field_name == "weights_bytes"
                else max(0, int(round(value * rest_factor)))
            )
            for field_name, value in estimate.model_dump().items()
        }
    )


def scaled_estimate(estimate: VramEstimate, factor: float) -> VramEstimate:
    """Every term of ``estimate`` multiplied by ``factor``.

    ``VramEstimate.total_bytes`` is a derived sum, not a field, so a correction
    to the total has to be spent across the terms. It is spread uniformly
    rather than dumped into ``compute_bytes`` -- the term that exists to absorb
    unmodelled overhead -- for one blunt reason: the Gemma-4-E4B correction is
    -4.3 GB and ``compute_bytes`` is a fraction of that, so the fudge term
    physically cannot hold it.

    Since D76 this is the whole-total rule's spreading only: a correction that
    held the weights exact goes through :func:`corrected_estimate`, which
    keeps them and scales the rest. Here ``weights_bytes`` and ``kv_bytes``
    are shares of a measured whole rather than the formula's own answers --
    honest, since a measurement below the weights cannot say which term was
    wrong, only that their sum was -- which is why the per-device split in
    :meth:`Planner._try_devices` keeps charging the output layer at its real
    size and takes the corrected total as the body to divide.
    """
    return VramEstimate(
        **{
            field_name: max(0, int(round(value * factor)))
            for field_name, value in estimate.model_dump().items()
        }
    )


@dataclass
class _ObservationMemo:
    """One ``plan_load`` call's worth of observed-footprint lookups.

    The context ladder plans the same model at several contexts, each against
    up to every placement on the box, and each of those asks
    :meth:`Planner._safe_estimate` again -- several dozen calls for one load.
    Without this, each would be a SQLite round trip for an answer that cannot
    have changed inside a single planning pass.

    ``model_id`` is part of the key even though the memo is per-call, so that
    two ``plan_load`` calls racing on one Planner can only ever share a cached
    row, never cross-attribute one model's measurement to another.

    ``failed`` latches the first exception out of the lookup for the rest of
    the call. A database that cannot answer must cost one warning and nothing
    else -- never a refused load, and never the same warning once per rung.
    """

    rows: dict[_CorrectionKey, ObservedCorrection | None] = field(default_factory=dict)
    failed: bool = False
    #: ``{cuda index: class key}`` read once per pass (D88), so keying the
    #: lookup by card class costs one probe read per ``plan_load``.
    classes: dict[int, str] | None = None


#: Written into ``load_observations.note`` when ``actual_bytes`` is our own
#: child's VRAM, attributed per pid. Rows without it summed whole-device
#: ``used_bytes`` and are contaminated by every other process on the card --
#: see docs/LIMITATIONS.md.
#:
#: Superseded by :data:`OBSERVATION_NOTE_PER_PID_DEVICE`: on Windows these rows
#: summed the PDH per-process total once per NVML (gpu, pid) row, so a two-GPU
#: load recorded twice its footprint and a four-GPU load four times (D40). The
#: calibrator no longer reads them; the marker is kept so the rows can still be
#: told apart from the device-total ones that came before.
OBSERVATION_NOTE_PER_PID = "per_pid"

#: The marker calibration reads (D40): ``actual_bytes`` is our child's own
#: VRAM on the plan's devices, measured per device -- PDH per adapter joined to
#: CUDA ordinals on Windows (D39), NVML per process per GPU on Linux -- and
#: never the same total counted once per card.
#:
#: The marker describes the MEASUREMENT and nothing else. Which estimate the
#: row's ``predicted_bytes`` is -- the formula's, or the one D51 sized from an
#: earlier measurement -- is a separate fact: since D63 a row that carries
#: :data:`OBSERVATION_FORMULA_KEY` stores the formula's, and a row without it
#: may hold either. ``db.matching_observation`` keys on this literal, so it is
#: deliberately NOT bumped for that.
OBSERVATION_NOTE_PER_PID_DEVICE = "per_pid_v2"

#: Key inside the ``per_gpu_planned`` JSON column, beside the per-card shares,
#: under which :meth:`Planner.observe` stores the formula estimate the plan
#: started from (D63)::
#:
#:     {"0": 20e9, "1": 22e9, "formula": {"total_bytes": ..., "weights_bytes": ...,
#:      "compute_bytes": ..., "planned_bytes": ..., "overhead_fraction": 0.06,
#:      "corrected": false, "factor": null}}
#:
#: ``total_bytes`` and ``weights_bytes`` are the formula's own terms (for a
#: D51-corrected plan, the ones the correction replaced) and are what the
#: row's ``predicted_bytes`` / ``weights_bytes`` columns hold too;
#: ``planned_bytes`` is what the plan reserved (the corrected total when
#: ``corrected`` is true, else the same number); ``overhead_fraction`` is the
#: ``compute_overhead_fraction`` the formula was computed with. Together they
#: make a row's "need" absolute -- see :func:`suggest_overhead_fraction`. A
#: row without the key is a legacy row:
#: its ``predicted_bytes`` may be a corrected total and it cannot say which,
#: which is exactly why the calibrator reads it only in the direction that
#: cannot be mistaken for the band. Non-numeric keys in this column are
#: metadata; the per-card shares are the numeric ones.
OBSERVATION_FORMULA_KEY = "formula"

#: Metadata key in the same column, ``true`` on a load whose slots shared one
#: KV pool (D72). ``db.matching_observation`` compares it -- a pool of ``ctx``
#: at two slots weighs about what one slot of ``ctx`` does, half a partitioned
#: pair -- and it is absent on every other row. Duplicated there as a literal
#: for the same leaf-module reason as :data:`OBSERVATION_NOTE_PER_PID_DEVICE`.
OBSERVATION_KV_UNIFIED_KEY = "kv_unified"

#: Bounds the auto-calibrated ``compute_overhead_fraction`` may move between.
#: Below the floor the compute term stops covering real graph buffers on small
#: models; above the ceiling it eats enough VRAM to refuse loads that fit. A
#: calibration loop with no clamp is a way to make the planner slowly wrong
#: with no one noticing, so the clamp is the point, not a detail.
OVERHEAD_FRACTION_MIN = 0.03
OVERHEAD_FRACTION_MAX = 0.15

#: Clean observations needed before the factor is touched at all. A handful of
#: loads of one model is not a calibration, it is that model. Lowering needs
#: this many rows that carry the formula (:data:`OBSERVATION_FORMULA_KEY`);
#: raising counts legacy rows too, as it always has.
CALIBRATION_MIN_ROWS = 5

#: When every formula row over-estimated, the fraction comes down to where the
#: tightest of them would still have had this much of its weights spare (D63).
#: Two percent of weights is about the run-to-run wobble of one placement --
#: tensor-split proportions are recomputed from live free VRAM on every load
#: -- so the worst row the window has seen stays covered, not merely met.
CALIBRATION_LOWER_MARGIN = 0.02

#: The most the fraction may come DOWN in one calibration (one per process).
#: Going up covers the worst case at once, as it always has: that is the
#: direction that prevents an OOM. Coming down is the direction that can
#: cause one on a first load the window never saw, so a strange week of
#: small-model loads moves it three points, not to the floor. Calibration
#: never persists (D18), so the configured value is the anchor: a process
#: runs at most this far below ``config.yaml``, and the durable move is the
#: operator's.
CALIBRATION_MAX_STEP_DOWN = 0.03


def clean_observations(
    observations: Sequence[dict[str, object]],
) -> list[dict[str, object]]:
    """Observations whose ``actual_bytes`` is really *our child's* VRAM.

    Everything recorded before the per-pid fix summed whole-device usage, so a
    desktop compositor or a ComfyUI run inflated it -- over 540 historical rows
    the median actual/predicted ratio is 2.97 and p90 is 12.0. The ``per_pid``
    rows that replaced them were right on Linux and wrong on Windows, where the
    per-process total was counted once per card (29 live rows, every multi-GPU
    load at a ratio of its device count; D40). Feeding either to the
    calibrator ratchets the overhead fraction to its ceiling and starts
    refusing loads that fit. The marker is the only thing separating them.

    Clean says the *measurement* is honest. Whether the row's
    ``predicted_bytes`` is the formula's or a D51-corrected total is the other
    question, answered per row by :func:`formula_terms` (D63).
    """
    return [
        row
        for row in observations
        if str(row.get("note") or "") == OBSERVATION_NOTE_PER_PID_DEVICE and row.get("ok", True)
    ]


def formula_terms(row: Mapping[str, object]) -> tuple[int, int, float] | None:
    """``(formula_total_bytes, formula_weights_bytes, overhead_fraction)`` off a
    row, or ``None`` for a legacy row that carries no formula (D63).

    Read from ``per_gpu_planned`` (JSON text as the database returns it, or an
    already-decoded mapping) under :data:`OBSERVATION_FORMULA_KEY`. Anything
    malformed is ``None`` rather than an exception: a row that cannot state
    its formula is a legacy row, and a legacy row is not an error.
    """
    raw = row.get("per_gpu_planned")
    data: object
    if isinstance(raw, (str, bytes)):
        try:
            data = json.loads(raw)
        except ValueError:
            return None
    else:
        data = raw
    if not isinstance(data, Mapping):
        return None
    block = data.get(OBSERVATION_FORMULA_KEY)
    if not isinstance(block, Mapping):
        return None
    total = block.get("total_bytes")
    weights = block.get("weights_bytes")
    fraction = block.get("overhead_fraction")
    if isinstance(total, bool) or not isinstance(total, (int, float)):
        return None
    if isinstance(weights, bool) or not isinstance(weights, (int, float)):
        return None
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
        return None
    if total <= 0 or weights <= 0 or fraction < 0:
        return None
    return int(total), int(weights), float(fraction)


def formula_observations(
    observations: Sequence[dict[str, object]],
) -> list[dict[str, object]]:
    """The clean observations that also state the formula they were planned
    from -- the only rows that can say which way the FORMULA missed (D63)."""
    return [row for row in clean_observations(observations) if formula_terms(row) is not None]


def calibrated_overhead_fraction(
    observations: Sequence[dict[str, object]], *, current: float
) -> float | None:
    """A clamped ``compute_overhead_fraction`` to adopt, or ``None``.

    ``None`` means "leave it alone": too little clean data, or the suggestion
    is what is already configured. The clamp is applied after
    :func:`suggest_overhead_fraction`, so a wild suggestion from a handful of
    strange loads costs at most the difference to the nearest bound -- and a
    move DOWN is additionally limited to :data:`CALIBRATION_MAX_STEP_DOWN`
    below ``current`` (D63). Going up is not stepped: it is the direction
    that prevents an OOM, and it covers the worst case at once as it always
    has.
    """
    clean = clean_observations(observations)
    if len(clean) < CALIBRATION_MIN_ROWS:
        return None
    suggested = suggest_overhead_fraction(clean, current=current)
    clamped = min(OVERHEAD_FRACTION_MAX, max(OVERHEAD_FRACTION_MIN, suggested))
    if clamped < current:
        clamped = max(clamped, current - CALIBRATION_MAX_STEP_DOWN)
    clamped = round(clamped, 4)
    if abs(clamped - current) < 1e-9:
        return None
    return clamped


#: Rows that must agree the fraction is short before it is raised. Three is
#: the bar D18 set; one model's bad day is not a calibration.
_RAISE_MIN_ROWS = 3

#: A row is "short" when its need exceeds ``current`` by more than this. A
#: need is a stored fraction plus a quotient of two byte counts, so a row the
#: formula met exactly can land a few ulps above the fraction it was computed
#: with; that is arithmetic, not a shortfall.
_NEED_EPS = 1e-9


def suggest_overhead_fraction(
    observations: Sequence[dict[str, object]], *, current: float
) -> float:
    """Suggest a tuned ``compute_overhead_fraction`` from load history.

    Worst-case-driven in both directions: the factor exists to prevent OOM, so
    it is set by the row that needed the most, never by the mean. Each row is
    read for the fraction that would have made the formula meet what the
    child really held -- its *need* -- and the two kinds of row are read
    differently (D63):

    * A row carrying the formula (:func:`formula_terms`) has an exact,
      absolute need: ``overhead_fraction + (actual - formula_total) /
      formula_weights``. It counts in both directions, and the same row gives
      the same need on every boot whatever the fraction has since become.
    * A legacy row (no formula) has ``predicted_bytes`` that may be a
      D51-corrected total, so a measurement *below* it can be the band and
      not the formula; such a row is silent. A measurement *above* it is a
      real shortfall whichever total it was, read as ``current + shortfall /
      weights`` -- D18's rule, unchanged.

    **Up**, when at least :data:`_RAISE_MIN_ROWS` rows need more than
    ``current``: the largest need, rounded up to 0.5%, capped at 0.5 (the
    clamp to :data:`OVERHEAD_FRACTION_MAX` is the caller's).

    **Down**, only when every row is covered with room to spare: at least
    :data:`CALIBRATION_MIN_ROWS` formula rows, no legacy shortfall in the
    window, and the largest need plus :data:`CALIBRATION_LOWER_MARGIN` still
    below ``current``: that sum, rounded up to 0.5%. The tightest row in the
    window governs, so a week of tiny models cannot talk the fraction down
    past what the largest recent load still needed.

    Otherwise ``current`` unchanged -- including one or two shortfalls (not
    evidence enough to raise, but the worst case is not negative either).
    """
    legacy_needs: list[float] = []
    formula_needs: list[float] = []
    for row in observations:
        actual = row.get("actual_bytes")
        if not isinstance(actual, (int, float)):
            continue
        terms = formula_terms(row)
        if terms is not None:
            total, weights, fraction = terms
            formula_needs.append(fraction + (float(actual) - total) / weights)
            continue
        predicted = row.get("predicted_bytes")
        weights_bytes = row.get("weights_bytes")
        if not isinstance(predicted, (int, float)) or predicted <= 0:
            continue
        if not isinstance(weights_bytes, (int, float)) or weights_bytes <= 0:
            continue
        shortfall = float(actual) - float(predicted)
        if shortfall <= 0:
            continue
        # Attribute the whole shortfall to the compute term and express it as
        # the extra fraction-of-weights it would have taken to cover it.
        legacy_needs.append(current + shortfall / float(weights_bytes))
    short = legacy_needs + [need for need in formula_needs if need > current + _NEED_EPS]
    if len(short) >= _RAISE_MIN_ROWS:
        return min(0.5, _round_up_half_pct(max(short)))
    if legacy_needs or len(formula_needs) < CALIBRATION_MIN_ROWS:
        return current
    target = max(formula_needs) + CALIBRATION_LOWER_MARGIN
    if target >= current:
        return current
    return _round_up_half_pct(target)


def _round_up_half_pct(fraction: float) -> float:
    """``fraction`` rounded UP to the next 0.5%.

    The float noise is rounded off first: ``0.06 - 0.025 + 0.02`` is a hair
    over ``0.055`` in binary, and a bare ``ceil`` would call that 6%.
    """
    return float(math.ceil(round(fraction * 200, 6)) / 200)


def _combinations(items: Sequence[int], width: int) -> list[tuple[int, ...]]:
    """Ordered combinations, preserving the caller's preference order."""
    return list(itertools.combinations(items, width))
