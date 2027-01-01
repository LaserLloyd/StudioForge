"""Management-plane MCP server.

This is the *control* surface for an agent (OpenClaw, Claude Code, anything that
speaks MCP): list/inspect/load/unload models, read GPU state, read and edit
configuration, download and delete models. It runs **inside** the main
StudioForge process and talks to the very same objects the HTTP management API
(:mod:`studioforge.api.mgmt_routes`) talks to -- ``state.manager``,
``state.registry``, ``state.supervisor``, ``state.engine_manager`` -- so there
is exactly one implementation of "load a model" and the two control surfaces can
never drift apart. Delegating over localhost HTTP instead would add a
round-trip, a second auth hop and a self-deadlock risk during shutdown for no
behavioural gain.

Three deliberate choices, all of them about the fact that the consumer is a
language model rather than a browser:

**No inference tools.** There is no ``chat``, ``complete`` or ``generate`` tool
and there must never be one. Inference belongs on the OpenAI-compatible
endpoints (``/v1/chat/completions``), which stream, support vision and tools,
and are what every client already implements. Exposing generation through MCP
would mean a second, worse inference API that buffers whole responses through a
JSON-RPC envelope.

**Compact by default, detailed on request.** An MCP client pays context tokens
for every byte a tool returns, and a single GGUF ``chat_template`` is routinely
several thousand tokens. So :func:`list_models` returns a small fixed record set
and even ``model_info`` reports the template's presence and size rather than its
text. The same split runs through the HuggingFace pair: ``search_models``
returns one thin row per repo (no sizes -- HF does not publish them at search
time, so a fit block there could only say "unknown" in twenty different ways),
and ``repo_details`` pays for one remote GGUF header read to answer sizes, fit
and the per-placement context matrix for the one repo that was chosen.

**Errors are results, not exceptions.** Every tool catches
:class:`~studioforge.errors.StudioForgeError` and returns
``{"ok": False, "error": {...}}``. An MCP protocol-level error reaches the model
as an opaque failure; a structured result reaches it as something it can read,
reason about and act on -- "insufficient VRAM, here are the numbers and three
suggestions" is actionable, "tool call failed" is not. Unexpected exceptions are
caught too, and reported with their type, because a traceback that only lands in
the server log is invisible to the agent that caused it.

**Destructive tools require ``confirm=True``.** ``delete_model`` (and any future
destructive tool) refuses without it. The refusal is a normal result explaining
what would happen, so the model can decide to re-call with confirmation instead
of guessing why it failed.

.. note::
   The MCP Python SDK renamed ``FastMCP`` to
   :class:`mcp.server.mcpserver.MCPServer` in 2.0. ``FastMCP`` is re-exported
   here as an alias so call sites and type annotations can keep using the
   familiar name.
"""

from __future__ import annotations

import functools
import inspect
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, cast

from fastapi.concurrency import run_in_threadpool
from mcp.server.mcpserver import MCPServer

from studioforge import __version__
from studioforge.api.auth import (
    auth_enforced,
    owner_check,
    redact_config_dict,
    resolve_principal,
)
from studioforge.authkeys import Principal
from studioforge.build import build_id
from studioforge.config import (
    CONFIG_EDIT_LOCK,
    RESTART_REQUIRED_KEYS,
    Config,
    apply_overrides,
    load_config,
    restart_required_for,
    saved_dump,
)
from studioforge.core import model_defaults as curated
from studioforge.core import parallel_bench, throughput
from studioforge.core.broker_runtime import follow_config, leave_enforce_first
from studioforge.core.chat_template import (
    diagnose,
    effective_template,
    override_path,
    save_override,
    validate_template_text,
)
from studioforge.core.harmony import effective_reasoning_format, record_uses_harmony
from studioforge.core.instances import Caller
from studioforge.core.leases import gpu_uuid_map, lease_view
from studioforge.core.model_gate import (
    GateRequirement,
    gate_answer,
    parse_min_params,
    parse_tags,
)
from studioforge.core.monitor import parse_spec as parse_monitor_spec
from studioforge.error_catalog import with_error_extras
from studioforge.errors import BadRequestError, ModelNotFoundError, StudioForgeError
from studioforge.logging import get_logger
from studioforge.mcp_policy import PolicyExtension, annotations_for, current_principal
from studioforge.tlsutil import scheme_for
from studioforge.types import GB, ModelSettings

#: Backwards-compatible alias: the SDK's ``FastMCP`` is now ``MCPServer``.
FastMCP = MCPServer

log = get_logger(__name__)

SERVER_NAME = "studioforge"

INSTRUCTIONS = """\
StudioForge management plane: control a GPU-only llama.cpp serving host.

Use these tools to see what models exist, load/unload them, watch VRAM, find
and download new ones, and change configuration.

QUICK RECIPES -- copy these exact calls; every argument name is literal:
  what models are there?        list_models()
  is the server busy? VRAM?     server_status()
  is the loaded model enough?   check_loaded_model(min_params="20b", vision=true)
  use a model ON DEMAND         just send POST /v1/chat/completions {"model": "<id>"}
                                -- it loads itself; no load call, NO pin needed
  would it load right now?      plan_load(model_id="<id>")  -> plan.fits, plan.devices
  load a model                  load_recommended(model_id="<id>", ctx_size=32768)
  free a model's VRAM           unload_model(model_id="<id>")
  keep a model loaded forever   pin_model(model_id="<id>")
  stop keeping it loaded        pin_model(model_id="<id>", pinned=false)
  best settings for a model     model_defaults(model_id="<id>")
  give a model its own GPU(s)   reserve_gpus(devices=[0], model_id="<id>")
  two copies of one model       reserve_gpus(devices=[2, 3], instances=[{"model": "<id>"}])
                                -> instances[0].model is "<id>:2": send THAT as "model";
                                the copy is yours, loaded, and ends with release_gpus
  release that reservation      release_gpus(lease_id="<lease id>")
  who is holding the cards?     server_status()  -> leases[].kind
  every lease, with its clocks  gpu_leases()
  who has a card until when?    gpu_plan()       -> cards[].now, .bookings; waiting
  who shares this rig's GPUs    gpu_tenants()    -> tenants[].health, .leases
  does it actually work?        test_model(model_id="<id>")
Model ids come from list_models -- copy the `id` field exactly, slashes and
all. The argument is always called model_id, never model or name.

BEFORE YOU CHOOSE OR LOAD ANYTHING, ASK WHETHER WHAT IS ALREADY LOADED WILL DO:
check_loaded_model(min_params="20b", vision=true) takes a size bar in billions
plus any capability tags (vision, audio, tools, thinking, uncensored, or
free-form ones like "coding"). answer "yes" -> send the work straight to
/v1/chat/completions using the `model` id it returns; it is loaded and warm, so
do not load anything. answer "no" -> `reason` names the gap ("nothing is
loaded", "largest loaded model is 4B, below the 20B bar"), and you either
load_recommended something that clears the bar or fall back to another
provider. A bar it cannot prove is a "no": unverifiable never passes. The
gate is for CHOOSING a model. If you already know which model you want (your
configured one), "no" / "nothing is loaded" is not a reason to fall back:
send the request naming it and it loads on demand.

ON DEMAND IS THE DEFAULT, AND PINNING HAS NOTHING TO DO WITH IT. Every model
loads itself when a /v1 request names it (the request waits for the load;
streaming requests get keep-alive comments meanwhile), serves, and unloads after
its idle TTL; the next request loads it again. That is true of an UNPINNED
model -- you never need pin_model for a model to be usable, and an unloaded
model that is not pinned is not broken. Each reload uses the model's SAVED
settings, so make on-demand reliable by saving the shape once, not by pinning:
  - context/KV/slots: load_recommended(model_id, ctx_size=..., persist=true)
  - idle timer and tier (no MCP tool; an operator box change):
    `sfctl models settings <id> --set ttl_s=7200 --set priority=1`
    (or PATCH /api/models/{id}/settings)
  - NO saved device_override. It is a forced placement ("exactly these cards,
    all of them"): while ANY one of those cards is leased (ComfyUI holds one
    most of the day), every on-demand load is refused 507 gpu_leased. Clear it
    with `--set device_override=null`; to steer a model toward cards, save
    allowed_devices instead -- a bound the planner chooses within (one a lease
    can shrink below what the model needs fails the same way; usually save
    neither, the planner already works around leased cards).
Check with plan_load(model_id): plan.fits true means the next request will
load it; a refusal names what is in the way. In the catalog, `settings_pinned`
and `if_unpinned` mean SAVED SETTINGS, not pin_model -- `settings_pinned` lists
them, so a device_override shows up there.

TO KEEP A MODEL LOADED AT ALL TIMES: pin_model(model_id). A pinned model has
no idle timeout, is never evicted to make room for another model, is loaded
when the server starts, and is brought back automatically within ~15 seconds
if it goes down -- so pinning an unloaded model also loads it; you do not need
a separate load call. pin_model(model_id, pinned=false) undoes it. One
exception: unload_model on a pinned model is honoured and it STAYS down until
someone loads or re-pins it -- an explicit unload always wins. Every pinned
model permanently occupies VRAM, so pin only what must always answer
instantly, and check the effect with server_status().

TO GIVE A MODEL CARDS OF ITS OWN (a resource lock): reserve_gpus(devices=[0],
model_id="<id>"). While the lease stands nobody else may load onto those GPUs;
the named model is loaded onto exactly them, sized for as many parallel slots
as its context allows, and in the split mode its own benchmark measured
fastest on those cards. Tensor split is NOT assumed: on this rig it measured
slower than layer split, so only a measurement of that model on those cards
can choose it -- benchmark first if you want it considered. Idle residents on
the cards are unloaded to make room; a model mid-request is never interrupted
(the call refuses; retry when idle); a pinned resident refuses unless
force=true. The lease ends with release_gpus(lease_id), or by itself once
the model has been idle for idle_ttl_s (default 3600 = 60 min).
reserve_gpus(devices=[3]) with no model_id holds a card for something outside
this server (ComfyUI, a training job): nothing is loaded there until it is
released. Benchmarks take their own leases automatically, so a running
benchmark's cards are off-limits. server_status lists every lease.

TO KEEP ONE LOAD OFF A CARD WITHOUT TAKING A LEASE: pass
allowed_devices=[1,2,3] to load_model or load_recommended. It is a bound, not a
placement -- the server still chooses among the cards you named, and still
refuses honestly if the model does not fit on any of them. That is the
difference from devices=[1,2,3], which forces exactly those cards and splits
across all of them. Reach for allowed_devices when what you know is which card
to stay off; reach for devices when you are replaying a placements[] row. Never
both, and never an empty list. It is not saved and it never widens: a card an
operator setting or a lease forbids stays forbidden however you ask.

TWO WAYS TO LOAD, and the first is usually the one you want.

If what you know is the CONTEXT you need, say so and stop:
load_recommended(model_id, ctx_size=262144) picks the GPUs, the KV cache type
and the slot count and loads at EXACTLY that context per conversation. It is the
only load path that never quietly shrinks your window: if the window does not
fit, you get a structured refusal naming, per set of cards, the largest context
that would work and what is in the way -- so ask again with that number. Above
the model's trained window it refuses with the number that would be accepted.

If what you know is the HARDWARE, START WITH list_models. It returns a catalog
sorted newest-download-first. Pass limit=5 when the user means "the model I just
got". Each model's `recommended` block is the load to take by default: the
optimal settings on this rig's best pair of GPUs, computed as if those cards were
free, with `load_args` you pass to load_model verbatim -- it carries `devices`,
so the placement comes with it.

`placements` answers "which hardware should this model use" for every mode of
this box (on this rig: dual_5090, dual_3090, all_gpus, single_5090), each with
its own optimal settings and a ranking of fastest / largest_context / cheapest.
Because those are computed on idle cards, `fits_now` says whether the mode would
load right now and `would_evict` says what stands in the way; in the compact
list the non-recommended modes give settings and devices but no `load_args`, so
call model_options for the one you choose. Call model_options too when you need
a different context size or more concurrency -- it returns the full per-context
table.

Settings are chosen QUALITY FIRST: the best KV cache that reaches the server's
context floor, then the largest context at that quality, then whatever slots
fit. A 4-bit K cache is never chosen automatically, and a doubled window is not
traded for a quantized cache. Every number you need is already there: which GPUs,
how many concurrent conversations fit (max_parallel, parallel_limited_by saying
what caps it) and how many are WORTH RUNNING (recommended_parallel, which is what
load_args asks for -- match your own client concurrency to it), tokens/second for
one stream at an ordinary ~8k of context (est_gen_tps) and with the window nearly
full (est_gen_tps_full_ctx). recommended_parallel_basis is 'measured' only when
benchmark_parallel has swept that model on those cards at that context; otherwise
it is a bandwidth estimate. benchmark_parallel takes minutes, needs an idle
server, and is worth running once per model per set of cards. The model's
attention_kind explains why its context tiers are priced the way they are:
'iswa' and 'hybrid' models keep only a fraction of the window in KV, so their
huge contexts stay cheap. Speeds are estimates unless confidence says otherwise
('measured' = this exact placement was observed, 'calibrated' = corrected by a
learned factor, 'estimated' = nominal hardware numbers, an order of magnitude).

INFERENCE IS NOT HERE. This server exposes no chat/completion/generation tool
by design. To actually run a prompt, use the OpenAI-compatible HTTP API on the
gateway port (POST /v1/chat/completions, /v1/embeddings; GET /v1/models).
Naming an unloaded model in a request just-in-time loads it, so you usually do
not need load_model at all -- reach for it only to pre-warm a model or to load
one with non-default context/quantization settings.

TO GET A NEW MODEL: search_models (compact rows -- repo, popularity, quant
labels; HuggingFace publishes no file sizes at search time, so nothing there
knows what fits) -> repo_details(repo_id) for that repo's real per-quant sizes,
fit verdicts and the exact context each GPU placement reaches ->
download_model(repo_id, quant) -- or file=/group_id= from repo_details when two
quants share a label (that quant is refused as ambiguous_quant). The download
runs in the background (list_downloads shows it); the model appears in
list_models when it lands.

BEFORE load_model, load_recommended, test_model OR benchmark_parallel ON A
SHARED SERVER: check server_status.busy. A load that must evict a model
mid-request is REFUSED (pass force=true only if you can see what you are
interrupting), and test_model and benchmark_parallel refuse outright while
anything is serving, loading or benchmarking -- all of them come back with
retry_after_s, so waiting is usually cheaper than retrying. A fourth refusal
carries its own code: while a tier-1 or tier-2 load is in flight, loads and
inference for worse-tier models come back with code `priority_hold`, with
details.priority_hold naming the model being loaded (and its tier) and
details.retry_after_s the wait -- a wait, not a failure, so honour the number
rather than retrying at once. server_status sees it coming: busy.priority_hold
is that same standing hold (or null) BEFORE you meet it, so read it beside
active_requests / loading / testing.

A 507 IS NOT ALWAYS "TOO BIG". Read error.code before deciding anything:
insufficient_vram means the model genuinely does not fit (read
error.studioforge.suggestions and max_ctx_that_fits; never retry unchanged);
gpu_leased means the cards are LEASED to someone else -- read
error.studioforge.lease: kind "benchmark" is a sweep that owns the cards for
the run, so stand down (no loads, no polling loop -- do the work elsewhere or
later); kind "render" or "agent" is somebody's picture or model, so wait
retry_after_s (a re-ask interval, capped at 300) and ask again;
holder_family says who. server_status().leases[] shows every lease with
state, kind and retry_after_s BEFORE you meet the refusal. reserve_gpus
answers 409 lease_conflict when a standing lease already covers the cards --
never force it -- and 409 lease_vacating when that holder has been asked to
stand down and has not finished yet, which is a wait: honour retry_after_s
and ask again. reserve_gpus takes the same tier vocabulary as a load
(priority 1/2/3); a claim only ever displaces a strictly worse class, and a
lease is never taken away from its holder. A 400 context_exceeded means your
prompt is larger than the loaded slot (error.studioforge.ctx_per_slot):
shorten it, or load_recommended at a larger ctx_size; the server never
truncates, so retrying unchanged cannot succeed. A 400 unsupported_architecture
means the installed llama.cpp build cannot load that model's architecture at
all (error.studioforge.architecture, engine_tag, remedy): no wait, retry or
setting changes it -- use another model and tell the operator. list_models and
model_info mark such models arch_supported: false and recommend no load.

SAY WHO YOU ARE AND WHAT THE WORK IS. Send X-SF-Client: <your agent name> on
every /v1 request (server_status and GET /api/status.clients attribute traffic
by it) and use the same name as your `client` tag on other rig services and as the holder
of any lease you take. Put `priority` in the chat body: 1 a person is waiting
on this turn, 2 a dispatched agent, 3 or omitted background -- omitted is
background and a tier-1/2 load holds it off with 503 priority_hold.

DO NOT READ settings TO LEARN WHETHER THE PROMPT CACHE IS ON: null means
inherit, not off. Read `effective.summary` on a server_status loaded row for
what the child was really launched with, `prompt_cache.hit_ratio` for whether
hits are happening (null until sampled), and timings.cache_n on a response.

Every loaded row carries `priority`, the tier that load was made at (1 the
model a person is chatting with, 2 a dispatched agent, 3 background), which is
what decides who is held off and who wins the cards. It also carries
`speculative`: null means the launch has not resolved drafting yet,
{"type": "none", "reason": ...} means drafting was considered and declined --
and above 4 slots automatic speculation always declines itself, because it
trades spare compute for latency and a saturated batch has none to spare.

A model's GPUs can change while it sits idle: when the box is quiet, the
server relocates an idle model whose placement went stale (still sharing a
card with another model, or spread wider than it needs) onto strictly better
cards at the same settings. That is normal housekeeping (planner.rebalance),
not something you did -- read placements from server_status when they matter.

WHEN VRAM IS MISSING: server_status reports free VRAM per GPU plus who is
holding it. A row whose fits is false but whose if_gpus_idle.fits is true only
needs an unload_model. vram_orphan_count above zero means leaked llama-server
processes are holding VRAM with nothing waiting on them -- the watchdog's
reclaim_orphan_engines tool kills exactly those.

Every tool returns a JSON object. Failures come back as
{"ok": false, "error": {...}} rather than as a protocol error, so read the
error message: it normally tells you exactly what to do next (for example,
which context size would fit in the free VRAM).

Destructive tools (delete_model, cancel_download) require confirm=true and refuse
otherwise.
"""


def _error_result(exc: BaseException) -> dict[str, Any]:
    """Render an exception as a readable, machine-parseable tool result."""
    if isinstance(exc, StudioForgeError):
        payload: dict[str, Any] = {
            "message": exc.message,
            "code": exc.code,
            "type": exc.error_type,
        }
        if exc.param:
            payload["param"] = exc.param
        if exc.details:
            payload["details"] = exc.details
        return with_error_extras({"ok": False, "error": payload})
    return with_error_extras(
        {
            "ok": False,
            "error": {
                "message": str(exc) or exc.__class__.__name__,
                "code": "internal_error",
                "type": exc.__class__.__name__,
            },
        }
    )


def _guard[**P](
    func: Callable[P, Awaitable[dict[str, Any]]],
) -> Callable[P, Awaitable[dict[str, Any]]]:
    """Turn any raised exception into an ``{"ok": False, "error": ...}`` result.

    Applied to every tool. ``functools.wraps`` keeps ``__doc__`` and the
    signature intact, which matters because the SDK derives both the tool
    description and its JSON schema from them.
    """

    @functools.wraps(func)
    async def wrapper(*args: P.args, **kwargs: P.kwargs) -> dict[str, Any]:
        try:
            return with_error_extras(await func(*args, **kwargs))
        except StudioForgeError as exc:
            log.info("mcp tool rejected", tool=func.__name__, error=exc.message)
            return _error_result(exc)
        except Exception as exc:  # noqa: BLE001 - never surface a protocol error
            log.exception("mcp tool failed", tool=func.__name__, error=str(exc))
            return _error_result(exc)

    return wrapper


def _needs_confirmation(what: str, consequence: str) -> dict[str, Any]:
    return {
        "ok": False,
        "confirmed": False,
        "error": {
            "message": (
                f"Refusing to {what} without confirmation. {consequence} "
                f"Re-call this tool with confirm=true if that is what you want."
            ),
            "code": "confirmation_required",
            "type": "invalid_request_error",
            "param": "confirm",
        },
    }


def _is_source_build(variant: Any) -> bool:
    """``source`` (check_update's verdict) or ``source-local`` (an installed build)."""
    return isinstance(variant, str) and variant.startswith("source")


# ---------------------------------------------------------------------------
# Projections (kept small on purpose -- see the module docstring)
# ---------------------------------------------------------------------------


def _compact_model(record: Any, instance: Any, ttl_default: int | None) -> dict[str, Any]:
    """The **lifecycle** half of a :func:`list_models` row: is it running, for how long.

    Everything a row says about *what the model is* -- quantization, size,
    capabilities -- comes from the catalog entry this is merged into. It used to
    be duplicated here under different spellings (``quant`` beside
    ``quantization``, ``size_gib`` beside ``size_gb``, ``vision``/``tools``
    beside ``capabilities``), which cost every caller tokens to read the same
    fact twice and left an agent guessing which spelling was authoritative. The
    catalog's spelling won; these keys are gone.

    Deliberately excludes ``meta`` (and therefore ``chat_template``) and the
    per-model settings block. Use ``model_info`` when the detail is needed.
    """
    return {
        "id": record.id,
        "kind": record.kind,
        "loaded": instance is not None,
        "state": instance.state if instance is not None else "stopped",
        "port": instance.port if instance is not None else None,
        "pinned": record.settings.pinned,
        "ttl_remaining_s": (
            round(instance.ttl_remaining_s)
            if instance is not None and instance.ttl_remaining_s is not None
            else None
        ),
        "effective_ttl_s": ttl_default,
    }


def _compact_gpu(gpu: Any) -> dict[str, Any]:
    return {
        "index": gpu.index,
        "name": gpu.name,
        "total_gib": round(gpu.total_bytes / GB, 2),
        "free_gib": round(gpu.free_bytes / GB, 2),
        "used_gib": round(gpu.used_bytes / GB, 2),
        "utilization_pct": gpu.utilization_pct,
        "temperature_c": gpu.temperature_c,
        "compute_capability": gpu.cc_str,
        # GFD / NVML names beside the legacy ones (WP5b); group by class_key.
        "uuid": gpu.uuid,
        "product": gpu.product,
        "memory_mib": gpu.memory_mib,
        "memory_free_mib": gpu.memory_free_mib,
        "compute_major": gpu.compute_major,
        "compute_minor": gpu.compute_minor,
        "family": gpu.family,
        "pci_bus_id": gpu.pci_bus_id,
        "driver_version": gpu.driver_version,
        "studioforge": gpu.studioforge,
    }


def _compact_instance(instance: Any) -> dict[str, Any]:
    return {
        "model_id": instance.model_id,
        "state": instance.state,
        "port": instance.port,
        "pid": instance.pid,
        "devices": list(instance.plan.devices) if instance.plan is not None else [],
        "ctx_size": instance.plan.ctx_size if instance.plan is not None else None,
        "parallel": instance.plan.parallel if instance.plan is not None else None,
        # Context PER conversation, and how many conversations this load was
        # planned for. `ctx_size` alone is ambiguous at parallel > 1, and a
        # client that runs more streams than max_parallel just queues.
        "ctx_per_slot": (
            (instance.plan.ctx_per_slot or instance.plan.ctx_size)
            if instance.plan is not None
            else None
        ),
        "max_parallel": instance.plan.max_parallel if instance.plan is not None else None,
        "parallel_limited_by": (
            instance.plan.parallel_limited_by if instance.plan is not None else None
        ),
        # WHO asked for this load: "mcp:load_model", "jit:/v1/chat/completions",
        # "gui", "autoload"... On a box several clients share, a model that
        # appeared without a requester is not a diagnosable event (D36).
        "loaded_by": instance.loaded_by,
        # The client label behind that load (D70): the X-SF-Client header the
        # loading request carried, else its peer address, else null.
        "loaded_by_client": getattr(instance, "loaded_by_client", None),
        # The tier this instance was loaded at (D46): 1 active chat, 2
        # dispatched agent, 3 background. Read it beside `loaded_by` to see
        # who would win the cards, and to know which side of a
        # `priority_hold` refusal you are on.
        "priority": instance.priority,
        # What drafting this launch actually resolved to (D38). ``None`` and
        # ``{"type": "none"}`` are different answers -- "not yet decided" vs
        # "considered and declined, and here is `reason`" -- so neither is
        # collapsed into the other.
        "speculative": instance.speculative,
        "ttl_s": instance.ttl_s,
        "ttl_remaining_s": (
            round(instance.ttl_remaining_s) if instance.ttl_remaining_s is not None else None
        ),
        "active_requests": instance.active_requests,
        # The requests behind that count, oldest first (D70, S6): `id`,
        # `started_at` and `client`, so a bench can tell a two-second call
        # from a forty-minute stream, and whose it is. A bounded window that
        # is never longer than the count.
        "in_flight": [
            entry.model_dump(mode="json") for entry in (getattr(instance, "in_flight", None) or [])
        ],
        "total_requests": instance.total_requests,
        "last_tokens_per_second": instance.last_tokens_per_second,
        "last_error": instance.last_error,
        # The llama.cpp build this child is ACTUALLY running (D50), not the
        # per-model pin -- which is null for almost every load and so answers
        # nothing. It is here because engine drift is invisible otherwise: a
        # child keeps the engine it was launched with, so after an activation a
        # resident can serve for hours on the previous build, and an agent
        # chasing a behaviour change deserves to see that in one field.
        "engine_tag": instance.resolved_engine_tag,
        # What the child was REALLY launched with (D54): the compact subset
        # that answers "is the prompt cache on for this model?" plus one
        # quotable `summary` line. A per-model setting of null means
        # "inherit", and an agent that read it as "off" asked for a feature
        # that had been on since D17. `inert` names any saved setting the
        # child cannot see. None until the spawn has built its argv.
        "effective": instance.effective.compact() if instance.effective is not None else None,
    }


def _detailed_meta(meta: Any) -> dict[str, Any] | None:
    """GGUF metadata with the chat template replaced by a size summary.

    The template is the single largest field in a model record -- commonly
    2000-6000 tokens of Jinja -- and an agent listing models never needs its
    text, only whether one exists and whether it looks tool-capable.
    """
    if meta is None:
        return None
    data = cast(dict[str, Any], meta.model_dump(mode="json"))
    template = data.pop("chat_template", None)
    data.pop("extra", None)
    data["chat_template_present"] = bool(template)
    data["chat_template_chars"] = len(template) if template else 0
    data["chat_template_supports_tools"] = meta.supports_tools
    return data


def _engine_holders(state: Any) -> dict[str, Any]:
    """Count the llama-server processes on this box by who owns them (D23).

    Reuses ``mgmt_routes._own_child_pids`` and ``vram_holders`` rather than
    re-deriving ownership, so ``/api/status`` and this tool cannot disagree
    about whose process a given pid is -- the disagreement that made the
    2026-08-18 leak unattributable in the first place.

    Never raises: a status call that fails because psutil was denied a process
    is worse than one that answers ``null`` for two counters.
    """
    try:
        from studioforge.api.mgmt_routes import _own_child_pids
        from studioforge.core.vram_holders import find_engine_processes

        processes = find_engine_processes(state.config.engines_dir, own_pids=_own_child_pids(state))
    except Exception as exc:  # noqa: BLE001 - attribution is never load-bearing
        log.debug("engine holder scan failed", error=str(exc))
        return {"vram_orphan_count": None, "engine_processes": None}
    # Only the three classes ``find_engine_processes`` can produce are seeded --
    # it looks under our engines directory only, so it never reports a foreign
    # holder (``/api/vram/holders`` is the surface for those). An unseeded class
    # would still be counted, so a new one appears rather than being swallowed.
    counts = {"ours": 0, "child_of_live_process": 0, "orphan": 0}
    for process in processes:
        key = process.classification.replace("-", "_")
        counts[key] = counts.get(key, 0) + 1
    return {"vram_orphan_count": counts["orphan"], "engine_processes": counts}


def _search_row(repo: Any, *, trending: bool) -> dict[str, Any]:
    """One HuggingFace search hit, as small as it can honestly be.

    Search results carry **no file sizes** -- HF's model-list endpoint does not
    report them -- so this row deliberately says nothing about size or fit. The
    previous version reused the repo-detail payload, which meant every quant of
    every hit shipped a full fit block whose every field was a variation on "I
    do not know": ~60 KB of an agent's context for three repos, none of it
    actionable. Sizes and fit come from ``repo_details``, one repo at a time.

    ``trending_score`` is included only when the search was *sorted* by it: HF
    omits the field entirely under any other ordering, so emitting it always
    would report ``None`` as though the repo scored nothing.

    ``mtp_likely`` is the one capability hint a search row can afford: the repo
    or a file *name* says MTP. No header is read per row; ``repo_details``
    settles it per quant.
    """
    row: dict[str, Any] = {
        "repo_id": repo.repo_id,
        "publisher": repo.publisher,
        # HF's trailing-30-day count, not an all-time total. Same spelling the
        # HTTP payload uses; the meaning is documented on hf_search.SORT_KEYS.
        "downloads": repo.downloads,
        "likes": repo.likes,
    }
    if trending:
        row["trending_score"] = repo.trending_score
    row.update(
        {
            "updated_days_ago": _round_or_none(repo.updated_days_ago),
            "created_days_ago": _round_or_none(repo.created_days_ago),
            # HF answers False, "auto" or "manual"; both strings mean "accept
            # the terms first", which is all a caller can act on.
            "gated": bool(repo.gated),
            "quants": repo.quant_variants,
            "mmproj": bool(repo.mmproj_files),
            "mtp_likely": bool(repo.mtp_hint),
            "file_count": len(repo.files),
        }
    )
    return row


def _round_or_none(value: float | None) -> float | None:
    return None if value is None else round(float(value), 1)


#: Placement keys an agent does not read. ``key``/``short_label`` exist for the
#: GUI's layout, ``weights_bytes`` restates the quant's own ``total_gb``, and
#: ``kv_cache_type`` restates the pair ``max_ctx`` (f16) / ``max_ctx_q8``.
_PLACEMENT_DROP = ("key", "short_label", "weights_bytes", "kv_cache_type")


def _compact_repo(payload: dict[str, Any]) -> dict[str, Any]:
    """Trim :func:`_repo_payload` down to what a model choosing a quant needs.

    The HTTP payload is written for the GUI, which renders byte counts, group
    ids and short labels. An agent reads gigabytes and verdicts, so bytes become
    ``total_gb`` (in the same GiB-valued unit as the catalog's ``size_gb``, so
    the two are comparable), the fit block keeps only its four decision fields,
    and the context matrix keeps the per-placement tier table without the
    rendering keys. Measured on the 22-quant ``unsloth/Qwen3.8-27B-GGUF``: 44.5
    KB down to 24.3 KB, i.e. ~1.4 KB per quant, with nothing dropped that
    changes a decision.
    """
    quants: list[dict[str, Any]] = []
    for entry in payload.get("quants", []):
        fit = entry.get("fit") or {}
        compact: dict[str, Any] = {
            "quant": entry.get("quant"),
            "total_gb": round(int(entry.get("total_bytes") or 0) / GB, 2),
            "files": entry.get("files", []),
            "mmproj": entry.get("mmproj"),
            # True/False by "header" is the file's own nextn_predict_layers key;
            # True by "name" is a hint the header could not confirm; null is
            # unknown. Kept together so an agent never reads a hint as a fact.
            "mtp": entry.get("mtp"),
            "mtp_source": entry.get("mtp_source"),
            "fit": {
                "verdict": fit.get("verdict"),
                "message": fit.get("message"),
                "suggested_quant": fit.get("suggested_quant"),
                # True == the KV term is a bounded allowance, not this model's
                # real geometry. The word an agent needs before trusting a
                # "just fits".
                "approximate": fit.get("approximate"),
            },
        }
        if entry.get("mtp_layers"):
            compact["mtp_layers"] = entry["mtp_layers"]
        context = _compact_context_fit(entry.get("context_fit"))
        if context:
            compact["context_fit"] = context
        quants.append(compact)
    return {
        "repo_id": payload.get("repo_id"),
        "publisher": payload.get("publisher"),
        "name": payload.get("name"),
        "downloads": payload.get("downloads"),
        "likes": payload.get("likes"),
        "gated": bool(payload.get("gated")),
        "updated_days_ago": _round_or_none(payload.get("updated_days_ago")),
        "created_days_ago": _round_or_none(payload.get("created_days_ago")),
        "quants": quants,
    }


def _compact_context_fit(matrix: Any) -> dict[str, Any]:
    """The per-placement context table, minus the keys only a renderer wants."""
    if not isinstance(matrix, dict) or not matrix:
        return {}
    placements = []
    for placement in matrix.get("placements", []):
        if not isinstance(placement, dict):
            continue
        placements.append({k: v for k, v in placement.items() if k not in _PLACEMENT_DROP})
    compact: dict[str, Any] = {
        "tiers": matrix.get("tiers", []),
        "n_ctx_train": matrix.get("n_ctx_train"),
        "attention_kind": matrix.get("attention_kind"),
        # "remote-gguf-header" / "registry-sibling" / null. Null means the two
        # honesty flags below are the ones to read.
        "source": matrix.get("source"),
        "placements": placements,
    }
    if matrix.get("approximate"):
        compact["approximate"] = True
    if matrix.get("unavailable"):
        compact["unavailable"] = matrix["unavailable"]
    return compact


def _redacted_config(config: Config) -> dict[str, Any]:
    return redact_config_dict(config.to_yaml_dict())


# ---------------------------------------------------------------------------
# Server construction
# ---------------------------------------------------------------------------


def _header(headers: Any, name: str) -> str | None:
    """A header from a mapping, case-insensitively (Starlette's is; a plain dict is not)."""
    getter = getattr(headers, "get", None)
    value = getter(name) if callable(getter) else None
    if value is None:
        wanted = name.lower()
        try:
            for key in headers:
                if str(key).lower() == wanted:
                    value = headers[key]
                    break
        except TypeError:
            return None
    return str(value).strip() if value else None


def _principal_resolver(state: Any) -> Any:
    """``headers -> Principal | None`` for the tool-policy layer.

    The HTTP middleware already authenticated the request; this re-derives *who*
    from the same headers (without spending a key's rate budget) so each tool can
    ask for its own scope. An install that needs no credential (loopback, no
    keys) yields the local principal, exactly as the middleware let it through.
    """

    def resolve(headers: Any) -> Principal | None:
        config = state.config
        accounts = getattr(state, "accounts", None)
        authorization = _header(headers, "authorization")
        provided: str | None = None
        if authorization:
            prefix, _, token = authorization.partition(" ")
            provided = (
                token.strip()
                if prefix.lower() == "bearer" and token.strip()
                else (authorization if " " not in authorization else None)
            )
        provided = provided or _header(headers, "x-api-key")
        header_pin = _header(headers, "x-mcp-pin") or _header(headers, "x-studioforge-pin")
        try:
            found = resolve_principal(
                provided, header_pin, config, accounts, on_mcp=True, count=False
            )
        except StudioForgeError:
            return None
        if found is not None:
            return found
        if not auth_enforced(config, accounts):
            return Principal("local", "", "unauthenticated", "admin")
        return None

    return resolve


def build_management_mcp(state: Any) -> MCPServer:
    """Build the management MCP server over a composed app state.

    ``state`` is either ``app.state`` of a running FastAPI app or the object
    returned by :func:`studioforge.api.app.build_state`; only the attributes
    ``config``, ``registry``, ``supervisor``, ``manager``, ``engine_manager``
    and ``downloader`` are used, which is what makes this testable with
    stand-ins.
    """
    server: MCPServer = MCPServer(
        name=SERVER_NAME,
        title="StudioForge management",
        version=__version__,
        instructions=INSTRUCTIONS,
        extensions=[
            PolicyExtension(
                "gateway", _principal_resolver(state), lambda: getattr(state, "audit", None)
            )
        ],
    )

    # -- models ----------------------------------------------------------

    @_guard
    async def list_models(
        loaded_only: bool = False,
        kind: str | None = None,
        full: bool = False,
        refresh: bool = False,
        limit: int | None = 25,
    ) -> dict[str, Any]:
        """**Start here.** Every model, newest download first, with how to load it.

        This is the catalog: one call tells you what exists, what each model
        is, and -- per model -- a table of loading options with the exact
        arguments to load each one. You should not need any other tool to
        choose a model.

        How to use the result:

        1. Read ``catalog_hint`` once; it explains every column.
        2. Models are ordered by ``downloaded_at``, **newest first**, which is
           usually the order the user thinks in ("the model I just got").
        3. Take the model's ``recommended`` block. It is the default load: the
           optimal settings on this rig's best pair of GPUs, chosen quality
           first (the best KV cache that reaches the context floor, then the
           largest context at that quality, then whatever slots fit).
        4. Pass its ``load_args`` object **verbatim** to ``load_model``. Do not
           modify it, recompute it, or fill in extra fields -- it already names
           the ``devices``.

        ``placements`` is the same answer for every other set of cards this box
        has, so "run it on the 3090s and leave the 5090s free" is a row you
        pick rather than arithmetic you do. Each carries a ``ranking``
        (``fastest`` / ``largest_context`` / ``cheapest``). An ``optimal`` is
        computed as if that mode's cards were **idle**, which is what makes it
        a property of the hardware rather than of this second; ``fits_now``
        tells you whether it would load right now and ``would_evict`` counts
        what is in the way, with ``fits_now_ctx`` giving the largest context
        that does fit on that mode as things stand. Only ``recommended``
        carries ``load_args`` in this compact view -- call ``model_options``
        for the mode you settle on.

        An ``options`` row with ``fits: false`` will not load right now. Check
        its ``if_gpus_idle`` block: if that says ``fits: true``, the VRAM exists
        but something else is holding it, and ``unload_model`` on another model
        makes the row available.

        Two speed columns per row, because generation slows as the context
        window fills: ``est_gen_tps`` is one stream at about 8k tokens of
        context (an ordinary turn) and ``est_gen_tps_full_ctx`` is the same
        stream with the window nearly full. The truth is between them. Each
        model's ``attention_kind`` ("full", "iswa", "hybrid") says why its
        context tiers cost what they do -- iSWA and hybrid models keep only a
        fraction of the window in KV, so their huge contexts stay cheap.

        How much to trust a speed: ``confidence`` is ``measured`` (this exact
        placement and context were observed -- ``measured_gen_tps`` is real),
        ``calibrated`` (corrected by a factor learned from observations; the
        model's ``calibration.basis`` says from what -- ``model+devices``,
        ``model``, or ``peers``, meaning other models of the same density on
        the same hardware) or ``estimated`` (nominal vendor bandwidth and
        FLOPS: an order of magnitude, not a promise).

        Args:
            loaded_only: Only models with a running llama-server child.
            kind: Filter by kind -- "chat", "embedding" or "rerank".
            full: Return every context-size row, and every placement's
                ``load_args``. The default returns the recommended load, one
                compact row per hardware mode, and the single context row that
                fits best right now -- which is what you want unless you are
                comparing context sizes.
            refresh: Rebuild instead of serving the few-second cache. Only
                needed right after loading or unloading something, because
                ``fits`` depends on free VRAM.
            limit: Return only the first N models after the other filters.
                Because the ordering is newest-download-first, ``limit=5`` is
                "the five models the user most recently got", which is usually
                what "my new model" means. The default is 25; pass ``null`` (or
                ``0``) to see the whole library, and read ``truncated`` /
                ``total_matching`` to know whether the default hid anything.

        Returns:
            ``{"ok": true, "catalog_hint": "...", "models": [...],
            "count": N, "truncated": bool, "total_matching": M}``. Every
            ``id`` is usable verbatim as the ``model`` field in OpenAI API
            requests. ``count`` is the number of rows returned, so it reflects
            ``limit`` (default 25, newest first); ``truncated`` says the limit
            hid some, and ``total_matching`` how many matched the filters in
            all -- raise ``limit`` or filter by ``kind`` to see the rest. ``state`` is the child
            process's lifecycle word, kept from before the catalog existed:
            ``"stopped"`` there means simply *not loaded*, not that anything
            failed.
        """
        catalog = await run_in_threadpool(state.manager.catalog, compact=not full, refresh=refresh)
        loaded = {i.model_id: i for i in state.supervisor.list()}
        rows: list[dict[str, Any]] = []
        limit_reached = False
        truncated = False
        total_matching = 0
        for entry in catalog["models"]:
            record = state.registry.get(entry["id"])
            if record is None:
                continue
            if kind is not None and record.kind != kind:
                continue
            instance = loaded.get(record.id)
            if loaded_only and instance is None:
                continue
            total_matching += 1
            if limit_reached:
                truncated = True  # a matching row the limit hid
                continue  # keep counting what the limit hid
            # Catalog fields first, the pre-catalog projection second, so on
            # any key they share the OLD meaning wins. `state` is the one that
            # matters: it was the instance's lifecycle word ("stopped",
            # "ready") long before the catalog wanted it for
            # "loaded"/"not-loaded", and silently changing the vocabulary of an
            # existing key is worse than adding a new one.
            rows.append(
                {
                    **entry,
                    **_compact_model(record, instance, state.manager.ttl_for(record)),
                }
            )
            # Applied after the filters, not before: "the five newest chat
            # models" is the question, and truncating the catalog first would
            # answer "whichever of the five newest models happen to be chat".
            # A limit of 0 (or below) means "no limit", like null: the check
            # runs after the append, so 0 used to hand back exactly one row.
            if limit is not None and limit > 0 and len(rows) >= limit:
                limit_reached = True
        return {
            "ok": True,
            "catalog_hint": catalog["catalog_hint"],
            "generated_at": catalog["generated_at"],
            "gpus": catalog["gpus"],
            "models": rows,
            "count": len(rows),
            # Say when the limit cut the list (the default is 25 rows so a
            # large library cannot become a 100 KB answer by accident); pass
            # a bigger limit, or filter, to see the rest.
            "truncated": truncated,
            "total_matching": total_matching,
        }

    @_guard
    async def model_options(model_id: str, refresh: bool = False) -> dict[str, Any]:
        """Every loading option for ONE model: all context sizes, with speeds.

        Use this after ``list_models`` when the ``recommended`` load is not what
        you want -- you need a 262144-token window and it offers 65536, you
        need six concurrent conversations and it offers two, or you want one of
        the other ``placements`` modes and need its ``load_args``. This view
        returns every placement in full, including the ``load_args`` the
        compact list omits.

        Each row is independent and complete: ``ctx_per_slot`` (context per
        conversation), ``fits`` (right now, on current free VRAM), ``devices``,
        ``kv_cache_type``, ``vram_mb``, ``max_parallel`` with
        ``parallel_limited_by``, estimated and measured tokens/second, and
        ``load_args``.

        Trade-offs the table makes visible, so you can choose deliberately:
        doubling ``ctx_per_slot`` costs ``max_parallel`` (by how much depends
        on the model's ``attention_kind`` -- an "iswa" or "hybrid" model keeps
        only a fraction of the window in KV, so its wide rows stay cheap while
        a "full" model's do not); a ``kv_cache_type`` of q8_0 or q4_0 buys
        context back at some quality cost; and a row spread over more
        ``devices`` is usually slower per token than a single-GPU row.
        ``est_gen_tps`` shows that at ~8k of context, ``est_gen_tps_full_ctx``
        with the window nearly full -- the wider the row, the further those two
        numbers sit apart, and that gap is the real price of the context.

        The row marked ``best_now`` is what would load on the machine exactly as
        it stands; the model-level ``recommended`` is the better answer when you
        can choose the hardware, because it is computed with its cards idle.
        Both are chosen quality first: the best KV cache that reaches the
        server's context floor, then the largest context at that quality. A
        4-bit K cache is never chosen for you -- ask for it explicitly with
        ``kv_cache_type`` if you have decided the trade is worth it.

        Args:
            model_id: Model id or alias, as returned by ``list_models``.
            refresh: Rebuild rather than serve the few-second cache.

        Returns:
            ``{"ok": true, "model": {...with "options": [...]}}``. Pass the
            chosen row's ``load_args`` verbatim to ``load_model``.
        """
        catalog = await run_in_threadpool(
            state.manager.catalog, model=model_id, compact=False, refresh=refresh
        )
        entries = catalog["models"]
        if not entries:
            raise ModelNotFoundError(model_id, known=state.registry.known_ids())
        return {
            "ok": True,
            "catalog_hint": catalog["catalog_hint"],
            "model": entries[0],
        }

    @_guard
    async def model_info(model_id: str) -> dict[str, Any]:
        """Full detail for one model, including what it is *actually* running as.

        Use this before loading a model (to see its trained context length and
        capabilities) or when a loaded model is behaving unexpectedly: the
        ``actual`` block is read live from llama-server's own ``/props``, so it
        shows the real context size and slot count rather than what was
        requested. A mismatch between ``requested`` and ``actual`` is the first
        thing to check when context seems smaller than asked for.

        Args:
            model_id: A model id or alias as returned by ``list_models``.

        Returns:
            Identity, files, capabilities, saved settings, GGUF metadata (the
            chat template is summarised, not included -- it is thousands of
            tokens), plus ``loaded``/``actual``/``slots`` when running.
            ``arch_supported: false`` (with ``arch_note`` and
            ``unsupported_reason``) means this llama.cpp build cannot load the
            model at all; ``last_load_failure`` is its last launch that died.
        """
        record = state.registry.resolve(model_id)
        if record is None:
            raise ModelNotFoundError(model_id, known=state.registry.known_ids())
        instance = state.supervisor.get(record.id)
        payload: dict[str, Any] = {
            "ok": True,
            "id": record.id,
            "name": record.name,
            "kind": record.kind,
            "quant": record.quant,
            "architecture": record.architecture,
            "path": str(record.path),
            "shards": [str(p) for p in record.shards],
            "mmproj_path": str(record.mmproj_path) if record.mmproj_path else None,
            "size_gib": round(record.size_bytes / GB, 2),
            "publisher": record.publisher,
            "repo": record.repo,
            "capabilities": record.capabilities.model_dump(mode="json"),
            "is_virtual": record.is_virtual,
            "base_model_id": record.base_model_id,
            "preset": (
                record.preset.model_dump(mode="json", exclude_none=True)
                if record.preset is not None
                else None
            ),
            "settings": record.settings.model_dump(mode="json"),
            "effective_ttl_s": state.manager.ttl_for(record),
            "meta": _detailed_meta(record.meta),
            "loaded": instance is not None,
        }
        # D66: arch_supported (+ arch_note, engine_supported, unsupported_reason
        # when the build cannot load it) and last_load_failure after a launch died.
        support_of = getattr(state.manager, "load_support_fields", None)
        if support_of is not None:
            try:
                payload.update(support_of(record))
            except Exception:  # noqa: BLE001 - a detail view never fails on a verdict
                payload["arch_supported"] = None
        if instance is not None:
            detail = await state.manager.introspect(record.id)
            payload["instance"] = _compact_instance(instance)
            payload["requested"] = detail.get("requested")
            payload["actual"] = detail.get("actual")
            payload["slots"] = detail.get("slots")
            payload["vram_prediction"] = detail.get("vram_prediction")
        return payload

    @_guard
    async def plan_load(
        model_id: str,
        ctx_size: int | None = None,
        kv_cache_type: str | None = None,
        kv_cache_type_v: str | None = None,
        parallel: int | None = None,
        devices: list[int] | None = None,
        allowed_devices: list[int] | None = None,
        priority: int | None = None,
    ) -> dict[str, Any]:
        """Dry-run a load: what WOULD happen if this model were loaded now.

        Nothing is loaded, unloaded or evicted. The same planner that decides
        a real load answers against the GPUs exactly as they stand, through
        the same one-shot ``devices`` / ``allowed_devices`` copies a real load
        makes (D36, D59) and at the tier the real load would run at. Use it
        before an expensive ``load_model`` to learn where the model would
        land, what it would displace, how much VRAM each card would hold and
        which KV cache type and context the ladder would settle on -- or to
        ask "why not?": a refusal names the shortfall in GiB and the estimate
        term that blew the budget, plus ``suggestions``, ``max_ctx_that_fits``
        and ``max_parallel_that_fits``. Cheap enough to call before every
        load; it never changes the box.

        Args:
            model_id: Model id or alias, as returned by ``list_models``.
            ctx_size: Per-slot context to plan for; omitted = the planner's ladder.
            kv_cache_type: K cache type (``f16``, ``q8_0``, ``q4_0``); omitted = auto.
            kv_cache_type_v: V cache type; omitted = the same rule as K.
            parallel: Slot count; omitted = the estimator's answer.
            devices: Force exactly these CUDA indices, all of them. Mutually
                exclusive with ``allowed_devices``.
            allowed_devices: Let the planner choose among these CUDA indices
                only -- a bound, not a placement (D59).
            priority: Tier to plan at (1 chat, 2 agent, 3 background); omitted
                = the model's remembered tier (D46/D48).

        Returns:
            ``{"ok": true, "plan": {...}}``. ``plan.fits`` says whether the
            load would land. A fit carries ``devices``, ``tensor_split``,
            ``ctx_size``, ``parallel``, ``kv_cache_type``, ``per_gpu_bytes``,
            ``evict_model_ids``, ``estimate_mb`` (MiB) / ``estimate_bytes``
            (bytes) and ``notes`` (including a
            ``mixed_generation`` warning when the split spans a 5090 and a
            3090); a refusal carries ``reason``, ``reason_code``,
            ``shortfall_bytes``, ``largest_term``, ``suggestions``,
            ``max_ctx_that_fits`` and ``max_parallel_that_fits``. Always
            ``dry_run: true``.
        """
        preview = await run_in_threadpool(
            state.manager.plan_preview,
            model_id,
            ctx_size=ctx_size,
            kv_cache_type=kv_cache_type,
            kv_cache_type_v=kv_cache_type_v,
            parallel=parallel,
            devices=devices,
            allowed_devices=allowed_devices,
            priority=priority,
        )
        return {"ok": True, "plan": preview}

    @_guard
    async def check_loaded_model(
        # str | int | float, not just str (post-review fix, D52): the docstring
        # promises `20` works, and the generated JSON schema is what enforces
        # it -- a str-only annotation made pydantic reject the documented bare
        # number BEFORE _guard could turn it into the friendly error shape.
        min_params: str | int | float | None = None,
        vision: bool = False,
        audio: bool = False,
        tools: bool = False,
        thinking: bool = False,
        uncensored: bool = False,
        tags: list[str] | str | None = None,
    ) -> dict[str, Any]:
        """**Ask this BEFORE you load anything.** Is the already-loaded model good enough?

        The operator usually has a model loaded already, and most loaded models
        can do most jobs. This tool answers "is what is resident right now at
        least this big / able to do this?" in one call, and -- when the answer
        is yes -- hands back the **model id to put in your request**. That saves
        you a 40-second load, or a call out to a cloud provider, that you did
        not need to make.

        The three calls you will make::

            check_loaded_model(min_params="20b")
            check_loaded_model(min_params="7b", vision=true)
            check_loaded_model(tags=["coding"])

        THE RECIPE. Call it, then read ``answer``:

        1. ``answer == "yes"`` -- take the ``model`` field and send your work to
           the local OpenAI-compatible API: ``POST /v1/chat/completions`` with
           ``{"model": "<model>", "messages": [...]}``. Call ``connection_info``
           once for the base URL (``openai_base_urls``). Do NOT call
           ``load_model`` -- it is already loaded and warm.
        2. ``answer == "no"`` -- read ``reason``, which names the gap in one
           sentence ("nothing is loaded", "largest loaded model is 4B, below the
           20B bar", "no loaded model reports audio"). Then either
           ``load_recommended(model_id="<a bigger/right model>", ctx_size=...)``
           -- use ``list_models`` to pick one -- or fall back to your other
           provider. ``hint`` says the same thing in one line. "No" is about
           what is loaded NOW: a model you already intend to use loads on
           demand when a request names it, so do not fall back over that.

        A bare number in ``min_params`` means **billions**: ``"20"``, ``20`` and
        ``"20b"`` are all a 20-billion-parameter bar, and ``"500m"`` is 0.5B.

        A tag the server cannot **verify** fails the bar, exactly like a "no":
        the gate only ever answers yes to what it can prove, so it never sends
        vision work to a text-only model.

        Args:
            min_params: The size bar in billions -- ``"20b"``, ``"7b"``,
                ``"500m"``, or just ``"20"``. Omit for no size bar. A model
                whose size cannot be determined at all fails any bar.
            vision: Require image input (the model can read pictures).
            audio: Require audio input. Only a *running* child can prove this,
                so a model that does not report its modalities is "unknown"
                and fails.
            tools: Require tool/function calling.
            thinking: Require a reasoning/thinking mode.
            uncensored: Require an uncensored/abliterated model.
            tags: Anything else, as a list (``["coding", "roleplay"]``) or a
                comma-separated string (``"coding,roleplay"``) -- both work.
                Free-form: ``"vietnamese"``, ``"medical"`` and words nobody
                anticipated are matched against the model's name tokens and its
                GGUF ``general.tags``, so an unlisted tag gets a truthful
                "yes" or "unknown" rather than an error. Whole tokens only.

        Returns:
            ``{"ok", "answer": "yes"|"no", "model", "params_b",
            "active_params_b", "params_source", "modalities", "capabilities",
            "checked", "instances", "reason", "hint"}``. ``model`` is the id to
            use and is ``null`` on a no, along with every other field that
            describes a winner. ``params_source`` says how the size was known:
            ``metadata`` (exact), ``name`` (read off the model id), ``estimated``
            (from file bytes -- a few percent out) or ``unknown``.
            ``active_params_b`` is set only for a mixture-of-experts model, whose
            routed count is far below its total; the size bar is checked against
            the **total**. ``instances`` shows the working for every loaded
            model, each with ``meets`` and a ``why_not`` list, so a "no" can be
            diagnosed without a second call.
        """
        try:
            min_params_b = parse_min_params(min_params)
        except ValueError as exc:
            raise BadRequestError(str(exc), param="min_params") from exc

        # The five booleans are sugar for `tags` -- they all land in the same
        # requirement set. Kept spelled out (rather than derived from
        # model_gate.SUGAR_TAGS) so the MCP schema an agent reads names them,
        # and mirroring GET /api/model-gate exactly: one contract, two surfaces.
        sugar = {
            "vision": vision,
            "audio": audio,
            "tools": tools,
            "thinking": thinking,
            "uncensored": uncensored,
        }
        # sfctl-style callers send "coding,roleplay" where an MCP client sends
        # ["coding", "roleplay"]. Joining first means the comma splitting in
        # parse_tags handles both, including a list whose element is itself a
        # comma string -- an interpolation mistake that should not be an error.
        raw_tags = tags if isinstance(tags, str) else ",".join(str(t) for t in (tags or ()))
        try:
            requested = parse_tags(raw_tags, extra=[name for name, on in sugar.items() if on])
        except ValueError as exc:
            raise BadRequestError(str(exc), param="tags") from exc

        # Returned verbatim: gate_answer's dict is already the compact,
        # agent-readable shape, and re-projecting it here would be a second
        # place for the response contract to drift from the REST route's.
        return await gate_answer(
            GateRequirement(min_params_b=min_params_b, tags=requested),
            registry=state.registry,
            supervisor=state.supervisor,
            introspect=state.manager.introspect,
        )

    @_guard
    async def load_model(
        model_id: str,
        ctx_size: int | None = None,
        kv_cache_type: str | None = None,
        kv_cache_type_v: str | None = None,
        parallel: int | None = None,
        devices: list[int] | None = None,
        allowed_devices: list[int] | None = None,
        force: bool = False,
        priority: int | None = None,
        lease_id: str | None = None,
        monitor: bool | list[str] | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Load a model into VRAM now, returning once it is serving.

        **Pass a catalog ``load_args`` object straight in.** Every key in it
        is an argument of this tool, nothing needs adding, and that is the
        intended way to call it::

            model = list_models()["models"][0]
            load_model(**model["recommended"]["load_args"])      # names the devices
            load_model(**model["options"][3]["load_args"])       # a context tier; the
                                                                 # planner picks the cards

        The ``recommended`` block and every ``placements[]`` recipe carry
        ``devices``; the per-context ``options`` rows deliberately do not --
        their placement is the planner's choice at load time, which the row's
        ``devices`` column previews.

        You often do not need this tool at all: naming an unloaded model in an
        OpenAI API request loads it automatically with planner defaults. Reach
        for it to pre-warm a model, or -- the usual reason -- to load one at a
        specific context size and slot count from the catalog.

        This is GPU-only. If the model cannot fit entirely in VRAM the call
        fails with the required-vs-available byte counts, the largest context
        that *would* fit, and concrete suggestions -- there is no CPU fallback,
        so read those numbers and retry with a smaller ctx_size or a smaller
        kv_cache_type instead of retrying the same call. Better: call
        ``model_options`` and pick a row whose ``fits`` is true.

        Loading may evict other idle models to make room (this is normal and is
        reported in the plan's ``evict_model_ids``).

        Placement is normally the planner's decision against live free VRAM,
        and the catalog's ``devices`` column tells you what it will choose. To
        pick the hardware yourself, pass ``devices`` -- which is what a
        ``placements[]`` row's ``load_args`` does. To keep the load OFF a card
        without picking one yourself, pass ``allowed_devices``: the planner
        still chooses, inside the set you name. Never pass both.

        Args:
            model_id: Model id or alias.
            ctx_size: Context tokens per parallel slot. None uses the saved
                per-model setting, else the global default.
            kv_cache_type: KV cache quantization for the K cache -- "f16",
                "q8_0" or "q4_0" (those three only). Each step down roughly
                halves KV cache VRAM at a quality cost that is real and
                family-dependent, and the K cache is the sensitive one: a q4_0
                K cache is never chosen automatically. None lets the planner
                pick the best-quality cache that reaches the requested context.
            kv_cache_type_v: The V cache, when it should differ from K. Omit it
                and V follows K. The one combination worth asking for is
                "q8_0" K with "q4_0" V: the V cache tolerates 4 bits where the
                K cache does not.
            parallel: Number of concurrent slots, i.e. how many conversations
                this load can serve at once. The engine is launched with
                ctx_size * parallel total context, so each slot really gets
                ctx_size. Match your own client concurrency to this number. A
                catalog row's ``parallel`` is the **most** that placement
                sustains, not a requirement -- asking for fewer is always fine
                and simply leaves VRAM free for something else.
            devices: CUDA indices to place this load on, for this load only --
                it does not change the model's saved settings, so the next load
                without it goes back to the planner's choice. Take it from a
                ``placements[]`` row's ``load_args``; naming an index this box
                does not have is rejected immediately. This is a FORCED
                placement: exactly these cards, all of them, and more than one
                becomes a split.
            allowed_devices: CUDA indices the planner may CHOOSE AMONG for this
                load only. Use this, not ``devices``, when what you know is
                which card to stay off -- one another program is rendering on,
                say. The planner still ranks the cards, sizes the context and
                picks the split; you have only bounded where it may look, so
                you keep every placement decision this server makes better than
                you can. Not persisted, so the next load without it is
                unbounded again. It only narrows: a card the model's own
                settings, an operator exclusion or a GPU lease forbids stays
                forbidden, and asking for one does not unlock it. Passing both
                this and ``devices`` is an error -- the second would decide
                nothing. An empty list is an error too, not "no restriction":
                if you computed "every card except X" and got nothing, the
                answer is "nowhere", and this server will not read it as
                "anywhere". If nothing in the set fits, the refusal says so
                with the numbers and names the lease when a lease is why.
            force: Reload even if the model is already running (use after
                changing its settings).
            priority: The load's tier: 1 for the model a person is actively
                chatting with, 2 for a model dispatched to work on a task, 3
                (or omitted) for background work. A tier-1/2 load takes the
                fastest placement -- idle worse-tier models are displaced from
                the cards it picks and the recently active ones reloaded
                afterwards where they fit -- jumps the load queue, and holds
                new worse-tier traffic off (503 + Retry-After) while it loads.
                The tier is remembered per model, so later loads of the same
                model keep it. A tier-3 load never displaces tier 1 or 2.
            lease_id: Bind this load to a GPU lease you took (``reserve_gpus``'s
                ``lease.id``): the model joins the lease, loads onto its cards
                (``devices`` may name a subset of them), no other model can
                evict it, and ``release_gpus`` unloads it. Only the lease's
                holder may bind to it.
            monitor: Opt this run into the live monitor (off unless given):
                ``true`` checks it every few minutes and reports (live
                tokens/s over all streams, VRAM per card vs the plan, spare
                room for more slots); a list such as ``["drop_slots"]`` also
                lets it fix an over-burdened run on its own (``restart``,
                ``drop_slots``, ``drop_context``, ``add_devices`` -- each
                reloads the model);
                an object takes ``interval_s``, ``fixes``, ``min_gen_tps``,
                ``min_slots``, ``min_ctx_per_slot``. Read it with
                ``monitor_status``.

        Returns:
            The running instance: port, pid, devices, planned VRAM breakdown,
            the plan's ``max_parallel``, the tier it loaded at (``priority``)
            and its resolved ``speculative`` block (``null`` = not decided yet,
            ``{"type": "none", "reason": ...}`` = considered and declined).
        """
        _check_lease_owner(lease_id)
        instance = await state.manager.load(
            model_id,
            ctx_size=ctx_size,
            kv_cache_type=kv_cache_type,
            kv_cache_type_v=kv_cache_type_v,
            parallel=parallel,
            devices=devices,
            allowed_devices=allowed_devices,
            force=force,
            source=f"mcp:/api/leases/{lease_id}" if lease_id else "mcp:load_model",
            priority=priority,
            lease_id=lease_id,
            caller=_mcp_caller(lease_id),
            monitor=monitor,
        )
        watched = state.manager.monitor.get(instance.model_id)
        return {
            "ok": True,
            **_compact_instance(instance),
            "plan": instance.plan.model_dump(mode="json") if instance.plan else None,
            **({"monitor": watched.summary()} if watched is not None else {}),
        }

    @_guard
    async def monitor_status(
        model_id: str | None = None, check_now: bool = False
    ) -> dict[str, Any]:
        """What the live monitor knows about monitored runs (D95).

        Without ``model_id``: every monitored run in short form (speed, issues,
        verdict) plus the last finished ones. With it: that run in full -- the
        last report (planned vs actual VRAM per card and the verdict on the
        planner for this architecture, ``could_add_slots`` /
        ``could_raise_ctx_per_slot_to``, ``throughput.aggregate_tps`` over all
        streams and ``per_stream_tps``), its issues, fixes and history.
        ``check_now`` runs a check first (reports only; it never applies a fix).

        Args:
            model_id: A monitored model, or None for the overview.
            check_now: Run one check now and include it as ``check``.
        """
        runner = state.manager.monitor
        if model_id is None:
            return {
                "ok": True,
                "enabled": bool(state.config.monitor.enabled),
                "monitors": [s.summary() for s in runner.states.values()],
                "finished": list(runner.finished),
            }
        watched = runner.get(model_id)
        if watched is None:
            return {
                "ok": False,
                "error": f"'{model_id}' is not being monitored",
                "hint": "load it with monitor=true (or a list of fixes), or call set_monitor",
            }
        out: dict[str, Any] = {"ok": True}
        if check_now:
            out["check"] = await runner.check(model_id, allow_fix=False)
        out.update(watched.view())
        return out

    @_guard
    async def set_monitor(
        model_id: str,
        enabled: bool = True,
        fixes: list[str] | None = None,
        interval_s: int | None = None,
        min_gen_tps: float | None = None,
        min_slots: int | None = None,
        min_ctx_per_slot: int | None = None,
    ) -> dict[str, Any]:
        """Turn the live monitor on or off for a loaded model, or change its fixes (D95).

        Args:
            model_id: The loaded model.
            enabled: False stops monitoring it.
            fixes: What it may do on its own when the run is over-burdened (a
                card out of memory headroom at once; generation collapsed for
                a few checks in a row): ``restart`` (same shape, for slow
                generation with memory to spare, once per run),
                ``drop_slots``, ``drop_context``, ``add_devices``. Each
                reloads the model and cuts its in-flight requests. Empty (the
                default) means report only.
            interval_s: Seconds between checks (default ``monitor.interval_s``).
            min_gen_tps: Per-stream tok/s floor below which generation is slow.
            min_slots: The fewest slots ``drop_slots`` may leave.
            min_ctx_per_slot: The least context per slot ``drop_context`` may leave.
        """
        manager = state.manager
        lease = manager.leases.for_model(model_id)
        if lease is not None:
            _check_lease_owner(lease.id)
        if not enabled:
            return {
                "ok": True,
                "model_id": model_id,
                "was_enabled": manager.monitor.disable(model_id),
            }
        if not state.config.monitor.enabled:
            return {
                "ok": False,
                "error": "the live monitor is switched off (monitor.enabled: false)",
            }
        if manager.supervisor.get(model_id) is None:
            return {"ok": False, "error": f"'{model_id}' is not loaded"}
        spec = parse_monitor_spec(
            {
                "fixes": list(fixes or []),
                "interval_s": interval_s,
                "min_gen_tps": min_gen_tps,
                "min_slots": min_slots,
                "min_ctx_per_slot": min_ctx_per_slot,
            }
        )
        assert spec is not None
        return {"ok": True, **manager.monitor.enable(model_id, spec).view()}

    @_guard
    async def load_recommended(
        model_id: str,
        ctx_size: int,
        prefer_mode: str | None = None,
        kv_min: str | None = None,
        priority: int | None = None,
        max_slots: int | None = None,
        allowed_devices: list[int] | None = None,
        persist: bool = False,
        min_slots: int | None = None,
        kv_unified: bool | None = None,
        lease_id: str | None = None,
    ) -> dict[str, Any]:
        """**The easy way to load.** Say the model and the context you need.

        Say the model and the context you need -- 65536, 131072, 262144, 524288,
        or any number up to the model's trained window -- and the server picks
        the GPUs, the KV cache type and the slot count under the quality-first
        policy and loads at **exactly** that context. Or it tells you why it
        cannot.

        Use this instead of ``load_model`` whenever what you know is "I need a
        200k window for this transcript" rather than "I want these two cards".
        Use ``list_models`` -> a ``placements[]`` row -> ``load_model`` when you
        want to choose the hardware yourself.

        **This is the one load path that never quietly shrinks your window.**
        Everywhere else a context that does not fit steps down to one that does,
        because a roomier window is a nicety. Here the window is the request, so
        a refusal is a structured error listing, per set of cards, the largest
        context that *would* work and what is in the way -- a model that is
        serving (with ``retry_after_s``, so waiting is the right move), memory
        held by something that is not us, or the model's own trained window. Ask
        again with the number it names and it will load.

        It never interrupts anyone: only idle models are evicted to make room,
        never one that is mid-request.

        Args:
            model_id: Model id or alias.
            ctx_size: Tokens **per concurrent conversation**, exactly. Above the
                model's ``n_ctx_train`` this is refused with the number that
                would be accepted, because serving past the trained window needs
                RoPE scaling and degrades quality.
            prefer_mode: A hardware-mode key from a ``placements[]`` row
                (``dual_5090``, ``dual_3090``, ``all_gpus``, ``single_5090`` on
                this rig) to try that placement instead of the default order.
                A model whose saved settings pin its cards
                (``device_override``) is loaded on exactly those and nowhere
                else, as every other load of it is; naming another mode for it
                is an error that says so. Its saved ``allowed_devices`` bounds
                every mode the same way.
            kv_min: The lowest KV cache quality this load may accept -- "f16",
                "q8_0" or "q4_0", those three only. It is a floor on the
                quality-first ladder, not a choice: pass "f16" to mean "do not
                quantize the cache to reach this window at all", and a window
                that would need a worse cache is refused with the same
                structured error instead of being reached quietly at lower
                quality. Omitted, the whole ladder is available (a q4_0 K cache
                is still never chosen automatically).
            priority: The load's tier: 1 for the model a person is actively
                chatting with, 2 for a dispatched agent, 3 (or omitted) for
                background work. A tier-1/2 load takes the best placement even
                when idle worse-tier models must be displaced for it; the
                recently active ones are reloaded afterwards where they fit.
            max_slots: Ceiling on the number of concurrent slots this load may
                choose, >= 1. The server's own answer is what the placement
                *could* sustain; if you know how many conversations will really
                run -- three bots, one window each -- cap it here and the KV
                cache for the slots you will not use is never priced into the
                fit, which often buys a larger window instead. Omitted, the
                recommendation stands.
            allowed_devices: CUDA indices this call may use, for this call
                only. A bound on the search, not a placement: the server still
                walks the placements over the cards you named, still picks the
                KV cache type and the slot count, and still refuses with the
                same structured error if the window does not fit on any of
                them. Use it when what you know is which card to stay off --
                one another program is rendering on, say -- rather than which
                to use. ``prefer_mode`` then names one of the modes over those
                cards. It only narrows: a card the model's own settings, an
                operator exclusion or a GPU lease forbids stays forbidden. It
                is never saved, ``persist=true`` included.
            persist: Write the profile this call resolves -- context per slot,
                both KV cache types, the slot count and the tier -- into the
                model's saved settings, so a later plain load (including the
                automatic one an inference request triggers) reproduces it
                without you asking again. The trade: it freezes the KV ladder
                and the slot estimator for this model, which then stop adapting
                to what else is resident or to a changed machine; the settings
                fields have to be nulled to hand the decision back, and no MCP
                tool writes per-model settings, so that undo happens elsewhere:
                ``PATCH /api/models/{id}/settings`` on the management REST port
                with ``{"ctx_size": null, "kv_cache_type": null,
                "kv_cache_type_v": null, "parallel": null, "priority": null}``
                (a merge-patch: an explicit null clears exactly that field and
                nothing else), the same fields set back to "Auto" in the
                GUI's model settings dialog, or ``sfctl models settings
                <model> --set ctx_size=null`` and friends from a shell -- a
                literal null clears the field whatever it holds. Devices are
                deliberately not persisted -- a placement is a one-shot load
                argument. Refused for a preset-only virtual model (the write
                would land on the base model and every persona sharing it, so
                call it on the base id) and while that model is being
                benchmarked. Both are checked before the walk begins, so the
                refusal is an ordinary error result naming the reason and
                nothing was loaded. After a successful load the write is
                best-effort instead: anything that refuses it then -- a
                benchmark that started *during* the load, or the settings
                validation rejecting the resolved row (a resident whose slot
                count predates a max_parallel_cap lowered under it) -- leaves
                the load standing and skips only the write, so a success here
                means the model is loaded but does not by itself prove the
                profile was saved.
            min_slots: The fewest concurrent slots this load may have, >= 1
                and not above ``max_slots``. The server still picks the count,
                but never below this, and it judges the fit AT this count: if
                the window only fits with fewer slots, the answer is the same
                structured refusal, naming the largest context that would fit
                with this many slots and the most slots that fit at this
                context -- never a load with fewer slots than you asked for.
            kv_unified: ``true`` makes ``ctx_size`` ONE memory pool that every
                slot shares: each conversation may use the whole window, all of
                them together may not exceed it, and the pool costs about what
                ONE slot of that window costs (plus a little per extra slot).
                Right for "one main conversation plus quick side requests" --
                two slots so the side requests never push the conversation's
                cached prompt out, for the price of one. Wrong for several
                long conversations at once, which would run out of room
                mid-reply. Omitted or ``false``: ``ctx_size`` per slot, each
                slot's own. Cannot be combined with ``persist``.
            lease_id: Bind this load to a GPU lease you took
                (``reserve_gpus``'s ``lease.id``): the model joins the lease
                and the walk uses the lease's cards alone. Without it, a lease
                that already names this model does the same -- your load lands
                on the cards you reserved, not elsewhere.

        Returns:
            The running instance: port, pid, devices, the KV cache type chosen,
            the slot count, the tier it loaded at (``priority``), its resolved
            ``speculative`` block, and the planned VRAM breakdown.
        """
        _check_lease_owner(lease_id)
        instance = await state.manager.load_recommended(
            model_id,
            int(ctx_size),
            prefer_modes=[prefer_mode] if prefer_mode else None,
            kv_min=kv_min,
            max_slots=max_slots,
            allowed_devices=allowed_devices,
            persist=persist,
            source=f"mcp:/api/leases/{lease_id}" if lease_id else "mcp:load_recommended",
            priority=priority,
            min_slots=min_slots,
            kv_unified=kv_unified,
            lease_id=lease_id,
            caller=_mcp_caller(lease_id),
        )
        return {
            "ok": True,
            **_compact_instance(instance),
            "plan": instance.plan.model_dump(mode="json") if instance.plan else None,
        }

    @_guard
    async def unload_model(model_id: str) -> dict[str, Any]:
        """Unload a model, freeing its VRAM immediately.

        Graceful: the llama-server child is asked to stop and its process tree
        is confirmed gone, so the VRAM really is released. In-flight requests to
        that model will fail, so prefer letting the idle TTL unload it unless you
        specifically need the VRAM now (for example to load something bigger).

        Args:
            model_id: Model id or alias.

        Unloading a *pinned* model is honoured and sticks: the reconciler
        leaves it down until it is loaded again or re-pinned. The pin setting
        itself is not changed -- use ``pin_model`` with ``pinned=false`` to
        remove it.

        A model held by a standing GPU lease (D43) is unloaded without
        complaint here: this tool is behind the PIN, so its caller is the
        operator. The open HTTP route refuses the same unload (D55).

        Returns:
            ``{"ok": true, "unloaded": true}``, or ``unloaded: false`` when the
            model was not running (which is not an error).
        """
        # ``force``: reaching an MCP tool at all means the caller cleared the
        # D32/PIN gate (every streamable-HTTP call is a POST, and check_request
        # holds those to loopback-or-PIN with no key set), so this caller is an
        # admin by the same test the unload route applies. Without it the D55
        # lease guard would refuse the operator's own `sfctl unload` of a
        # benchmark's model, which is exactly the person entitled to do it.
        # ``source``: the manager logs every explicit unload with its entry
        # point and what the model was serving (D70); an MCP call has no peer
        # address or X-SF-Client header to add, the PIN gate is its identity.
        unloaded = await state.manager.unload(model_id, force=True, source="mcp")
        return {"ok": True, "model_id": model_id, "unloaded": unloaded}

    @_guard
    async def pin_model(model_id: str, pinned: bool = True) -> dict[str, Any]:
        """Pin a model so it stays loaded at all times, or unpin it.

        NOT needed for on-demand use: every model, pinned or not, loads itself
        when a ``/v1`` request names it and unloads after its idle TTL. Pin
        only what must never pay a cold load.

        The two calls you will make::

            pin_model(model_id="vendor/Some-Model-GGUF/Some-Model-Q4_K_M")  # keep loaded
            pin_model(model_id="vendor/Some-Model-GGUF/Some-Model-Q4_K_M", pinned=False)

        A pinned model has no idle TTL, is never chosen as an eviction victim,
        is loaded at server startup, and is brought back automatically (within
        one sweep, ~15s) if it is not resident -- so pinning an *unloaded*
        model also loads it shortly, no separate ``load_model`` call needed.
        Do NOT call ``unload_model`` and then pin to "restart" it: an explicit
        unload is honoured and holds the model down until it is loaded or
        pinned again. Several models can be pinned at once; the only limit is
        VRAM, and every pin permanently shrinks what the planner can offer
        other loads, so pin only what must always answer instantly. In every
        other tool's output, ``effective_ttl_s: 0`` / ``ttl_remaining_s: null``
        on a model means "pinned".

        Args:
            model_id: The ``id`` field exactly as ``list_models`` returns it,
                slashes and all (an alias also works).
            pinned: ``false`` to remove the pin (the model becomes an ordinary
                resident with the default idle TTL again). Omit it to pin.

        Returns:
            ``{"ok": true, "model_id", "pinned", "effective_ttl_s", "loaded"}``
            -- ``effective_ttl_s`` is 0 while pinned, and ``loaded`` says
            whether it is resident right now (the reconciler handles it if not:
            no error, no follow-up call needed, just wait ~15s).
        """
        record, effective_ttl = state.manager.set_pinned(model_id, pinned)
        serving = state.manager.serving_record(record)
        instance = state.supervisor.get(serving.id)
        return {
            "ok": True,
            "model_id": record.id,
            "pinned": record.settings.pinned,
            "effective_ttl_s": effective_ttl,
            "loaded": instance is not None and instance.state == "ready",
        }

    # -- chat templates (D82) ---------------------------------------------

    def _template_report(record: Any, *, include_text: bool, max_chars: int) -> dict[str, Any]:
        template = effective_template(record)
        harmony = record_uses_harmony(record)
        reasoning, reasoning_source = effective_reasoning_format(
            record.settings.reasoning_format,
            state.config.models.default_reasoning_format,
            harmony=harmony,
        )
        instance = state.supervisor.get(state.manager.serving_record(record).id)
        report: dict[str, Any] = {
            "ok": True,
            "model_id": record.id,
            "source": template.source,
            "override_file": str(template.path) if template.path else None,
            "length": len(template.text) if template.text else 0,
            "sha256": template.sha256,
            "harmony": harmony,
            "reasoning_format": {
                "setting": record.settings.reasoning_format,
                "effective": reasoning,
                "why": reasoning_source,
            },
            "diagnostics": diagnose(record, state.config.models.default_reasoning_format),
            "loaded": instance is not None,
        }
        if include_text:
            text = template.text or ""
            report["template"] = text[: max(0, max_chars)]
            report["truncated"] = len(text) > max(0, max_chars)
        return report

    @_guard
    async def get_model_template(
        model_id: str, include_text: bool = True, max_chars: int = 20000
    ) -> dict[str, Any]:
        """Show the chat template a model loads with, and what is known to be wrong with it.

        Use this when a model answers ``HTTP 500`` from the engine on chat or
        tool requests (for example "does not match the expected peg-native
        format", or a Jinja error such as "Function is not a bool value"), or
        when tool calls / reasoning come back in the wrong field. Then fix it
        with ``set_model_template``.

        Args:
            model_id: The ``id`` from ``list_models`` (an alias also works).
            include_text: Return the template text itself (it can be ~16k
                characters; ``false`` returns only the summary and diagnostics).
            max_chars: Cut the returned text at this many characters
                (``truncated`` says whether it was cut).

        Returns:
            ``source`` (``override`` = a saved ``chat_template_file``, ``gguf`` =
            the file's embedded template, ``engine_default`` = none at all),
            ``override_file``, ``sha256``, ``harmony`` (gpt-oss format),
            ``reasoning_format`` (``setting`` / ``effective`` / ``why``),
            ``diagnostics`` (a list of ``{code, severity, message, fix}``; empty
            means no known problem), ``loaded``, and ``template`` + ``truncated``.
        """
        record = state.registry.resolve(model_id)
        if record is None:
            raise ModelNotFoundError(model_id, known=state.registry.known_ids())
        return _template_report(record, include_text=include_text, max_chars=max_chars)

    @_guard
    async def set_model_template(
        model_id: str,
        template: str | None = None,
        reset: bool = False,
        reasoning_format: str | None = None,
    ) -> dict[str, Any]:
        """Override a model's chat template and/or how its reasoning is parsed.

        Admin only. Saved as a per-model setting, so it applies from the model's
        NEXT load (and every load after); a model that is loaded now keeps the
        old template until it reloads -- ``unload_model`` it and the next
        request reloads it with the new one.

        The calls you will make::

            # gpt-oss / harmony answering 500 "does not match the expected peg-native format"
            set_model_template(model_id="unsloth/gpt-oss-20b-GGUF/gpt-oss-20b-Q8_0",
                              reasoning_format="deepseek")
            # replace a broken template with a corrected one
            set_model_template(model_id="vendor/Model-GGUF/Model-Q4_K_M",
                               template="{%- for message in messages %}...")
            # go back to the template inside the GGUF
            set_model_template(model_id="vendor/Model-GGUF/Model-Q4_K_M", reset=True)

        Args:
            model_id: The ``id`` from ``list_models``. Not a preset-only virtual
                model: set it on the base model it shares.
            template: The full Jinja chat template text. Checked (size, reads
                ``messages``, Jinja syntax) and written to
                ``<data_dir>/templates/``; the engine's own Jinja may still
                reject it at load, which the load reports.
            reset: Drop the override and use the GGUF's embedded template again
                (the file stays on disk). Not together with ``template``.
            reasoning_format: How the engine splits reasoning from the answer:
                ``deepseek`` (reasoning goes to ``reasoning_content``),
                ``none`` (left inline in ``content``), ``deepseek-legacy``, or
                ``default`` to clear the model's own choice.

        Returns:
            What ``get_model_template`` returns for the saved state (without the
            text), plus ``changed`` (the settings fields written) and
            ``applies`` (``"next load"``).
        """
        record = state.registry.resolve(model_id)
        if record is None:
            raise ModelNotFoundError(model_id, known=state.registry.known_ids())
        if record.is_virtual and record.base_model_id:
            raise BadRequestError(
                f"{record.id} is served by {record.base_model_id}'s instance; set the "
                "template on that model",
                param="model_id",
            )
        if template is not None and reset:
            raise BadRequestError("pass either template or reset=true, not both", param="reset")
        updates: dict[str, Any] = {}
        # Written only once every check below has passed: a refused call must
        # not leave a stray override file in <data_dir>/templates/.
        override_text: str | None = None
        if template is not None:
            try:
                override_text = validate_template_text(template)
            except ValueError as exc:
                raise BadRequestError(str(exc), param="template") from exc
            updates["chat_template_file"] = str(
                override_path(state.config.data_dir, record.id, override_text)
            )
        elif reset:
            updates["chat_template_file"] = None
        if reasoning_format is not None:
            allowed = ("none", "deepseek", "deepseek-legacy", "default")
            if reasoning_format not in allowed:
                raise BadRequestError(
                    f"reasoning_format must be one of {', '.join(allowed)}",
                    param="reasoning_format",
                )
            updates["reasoning_format"] = (
                None if reasoning_format == "default" else reasoning_format
            )
        if not updates:
            raise BadRequestError(
                "nothing to change: pass template, reset=true or reasoning_format",
                param="template",
            )
        benchmarker = getattr(state, "benchmarker", None)
        if benchmarker is not None and getattr(benchmarker, "benchmarking", None) == record.id:
            raise BadRequestError(
                f"{record.id} is being benchmarked right now and the run would overwrite "
                "this save; wait for it to finish",
                code="model_benchmarking",
                param="model_id",
            )
        try:
            settings = ModelSettings.model_validate(
                {**record.settings.model_dump(mode="json"), **updates}
            )
        except Exception as exc:
            raise BadRequestError(f"invalid settings: {exc}") from exc
        if override_text is not None:
            await run_in_threadpool(save_override, state.config.data_dir, record.id, override_text)
        updated = state.registry.save_settings(record.id, settings)
        log.info(
            "chat template settings changed via mcp", model_id=updated.id, fields=sorted(updates)
        )
        report = _template_report(updated, include_text=False, max_chars=0)
        report["changed"] = sorted(updates)
        report["applies"] = "next load"
        return report

    # -- curated defaults (D115) --------------------------------------------

    @_guard
    async def model_defaults(model_id: str | None = None) -> dict[str, Any]:
        """The curated launch defaults: which exist, and which one a model starts with.

        A model without saved settings of its own launches with its default. A
        default can be made for certain cards (``cards``: "2x RTX 5090"), and a
        model can have one for each set. Read-only.

        Args:
            model_id: The ``id`` from ``list_models``; omit it for the whole list.

        Returns:
            ``defaults``, each with ``match``, ``cards``, ``preferred``,
            ``settings``, ``source``, ``note``, ``shipped`` and ``cards_here``
            (this machine has those cards). Without ``model_id`` also ``models``:
            the ones it is for, with ``in_use`` and ``verified`` (a benchmark with
            exactly these settings finished here). With ``model_id`` also
            ``starts_with``, ``in_use``, ``differences`` (saved settings that
            differ), ``plan`` (does it fit now), ``verified``, ``tested`` (the
            measurements: ``tg_tps``, ``vram_bytes`` ...), ``maker_differences``,
            and once ``maker``: what the model file says its maker recommends.
        """
        if model_id is None:
            return {"ok": True, **await run_in_threadpool(curated.listing, state)}
        return {"ok": True, **await run_in_threadpool(curated.check, state, model_id)}

    @_guard
    async def set_model_default(
        match: str,
        settings: dict[str, Any] | None = None,
        cards: str = "",
        source: str = "",
        note: str = "",
        preferred: bool = False,
        remove: bool = False,
    ) -> dict[str, Any]:
        """Add, correct or remove a curated launch default for a model.

        Admin only. First read the maker's model card and use the values the
        maker recommends (temperature, top_p, top_k, min_p, repeat_penalty, the
        native context) wherever they are given; say in ``note`` why one
        differs, for example a smaller context so that it fits. Choose the rest
        (cache type, slots, ubatch) with ``plan_load``. Then measure it with
        ``verify_model_default``. It applies from each model's next load, and
        only to models without saved settings of their own.

        The call you will make::

            set_model_default(
                match="vendor/Model-GGUF/Model-Q4_K_M",
                cards="1x RTX 5090",
                settings={"ctx_size": 131072, "parallel": 1, "temperature": 0.6, "top_p": 0.95},
                source="https://huggingface.co/vendor/Model")

        Args:
            match: The model id, or a pattern with ``*`` for several quants.
            settings: Per-model settings fields. Replaces the whole default.
            cards: How many of which card it is for, like "2x RTX 3090"; empty =
                any. The model then loads on that class only. One default for each.
            source: Where the maker's values were read (the model card's
                address), or that the maker gives none.
            note: Why a value differs from the maker's, and what was measured.
            preferred: Of several, the one the model starts with. Otherwise the
                newest.
            remove: Forget this added default instead. One that ships with
                StudioForge is turned off with ``settings={}``.

        Returns:
            The default as saved, with ``models``: the ids it is for and
            whether each uses it (``in_use``); or ``deleted``.
        """
        if remove:
            return {"ok": True, **await curated.delete_default(state, match, cards)}
        if settings is None:
            raise BadRequestError("pass settings, or remove=true", param="settings")
        saved = await curated.save_default(
            state, match, settings, source, note, cards=cards, preferred=preferred
        )
        return {"ok": True, **saved}

    @_guard
    async def verify_model_default(
        model_id: str, cards: str | None = None, use_default: bool = False
    ) -> dict[str, Any]:
        """Measure a model's curated default: load it, time it, record the result.

        Admin only. LOADS THE MODEL on the cards the default is for and runs one
        benchmark there, in the background. Read the outcome with
        ``model_defaults(model_id=...)``: ``verified`` turns true and ``tested``
        has the speed and memory. Refused when it does not fit now.

        Args:
            model_id: The ``id`` from ``list_models``.
            cards: Which default, when there are several ("2x RTX 3090");
                without it the one the model starts with.
            use_default: Do not measure; let the model follow this default from
                its next load, giving up the saved settings the default names.

        Returns:
            ``job_id``, ``model_id`` and ``modes`` (the placement measured); with
            ``use_default`` the same as ``model_defaults``.
        """
        from studioforge.api.mgmt_routes import run_default_check  # noqa: PLC0415 - import cycle

        if use_default:
            return {"ok": True, **await curated.use_default(state, model_id, cards)}
        return {"ok": True, **await run_default_check(state, model_id, cards)}

    def _check_lease_owner(lease_id: str | None) -> None:
        """D80 ownership for a tool that acts on, or binds to, a lease (D87).

        An unknown id is left to the manager's 404, as on the REST routes.
        """
        if not lease_id:
            return
        standing = state.manager.leases.get(lease_id)
        if standing is not None:
            owner_check(current_principal(), standing.holder_key, f"lease {lease_id}")

    def _mcp_caller(lease_id: str | None = None) -> Caller:
        """Who is calling a load tool, for D91's holder rules (no MCP call is anonymous to them).

        ``load_model`` and ``load_recommended`` are ``inference`` scope: a tenant's
        key may call them, so they carry the caller like the REST routes do --
        the key, the lease it binds to, and admin only for an admin credential
        (or an in-process call). For a copy the key alone never identifies the
        holder here (no label to tell two holders sharing it apart): a non-admin
        forced or shaped load of a copy -- by its id, or by a base id the key
        resolves to a copy -- must name the copy's own lease (``lease_id``), or
        it is 409 ``instance_held``; a forced reload of a copy serving requests
        someone else labelled is 409 ``instance_in_use`` even then. A base model
        keeps the pre-D91 rule.
        """
        principal = current_principal()
        admin = principal is None or principal.allows("admin")
        key = (
            principal.actor
            if principal is not None and principal.kind == "key" and principal.id
            else None
        )
        # copy_needs_lease (R3, N2): MCP sees no X-SF-Client, so a key two holders
        # share cannot say whose COPY it means -- a forced or shaped load of a copy
        # names the copy's lease. A base model keeps the pre-D91 key rule: a
        # tenant whose lease names X loads X with its key, as it always did.
        return Caller(
            lease_ids=(lease_id,) if lease_id else (), key=key, admin=admin, copy_needs_lease=True
        )

    def _caller_key() -> str | None:
        """``key:<id>`` of the scoped key calling this tool, else ``None`` (as ``key_owner_of``)."""
        principal = current_principal()
        if principal is not None and principal.kind == "key" and principal.id:
            return principal.actor
        return None

    @_guard
    async def reserve_gpus(
        devices: list[int] | str | None = None,
        model_id: str | None = None,
        reason: str = "",
        idle_ttl_s: float | None = 3600.0,
        force: bool = False,
        holder: str | None = None,
        priority: int | None = None,
        vacate_url: str | None = None,
        vacate_token: str | None = None,
        model_ids: list[str] | None = None,
        min_free_gib: float | None = None,
        prefer: list[int] | None = None,
        avoid: list[int] | None = None,
        count: int | None = None,
        instances: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Reserve GPUs for one or more models, or for something outside this server.

        The calls you will make::

            reserve_gpus(devices=[0], model_id="vendor/Some-Model-GGUF/Some-Model-Q4_K_M")
            reserve_gpus(devices="auto", count=2, model_id="<id>")  # two alike cards, server picks
            reserve_gpus(devices=[3], reason="ComfyUI render")   # no model: held for an outsider
            reserve_gpus(devices=[2, 3], instances=[{"model": "<id>"}])  # your own copy: "<id>:2"

        **Two copies of one model (D91).** ``instances`` creates copies of a
        model on these cards, loaded before this returns: each is ``<id>:<n>``
        (``n`` from 2) or ``<id>@<tag>``, and ``instances[].model`` in the
        result is the exact string to send as ``model``. A copy has the base's
        settings; ``launch`` may change only ``ctx_size``, ``parallel`` (or
        ``min_slots``/``max_slots``) and the KV types. It ends with the lease.
        A model another holder already holds is never taken from them: naming it
        in ``model_id`` gives this lease its own copy instead.

        **A lease reserves; it does not load.** While it stands nothing else is
        planned onto those cards, and no other model's load may evict the
        models it names. Their next load -- ``load_recommended`` (which then
        uses the leased cards alone), ``load_model``, either with
        ``lease_id=<lease.id>``, or simply the first chat request -- lands on
        exactly these cards (pin it too if it must also survive restarts),
        sized for as many parallel slots as its context allows, and in the
        split mode its own benchmark measured fastest on those cards -- tensor
        split is never assumed, because whether it wins depends on the model
        (slower for small and MoE models, about 1.5x faster decode but slower
        prefill for large dense ones); run a benchmark if you want it
        considered. Idle residents on the cards are unloaded to make room
        (listed in ``evicted``); a resident copy of a named model
        (``<id>@<tag>``) is kept and joins the lease (``adopted``); a model
        mid-request refuses the call (retry when idle); a pinned idle resident
        refuses unless ``force=true``.

        **A card already leased is a conflict, never a takeover** -- but a
        strictly better ``priority`` may ASK the holder to leave (D56). If
        every lease in the way is a worse class that registered a vacate
        endpoint, the server sends it one vacate request and answers
        ``lease_vacating`` with ``retry_after_s``: re-call this tool on that
        interval; it succeeds once the holder releases, and degrades to a
        plain ``lease_conflict`` if the holder has not released within
        ``leases.vacate_timeout_s`` (default 180 s). Send ``priority=2`` for
        dispatched work that should be able to ask a background render tenant
        to vacate; ``force`` never overrides a standing lease.

        Args:
            devices: CUDA indices, e.g. ``[0]`` or ``[0, 1]`` -- exactly the
                cards the model should run on (``server_status`` lists them);
                or ``"auto"`` (or omitted) to let the server choose, the way
                this grant judges a card: never a busy, leased, excluded or
                (without ``force``) pinned/better-tier one, and inside the
                named models' saved placement.
            model_id: The ``id`` from ``list_models``. Omit to hold the cards
                for something outside this server.
            reason: Free text shown beside the lease (what it is for).
            idle_ttl_s: Seconds of idleness after which the server releases
                the lease by itself -- and unloads the models it names
                (default 3600). ``null`` = until released.
            force: Evict a *pinned* idle resident from the cards.
            holder: Who is holding them -- say who you are, the same name you
                send as ``X-SF-Client``. Defaults to ``"mcp"``, which other
                tenants read as "an agent" and cannot tell apart from the
                next agent.
            priority: The D46 class of the CLAIM: 1 active chat, 2 dispatched
                agent, 3 background (the default; asks nobody to leave).
            vacate_url: Where a better class may ask *you* to leave: the
                server POSTs ``{lease_id, devices, requester,
                requester_priority, deadline_s, deadline_at}`` there. http(s)
                only; never this server's own address.
            vacate_token: Sent back in ``X-SF-Vacate-Token`` on that POST so
                your endpoint can trust it. Never shown anywhere.
            model_ids: Several models for one lease (``model_id`` is the
                one-model shorthand; both may be given).
            min_free_gib: With ``devices="auto"``: only a card that would have
                this much free VRAM once its idle residents were gone.
            prefer: With ``devices="auto"``: CUDA indices to rank first.
            avoid: With ``devices="auto"``: CUDA indices never to choose.
            count: With ``devices="auto"``: how many cards, all of one class
                (``gpus[].class_key``); default 1.
            instances: Copies to create on the leased cards (D91):
                ``[{"model": "<id>", "count": 1, "gpus": [2, 3], "tag": "b",
                "launch": {"ctx_size": 32768, "parallel": 4}, "load": true}]``;
                every key but ``model`` is optional. All are granted or none.

        Returns:
            ``{"ok": true, "lease": {id, devices, holder, model_ids, reason,
            created_at, last_activity_at, idle_ttl_s, idle_s, expires_at,
            priority, state, vacate_registered, vacate_deadline,
            holder_identity, lease_duration_seconds, acquire_time, renew_time,
            allocation}, "evicted": [{model_id, reason, devices, priority}],
            "adopted": [...], "placement": {...} (auto only), "instances":
            [{id, model, devices, ctx_per_slot, parallel, kv_cache_type,
            kv_cache_type_v, state, engine_tag, lease_id, holder}]}``.
            Keep ``lease.id`` -- ``release_gpus`` and ``renew_lease`` need it.
        """
        names = list(model_ids or [])
        if model_id and model_id not in names:
            names.insert(0, model_id)
        if isinstance(devices, str) and devices.strip().lower() != "auto":
            raise BadRequestError(
                'devices must be a list of CUDA indices, "auto", or omitted', param="devices"
            )
        grant = await state.manager.grant_lease(
            devices,
            holder=(holder or "").strip() or "mcp",
            model_ids=names,
            reason=reason,
            idle_ttl_s=idle_ttl_s,
            force=force,
            priority=priority,
            vacate_url=vacate_url,
            vacate_token=vacate_token,
            # D87 (A-21): a lease taken with a scoped key belongs to that key,
            # as over REST -- before, an MCP lease was releasable by admin only.
            holder_key=_caller_key(),
            min_free_gib=min_free_gib,
            prefer=prefer or [],
            avoid=avoid or [],
            count=count,
            instances=instances,
        )
        # The MCP plane is PIN-gated (D32): the registrant may see its own URL.
        out: dict[str, Any] = {
            "ok": True,
            "lease": lease_view(
                grant.lease,
                reveal_vacate_url=True,
                gpu_uuids=gpu_uuid_map(state.manager.planner.probe),
                live=state.manager.live_instances(grant.lease),
            ),
            "evicted": list(grant.evicted),
            "adopted": list(grant.adopted),
            "instances": list(grant.instances),
        }
        if grant.placement is not None:
            out["placement"] = grant.placement.view()
        return out

    @_guard
    async def release_gpus(lease_id: str, unload: bool = True) -> dict[str, Any]:
        """Release a GPU lease now, so the cards go back to the general pool.

        The id is the ``lease.id`` that ``reserve_gpus`` returned; ``server_status``
        lists every standing lease with its id if you lost it. Releasing
        unloads the models the lease names (``unloaded``) -- the lease was
        their placement, so the cards come back clean. ``unload=false`` keeps
        them loaded instead: they stop being the only models allowed there and
        go back to the ordinary idle TTL and eviction rules. A model serving a
        request, a pinned one, or one another lease names is never unloaded
        here (``kept`` says why). Leases also end by themselves once idle for
        their ``idle_ttl_s`` (with the same unload), so this is the early exit,
        not the only one. If your lease shows ``state: "vacating"`` a better
        class has asked for the cards (D56): finish or stop the work on them
        and release here -- that is the only way a vacate completes; nothing
        takes the lease from you.

        A key with the ``inference`` scope may release only a lease that key
        took (``permission_denied`` otherwise); an ``admin`` key any.

        Args:
            lease_id: The lease to release.
            unload: Unload the lease's models with it (default ``true``).

        Returns:
            ``{"ok": true, "released": {...the lease as it stood...},
            "unloaded": [...], "kept": [{model_id, reason, detail}],
            "instances_ended": [...]}``, or an error result naming the id when
            no such lease exists. The lease's own instances (D91) end with it
            even with ``unload=false``.
        """
        # D80: the same ownership rule as ``DELETE /api/leases/{id}``. This
        # tool is ``inference`` scope, so without it any inference key could
        # take another tenant's card back over /mcp.
        _check_lease_owner(lease_id)
        result = await state.manager.release_and_unload(lease_id, unload_owned=unload)
        return {
            "ok": True,
            "released": lease_view(result.lease),
            "unloaded": list(result.unloaded),
            "kept": list(result.kept),
            # D91: the lease's own instances always end with it.
            "instances_ended": list(result.instances_ended),
        }

    @_guard
    async def renew_lease(lease_id: str) -> dict[str, Any]:
        """Keep a GPU lease alive: restart its idle clock now (the Kubernetes "renew").

        A lease ends by itself once nothing has used it for its ``idle_ttl_s``
        (``lease_duration_seconds``). A model the lease names keeps it alive
        just by serving requests; call this when the work holding the cards
        runs OUTSIDE this server (a render, a benchmark controller between
        jobs), on an interval comfortably shorter than the TTL. The server
        stamps its own clock into ``renew_time``. Same ownership rule as
        ``release_gpus``: an ``inference`` key renews only its own lease.

        Args:
            lease_id: The ``lease.id`` from ``reserve_gpus``.

        Returns:
            ``{"ok": true, "lease": {...renew_time, expires_at, state...}}``.
        """
        _check_lease_owner(lease_id)
        return {"ok": True, "lease": lease_view(state.manager.renew_lease(lease_id))}

    @_guard
    async def touch_lease(lease_id: str) -> dict[str, Any]:
        """Keep a GPU lease alive -- the same call as ``renew_lease`` under the REST verb's name.

        ``POST /api/leases/{id}/touch`` has always done this over REST; this is
        its MCP twin. ``renew_lease`` is the canonical name.

        Args:
            lease_id: The ``lease.id`` from ``reserve_gpus``.

        Returns:
            ``{"ok": true, "lease": {...}}``.
        """
        _check_lease_owner(lease_id)
        return {"ok": True, "lease": lease_view(state.manager.touch_lease(lease_id))}

    @_guard
    async def gpu_leases() -> dict[str, Any]:
        """Every standing GPU lease, with its clocks and class -- read-only (D77).

        The same records ``GET /api/leases`` publishes and ``server_status``
        carries under ``leases``, on their own so a tenant-aware agent can read
        the lease book without the rest of the status payload. Each row has
        ``id``, ``devices``, ``holder``, ``holder_family``, ``kind``
        (``benchmark`` / ``render`` / ``agent`` / ``other`` -- descriptive, not
        policy), ``priority`` (the D46 class of the claim), ``state``
        (``active`` / ``idle`` / ``expiring`` / ``vacating``), ``idle_s``,
        ``expires_at`` and ``retry_after_s``. A holder's ``vacate_url`` is
        never in this view (``vacate_registered`` says whether one exists) and
        its token is never shown to anyone.

        Branch on ``kind`` the way docs/OPENCLAW-RIG.md says: ``benchmark``
        means stand down; ``render`` and ``agent`` mean wait ``retry_after_s``
        and re-ask; ``vacating`` means that holder has been asked to leave.

        Returns:
            ``{"ok": true, "leases": [...], "count": n}``.
        """
        if not state.manager.leases.known:
            state.manager.leases.refuse_if_blocked()  # an empty list would read as "none"
        rows = [
            lease_view(lease, live=state.manager.live_instances(lease))
            for lease in state.manager.leases.all()
        ]
        return {"ok": True, "leases": rows, "count": len(rows)}

    @_guard
    async def gpu_plan() -> dict[str, Any]:
        """Who has each GPU until when, what is booked next, and who waits -- read-only (D116).

        Ask this before you take a card or name one: the same document as
        ``GET /api/broker/v1/plan`` and ``sfctl plan``. Per card in ``cards``:
        ``now`` (the lease on it: ``tenant``, ``holder``, ``until`` and
        ``until_in_s``, null when the holder did not say how long;
        ``asked_to_leave`` and ``move_to``), ``outside`` (memory used by a
        program without a lease), ``bookings`` (reservations, the earliest
        first, ``from_in_s`` 0 for one that has begun) and ``kept_off``
        (tenants paused on it). Then ``waiting`` (the queue), ``host_memory``
        with what is ``promised``, and the two disks, whose ``level`` is
        ``low`` or ``critical`` when little is free.

        ``mode: "observe"`` means that bookings are shown and not enforced.
        Nothing here ends at ``until``: a lease lives by renewal.

        Returns:
            ``{"ok": true, "cards": [...], "waiting": [...], ...}``. With the
            broker switched off: an error with code ``broker_unavailable``.
        """
        runtime = getattr(state, "broker", None)
        if runtime is None:
            raise StudioForgeError(
                "there is no plan: the GPU broker is switched off (broker.mode). gpu_leases() "
                "lists who holds the cards now.",
                code="broker_unavailable",
                status_code=409,
            )
        plan = await runtime.plan()
        if plan is None:
            raise StudioForgeError(
                "the broker did not answer in time; ask again",
                code="broker_not_ready",
                status_code=503,
            )
        return {"ok": True, **plan}

    @_guard
    async def gpu_tenants() -> dict[str, Any]:
        """Who shares this rig's GPUs, and whether each one is up -- read-only (D77).

        The tenant registry: every program the operator declared in
        ``tenants.registry`` plus every one that registered itself through
        ``POST /api/tenants/register`` (the VRAM Tenant Protocol, vt.1,
        docs/TENANTS.md). Per row: ``name``, ``family`` (the ``holder_family``
        its leases carry, so you can match it against ``gpu_leases``), ``kind``
        (``module`` = an optional add-on this server may be asked to warm,
        ``tenant`` = anything else that leases cards here), ``registered`` and
        ``version`` (from its own registration), ``capabilities``,
        ``default_priority`` (the D46 class its claims normally carry),
        ``health`` (``state`` is ``healthy`` / ``unhealthy`` / ``unreachable`` /
        ``unpolled``, with ``checked_at``, ``status_code``, ``latency_ms`` and a
        bounded ``summary`` of its health body), ``last_seen``, its standing
        ``leases`` and the ``devices`` they cover.

        What this never does: start or stop a tenant (D79). A tenant whose
        health is ``unreachable`` is simply not running, and starting it is the
        operator's. URLs are withheld in this view, as ``server_status``
        withholds a lease's ``vacate_url``; ``health_target`` gives the
        ``host:port`` of the health endpoint.

        Returns:
            ``{"ok": true, "tenants": [...], "count": n, "protocol": "vt.1"}``.
        """
        registry = getattr(state, "tenants", None)
        if registry is None:
            from studioforge.core.tenants import TenantRegistry

            registry = TenantRegistry(leases=state.manager.leases)
        rows = registry.views(reveal_urls=False)
        return {"ok": True, "tenants": rows, "count": len(rows), "protocol": "vt.1"}

    @_guard
    async def test_model(
        model_id: str, prompt: str | None = None, keep_loaded: bool = False
    ) -> dict[str, Any]:
        """Smoke-test a model end to end on an idle server, leaving it as found.

        **This is a smoke test, not a way to pre-warm a model -- use
        ``load_model`` for that.** It sends one short canned request and reports
        latency and tokens/second; the response text is truncated and there is
        no streaming, no system prompt and no sampling control. For real
        generation use the OpenAI endpoints.

        Because it is a health check, it refuses to rearrange a server other
        people are using:

        * **One at a time.** A second concurrent call is refused, not queued.
        * **Idle only.** Any model serving a request, any load in flight or a
          running benchmark refuses the call with ``retry_after_s``. Check
          ``server_status.busy`` first and you will not hit this.
        * **Small and temporary.** If the model is not already loaded it is
          loaded at this server's default context with ONE slot, and unloaded
          again afterwards. A model that was already resident is left alone.

        Args:
            model_id: Model id or alias.
            prompt: Optional replacement for the default one-sentence prompt.
            keep_loaded: Leave a model this call loaded resident afterwards.
                Off by default: a health check should not change what is loaded.

        Returns:
            ``latency_s``, ``tokens_per_second``, ``completion_tokens`` and a
            truncated ``text`` (or ``embedding_dims`` for embedding models),
            plus what the call did: ``loaded_for_test``, ``unloaded_after`` and
            ``ctx_size_used``.
        """
        result = await state.manager.test_model(model_id, prompt, keep_loaded=keep_loaded)
        if not result.get("ok", True):
            # The call worked and the model did not: an empty reply, or no
            # embedding vector. "Errors are results" (module docstring), so the
            # agent gets an error object it can read rather than a bare
            # ok:false with nothing to explain it.
            detail = dict(result)
            detail.pop("ok", None)
            what = (
                "no embedding vector came back"
                if "embedding_dims" in result
                else "the model answered with empty text"
            )
            return {
                "ok": False,
                "error": {
                    "type": "test_failed",
                    "code": "empty_reply",
                    "message": f"the smoke test of '{result.get('model_id', model_id)}' ran "
                    f"but {what}; the instance is up and the request succeeded, so read "
                    f"the child's log (tail_logs / logs/models/) for what it generated",
                },
                **detail,
            }
        return {"ok": True, **result}

    @_guard
    async def benchmark_parallel(
        model_id: str,
        mode: str | None = None,
        ctx_size: int | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Measure how many concurrent slots this model is actually worth running.

        Every catalog row carries ``max_parallel`` (how many slots FIT) and
        ``recommended_parallel`` (how many are worth running). Until this tool
        has been run for a model on a given set of cards, the second number is
        an *estimate* -- a bandwidth calculation, not an observation -- and
        ``recommended_parallel_basis`` says ``"estimated"``. This replaces it
        with a measurement, and every later ``list_models`` on that placement
        reports ``"measured"``.

        What it does: loads the model once at that placement with as many slots
        as it holds, then fires 1, 2, 4 and 8 concurrent completions and records
        per-stream tokens/second, aggregate tokens/second and p95 latency for
        each. The engine's own decode counter is read alongside, so the result
        can prove the requests really batched instead of queueing.

        **This takes minutes and it is synchronous.** It is also refused
        outright while anything is serving, loading, testing or benchmarking --
        the numbers here *are* contention, so a busy server cannot produce them.
        Read ``server_status.busy`` first. It leaves the rig as it found it: a
        model that was not loaded is unloaded again, and one that was resident
        is reloaded with the settings it had.

        Args:
            model_id: Model id or alias.
            mode: A hardware-mode key from a ``placements[]`` row --
                ``dual_5090``, ``dual_3090``, ``all_gpus``, ``single_5090`` on
                this rig. Omit it to measure the placement the planner would
                choose, which is usually what you want.
            ctx_size: Context per slot to measure at. Omit it to use the
                placement's own optimal, so the measurement describes the load
                the catalog recommends. The knee moves with context, so a run at
                one context is not evidence about another.
            max_tokens: Tokens generated per request (default 128). Raise it if
                a fast small model finishes before the batch stabilises.

        Returns:
            ``levels`` (one row per concurrency: ``per_stream_tps``,
            ``aggregate_tps``, ``p95_latency_s``, ``achieved_batch``), the
            resulting ``recommended_parallel`` with its ``basis`` and a
            ``detail`` sentence saying which level failed which test, and what
            the run did to the rig (``loaded_for_benchmark``,
            ``unloaded_after``, ``restored``).
        """
        record = state.registry.resolve(model_id)
        if record is None:
            raise ModelNotFoundError(model_id, known=state.registry.known_ids())
        runner = parallel_bench.for_state(state)
        report = await runner.run(
            record,
            mode=mode,
            ctx_size=ctx_size,
            max_tokens=max_tokens or parallel_bench.DEFAULT_MAX_TOKENS,
        )
        return {"ok": True, **report.to_dict()}

    @_guard
    async def download_model(
        repo_id: str,
        quant: str | None = None,
        include_mmproj: bool = True,
        file: str | None = None,
        group_id: str | None = None,
    ) -> dict[str, Any]:
        """Queue a GGUF model download from HuggingFace.

        Returns as soon as the download is *queued* -- it proceeds in the
        background, survives a restart, and resumes from its partial file.
        Poll ``server_status`` (``active_downloads``) for a count, and
        ``list_models`` to see the model appear once it lands. Per-file detail
        (percent, MB/s, and on a stumble ``attempt``/``max_attempts``,
        ``retry_in_s`` and ``last_error``) is on ``GET /api/downloads``, which
        is HTTP rather than a tool because it is a polling surface.

        Choose the quant with ``repo_details`` first: it is the only place the
        real size and fit of each quantization are known.

        Args:
            repo_id: HuggingFace repo, e.g. "bartowski/Qwen2.5-7B-Instruct-GGUF".
            quant: Quantization to pick, e.g. "Q4_K_M". When omitted (and no
                ``file``/``group_id``) the largest option that fits is chosen.
                A quant shared by several options is refused with
                ``ambiguous_quant`` and the candidates listed: pass ``file`` or
                ``group_id`` instead.
            include_mmproj: Also fetch the vision projector when the repo has
                one. Leave this true for vision models -- without the mmproj file
                the model loads but cannot see images.
            file: Pick the option containing this file, as ``repo_details``
                lists it in ``files`` (a repo path such as
                ``Model-Q8_0/Model-Q8_0.gguf``; the bare basename works when it
                is unique). Not combinable with ``quant`` or ``group_id``.
            group_id: Pick the option with exactly this ``group_id`` from
                ``repo_details``. Not combinable with ``quant`` or ``file``.

        Returns:
            The queued download's id, resolved file list, the registry
            ``model_id`` the finished model will have and the stored file names
            (``dest_files``), or an error explaining what to fix (unknown repo,
            ambiguous quant, a destination occupied by another file, no HF
            token for a gated repo).
        """
        # Imported lazily and defensively: downloads are an optional subsystem,
        # and the management plane must stay fully usable on a build where it is
        # absent or failed to initialise.
        downloader = getattr(state, "downloader", None)
        if downloader is None:
            return {
                "ok": False,
                "error": {
                    "message": (
                        "Downloads are unavailable on this server: no downloader is "
                        "configured. Copy the GGUF file into the models directory "
                        "manually, then re-scan the library."
                    ),
                    "code": "downloads_unavailable",
                    "type": "invalid_request_error",
                },
            }
        try:
            from studioforge.core.downloader import Downloader  # noqa: F401
        except Exception as exc:  # noqa: BLE001 - optional subsystem
            return {
                "ok": False,
                "error": {
                    "message": (
                        f"Downloads are unavailable on this server: the downloader "
                        f"module could not be imported ({exc}). Copy the GGUF file "
                        f"into the models directory manually, then re-scan."
                    ),
                    "code": "downloads_unavailable",
                    "type": "invalid_request_error",
                },
            }

        # Same resolution the HTTP route uses: repo -> logical models -> quant
        # pick (largest that fits when none is named). Calling enqueue with the
        # raw repo_id/quant kwargs does not match Downloader.enqueue's real
        # signature and broke this tool entirely.
        from studioforge.core import downloader as downloader_module

        chosen = await downloader_module.resolve_download_choice(
            state.config, state.planner, repo_id, quant, group_id=group_id, file=file
        )
        queued = downloader.enqueue(chosen, include_mmproj=include_mmproj)
        if inspect.isawaitable(queued):
            queued = await queued
        queued_group = queued if isinstance(queued, str) else _jsonable(queued)
        planned = getattr(downloader, "planned_model_id", None)
        return {
            "ok": True,
            "queued": {
                "group_id": queued_group,
                "repo_id": repo_id,
                "quant": chosen.quant,
                "total_bytes": chosen.total_bytes,
                "files": [f.filename for f in chosen.files],
                "mmproj": chosen.mmproj.filename if chosen.mmproj else None,
                "model_id": planned(chosen) if callable(planned) else None,
                "dest_files": chosen.dest_files(include_mmproj=include_mmproj),
            },
        }

    @_guard
    async def list_downloads(active_only: bool = False) -> dict[str, Any]:
        """The download queue, one row per file, with progress and verification.

        Each row carries ``group_id``, ``repo_id``, ``filename`` (the repo
        path), ``status`` (queued, running, paused, completed, failed,
        canceled), byte counts, ``percent``, ``error`` and, once finished,
        ``verified`` ("sha256" when the bytes were checked against the hash
        HuggingFace published, "length-only" when only the size was).
        ``download_model`` returns the ``group_id`` to look for.

        Args:
            active_only: Only queued and running files.

        Returns:
            ``{"ok": true, "downloads": [...], "count": n}``.
        """
        downloader = getattr(state, "downloader", None)
        if downloader is None:
            raise BadRequestError(
                "Downloads are unavailable on this server: no downloader is configured.",
                code="downloads_unavailable",
            )
        from studioforge.api.mgmt_routes import _progress_payload

        rows = downloader.active() if active_only else downloader.all()
        payload = [_progress_payload(p) for p in rows]
        return {"ok": True, "downloads": payload, "count": len(payload)}

    @_guard
    async def cancel_download(
        group_id: str,
        delete_partial: bool = True,
        confirm: bool = False,
    ) -> dict[str, Any]:
        """Cancel every file of one download group.

        DESTRUCTIVE and requires ``confirm=true``: with ``delete_partial`` (the
        default) the partial files are deleted and a later download starts
        from zero.

        Args:
            group_id: The ``group_id`` ``download_model`` or ``list_downloads``
                reported.
            delete_partial: Delete the ``.part`` files too (default true).
            confirm: Must be true.

        Returns:
            ``{"ok": true, "group_id": ..., "status": ...}``.
        """
        if not confirm:
            consequence = (
                "This stops the download and deletes its partial files."
                if delete_partial
                else "This stops the download; its partial files are kept."
            )
            return _needs_confirmation(f"cancel download '{group_id}'", consequence)
        downloader = getattr(state, "downloader", None)
        if downloader is None:
            raise BadRequestError(
                "Downloads are unavailable on this server: no downloader is configured.",
                code="downloads_unavailable",
            )
        if not downloader.group(group_id):
            raise BadRequestError(
                f"no download group '{group_id}'",
                param="group_id",
                code="download_not_found",
                status_code=404,
            )
        await downloader.cancel(group_id, delete_partial=delete_partial)
        return {"ok": True, "group_id": group_id, "status": downloader.group_status(group_id)}

    @_guard
    async def search_models(
        query: str,
        limit: int = 10,
        sort: str = "downloads",
        newer_than_days: int | None = None,
        date_field: str = "updated",
        author: str | None = None,
    ) -> dict[str, Any]:
        """Find GGUF repos on HuggingFace. One compact row per repo.

        This is the *browse* step, and it is deliberately thin: a row names the
        repo, how popular and how fresh it is, and which quantization labels it
        publishes. **Sizes and fit are not known at search time** -- HuggingFace's
        model-list endpoint carries no file sizes, so nothing here can say how
        big a quant is or whether it would fit. Do not guess from the label.

        Pick a promising ``repo_id`` and call ``repo_details(repo_id)``: that is
        where real per-quant sizes, fit verdicts and the per-GPU context matrix
        come from. Then ``download_model(repo_id, quant)``.

        Args:
            query: Search text, e.g. "llama" or "qwen". Minimum 1 character.
            limit: Maximum rows to return. Capped at 25 to keep results compact.
            sort: Ordering -- one of ``downloads`` (HuggingFace's TRAILING
                30-DAY count, not an all-time total), ``likes``, ``updated``,
                ``created``, ``trending``.
            newer_than_days: Restrict results to repos changed/created in the
                last N days. When absent, no time restriction is applied.
            date_field: Which date ``newer_than_days`` filters on -- ``updated``
                (default) or ``created``.
            author: Restrict results to one publisher/author name.

        Returns:
            ``{"ok": true, "repos": [...], "truncated": bool, "sort_options":
            [...], "date_field_options": [...]}``. Each row: ``repo_id``,
            ``publisher``, ``downloads``, ``likes``, ``updated_days_ago``,
            ``created_days_ago``, ``gated`` (true means you must accept terms
            and have an HF token), ``quants`` (the labels on offer), ``mmproj``
            (true if the repo ships a vision projector), ``mtp_likely`` (the
            repo or a file NAME says MTP -- a hint only; ``repo_details`` reads
            each quant's header to settle it) and ``file_count``.
            ``trending_score`` appears only with ``sort="trending"`` -- HF omits
            the field under every other ordering, so its absence is not a zero.
            ``truncated: true`` means the date window holds more matches than
            were walked; narrow the query or the window rather than trusting
            the tail.
        """
        from studioforge.core.hf_search import DATE_FIELDS, SORT_KEYS, HfSearch

        # Cap limit to avoid bloating context.
        capped_limit = min(limit, 25)
        want_trending = sort.strip().lower() == "trending"

        search = HfSearch(state.config)
        try:
            repos = await search.search(
                query,
                limit=capped_limit,
                author=author,
                sort=sort,
                newer_than_days=newer_than_days,
                date_field=date_field,
            )
            return {
                "ok": True,
                "repos": [_search_row(repo, trending=want_trending) for repo in repos],
                "truncated": search.last_search_truncated,
                "sort_options": list(SORT_KEYS),
                "date_field_options": list(DATE_FIELDS),
            }
        finally:
            await search.aclose()

    @_guard
    async def repo_details(repo_id: str, with_context: bool = True) -> dict[str, Any]:
        """One HuggingFace repo in full: quant sizes, fit, and the context matrix.

        Call this on a ``repo_id`` from ``search_models`` (or one the user named)
        **before** downloading. It reads the model's GGUF header remotely over
        range requests -- a few seconds the first time, then cached -- which is
        what makes the answers exact rather than rules of thumb:

        * ``total_gb`` per quant, from the repo's real blob sizes, in the same
          unit as ``list_models``'s ``size_gb`` so the two compare directly;
        * ``fit`` -- would this quant load on this box at the default context,
          with ``suggested_quant`` naming a smaller one when it would not;
        * ``context_fit`` -- for each GPU placement (one card, a matched pair,
          every card), which of the 64k/128k/256k/512k tiers actually fit.
          ``max_ctx`` is the largest context reachable with a full-quality f16
          KV cache; ``max_ctx_q8`` is present only when a q8_0 cache reaches
          further, so a tier that is ``true`` in ``fits`` but above ``max_ctx``
          is one you would be buying with a quantized cache. Tiers above the
          model's trained window are absent, never offered.
        * ``mtp`` / ``mtp_source`` -- whether THIS quant keeps its
          multi-token-prediction heads (``mtp_layers`` of them), which
          StudioForge turns into ``--spec-type draft-mtp`` at load: a real
          single-stream speedup (+34% measured on a 27B) at no extra VRAM.
          ``"header"`` means the file's own GGUF header said so and is the
          only source to trust; ``"name"`` means only the name says MTP;
          ``null`` means unknown. Prefer a header-confirmed MTP quant over the
          same quant without it when both fit.

        The matrix is computed with the same planner a real load uses, so it
        cannot promise a context the loader would refuse. ``weights_fit: false``
        on a placement means the weights alone do not fit there, whatever the
        context. ``approximate: true`` (or a non-null ``unavailable``) means the
        header could not be read and the numbers are a bounded estimate.

        Then: ``download_model(repo_id, quant)``. The model appears in
        ``list_models`` once the download finishes.

        Args:
            repo_id: Full HuggingFace repo id, e.g. "unsloth/Qwen3.8-27B-GGUF".
            with_context: Read the header and include ``context_fit``. Set false
                only when you want sizes quickly and do not care about context.

        Returns:
            Repo identity and popularity, plus ``quants``: one entry per
            downloadable quantization with ``quant``, ``total_gb``, ``files``,
            ``mmproj``, ``mtp``, ``mtp_source``, ``fit`` and (by default)
            ``context_fit``.
        """
        from studioforge.api.mgmt_routes import _repo_payload
        from studioforge.core.hf_search import HfSearch

        search = HfSearch(state.config)
        try:
            repo = await search.repo_info(repo_id)
        finally:
            await search.aclose()
        payload = await _repo_payload(state, repo, with_context=with_context)
        return {"ok": True, **_compact_repo(payload)}

    @_guard
    async def delete_model(
        model_id: str,
        delete_files: bool = False,
        confirm: bool = False,
    ) -> dict[str, Any]:
        """Remove a model from the registry, optionally deleting its GGUF files.

        DESTRUCTIVE and requires ``confirm=true``. With ``delete_files=true``
        this permanently deletes multi-gigabyte files from disk; there is no
        undo and no recycle bin. The model must not be loaded -- unload it
        first.

        With ``delete_files=false`` only the registry entry and saved settings
        go away; the next library scan will find the files again. That is the
        safer choice and almost never what you actually want, so say which you
        mean. Either way, virtual models (personas) built on this base are
        removed with it and are NOT restored by a rescan; the result lists them
        under ``virtual_models_removed``.

        Args:
            model_id: Model id or alias.
            delete_files: Also unlink the GGUF shards and the paired mmproj (a
                shared mmproj used by another model is kept).
            confirm: Must be true. Without it this call does nothing and
                explains what it would have done.

        Returns:
            ``{"ok": true, "removed": [paths], "failed": []}`` -- the paths that
            are really gone (model files, leftover ``.part``/``.corrupt-*``
            files, emptied folders), or the files that *would* be deleted when
            ``delete_files`` was false. ``ok`` is false and ``failed`` lists
            ``{path, reason}`` when something could not be removed.
        """
        if not confirm:
            scope = (
                "This permanently deletes the model's GGUF files from disk."
                if delete_files
                else "This removes the registry entry and saved settings (files are kept)."
            )
            return _needs_confirmation(f"delete model '{model_id}'", scope)
        record = state.registry.resolve(model_id)
        if record is None:
            raise ModelNotFoundError(model_id, known=state.registry.known_ids())
        # Same guard as DELETE /api/models/{id}: a virtual model with launch-time
        # overrides runs its OWN child on the BASE model's files, so "is this id
        # loaded" is not the question -- "is anything serving these files" is.
        from studioforge.api.mgmt_routes import (
            _instance_holding,
            delete_model_everywhere,
        )

        holder = _instance_holding(state, record.id)
        if holder is not None:
            raise BadRequestError(
                f"model '{record.id}' is in use by the loaded instance '{holder}'; call "
                "unload_model first",
                code="model_loaded",
            )
        body = await delete_model_everywhere(state, record, delete_files=delete_files)
        return {
            # False when any path could not be removed: the files in ``failed``
            # are still on disk (all of them: the model is unchanged).
            "ok": not body["failed"],
            **body,
            # Personas built on this base go with it and a rescan will not
            # bring them back; the docstring's "the next scan finds the files
            # again" is true of the files, not of these.
            "virtual_models_removed": body.get("virtual_models_removed", []),
        }

    # -- status ----------------------------------------------------------

    @_guard
    async def server_status() -> dict[str, Any]:
        """Live snapshot: VRAM, who is holding it, loaded models, queue, engine.

        The first thing to call when deciding whether a model will fit, or when
        something is slow: ``gpus[].free_gib`` is the real constraint on this
        GPU-only host, and ``queue_depth`` shows how many requests are waiting
        on a model that is still loading.

        **When VRAM is missing, read ``engine_processes``.** Every llama-server
        on this box is classified: ``ours`` (started by this server),
        ``child_of_live_process`` (someone else's -- another install, a test run
        -- and never killed automatically), and ``orphan`` (our binary, parent
        gone, pure leak). ``vram_orphan_count`` above zero is recoverable
        memory: the watchdog's ``reclaim_orphan_engines`` tool kills exactly
        those and nothing else. Both counts are ``null`` if the process table
        could not be read, which is not the same as zero.

        **Before load_model or test_model on a shared server, read ``busy``.**
        It carries ``active_requests`` (and which models are serving),
        ``loading`` (model ids whose load is in flight), ``testing`` (the
        model a smoke test has claimed, or null) and ``priority_hold`` (the
        chat/agent load currently holding worse-tier traffic off, as
        ``{"model_id", "priority"}``, or null -- the standing hold, read here
        *before* a `priority_hold` refusal rather than after one). A load that
        would have to evict a model mid-request is refused rather than granted,
        and ``test_model`` refuses outright while any of those is non-zero --
        so checking here first turns a refusal into a short wait.

        Returns:
            Per-GPU VRAM and utilization, every loaded model with its port,
            remaining TTL, who loaded it (``loaded_by``), the tier it loaded at
            (``priority``: 1 active chat, 2 dispatched agent, 3 background) and
            its resolved ``speculative`` block (``null`` = not decided yet,
            ``{"type": "none", "reason": ...}`` = considered and declined, so
            ``reason`` says why drafting is off), the active llama.cpp engine
            tag, the total number of models in the library, queue depth, what
            the server is busy with, active downloads, engine-process
            attribution and whether the server is draining. ``leases[]`` rows
            carry ``kind``/``holder_family`` (D53) plus ``priority`` (the D46
            class of the claim), ``state`` -- ``vacating`` means a better
            class has asked that holder to leave (D56) -- and
            ``vacate_registered``/``vacate_deadline``. Each loaded row
            also carries ``effective`` (the prompt-cache / batching / KV
            settings the child was really launched with -- a ``null``
            per-model setting means inherit, not off) and ``prompt_cache``
            (lifetime ``processed_total`` / ``cached_total`` / ``hit_ratio``
            from the child's own counters, ``null`` until sampled).
        """
        engine = state.engine_manager.active() if state.engine_manager is not None else None
        downloader = getattr(state, "downloader", None)
        active_downloads = 0
        if downloader is not None:
            try:
                active_downloads = len(downloader.active())
            except Exception:  # noqa: BLE001 - status must never fail on a sub-part
                active_downloads = 0
        status = state.manager.status(engine=engine, active_downloads=active_downloads)
        # Off the event loop: it walks the process table (~7 ms) and, on
        # Windows, may sample a performance counter.
        holders = await run_in_threadpool(_engine_holders, state)
        # Whether each child's prompt cache is WORKING, from the collector's
        # last /metrics sweep (D54) -- read from its cache, never scraped
        # here. Null before the first sweep or on an engine without the
        # cached-tokens counter; a fake zero would read as "never hits".
        metrics = state.manager.metrics_snapshot()
        loaded = []
        for instance in status.loaded:
            row = _compact_instance(instance)
            row["prompt_cache"] = throughput.prompt_cache_block(
                metrics.get(instance.model_id), started_at=instance.started_at
            )
            loaded.append(row)
        return {
            "ok": True,
            "version": status.version,
            # The commit this server runs from (D70); `version` is the last
            # release, which a server past its tag still reports.
            "build": build_id(),
            "uptime_s": round(status.uptime_s, 1),
            "gpus": [_compact_gpu(g) for g in status.gpus],
            "loaded": loaded,
            "model_count": status.model_count,
            "queue_depth": status.queue_depth,
            "busy": state.manager.busy_snapshot(),
            "active_downloads": status.active_downloads,
            "draining": status.draining,
            "leases": [
                lease_view(lease, live=state.manager.live_instances(lease))
                for lease in status.leases
            ],
            "engine_tag": status.engine.tag if status.engine is not None else None,
            "engine_variant": status.engine.variant if status.engine is not None else None,
            "system_ram_total_gib": round(status.system_ram_total_bytes / GB, 2),
            "system_ram_used_gib": round(status.system_ram_used_bytes / GB, 2),
            **holders,
        }

    # -- connectivity ------------------------------------------------------

    @_guard
    async def connection_info(prefer: str = "auto") -> dict[str, Any]:
        """Every address this server can be reached on, best first.

        Use this when you want to move an existing connection somewhere better.
        A tailnet (Tailscale) address is returned first because it keeps working
        across network changes; a LAN address is faster but only valid while you
        are on the same network, so ask for ``prefer="lan"`` when you know you
        are local and want the shortest hop.

        Args:
            prefer: ``"auto"`` (tailnet, then LAN, then loopback), ``"lan"`` for
                a direct local address, ``"tailscale"``, or ``"loopback"``.

        Returns the recommended URL plus every alternative, the OpenAI base URL
        for inference, and whether a pairing PIN is required.
        """
        from studioforge.core.netinfo import reachable_urls

        config: Config = state.config
        mcp_path = getattr(getattr(config, "mcp", None), "path", "/mcp")
        scheme = scheme_for(config)
        endpoints = reachable_urls(
            config.server.port, mcp_path, host=config.server.host, scheme=scheme
        )
        api = reachable_urls(config.server.port, "/v1", host=config.server.host, scheme=scheme)

        buckets: dict[str, list[dict[str, str]]] = {"tailscale": [], "lan": [], "loopback": []}
        for entry in endpoints:
            kind = entry["kind"]
            buckets.setdefault("lan" if kind == "bound" else kind, []).append(entry)

        wanted = prefer.strip().lower()
        if wanted in buckets and buckets[wanted]:
            chosen = buckets[wanted][0]
        else:
            chosen = next(
                (e for group in ("tailscale", "lan", "loopback") for e in buckets[group]),
                endpoints[0] if endpoints else {},
            )
            if wanted not in {"auto", ""}:
                # Asked for something we do not have -- a network this host has
                # no address on, or a word that is not one of the three -- so
                # say so rather than silently handing back a different network.
                note = (
                    f"no {wanted} address is available on this host"
                    if wanted in buckets
                    else f"unknown prefer {wanted!r}; use auto, tailscale, lan or loopback"
                )
                return {
                    "ok": True,
                    "recommended": chosen.get("url"),
                    "requested": wanted,
                    "note": note,
                    "endpoints": endpoints,
                    "tailscale": buckets["tailscale"],
                    "lan": buckets["lan"],
                    "loopback": buckets["loopback"],
                }

        mcp_cfg = getattr(config, "mcp", None)
        return {
            "ok": True,
            "recommended": chosen.get("url"),
            "recommended_kind": chosen.get("kind"),
            "endpoints": endpoints,
            "tailscale": buckets["tailscale"],
            "lan": buckets["lan"],
            "loopback": buckets["loopback"],
            "openai_base_urls": [e["url"] for e in api],
            "pin_required": bool(
                getattr(mcp_cfg, "pin_required", False) and getattr(mcp_cfg, "pin", None)
            ),
            "watchdog_port": config.watchdog.port,
            "note": (
                "Tailscale addresses survive network changes; LAN addresses are "
                "faster but only valid on the same network."
            ),
        }

    # -- config ----------------------------------------------------------

    @_guard
    async def get_config() -> dict[str, Any]:
        """Read the effective configuration, with secrets redacted.

        ``server.api_key``, ``mcp.pin`` and ``hf.token`` are never returned in
        full -- only a short fingerprint -- so this is safe to read into a
        transcript. Use it to discover the exact dotted key names that
        ``set_config`` accepts.

        Returns:
            The whole config tree, the path of the file it came from, and the
            list of keys that only take effect after a restart.
        """
        config = state.config
        return {
            "ok": True,
            "config": _redacted_config(config),
            "config_path": str(config.config_path),
            "restart_required_keys": sorted(RESTART_REQUIRED_KEYS),
        }

    @_guard
    async def set_config(updates: dict[str, Any]) -> dict[str, Any]:
        """Change configuration values, validate them, and persist to disk.

        Takes dotted paths exactly as ``get_config`` reports them, for example
        ``{"models.default_ctx": 16384, "planner.headroom_fraction": 0.15}``.
        The whole update is validated as one unit against the real schema: if
        any value is invalid *nothing* is written, so a bad call cannot leave a
        half-applied config behind.

        Most changes apply immediately to the running server. Ports, hosts and
        the data directory cannot -- those are listed in ``restart_required``,
        and you need the watchdog's ``restart_server`` tool (or a manual
        restart) for them to take effect.

        Args:
            updates: Mapping of dotted config path to new value. An unknown key
                is an error, not a silent no-op.

        Returns:
            ``{"ok": true, "updated": [keys], "restart_required": [keys]}``.
        """
        if not isinstance(updates, dict) or not updates:
            raise BadRequestError(
                "updates must be a non-empty object of dotted config paths, e.g. "
                '{"models.default_ctx": 8192}',
                param="updates",
            )
        config: Config = state.config
        # Same validation as PATCH /api/config, bind rule and credential rules
        # included (it used to skip the bind rule entirely).
        await leave_enforce_first(state, updates)
        with CONFIG_EDIT_LOCK:
            previous = saved_dump(config)
            updated = apply_overrides(config, updates, accounts=getattr(state, "accounts", None))
            updated.save()
            changed = sorted(updates)
            needs_restart = sorted(
                {key for key in changed if key in RESTART_REQUIRED_KEYS}
                | set(restart_required_for(previous, updated.to_yaml_dict()))
            )

            # Mutate the shared config in place for what is safe to swap live; every
            # component holds the same Config by reference. One helper with
            # mgmt_routes.set_config, so both surfaces behave the same way.
            from studioforge.config import apply_live

            apply_live(config, updated)

        if await follow_config(state, updates, updated, previous):
            needs_restart = [key for key in needs_restart if key != "broker.mode"]

        log.info("config updated via mcp", keys=changed, restart_required=needs_restart)
        return {
            "ok": True,
            "updated": changed,
            "restart_required": needs_restart,
            "config_path": str(updated.config_path),
        }

    # -- engine updates (D82) ------------------------------------------------

    def _children_on_other_builds(active_tag: str | None) -> list[dict[str, Any]]:
        return [
            {"model_id": inst.model_id, "engine_tag": inst.resolved_engine_tag}
            for inst in state.supervisor.list()
            if inst.resolved_engine_tag and active_tag and inst.resolved_engine_tag != active_tag
        ]

    @_guard
    async def check_updates() -> dict[str, Any]:
        """Is there a newer llama.cpp engine this box can install, and is StudioForge current?

        Read-only; one GitHub listing (cached briefly). Use it when a model fails
        in the engine itself -- a template or parser error, an architecture the
        build cannot load -- to see whether a newer build exists before asking
        for ``update_engine``.

        Returns:
            ``engine``: ``active`` / ``pinned`` tag, ``installed`` tags,
            ``update_channel`` (``stable`` = upstream's blessed build, ``latest``
            = newest build), ``recommended_tag`` and ``update_recommended`` (the
            channel's verdict; what ``update_engine`` installs by default),
            ``latest`` / ``update_available`` (newest installable build),
            ``recommended_variant`` (``source`` means no prebuilt asset fits this
            box, which ``update_engine`` refuses), ``filter_summary``, and
            ``children_on_other_builds`` (loaded models still running another
            build). ``app``: StudioForge's own release check (``configured:
            false`` when no release repo is set -- a source checkout updates by
            git, not here).
        """
        manager = state.engine_manager
        active = manager.active()
        active_tag = active.tag if active else None
        engine: dict[str, Any] = {
            "active": active_tag,
            "pinned": state.config.engine.pinned_tag,
            "installed": [info.tag for info in manager.installed()],
            "update_channel": state.config.engine.update_channel,
            "children_on_other_builds": _children_on_other_builds(active_tag),
        }
        try:
            verdict = await manager.check_update()
        except Exception as exc:  # noqa: BLE001 - a check reports, never fails the call
            engine["error"] = str(exc)
        else:
            for key in (
                "latest",
                "update_available",
                "latest_variant",
                "stable",
                "stable_error",
                "recommended_tag",
                "recommended_variant",
                "update_recommended",
                "filter_summary",
            ):
                engine[key] = verdict.get(key)
        app: dict[str, Any] | None = None
        updater = getattr(state, "updater", None)
        if updater is not None:
            try:
                app = (await updater.check()).to_dict()
            except Exception as exc:  # noqa: BLE001 - same
                app = {"error": str(exc)}
        return {"ok": True, "engine": engine, "app": app}

    @_guard
    async def update_engine(
        tag: str | None = None, activate: bool = False, confirm: bool = False
    ) -> dict[str, Any]:
        """Install a newer llama.cpp engine build, smoke-test it, and optionally switch to it.

        Admin only, and ``confirm=true`` is required. The steps, each reported:

        1. **install** -- download the official ggml-org build ``tag`` (default:
           the channel's ``recommended_tag`` from ``check_updates``) into
           ``engines/``. Prebuilt assets only: a build that would have to be
           compiled from source is refused. The live engine is untouched.
        2. **smoke test** -- a real micro-load on a GPU (a few seconds).
        3. **activate** -- only with ``activate=true`` and a passing smoke test:
           the build becomes the engine for NEW loads and is pinned
           (``engine.pinned_tag``), and every saved ``extra_flags`` is
           re-checked against it (``offenders``).

        Loaded models are never touched: each keeps the build it started with
        until it reloads (``children_on_other_builds``). Undo with
        ``update_engine(tag=<previous>, activate=true, confirm=true)`` -- the
        old build stays installed.

        The two calls you will make::

            update_engine(confirm=True)                 # install + smoke-test the recommended build
            update_engine(tag="b11800", activate=True, confirm=True)

        Args:
            tag: A ``bNNNN`` build tag; omit for the recommended one.
            activate: Switch new loads to it after a passing smoke test.
            confirm: Must be true; this downloads ~600 MB and uses a GPU briefly.

        Returns:
            ``tag``, ``installed`` (variant), ``smoke`` (``ok``, ``result``,
            ``detail``), ``activated``, ``previous`` (the build that was live),
            ``offenders``, ``children_on_other_builds`` and a ``note``.
        """
        if not confirm:
            return _needs_confirmation(
                "install a new engine build",
                "It downloads ~600 MB from GitHub, runs a short GPU smoke test and, with "
                "activate=true, changes the build every new model load uses.",
            )
        manager = state.engine_manager
        before = manager.active()
        previous = before.tag if before else None
        # check_update's verdict already probed the recommended tag's assets.
        probed = False
        if tag is None:
            verdict = await manager.check_update()
            tag = verdict.get("recommended_tag")
            if not tag:
                raise BadRequestError(
                    "no recommended engine build: "
                    + str(verdict.get("stable_error") or verdict.get("filter_summary") or "")
                    + " -- pass tag explicitly (see check_updates)",
                    param="tag",
                )
            if _is_source_build(verdict.get("recommended_variant")):
                raise BadRequestError(
                    f"{tag} has no prebuilt asset for this box; building llama.cpp from "
                    "source is not offered over MCP",
                    param="tag",
                )
            probed = True
        if not re.fullmatch(r"b\d+", str(tag)):
            raise BadRequestError("tag must be an upstream build tag like b11718", param="tag")
        # install() falls back to a git clone + full cmake build when no prebuilt
        # archive fits this box, so an explicit tag is probed first. A prebuilt
        # build already on disk needs no probe (install() reuses it), which
        # keeps the documented undo working without GitHub.
        on_disk = any(
            info.tag == tag and not _is_source_build(info.variant) for info in manager.installed()
        )
        if not (probed or on_disk):
            prebuilt, why = await manager.prebuilt_variant(tag)
            if prebuilt is None:
                raise BadRequestError(
                    f"{tag} has no prebuilt asset for this box ({why or 'no installable asset'}); "
                    "building llama.cpp from source is not offered over MCP",
                    param="tag",
                )
        info = await manager.install(tag, activate=False)
        variant = getattr(info, "variant", None)
        # A source build is variant "source-local" in engines/<tag>-local/, so the
        # tag the build actually lives under is info.tag, not the one asked for.
        installed_tag = getattr(info, "tag", None) or tag
        if _is_source_build(variant):
            raise BadRequestError(
                f"{tag} resolved to a build from source ({installed_tag}); MCP installs and "
                "activates only prebuilt builds, so nothing was activated",
                param="tag",
            )
        tag = installed_tag
        ok, smoke_result, detail = await manager.smoke_check(tag)
        result: dict[str, Any] = {
            "ok": True,
            "tag": tag,
            "installed": variant,
            "smoke": {"ok": ok, "result": smoke_result, "detail": detail},
            "activated": False,
            "previous": previous,
            "offenders": [],
        }
        if activate and ok:
            from studioforge.api.mgmt_routes import (  # noqa: PLC0415 - avoid an import cycle
                ENGINE_ACTIVATE_NOTE,
                _flag_revalidation_sweep,
            )

            await manager.activate(tag)
            with CONFIG_EDIT_LOCK:
                pinned = apply_overrides(state.config, {"engine.pinned_tag": tag})
                pinned.save()
                state.config.engine = pinned.engine
            result["activated"] = True
            result["offenders"] = await _flag_revalidation_sweep(state, tag)
            result["note"] = ENGINE_ACTIVATE_NOTE
            log.info("engine activated via mcp", tag=tag, previous=previous)
        elif activate:
            result["ok"] = False
            result["note"] = "smoke test failed; the build is installed but NOT activated"
        else:
            result["note"] = (
                "installed and smoke-tested, not activated; call again with "
                "activate=true to switch new loads to it"
            )
        result["children_on_other_builds"] = _children_on_other_builds(
            tag if result["activated"] else previous
        )
        return result

    for tool in (
        connection_info,
        list_models,
        model_options,
        model_info,
        plan_load,
        check_loaded_model,
        load_model,
        load_recommended,
        monitor_status,
        set_monitor,
        unload_model,
        pin_model,
        get_model_template,
        set_model_template,
        model_defaults,
        set_model_default,
        verify_model_default,
        reserve_gpus,
        release_gpus,
        renew_lease,
        touch_lease,
        gpu_leases,
        gpu_plan,
        gpu_tenants,
        search_models,
        repo_details,
        download_model,
        list_downloads,
        cancel_download,
        delete_model,
        server_status,
        test_model,
        benchmark_parallel,
        get_config,
        set_config,
        check_updates,
        update_engine,
    ):
        server.add_tool(tool, annotations=annotations_for("gateway", tool.__name__))

    return server


def _jsonable(value: Any) -> Any:
    """Best-effort JSON projection of a foreign object (e.g. a download record).

    The downloader is written by another component and may hand back a pydantic
    model, a dataclass or a plain dict; MCP results must be JSON-serializable
    regardless.
    """
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return dump(mode="json")
    if isinstance(value, dict | list | str | int | float | bool) or value is None:
        return value
    return str(value)


# ---------------------------------------------------------------------------
# Transports
# ---------------------------------------------------------------------------


def mount_management_mcp(app: Any, state: Any, *, path: str = "/mcp") -> None:
    """Mount the management MCP on an existing FastAPI app as streamable HTTP.

    The routes are appended to the parent app's router rather than mounted as a
    sub-application: a Starlette ``Mount`` would put the endpoint at
    ``<path><path>`` (or force a trailing-slash redirect that MCP POSTs do not
    follow cleanly), and it would not run the sub-app's lifespan. Instead the
    streamable-HTTP session manager -- which needs a live task group for the
    whole server lifetime -- is started by wrapping the app's existing lifespan.

    Mounting also means the MCP endpoint sits behind StudioForge's own
    ``AuthMiddleware``, so it uses the same ``server.api_key`` as everything
    else instead of a second credential scheme.
    """
    import contextlib
    from collections.abc import AsyncIterator

    server = build_management_mcp(state)
    host = getattr(getattr(state, "config", None), "server", None)
    bind_host = getattr(host, "host", "0.0.0.0")

    # The SDK's DNS-rebinding guard turns itself on for a loopback bind and would
    # 421 any Host it did not expect (a reverse proxy, `tailscale serve`, a test
    # client). The protection that matters is StudioForge's own Origin allowlist
    # on this path (api/app.py AuthMiddleware): a rebinding page always sends an
    # Origin, and the allowlist refuses it.
    from mcp.server.transport_security import TransportSecuritySettings

    sub_app = server.streamable_http_app(
        streamable_http_path=path,
        host=bind_host,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
    session_manager = server.session_manager

    for route in sub_app.routes:
        app.router.routes.append(route)

    previous = app.router.lifespan_context

    @contextlib.asynccontextmanager
    async def lifespan(scoped_app: Any) -> AsyncIterator[Any]:
        async with session_manager.run(), previous(scoped_app) as maybe_state:
            yield maybe_state

    app.router.lifespan_context = lifespan
    app.state.management_mcp = server
    log.info("management MCP mounted", path=path)


def run_stdio(config_path: Path | None = None) -> None:
    """Run the management MCP over stdio (one client, local, no HTTP).

    This composes a *complete* StudioForge stack in-process -- registry,
    planner, supervisor -- so it can load and unload models on its own. It is
    the "run it from an MCP client config with a command line" shape; the
    always-on server exposes the same tools over HTTP via
    :func:`mount_management_mcp`.

    Logging goes to stderr and the log file only: stdout is the JSON-RPC
    channel, and a single stray print there corrupts the protocol.
    """
    import asyncio

    from studioforge.api.app import build_state
    from studioforge.logging import configure_logging

    config = load_config(config_path, create=True)
    # A guest on studioforge.log: the server owns and rotates it, and this
    # process can live as long as its MCP client does (D69 §15).
    configure_logging(
        config.logging.level,
        json_logs=config.logging.json_logs,
        log_dir=config.logs_dir,
        owner=False,
    )
    state = build_state(config)
    server = build_management_mcp(state)
    asyncio.run(server.run_stdio_async())
