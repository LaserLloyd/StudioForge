"""OpenAI-compatible endpoints.

This is the contract OpenClaw depends on, so behaviour here is deliberately
LM Studio-shaped:

* ``GET /v1/models`` lists every **downloaded** model, loaded or not.
* Naming an unloaded model just-in-time loads it; concurrent requests during
  the load queue rather than error.
* Streaming is passed through byte-for-byte, including the ``data: [DONE]``
  sentinel, because clients parse that framing strictly.

Route handlers stay thin: resolution/loading lives in
:class:`~studioforge.core.manager.ModelManager`, image normalization in
:mod:`studioforge.api.vision`, and the byte plumbing in :func:`_stream_upstream`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from studioforge.api.compat_stream import EventStream, closing
from studioforge.api.holder import routed_serving
from studioforge.api.identity import enforce_autoload, note_serving
from studioforge.api.vision import prepare_messages
from studioforge.core.attribution import attributed_source, client_of
from studioforge.core.harmony import guard_tool_schemas, record_uses_harmony, repair_history
from studioforge.core.model_gate import approx_params_b
from studioforge.core.planner import BUSY_RETRY_AFTER_S
from studioforge.core.priority import normalise_priority
from studioforge.core.usage import begin_upstream, note_failure, note_model
from studioforge.error_catalog import envelope_extras
from studioforge.errors import (
    BadRequestError,
    ModelBusyError,
    ModelNotFoundError,
    NoLoadedModelError,
    StudioForgeError,
    UpstreamError,
)
from studioforge.logging import first_time, get_logger
from studioforge.types import InstanceInfo, ModelRecord

log = get_logger(__name__)

router = APIRouter()

SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    # Nginx/tailscale-serve style proxies buffer SSE unless told not to; a
    # buffered stream looks exactly like a hung model to the client.
    "X-Accel-Buffering": "no",
}


class InFlight:
    """One request in the model's count, taken out exactly once.

    Counted from the moment its model is known to be ready, not from the moment the
    answer starts: whatever yields in between (a task switch, the response headers, the
    engine reading the prompt) is time in which an idle model may be stopped.
    """

    def __init__(self, state: Any, model_id: str, client: str | None) -> None:
        self._supervisor = state.supervisor
        self._model_id = model_id
        self._id = state.supervisor.mark_request_start(model_id, client=client)
        self._ended = False

    def end(self, *, tokens_per_second: float | None = None) -> None:
        if self._ended:
            return
        self._ended = True
        self._supervisor.mark_request_end(
            self._model_id, tokens_per_second=tokens_per_second, request_id=self._id
        )


class EndedStreamingResponse(EventStream):
    """An :class:`EventStream` whose clean-up runs even when its body never does.

    A client that is gone before the first byte leaves the body generator
    unstarted, and the ``finally`` of a generator that never started does not run.
    """

    def __init__(self, content: Any, *, on_end: Callable[[], Awaitable[None]], **kwargs: Any):
        super().__init__(content, **kwargs)
        self._on_end = on_end

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._on_end()


def _app_state(request: Request) -> Any:
    return request.app.state


def _note_client(state: Any, request: Request, model_id: str) -> None:
    """Attribute this inference request to its source (IP or X-SF-Client).

    Counted at admission, refusals included: an unattributed client hammering
    a held endpoint is exactly the caller the rollup exists to name. On
    2026-08-24 identifying one took rig-side netstat and four hours.
    """
    client = getattr(request, "client", None)
    state.manager.note_client(
        host=getattr(client, "host", None),
        label=request.headers.get("x-sf-client"),
        model_id=model_id,
    )


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


async def _wait_for_scan(state: Any) -> None:
    """The middleware already holds requests for the boot scan (D33); this is
    the same wait for a caller that invokes the handler in-process."""
    from studioforge.api.app import SCAN_WAIT_S, wait_for_boot

    await wait_for_boot(state, timeout_s=SCAN_WAIT_S, scan_only=True)


@router.get("/v1/models")
async def list_models(request: Request, loaded: bool = False) -> JSONResponse:
    """Every downloaded model, loaded or not -- LM Studio parity.

    ``?loaded=true`` keeps only the models that are resident and ready (D90);
    the default stays "everything downloaded", which is what LM Studio clients
    expect and what a JIT-loading client needs.
    """
    state = _app_state(request)
    # A client that connects the moment the port answers (OpenClaw reconnects
    # on a timer) must not read an empty library because the boot scan is
    # still running: wait for the index, bounded (D33).
    await _wait_for_scan(state)
    data = state.registry.openai_list()
    # `state` and `loaded_context_length` are additive fields that strict
    # OpenAI clients ignore. Putting them here makes the most-used endpoint
    # authoritative about what is resident, instead of forcing clients to a
    # second endpoint to answer "is anything loaded?".
    arch_memo: dict[Any, Any] = {}
    for entry in data:
        _decorate_openai_entry(state, entry, arch_memo=arch_memo)
    if loaded:
        data = [entry for entry in data if entry["state"] == "loaded"]
    return JSONResponse({"object": "list", "data": data})


def _arch_fields(state: Any, model_id: str, memo: dict[Any, Any] | None) -> dict[str, Any]:
    """``arch_supported`` (+ ``arch_note`` when false) for one entry (D66).

    ``null`` when it cannot be told; a listing never fails on it.
    """
    record = state.registry.get(model_id)
    verdict_of = getattr(state.manager, "arch_verdict", None)
    if record is None or verdict_of is None:
        return {"arch_supported": None}
    try:
        fields: dict[str, Any] = verdict_of(record, memo=memo).fields()
    except Exception as exc:  # noqa: BLE001 - see the docstring
        log.debug("architecture verdict failed", model_id=model_id, error=str(exc))
        return {"arch_supported": None}
    return fields


def _decorate_openai_entry(
    state: Any, entry: dict[str, Any], *, arch_memo: dict[Any, Any] | None = None
) -> None:
    """Overlay what is resident onto one ``openai_dict`` entry, in place.

    One implementation for the list and the single-model endpoint: the same
    model must not read ``loaded`` from ``GET /v1/models`` and have no
    ``state`` at all from ``GET /v1/models/{id}``. ``arch_memo`` shares the D66
    per-build lookups across one list.
    """
    entry["studioforge"].update(_arch_fields(state, entry["id"], arch_memo))
    instance = state.supervisor.get(_serving_id(state, entry["id"]))
    loaded = instance is not None and instance.state == "ready"
    # "loading" is neither: a client that reads not-loaded and issues a
    # second load, or MCP list_models saying loading while this said
    # not-loaded, was the confusion. LM Studio's own vocabulary is
    # loaded/not-loaded; the third value is additive.
    if loaded:
        entry["state"] = "loaded"
    elif instance is not None and instance.state == "loading":
        entry["state"] = "loading"
    else:
        entry["state"] = "not-loaded"
    if loaded and instance is not None and instance.plan is not None:
        plan = instance.plan
        entry["loaded_context_length"] = plan.ctx_size
        # Concurrency, in the vendor block where a strict OpenAI client
        # ignores it. `loaded_context_length` alone is ambiguous once a
        # model runs multiple slots: --ctx-size is the TOTAL across slots
        # (D4), so a client that reads it as "what one conversation gets"
        # is right only at parallel 1. ctx_per_slot says which one it is,
        # and max_parallel says how many streams the load was planned for
        # -- the number a client should match its own concurrency to.
        entry["studioforge"]["ctx_per_slot"] = plan.ctx_per_slot or plan.ctx_size
        entry["studioforge"]["max_parallel"] = plan.max_parallel
        entry["studioforge"]["parallel"] = plan.parallel
        entry["studioforge"]["parallel_limited_by"] = plan.parallel_limited_by
        # Whether the slots share one KV pool (D72) -- the launch's own answer
        # when the argv has been read, else the plan's. With it and
        # `parallel`, a client can tell "two slots, each with its own cache"
        # (a background request cannot evict the chat's prompt) from one slot.
        entry["studioforge"]["kv_unified"] = (
            instance.effective.kv_unified
            if instance.effective is not None
            else bool(plan.kv_unified)
        )
        # The tier this instance was loaded at (D46): 1 active chat, 2
        # dispatched agent, 3 background. A client that meets a 503
        # `priority_hold` reads it to see which side of the hold it is on.
        # Loaded models only -- an unloaded row's tier is a prediction, and
        # GET /api/models is where that soft answer belongs.
        entry["studioforge"]["priority"] = instance.priority
        # What the child was REALLY launched with (D54), the compact subset:
        # an OpenAI client that reads `settings.cache_reuse: null` elsewhere
        # sees here, on the row it already fetches, that the prompt cache is
        # on. Null until the spawn has built its argv; absent when not loaded.
        entry["studioforge"]["effective"] = (
            instance.effective.compact() if instance.effective is not None else None
        )
    entry["studioforge"]["state"] = entry["state"]
    _decorate_router_vocabulary(state, entry, instance)


def architecture_modalities(record: ModelRecord | None) -> dict[str, list[str]]:
    """llama-server's ``architecture`` object: what a model takes in and gives out.

    Derived from the registry record (no load, no file read): ``image`` when the
    model has vision, ``text`` always -- the README's own fallback when the GGUF
    metadata is unavailable.
    """
    inputs = ["text"]
    if record is not None and record.capabilities.vision:
        inputs.append("image")
    return {"input_modalities": inputs, "output_modalities": ["text"]}


def _decorate_router_vocabulary(state: Any, entry: dict[str, Any], instance: Any) -> None:
    """The llama-server router fields on a ``/v1/models`` entry (D90), additive.

    ``status.value`` is the standard state vocabulary (``unloaded|loading|loaded``);
    top-level ``state`` (``not-loaded`` spelling) and ``studioforge.state`` stay as
    deprecated aliases with the same meaning. ``meta`` is llama-server's own block
    (``n_vocab``, ``n_ctx_train``, ``n_embd``, ``n_params``, ``size``) from the GGUF
    header the registry already parsed; ``studioforge.loaded_instances`` and
    ``max_context_length`` are LM Studio's per-model fields.
    """
    value = {"loaded": "loaded", "loading": "loading"}.get(entry["state"], "unloaded")
    status: dict[str, Any] = {"value": value}
    args = getattr(instance, "launch_args", None) if instance is not None else None
    if value != "unloaded" and args:
        status["args"] = list(args)
    entry["status"] = status
    record = state.registry.get(entry["id"])
    entry["architecture"] = architecture_modalities(record)
    meta = getattr(record, "meta", None)
    studio = entry["studioforge"]
    studio["max_context_length"] = meta.n_ctx_train if meta is not None else None
    if meta is not None:
        block = {
            "n_vocab": meta.n_vocab,
            "n_ctx_train": meta.n_ctx_train,
            "n_embd": meta.n_embd,
            "n_params": meta.param_count,
            "size": record.size_bytes if record is not None else None,
        }
        entry["meta"] = {k: v for k, v in block.items() if v}
    instances: list[dict[str, Any]] = []
    if value == "loaded" and instance is not None:
        instances.append(_loaded_instance_row(state, instance))
    if record is not None and not getattr(record, "ephemeral", False):
        # D91: the base's entry lists every loaded instance of the model -- its
        # own and each lease's copy -- in LM Studio's loaded_instances shape.
        instances.extend(_copies_loaded(state, record.id))
    studio["loaded_instances"] = instances
    if record is not None and getattr(record, "ephemeral", False):
        found = state.manager.instance_of(record.id)
        lease = found[0] if found is not None else None
        studio["ephemeral"] = True
        studio["lease_id"] = lease.id if lease is not None else record.lease_id
        studio["holder"] = lease.holder if lease is not None else None
        studio["devices"] = list(record.settings.device_override or [])


def _lease_of(state: Any, model_id: str) -> Any:
    """The lease holding ``model_id`` -- the one that created it, or one that names it."""
    manager = state.manager
    found = manager.instance_of(model_id) if hasattr(manager, "instance_of") else None
    if found is not None:
        return found[0]
    leases = getattr(manager, "leases", None)
    return leases.for_model(model_id) if leases is not None and len(leases) else None


def _loaded_instance_row(state: Any, instance: Any) -> dict[str, Any]:
    """One ``loaded_instances[]`` row: LM Studio's shape plus where and whose (D91)."""
    plan = instance.plan
    config: dict[str, Any] = {}
    if plan is not None:
        config = {"context_length": plan.ctx_size, "parallel": plan.parallel}
    lease = _lease_of(state, instance.model_id)
    record = state.registry.get(instance.model_id)
    return {
        "id": instance.model_id,
        "config": config,
        "context_length": plan.ctx_size if plan is not None else None,
        "devices": list(plan.devices) if plan is not None else [],
        "parallel": plan.parallel if plan is not None else None,
        "lease_id": lease.id if lease is not None else None,
        "holder": lease.holder if lease is not None else None,
        "ephemeral": bool(getattr(record, "ephemeral", False)),
    }


def _copies_loaded(state: Any, base_id: str) -> list[dict[str, Any]]:
    """``loaded_instances`` rows for the loaded lease copies of ``base_id`` (D91)."""
    rows: list[dict[str, Any]] = []
    for instance in state.supervisor.list():
        if instance.state != "ready" or instance.model_id == base_id:
            continue
        record = state.registry.get(instance.model_id)
        if record is None or not getattr(record, "ephemeral", False):
            continue
        if record.base_model_id != base_id:
            continue
        rows.append(_loaded_instance_row(state, instance))
    return rows


def _serving_id(state: Any, model_id: str) -> str:
    """The instance key that serves ``model_id``.

    Differs from ``model_id`` only for preset-only virtual models, which share
    their base's instance; reporting those as loaded whenever the base is
    loaded is what makes `state` truthful for them.
    """
    record = state.registry.get(model_id)
    if record is None:
        return model_id
    return str(state.manager.serving_record(record).id)


@router.get("/v1/models/{model_id:path}")
async def retrieve_model(model_id: str, request: Request) -> JSONResponse:
    state = _app_state(request)
    record = state.registry.resolve(model_id)
    if record is None:
        raise ModelNotFoundError(model_id, known=state.registry.known_ids())
    entry = record.openai_dict()
    _decorate_openai_entry(state, entry)
    return JSONResponse(entry)


# ---------------------------------------------------------------------------
# Chat completions
# ---------------------------------------------------------------------------


@router.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Any:
    """Chat completions, with every check done *before* the first byte.

    Ordering matters. Resolution and validation run against the registry
    record, which needs no load, so a bad request still gets a real 4xx status
    instead of an error frame buried in a 200 SSE stream -- clients handle the
    former and routinely mishandle the latter. Only the load itself is deferred
    into the stream, where it is covered by keep-alives.

    Two additive body fields are consumed here and never forwarded upstream:
    LM Studio's ``ttl`` (seconds of idle life for a JIT-loaded model), and
    ``priority`` -- this request's load tier (D46's vocabulary): ``1`` the
    model a person is actively chatting with, ``2`` a dispatched agent, ``3``
    (or omitted) background. Anything else is a 400 naming the parameter, so a
    typo cannot quietly demote a chat turn.

    A request's tier gates **its own admission** -- a tier-1 turn is let
    through a hold that would 503 a background turn for the same model, and
    admission reads the requested tier verbatim -- and it tiers the
    just-in-time load it triggers, so that load jumps the queue and may
    displace idle worse-tier models.

    What it cannot do is **demote**. The load runs at the better of the
    requested tier and the model's standing one (the memo of its last explicit
    load, else ``settings.priority``), so a background turn naming
    ``priority: 3`` against the model a person is chatting with loads it at the
    chat tier, not below it. Nor does it re-tier a model that is already
    running: a bot naming ``priority: 1`` cannot promote the instance a
    person's chat is sharing, and the tier a resident carries stays what
    loaded it. The standing default lives in the model's ``settings.priority``
    (D48); this field is per-turn and remembers nothing.

    **Break for old clients (D48).** Before this field existed an unknown
    ``priority`` in the body was forwarded to llama-server and ignored. It is
    now validated and consumed: anything outside 1, 2 and 3 is a 400 naming the
    parameter, ``true`` included. A client that was sending some other
    ``priority`` -- a float, a string, a 0-based scale -- stops working loudly
    rather than being silently demoted to background.
    """
    body = await _json_body(request)
    prepared = await prepare_chat(request, body)
    state = prepared.state
    serving = prepared.serving
    payload = prepared.payload
    priority = prepared.priority
    client = prepared.client

    if payload.get("stream"):
        admit_stream(prepared)
        # Load inside the stream so a multi-minute cold start is covered by
        # keep-alive comments rather than silence.
        return EventStream(
            chat_stream(prepared, route="/v1/chat/completions"),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )

    await state.manager.ensure_loaded(
        serving.id, source=attributed_source("jit:/v1/chat/completions", client), priority=priority
    )
    _apply_ttl_override(state, serving.id, prepared.ttl_override)
    return await while_connected(
        request, _forward(state, serving, "/v1/chat/completions", payload, client=client)
    )


@dataclass
class PreparedChat:
    """A chat request that passed every check that needs no load.

    Shared by ``/v1/chat/completions`` and the translated front doors
    (``/v1/messages``, ``/v1/responses``): they must resolve, validate, tier,
    attribute and TTL a request identically, so there is exactly one
    implementation of "what happens before the load".
    """

    request: Request
    state: Any
    record: ModelRecord
    serving: ModelRecord
    payload: dict[str, Any]
    ttl_override: int | None
    priority: int | None
    client: str | None


async def prepare_chat(request: Request, body: dict[str, Any]) -> PreparedChat:
    """Resolve and validate an OpenAI chat body WITHOUT loading anything.

    The front half of :func:`chat_completions`, unchanged: see that docstring
    for the ordering argument (a bad request must be a real 4xx).
    """
    state = _app_state(request)
    model_name = _resolve_loaded_alias(state, _require_model(body, state.config), want="chat")

    # Resolve WITHOUT loading, so validation can happen up front.
    record = _resolve_or_404(state, model_name)
    payload = dict(body)

    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadRequestError("'messages' must be a non-empty array", param="messages")
    if any(not isinstance(message, dict) for message in messages):
        # Otherwise the first `.get` inside prepare_messages raises
        # AttributeError and a plainly malformed request comes back as a 500.
        raise BadRequestError(
            "every element of 'messages' must be an object with 'role' and 'content'",
            param="messages",
        )

    prepared, _stats = await prepare_messages(
        messages, record=record, config=state.config, client=state.client
    )
    payload["messages"] = prepared
    payload["model"] = record.id
    lease_ids = _pop_lease_id(payload)

    _validate_tools(payload)
    _validate_response_format(payload)
    _normalize_sampler_aliases(payload)
    ttl_override = _pop_ttl(payload)
    priority = _pop_priority(payload)
    # After alias normalization, so a client's `repetition_penalty` counts as
    # an explicit choice that blocks the preset's repeat_penalty default.
    if record.preset is not None:
        record.preset.apply_to_payload(payload, chat=True)
    # A preset-only virtual model is served by its base's instance; everything
    # from here down (load, URL, request accounting) keys off `serving`. D91: a
    # base id from a caller holding its own instance of it is routed there.
    serving = routed_serving(state, request, record, lease_ids=lease_ids)
    note_serving(serving.id)
    enforce_autoload(request, state, serving.id)
    _note_client(state, request, serving.id)
    # The X-SF-Client label (else the peer address) rides on the load's
    # ``source`` and on the in-flight record for this request (D70).
    client = client_of(request)
    _repair_for_template(payload, serving, client)
    return PreparedChat(request, state, record, serving, payload, ttl_override, priority, client)


def _repair_for_template(payload: dict[str, Any], serving: ModelRecord, client: str | None) -> None:
    """Fix the two request shapes that crash a chat template or its parser (D82).

    * An ``array`` tool parameter with no ``items`` gets ``items: {}`` -- the
      same schema; without it a template's ``param_spec['items']`` resolves to
      Jinja's built-in ``items`` method and the render dies (a 500 before any
      token, every tool request of gpt-oss's template).
    * For a harmony model (gpt-oss), assistant history that still carries
      harmony channel markup is cut back to the answer: that markup, sent back
      as history, is what makes the engine's gpt-oss parser 500 a few turns
      into a chat.

    Both are logged once per (model, client) at INFO, then at DEBUG.
    """
    tools, added = guard_tool_schemas(payload.get("tools"))
    if added:
        payload["tools"] = tools
        emit = log.info if first_time("tool_items_guard", f"{serving.id}|{client}") else log.debug
        emit("array tool parameters given items", model_id=serving.id, schemas=added, client=client)
    if record_uses_harmony(serving):
        messages, repaired = repair_history(payload["messages"])
        if repaired:
            payload["messages"] = messages
            emit = log.info if first_time("harmony_repair", f"{serving.id}|{client}") else log.debug
            emit(
                "harmony markup removed from assistant history",
                model_id=serving.id,
                messages=repaired,
                client=client,
            )


def admit_stream(prepared: PreparedChat) -> None:
    """The refusals that must be a real HTTP status BEFORE a 200 SSE begins."""
    state, serving, priority = prepared.state, prepared.serving, prepared.priority
    # D66 first: a build that cannot load this architecture is a certain,
    # permanent refusal -- a real HTTP 400 before the 200, never an error
    # frame, and never behind a 503 that invites a retry.
    state.manager.arch_check(serving.id)
    # The D46 hold check runs BEFORE the 200 and the SSE stream begin: a
    # held request must be a real HTTP 503 with Retry-After, not an
    # in-band error frame most clients treat as fatal. ensure_loaded
    # repeats the check inside the stream as the backstop.
    state.manager.admission_check(serving.id, priority=priority)
    # Same argument for a GPU lease (D53): when the cards this model would
    # need are all leased away and it is not already serving, that is a
    # real HTTP 507 with Retry-After, not an SSE frame inside a 200. Only
    # the certain cases refuse here; the in-stream backstop below still
    # catches everything else.
    state.manager.lease_check(serving.id)


def chat_stream(prepared: PreparedChat, *, route: str) -> AsyncIterator[bytes]:
    """The upstream chat SSE (OpenAI framing), JIT-loading inside the stream.

    ``route`` is the front door's own path, used only for the load's ``source``.
    """
    return _stream_with_jit_load(
        prepared.state,
        prepared.serving,
        prepared.payload,
        prepared.ttl_override,
        prepared.priority,
        client=prepared.client,
        route=route,
    )


async def chat_json(prepared: PreparedChat, *, route: str) -> dict[str, Any]:
    """Run a non-streamed chat to completion; return the OpenAI response dict."""
    state, serving = prepared.state, prepared.serving
    await state.manager.ensure_loaded(
        serving.id,
        source=attributed_source(f"jit:{route}", prepared.client),
        priority=prepared.priority,
    )
    _apply_ttl_override(state, serving.id, prepared.ttl_override)
    response = await while_connected(
        prepared.request,
        _forward(state, serving, "/v1/chat/completions", prepared.payload, client=prepared.client),
    )
    data = json.loads(bytes(response.body)) if isinstance(response, JSONResponse) else response
    if not isinstance(data, dict):
        raise UpstreamError(f"llama-server for '{serving.id}' returned a non-object reply")
    return data


def _resolve_or_404(state: Any, name: str) -> ModelRecord:
    record = state.registry.resolve(name)
    if record is None:
        # D91: an instance id with no instance behind it -- released with its
        # lease, or a <model>:<n> nobody created -- is its own 404, and never a
        # just-in-time load on the default ladder.
        gone = getattr(state.manager, "instance_gone_error", None)
        error = gone(name) if gone is not None else None
        if error is not None:
            raise error
        raise ModelNotFoundError(name, known=state.registry.known_ids())
    note_model(record.id)
    return record


def _pop_lease_id(payload: dict[str, Any]) -> list[str]:
    """Take a body ``lease_id`` out of a payload bound for the engine (D91: it names the caller)."""
    value = payload.pop("lease_id", None)
    return [value] if isinstance(value, str) and value.strip() else []


async def _stream_with_jit_load(
    state: Any,
    record: ModelRecord,
    payload: dict[str, Any],
    ttl_override: int | None,
    priority: int | None = None,
    client: str | None = None,
    route: str = "/v1/chat/completions",
) -> AsyncIterator[bytes]:
    """Emit SSE keep-alives while a model loads, then proxy the real stream.

    A cold load of a large model takes minutes. Without this the socket is
    silent for that whole time and a client's read timeout fires on a load that
    is progressing perfectly well -- one of the most common ways a local LLM
    server looks broken when it is not. ``:`` comment lines are valid SSE that
    every compliant parser ignores.

    ``priority`` is the request's own tier (D48), forwarded so the load this
    turn triggers is queued and placed at that tier. It gates the load, not the
    resident: a model already serving is never re-tiered from here.

    ``client`` is the request's attribution (D70): it rides on the load's
    ``source`` and on the in-flight record of the stream that follows.
    """
    held: InFlight | None = None
    gone = False

    async def load() -> None:
        nonlocal held
        await state.manager.ensure_loaded(
            record.id,
            source=attributed_source(f"jit:{route}", client),
            priority=priority,
        )
        # In the step that ends the load. The next load behind the gate runs before
        # this stream does, and would find an idle model to evict.
        if not gone:
            held = InFlight(state, record.id, client)

    loader = asyncio.ensure_future(load())
    # If the client disconnects mid-load this generator is closed while the task
    # is still running. The load is deliberately NOT cancelled -- the model will
    # finish loading and then idle-unload on its TTL, which is much cheaper than
    # abandoning a half-started child process. But an unobserved task exception
    # would surface as an "exception was never retrieved" warning at GC time, so
    # attach a consumer for that case.
    loader.add_done_callback(_consume_load_exception)
    interval = state.config.gateway.stream_keepalive_interval_s
    waited = 0.0
    try:
        while True:
            done, _ = await asyncio.wait({loader}, timeout=interval)
            if done:
                break
            waited += interval
            yield f": loading {record.id} ({waited:.0f}s)\n\n".encode()
        await loader
    except StudioForgeError as exc:
        note_failure()
        log.warning(
            "jit load failed mid-stream",
            model_id=record.id,
            error=exc.message,
            code=exc.code or "model_load_failed",
        )
        # The backstop for what lease_check could not decide before the 200.
        # The keep-alives have already committed the status, so the error
        # travels as the terminal frame -- the HTTP envelope itself, plus a
        # top-level retry_after_s when the error knows the wait -- and then
        # [DONE], so a client can tell "the load failed, here is why" from a
        # dropped socket (D64, CR-4).
        yield _sse_error_frame(exc, default_code="model_load_failed")
        yield b"data: [DONE]\n\n"
        return
    except Exception:  # noqa: BLE001 - a stream must end with a frame, not a cut
        # D55: an unhandled exception's text is written for the operator, not
        # for a caller -- it goes to the log under a reference the frame quotes.
        import uuid

        note_failure()
        ref = uuid.uuid4().hex[:8]
        log.exception("unexpected jit load failure", model_id=record.id, ref=ref)
        yield _sse_error(
            f"failed to load '{record.id}': internal error. Quote ref={ref} -- the full "
            f"detail is in the server log.",
            code="model_load_failed",
            details={"ref": ref},
        )
        yield b"data: [DONE]\n\n"
        return
    except BaseException:
        # The client went away: nobody is left to count this request out.
        gone = True
        if held is not None:
            held.end()
        raise

    _apply_ttl_override(state, record.id, ttl_override)
    base = state.supervisor.base_url(record.id)
    if base is None:
        if held is not None:
            held.end()
        note_failure()
        released = _released_error(state, record.id)
        if released is not None:
            yield _sse_error_frame(released, default_code="instance_released")
        else:
            yield _sse_error(f"model '{record.id}' is not serving", code="upstream_error")
        yield b"data: [DONE]\n\n"
        return

    started = time.perf_counter()
    async with closing(
        _stream_upstream(
            state,
            record,
            f"{base}/v1/chat/completions",
            payload,
            started,
            client=client,
            held=held,
        )
    ) as upstream:
        async for chunk in upstream:
            yield chunk


def _released_error(state: Any, model_id: str) -> StudioForgeError | None:
    """``410 instance_released`` when ``model_id`` is a lease instance that just ended (D91)."""
    finder = getattr(getattr(state, "manager", None), "instance_released_error", None)
    return finder(model_id) if finder is not None else None


def _consume_load_exception(task: asyncio.Task[Any]) -> None:
    """Observe a detached load task's exception so it is not reported at GC."""
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        log.warning("background load failed after client disconnect", error=str(exc))


@router.post("/v1/completions")
async def completions(request: Request) -> Any:
    """Legacy text completions -- the same JIT loading as chat completions.

    Takes the same two additive body fields, consumed here and never forwarded
    upstream: ``ttl`` (idle seconds for a JIT-loaded model) and ``priority``,
    this request's load tier -- ``1`` an active chat, ``2`` a dispatched agent,
    ``3`` (or omitted) background. Anything else is a 400 naming the parameter.
    The tier gates this request's own admission (read verbatim) and tiers the
    load it triggers, but it cannot demote: the load runs at the better of this
    tier and the model's standing one (memo, else ``settings.priority``). It
    never re-tiers a model that is already running.
    """
    state = _app_state(request)
    body = await _json_body(request)
    model_name = _resolve_loaded_alias(state, _require_model(body, state.config), want="chat")
    record = _resolve_or_404(state, model_name)
    payload = dict(body)
    payload["model"] = record.id
    if "prompt" not in payload:
        raise BadRequestError("'prompt' is required", param="prompt")
    _normalize_sampler_aliases(payload)
    ttl_override = _pop_ttl(payload)
    priority = _pop_priority(payload)
    lease_ids = _pop_lease_id(payload)
    if record.preset is not None:
        # Sampler defaults only: there are no messages to carry a system prompt.
        record.preset.apply_to_payload(payload, chat=False)
    serving = routed_serving(state, request, record, lease_ids=lease_ids)
    enforce_autoload(request, state, serving.id)
    _note_client(state, request, serving.id)
    client = client_of(request)
    await state.manager.ensure_loaded(
        serving.id, source=attributed_source("jit:/v1/completions", client), priority=priority
    )
    _apply_ttl_override(state, serving.id, ttl_override)
    return await while_connected(
        request, _forward(state, serving, "/v1/completions", payload, client=client)
    )


@router.post("/v1/embeddings")
async def embeddings(request: Request) -> Any:
    """Embeddings. ``ttl`` and ``priority`` are **not** consumed here --
    chat/completions only; an unknown field is forwarded to the engine, which
    ignores it -- so give an embedding model a standing tier through its
    settings instead."""
    state = _app_state(request)
    body = await _json_body(request)
    model_name = _resolve_loaded_alias(state, _require_model(body, state.config), want="embedding")
    # Resolve without loading: a guaranteed-400 request must never trigger a
    # multi-minute load that could also evict resident models first.
    record = _resolve_or_404(state, model_name)
    if record.kind != "embedding" and not record.capabilities.embedding:
        # llama-server only exposes /v1/embeddings on an instance launched with
        # --embedding, so this would otherwise fail confusingly upstream.
        raise BadRequestError(
            f"Model '{record.id}' is not an embedding model. Embedding models are "
            f"launched with a dedicated instance; pick a model whose capabilities "
            f"include 'embedding'.",
            code="not_an_embedding_model",
            param="model",
        )
    payload = dict(body)
    payload["model"] = record.id
    if "input" not in payload:
        raise BadRequestError("'input' is required", param="input")
    serving = routed_serving(state, request, record, lease_ids=_pop_lease_id(payload))
    enforce_autoload(request, state, serving.id)
    _note_client(state, request, serving.id)
    client = client_of(request)
    await state.manager.ensure_loaded(
        serving.id, source=attributed_source("jit:/v1/embeddings", client)
    )
    return await while_connected(
        request, _forward(state, serving, "/v1/embeddings", payload, client=client)
    )


@router.post("/v1/rerank")
async def rerank(request: Request) -> Any:
    """Rerank. ``ttl`` and ``priority`` are **not** consumed here --
    chat/completions only; an unknown field is forwarded to the engine, which
    ignores it -- so set a standing tier in the model's settings instead."""
    state = _app_state(request)
    body = await _json_body(request)
    model_name = _resolve_loaded_alias(state, _require_model(body, state.config), want="rerank")
    record = _resolve_or_404(state, model_name)
    payload = dict(body)
    payload["model"] = record.id
    serving = routed_serving(state, request, record, lease_ids=_pop_lease_id(payload))
    enforce_autoload(request, state, serving.id)
    _note_client(state, request, serving.id)
    client = client_of(request)
    await state.manager.ensure_loaded(
        serving.id, source=attributed_source("jit:/v1/rerank", client)
    )
    return await while_connected(
        request, _forward(state, serving, "/v1/rerank", payload, client=client)
    )


@router.post("/v1/tokenize")
async def tokenize(request: Request) -> Any:
    """Tokenize. ``ttl`` and ``priority`` are **not** consumed here --
    chat/completions only; an unknown field is forwarded to the engine, which
    ignores it -- so set a standing tier in the model's settings instead."""
    state = _app_state(request)
    body = await _json_body(request)
    model_name = _resolve_loaded_alias(state, _require_model(body, state.config), want="chat")
    record = _resolve_or_404(state, model_name)
    payload = dict(body)
    serving = routed_serving(state, request, record, lease_ids=_pop_lease_id(payload))
    enforce_autoload(request, state, serving.id)
    _note_client(state, request, serving.id)
    client = client_of(request)
    await state.manager.ensure_loaded(
        serving.id, source=attributed_source("jit:/v1/tokenize", client)
    )
    return await while_connected(
        request, _forward(state, serving, "/tokenize", payload, client=client)
    )


# ---------------------------------------------------------------------------
# Request helpers
# ---------------------------------------------------------------------------


async def _json_body(request: Request) -> dict[str, Any]:
    try:
        body = await request.json()
    except Exception as exc:
        raise BadRequestError(f"request body is not valid JSON: {exc}") from exc
    if not isinstance(body, dict):
        raise BadRequestError("request body must be a JSON object")
    return body


#: Names clients send meaning "whatever this server serves". LM Studio clients
#: fall back to the literal "local-model", so 404-ing it breaks them needlessly.
DEFAULT_MODEL_ALIASES = frozenset({"local-model", "default", "auto", "current"})


def _require_model(body: dict[str, Any], config: Any = None) -> str:
    """Resolve the request's model name, honouring the configured default.

    A missing ``model``, or one of :data:`DEFAULT_MODEL_ALIASES`, resolves to
    ``models.default_model`` when it is set. That is what makes "just point
    OpenClaw at it and go" work without the client naming a model.
    """
    model = body.get("model")
    name = model.strip() if isinstance(model, str) else ""
    default = getattr(getattr(config, "models", None), "default_model", None)

    if not name or name.lower() in DEFAULT_MODEL_ALIASES:
        if default:
            return str(default)
        if not name:
            raise BadRequestError(
                "'model' is required. Set models.default_model in config.yaml to "
                "serve a model when the client does not name one.",
                param="model",
            )
        raise BadRequestError(
            f"'{name}' means 'use the server default', but models.default_model "
            f"is not set in config.yaml.",
            param="model",
            code="no_default_model",
        )
    return name


#: Second alias, resolved against LIVE server state rather than the static
#: config default above -- so it is a separate step, applied AFTER
#: :func:`_require_model` and BEFORE :func:`_resolve_or_404` at every call
#: site, not a member of :data:`DEFAULT_MODEL_ALIASES` (which only ever needs
#: ``config``). Case-insensitive, like the aliases above.
LOADED_MODEL_ALIAS = "loaded"


def _serves_want(record: ModelRecord | None, want: str) -> bool:
    """Can ``record`` serve a ``want``-kind request?

    ``None`` -- an instance whose registry row has gone missing -- is never a
    yes: :func:`_resolve_or_404` goes through ``registry.resolve``, which reads
    the same dict ``registry.get`` just missed and only adds an alias lookup an
    instance id can never hit, so naming such a record would fail the very next
    call. ``"embedding"`` accepts ``capabilities.embedding`` as well as the kind
    itself, exactly the negation of the guard :func:`embeddings` applies to a
    model a client named itself (D52). An unrecognised ``want`` matches nothing:
    every call site passes one of the three below, and a fourth one arriving
    later should select no model rather than any model.
    """
    if record is None:
        return False
    if want == "chat":
        return record.kind == "chat"
    if want == "embedding":
        return record.kind == "embedding" or record.capabilities.embedding
    if want == "rerank":
        return record.kind == "rerank"
    return False


def _loading_instance_for(state: Any, *, want: str) -> InstanceInfo | None:
    """A ``want``-kind instance the supervisor is in the middle of loading.

    The one case where "nothing is resident" IS transient (D58): a JIT load
    started by some other request can take minutes, and for that window a
    ``loaded`` caller should be told to wait rather than told to load a model
    somebody is already loading.
    """
    for instance in state.supervisor.list():
        if instance.state != "loading":
            continue
        if _serves_want(state.registry.get(instance.model_id), want):
            return instance
    return None


def _largest_ready_instance(state: Any, *, want: str) -> InstanceInfo | None:
    """The resident instance :func:`_resolve_loaded_alias` should pick for ``want``.

    Candidates, in order:

    1. The supervisor reports ``state == "ready"`` (a "loading" instance has
       no proven capacity yet, and "stopped"/"failed"/"unloading" cannot serve
       at all).
    2. ``instance.plan is not None`` -- a plan is what makes ``ctx_total``
       below meaningful, and every ready instance has one.
    3. ``state.registry.get(instance.model_id)`` returns a record. An instance
       with no registry row is excluded here rather than picked and 404'd
       later: :func:`_resolve_or_404` goes through ``registry.resolve``, which
       reads the same dict ``registry.get`` just missed and only adds an alias
       lookup an instance id can never hit -- so returning such an instance's
       id would fail the very next call.
    4. The record's kind matches what ``want`` needs: ``"chat"`` requires
       ``record.kind == "chat"``; ``"embedding"`` requires
       ``record.kind == "embedding" or record.capabilities.embedding`` --
       exactly the negation of the guard the embeddings route applies to a
       *named* model at :func:`embeddings` (D52), here selecting instead of
       rejecting; ``"rerank"`` requires ``record.kind == "rerank"``. Any other
       ``want`` matches nothing -- every call site below passes one of the
       three above.

    Among the survivors, "largest" is
    :func:`~studioforge.core.model_gate.approx_params_b` -- D52's own sizing
    (metadata, then the model id's name tokens, then an estimate from file
    size), reused rather than re-derived here so the gate, the catalog and
    this alias can never report a different "biggest resident" for the same
    rig. The record is passed, never ``instance.model_id``: filter step 3
    already guarantees one exists, so there is no "unsized because the
    registry row is missing" case to fall back from. Ties break on the load's
    context total (``LoadPlan.ctx_total``, i.e. ``ctx_per_slot * parallel``:
    what actually reached ``--ctx-size``), the other number
    :func:`_decorate_openai_entry` already surfaces for a resident instance.
    Returns ``None`` when no instance qualifies.
    """
    best: InstanceInfo | None = None
    best_key: tuple[float, int] = (-1.0, -1)
    for instance in state.supervisor.list():
        if instance.state != "ready" or instance.plan is None:
            continue
        record = state.registry.get(instance.model_id)
        if record is None or not _serves_want(record, want):
            continue
        total_b, _active_b, _source = approx_params_b(record)
        key = (total_b or 0.0, instance.plan.ctx_total)
        if key > best_key:
            best_key, best = key, instance
    return best


def _resolve_loaded_alias(state: Any, name: str, *, want: str) -> str:
    """Turn the ``loaded`` alias (D58) into a real model id of the right kind.

    Anything else passes through unchanged, including every name
    :func:`_require_model` already resolved -- this only ever recognises the
    literal word ``loaded``, case-insensitively, exactly like the aliases in
    :data:`DEFAULT_MODEL_ALIASES` are matched. Deliberately request-side only:
    it never touches the registry's alias table, so ``GET /v1/models`` is
    never asked to carry a synthetic ``loaded`` entry.

    ``want`` is required, not defaulted: it says which kind of instance
    :func:`_largest_ready_instance` may return, and a route that forgot to
    pass it should fail to import, not silently accept whatever the caller
    happens to be resident.
    """
    if name.strip().lower() != LOADED_MODEL_ALIAS:
        return name
    instance = _largest_ready_instance(state, want=want)
    if instance is None:
        loading = _loading_instance_for(state, want=want)
        if loading is not None:
            # Transient after all: a load of the right kind is already in
            # flight, so this is the "wait" that `no_loaded_model` is careful
            # not to claim. `model_busy` is already in the retry-safe set
            # OPENCLAW-RIG.md enumerates, and the manager raises it for an
            # in-flight load too, so no new code enters that contract.
            raise ModelBusyError(
                f"'loaded' wants the largest resident {want} model, and "
                f"'{loading.model_id}' is still loading. Retry shortly, or name "
                f"a model explicitly.",
                details={"loading": loading.model_id, "retry_after_s": BUSY_RETRY_AFTER_S},
            )
        raise NoLoadedModelError(want)
    return instance.model_id


def _normalize_sampler_aliases(payload: dict[str, Any]) -> None:
    """Accept both spellings of the repetition penalty.

    llama.cpp calls it ``repeat_penalty``; HuggingFace-flavoured clients send
    ``repetition_penalty``. LM Studio accepts only the former and *silently
    ignores* the latter, which makes a sampler look broken with no error at
    all. Translating instead of ignoring is strictly better.
    """
    if "repetition_penalty" in payload and "repeat_penalty" not in payload:
        payload["repeat_penalty"] = payload.pop("repetition_penalty")


def _pop_ttl(payload: dict[str, Any]) -> int | None:
    """Take LM Studio's request-level ``ttl`` out of the upstream payload.

    LM Studio lets a client attach a TTL to a chat request so JIT-loaded models
    self-evict. llama-server does not know the field, so it is consumed here
    and applied to our own idle timer instead of being forwarded.

    Anything that is not a positive number of seconds is *no override*. In
    particular ``0`` -- and a negative or sub-second value, which ``int``
    rounds to it -- is the wire form of **pinned** everywhere (the sweeper
    never idle-unloads it, the planner excludes it from every eviction ladder,
    a lease refuses it), and pinning is a box change behind the D32 gate. A
    request may shorten the idle timer, or lengthen it up to its tier's
    ceiling (:func:`_apply_ttl_override`, D61); it may not pin, which is
    the mirror of D41 item 4: it may not unpin either. Returning ``None``
    rather than clamping keeps to what the docs promise ("the idle timer
    resets to it") instead of inventing a remote "unload as soon as idle".
    """
    if "ttl" not in payload:
        return None
    raw = payload.pop("ttl")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    seconds = int(raw)
    return seconds if seconds > 0 else None


def _pop_priority(payload: dict[str, Any]) -> int | None:
    """Take the request's ``priority`` tier out of the upstream payload (D48).

    llama-server does not know the field, so it is consumed here exactly like
    ``ttl``: forwarding it would be an unknown-parameter error on some builds
    and silently ignored on others.

    Unlike :func:`_pop_ttl`, junk is **refused** rather than ignored --
    ``normalise_priority`` raises a 400 naming the parameter for anything that
    is not 1, 2, 3 or absent (``True`` included, since it is an ``int`` in
    Python and tier 1 is the one tier that must never be reached by accident).
    The asymmetry is deliberate: a mistyped TTL costs a wrong idle timer, while
    a mistyped tier silently demotes a chat turn to background and it is
    refused traffic during the next load -- the failure this field exists to
    prevent, and one nothing downstream could attribute back to the typo.
    """
    if "priority" not in payload:
        return None
    return normalise_priority(payload.pop("priority"))


def _apply_ttl_override(state: Any, model_id: str, ttl_s: int | None) -> None:
    # `ttl_s <= 0` is refused here as well as in `_pop_ttl`: a direct caller
    # must not be able to write the pinned wire value onto an instance either.
    if ttl_s is None or ttl_s <= 0:
        return
    instance = state.supervisor.get(model_id)
    if instance is None:
        return
    if instance.ttl_s == 0:
        # ttl_s == 0 is the wire representation of *pinned* everywhere (the
        # sweeper and the eviction planner both read it off the instance), so
        # honouring a request-level ttl here would let any client silently
        # unpin a model the owner pinned. The request still works; only its
        # idle-timer wish is ignored.
        return
    applied = ttl_s
    # A request may shorten its model's idle timer, never out-live its tier
    # (D61): the tier map's price is the ceiling. Before this, V13's background
    # work sent ``ttl: 3600`` with no priority and a tier-3 JIT load kept an
    # hour of idle timer against the policy's ten minutes. A state with no
    # manager (the stream tests) is the uncapped pre-D61 path.
    cap_for = getattr(getattr(state, "manager", None), "request_ttl_cap", None)
    if callable(cap_for):
        cap = cap_for(model_id)
        if cap is not None and ttl_s > cap:
            applied = int(cap)
            log.debug(
                "request ttl capped at its tier's idle timeout",
                model_id=model_id,
                tier=instance.priority,
                asked=ttl_s,
                applied=applied,
            )
    instance.ttl_s = applied


def _validate_tools(payload: dict[str, Any]) -> None:
    """Fail fast on malformed tool definitions rather than deep in the engine."""
    tools = payload.get("tools")
    if tools is None:
        return
    if not isinstance(tools, list):
        raise BadRequestError("'tools' must be an array", param="tools")
    for index, tool in enumerate(tools):
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise BadRequestError(
                f"tools[{index}] must be an object with type='function'", param="tools"
            )
        function = tool.get("function")
        if not isinstance(function, dict) or not function.get("name"):
            raise BadRequestError(f"tools[{index}].function.name is required", param="tools")
    choice = payload.get("tool_choice")
    if choice is not None and not isinstance(choice, (str, dict)):
        raise BadRequestError("'tool_choice' must be a string or object", param="tool_choice")


def _validate_response_format(payload: dict[str, Any]) -> None:
    """Validate ``response_format`` and make ``json_object`` actually binding.

    llama.cpp only compiles a grammar for ``json_schema``; it treats
    ``json_object`` as a hint, so a small model happily answers with a
    markdown-fenced `````json`` block that ``json.loads`` rejects.
    OpenAI's contract is that ``json_object`` *guarantees* parseable JSON, so we
    upgrade it to a permissive object schema, which llama.cpp does enforce with
    a grammar. Verified against the real engine: without this, the contract test
    for ``json_object`` fails.
    """
    fmt = payload.get("response_format")
    if fmt is None:
        return
    if not isinstance(fmt, dict):
        raise BadRequestError("'response_format' must be an object", param="response_format")
    kind = fmt.get("type")
    if kind not in {"text", "json_object", "json_schema"}:
        raise BadRequestError(
            "response_format.type must be one of 'text', 'json_object', 'json_schema'",
            param="response_format",
        )
    if kind == "json_schema":
        spec = fmt.get("json_schema")
        if not isinstance(spec, dict) or "schema" not in spec:
            raise BadRequestError(
                "response_format.json_schema must be an object containing 'schema'",
                param="response_format",
            )
    elif kind == "json_object":
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "json_object", "schema": {"type": "object"}},
        }


# ---------------------------------------------------------------------------
# Upstream forwarding
# ---------------------------------------------------------------------------


async def while_connected[T](request: Any, work: Awaitable[T]) -> T:
    """Await ``work``, and cancel it when the client hangs up first.

    Nothing cancels a handler whose client has gone, so a reply that is not
    streamed used to be generated to its last token for nobody, holding its slot
    for up to ``server.request_timeout_s``; a client that times out and tries again
    filled every slot that way. Cancelling closes the connection to the engine,
    which stops there.
    """
    task = asyncio.ensure_future(work)
    task.add_done_callback(_observe)
    gone = asyncio.ensure_future(_hang_up(request))
    try:
        await asyncio.wait({task, gone}, return_when=asyncio.FIRST_COMPLETED)
        if task.done():
            return task.result()
        task.cancel()
        await asyncio.wait({task})
        raise StudioForgeError(
            "the client closed the connection before the answer was ready", status_code=499
        )
    finally:
        task.cancel()
        gone.cancel()


async def _hang_up(request: Any) -> None:
    """Return when the client has disconnected; never, for a caller inside this process."""
    try:
        while (await request.receive())["type"] != "http.disconnect":
            pass
    except Exception:  # noqa: BLE001 - no connection behind this request to watch
        await asyncio.Event().wait()


async def _forward(
    state: Any,
    record: ModelRecord,
    path: str,
    payload: dict[str, Any],
    *,
    client: str | None = None,
) -> Any:
    base = state.supervisor.base_url(record.id)
    if base is None:
        released = _released_error(state, record.id)
        if released is not None:
            raise released
        raise UpstreamError(f"model '{record.id}' is not serving")
    url = f"{base}{path}"
    stream = bool(payload.get("stream"))
    note_serving(record.id)

    started = time.perf_counter()

    if stream:
        # Counted here, because sending the response headers yields before the
        # generator starts; counted out by the response as well as by the generator,
        # because one whose client is already gone never starts.
        held = InFlight(state, record.id, client)

        async def ended() -> None:
            held.end()

        return EndedStreamingResponse(
            _stream_upstream(state, record, url, payload, started, client=client, held=held),
            on_end=ended,
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )

    # One `finally` for the whole non-streamed exchange: only httpx errors used
    # to decrement, so a cancellation (client gone, shutdown) or any exception
    # outside the httpx hierarchy left active_requests stuck at 1 -- which
    # blocks TTL unload and eviction for that model until a restart. The
    # streaming path has had this discipline for a while; this is its twin.
    request_id = state.supervisor.mark_request_start(record.id, client=client)
    usage_call = begin_upstream(record.id)
    tps: float | None = None
    try:
        try:
            response = await state.client.post(
                url,
                json=payload,
                timeout=httpx.Timeout(state.config.server.request_timeout_s, connect=10.0),
            )
        except httpx.ReadTimeout as exc:
            raise UpstreamError(
                f"llama-server for '{record.id}' did not answer within "
                f"{state.config.server.request_timeout_s:.0f} s (server.request_timeout_s). "
                "A long generation should stream (stream: true) so no single read waits "
                "for the whole reply.",
                code="upstream_timeout",
                status_code=504,
            ) from exc
        except httpx.HTTPError as exc:
            released = _released_error(state, record.id)
            if released is not None:
                raise released from exc
            gone = await _interruption(state, record.id)
            raise UpstreamError(
                f"llama-server for '{record.id}' failed: {_exc_text(exc)}. "
                f"{gone or ''}{_stderr_hint(state, record.id)}",
                details={"retry_after_s": CRASH_RETRY_AFTER_S} if gone else None,
            ) from exc

        elapsed = time.perf_counter() - started
        tps = _tokens_per_second(response, elapsed)
        if response.status_code >= 400:
            overflow = _context_overflow(response, record, state)
            if overflow is not None:
                raise overflow
            message = _upstream_message(response, record.id, state)
            raise UpstreamError(
                message,
                code=_upstream_code(message),
                status_code=response.status_code if response.status_code < 500 else 502,
            )
        data = response.json()
        if usage_call is not None:
            usage_call.reply(data)
    finally:
        state.supervisor.mark_request_end(record.id, tokens_per_second=tps, request_id=request_id)

    if state.config.gateway.merge_reasoning_into_content:
        _merge_reasoning(data, record.id)
    return JSONResponse(data, status_code=response.status_code)


def _merge_reasoning(data: Any, model_id: str) -> None:
    """Never return an empty ``content`` when reasoning text exists.

    ``reasoning_content`` is not part of the OpenAI chat-completions schema, so
    a client reading ``choices[0].message.content`` sees "" and concludes the
    model said nothing. That is the normal case for a thinking model whose
    token budget was spent reasoning. The default launch flag
    (``--reasoning-format none``) prevents the split in the first place; this is
    the safety net for anyone who switches it to ``deepseek``.
    """
    if not isinstance(data, dict):
        return
    for choice in data.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if content or message.get("tool_calls"):
            # A tool call is an answer: ``content: null`` beside one says nothing is missing.
            continue
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        if isinstance(reasoning, str) and reasoning.strip():
            message["content"] = reasoning
            # Mirror both spellings: older clients read reasoning_content, the
            # newer OpenAI-style spec reads `reasoning`.
            message.setdefault("reasoning_content", reasoning)
            message.setdefault("reasoning", reasoning)
            log.info(
                "merged reasoning into empty content",
                model_id=model_id,
                chars=len(reasoning),
            )


_DONE_LINE = re.compile(rb"^data: ?\[DONE\]\s*$", re.MULTILINE)
_ERROR_LINE = re.compile(rb'^data: ?\{\s*"error"\s*:', re.MULTILINE)
#: Not found inside generated text: there the quotes are escaped.
_FINISH_REASON = re.compile(rb'"finish_reason"\s*:\s*"')


class _SseTail:
    """Passes the engine's bytes through, except a last line that is not complete yet.

    What was sent cannot be taken back. An engine that dies in the middle of a line
    left half a JSON object on the client's side, and the error frame that followed
    was glued to it: the ``openai`` SDK raised ``JSONDecodeError``, and the translated
    front doors read neither and called the cut answer complete.
    """

    def __init__(self) -> None:
        self.held = b""  # the unfinished line
        self._between_events = True
        self.done = False  # the engine sent [DONE]
        self.finished = False  # ... or a finish_reason
        self.failed = False  # ... or an error object

    def feed(self, chunk: bytes) -> bytes:
        whole, newline, self.held = (self.held + chunk).rpartition(b"\n")
        return self._note(whole + newline)

    def close(self) -> bytes:
        """The rest at a clean end: a last event without its newline, never half of one."""
        rest, self.held = self.held.strip(), b""
        if rest.startswith(b"data:") and rest != b"data: [DONE]":
            try:
                json.loads(rest[5:])
            except ValueError:
                return b""
        elif not rest.startswith(b"data:"):
            return b""
        return self._note(rest + b"\n\n")

    def own(self, frame: bytes) -> bytes:
        """A frame of ours, never as another line of an event the engine left open."""
        return frame if self._between_events else b"\n" + frame

    def _note(self, out: bytes) -> bytes:
        if out:
            self._between_events = out.endswith((b"\n\n", b"\n\r\n"))
            self.done = self.done or _DONE_LINE.search(out) is not None
            self.finished = self.finished or _FINISH_REASON.search(out) is not None
            self.failed = self.failed or _ERROR_LINE.search(out) is not None
        return out


async def _open_stream(manager: Any) -> tuple[Any, AsyncIterator[bytes], bytes | None]:
    """Enter ``manager`` and read as far as the first chunk (``None``: there is none).

    One task for both, because the engine sends its headers only when the request has
    a slot: on a server with every slot busy that is most of the wait. A cancelled
    open closes what it opened.
    """
    response = await manager.__aenter__()
    try:
        if response.status_code >= 400:
            await response.aread()
            return response, _nothing(), None
        stream = response.aiter_raw()
        return response, stream, await anext(stream, None)
    except BaseException:
        with contextlib.suppress(Exception):
            await manager.__aexit__(None, None, None)
        raise


async def _nothing() -> AsyncIterator[bytes]:
    return
    yield b""


async def _stream_upstream(
    state: Any,
    record: ModelRecord,
    url: str,
    payload: dict[str, Any],
    started: float,
    *,
    client: str | None = None,
    held: InFlight | None = None,
) -> AsyncIterator[bytes]:
    """Pass SSE through verbatim, and never leave the stream unterminated.

    Clients treat a stream that stops without ``data: [DONE]`` as a hang, so
    any upstream failure is converted into an error event followed by the
    sentinel. ``held`` is the request's place in the model's count when the caller
    has taken it already.
    """
    completion_tokens = 0
    terminated = False
    tail = _SseTail()
    if held is None:
        held = InFlight(state, record.id, client)
    usage_call = begin_upstream(record.id)
    manager = state.client.stream(
        "POST",
        url,
        # ``true`` and nothing else: the engine reads ``"stream": 1`` as false.
        json={**payload, "stream": True},
        timeout=state.config.server.request_timeout_s,
    )
    #: Held at function scope so the finally can end it if the client disconnects
    #: before the first byte -- orphaned, it would hold the httpx stream open.
    opening = asyncio.ensure_future(_open_stream(manager))
    opening.add_done_callback(_observe)
    try:
        # Keep the socket warm until the FIRST byte. On a busy server that
        # first byte is the end of prefill, and prefill grows with
        # concurrency (eight cold slots re-processing a shared prompt can be
        # tens of seconds); a silent socket that whole time trips a client's
        # read timeout, and a retrying client piles more prefill onto an
        # already-saturated batch -- the self-amplifying failure behind
        # "trouble with 8 concurrent". A ``:`` comment is valid SSE every
        # parser ignores. Only until the first chunk: after that the stream
        # is flowing, so there is no per-chunk timer overhead.
        interval = state.config.gateway.stream_keepalive_interval_s
        waited = 0.0
        while True:
            # ``wait`` does NOT cancel the read when its time is up; the same
            # task is still pending and we re-wait on it.
            done, _ = await asyncio.wait({opening}, timeout=interval)
            if done:
                break
            waited += interval
            yield f": prefilling {record.id} ({waited:.0f}s)\n\n".encode()
        response, stream, chunk = opening.result()
        if response.status_code >= 400:
            note_failure()
            # The same mapping as the non-streaming path: a stream must not
            # be the reason a client cannot tell a prompt that is too long
            # from an engine that fell over.
            overflow = _context_overflow(response, record, state)
            if overflow is not None:
                yield _sse_error(
                    overflow.message,
                    code="context_exceeded",
                    details=overflow.details,
                )
            else:
                message = _upstream_message(response, record.id, state)
                yield _sse_error(message, code=_upstream_code(message))
            yield b"data: [DONE]\n\n"
            terminated = True
            return
        while chunk is not None:
            completion_tokens += chunk.count(b'"delta"')
            if usage_call is not None:
                usage_call.chunk(chunk)
            out = tail.feed(chunk)
            if out:
                yield out
            chunk = await anext(stream, None)
        rest = tail.close()
        if rest:
            yield rest
        if tail.failed:
            note_failure()
        elif not tail.done and not tail.finished:
            # An answer that stops with no finish_reason was cut, however tidily the
            # connection ended; without this it reads as a complete one.
            note_failure()
            log.warning("stream ended before its answer was finished", model_id=record.id)
            yield tail.own(
                _sse_error(
                    f"llama-server for '{record.id}' ended the stream before the answer was "
                    f"finished. {_stderr_hint(state, record.id)}",
                    code="upstream_error",
                )
            )
    except httpx.HTTPError as exc:
        note_failure()
        released = _released_error(state, record.id)
        if released is not None:
            # D91: the lease that owned this instance ended mid-stream -- its own
            # code, so a client can tell "released" from "the engine fell over".
            log.info("stream cut: its instance was released", model_id=record.id)
            yield tail.own(_sse_error_frame(released, default_code="instance_released"))
        else:
            log.warning("stream failed", model_id=record.id, error=_exc_text(exc))
            gone = await _interruption(state, record.id)
            yield tail.own(
                _sse_error(
                    f"llama-server for '{record.id}' failed mid-stream: {_exc_text(exc)}. "
                    f"{gone or ''}{_stderr_hint(state, record.id)}",
                    code="upstream_error",
                    details={"retry_after_s": CRASH_RETRY_AFTER_S} if gone else None,
                )
            )
    finally:
        # Release the request slot FIRST. When a client disconnects, this
        # generator is closed with GeneratorExit, and yielding during that
        # unwind raises RuntimeError("async generator ignored GeneratorExit") --
        # which would skip everything after the yield. Decrementing after the
        # sentinel therefore leaked active_requests on every disconnect, and a
        # stuck counter permanently blocks both TTL-unload and eviction for that
        # model: a one-client hang-up would pin VRAM until restart.
        elapsed = time.perf_counter() - started
        tps = round(completion_tokens / elapsed, 2) if elapsed > 0 and completion_tokens else None
        held.end(tokens_per_second=tps)
        # Then the engine's connection, which is what stops it generating.
        if not opening.done():
            opening.cancel()
        elif not opening.cancelled() and opening.exception() is None:
            with contextlib.suppress(Exception):
                await manager.__aexit__(None, None, None)
        # Only terminate the stream if there is still a client to terminate it
        # for. Nothing may be yielded once it is gone, whether this generator was
        # closed or cancelled, and wherever it stood: doing so raises
        # RuntimeError("async generator ignored GeneratorExit") out of aclose(),
        # which is noise at best and can mask the real reason the connection ended.
        gone_away = isinstance(sys.exception(), (GeneratorExit, asyncio.CancelledError))
        if not terminated and not tail.done and not gone_away:
            yield tail.own(b"data: [DONE]\n\n")


def _observe(task: asyncio.Future[Any]) -> None:
    """Take a task's exception, so that one nobody waits for is not reported at GC."""
    if not task.cancelled():
        task.exception()


def _sse_error_frame(exc: StudioForgeError, *, default_code: str) -> bytes:
    """A StudioForge error as a terminal SSE ``data:`` frame (D64, CR-4).

    ``{"error": {message, type, code, param, studioforge?, retry_after_s?}}`` --
    exactly :meth:`StudioForgeError.to_payload`, the body the same error would
    have had as an HTTP response, so a client parses one shape whether or not
    it streamed. OpenAI's own streams report a mid-stream failure the same way
    (``data: {"error": {...}}``). ``retry_after_s`` is lifted beside ``code``
    when the details know the wait, because a stream has no ``Retry-After``
    header left to carry it; it stays inside ``studioforge`` too. A missing
    ``code`` becomes ``default_code`` -- a frame without a code is the one a
    client cannot branch on.
    """
    payload = exc.to_payload()
    error = payload["error"]
    if not error.get("code"):
        error["code"] = default_code
    retry = (exc.details or {}).get("retry_after_s")
    if retry is not None:
        error["retry_after_s"] = retry
    return f"data: {json.dumps(payload, default=str)}\n\n".encode()


def _sse_error(message: str, *, code: str, details: dict[str, Any] | None = None) -> bytes:
    payload: dict[str, Any] = {
        "error": {"message": message, "type": "server_error", "code": code, **envelope_extras(code)}
    }
    if details:
        # Same vendor block as the HTTP envelope (StudioForgeError.to_payload),
        # so a client parses one error shape whether or not it streamed.
        payload["error"]["studioforge"] = details
    return f"data: {json.dumps(payload, default=str)}\n\n".encode()


#: The engine's own discriminator. b10689 (``server-common.cpp``
#: ``format_error_response``) types the two "prompt larger than the slot"
#: refusals ``exceed_context_size_error`` at HTTP 400 and adds
#: ``n_prompt_tokens`` / ``n_ctx`` to the body (``server-task.cpp``
#: ``server_task_result_error::to_json``). When the type is there, no prose
#: is consulted.
_CTX_OVERFLOW_ERROR_TYPE = "exceed_context_size_error"

#: Fallback for engines that predate the typed error: the exact phrases
#: llama-server has used for the same refusal, matched case-insensitively.
#: Deliberately specific -- a bare "exceed" would also catch a 400 about a
#: sampler parameter, and mapping that to ``context_exceeded`` sends a client
#: to shorten a prompt that was never the problem.
_CTX_OVERFLOW_MARKERS = (
    "exceeds the available context",  # b10689 server-context.cpp:3182
    "larger than the max context",  # b10689 server-context.cpp:3173
    "context size has been exceeded",  # b10689 server-context.cpp:3668
    "exceeds the context",  # older wordings of the same check
    "context size",
    "context window",
    "n_ctx",
)


def _context_overflow(
    response: httpx.Response, record: ModelRecord, state: Any
) -> BadRequestError | None:
    """A 400 from the engine that really means "your prompt is bigger than the slot".

    Without this it left as a 502 ``upstream_error`` -- a server-fault status
    for a request-shaped problem, with the actual limit buried in prose. A
    failover client needs to tell "this model cannot hold this prompt" (try a
    bigger model, shorten the prompt) from "the engine broke" (retry, alert),
    and only one of those is worth retrying.

    Deliberately a *mapping*, not a precheck: this server does not tokenize
    the prompt to find out, so ``prompt_tokens`` is present **only when the
    engine measured it** -- b10689 reports ``n_prompt_tokens`` on this error
    -- and absent rather than guessed otherwise (D53). ``ctx_per_slot`` -- the
    number the request had to fit inside -- is a fact the server already
    publishes on ``GET /v1/models``, and it goes in the details. Only a 400
    qualifies: a 500 that mentions context is the engine failing, not the
    prompt being long.
    """
    if response.status_code != 400:
        return None
    error = _upstream_error_body(response)
    upstream = _upstream_message(response, record.id, state)
    if error.get("type") != _CTX_OVERFLOW_ERROR_TYPE:
        text = upstream.lower()
        if not any(marker in text for marker in _CTX_OVERFLOW_MARKERS):
            return None
    plan = getattr(state.supervisor.get(record.id), "plan", None)
    ctx = (plan.ctx_per_slot or plan.ctx_size) if plan is not None else None
    where = f" ({ctx} tokens per slot)" if ctx else ""
    details: dict[str, Any] = {
        "model_id": record.id,
        "ctx_per_slot": ctx,
        "loaded_context_length": plan.ctx_size if plan is not None else None,
        # The engine's own words, kept because they name the numbers on
        # builds that do not report them as fields.
        "upstream_message": upstream,
    }
    measured = error.get("n_prompt_tokens")
    if isinstance(measured, int) and not isinstance(measured, bool) and measured > 0:
        # The engine counted this; the gateway is only relaying it.
        details["prompt_tokens"] = measured
    engine_ctx = error.get("n_ctx")
    if isinstance(engine_ctx, int) and not isinstance(engine_ctx, bool) and engine_ctx > 0:
        details["engine_n_ctx"] = engine_ctx
    return BadRequestError(
        f"The prompt does not fit the context '{record.id}' is loaded with{where}. "
        f"Shorten the prompt, or load this model at a larger ctx_size -- this server "
        f"never silently truncates.",
        code="context_exceeded",
        details=details,
    )


#: The engine's own wordings for "the model's tool call could not be parsed". The
#: text is passed through untouched (CrucibleForge matches it); the code is added
#: beside it so a client can branch without matching prose.
_TOOL_CALL_MARKERS = (
    "failed to parse tool call",
    "invalid tool call",
    "tool call arguments",
    "unable to generate parser",
)


def _upstream_code(message: str) -> str:
    """``tool_call_parse_failed`` for the engine's tool-call refusals, else ``upstream_error``."""
    text = message.lower()
    code = "upstream_error"
    if any(marker in text for marker in _TOOL_CALL_MARKERS):
        code = "tool_call_parse_failed"
    return code


def _upstream_error_body(response: httpx.Response) -> dict[str, Any]:
    """The ``error`` object of an engine refusal, or ``{}`` when there is none."""
    try:
        data = response.json()
    except Exception:
        return {}
    if isinstance(data, dict) and isinstance(data.get("error"), dict):
        return dict(data["error"])
    return {}


def _upstream_message(response: httpx.Response, model_id: str, state: Any) -> str:
    detail = ""
    try:
        data = response.json()
        if isinstance(data, dict):
            error = data.get("error")
            if isinstance(error, dict):
                detail = str(error.get("message") or "")
            elif isinstance(error, str):
                detail = error
    except Exception:
        detail = (response.text or "")[:500]
    base = f"llama-server for '{model_id}' returned HTTP {response.status_code}"
    if detail:
        base += f": {detail}"
    return base


#: What a client cut off by a crash is told to wait: the first relaunch starts
#: after ``gateway.restart_backoff_s`` (2 s), and a request that arrives while it
#: loads simply waits for it.
CRASH_RETRY_AFTER_S = 5


async def _interruption(state: Any, model_id: str) -> str | None:
    """Why the child went away under a request, as a sentence with the way out (D99).

    ``None`` when the process is still there: then the failure is the engine's
    answer or the socket's, and nothing here can say more.
    """
    asker = getattr(state.supervisor, "interruption", None)
    why = await asker(model_id) if asker is not None else None
    if why == "unloaded":
        return "The model was unloaded while this request was running; send it again to load it. "
    if why == "crashed":
        return (
            "The model's process crashed and this answer is lost; StudioForge starts it again by "
            "itself, so send the request again in a moment. "
        )
    return None


def _stderr_hint(state: Any, model_id: str) -> str:
    """Last stderr lines from the child -- the difference between a usable
    error and a mystery."""
    try:
        lines = state.supervisor.tail_log(model_id, 8)
    except Exception:
        return ""
    if not lines:
        return ""
    tail = " | ".join(line.strip() for line in lines if line.strip())
    return f"Recent llama-server output: {tail[:800]}"


def _exc_text(exc: BaseException) -> str:
    """``"ReadError: <message>"``, or just the class name when there is no message.

    ``str()`` of several httpx exceptions is empty: a child that dies or drops
    the socket mid-read raises ``ReadError('')`` or ``RemoteProtocolError('')``.
    A bare ``{exc}`` then logged ``stream failed error=`` (six lines on
    2026-09-20) and told the client ``failed: . Recent llama-server output``
    (four ERROR lines on 09-16/17). The class name is the fact that survives;
    ``supervisor._watch`` has logged its failures this way since D60 (D69 §7).
    """
    text = str(exc).strip()
    name = type(exc).__name__
    return f"{name}: {text}" if text else name


def _tokens_per_second(response: httpx.Response, elapsed: float) -> float | None:
    if elapsed <= 0:
        return None
    try:
        data = response.json()
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return None
    tokens = usage.get("completion_tokens")
    if not isinstance(tokens, int) or tokens <= 0:
        return None
    return round(tokens / elapsed, 2)


# ---------------------------------------------------------------------------
# LM Studio's /api/v0 surface
# ---------------------------------------------------------------------------
#
# LM Studio ships a second, richer API alongside the OpenAI one, and clients
# written against it reach for /api/v0/models to learn each model's *state*.
# StudioForge also puts `state` on /v1/models (see list_models) so the standard
# endpoint is authoritative on its own -- but a drop-in replacement that omitted
# /api/v0 entirely would still break those clients, so it is implemented here.


def _v0_model_entry(state: Any, record: ModelRecord) -> dict[str, Any]:
    instance = state.supervisor.get(state.manager.serving_record(record).id)
    loaded = instance is not None and instance.state == "ready"
    entry: dict[str, Any] = {
        "id": record.id,
        "object": "model",
        "type": _v0_type(record),
        "publisher": record.publisher or "local",
        "arch": record.architecture,
        "compatibility_type": "gguf",
        "quantization": record.quant,
        "state": "loaded" if loaded else "not-loaded",
        "max_context_length": record.meta.n_ctx_train if record.meta else None,
        "capabilities": [k for k, v in record.capabilities.model_dump().items() if v],
    }
    if loaded and instance is not None and instance.plan is not None:
        entry["loaded_context_length"] = instance.plan.ctx_size
    return entry


def _v0_type(record: ModelRecord) -> str:
    """LM Studio's model ``type``.

    Delegates to the catalog so the two surfaces cannot drift: an agent that
    reads ``type: "vlm"`` from ``/api/v0/models`` and ``type`` from
    ``/api/catalog`` must get the same word for the same model.
    """
    from studioforge.core.catalog import model_type

    return model_type(record)


@router.get("/api/v0/models")
async def v0_list_models(request: Request) -> JSONResponse:
    """LM Studio's model list, including per-model load state."""
    state = _app_state(request)
    return JSONResponse(
        {
            "object": "list",
            "data": [_v0_model_entry(state, r) for r in state.registry.all()],
        }
    )


@router.get("/api/v0/models/{model_id:path}")
async def v0_retrieve_model(model_id: str, request: Request) -> JSONResponse:
    state = _app_state(request)
    record = state.registry.resolve(model_id)
    if record is None:
        raise ModelNotFoundError(model_id, known=state.registry.known_ids())
    return JSONResponse(_v0_model_entry(state, record))


@router.post("/api/v0/chat/completions")
async def v0_chat_completions(request: Request) -> Any:
    """LM Studio's ``/api/v0`` twin of ``POST /v1/chat/completions``: an
    identical body, the additive ``ttl`` and ``priority`` fields included; see
    that operation's description."""
    return await chat_completions(request)


@router.post("/api/v0/completions")
async def v0_completions(request: Request) -> Any:
    """LM Studio's ``/api/v0`` twin of ``POST /v1/completions``: an identical
    body, the additive ``ttl`` and ``priority`` fields included; see that
    operation's description."""
    return await completions(request)


@router.post("/api/v0/embeddings")
async def v0_embeddings(request: Request) -> Any:
    return await embeddings(request)
