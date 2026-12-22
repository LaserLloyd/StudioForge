"""Several engines side by side, mounted under ``/api`` (D98).

====================================  ===============================================
``GET /engines``                      every installed build, the default, the rules
``GET /engines/{tag}``                one build in full (files, size, options)
``PATCH /engines/{tag}``              its display name and notes
``DELETE /engines/{tag}``             remove a build nothing depends on
``POST /engines/{tag}/default``       make it the default (same as ``/engine/activate``)
``POST /engines/{tag}/check``         is it intact, and does it run here?
``POST /engines/add``                 install a fork, a URL or a local build
``POST /engines/rollback``            back to the previous default
``POST /engines/prune``               remove old official builds nothing uses
``GET|POST /engines/rules``           "models like this use that build"
``DELETE /engines/rules/{rule_id}``   remove a rule
``GET|PUT /models/{id}/engine``       which build a model uses, and why; pin or unpin
====================================  ===============================================

The older ``/api/engine/*`` routes (install, activate, smoke-test, validate-flags)
are unchanged. "Activate" there and "default" here are one operation.
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from fastapi import APIRouter, Body, Request
from pydantic import BaseModel, ConfigDict

from studioforge.api.auth import require_admin_action, trusted_local_request
from studioforge.api.mgmt_routes import _validated_settings_save, engine_activate
from studioforge.core.engine_library import EngineLibrary, EngineSourceNotAllowedError
from studioforge.errors import BadRequestError, ModelNotFoundError

router = APIRouter()


def _library(request: Request) -> EngineLibrary:
    library: EngineLibrary = request.app.state.engine_library
    return library


def _audit(request: Request, target: str) -> None:
    request.state.audit_target = target


def require_custom_engines(request: Request, config: Any) -> None:
    """``engine.custom_engines``: may this caller add a program for the server to run?

    The route is admin already. ``local`` (the default) also wants the caller on
    this machine: an admin key that leaks off the network can then change
    settings, but not run code of its own here.
    """
    policy = config.engine.custom_engines
    if policy == "off":
        raise EngineSourceNotAllowedError(
            "adding custom engines is switched off (engine.custom_engines: off)"
        )
    if policy == "local" and not trusted_local_request(request, config):
        raise EngineSourceNotAllowedError(
            "a custom engine is a program this server will run, so it can only be added from the "
            "server's own machine. Run `sfctl engine add` there, or set engine.custom_engines to "
            "'admin' on that machine to allow it for every admin key. Official builds install "
            "from anywhere: POST /api/engine/install"
        )


@router.get("/engines")
async def list_engines(request: Request) -> dict[str, Any]:
    """Every installed build with its source, health, users and which is the default."""
    return await asyncio.to_thread(_library(request).overview)


class AddEngine(BaseModel):
    """Where the build comes from. Only the fields of the chosen ``source`` are read."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["github", "url", "local"]
    name: str
    version: str = ""
    notes: str = ""
    #: ``github``: ``owner/name``, the release tag, and the archive when there is a choice.
    repo: str | None = None
    release: str | None = None
    asset: str | None = None
    #: ``url``: an https archive; ``sha256`` is then required.
    url: str | None = None
    #: ``local``: ``llama-server`` itself, its folder, or an archive, on the server's disk.
    path: str | None = None
    sha256: str | None = None


@router.post("/engines/add")
async def add_engine(request: Request, body: AddEngine) -> dict[str, Any]:
    """Install a build that is not an official release, beside the others.

    It never becomes the default and changes no model by itself: pin a model to
    the returned ``tag``, or add a rule. The build is copied into a folder of its
    own and run with ``--version`` and ``--help`` first; anything wrong leaves
    nothing behind. Poll ``GET /api/engine`` for ``install_progress``; the answer
    comes when it is done.
    """
    config = request.app.state.config
    _audit(request, f"{body.source}: {body.name} {body.version}".strip())
    require_admin_action(request, config, "adding an engine")
    require_custom_engines(request, config)
    row = await _library(request).add(**body.model_dump())
    _audit(request, f"{row['tag']} from {row['source']} {row['origin']}")
    return row


@router.post("/engines/rollback")
async def rollback_engine(request: Request) -> dict[str, Any]:
    """Make the previous default the default again. Repeating it goes back and forth."""
    previous = _library(request).previous_default()
    if previous is None:
        raise BadRequestError(
            "there is no earlier default engine to go back to (or it is no longer installed)",
            code="engine_no_previous",
            status_code=409,
        )
    _audit(request, previous)
    result: dict[str, Any] = await engine_activate(request, tag=previous)
    return result


class PruneEngines(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: How many of the newest official builds to keep; ``engine.keep_versions`` if left out.
    keep: int | None = None
    dry_run: bool = True


@router.post("/engines/prune")
async def prune_engines(request: Request, body: PruneEngines) -> dict[str, Any]:
    """Free disk space: remove old official builds that nothing uses.

    A dry run unless ``dry_run`` is ``false``. The default, the previous default,
    custom builds and everything a model, a rule or a running server uses stay.
    """
    _audit(request, f"keep={body.keep} dry_run={body.dry_run}")
    return await asyncio.to_thread(_library(request).prune, body.keep, dry_run=body.dry_run)


@router.get("/engines/rules")
async def list_rules(request: Request) -> dict[str, Any]:
    library = _library(request)
    return {"rules": [library.rule_row(rule) for rule in library.rules()]}


class AddRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    engine_tag: str
    #: Exact GGUF architecture, such as ``k2-horizon``.
    architecture: str = ""
    #: Pattern over the model id, such as ``infini/K2-*``.
    model: str = ""
    note: str = ""


@router.post("/engines/rules")
async def add_rule(request: Request, body: AddRule) -> dict[str, Any]:
    """Every matching model uses ``engine_tag`` from its next load, unless it is pinned.

    ``affects`` lists the models that match now, ``cannot_load`` those among them
    whose architecture that engine lacks. Nothing is reloaded.
    """
    library = _library(request)
    rule = library.add_rule(
        body.engine_tag, architecture=body.architecture, model=body.model, note=body.note
    )
    _forget(request)
    _audit(request, f"{rule.describe()} -> {rule.engine_tag}")
    affected, cannot_load = await asyncio.to_thread(
        library.rule_effect, rule, request.app.state.registry.all()
    )
    return {**library.rule_row(rule), "affects": affected, "cannot_load": cannot_load}


@router.delete("/engines/rules/{rule_id}")
async def delete_rule(rule_id: str, request: Request) -> dict[str, Any]:
    rule = _library(request).remove_rule(rule_id)
    _forget(request)
    _audit(request, f"{rule.describe()} -> {rule.engine_tag}")
    return {"removed": rule.to_dict()}


def _forget(request: Request) -> None:
    """A model may use another build now: its remembered refusals are about the old one."""
    request.app.state.manager.forget_arch_rejections(None, "engine rule")


@router.get("/engines/{tag}")
async def get_engine(tag: str, request: Request) -> dict[str, Any]:
    library = _library(request)
    return await asyncio.to_thread(lambda: library.row(library._require(tag), detail=True))


class DescribeEngine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    notes: str | None = None


@router.patch("/engines/{tag}")
async def describe_engine(tag: str, request: Request, body: DescribeEngine) -> dict[str, Any]:
    library = _library(request)
    library.describe(tag, name=body.name, notes=body.notes)
    _audit(request, tag)
    return library.row(library._require(tag))


@router.delete("/engines/{tag}")
async def remove_engine(tag: str, request: Request) -> dict[str, Any]:
    """Delete an installed build.

    ``409 engine_in_use`` while it is the default, or a loaded model, a pin or a
    rule uses it; the message names each one and what to do about it.
    """
    _audit(request, tag)
    return await asyncio.to_thread(_library(request).remove, tag)


@router.post("/engines/{tag}/default")
async def set_default_engine(tag: str, request: Request) -> dict[str, Any]:
    """Every model without a pin or a rule uses this build from its next load."""
    tag = _library(request)._require(tag).tag
    _audit(request, tag)
    result: dict[str, Any] = await engine_activate(request, tag=tag)
    return result


@router.post("/engines/{tag}/check")
async def check_engine(
    tag: str, request: Request, load_test: bool = Body(False, embed=True)
) -> dict[str, Any]:
    """Files unchanged, program runs, options present, GPUs seen.

    ``load_test`` also loads a small model on a GPU for a few seconds.
    """
    _audit(request, tag)
    return {"tag": tag, "health": await _library(request).check(tag, load_test=load_test)}


# ---------------------------------------------------------------------------
# One model's engine
# ---------------------------------------------------------------------------


def _record(state: Any, model_id: str) -> Any:
    record = state.registry.resolve(model_id)
    if record is None:
        raise ModelNotFoundError(model_id, known=state.registry.known_ids())
    return record


def _with_running(state: Any, record: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Add what is running now, and whether a reload would change it."""
    instance = state.supervisor.get(state.manager.serving_record(record).id)
    running = getattr(instance, "resolved_engine_tag", None) if instance is not None else None
    wanted = payload["choice"]["engine_tag"]
    payload["running"] = running
    payload["reload_needed"] = bool(running and wanted and running != wanted)
    return payload


@router.get("/models/{model_id:path}/engine")
async def model_engine(model_id: str, request: Request) -> dict[str, Any]:
    """Which build this model uses, why, and which other builds could load it.

    ``choice.source`` is ``default``, ``pin``, ``rule`` or ``automatic``.
    ``suggestion`` is set when the chosen build cannot load the model.
    ``engines[].includes_architecture`` is ``null`` when that cannot be told.
    """
    state = request.app.state
    record = _record(state, model_id)
    payload = await asyncio.to_thread(_library(request).for_model, record)
    return _with_running(state, record, payload)


class PinEngine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: An installed tag, or ``null`` to unpin. Required, so that an empty body is
    #: a mistake and not an unpin.
    engine_tag: str | None


@router.put("/models/{model_id:path}/engine")
async def pin_model_engine(model_id: str, request: Request, body: PinEngine) -> dict[str, Any]:
    """Pin this model to an installed build, or unpin it with ``null``.

    The same field as ``engine_tag`` in the model's settings, but a build that is
    not installed is refused here. A loaded model keeps running on its build
    until it is reloaded: ``reload_needed`` says so.

    ``null`` also clears the saved pin of a model that is not listed any more, which
    would otherwise keep its engine from being removed for good.
    """
    state = request.app.state
    library = _library(request)
    engine_tag = (body.engine_tag or "").strip() or None
    if engine_tag is None and state.registry.resolve(model_id) is None:
        saved = await asyncio.to_thread(state.db.get_model_settings, model_id)
        if saved and saved.get("engine_tag"):
            await asyncio.to_thread(
                state.db.save_model_settings, model_id, {**saved, "engine_tag": None}
            )
            _audit(request, f"{model_id} (not listed) -> the default engine")
            return {"model_id": model_id, "pinned": None, "listed": False}
    record = _record(state, model_id)
    if engine_tag is not None:
        engine_tag = library._require(engine_tag).tag
    settings = record.settings.model_copy(update={"engine_tag": engine_tag})
    await _validated_settings_save(state, record, settings)
    _audit(request, f"{record.id} -> {engine_tag or 'the default engine'}")
    fresh = state.registry.get(record.id) or record
    payload = await asyncio.to_thread(library.for_model, fresh)
    return _with_running(state, fresh, payload)
