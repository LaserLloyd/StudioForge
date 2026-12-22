"""``/api/backup``: download the settings as a zip, inspect one, restore one (D102).

Admin only. The upload is the raw zip as the request body
(``Content-Type: application/zip``).
"""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import Response

from studioforge.api.auth import is_local_admin_caller
from studioforge.api.usage_routes import require_operator
from studioforge.config import CONFIG_EDIT_LOCK, apply_live
from studioforge.core import backup as backups
from studioforge.errors import StudioForgeError
from studioforge.logging import get_logger

log = get_logger(__name__)

router = APIRouter()


async def _upload(request: Request) -> bytes:
    """The body, refused as soon as it passes the largest backup we would read."""
    limit = backups.MAX_ARCHIVE_BYTES
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise backups.BackupError(
                f"the upload is larger than {limit >> 20} MiB", status_code=413
            )
        chunks.append(chunk)
    if not size:
        raise backups.BackupError(
            "send the backup zip as the request body (Content-Type: application/zip)"
        )
    return b"".join(chunks)


async def plan_for(state: Any, data: bytes, *, mode: str, local_admin: bool) -> backups.Plan:
    """Validate ``data`` and compare it with the running install."""
    loaded = tuple(instance.model_id for instance in state.supervisor.list())

    def work() -> backups.Plan:
        return backups.plan_restore(
            backups.read_backup(data),
            state.config,
            state.db,
            mode=mode,
            registry=state.registry,
            loaded=loaded,
            accounts=getattr(state, "accounts", None),
            local_admin=local_admin,
        )

    plan = await asyncio.to_thread(work)
    plan.warnings.extend(await _flag_warnings(state, plan))
    return plan


def _touched(plan: backups.Plan) -> list[str]:
    """Ids whose settings row or virtual model the plan adds, changes or removes."""
    return sorted(
        {
            model_id
            for part in ("model_settings", "virtual_models")
            for kind in ("added", "changed", "removed")
            for model_id in plan.changes[part][kind]
        }
    )


async def _flag_warnings(state: Any, plan: backups.Plan) -> list[str]:
    """Expert flags a settings save would refuse here.

    A warning, not a refusal: on a fresh machine with no engine yet, nothing
    could be validated and the restore must still work. The launch refuses them.
    """
    warnings: list[str] = []
    for model_id in _touched(plan):
        values = plan.backup.settings.get(model_id) or {}
        flags = str(values.get("extra_flags") or "").strip()
        if not flags:
            continue
        try:
            errors = await state.engine_manager.validate_extra_flags(
                values.get("engine_tag") or state.config.engine.pinned_tag,
                flags,
                allow_partial_cpu_offload=bool(values.get("allow_partial_cpu_offload")),
            )
        except Exception as exc:  # noqa: BLE001 - no engine to ask: say so
            errors = [f"could not be checked ({exc})"]
        if errors:
            warnings.append(f"settings of {model_id}: extra_flags: {'; '.join(errors)}")
    return warnings


def _backup_notice(state: Any, error: BaseException | None) -> None:
    """Tell the inbox a backup failed, or that one has worked again (D104)."""
    notices = getattr(state, "notices", None)
    if notices is not None:
        notices.backup_result(error)


async def restore_on(state: Any, plan: backups.Plan) -> dict[str, Any]:
    """Apply ``plan`` to the running server: disk first, then what is in memory."""
    if getattr(state, "instance_role", "primary") != "primary":
        raise StudioForgeError(
            "another StudioForge instance owns this data directory; restore there",
            code="secondary_instance",
            status_code=503,
        )
    benchmarking = getattr(getattr(state, "benchmarker", None), "benchmarking", None)
    if benchmarking is not None and benchmarking in _touched(plan):
        # The run rewrites this model's settings and puts them back afterwards.
        raise StudioForgeError(
            f"{benchmarking} is being benchmarked and the restore changes its settings; "
            "wait for the run to finish",
            code="model_benchmarking",
            status_code=400,
        )
    try:
        before = None
        if not plan.empty:
            before = await asyncio.to_thread(backups.auto_backup, state.config, state.db)
        # On the loop on purpose, with no await from here to the write: the
        # configuration is rebuilt from what is there now, and no settings request
        # can change it in between. The lock keeps out the edits made in threads (D101).
        with CONFIG_EDIT_LOCK:
            result = backups.apply_restore(plan, state.config, state.db, pre_restore=before)
            if result["applied"] and plan.updated is not None:
                apply_live(state.config, plan.updated)
    except OSError as exc:  # the backup taken first, or the write, failed
        _backup_notice(state, exc)
        raise
    if not result["applied"]:
        return result
    # Settings rows and virtual models are read into memory by a scan.
    try:
        await asyncio.to_thread(state.registry.scan)
    except Exception as exc:  # noqa: BLE001 - the restore is on disk; say what is left
        log.warning("scan after restore failed", error=str(exc))
        result["warnings"] = [
            *result["warnings"],
            f"restored, but the library could not be rescanned ({exc}); restart the server",
        ]
        return result
    # A pin or ttl change must bite now, as it does on a settings save.
    for model_id in _touched(plan):
        try:
            state.manager.refresh_ttl(model_id)
        except Exception as exc:  # noqa: BLE001 - the settings are restored either way
            log.warning("ttl not refreshed after restore", model_id=model_id, error=str(exc))
    return result


@router.post("/backup")
async def create(request: Request) -> Response:
    """A zip of the settings: config.yaml, per-model settings, tags and notes, engine
    rules, virtual models and benchmark reports, with a manifest. No secret is
    included. Engine builds are not in it: custom ones are listed by name."""
    state = request.app.state
    require_operator(request, state.config, "making a settings backup")
    try:
        payload = await asyncio.to_thread(backups.create_backup, state.config, state.db)
    except Exception as exc:
        _backup_notice(state, exc)
        raise
    _backup_notice(state, None)
    name = backups.backup_name()
    request.state.audit_target = f"{len(payload)} bytes"
    return Response(
        payload,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


@router.post("/backup/inspect")
async def inspect(
    request: Request, mode: str = Query("merge", description="merge or replace")
) -> dict[str, Any]:
    """What restoring the uploaded backup would change. Writes nothing."""
    state = request.app.state
    require_operator(request, state.config, "inspecting a settings backup")
    plan = await plan_for(
        state,
        await _upload(request),
        mode=mode,
        local_admin=is_local_admin_caller(request, state.config),
    )
    return {**plan.to_dict(), "applied": False}


@router.post("/backup/restore")
async def restore(
    request: Request,
    mode: str = Query("merge", description="merge or replace"),
    confirm: bool = Query(False, description="Without it this is a dry run."),
) -> dict[str, Any]:
    """Restore the uploaded backup: all of it or none of it.

    Without ``confirm=true`` it only reports the changes. The current state is
    backed up into the data directory first; ``needs_restart`` names the settings
    that wait for a restart and ``needs_reload`` the loaded models that keep
    their old settings until reloaded.
    """
    state = request.app.state
    require_operator(request, state.config, "restoring a settings backup")
    plan = await plan_for(
        state,
        await _upload(request),
        mode=mode,
        local_admin=is_local_admin_caller(request, state.config),
    )
    if not confirm:
        return {**plan.to_dict(), "applied": False}
    result = await restore_on(state, plan)
    request.state.audit_target = (
        f"mode={mode} settings={[c['key'] for c in plan.changes['config']]}"
    )
    return result
