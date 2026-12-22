"""Model upkeep, mounted under ``/api``: verify, tags and notes, disk use (D100).

=====================================  ==============================================
``POST /models/{id}/verify``           re-hash the model's files in the background
``GET /models/{id}/verify``            the last result, and the job running now if any
``GET /verify/jobs[/{job_id}]``        every job this server session ran, newest first
``DELETE /verify/jobs/{job_id}``       cancel one
``GET|PUT|PATCH /models/{id}/notes``   the owner's tags and note
``GET /library/tags``                  the tags in use, with counts
``GET /library/disk``                  bytes per model, per folder, per drive
=====================================  ==============================================

Job ids live under ``/verify/jobs`` and not under ``/models/``: the delete route
``/models/{model_id:path}`` takes everything below that prefix, and a cancel that
lands there would be a request to delete a model called ``verify/jobs/...``.
"""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Body, Request

from studioforge.api.auth import require_admin_action
from studioforge.core import model_files
from studioforge.core.model_files import VerifyJob, VerifyJobs
from studioforge.core.model_notes import ModelNotes
from studioforge.errors import BadRequestError, ModelNotFoundError

router = APIRouter()


def verify_jobs(state: Any) -> VerifyJobs:
    """The process-wide verify queue, created on first use."""
    jobs = getattr(state, "verify_jobs", None)
    if jobs is None:
        jobs = VerifyJobs(state.db, roots=lambda: state.config.model_dirs())
        state.verify_jobs = jobs
    return jobs


def _record(state: Any, model_id: str) -> Any:
    record = state.registry.resolve(model_id)
    if record is None:
        raise ModelNotFoundError(model_id, known=state.registry.known_ids())
    return record


def _with_files(state: Any, record: Any) -> Any:
    """The record that owns the files: a virtual copy is checked as its base."""
    if record.is_virtual and record.base_model_id:
        return state.registry.get(record.base_model_id) or record
    return record


def start_verify(state: Any, record: Any) -> VerifyJob:
    """Queue ``record``'s files (its base's, for a copy). Shared with the panel."""
    return verify_jobs(state).start(_with_files(state, record))


# ---------------------------------------------------------------------------
# Verify
# ---------------------------------------------------------------------------


@router.post("/models/{model_id:path}/verify")
async def verify_model(model_id: str, request: Request) -> dict[str, Any]:
    """Check a downloaded model's files against the sha256 recorded for them.

    Answers at once with a job; poll ``GET /api/verify/jobs/{job_id}``. Jobs run
    one at a time. Asking for a model that is already queued or running returns
    that job. When it is ``completed``, ``verdict`` is one of:

    * ``verified``: every file has a recorded sha256 and matches it;
    * ``partly_verified``: the files with a recorded sha256 match, the others
      (``structure_ok``) only passed the structural check;
    * ``no_recorded_hash``: nothing to compare with -- a file this server did not
      download, or a repository that publishes none. The GGUF structure is
      complete, which a flipped bit in the weights would not disturb;
    * ``damaged``: a hash differs, or a file is not a complete GGUF;
    * ``unavailable``: a file is missing or cannot be read.
    """
    state = request.app.state
    require_admin_action(request, state.config, "verifying a model's files")
    return start_verify(state, _record(state, model_id)).to_dict()


@router.get("/models/{model_id:path}/verify")
async def verify_status(model_id: str, request: Request) -> dict[str, Any]:
    """The last verification of this model, file by file, and the job in flight.

    ``verdict`` and ``checked_at`` are ``null`` when a file has never been
    checked. ``changed_since: true`` means a file's size or modification time
    moved after its check, so the result describes the file that was there then.
    """
    state = request.app.state
    record = _with_files(state, _record(state, model_id))
    last = await asyncio.to_thread(
        model_files.last_check, state.db, record, state.config.model_dirs()
    )
    job = verify_jobs(state).active_for(record.id)
    return {"model_id": record.id, **last, "job": job.to_dict() if job is not None else None}


def _job(request: Request, job_id: str) -> VerifyJob:
    job = verify_jobs(request.app.state).get(job_id)
    if job is None:
        raise BadRequestError(
            f"unknown verify job: {job_id!r}", param="job_id", code="job_not_found", status_code=404
        )
    return job


@router.get("/verify/jobs")
async def list_verify_jobs(request: Request) -> dict[str, Any]:
    jobs = [job.to_dict() for job in verify_jobs(request.app.state).all()]
    return {"jobs": jobs, "count": len(jobs)}


@router.get("/verify/jobs/{job_id}")
async def get_verify_job(job_id: str, request: Request) -> dict[str, Any]:
    return _job(request, job_id).to_dict()


@router.delete("/verify/jobs/{job_id}")
async def cancel_verify_job(job_id: str, request: Request) -> dict[str, Any]:
    """Stop a job. Files already checked keep their result; a finished job is left as it is."""
    require_admin_action(request, request.app.state.config, "cancelling a verification")
    job = _job(request, job_id)
    if job.active:
        verify_jobs(request.app.state).cancel(job)
    return job.to_dict()


# ---------------------------------------------------------------------------
# Tags and notes
# ---------------------------------------------------------------------------


@router.get("/models/{model_id:path}/notes")
async def get_notes(model_id: str, request: Request) -> dict[str, Any]:
    state = request.app.state
    record = _record(state, model_id)
    return {"model_id": record.id, **ModelNotes(state.db).get(record.id).to_dict()}


def _fields(payload: dict[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise BadRequestError(
            f"unknown field(s): {', '.join(unknown)}; expected {', '.join(sorted(allowed))}",
            param=unknown[0],
        )
    for key in allowed - {"note"}:
        if payload.get(key) is not None and not isinstance(payload[key], list):
            raise BadRequestError(f"'{key}' must be a list of strings", param=key)


@router.put("/models/{model_id:path}/notes")
async def put_notes(
    model_id: str, request: Request, payload: dict[str, Any] = Body(...)
) -> dict[str, Any]:
    """Replace a model's tags and note: ``{"tags": [...], "note": "..."}``.

    What the payload leaves out is cleared; use PATCH to change one of them.
    Tags are stored in lower case. Never a launch setting: nothing reloads.
    """
    state = request.app.state
    require_admin_action(request, state.config, "changing a model's tags or note")
    record = _record(state, model_id)
    _fields(payload, {"tags", "note"})
    saved = ModelNotes(state.db).save(
        record.id, tags=payload.get("tags") or [], note=payload.get("note") or ""
    )
    return {"model_id": record.id, **saved.to_dict()}


@router.patch("/models/{model_id:path}/notes")
async def patch_notes(
    model_id: str, request: Request, payload: dict[str, Any] = Body(...)
) -> dict[str, Any]:
    """Change only what is named: ``tags`` (replace), ``add_tags``, ``remove_tags``, ``note``.

    ``""`` clears the note and ``[]`` the tags; an absent field or ``null`` is left alone.
    """
    state = request.app.state
    require_admin_action(request, state.config, "changing a model's tags or note")
    record = _record(state, model_id)
    _fields(payload, {"tags", "add_tags", "remove_tags", "note"})
    saved = ModelNotes(state.db).change(
        record.id,
        tags=payload.get("tags"),
        add_tags=payload.get("add_tags") or [],
        remove_tags=payload.get("remove_tags") or [],
        note=payload.get("note"),
    )
    return {"model_id": record.id, **saved.to_dict()}


@router.get("/library/tags")
async def library_tags(request: Request) -> dict[str, Any]:
    """The tags in use and how many models of the library carry each, most used first."""
    state = request.app.state
    counts = ModelNotes(state.db).tag_counts(record.id for record in state.registry.all())
    return {"tags": [{"tag": tag, "count": count} for tag, count in counts.items()]}


# ---------------------------------------------------------------------------
# Disk use
# ---------------------------------------------------------------------------


@router.get("/library/disk")
async def library_disk(request: Request) -> dict[str, Any]:
    """Disk use per model (largest first), per library folder and per drive.

    ``freed_by_delete_bytes`` is what deleting the model with its files gives
    back: a projector something else needs stays (``mmproj_kept`` is its file
    name, ``mmproj_wanted_by`` the model or file that needs it). A folder's
    ``leftovers_bytes`` is unfinished and moved-aside downloads (live ones
    included; ``GET /api/downloads/leftovers`` lists the stale ones) and
    ``other_bytes`` everything that belongs to no listed model.
    """
    state = request.app.state
    return await asyncio.to_thread(
        model_files.disk_use,
        state.config,
        state.registry.all(),
        state.registry.adapters(),
        state.registry.projector_wanted_by,
    )
