"""``/api/notices``: what a person would want to hear about (D104). Operator only.

Operator only because a notice can name an API key, a drive path or a download.
"""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Body, Query, Request

from studioforge.api.usage_routes import require_operator
from studioforge.errors import BadRequestError

router = APIRouter()


def _payload(state: Any, **filters: Any) -> dict[str, Any]:
    store = state.notices.store
    return {"notices": store.recent(**filters), **store.counts()}


@router.get("/notices")
async def list_notices(
    request: Request,
    unread: bool = Query(False, description="Only the ones not marked as read."),
    active: bool = Query(False, description="Only conditions that still hold."),
    limit: int = Query(100, ge=1, le=500),
) -> dict[str, Any]:
    """Notices, newest change first, with the unread and active counts.

    A notice is one episode of a condition: ``active`` while it holds,
    ``resolved_at`` once it ended. ``webhook`` says whether one is set and why the
    last send failed, naming its host only.
    """
    state = request.app.state
    require_operator(request, state.config, "reading notices")
    body = await asyncio.to_thread(_payload, state, unread=unread, active=active, limit=limit)
    body["enabled"] = state.config.notices.enabled
    body["webhook"] = state.notices.webhook_status()
    return body


@router.post("/notices/read")
async def mark_read(request: Request, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    """Mark notices as read: ``{"ids": [3, 4]}`` or ``{"all": true}``."""
    state = request.app.state
    require_operator(request, state.config, "marking notices as read")
    ids = payload.get("ids")
    if payload.get("all") is True and ids is None:
        wanted = None
    elif isinstance(ids, list) and ids and all(type(i) is int and 0 < i < 2**53 for i in ids):
        wanted = ids[:500]
    else:
        raise BadRequestError('send {"ids": [..]} (whole numbers) or {"all": true}', param="ids")
    changed = await asyncio.to_thread(state.notices.store.mark_read, wanted)
    counts = await asyncio.to_thread(state.notices.store.counts)
    return {"marked": changed, **counts}


@router.post("/notices/test")
async def test_webhook(request: Request) -> dict[str, Any]:
    """Send one test notice to ``notices.webhook_url`` now and say what happened."""
    state = request.app.state
    require_operator(request, state.config, "testing the notice webhook")
    result = await state.notices.test()
    request.state.audit_target = "ok" if result["ok"] else "failed"
    return result
