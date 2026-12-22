"""``GET /api/usage``: per-key, per-model, per-day totals (D102). Admin only."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Query, Request

from studioforge.api.auth import is_admin_caller
from studioforge.config import Config
from studioforge.core.usage import query_usage
from studioforge.errors import AuthError

router = APIRouter()


def require_operator(request: Request, config: Config, what: str) -> None:
    """403 unless the caller is an operator: an admin credential, or this machine.

    Checked in the handler because the middleware treats a ``GET`` as ``read``
    scope, and on an open install lets a remote caller through any route that is
    not on its list of box-changing prefixes.
    """
    if not is_admin_caller(request, config):
        raise AuthError(
            f"Refusing {what}: it needs an admin-scope key or an owner sign-in, or, on an "
            "install with no keys, a request from the server's own machine.",
            code="remote_admin_requires_credential",
            status_code=403,
        )


@router.get("/usage")
async def usage(
    request: Request,
    since: str | None = Query(None, alias="from", description="First UTC day, YYYY-MM-DD."),
    until: str | None = Query(None, alias="to", description="Last UTC day, YYYY-MM-DD."),
    key: str | None = Query(None, description="A key id or key name."),
    model: str | None = Query(None, description="An exact model id."),
    group_by: str | None = Query(
        None, description="Comma list of day, key, model (default all three)."
    ),
    limit: int = Query(1000, ge=1, le=10_000),
) -> dict[str, Any]:
    """Requests, tokens and errors by API key, model and day.

    ``unknown_usage_requests`` counts requests whose token numbers the engine did
    not report; they are not estimated into the token columns. No prompt or
    response text is stored.
    """
    state = request.app.state
    # Who used what is for the operator: a read or inference key does not see it,
    # and on an open install neither does another machine.
    require_operator(request, state.config, "reading per-key usage")
    recorder = state.usage
    await asyncio.to_thread(recorder.flush)
    result = await asyncio.to_thread(
        query_usage,
        state.db,
        since=since,
        until=until,
        key=key,
        model=model,
        group_by=group_by,
        limit=limit,
    )
    result["enabled"] = recorder.enabled
    result["retention_days"] = state.config.usage.retention_days
    return result
