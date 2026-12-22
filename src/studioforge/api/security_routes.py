"""Accounts, API keys, the audit log, the doctor, the support bundle and ``/metrics``.

Everything that is about *who may use this server* and *whether it is healthy*,
as routes, so the CLI (``studioforge keys``, ``users``, ``doctor``,
``support-bundle``), the panel's Users & Keys and Diagnostics pages and an agent
all reach the same code.

Scopes (see ``api/auth.py:required_scope``): listing or changing keys, accounts,
the audit log, the doctor and the support bundle are ``admin``; ``/metrics`` and
``/api/auth/status`` are ``read``. A token is returned **once**, in the response to
the call that created it, and is never stored or logged; only its SHA-256 is.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Literal

from fastapi import APIRouter, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from studioforge import __version__
from studioforge.api.auth import (
    GUARD,
    auth_enforced,
    extract_key,
    extract_pin,
    has_admin_credential,
    is_admin_caller,
    principal_of,
    remote_services,
)
from studioforge.auditlog import AuditFilter, parse_when
from studioforge.authkeys import (
    LOCAL_ADMIN,
    SCOPE_ADDS,
    Principal,
    abilities,
    iso_time,
    lapse_notice,
    scopes_of,
)
from studioforge.core.accounts import WATCHDOG_NOT_TOLD
from studioforge.core.held_secrets import HeldSecrets
from studioforge.credential_guard import client_key
from studioforge.errors import AuthError, BadRequestError, StudioForgeError
from studioforge.logging import get_logger
from studioforge.tlsutil import describe_tls

log = get_logger(__name__)

router = APIRouter()
metrics_router = APIRouter()


def _state(request: Request) -> Any:
    return request.app.state


def _accounts(request: Request) -> Any:
    accounts = getattr(_state(request), "accounts", None)
    if accounts is None:
        raise StudioForgeError(
            "Accounts are not available on this server build.",
            code="internal_error",
            status_code=500,
        )
    return accounts


def _set_audit_target(request: Request, target: str) -> None:
    """Tell the audit middleware what this request acted on (never a secret)."""
    try:
        request.state.audit_target = target
    except AttributeError:  # an in-process stand-in request has no .state
        return


class CreateKeyBody(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    scope: Literal["read", "inference", "models", "admin"] = "inference"
    expires_in_days: float | None = Field(default=None, gt=0, le=3650)
    rate_limit_rpm: int | None = Field(default=None, ge=1)
    #: Told 14 days and 3 days before the key lapses, and when it does. Off when unset.
    notice_url: str | None = Field(default=None, max_length=512)


class RenewKeyBody(BaseModel):
    #: From now. Left out: as long as the key was made for, else 30 days.
    days: float | None = Field(default=None, gt=0, le=3650)
    #: Also when that is sooner than the expiry the key has.
    allow_shorter: bool = False


class RotateKeyBody(BaseModel):
    #: How long the old secret keeps working. 0 stops it now (a leaked key).
    overlap_hours: float = Field(default=24.0, ge=0, le=2160)
    #: Also give the key a new expiry; left out, it keeps the one it has.
    expires_in_days: float | None = Field(default=None, gt=0, le=3650)
    #: Rotate again inside an overlap, cutting off clients still on the older secret.
    replace_previous: bool = False


class UpdateKeyBody(BaseModel):
    """Only the fields that are sent change; ``null`` clears an expiry or a limit."""

    name: str | None = Field(default=None, min_length=1, max_length=80)
    expires_in_days: float | None = Field(default=None, gt=0, le=3650)
    rate_limit_rpm: int | None = Field(default=None, ge=1)
    end_overlap: bool = False
    notice_url: str | None = Field(default=None, max_length=512)


class CreateUserBody(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


# ---------------------------------------------------------------------------
# Posture
# ---------------------------------------------------------------------------


@router.get("/auth/status")
async def auth_status(request: Request) -> dict[str, Any]:
    """Whether credentials are required, who exists, and what is exposed.

    No secrets: counts, scopes and the fingerprint of the TLS certificate (which is
    public by nature). ``bind`` lists the listeners reachable from the network.
    """
    state = _state(request)
    config = state.config
    accounts = getattr(state, "accounts", None)
    who = principal_of(request)
    summary = accounts.summary() if accounts is not None else {}
    return {
        "auth_required": auth_enforced(config, accounts),
        "admin_credential_exists": has_admin_credential(config, accounts),
        "legacy_api_key_set": bool(config.server.api_key),
        "mcp_pin_set": bool(config.mcp.pin),
        "bind": {
            "gateway": config.server.host,
            "panel": config.gui.host if config.gui.enabled else None,
            "watchdog": config.watchdog.host if config.watchdog.enabled else None,
            "remote": [{"service": name, "host": host} for name, host in remote_services(config)],
        },
        "tls": describe_tls(config),
        # The caller's own credential, so a program can see its scope and when its key
        # lapses without being able to read anybody else's.
        "you": {
            "kind": who.kind,
            "id": who.id or None,
            "name": who.name,
            "scope": who.scope,
            "valid_until": who.valid_until,
            "previous_secret": who.previous_secret,
        }
        if who is not None
        else None,
        **summary,
    }


#: ``Principal.kind`` -> the caller kinds of the broker contract. ``server.api_key`` is a
#: key like any other to the program that holds it.
_WHOAMI_KINDS = {"key": "key", "legacy": "key", "owner": "owner", "local": "local"}


@router.get("/whoami")
async def whoami(request: Request) -> dict[str, Any]:
    """Which key this is and what it may do: what a program's "Test key" button needs.

    Any valid key may ask, about itself only, and no part of the key is in the answer.
    ``401 missing_api_key``: none arrived. ``401 invalid_api_key``, ``api_key_revoked``
    or ``api_key_expired``: one did, and that is what is wrong with it. On a server that
    needs no key, a call without one is answered with ``authenticated: false``.
    """
    state = _state(request)
    who = principal_of(request)
    presented = extract_key(request) or extract_pin(request)
    if who is None:  # an in-process call that never met the middleware
        who = LOCAL_ADMIN
    authenticated = who.kind in {"key", "legacy", "owner"}
    if presented and not authenticated:
        # An open server lets the call through whatever it carried; the question asked
        # here is about the key, and this one is nobody's.
        raise AuthError(
            "Incorrect API key provided. This server needs no key at the moment, but the one "
            "sent is not one of its keys.",
        )
    now = time.time()
    accounts = getattr(state, "accounts", None)
    record = None
    if who.id and who.kind in {"key", "legacy"} and accounts is not None:
        record = next((k for k in accounts.list_keys() if k.id == who.id), None)
    rotation = None
    if record is not None and record.rotated_at is not None:
        rotation = {
            "rotated_at": record.rotated_at,
            "this_secret": "previous" if who.previous_secret else "current",
            "previous_valid_until": record.public()["previous_valid_until"],
        }
    may = [text for scope in scopes_of(who.scope) for text in SCOPE_ADDS[scope]]
    answer: dict[str, Any] = {
        "schema": "studioforge.whoami/v1",
        "authenticated": authenticated,
        "principal": {
            "kind": _WHOAMI_KINDS.get(who.kind, "anonymous"),
            "key_id": who.id or None,
            "key_name": who.name if who.kind in {"key", "legacy"} else None,
            "expires_in_s": None
            if who.valid_until is None
            else max(0.0, round(who.valid_until - now, 1)),
            "replaced_by_rotation": who.previous_secret,
        },
        "scope": who.scope,
        "scopes": scopes_of(who.scope),
        "expires_at": who.valid_until,
        "last_used_at": who.last_used_at,
        "rate_limit_rpm": record.rate_limit_rpm if record is not None else None,
        "rotation": rotation,
        "may": abilities(who.scope),
        "may_text": may,
        "summary": _whoami_summary(who, authenticated, may),
        "server": {"product": "StudioForge", "version": __version__},
    }
    return answer


def _whoami_summary(who: Principal, authenticated: bool, may: list[str]) -> str:
    """The answer in one or two sentences, for a person."""
    if who.kind == "owner":
        subject = f"You are signed in as {who.name}"
    elif authenticated:
        subject = f"This is the key '{who.name}' and it works"
    else:
        subject = "This server needs no key at the moment, and none was sent"
    text = f"{subject}. It may {'; '.join(may)}." if authenticated else f"{subject}."
    notice = lapse_notice(who)
    return f"{text} Note: {notice}." if notice else text


@router.get("/auth/lockouts")
async def list_lockouts() -> dict[str, Any]:
    """The addresses refused for repeated wrong credentials, and for how much longer.

    A lockout is per address, so one program with a stale key shuts out everything
    else on its machine; this says which machine. The API and the panel's sign-in
    share it; the watchdog keeps its own.
    """
    return {"lockouts": GUARD.locked()}


@router.delete("/auth/lockouts/{address:path}")
async def clear_lockout(request: Request, address: str) -> dict[str, Any]:
    """Forget one address's failed attempts, so it may try again now."""
    bucket = client_key(address) or address
    _set_audit_target(request, bucket)
    return {"address": bucket, "cleared": GUARD.forget(bucket)}


# ---------------------------------------------------------------------------
# API keys
# ---------------------------------------------------------------------------


@router.get("/keys")
async def list_keys(request: Request) -> dict[str, Any]:
    """Every key (revoked ones included), without hashes or tokens."""
    accounts = _accounts(request)
    policy = accounts.policy
    rows = []
    for key in accounts.list_keys():
        row = key.public()
        if policy.installed and not key.revoked:
            # Only with a policy layer: what it says this key counts as (key_policy.py).
            row["policy"] = policy.describe(key.id, key.scope)
        rows.append(row)
    return {"keys": rows}


async def _change[T](accounts: Any, work: Callable[[], T]) -> tuple[T, dict[str, Any]]:
    """Make a change to the keys, then tell the watchdog, off the event loop.

    Returns the result and what the answer says about it: ``watchdog_updated``, and a
    ``warning`` when its key list could not be written (it is tried again).
    """
    with accounts.snapshot_later():
        result = work()
    told = await run_in_threadpool(accounts.sync_snapshot)
    return result, {
        "watchdog_updated": told,
        **({} if told else {"warning": WATCHDOG_NOT_TOLD}),
    }


@router.post("/keys")
async def create_key(request: Request, body: CreateKeyBody) -> dict[str, Any]:
    """Create a named, scoped key. The ``token`` in the answer is shown only now."""
    accounts = _accounts(request)
    principal = getattr(getattr(request, "state", None), "principal", None)
    (record, token), told = await _change(
        accounts,
        lambda: accounts.create_key(
            body.name,
            body.scope,
            expires_in_days=body.expires_in_days,
            rate_limit_rpm=body.rate_limit_rpm,
            created_by=principal.actor if principal else None,
            notice_url=body.notice_url,
        ),
    )
    _set_audit_target(request, f"{record.name} ({record.scope}) id={record.id}")
    return {
        "key": record.public(),
        "token": token,
        "note": "Copy the token now; it is not stored and cannot be shown again.",
        **told,
    }


@router.post("/keys/{key_id}/rotate")
async def rotate_key(
    request: Request, key_id: str, body: RotateKeyBody | None = None
) -> dict[str, Any]:
    """Give a key a new secret; the old one works for ``overlap_hours`` more.

    The key keeps its id, name, scope and limits, and the GPU leases and tenant
    registrations it owns. The ``token`` in the answer is shown only now.
    """
    accounts = _accounts(request)
    want = body or RotateKeyBody()
    (record, token), told = await _change(
        accounts,
        lambda: accounts.rotate_key(
            key_id,
            overlap_hours=want.overlap_hours,
            expires_in_days=want.expires_in_days,
            replace_previous=want.replace_previous,
        ),
    )
    _set_audit_target(request, f"{record.name} id={record.id} overlap_hours={want.overlap_hours:g}")
    public = record.public()
    return {
        "key": public,
        "token": token,
        "previous_valid_until": public["previous_valid_until"],
        "note": "Copy the token now; it is not stored and cannot be shown again.",
        **told,
    }


@router.post("/keys/{key_id}/renew")
async def renew_key(
    request: Request, key_id: str, body: RenewKeyBody | None = None
) -> dict[str, Any]:
    """Extend a key's life. The key itself, its scope and everything under it stay.

    ``changed: false`` when it already lasts longer; ``had_lapsed: true`` when it had
    expired and works again. A revoked key is refused.
    """
    want = body or RenewKeyBody()
    accounts = _accounts(request)
    done, told = await _change(
        accounts,
        lambda: accounts.renew_key(key_id, days=want.days, allow_shorter=want.allow_shorter),
    )
    _set_audit_target(request, done.audit_target)
    return {
        "key": done.key.public(),
        "previous_expires_at": done.previous_expires_at,
        "expires_at": done.key.expires_at,
        "had_lapsed": done.had_lapsed,
        "changed": done.changed,
        "message": done.message,
        **told,
    }


@router.patch("/keys/{key_id}")
async def update_key(request: Request, key_id: str, body: UpdateKeyBody) -> dict[str, Any]:
    """Rename a key, change its expiry or rate limit, or end a rotation's overlap."""
    accounts = _accounts(request)
    sent = body.model_dump(exclude_unset=True)
    if not sent:
        raise BadRequestError(
            "Nothing to change: send name, expires_in_days, rate_limit_rpm, end_overlap or "
            "notice_url.",
            code="invalid_request",
        )
    before = accounts.find_key(key_id)
    record, told = await _change(accounts, lambda: accounts.update_key(key_id, **sent))
    renamed = f" (was {before.name})" if before and before.name != record.name else ""
    if before and before.expires_at != record.expires_at:
        renamed += f" (expires {iso_time(before.expires_at)} -> {iso_time(record.expires_at)})"
    _set_audit_target(request, f"{record.name}{renamed} id={record.id}: {', '.join(sorted(sent))}")
    return {"key": record.public(), **told}


@router.delete("/keys/{key_id}")
async def revoke_key(request: Request, key_id: str) -> dict[str, Any]:
    """Revoke a key by id (or by name when unambiguous). Idempotent.

    ``watchdog_updated: false``: it no longer works here, but the recovery watchdog may
    take it until its key list can be written.
    """
    accounts = _accounts(request)
    record, told = await _change(accounts, lambda: accounts.revoke_key(key_id))
    if record is None:
        raise BadRequestError(
            f"There is no key '{key_id}', or several share that name (then use the id). List "
            "them with GET /api/keys.",
            code="invalid_request",
            param="key_id",
        )
    _set_audit_target(request, f"{record.name} id={record.id}")
    return {"key": record.public(), **told}


# ---------------------------------------------------------------------------
# Secrets the server itself holds
# ---------------------------------------------------------------------------


class SecretBody(BaseModel):
    #: Left out: let the server make one (``mcp.pin``, ``cli.key``).
    value: str | None = Field(default=None, max_length=4096)


def _held(request: Request) -> HeldSecrets:
    held = getattr(_state(request), "held_secrets", None)
    if held is None:
        raise StudioForgeError(
            "Stored secrets are not available on this server build.",
            code="internal_error",
            status_code=500,
        )
    return held


@router.get("/secrets")
async def list_secrets(request: Request) -> dict[str, Any]:
    """The secrets this server keeps: set or not, where, last test. Never a value."""
    return {"secrets": await run_in_threadpool(_held(request).list)}


@router.put("/secrets/{name}")
async def set_secret(request: Request, name: str, body: SecretBody) -> dict[str, Any]:
    """Set or replace one. ``generated`` is a PIN the server just made, shown only now."""
    held = _held(request)
    _set_audit_target(request, name)
    made = await run_in_threadpool(held.set, name, body.value)
    answer: dict[str, Any] = {"secret": held.describe(name)}
    if made is not None:
        answer["generated"] = made
    return answer


@router.post("/secrets/{name}/test")
async def test_secret(request: Request, name: str) -> dict[str, Any]:
    """Try one where it is used, changing nothing: ``ok`` (null: could not ask), ``message``."""
    _set_audit_target(request, name)
    return {"name": name, **await _held(request).test(name)}


@router.delete("/secrets/{name}")
async def remove_secret(request: Request, name: str) -> dict[str, Any]:
    """Forget one."""
    held = _held(request)
    _set_audit_target(request, name)
    await run_in_threadpool(held.remove, name)
    return {"secret": held.describe(name)}


# ---------------------------------------------------------------------------
# Accounts
# ---------------------------------------------------------------------------


@router.get("/users")
async def list_users(request: Request) -> dict[str, Any]:
    accounts = _accounts(request)
    return {"users": [a.public() for a in accounts.list_accounts()]}


@router.post("/users")
async def create_user(request: Request, body: CreateUserBody) -> dict[str, Any]:
    """Create an account. The first one is the owner (what the bind rule asks for)."""
    accounts = _accounts(request)
    account = await run_in_threadpool(accounts.create_account, body.username, body.password)
    _set_audit_target(request, f"{account.username} ({account.role})")
    return {"user": account.public()}


@router.post("/users/password")
async def change_password(request: Request, body: CreateUserBody) -> dict[str, Any]:
    """Set an account's password (``username`` + the new ``password``)."""
    accounts = _accounts(request)
    account = await run_in_threadpool(accounts.set_password, body.username, body.password)
    _set_audit_target(request, account.username)
    return {"user": account.public()}


# ---------------------------------------------------------------------------
# Audit, doctor, support bundle
# ---------------------------------------------------------------------------


@router.get("/audit")
async def audit_tail(
    request: Request,
    n: int = Query(100, ge=1, le=2000),
    actor: str | None = Query(None, description="Part of who: key:3f9a, owner:, legacy, cli."),
    action: str | None = Query(None, description="Part of what: /api/keys, mcp., panel.login."),
    result: str | None = Query(None, description="ok, denied, error or started."),
    surface: str | None = Query(None, description="api, panel, cli, watchdog, mcp:gateway, ..."),
    peer: str | None = Query(None, description="The caller's address, whole."),
    q: str | None = Query(None, description="Text anywhere in the entry."),
    since: str | None = Query(None, description="An age (24h, 7d) or an ISO date-time in UTC."),
    until: str | None = Query(None, description="The same forms as since."),
) -> dict[str, Any]:
    """The last ``n`` audit entries that match every filter given, oldest first."""
    audit = getattr(_state(request), "audit", None)
    if audit is None:
        return {"entries": []}
    try:
        where = AuditFilter(
            actor=actor,
            action=action,
            result=result,
            surface=surface,
            peer=peer,
            text=q,
            since=parse_when(since),
            until=parse_when(until),
        )
    except ValueError as exc:
        raise BadRequestError(str(exc), code="invalid_request", param="since") from exc
    # Rotated files are read too: tens of megabytes, so not on the event loop.
    if where == AuditFilter():
        return {"entries": await run_in_threadpool(audit.tail, n)}
    return {"entries": await run_in_threadpool(audit.search, where, n)}


@router.get("/doctor")
async def doctor(request: Request) -> dict[str, Any]:
    """The doctor report: ports, GPU, engine, disk, permissions, TLS, migrations, auth."""
    from studioforge.core.doctor import run_doctor

    state = _state(request)
    report = await run_in_threadpool(
        run_doctor,
        state.config,
        probe=getattr(state, "probe", None),
        engine_manager=getattr(state, "engine_manager", None),
        accounts=getattr(state, "accounts", None),
    )
    return report.to_dict()


@router.post("/support-bundle")
async def support_bundle(request: Request) -> Response:
    """A zip for bug reports: redacted config, doctor, versions, GPUs, log tails."""
    from studioforge.core.doctor import run_doctor
    from studioforge.core.support_bundle import build_bundle

    state = _state(request)

    def build() -> bytes:
        report = run_doctor(
            state.config,
            probe=getattr(state, "probe", None),
            engine_manager=getattr(state, "engine_manager", None),
            accounts=getattr(state, "accounts", None),
        ).to_dict()
        return build_bundle(state.config, doctor=report, probe=getattr(state, "probe", None))

    payload = await run_in_threadpool(build)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    _set_audit_target(request, f"{len(payload)} bytes")
    return Response(
        payload,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="studioforge-support-{stamp}.zip"'},
    )


# ---------------------------------------------------------------------------
# Prometheus
# ---------------------------------------------------------------------------


@metrics_router.get("/metrics", include_in_schema=True, tags=["health"])
async def metrics(request: Request) -> Response:
    """Prometheus text: gateway counters, GPU memory and every loaded model's own metrics."""
    from studioforge.core.metrics import render_metrics

    state = _state(request)
    # Who uses the server how much is an admin's to know, as on GET /api/usage; every
    # other line is the same for any key that may read.
    text = await render_metrics(state, per_key=is_admin_caller(request, state.config))
    return Response(text, media_type="text/plain; version=0.0.4; charset=utf-8")
