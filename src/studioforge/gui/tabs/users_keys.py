"""Users & Keys: who may use this server, and with what.

The panel's face of :class:`studioforge.core.accounts.AccountStore` and the
``/api/keys`` and ``/api/users`` routes: the sign-in posture, the owner and
other accounts, and named, scoped API keys with the usual one-time token.

Rules that hold on every control here:

* **Admin first.** Each mutation calls :func:`require_local_admin` before it
  touches the store, exactly as the other pages do, then the same route handler
  the HTTP API uses (so validation cannot drift), then writes an audit line with
  the signed-in actor and ``surface='panel'``.
* **A token is shown once.** The new key's token goes to the one-time dialog and
  nowhere else: not a table, not a notification, not a log line, not the audit
  trail. Hashes never leave the store.
* **Passwords stay out of the audit trail and the logs.** Only the account name
  is recorded.
"""

from __future__ import annotations

from typing import Any

from nicegui import ui
from pydantic import ValidationError

from studioforge.api.auth import GUARD, _matches, auth_enforced, remote_services
from studioforge.auditlog import AuditFilter, parse_when
from studioforge.authkeys import RESERVED_KEY_NAMES, SCOPE_ADDS, iso_time, scopes_of
from studioforge.errors import AuthError, StudioForgeError
from studioforge.gui.tabs import (
    GuiContext,
    api_request,
    audit_panel,
    held_secrets_panel,
    key_policy_panel,
    notify_error,
    panel_guard,
    remote_viewer_banner,
    require_local_admin,
    run_blocking,
    usage_panel,
    viewer_actor,
    viewer_label,
    viewer_may_change_box,
)
from studioforge.gui.tabs.widgets import (
    DASH,
    confirm,
    fmt_ts,
    one_time_secret_dialog,
)
from studioforge.logging import get_logger

log = get_logger(__name__)

SCOPES = ("read", "inference", "models", "admin")

SCOPE_HELP = {
    "read": "can look at status and lists, and read metrics",
    "inference": "can also chat with models and load them",
    "models": "can also download models (and cancel downloads), nothing more",
    "admin": "can change settings, delete models and manage keys",
}

AUDIT_ROWS = 50

#: What the audit filter offers for "result" and for the time window.
AUDIT_RESULTS = {
    "": "Any result",
    "ok": "Done",
    "started": "Started",
    "denied": "Refused",
    "error": "Failed",
}
AUDIT_PERIODS = {
    "": "Any time",
    "1h": "Last hour",
    "24h": "Last 24 hours",
    "7d": "Last 7 days",
    "30d": "Last 30 days",
}

#: How long a rotated key's old secret may keep working, as the rotate dialog offers it.
OVERLAP_CHOICES = {
    24: "24 hours",
    168: "7 days",
    720: "30 days",
    0: "Stop it now (the secret leaked)",
}


# ---------------------------------------------------------------------------
# Data (pure enough to test without a page)
# ---------------------------------------------------------------------------


def _accounts(ctx: GuiContext) -> Any:
    accounts = getattr(ctx.api_state, "accounts", None)
    if accounts is None:
        raise StudioForgeError(
            "Accounts are not available on this server build.",
            code="internal_error",
            status_code=500,
        )
    return accounts


def key_state(row: dict[str, Any]) -> str:
    """``revoked``, ``expired`` or ``active`` for a ``KeyRecord.public()`` row."""
    if row.get("revoked"):
        return "revoked"
    if row.get("expired"):
        return "expired"
    return "active"


def policy_shown(ctx: GuiContext) -> bool:
    """Whether the page has anything to say about priority: a policy layer is installed
    (:mod:`studioforge.key_policy`) and the viewer is an admin."""
    accounts = getattr(ctx.api_state, "accounts", None)
    policy = getattr(accounts, "policy", None)
    return bool(policy is not None and policy.installed and viewer_may_change_box(ctx))


def key_rows(ctx: GuiContext) -> list[dict[str, Any]]:
    """The keys table rows. Built from ``KeyRecord.public()``: no hash, no token."""
    accounts = getattr(ctx.api_state, "accounts", None)
    if accounts is None:
        return []
    with_policy = policy_shown(ctx)
    rows: list[dict[str, Any]] = []
    for record in accounts.list_keys():
        public = record.public()
        counts_as = None
        if with_policy and not record.revoked:
            counts_as = accounts.policy.describe(record.id, record.scope)
        rows.append(
            {
                "id": public["id"],
                "name": public["name"],
                "scope": public["scope"],
                "may": SCOPE_HELP.get(public["scope"], ""),
                "policy": str((counts_as or {}).get("summary") or ""),
                "prefix": f"{public['prefix']}…",
                "created": fmt_ts(public["created_at"]),
                "last_used": fmt_ts(public["last_used_at"], empty="never")
                + (f" from {public['last_used_from']}" if public["last_used_from"] else ""),
                "expires": fmt_ts(public["expires_at"], empty="never"),
                "rpm": public["rate_limit_rpm"] or "no limit",
                "state": key_state(public),
                "notes": " ".join(w["message"] for w in public["warnings"]),
                "old_until": fmt_ts(public["previous_valid_until"], empty=""),
                # The server manages these two itself; they can only be revoked.
                "managed": record.name in RESERVED_KEY_NAMES,
                "renewable": public["expires_at"] is not None,
                "renewal_days": public["renewal_days"],
                "notice_url": public["notice_url"] or "",
            }
        )
    return rows


def account_rows(ctx: GuiContext) -> list[dict[str, Any]]:
    accounts = getattr(ctx.api_state, "accounts", None)
    if accounts is None:
        return []
    return [
        {
            "username": a.username,
            "role": a.role,
            "created": fmt_ts(a.created_at),
            "last_login": fmt_ts(a.last_login_at, empty="never"),
            "state": "disabled" if a.disabled else "active",
        }
        for a in accounts.list_accounts()
    ]


def auth_posture(ctx: GuiContext) -> dict[str, Any]:
    """What ``GET /api/auth/status`` reports, assembled from the same pieces."""
    config = ctx.config
    accounts = getattr(ctx.api_state, "accounts", None)
    summary = accounts.summary() if accounts is not None else {}
    return {
        "auth_required": auth_enforced(config, accounts),
        "legacy_api_key_set": bool(config.server.api_key),
        "mcp_pin_set": bool(config.mcp.pin),
        "remote": [{"service": name, "host": host} for name, host in remote_services(config)],
        **summary,
    }


def posture_lines(posture: dict[str, Any]) -> list[tuple[str, str, str]]:
    """``(icon, colour, text)`` lines for the posture card."""
    lines: list[tuple[str, str, str]] = []
    if posture.get("auth_required"):
        lines.append(("lock", "positive", "Sign-in is required to use the API and this panel."))
    else:
        lines.append(
            (
                "lock_open",
                "warning",
                "No sign-in is required yet: anyone on this computer can use the server. Create an "
                "owner account or a key before you share it on your network.",
            )
        )
    owner = posture.get("owner_exists")
    lines.append(
        (
            "person" if owner else "person_off",
            "positive" if owner else "warning",
            f"Owner account: {'created' if owner else 'none yet'} "
            f"({posture.get('accounts', 0)} account(s)).",
        )
    )
    scopes = posture.get("keys_by_scope") or {}
    by_scope = ", ".join(f"{n} {s}" for s, n in scopes.items() if n) or "none"
    lines.append(
        (
            "vpn_key",
            "primary",
            f"API keys: {posture.get('keys_active', 0)} active ({by_scope}), "
            f"{posture.get('keys_revoked', 0)} revoked.",
        )
    )
    lines.append(
        (
            "key",
            "primary",
            f"Secrets are stored in: {posture.get('secret_backend', 'unknown')}.",
        )
    )
    if posture.get("legacy_api_key_set"):
        lines.append(
            (
                "history",
                "warning",
                "The old shared server key (server.api_key) is set. It still works but is "
                "deprecated: make named keys below and clear it.",
            )
        )
    if posture.get("mcp_pin_set"):
        lines.append(
            (
                "history",
                "warning",
                "The MCP pairing PIN is set. It still works but is deprecated: give agents a "
                "scoped key instead.",
            )
        )
    for item in posture.get("remote") or []:
        lines.append(
            ("public", "info", f"{item['service'].capitalize()} listens on {item['host']}.")
        )
    return lines


def _friendly(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        where = ".".join(str(x) for x in err.get("loc", ()) if x != "body")
        parts.append(f"{where}: {err.get('msg', 'is not valid')}" if where else err.get("msg", ""))
    return "That value is not allowed (" + "; ".join(parts) + ")."


# ---------------------------------------------------------------------------
# Mutations: admin check -> route handler -> audit line
# ---------------------------------------------------------------------------


async def create_key(
    ctx: GuiContext,
    name: str,
    scope: str,
    *,
    expires_in_days: float | None = None,
    rate_limit_rpm: int | None = None,
) -> tuple[dict[str, Any], str]:
    """Create a scoped key. Returns ``(public row, token)``; the token is for the dialog only."""
    require_local_admin(ctx, "create an API key", audit=False)
    from studioforge.api.security_routes import CreateKeyBody
    from studioforge.api.security_routes import create_key as route

    try:
        body = CreateKeyBody(
            name=(name or "").strip(),
            scope=scope,  # type: ignore[arg-type]
            expires_in_days=expires_in_days or None,
            rate_limit_rpm=int(rate_limit_rpm) if rate_limit_rpm else None,
        )
    except ValidationError as exc:
        raise StudioForgeError(_friendly(exc), code="invalid_request", status_code=400) from exc
    payload = await route(api_request(ctx), body)
    record = dict(payload["key"])
    audit_panel(ctx, "panel.key.create", f"{record['name']} ({record['scope']}) id={record['id']}")
    return record, str(payload["token"])


def _warn_not_told(payload: dict[str, Any]) -> None:
    """Say so when the watchdog's key list could not be written with the change."""
    if payload.get("warning"):
        ui.notify(str(payload["warning"]), type="warning", multi_line=True, close_button=True)


async def revoke_key(ctx: GuiContext, key_id: str) -> dict[str, Any]:
    require_local_admin(ctx, "revoke an API key", audit=False)
    from studioforge.api.security_routes import revoke_key as route

    payload = await route(api_request(ctx), key_id)
    record = dict(payload["key"])
    audit_panel(ctx, "panel.key.revoke", f"{record['name']} id={record['id']}")
    _warn_not_told(payload)
    return record


async def rotate_key(
    ctx: GuiContext, key_id: str, *, overlap_hours: float, replace_previous: bool = False
) -> tuple[dict[str, Any], str]:
    """A new secret for a key. Returns ``(public row, token)``; the token is for the dialog only."""
    require_local_admin(ctx, "rotate an API key", audit=False)
    from studioforge.api.security_routes import RotateKeyBody
    from studioforge.api.security_routes import rotate_key as route

    body = RotateKeyBody(overlap_hours=overlap_hours, replace_previous=replace_previous)
    payload = await route(api_request(ctx), key_id, body)
    record = dict(payload["key"])
    audit_panel(
        ctx,
        "panel.key.rotate",
        f"{record['name']} id={record['id']} overlap_hours={overlap_hours:g}",
    )
    _warn_not_told(payload)
    return record, str(payload["token"])


async def update_key(ctx: GuiContext, key_id: str, changes: dict[str, Any]) -> dict[str, Any]:
    """Rename a key, change its expiry or limit, or end an overlap (``changes`` as the route)."""
    require_local_admin(ctx, "change an API key", audit=False)
    from studioforge.api.security_routes import UpdateKeyBody
    from studioforge.api.security_routes import update_key as route

    try:
        body = UpdateKeyBody(**changes)
    except ValidationError as exc:
        raise StudioForgeError(_friendly(exc), code="invalid_request", status_code=400) from exc
    payload = await route(api_request(ctx), key_id, body)
    record = dict(payload["key"])
    audit_panel(
        ctx,
        "panel.key.update",
        f"{record['name']} id={record['id']}: {', '.join(sorted(changes))}",
    )
    return record


async def renew_key(ctx: GuiContext, key_id: str, days: float | None) -> str:
    """Extend a key's life; returns the sentence that says what happened."""
    require_local_admin(ctx, "renew an API key", audit=False)
    from studioforge.api.security_routes import RenewKeyBody
    from studioforge.api.security_routes import renew_key as route

    payload = await route(api_request(ctx), key_id, RenewKeyBody(days=days))
    record = payload["key"]
    if payload["changed"]:
        audit_panel(
            ctx,
            "panel.key.renew",
            f"{record['name']} id={record['id']}: expires "
            f"{iso_time(payload['previous_expires_at'])} -> {iso_time(payload['expires_at'])}",
        )
    return f"{record['name']}: {payload['message']}"


def may_do(scope: str) -> str:
    """Everything a scope allows, in the words ``GET /api/whoami`` uses."""
    return "It may " + "; ".join(t for s in scopes_of(scope) for t in SCOPE_ADDS[s]) + "."


def test_row(ctx: GuiContext, key_id: str) -> str:
    """What "Test" says about a key of the list. The server keeps no secret to try, so it
    answers from what it knows: whether a client with it gets in, and what it may do."""
    accounts = _accounts(ctx)
    record = next((k for k in accounts.list_keys() if k.id == key_id), None)
    if record is None:
        return "This key no longer exists."
    if record.revoked:
        return "A client that sends this key is refused: it was revoked."
    if record.expired():
        return (
            "A client that sends this key is refused: it has expired. Renew it to let it back in."
        )
    text = [f"A client that sends this key gets in. {may_do(record.scope)}"]
    if record.last_used_at is None:
        text.append("Nothing has used it yet.")
    else:
        where = f" from {record.last_used_from}" if record.last_used_from else ""
        text.append(f"It was last used {fmt_ts(record.last_used_at)}{where}.")
    if policy_shown(ctx):
        summary = (accounts.policy.describe(record.id, record.scope) or {}).get("summary")
        if summary:
            text.append(str(summary))
    return " ".join([*text, *(w["message"] for w in record.public()["warnings"])])


test_row.__test__ = False  # type: ignore[attr-defined]  # not a pytest test


def check_token(ctx: GuiContext, token: str) -> tuple[bool, str]:
    """Whether a pasted key works here, and which one it is. Nothing is stored or logged."""
    require_local_admin(ctx, "test a key", audit=False)
    text = (token or "").strip()
    config = ctx.config
    try:
        found = _accounts(ctx).authenticate(text, count=False)
        if (
            found is None
            and text
            and config.server.api_key
            and _matches(text, config.server.api_key)
        ):
            _accounts(ctx).authenticate_legacy(text, count=False)
            return True, (
                "It works. It is the shared server key (server.api_key), with full admin access. "
                "It is deprecated: give each program a key of its own."
            )
    except AuthError as exc:
        return False, f"It does not work. {exc.message}"
    if found is None and text and config.mcp.pin and _matches(text, str(config.mcp.pin)):
        return True, "It is the MCP pairing PIN: it opens the MCP tools with admin rights, only."
    if found is None:
        return False, "It does not work: this server does not know it."
    return True, f"It works. It is the key '{found.name}'. {may_do(found.scope)}"


def clear_lockout(ctx: GuiContext, address: str) -> bool:
    require_local_admin(ctx, "clear a lockout", address)
    return GUARD.forget(address)


def _check_passwords(password: str, again: str) -> None:
    if password != again:
        raise StudioForgeError(
            "The two passwords do not match. Type the same password in both boxes.",
            code="invalid_request",
            status_code=400,
        )


async def create_account(
    ctx: GuiContext, username: str, password: str, again: str
) -> dict[str, Any]:
    require_local_admin(ctx, "create an account", audit=False)
    _check_passwords(password, again)
    from studioforge.api.security_routes import CreateUserBody, create_user

    try:
        body = CreateUserBody(username=(username or "").strip(), password=password)
    except ValidationError as exc:
        raise StudioForgeError(
            "Enter a username (up to 64 characters) and a password.",
            code="invalid_request",
            status_code=400,
        ) from exc
    payload = await create_user(api_request(ctx), body)
    user = dict(payload["user"])
    audit_panel(ctx, "panel.account.create", f"{user['username']} ({user['role']})")
    return user


async def change_password(
    ctx: GuiContext, username: str, password: str, again: str
) -> dict[str, Any]:
    require_local_admin(ctx, "change a password", audit=False)
    _check_passwords(password, again)
    from studioforge.api.security_routes import CreateUserBody
    from studioforge.api.security_routes import change_password as route

    try:
        body = CreateUserBody(username=(username or "").strip(), password=password)
    except ValidationError as exc:
        raise StudioForgeError(
            "Choose an account and enter the new password.", code="invalid_request", status_code=400
        ) from exc
    payload = await route(api_request(ctx), body)
    user = dict(payload["user"])
    audit_panel(ctx, "panel.account.password", user["username"])
    return user


def audit_rows(
    ctx: GuiContext, n: int = AUDIT_ROWS, *, text: str = "", result: str = "", period: str = ""
) -> list[dict[str, Any]]:
    """The newest ``n`` audit entries that match, newest first."""
    audit = getattr(ctx.api_state, "audit", None)
    if audit is None:
        return []
    try:
        where = AuditFilter(text=text or None, result=result or None, since=parse_when(period))
        return list(reversed(audit.search(where, n)))
    except Exception as exc:  # noqa: BLE001
        log.debug("could not read the audit log", error=str(exc))
        return []


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def posture_card(ctx: GuiContext) -> None:
    with ui.card().classes("w-full"):
        ui.label("Who can use this server").classes("text-lg font-medium")
        for icon, colour, text in posture_lines(auth_posture(ctx)):
            with ui.row().classes("w-full items-start gap-2 no-wrap"):
                ui.icon(icon, color=colour, size="1.1rem").props('aria-hidden="true"')
                ui.label(text).classes("text-sm")
        ui.label(f"You are signed in as: {viewer_label(ctx)}").classes("text-xs opacity-70")


def _accounts_card(ctx: GuiContext, refresh: Any) -> None:
    rows = account_rows(ctx)
    with ui.card().classes("w-full"):
        ui.label("Accounts").classes("text-lg font-medium")
        ui.label(
            "The first account is the owner. Accounts sign in to this panel with a username and "
            "password."
        ).classes("text-xs opacity-70")
        if rows:
            ui.table(
                columns=[
                    {"name": "username", "label": "Username", "field": "username", "align": "left"},
                    {"name": "role", "label": "Role", "field": "role", "align": "left"},
                    {"name": "created", "label": "Created", "field": "created", "align": "left"},
                    {
                        "name": "last_login",
                        "label": "Last sign-in",
                        "field": "last_login",
                        "align": "left",
                    },
                    {"name": "state", "label": "State", "field": "state", "align": "left"},
                ],
                rows=rows,
                row_key="username",
            ).props("dense flat").classes("w-full")
        else:
            ui.label("No accounts yet.").classes("text-sm opacity-70")

        with ui.expansion("Create an account", icon="person_add").classes("w-full"):
            username = ui.input("Username").props('dense outlined autocomplete="off"')
            password = ui.input("Password", password=True, password_toggle_button=True).props(
                'dense outlined autocomplete="new-password"'
            )
            again = ui.input("Type the password again", password=True).props(
                'dense outlined autocomplete="new-password"'
            )

            async def make() -> None:
                try:
                    user = await create_account(ctx, username.value, password.value, again.value)
                except Exception as exc:  # noqa: BLE001
                    notify_error(exc, what="create account")
                    return
                ui.notify(
                    f"Account '{user['username']}' created ({user['role']}).", type="positive"
                )
                refresh()

            for field in (username, password, again):
                field.on("keydown.enter", make)
            ui.button("Create account", icon="person_add", on_click=make).props(
                "color=primary dense"
            )

        if rows:
            with ui.expansion("Change a password", icon="password").classes("w-full"):
                who = ui.select(
                    [row["username"] for row in rows], value=rows[0]["username"], label="Account"
                ).props("dense outlined")
                new = ui.input("New password", password=True, password_toggle_button=True).props(
                    'dense outlined autocomplete="new-password"'
                )
                repeat = ui.input("Type the new password again", password=True).props(
                    'dense outlined autocomplete="new-password"'
                )

                async def change() -> None:
                    try:
                        user = await change_password(ctx, who.value, new.value, repeat.value)
                    except Exception as exc:  # noqa: BLE001
                        notify_error(exc, what="change password")
                        return
                    ui.notify(
                        f"Password for '{user['username']}' changed. Everyone signed in with the "
                        "old password has to sign in again.",
                        type="positive",
                        multi_line=True,
                    )
                    refresh()

                for field in (new, repeat):
                    field.on("keydown.enter", change)
                ui.button("Change password", icon="password", on_click=change).props(
                    "color=primary dense"
                )


def _keys_card(ctx: GuiContext, refresh: Any) -> None:
    rows = key_rows(ctx)
    with ui.card().classes("w-full"):
        ui.label("API keys").classes("text-lg font-medium")
        ui.label(
            "A key lets a program use the server without a password. Give each program its own "
            "key with the smallest scope that works, so you can revoke one without touching the "
            "others."
        ).classes("text-xs opacity-70")
        if rows:
            table = (
                ui.table(
                    columns=[
                        {"name": "name", "label": "Name", "field": "name", "align": "left"},
                        {"name": "scope", "label": "Scope", "field": "scope", "align": "left"},
                        {
                            "name": "prefix",
                            "label": "Starts with",
                            "field": "prefix",
                            "align": "left",
                        },
                        {
                            "name": "created",
                            "label": "Created",
                            "field": "created",
                            "align": "left",
                        },
                        {
                            "name": "last_used",
                            "label": "Last used",
                            "field": "last_used",
                            "align": "left",
                        },
                        {
                            "name": "expires",
                            "label": "Expires",
                            "field": "expires",
                            "align": "left",
                        },
                        *(
                            [
                                {
                                    "name": "policy",
                                    "label": "Counts as",
                                    "field": "policy",
                                    "align": "left",
                                    "style": "white-space: normal; min-width: 12rem",
                                }
                            ]
                            if policy_shown(ctx)
                            else []
                        ),
                        {"name": "notes", "label": "Check", "field": "notes", "align": "left"},
                        {"name": "rpm", "label": "Requests/min", "field": "rpm", "align": "left"},
                        {"name": "state", "label": "State", "field": "state", "align": "left"},
                        {"name": "actions", "label": "", "field": "id", "align": "right"},
                    ],
                    rows=rows,
                    row_key="id",
                )
                .props("dense flat")
                .classes("w-full")
            )
            table.add_slot(
                "body-cell-scope",
                """
                <q-td :props="props" style="white-space: normal; min-width: 10rem">
                  <div>{{ props.row.scope }}</div>
                  <div class="text-xs opacity-70">{{ props.row.may }}</div>
                </q-td>
                """,
            )
            table.add_slot(
                "body-cell-notes",
                """
                <q-td :props="props" style="white-space: normal; min-width: 12rem">
                  <div class="text-warning">{{ props.row.notes }}</div>
                  <div v-if="props.row.old_until">
                    Old secret works until {{ props.row.old_until }}
                  </div>
                </q-td>
                """,
            )
            table.add_slot(
                "body-cell-actions",
                """
                <q-td :props="props">
                  <q-btn v-if="props.row.state !== 'revoked'" flat dense
                         label="Test" :aria-label="'Test key ' + props.row.name"
                         @click="() => $parent.$emit('test', props.row.id)" />
                  <q-btn v-if="props.row.renewable && props.row.state !== 'revoked'
                               && !props.row.managed"
                         flat dense
                         :color="props.row.state === 'expired' ? 'primary' : undefined"
                         label="Renew" :aria-label="'Renew key ' + props.row.name"
                         @click="() => $parent.$emit('renew', props.row.id)" />
                  <q-btn v-if="props.row.state !== 'revoked' && !props.row.managed" flat dense
                         label="Edit" :aria-label="'Edit key ' + props.row.name"
                         @click="() => $parent.$emit('edit', props.row.id)" />
                  <q-btn v-if="props.row.state === 'active' && !props.row.managed" flat dense
                         label="Rotate" :aria-label="'New secret for key ' + props.row.name"
                         @click="() => $parent.$emit('rotate', props.row.id)" />
                """
                + (
                    """
                  <q-btn v-if="props.row.state === 'active'" flat dense
                         label="Priority" :aria-label="'Priority of key ' + props.row.name"
                         @click="() => $parent.$emit('policy', props.row.id)" />
                """
                    if policy_shown(ctx)
                    else ""
                )
                + """
                  <q-btn v-if="props.row.state !== 'revoked'" flat dense color="negative"
                         label="Revoke" :aria-label="'Revoke key ' + props.row.name"
                         @click="() => $parent.$emit('revoke', props.row.id)" />
                </q-td>
                """,
            )

            async def ask_revoke(event: Any) -> None:
                key_id = str(event.args)
                row = next((r for r in rows if r["id"] == key_id), None)
                if row is None:
                    return
                own = viewer_actor() == f"key:{key_id}"
                body = (
                    f"Anything using the key '{row['name']}' stops working immediately. This "
                    "cannot be undone; you would make a new key."
                )
                if own:
                    body += " You are signed in with this key, so you will be signed out."
                if not await confirm(f"Revoke '{row['name']}'?", body, action="Revoke key"):
                    return
                try:
                    await revoke_key(ctx, key_id)
                except Exception as exc:  # noqa: BLE001
                    notify_error(exc, what="revoke key")
                    return
                ui.notify(f"Key '{row['name']}' revoked.", type="positive")
                refresh()

            def open_for(event: Any, dialog: Any) -> None:
                row = next((r for r in rows if r["id"] == str(event.args)), None)
                if row is not None:
                    dialog(ctx, row, refresh)

            table.on("revoke", ask_revoke)
            table.on("rotate", lambda event: open_for(event, rotate_key_dialog))
            table.on("renew", lambda event: open_for(event, renew_key_dialog))
            table.on("edit", lambda event: open_for(event, edit_key_dialog))
            table.on("policy", lambda event: open_for(event, key_policy_panel.policy_dialog))
            table.on(
                "test",
                lambda event: ui.notify(
                    test_row(ctx, str(event.args)), multi_line=True, close_button=True, timeout=0
                ),
            )
        else:
            ui.label("No keys yet.").classes("text-sm opacity-70")

        create_key_form(ctx, refresh)
        _check_token_form(ctx)


def _check_token_form(ctx: GuiContext) -> None:
    """Paste a key you found somewhere: does it work here, and which one is it?"""
    with ui.expansion("Test a key", icon="fact_check").classes("w-full"):
        field = ui.input("Paste the key", password=True).props('dense outlined autocomplete="off"')
        verdict = ui.label("").classes("text-sm")

        def check() -> None:
            token = field.value or ""
            field.set_value("")  # it has no business staying on the page
            try:
                works, text = check_token(ctx, token)
            except Exception as exc:  # noqa: BLE001
                notify_error(exc, what="test a key")
                return
            verdict.set_text(text)
            verdict.classes(
                add="text-positive" if works else "text-negative",
                remove="text-negative" if works else "text-positive",
            )

        field.on("keydown.enter", check)
        ui.button("Test this key", icon="fact_check", on_click=check).props("outline dense")


def rotate_key_dialog(ctx: GuiContext, row: dict[str, Any], refresh: Any) -> None:
    """Ask how long the old secret should live, then show the new one once."""
    with ui.dialog() as dialog, ui.card().classes("min-w-[24rem] max-w-[34rem]"):
        ui.label(f"New secret for '{row['name']}'").classes("font-medium")
        ui.label(
            "The key stays the same: its name, scope and leases do not change. Give the new "
            "secret to every program that uses this key before the old one stops."
        ).classes("text-sm opacity-80")
        overlap = ui.select(
            dict(OVERLAP_CHOICES), value=24, label="Keep the old secret working for"
        ).props("dense outlined")
        replace = None
        if row["old_until"]:
            replace = ui.checkbox(
                f"This key was given a new secret already, and the one before works until "
                f"{row['old_until']}. Stop that one now."
            )

        async def make() -> None:
            try:
                record, token = await rotate_key(
                    ctx,
                    row["id"],
                    overlap_hours=float(overlap.value),
                    replace_previous=bool(replace.value) if replace is not None else False,
                )
            except Exception as exc:  # noqa: BLE001
                notify_error(exc, what="make a new secret")
                return
            dialog.close()
            until = fmt_ts(record["previous_valid_until"], empty="")
            one_time_secret_dialog(
                f"New secret for '{record['name']}'",
                token,
                hint=(
                    f"The old secret keeps working until {until}."
                    if until
                    else "The old secret has stopped working."
                ),
            )
            refresh()

        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Cancel", on_click=dialog.close).props("flat")
            ui.button("Make a new secret", icon="autorenew", on_click=make).props("color=primary")
    dialog.open()


def renew_key_dialog(ctx: GuiContext, row: dict[str, Any], refresh: Any) -> None:
    """Ask for how long, then extend the key's life."""
    with ui.dialog() as dialog, ui.card().classes("min-w-[22rem] max-w-[32rem]"):
        ui.label(f"Renew '{row['name']}'").classes("font-medium")
        lapsed = row["state"] == "expired"
        ui.label(
            f"It {'lapsed' if lapsed else 'expires'} on {row['expires']}. The key itself does not "
            "change, so nothing that uses it has to be touched."
            + (" Programs that still have it get back in." if lapsed else "")
        ).classes("text-sm opacity-80")
        days = ui.number(
            "Days from now", value=round(row["renewal_days"], 2), min=0.01, max=3650
        ).props("dense outlined")

        async def save() -> None:
            try:
                text = await renew_key(ctx, row["id"], float(days.value or 0) or None)
            except Exception as exc:  # noqa: BLE001
                notify_error(exc, what="renew key")
                return
            ui.notify(text, type="positive", multi_line=True)
            dialog.close()
            refresh()

        days.on("keydown.enter", save)
        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Cancel", on_click=dialog.close).props("flat")
            ui.button("Renew", icon="update", on_click=save).props("color=primary")
    dialog.open()


def edit_key_dialog(ctx: GuiContext, row: dict[str, Any], refresh: Any) -> None:
    """Rename a key, change its expiry or its limit, or stop a rotated key's old secret."""
    with ui.dialog() as dialog, ui.card().classes("min-w-[24rem] max-w-[34rem]"):
        ui.label(f"Edit '{row['name']}'").classes("font-medium")
        name = ui.input("Key name", value=row["name"]).props('dense outlined autocomplete="off"')
        expiry = ui.select(
            {
                "keep": f"Keep as it is ({row['expires']})",
                "days": "Expire a number of days from now",
                "never": "Never expire",
            },
            value="keep",
            label="Expiry",
        ).props("dense outlined")
        days = ui.number("Days from now", value=90, min=1, precision=0).props("dense outlined")
        days.bind_visibility_from(expiry, "value", value="days")
        limit = row["rpm"] if isinstance(row["rpm"], int) else None
        rpm = ui.number(
            "Requests per minute (empty = no limit)", value=limit, min=0, precision=0
        ).props("dense outlined clearable")
        notice = ui.input(
            "Tell its owner before it lapses, at this URL (empty = off)", value=row["notice_url"]
        ).props('dense outlined autocomplete="off"')
        ui.label(
            "A short message is sent there 14 days before, 3 days before and when it lapses. It "
            "never holds the key. The address must be this computer, the tailnet, or a host in "
            "tenants.allowed_hosts."
        ).classes("text-xs opacity-70")
        stop_old = (
            ui.checkbox(f"Stop the old secret now (it works until {row['old_until']})")
            if row["old_until"]
            else None
        )

        async def save() -> None:
            changes: dict[str, Any] = {}
            if (name.value or "").strip() != row["name"]:
                changes["name"] = (name.value or "").strip()
            if expiry.value == "never":
                changes["expires_in_days"] = None
            elif expiry.value == "days":
                changes["expires_in_days"] = float(days.value or 0)
            wanted = int(rpm.value) if rpm.value else None
            if wanted != limit:
                changes["rate_limit_rpm"] = wanted
            if (notice.value or "").strip() != row["notice_url"]:
                changes["notice_url"] = (notice.value or "").strip() or None
            if stop_old is not None and stop_old.value:
                changes["end_overlap"] = True
            if changes:
                try:
                    await update_key(ctx, row["id"], changes)
                except Exception as exc:  # noqa: BLE001
                    notify_error(exc, what="edit key")
                    return
                ui.notify(f"Key '{changes.get('name', row['name'])}' saved.", type="positive")
            dialog.close()
            refresh()

        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Cancel", on_click=dialog.close).props("flat")
            ui.button("Save", icon="save", on_click=save).props("color=primary")
    dialog.open()


def _lockouts_card(ctx: GuiContext, refresh: Any) -> None:
    """Addresses shut out for wrong credentials. Drawn only when there are any."""
    locked = GUARD.locked()
    if not locked:
        return
    with ui.card().classes("w-full"):
        ui.label("Locked out").classes("text-lg font-medium")
        ui.label(
            "These addresses sent a wrong key or password too often. Until the wait ends, only "
            "programs there with a valid key get in; look for the one with an old key."
        ).classes("text-xs opacity-70")
        for item in locked:
            address = str(item["address"])

            def clear(address: str = address) -> None:
                try:
                    clear_lockout(ctx, address)
                except Exception as exc:  # noqa: BLE001
                    notify_error(exc, what="clear lockout")
                    return
                ui.notify(f"{address} may try again now.", type="positive")
                refresh()

            with ui.row().classes("w-full items-center gap-2"):
                ui.icon("block", color="warning").props('aria-hidden="true"')
                ui.label(
                    f"{address}: {item['failures']} wrong attempts, "
                    f"{item['retry_after_s']} seconds left"
                ).classes("text-sm grow")
                ui.button("Let it try again", on_click=clear).props(
                    f'flat dense aria-label="Let {address} try again"'
                )


def create_key_form(ctx: GuiContext, refresh: Any, *, default_scope: str = "inference") -> None:
    """Name, scope, optional expiry and rate limit; the token appears once, in a dialog."""
    with ui.expansion("Create a key", icon="add").classes("w-full"):
        name = ui.input("Key name (what will use it)").props('dense outlined autocomplete="off"')
        scope = ui.select(
            {s: f"{s} — {SCOPE_HELP[s]}" for s in SCOPES}, value=default_scope, label="Scope"
        ).props("dense outlined")
        expiry = ui.number("Expires after (days, empty = never)", min=0, precision=0).props(
            "dense outlined clearable"
        )
        rpm = ui.number("Requests per minute (empty = no limit)", min=0, precision=0).props(
            "dense outlined clearable"
        )

        async def make() -> None:
            try:
                record, token = await create_key(
                    ctx,
                    name.value or "",
                    scope.value,
                    expires_in_days=float(expiry.value) if expiry.value else None,
                    rate_limit_rpm=int(rpm.value) if rpm.value else None,
                )
            except Exception as exc:  # noqa: BLE001
                notify_error(exc, what="create key")
                return
            name.set_value("")
            one_time_secret_dialog(
                f"Key '{record['name']}' created",
                token,
                hint=f"Give this {record['scope']} key to the program that will use it.",
            )
            refresh()

        name.on("keydown.enter", make)
        ui.button("Create key", icon="vpn_key", on_click=make).props("color=primary dense")


def _audit_card(ctx: GuiContext) -> None:
    with ui.expansion("Audit log", icon="history").classes("w-full"):
        ui.label(
            "Every change made through the API, the agent tools, the command line and this panel, "
            "and every refused attempt, newest first. Secrets are never recorded."
        ).classes("text-xs opacity-70")
        with ui.row().classes("w-full items-center gap-2"):
            text = ui.input("Find (a key, an action, an address)").props(
                'dense outlined clearable autocomplete="off"'
            )
            result = ui.select(dict(AUDIT_RESULTS), value="", label="Result").props(
                "dense outlined"
            )
            period = ui.select(dict(AUDIT_PERIODS), value="", label="When").props("dense outlined")
            find = ui.button("Show", icon="search").props("outline dense")
        holder = ui.column().classes("w-full")

        async def show() -> None:
            # The rotated files are read as well, so not on the loop every viewer shares.
            rows = await run_blocking(
                audit_rows,
                ctx,
                AUDIT_ROWS,
                text=text.value or "",
                result=result.value or "",
                period=period.value or "",
            )
            draw(rows)

        def draw(rows: list[dict[str, Any]]) -> None:
            holder.clear()
            with holder:
                _audit_table(rows)

        text.on("keydown.enter", show)
        result.on_value_change(show)
        period.on_value_change(show)
        find.on_click(show)
        draw(audit_rows(ctx))


def _audit_table(rows: list[dict[str, Any]]) -> None:
    if not rows:
        ui.label("Nothing recorded that matches.").classes("text-sm opacity-70")
        return
    table_rows = [
        {
            "n": index,
            "ts": str(r.get("ts", "")),
            "actor": str(r.get("actor", "")),
            "action": str(r.get("action", "")),
            "target": str(r.get("target", "")) or DASH,
            "result": str(r.get("result", ""))
            + (f" ({r['detail']})" if r.get("detail") else "")
            + (f", and {r['suppressed']} more like it" if r.get("suppressed") else ""),
            "surface": " ".join(str(r[k]) for k in ("surface", "peer") if r.get(k)),
        }
        for index, r in enumerate(rows)
    ]
    ui.table(
        columns=[
            {"name": k, "label": label, "field": k, "align": "left"}
            for k, label in (
                ("ts", "When (UTC)"),
                ("actor", "Who"),
                ("action", "What"),
                ("target", "On"),
                ("result", "Result"),
                ("surface", "From"),
            )
        ],
        rows=table_rows,
        row_key="n",
    ).props("dense flat wrap-cells").classes("w-full")
    if len(rows) >= AUDIT_ROWS:
        ui.label(
            f"Only the newest {AUDIT_ROWS} are shown. `studioforge audit` lists more."
        ).classes("text-xs opacity-70")


def render(ctx: GuiContext) -> None:
    holder = ui.column().classes("w-full gap-4 p-2")

    def draw() -> None:
        holder.clear()
        with holder:
            with panel_guard("The sign-in summary"):
                posture_card(ctx)
                if not viewer_may_change_box(ctx):
                    remote_viewer_banner()
            if getattr(ctx.api_state, "accounts", None) is None:
                ui.label("Accounts are not available on this server build.").classes(
                    "text-sm opacity-70"
                )
                return
            with panel_guard("Accounts"):
                _accounts_card(ctx, draw)
            with panel_guard("API keys"):
                _keys_card(ctx, draw)
            # Who tried what from where is the owner's: on an open install a viewer on
            # another machine sees neither list (the API's rule for GET /api/audit).
            if viewer_may_change_box(ctx):
                with panel_guard("Secrets this server holds"):
                    held_secrets_panel.held_secrets_card(ctx, draw)
                with panel_guard("Usage"):
                    usage_panel.usage_card(ctx)
                with panel_guard("Locked out addresses"):
                    _lockouts_card(ctx, draw)
                with panel_guard("The audit log"):
                    _audit_card(ctx)

    draw()


__all__ = [
    "account_rows",
    "audit_rows",
    "auth_posture",
    "check_token",
    "clear_lockout",
    "change_password",
    "create_account",
    "create_key",
    "key_rows",
    "key_state",
    "posture_lines",
    "render",
    "renew_key",
    "revoke_key",
    "rotate_key",
    "test_row",
    "update_key",
]
