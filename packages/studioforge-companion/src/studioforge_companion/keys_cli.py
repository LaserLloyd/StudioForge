"""``sfctl keys``: the server's API keys, and the one sfctl itself holds.

Two different things share the word. ``list``, ``create``, ``rename``, ``update``,
``rotate`` and ``revoke`` manage the keys the SERVER issues, and need an ``admin`` key.
``set`` and ``test`` are about the key THIS machine sends, kept in ``companion.toml``.

Nothing here takes a key's value as an argument: it is typed at a hidden prompt or read
from stdin, so it stays out of the shell history and the process list. A new secret is
printed once, or written to an owner-only file with ``--out``.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import typer
from rich.markup import escape
from rich.table import Table

from studioforge_companion import cli as core
from studioforge_companion.client import (
    EXIT_AUTH,
    EXIT_CONFIRM,
    EXIT_USAGE,
    ApiError,
    AuthFailed,
    CompanionError,
    StudioForgeClient,
)
from studioforge_companion.config import (
    CompanionConfigError,
    config_path,
    load_companion_config,
    redact,
    save_companion_config,
    write_secret_file,
)

keys_app = typer.Typer(
    help="API keys: test or set the one sfctl uses; list, create, rename, rotate and revoke "
    "the server's (admin).",
    no_args_is_help=True,
)

_SCOPES = ("read", "inference", "models", "admin")
_OUT = typer.Option(
    None,
    "--out",
    help="Write the new secret to this file (readable by you only) instead of the screen.",
)


def _fail(message: str, code: int = EXIT_USAGE) -> typer.Exit:
    if core.STATE.json_out:
        core.emit({"ok": False, "error": message, "exit_code": code})
    else:
        core.STATE.err.print(f"error: {message}", markup=False, soft_wrap=True)
    return typer.Exit(code)


def _read_key(*, from_stdin: bool, prompt: str) -> str:
    """A key's value from stdin or a hidden prompt; never from an argument."""
    if from_stdin:
        value = sys.stdin.readline().strip()
    elif sys.stdin.isatty():
        value = str(typer.prompt(prompt, hide_input=True)).strip()
    else:
        raise _fail("there is no terminal to ask at; pipe the key in with --stdin", EXIT_CONFIRM)
    if not value:
        raise _fail("no key was given")
    return value


_SECRET_SHAPE = re.compile(r"sf-[rima]-[0-9A-Za-z]{12,}", re.IGNORECASE)


def _path(key: str, action: str = "") -> str:
    if _SECRET_SHAPE.search(key):
        # Not sent: it would stand in the address, and so in logs on the way.
        raise _fail(
            "that is a key's secret, not its id. Use the id or name from `sfctl keys list`. It is "
            "in your shell history now: treat it as leaked and rotate the key."
        )
    return f"keys/{quote(key, safe='')}{action}"


def _check_out(out: Path | None) -> None:
    """Refuse before the server makes a secret that could then not be saved."""
    if out is None:
        return
    if out.exists():
        raise _fail(f"{out} exists already; give a new file name")
    if not out.parent.is_dir():
        raise _fail(f"the folder {out.parent} does not exist")


def _warn(payload: dict[str, Any]) -> None:
    """The server's word that its watchdog has not heard of a change yet."""
    if payload.get("warning"):
        core.STATE.err.print(f"warning: {payload['warning']}", markup=False, soft_wrap=True)


def _deliver(payload: dict[str, Any], out: Path | None, headline: str, json_out: bool) -> None:
    """Hand over a new secret: once, to the screen or to an owner-only file."""
    _warn(payload)
    token = str(payload.pop("token"))
    written: Path | None = None
    problem = ""
    if out is not None:
        try:
            write_secret_file(out, token + "\n")
            written = out
        except OSError as exc:
            # The secret exists on the server now and cannot be asked for again: show it.
            problem = f"could not write {out} ({exc}), so the secret is shown here instead"
    if core.want_json(json_out):
        payload.pop("note", None)
        extra: dict[str, Any] = {"written_to": str(written)} if written else {"token": token}
        core.emit({**payload, **extra, **({"warning": problem} if problem else {})})
        return
    if problem:
        core.STATE.err.print(f"warning: {problem}", markup=False)
    # typer.echo, not rich: a secret wrapped at the terminal's width does not paste.
    typer.echo(headline)
    if written is not None:
        typer.echo(f"The secret is in {written} (readable by you only). It cannot be shown again.")
        return
    typer.echo(f"\n  {token}\n")
    typer.echo("Copy it now: it is not stored and cannot be shown again.")


async def _whoami(client: StudioForgeClient) -> dict[str, Any]:
    try:
        return dict(await client.get("whoami"))
    except ApiError as exc:
        if exc.status_code == 404:
            raise CompanionError(
                "This server is older than `sfctl keys test` (it has no /api/whoami). "
                "`sfctl status` shows whether the key gets in at all."
            ) from None
        raise


#: The refusal's code -> what it means for the person holding the key.
_VERDICTS = {
    "missing_api_key": "No key is set for this server, and it needs one. "
    "Set it with `sfctl keys set`.",
    "invalid_api_key": "The key does NOT work: the server does not know it. It may be mistyped, or "
    "belong to another server.",
    "api_key_revoked": "The key does NOT work any more: it was revoked or replaced.",
    "api_key_expired": "The key does NOT work any more: it has expired. An admin can renew it with "
    "`sfctl keys renew <key>`, and then this same key works again.",
    "too_many_credential_attempts": "The server is refusing this computer for a while after "
    "several wrong keys, and this one did not get past that. Try again in a few minutes.",
    "key_rate_limited": "The key works, but it is over its requests-per-minute limit right now.",
}


@keys_app.command("test")
def keys_test(
    from_stdin: bool = typer.Option(
        False, "--stdin", help="Test a key read from stdin instead of the one sfctl holds."
    ),
    ask: bool = typer.Option(False, "--ask", help="Test a key typed at a hidden prompt."),
    json_out: bool = core.JSON_OPTION,
) -> None:
    """Does the key work, and what may it do? In plain words; changes nothing.

    Exit code 0 when it works, 5 when the server refuses it.
    """
    profile = core._resolve_profile()
    given = _read_key(from_stdin=from_stdin, prompt="Key to test") if from_stdin or ask else None
    if given is not None:
        profile = profile.model_copy(update={"api_key": given})
    key = profile.api_key

    async def work() -> dict[str, Any]:
        async with StudioForgeClient(profile) as client:
            client._key_notice_shown = True  # the answer below says it already
            return await _whoami(client)

    try:
        answer = asyncio.run(work())
    except (AuthFailed, ApiError) as exc:
        code = str(exc.code or "")
        if code not in _VERDICTS and not isinstance(exc, AuthFailed):
            core._report(exc)
            raise typer.Exit(exc.exit_code) from None
        verdict = _VERDICTS.get(code, str(exc))
        if key and code == "invalid_api_key" and key.isdigit():
            verdict += (
                " It looks like the MCP pairing PIN, which opens only the MCP endpoint: use an "
                "API key instead."
            )
        works = code == "key_rate_limited"
        if core.want_json(json_out):
            core.emit({"works": works, "code": code or None, "verdict": verdict})
        else:
            typer.echo(verdict)
        raise typer.Exit(0 if works else EXIT_AUTH) from None
    except (CompanionError, CompanionConfigError) as exc:
        core._report(exc)
        raise typer.Exit(getattr(exc, "exit_code", 1)) from None
    if core.want_json(json_out):
        core.emit({"works": bool(answer.get("authenticated")), "key_sent": bool(key), **answer})
        return
    typer.echo(f"Server: {profile.url}")
    typer.echo(str(answer.get("summary") or ""))
    if not key:
        typer.echo("sfctl holds no key for it. Set one with `sfctl keys set` if that changes.")


@keys_app.command("set")
def keys_set(
    from_stdin: bool = typer.Option(False, "--stdin", help="Read the key from stdin."),
    no_test: bool = typer.Option(False, "--no-test", help="Save it without asking the server."),
    json_out: bool = core.JSON_OPTION,
) -> None:
    """Set or replace the key sfctl sends to this server (kept in companion.toml).

    The key is tried first and not saved when the server refuses it.
    """
    try:
        cfg = load_companion_config()
        profile = cfg.profile(core.STATE.server)
    except CompanionConfigError as exc:
        core._report(exc)
        raise typer.Exit(exc.exit_code) from None
    key = _read_key(from_stdin=from_stdin, prompt=f"API key for '{profile.name}'")
    updated = profile.model_copy(update={"api_key": key})
    summary = "It was not tested."
    if not no_test:

        async def work() -> dict[str, Any]:
            async with StudioForgeClient(updated) as client:
                return await _whoami(client)

        try:
            summary = str(asyncio.run(work()).get("summary") or "")
        except AuthFailed as exc:
            verdict = _VERDICTS.get(str(exc.code or ""), str(exc))
            raise _fail(f"{verdict} It was not saved.", EXIT_AUTH) from None
        except CompanionError as exc:
            raise _fail(
                f"{exc}\nThe key was not saved; use --no-test to save it anyway.", exc.exit_code
            ) from None
    cfg.servers[profile.name] = updated
    path = save_companion_config(cfg)
    if core.want_json(json_out):
        core.emit({"saved": updated.describe(), "config_path": str(path), "summary": summary})
        return
    typer.echo(f"Saved the key for '{profile.name}' in {path}. {summary}")


@keys_app.command("where")
def keys_where(json_out: bool = core.JSON_OPTION) -> None:
    """Which file sfctl keeps its keys in, and which servers have one."""
    path = config_path()
    try:
        cfg = load_companion_config()
    except CompanionConfigError as exc:
        core._report(exc)
        raise typer.Exit(exc.exit_code) from None
    rows = [
        {"server": name, "url": p.url, "key": redact(p.api_key)}
        for name, p in sorted(cfg.servers.items())
    ]
    if core.want_json(json_out):
        core.emit({"config_path": str(path), "servers": rows})
        return
    typer.echo(str(path))
    for row in rows:
        typer.echo(f"  {row['server']}: {'a key is set' if row['key'] else 'no key'}")


# ---------------------------------------------------------------------------
# The server's keys (admin)
# ---------------------------------------------------------------------------


def _when(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "never"
    return datetime.fromtimestamp(value).strftime("%Y-%m-%d %H:%M")


def _state(row: dict[str, Any]) -> str:
    return "revoked" if row.get("revoked") else "expired" if row.get("expired") else "active"


@keys_app.command("list")
def keys_list(
    all_keys: bool = typer.Option(False, "--all", help="Include revoked keys."),
    json_out: bool = core.JSON_OPTION,
) -> None:
    """The server's keys: name, scope, start, last use, expiry. Never a secret."""
    payload = core.with_client(lambda client: client.get("keys"))
    rows = [r for r in payload.get("keys") or [] if all_keys or not r.get("revoked")]
    if core.want_json(json_out):
        core.emit({"keys": rows})
        return
    if not rows:
        typer.echo("No keys. Create one with `sfctl keys create <name>`.")
        return
    table = Table(box=None)
    for title in ("id", "name", "scope", "starts with", "last used", "expires", "state"):
        table.add_column(title)
    for row in rows:
        used = _when(row.get("last_used_at"))
        if row.get("last_used_from"):
            used += f" from {row['last_used_from']}"
        cells = (row.get("id"), row.get("name"), row.get("scope"), row.get("prefix"), used)
        table.add_row(
            *(escape(str(cell or "-")) for cell in cells),
            _when(row.get("expires_at")),
            _state(row),
        )
    core.STATE.console.print(table)
    for row in rows:
        for warning in row.get("warnings") or []:
            typer.echo(f"! {row.get('name')}: {warning.get('message')}")
        policy = row.get("policy")
        if isinstance(policy, dict) and policy.get("summary"):
            typer.echo(f"  {row.get('name')}: {policy['summary']}")


@keys_app.command("create")
def keys_create(
    name: str = typer.Argument(..., help="What will use it, e.g. bench or my-agent."),
    scope: str = typer.Option("inference", "--scope", help=" | ".join(_SCOPES)),
    expires_in_days: float | None = typer.Option(None, "--expires-in-days", min=0.01),
    rate_limit_rpm: int | None = typer.Option(None, "--rate-limit-rpm", min=1),
    out: Path | None = _OUT,
    json_out: bool = core.JSON_OPTION,
) -> None:
    """Create a key on the server. Its secret is shown once, or written to --out."""
    if scope not in _SCOPES:
        raise _fail(f"--scope must be one of {', '.join(_SCOPES)}")
    _check_out(out)
    body = {
        "name": name,
        "scope": scope,
        "expires_in_days": expires_in_days,
        "rate_limit_rpm": rate_limit_rpm,
    }
    payload = core.with_client(lambda client: client.post("keys", json=body))
    record = payload["key"]
    _deliver(payload, out, f"Created '{record['name']}' ({record['scope']}).", json_out)


@keys_app.command("rename")
def keys_rename(
    key: str = typer.Argument(..., help="Key id or name."),
    new_name: str = typer.Argument(..., help="The new name."),
    json_out: bool = core.JSON_OPTION,
) -> None:
    """Rename a key. Its secret, scope and leases stay the same."""
    _patch(key, {"name": new_name}, json_out)


@keys_app.command("renew")
def keys_renew(
    key: str = typer.Argument(..., help="Key id or name."),
    days: float | None = typer.Option(
        None,
        "--days",
        min=0.01,
        help="How long from now. Default: as long as the key was made for, else 30 days.",
    ),
    allow_shorter: bool = typer.Option(
        False, "--allow-shorter", help="Also when that is sooner than its present expiry."
    ),
    json_out: bool = core.JSON_OPTION,
) -> None:
    """Extend a key's life. The key itself, its scope and its leases stay the same.

    A key that has already lapsed works again. A revoked one cannot be renewed.
    """
    body = {"days": days, "allow_shorter": allow_shorter}
    payload = core.with_client(lambda client: client.post(_path(key, "/renew"), json=body))
    if core.want_json(json_out):
        core.emit(payload)
        return
    verb = "Renewed" if payload.get("changed") else "Not changed:"
    typer.echo(f"{verb} '{payload['key']['name']}'. {payload.get('message')}")


@keys_app.command("update")
def keys_update(
    key: str = typer.Argument(..., help="Key id or name."),
    name: str | None = typer.Option(None, "--name", help="A new name."),
    expires_in_days: float | None = typer.Option(
        None, "--expires-in-days", min=0.01, help="Expire this long from now (also renews)."
    ),
    never_expires: bool = typer.Option(False, "--never-expires", help="Remove the expiry."),
    rate_limit_rpm: int | None = typer.Option(None, "--rate-limit-rpm", min=1),
    no_rate_limit: bool = typer.Option(False, "--no-rate-limit", help="Remove the limit."),
    end_overlap: bool = typer.Option(
        False, "--end-overlap", help="After a rotation: stop the old secret now."
    ),
    notice_url: str | None = typer.Option(
        None, "--notice-url", help="POST here 14 and 3 days before it lapses, and when it does."
    ),
    no_notice_url: bool = typer.Option(False, "--no-notice-url", help="Stop those notices."),
    json_out: bool = core.JSON_OPTION,
) -> None:
    """Change a key's name, expiry or rate limit. Its secret stays the same."""
    if (
        (expires_in_days is not None and never_expires)
        or (rate_limit_rpm is not None and no_rate_limit)
        or (notice_url is not None and no_notice_url)
    ):
        raise _fail("a value and the option that removes it cannot both be given")
    body: dict[str, Any] = {}
    if name is not None:
        body["name"] = name
    if expires_in_days is not None or never_expires:
        body["expires_in_days"] = expires_in_days
    if rate_limit_rpm is not None or no_rate_limit:
        body["rate_limit_rpm"] = rate_limit_rpm
    if end_overlap:
        body["end_overlap"] = True
    if notice_url is not None or no_notice_url:
        body["notice_url"] = notice_url
    if not body:
        raise _fail("nothing to change; see `sfctl keys update --help`")
    _patch(key, body, json_out)


def _patch(key: str, body: dict[str, Any], json_out: bool) -> None:
    payload = core.with_client(lambda client: client.patch(_path(key), json=body))
    if core.want_json(json_out):
        core.emit(payload)
        return
    record = payload["key"]
    typer.echo(f"Saved '{record['name']}' ({record['id']}).")


@keys_app.command("rotate")
def keys_rotate(
    key: str = typer.Argument(..., help="Key id or name."),
    overlap_hours: float = typer.Option(
        24.0,
        "--overlap-hours",
        min=0,
        help="How long the old secret keeps working. 0 stops it now (a leaked key).",
    ),
    expires_in_days: float | None = typer.Option(None, "--expires-in-days", min=0.01),
    replace_previous: bool = typer.Option(
        False, "--replace-previous", help="Rotate again inside an overlap."
    ),
    update_profile: bool = typer.Option(
        False,
        "--update-profile",
        help="When it is the key sfctl itself uses, also save the new secret in companion.toml.",
    ),
    out: Path | None = _OUT,
    json_out: bool = core.JSON_OPTION,
) -> None:
    """Give a key a new secret; the old one keeps working for a while.

    The key keeps its id, name, scope and leases.
    """
    _check_out(out)
    body = {
        "overlap_hours": overlap_hours,
        "expires_in_days": expires_in_days,
        "replace_previous": replace_previous,
    }

    async def work(client: StudioForgeClient) -> dict[str, Any]:
        mine: str | None = None
        with contextlib.suppress(CompanionError):  # an older server: only the hint is lost
            mine = (await _whoami(client)).get("principal", {}).get("key_id")
        answer = dict(await client.post(_path(key, "/rotate"), json=body))
        answer["is_own_key"] = bool(mine) and mine == answer["key"]["id"]
        return answer

    payload = core.with_client(work)
    own = bool(payload.pop("is_own_key"))
    record = payload["key"]
    until = payload.get("previous_valid_until")
    headline = f"New secret for '{record['name']}'. The old one " + (
        f"keeps working until {_when(until)}." if until else "has stopped working."
    )
    saved = ""
    if own and update_profile:
        saved = _save_own_key(str(payload["token"]))
    _deliver(payload, out, headline, json_out)
    if own:
        core.STATE.err.print(
            saved or "note: sfctl itself uses this key. Save the new secret with `sfctl keys set`.",
            markup=False,
        )


def _save_own_key(token: str) -> str:
    """Put a rotated key's new secret into the profile that held the old one."""
    try:
        cfg = load_companion_config()
        profile = cfg.profile(core.STATE.server)
        if core.STATE.url or core.STATE.api_key:
            return "note: sfctl was given its key for this call only, so no profile was changed."
        cfg.servers[profile.name] = profile.model_copy(update={"api_key": token})
        return f"Saved the new secret for '{profile.name}' in {save_companion_config(cfg)}."
    except (CompanionConfigError, OSError) as exc:
        return f"warning: the new secret was not saved for sfctl: {exc}"


@keys_app.command("revoke")
def keys_revoke(
    key: str = typer.Argument(..., help="Key id or name."),
    yes: bool = typer.Option(False, "--yes", help="Skip the confirmation prompt."),
    json_out: bool = core.JSON_OPTION,
) -> None:
    """Revoke a key: whatever uses it stops working at once. It cannot be undone."""
    core._confirm(f"revoke the key '{key}'?", yes=yes)
    payload = core.with_client(lambda client: client.delete(_path(key)))
    if core.want_json(json_out):
        core.emit(payload)
        return
    typer.echo(f"Revoked '{payload['key']['name']}' ({payload['key']['id']}).")
    _warn(payload)
