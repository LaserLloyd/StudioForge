# SPDX-License-Identifier: MIT-0
"""``sfctl`` and the GPU broker (``vt.2``): the queue, reservations, priorities and the audit log.

Everything here is optional on the server. The first call of every command asks
``GET /api/capabilities`` for ``broker_v1``; a server that does not list it gets no other broker
call, and the command says so (exit 1, code ``broker_unavailable``). ``sfctl status`` prints
exactly what it printed before on such a server.

Two rules this module keeps:

* **Server time only.** Ends are asked for as a duration (``for_s``), counted on the server's
  clock, so a wrong clock on this machine does no harm.
* **Say which scope is missing.** A 403 names the action, the scope it needs and the scope the key
  has, instead of "permission denied".
"""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from functools import partial
from typing import Any

import typer
from rich.markup import escape
from rich.table import Table

from studioforge_companion import cli
from studioforge_companion.client import (
    EXIT_AUTH,
    EXIT_USAGE,
    ApiError,
    AuthFailed,
    CompanionError,
    ServerUnreachable,
    StudioForgeClient,
)

BASE = "broker/v1"
BROKER_FEATURE = "broker_v1"
#: Listed only while the broker enforces what it is told (not while it merely observes).
ENFORCED_FEATURE = "lease_queue"

#: How long ``sfctl status`` waits for the queue before it prints without it.
STATUS_WAIT_S = 5.0

CLASS_NAMES = {1: "interactive", 2: "requested", 3: "background"}

#: ``blocked_by.code`` in words.
_WHY = {
    "held": "held",
    "guarded": "held, not to be interrupted yet",
    "occupied": "in use by a program outside the queue",
    "reserved": "reserved",
    "set_aside": "being collected for an earlier request",
    "host_memory": "the machine is short of memory",
    "probe_unhealthy": "the GPU readings are broken",
    "settling": "the server has just started",
    "tenant_paused": "this tenant is paused",
    "tenant_not_released": "this tenant still holds memory of an ended lease",
    "resident_busy": "a loaded model is answering",
    "resident_not_idle": "a loaded model was used a moment ago",
    "resident_protected": "a loaded model belongs to a program that did not agree to be moved",
    "resident_pinned": "a pinned model",
    "memory_not_free": "memory not free yet",
    "ahead_in_queue": "others are ahead",
    "reacquire_hold": "kept a moment for the holder that has just released it",
    "preempt_limit": "interrupted often enough this hour",
    "no_fit": "no card fits",
}
_CARD_WORDS = {"resident": "model loaded", "unknown": "cannot be read"}

# Words of the decision log (BROKER.md sections 16 to 19), the same in meaning as the panel's.
#: Why an acquire was refused, or a ticket waits, where ``_WHY`` has no word for it, or one too
#: short to stand in a sentence.
_REFUSED = {
    "held": "another holder has the card",
    "guarded": "its holder is protected from being moved for now",
    "occupied": "a program outside the queue is using the card",
    "reserved": "the card is reserved",
    "set_aside": "the card is being kept for a request ahead of it",
    "dormant": "passed over until its program asks again",
    "lease_conflict": "the cards are not free",
    "lease_outranked": "the cards are held by higher-priority work",
    "resident_outranks": "a higher-priority model is on the card",
    "queued_ahead": "an earlier request goes first",
    "lease_vacating": "the cards are being given back, not free yet",
    "queue_limit": "too many requests are already waiting",
    "would_hold_and_wait": "it may not hold cards and wait for more",
    "priority_not_allowed": "it may not use that priority",
    "broker_not_ready": "the broker is not ready",
    "unsatisfiable": "this machine cannot meet it",
}
#: Why somebody has to give way.
_REASONS = {
    "higher_priority": "needed by higher-priority work",
    "term_ended": "its longest hold is over and others are waiting",
    "host_memory": "host memory is running low",
    "owner_override": "the owner's override",
    "reservation": "the card is reserved",
    "manual": "asked by hand",
    "idle": "it was idle and something needs the card",
    "timer": "it was idle long enough",
    "force": "a request forced it",
}
#: Why a ticket ended without a lease.
_REQUEST_ENDS = {
    "request_expired": "no card in time, or nobody asked for it any more",
    "request_cancelled": "cancelled",
    "broker_disabled": "the broker was switched off",
    "load_failed": "the load failed twice",
    "exact_load_unavailable": "this machine cannot do that exact load",
    "unsatisfiable": "this machine can no longer meet it",
    "key_revoked": "its key was revoked",
}
#: ``would_do`` of the rehearsal, by the server's name of the action.
_ACTIONS = {
    "GrantLease": "give out a lease",
    "EndLease": "end a lease",
    "ShrinkLease": "change a lease's cards",
    "AskToVacate": "ask a holder to leave",
    "DrainResident": "let a model finish, then unload it",
    "UndrainResident": "let a model stay after all",
    "UnloadResident": "unload a model",
    "RestoreResident": "load a model again",
}
_HOST_EFFECT = {
    "low": "new background work that needs RAM waits",
    "short": "work that needs RAM waits and idle models are unloaded",
    "critical": "the broker moves work to free host memory",
}
_HELD_BACK = {
    "unclean_stop": "the server did not end in good order while the broker was deciding",
    "damaged_database": "the broker's database was damaged and has been set aside",
    "rounds_failed": "it could not do its work several times in a row",
    "switched_off": "it was switched off, and that could not be saved",
    "leases_unreadable": "the leases from before the restart could not be read",
}
#: ``reason`` of an eviction (``GET /api/evictions``) that has no decision of the broker.
_EVICTED = {
    "plan": "another model's load needed the room",
    "ttl": "it was idle past its time to live",
    "lease": "a GPU lease took its cards",
    "lease_released": "the lease it belonged to was given back",
    "lease_expired": "the lease it belonged to ran out",
    "lease_preempted": "the lease it belonged to was preempted",
    "oom-retry": "a load that had run out of memory was tried again and needed the room",
    "removed": "its file was removed",
    "rebalance-failed": "moving it to other cards failed",
    "broker": "the broker unloaded it, and this key sees no decision about it",
}
_MODES = {
    "observe": "only watches: it moves nobody",
    "enforce": "decides: lower priorities give way to higher ones",
}
#: The features of ``GET /api/capabilities`` that are the broker's.
_BROKER_FEATURES = (BROKER_FEATURE, ENFORCED_FEATURE, "lease_preempt")

_TENANT = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_PRINCIPAL = ("kind", "key_id", "key_name", "expires_in_s", "replaced_by_rotation")
_OVERRIDE = re.compile(r"ov_[A-Za-z0-9_-]{1,60}")

queue_app = typer.Typer(
    help="Who waits for GPUs, in what order and why (servers with a broker).",
    invoke_without_command=True,
)
reservations_app = typer.Typer(
    help="Keep cards for somebody, or a tenant off the cards, until a time.",
    invoke_without_command=True,
)
priorities_app = typer.Typer(
    help="Default priority and ceiling of each tenant.", invoke_without_command=True
)


class NeedsScope(CompanionError):
    """The key is valid but too weak for this action."""

    exit_code = EXIT_AUTH

    def __init__(self, action: str, needed: str, has: str | None) -> None:
        super().__init__(
            f"this key may not {action}: it needs scope '{needed}'"
            + (f" and has '{has}'" if has else "")
            + ". Use a key with that scope (SF_API_KEY, or another profile with -s)."
        )
        self.code = "needs_scope"
        self.details = {"needed": needed, "has": has}


# ---------------------------------------------------------------------------
# Plumbing
# ---------------------------------------------------------------------------


async def features(client: StudioForgeClient) -> set[str]:
    """What the server says it implements; empty for a server without the document."""
    try:
        payload = await client.get("capabilities")
    except ApiError as exc:
        if exc.status_code in (404, 405):
            return set()
        raise
    implemented = payload.get("implemented") if isinstance(payload, dict) else None
    names = implemented.get("features") if isinstance(implemented, dict) else None
    return {str(name) for name in names} if isinstance(names, list) else set()


async def require_broker(client: StudioForgeClient) -> set[str]:
    found = await features(client)
    if BROKER_FEATURE not in found:
        raise ApiError(
            "this server has no GPU queue: it does not offer the broker (vt.2), or the broker is "
            "switched off. `sfctl leases list` shows who holds the cards.",
            code="broker_unavailable",
        )
    return found


async def allowed(
    client: StudioForgeClient, action: str, needed: str, call: Callable[[], Awaitable[Any]]
) -> Any:
    """Run ``call``; turn a refusal of the key into one plain sentence."""
    try:
        return await call()
    except AuthFailed as exc:
        if exc.http_status != 403:
            raise
        if exc.api_code == "permission_denied":
            has: str | None = None
            try:
                me = await client.get(f"{BASE}/whoami")
                has = str(me["scope"]) if isinstance(me, dict) and me.get("scope") else None
            except CompanionError:
                pass
            raise NeedsScope(action, needed, has) from None
        # Not about the key's strength (someone else's ticket, a person's reservation ...).
        raise ApiError(
            exc.api_message or str(exc), code=exc.api_code, status_code=exc.http_status
        ) from None


def with_broker(work: Callable[[StudioForgeClient, set[str]], Awaitable[Any]]) -> Any:
    async def go(client: StudioForgeClient) -> Any:
        return await work(client, await require_broker(client))

    return cli.with_client(go)


def parse_duration(text: str) -> float:
    """``90s``, ``45m``, ``2h``, ``1d`` or plain seconds."""
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*", text)
    seconds = (
        float(match[1]) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[match[2]]
        if match
        else 0.0
    )
    if seconds <= 0:
        usage(f"'{text}' is not a duration: write 45m, 2h, 1d or a number of seconds")
    return seconds


def parse_gpus(text: str) -> list[int]:
    try:
        cards = sorted({int(part) for part in text.split(",") if part.strip()})
    except ValueError:
        cards = []
    if not cards or cards[0] < 0:
        usage(f"'{text}' is not a list of GPUs: write 0,1")
    return cards


def needs_of(
    count: int | None,
    card_class: str | None,
    min_free: float | None,
    memory: float | None,
    duration: str | None,
) -> dict[str, Any]:
    """What a lease or a reservation needs, in the API's words; only what was said."""
    classes = [part.strip() for part in (card_class or "").split(",") if part.strip()]
    found = {
        "count": count,
        "class_keys": classes or None,
        "min_free_gib": min_free,
        "host_memory_gib": memory,
        "expected_duration_s": None if duration is None else parse_duration(duration),
    }
    return {name: value for name, value in found.items() if value is not None}


def usage(message: str) -> None:
    """One line and exit 2, or one JSON object with ``--json``."""
    if cli.STATE.json_out:
        cli.emit({"ok": False, "error": message, "exit_code": EXIT_USAGE, "code": "usage"})
    else:
        cli.STATE.err.print(f"error: {message}")
    raise typer.Exit(EXIT_USAGE)


def _rows(value: Any) -> list[dict[str, Any]]:
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def _row(table: Table, *cells: str) -> None:
    """A table row of plain text: what a server sends is never read as rich markup."""
    table.add_row(*(escape(cell) for cell in cells))


def _say(text: str) -> None:
    cli.STATE.console.print(text, markup=False)


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _cards(value: Any) -> str:
    return ",".join(str(d) for d in value) if isinstance(value, list) else ""


def _class(value: Any) -> str:
    return f"{value} {CLASS_NAMES[value]}" if value in CLASS_NAMES else "-"


def _left(value: Any) -> str:
    return cli.fmt_duration(value) if isinstance(value, (int, float)) else "-"


# ---------------------------------------------------------------------------
# The state document in words
# ---------------------------------------------------------------------------


def why_waiting(blocked_by: Any) -> str:
    """``blocked_by`` of a ticket as one line."""
    parts = []
    for row in _rows(blocked_by):
        code = str(row.get("code") or "?")
        text = _WHY.get(code, code)
        if row.get("devices"):
            text = f"GPU {_cards(row['devices'])}: {text}"
        if row.get("tenant") and code in ("held", "guarded"):
            text += f" by {row['tenant']}"
            if row.get("priority") in CLASS_NAMES:
                text += f" (class {row['priority']})"
        if isinstance(row.get("until_in_s"), (int, float)):
            text += f", {_left(row['until_in_s'])} left"
        parts.append(text)
    return "; ".join(parts) or "-"


def card_state(device: Mapping[str, Any], state: Mapping[str, Any]) -> str:
    """What one card is doing, for a person."""
    parts = []
    held = {str(i) for i in device.get("lease_ids") or []}
    for lease in _rows(state.get("leases")):
        if str(lease.get("id")) in held:
            parts.append(f"leased to {lease.get('tenant') or '?'} (class {lease.get('priority')})")
    status = str(device.get("status") or "?")
    if held and not parts:
        parts.append("leased")
    if device.get("reserved_by_override"):
        parts.append(f"reserved ({device['reserved_by_override']})")
    elif status == "reserved":
        parts.append("reserved")
    occupied = device.get("occupied")
    if isinstance(occupied, dict):
        text = f"{occupied.get('gib', '?')} GiB in use by a program outside the queue"
        since, now = occupied.get("since"), state.get("generated_at")
        if isinstance(since, (int, float)) and isinstance(now, (int, float)):
            text += f" for {_left(max(0, now - since))}"
        parts.append(text)
    if device.get("set_aside_for"):
        parts.append(f"being collected for {device['set_aside_for']}")
    return "; ".join(parts) or _CARD_WORDS.get(status, status)


def notices(state: Mapping[str, Any]) -> list[str]:
    """One line per holder that has been told to leave."""
    out = []
    for lease in _rows(state.get("leases")):
        row = lease.get("preemption")
        if not isinstance(row, dict):
            continue
        reason = str(row.get("reason_code") or "?").replace("_", " ")
        how = (
            f"ends in {_left(row.get('deadline_in_s'))}"
            if row.get("at_deadline") == "forced"
            else "asked to hand over (nothing is taken)"
        )
        out.append(
            f"lease {lease.get('id')} of {lease.get('tenant') or '?'}: GPU "
            f"{_cards(row.get('devices'))} wanted back, {how}; reason: {reason}"
        )
    return out


def override_line(row: Mapping[str, Any]) -> str:
    kind = row.get("kind")
    target = _dict(row.get("target"))
    whom = next(iter(target.values()), "?")
    if isinstance(whom, list):
        whom = ", ".join(str(name) for name in whom)
    if kind == "reserve_devices":
        who = row.get("tenant")
        return f"GPU {_cards(row.get('devices'))} kept for {who if who else 'nobody'}"
    if kind == "pause_tenant":
        cards = f"GPU {_cards(row['devices'])}" if row.get("devices") else "all GPUs"
        return f"{whom} kept off {cards}"
    if kind == "priority":
        return f"{whom} set to class {row.get('priority')}"
    if kind == "outrank_all":
        return f"{whom} goes before everyone"
    return str(kind)


def queue_table(state: Mapping[str, Any]) -> Table:
    table = cli._table(
        "#", "Ticket", "Tenant", "Class", "Waited", "About", "Waits for", title="Waiting for GPUs"
    )
    for row in _rows(state.get("requests")):
        ident = str(row.get("id")) + (" (yours)" if row.get("mine") else "")
        rank = _class(row.get("priority"))
        if row.get("reserved"):
            rank += ", next in line"
        elif row.get("aged"):
            rank += ", moved up"
        if row.get("dormant"):
            rank += ", asleep"
        _row(
            table,
            str(row.get("position") or "-"),
            ident,
            str(row.get("tenant") or "?"),
            rank,
            _left(row.get("age_s")),
            _left(row.get("estimated_wait_s")),
            why_waiting(row.get("blocked_by")),
        )
    return table


def _override_ends(row: Mapping[str, Any]) -> str:
    ends = _left(row.get("until_in_s")) if row.get("until") else "until cleared"
    start, now = row.get("from"), row.get("server_time")
    if isinstance(start, (int, float)) and isinstance(now, (int, float)) and start > now:
        return f"{ends} (starts in {_left(start - now)})"
    return ends


def overrides_table(rows: list[dict[str, Any]]) -> Table:
    table = cli._table("Id", "What", "Ends in", "Set by", "Name", "Still on the cards")
    for row in rows:
        by = "you" if row.get("mine") else row.get("set_by") or row.get("origin") or "?"
        _row(
            table,
            str(row.get("id")),
            override_line(row),
            _override_ends(row),
            str(by),
            str(row.get("client_ref") or "-"),
            ", ".join(str(i) for i in row.get("waiting_for") or []) or "-",
        )
    return table


def print_state(state: Mapping[str, Any]) -> None:
    """Cards, queue, notices and reservations; used by ``queue`` and by ``status``."""
    console = cli.STATE.console
    if not state.get("ready", True):
        reason = str(state.get("not_ready_reason") or "")
        _say(f"the queue gives out nothing now: {_WHY.get(reason, reason or 'starting')}")
    if state.get("mode") == "observe":
        console.print("the broker only watches (mode observe): it moves nobody")
    cards = cli._table("GPU", "Free", "State", title="GPU queue")
    for device in _rows(state.get("devices")):
        free = device.get("free_gib")
        _row(
            cards,
            str(device.get("index")),
            f"{free:.1f} GiB" if isinstance(free, (int, float)) else "-",
            card_state(device, state),
        )
    console.print(cards)
    if _rows(state.get("requests")):
        console.print(queue_table(state))
    else:
        console.print("nobody is waiting")
    for line in notices(state):
        _say(f"notice: {line}")
    standing = _rows(state.get("overrides"))
    if standing:
        console.print(overrides_table(standing))
    unmatched = state.get("unmatched_labels")  # admins only
    if isinstance(unmatched, list) and unmatched:
        names = ", ".join(str(label) for label in unmatched)
        _say(f"labels that belong to no tenant: {names}")
    for name, label in (
        ("host_memory", "memory"),
        ("system_disk", "server disk"),
        ("model_disk", "model disk"),
    ):
        block = state.get(name)
        level = block.get("level") if isinstance(block, dict) else None
        if level not in (None, "ok"):
            _say(f"{label}: {level}")


def _gib(value: Any) -> str:
    return f"{value:.1f} GiB" if isinstance(value, (int, float)) else "unknown"


def _when(in_s: Any) -> str:
    """``23:40 (1h2m)``: the time on this machine's clock, and how long until then."""
    if not isinstance(in_s, (int, float)):
        return "?"
    at = time.localtime(time.time() + in_s)
    day = "" if at.tm_yday == time.localtime().tm_yday else time.strftime("%a ", at)
    return f"{day}{time.strftime('%H:%M', at)} ({_left(in_s)})"


def _plan_now(card: Mapping[str, Any]) -> tuple[str, str]:
    """``(who has it, until when)``."""
    now, outside = card.get("now"), card.get("outside")
    parts, until = [], "-"
    if isinstance(now, dict):
        who = now.get("holder") or now.get("tenant") or "?"
        parts.append(f"{who} (class {now.get('priority')})")
        left = now.get("until_in_s")
        if not isinstance(left, (int, float)):
            until = "not said"
        else:
            until = _when(left) if left >= 0 else f"overdue by {_left(-left)}"
        if now.get("asked_to_leave"):
            to = f", may move to GPU {_cards(now['move_to'])}" if now.get("move_to") else ""
            parts.append(f"asked to leave{to}")
    if isinstance(outside, dict):
        parts.append(f"{outside.get('gib', '?')} GiB used by a program without a lease")
    status = str(card.get("status") or "?")
    return "; ".join(parts) or _CARD_WORDS.get(status, status), until


def _plan_next(card: Mapping[str, Any]) -> str:
    parts = []
    for row in _rows(card.get("bookings")):
        end = "no end" if row.get("until") is None else f"to {_when(row.get('until_in_s'))}"
        start = f"from {_when(row['from_in_s'])} " if row.get("from_in_s") else ""
        parts.append(f"booked for {row.get('tenant') or 'nobody'} {start}{end}")
    for row in _rows(card.get("kept_off")):
        who = ", ".join(str(name) for name in row.get("tenants") or [])
        end = "" if row.get("until") is None else f" to {_when(row.get('until_in_s'))}"
        parts.append(f"{who} kept off{end}")
    return "; ".join(parts) or "-"


def print_plan(plan: Mapping[str, Any]) -> None:
    console = cli.STATE.console
    table = cli._table("GPU", "Class", "Free", "Now", "Until", "Booked", title="GPU plan")
    for card in _rows(plan.get("cards")):
        now, until = _plan_now(card)
        free = card.get("free_gib")
        _row(
            table,
            str(card.get("index")),
            str(card.get("class_key") or "-"),
            f"{free:.1f} GiB" if isinstance(free, (int, float)) else "-",
            now,
            until,
            _plan_next(card),
        )
    console.print(table)
    if _rows(plan.get("waiting")):
        console.print(queue_table({"requests": plan["waiting"]}))
    else:
        console.print("nobody is waiting")
    memory = _dict(plan.get("host_memory"))
    _say(f"system memory: {_gib(memory.get('commit_free_gib'))} free")
    for row in _rows(memory.get("promised")):
        _say(f"  {row.get('tenant') or 'nobody'} uses up to {row.get('host_memory_gib')} GiB")
    for name, label in (("system_disk", "server disk"), ("model_disk", "model disk")):
        disk = _dict(plan.get(name))
        low = f" ({disk['level']})" if disk.get("level") in ("low", "critical") else ""
        _say(f"{label}: {_gib(disk.get('free_gib'))} free{low}")
    if plan.get("mode") == "observe":
        console.print("bookings are shown, not enforced (broker mode observe)")


def plan(json_out: bool = cli.JSON_OPTION) -> None:
    """Who has which GPU until when, what is booked next, and who waits."""
    cli.want_json(json_out)

    async def work(client: StudioForgeClient, found: set[str]) -> Any:
        if "gpu_plan" not in found:
            raise ApiError("this server has no plan yet: update it", code="unsupported_by_server")
        return await allowed(client, "read the plan", "read", lambda: client.get(f"{BASE}/plan"))

    payload = with_broker(work)
    if cli.want_json(json_out):
        cli.emit(payload)
        return
    print_plan(payload)


async def optional_state(client: StudioForgeClient) -> dict[str, Any] | None:
    """The state document, or ``None`` for any reason at all: ``status`` must never fail on it,
    nor wait long for it."""

    async def read() -> Any:
        if BROKER_FEATURE not in await features(client):
            return None
        return await client.get(f"{BASE}/state")

    try:
        state = await asyncio.wait_for(read(), STATUS_WAIT_S)
    except (CompanionError, TimeoutError):
        return None
    return state if isinstance(state, dict) else None


# ---------------------------------------------------------------------------
# sfctl queue
# ---------------------------------------------------------------------------


@queue_app.callback()
def queue(
    ctx: typer.Context,
    watch: bool = typer.Option(False, "--watch", help="Print again every 5 s until Ctrl-C."),
    json_out: bool = cli.JSON_OPTION,
) -> None:
    """The cards, who waits and why, notices to leave, reservations."""
    if ctx.invoked_subcommand is not None:
        return
    as_json = cli.want_json(json_out)
    if watch and as_json:
        usage("--watch prints for people; without it --json gives one document")

    async def work(client: StudioForgeClient, _found: set[str]) -> Any:
        while True:
            state = await allowed(
                client, "read the queue", "read", lambda: client.get(f"{BASE}/state")
            )
            if not watch:
                return state
            print_state(state)
            await asyncio.sleep(5)

    state = with_broker(work)
    if as_json:
        cli.emit(state)
    else:
        print_state(state)


def _ticket(value: str) -> str:
    ident = value.rsplit("/", 1)[-1]
    if not re.fullmatch(r"rq_[A-Za-z0-9_-]{1,60}", ident):
        usage(f"'{value}' is not a ticket id (rq_...); see `sfctl queue`")
    return ident


def _print_ticket(doc: Mapping[str, Any]) -> None:
    meta = _dict(doc.get("metadata"))
    ident = str(doc.get("name") or "").rsplit("/", 1)[-1]
    line = f"{ident}: {meta.get('phase')}, class {meta.get('priority')}"
    if meta.get("position"):
        line += f", place {meta['position']}"
    if meta.get("priority_clamped_by"):
        line += f" (lowered: {str(meta['priority_clamped_by']).replace('_', ' ')})"
    cli.STATE.console.print(line)
    if not doc.get("done") and meta.get("blocked_by"):
        _say(f"  waits for: {why_waiting(meta['blocked_by'])}")
    if meta.get("successor_request"):
        _say(f"  goes on as {meta['successor_request']}")


@queue_app.command("show")
def queue_show(ticket: str, json_out: bool = cli.JSON_OPTION) -> None:
    """One ticket. Note: the server counts looking at your own ticket as keeping it alive."""
    ident = _ticket(ticket)

    async def work(client: StudioForgeClient, _found: set[str]) -> Any:
        return await allowed(
            client, "read a ticket", "read", lambda: client.get(f"{BASE}/requests/{ident}")
        )

    doc = with_broker(work)
    if cli.want_json(json_out):
        cli.emit(doc)
    else:
        _print_ticket(doc)


_OTHER = typer.Option(
    False, "--other-tenant", help="Needed for a ticket that is not yours (admin key)."
)
_YES = typer.Option(False, "--yes", "-y", help="Do not ask.")


async def _look(client: StudioForgeClient, ident: str, action: str, other: bool) -> dict[str, Any]:
    """The ticket as it stands, before it is changed. Somebody else's needs ``--other-tenant``."""
    doc = await allowed(
        client, "read a ticket", "read", lambda: client.get(f"{BASE}/requests/{ident}")
    )
    meta = _dict(_dict(doc).get("metadata"))
    if meta.get("mine") is not True and not other:
        raise ApiError(
            f"{ident} belongs to {meta.get('tenant') or 'another tenant'} "
            f"(class {meta.get('priority')}), not to this key; nothing was changed. "
            f"To {action} it all the same, add --other-tenant.",
            code="other_tenant",
        )
    return meta


def _describe(meta: Mapping[str, Any]) -> str:
    text = f"of {meta.get('tenant') or '?'}, class {meta.get('priority')}"
    if meta.get("position"):
        text += f", place {meta['position']}"
    return text


@queue_app.command("cancel")
def queue_cancel(
    ticket: str,
    other: bool = _OTHER,
    yes: bool = _YES,
    json_out: bool = cli.JSON_OPTION,
) -> None:
    """Take a ticket out of the queue: your own, or anyone's with an admin key and
    --other-tenant."""
    ident = _ticket(ticket)
    cli.want_json(json_out)
    meta = with_broker(lambda client, _found: _look(client, ident, "cancel", other))
    cli._confirm(f"cancel {ident} ({_describe(meta)})", yes=yes)

    async def work(client: StudioForgeClient, _found: set[str]) -> Any:
        return await allowed(
            client,
            "cancel a ticket",
            "inference",
            lambda: client.delete(f"{BASE}/requests/{ident}"),
        )

    doc = with_broker(work)
    if cli.want_json(json_out):
        cli.emit(doc)
    else:
        _print_ticket(doc)


@queue_app.command("bump")
def queue_bump(
    ticket: str,
    priority: int = typer.Option(..., "--priority", "-p", min=1, max=3, help="1, 2 or 3."),
    other: bool = _OTHER,
    yes: bool = _YES,
    json_out: bool = cli.JSON_OPTION,
) -> None:
    """Change the class of a ticket. The server lowers it to what the tenant and key may have.
    Somebody else's ticket needs --other-tenant, and is asked about."""
    ident = _ticket(ticket)
    cli.want_json(json_out)
    meta = with_broker(lambda client, _found: _look(client, ident, "change", other))
    if meta.get("mine") is not True:
        cli._confirm(f"change {ident} ({_describe(meta)}) to class {priority}", yes=yes)

    async def work(client: StudioForgeClient, _found: set[str]) -> Any:
        return await allowed(
            client,
            "change a ticket",
            "inference",
            lambda: client.patch(f"{BASE}/requests/{ident}", {"priority": priority}),
        )

    doc = with_broker(work)
    if cli.want_json(json_out):
        cli.emit(doc)
    else:
        _print_ticket(doc)


# ---------------------------------------------------------------------------
# sfctl queue why, rehearse, mode
# ---------------------------------------------------------------------------


def _who(tenant: Any, priority: Any) -> str:
    """``background bench``; below admin the server names other tenants ``other``."""
    word = CLASS_NAMES.get(priority, "")
    if tenant == "other":
        return f"another tenant's {word} work" if word else "another tenant"
    words = " ".join(part for part in (word, str(tenant or "")) if part)
    if not words:
        return "somebody"
    return words if tenant else f"{words} work"


def _on(devices: Any) -> str:
    return f" on GPU {_cards(devices)}" if _cards(devices) else ""


def _reason(code: Any, by_priority: Any = None) -> str:
    if code == "higher_priority" and by_priority in CLASS_NAMES:
        return f"needed by {CLASS_NAMES[by_priority]} work"
    return _REASONS.get(str(code), str(code))


def _refused(code: Any) -> str:
    return _REFUSED.get(str(code)) or _WHY.get(str(code), str(code))


def _lasted(seconds: Any, word: str) -> str:
    if isinstance(seconds, (int, float)) and seconds >= 1:
        return f" {word} {cli.fmt_duration(seconds)}"
    return ""


def _moved(line: Mapping[str, Any], noun: str) -> str:
    """Who had to give way: ``background model of bench on GPU 0``."""
    parts = []
    for row in _rows(line.get("displaced")):
        head = f"{CLASS_NAMES.get(row.get('priority'), '')} {row.get('what') or noun}".strip()
        tenant = row.get("tenant")
        if tenant:
            head += " of another tenant" if tenant == "other" else f" of {tenant}"
        parts.append(head + _on(row.get("devices")))
    return " and ".join(parts) or noun + _on(line.get("devices"))


def _decision_words(line: Mapping[str, Any]) -> str:
    """What one decision says. A kind or a code this does not know is shown as it is."""
    kind, rule = str(line.get("kind")), str(line.get("rule"))
    devices = line.get("devices")
    who = _who(line.get("tenant"), line.get("priority"))
    cards = f"GPU {_cards(devices)}" if _cards(devices) else "the cards"
    if kind == "grant":
        if rule == "lease_book":
            return f"{who} took {cards} without the queue"
        turn = " (its turn)" if rule == "turn" else ""
        return f"{who} was given {cards}{_lasted(line.get('waited_s'), 'after waiting')}{turn}"
    if kind == "grant_failed":
        return f"{who} could not be given {cards}: the lease book refused"
    if kind == "queue":
        if rule == "stand_in":
            return f"{who} was refused; a place is kept for it until it asks again"
        return f"{who} joined the queue"
    if kind == "ready":
        return f"{cards} held for {who} until it asks again"
    if kind == "wait":
        codes = line.get("codes") or [rule]
        return f"{who} waits: {'; '.join(_refused(code) for code in codes)}"
    if kind == "refuse":
        return f"{who} was refused{_on(devices)}: {_refused(rule)}"
    if kind == "notice":
        if line.get("forced"):
            left = line.get("deadline_in_s")
            told = "told to leave"
            if isinstance(left, (int, float)):
                told += f" within {cli.fmt_duration(left)}"
        else:
            told = "asked to hand over"
        return f"{_moved(line, 'lease')} {told}: {_reason(rule, line.get('by_priority'))}"
    if kind == "withdraw":
        return f"{_moved(line, 'lease')} may stay: no longer needed"
    if kind == "drain":
        return f"{_moved(line, 'model')} asked to finish: {_reason(rule, line.get('by_priority'))}"
    if kind == "undrain":
        return f"{_moved(line, 'model')} may stay: no longer needed"
    if kind == "unload":
        back = "; it comes back later" if line.get("comes_back") else ""
        why = _reason(rule, line.get("by_priority"))
        return f"{_moved(line, 'model')} unloaded: {why}{back}"
    if kind == "restore":
        word = CLASS_NAMES.get(line.get("priority"), "")
        model = f"the {word} model" if word else "the model"
        return f"{model} moved earlier is loaded again{_on(devices)}"
    if kind == "end":
        held = _lasted(line.get("held_s"), "after")
        ends = {
            "released": f"{who} gave back {cards}{held}",
            "yielded": f"{who} gave back {cards} early and queued again",
            "preempted": f"{who} made way on {cards}{held}",
            "ttl_expired": f"{who} stopped renewing: its lease on {cards} ended",
            "holder_gone": f"the program of {who} is gone: its lease on {cards} ended",
            "claim_missed": f"{who} did not pick up {cards} in time",
            "grant_failed": f"the lease of {who} on {cards} was undone: the lease book refused",
        }
        text = ends.get(rule, f"the lease of {who} on {cards} ended: {rule}")
        if rule == "preempted" and line.get("because"):
            text += f": {_reason(line['because'])}"
        return text
    if kind == "expired":
        if rule == "stand_in_unused":
            return "the place kept for a program was not used and is free again"
        return f"{who} stopped waiting: {_REQUEST_ENDS.get(rule, rule)}"
    if kind == "cancelled":
        more = "" if rule == "request_cancelled" else f": {_REQUEST_ENDS.get(rule, rule)}"
        return f"the request of {who} was cancelled{more}"
    if kind == "failed":
        return f"the request of {who} failed: {_REQUEST_ENDS.get(rule, rule)}"
    if kind == "switch":
        switches = {
            "enforce": "the broker started deciding",
            "observe": "the broker went back to only watching",
        }
        return switches.get(rule, f"the broker switched: {rule}")
    return f"{kind} ({rule}): {who}{_on(devices)}"


def decision_sentence(line: Mapping[str, Any]) -> str:
    """One decision as a sentence, after its local time when it has one."""
    words = _decision_words(line)
    words = f"{words[:1].upper()}{words[1:]}."
    at = line.get("at")
    if not isinstance(at, (int, float)):
        return words
    return f"{cli.datetime.fromtimestamp(at).strftime('%Y-%m-%d %H:%M:%S')}  {words}"


def counters_line(counters: Mapping[str, Any]) -> str:
    def count(name: str, word: str) -> str:
        value = counters.get(name)
        n = sum(value.values()) if isinstance(value, dict) else int(value or 0)
        return f"{n} {word}{'' if n == 1 else 's'}"

    waits = _dict(counters.get("wait_s"))
    longest = ", ".join(
        f"{name} {cli.fmt_duration(_dict(waits.get(name)).get('longest') or 0)}"
        for name in CLASS_NAMES.values()
    )
    done = ", ".join(
        (
            count("grants", "grant"),
            count("preemptions", "preemption"),
            count("restores", "restore"),
            count("refusals", "refusal"),
        )
    )
    return f"since the server started: {done}; longest wait: {longest}"


def held_back_warning(held_back: str) -> str:
    return (
        "WARNING: the broker is set to enforce and only watches: "
        f"{_HELD_BACK.get(held_back, held_back)}. Look at `sfctl queue why`, then switch it on "
        "again with `sfctl queue mode enforce` (or keep it watching: `sfctl queue mode observe`)."
    )


def _warn(held_back: Any) -> None:
    if held_back:
        cli.STATE.console.print(
            held_back_warning(str(held_back)), markup=False, style="bold yellow"
        )


async def _ask_why(
    client: StudioForgeClient, what: str, action: str, needed: str, **params: Any
) -> dict[str, Any]:
    """``GET`` one of the broker's explaining documents, which an older broker does not have."""
    try:
        reply = await allowed(
            client, action, needed, lambda: client.get(f"{BASE}/{what}", **params)
        )
    except ApiError as exc:
        if exc.status_code != 404:
            raise
        raise ApiError(
            f"this server's GPU queue has no {what}: the server is older than this command needs.",
            code="broker_unavailable",
            status_code=404,
        ) from None
    return _dict(reply)


def _warn_unsaved(saved: Any) -> None:
    if saved is False:
        cli.STATE.console.print(
            "WARNING: the broker's state is not saved to disk: a restart may lose it.",
            markup=False,
            style="bold yellow",
        )


def _matching(model: str, evictions: list[dict[str, Any]]) -> str:
    """The evicted id that ``model`` names, whole or in part; ``model`` itself when none does."""
    ids = sorted({str(row.get("evicted")) for row in evictions})
    part = model.casefold()
    found = [i for i in ids if i.casefold() == part] or [i for i in ids if part in i.casefold()]
    if len(found) > 1:
        usage(f"'{model}' matches several models: {', '.join(found)}")
    return found[0] if found else model


def eviction_sentence(row: Mapping[str, Any], decision: Mapping[str, Any] | None) -> str:
    """Why one model was unloaded, from the broker's decision when there is one."""
    model = str(row.get("evicted") or "?")
    if decision is None:
        reason = str(row.get("reason") or "?")
        words = f"{model} was unloaded: {_EVICTED.get(reason, reason)}"
        if reason != "broker" and row.get("evicted_by"):
            words += f" (by {row['evicted_by']})"
        if row.get("decision") and reason != "broker":
            words += "; the broker's decision about it cannot be seen"
    else:
        rule = str(decision.get("rule"))
        tenant, priority = decision.get("tenant"), decision.get("priority")
        who = _who(tenant, priority) if tenant or priority else ""
        forced = "forced" if decision.get("forced") else "not forced"
        if decision.get("kind") == "end":
            why = f"rule {rule}"
            if decision.get("because"):
                why += f": {_reason(decision['because'])}"
            words = f"{model} was unloaded as the lease of {who or 'somebody'} ended ({why})"
        else:
            whom = f"for {who}" if who else "for no particular request"
            why = _reason(rule, decision.get("by_priority"))
            words = f"{model} was unloaded {whom}: {why} (rule {rule})"
        words += f", {forced}"
    at = row.get("ts")
    if not isinstance(at, (int, float)):
        return f"{words}."
    return f"{cli.datetime.fromtimestamp(at).strftime('%Y-%m-%d %H:%M:%S')}  {words}."


def _why_model(model: str, limit: int) -> None:
    async def work(client: StudioForgeClient, _found: set[str]) -> Any:
        evicted = await allowed(
            client, "read the evictions", "read", lambda: client.get("evictions")
        )
        said = await _ask_why(client, "decisions", "read the decisions", "read", limit=1000)
        return _rows(_dict(evicted).get("evictions")), said

    evictions, payload = with_broker(work)
    name = _matching(model, evictions)
    rows = [row for row in evictions if str(row.get("evicted")) == name]
    rows.sort(key=lambda row: row.get("ts") or 0, reverse=True)
    by_ref = {row["ref"]: row for row in _rows(payload.get("decisions")) if row.get("ref")}
    found = [(row, by_ref.get(row.get("decision"))) for row in rows[:limit]]
    if cli.STATE.json_out:
        cli.emit(
            {
                "model": name,
                "saved": payload.get("saved"),
                "held_back": payload.get("held_back"),
                "evictions": [{**row, "why": decision} for row, decision in found],
            }
        )
        return
    _warn(payload.get("held_back"))
    _warn_unsaved(payload.get("saved"))
    for row, decision in found:
        _say(eviction_sentence(row, decision))
    if not found:
        _say(f"no eviction of {name} found since the server started")


@queue_app.command("why")
def queue_why(
    model: str | None = typer.Argument(
        None, help="Why this model was unloaded: its id, or a unique part of it."
    ),
    limit: int = typer.Option(
        20, "--limit", "-n", min=1, max=1000, help="How many decisions, or evictions of MODEL."
    ),
    json_out: bool = cli.JSON_OPTION,
) -> None:
    """What the broker decided and why, newest first. Below admin: about your own tenants."""
    cli.want_json(json_out)
    if model is not None:
        _why_model(model, limit)
        return
    payload = with_broker(
        lambda client, _found: _ask_why(
            client, "decisions", "read the decisions", "read", limit=limit
        )
    )
    if cli.want_json(json_out):
        cli.emit(payload)
        return
    _warn(payload.get("held_back"))
    _warn_unsaved(payload.get("saved"))
    if payload.get("mode") == "observe" and not payload.get("held_back"):
        _say(f"the broker {_MODES['observe']} (mode observe)")
    rows = _rows(payload.get("decisions"))
    for row in rows:
        _say(decision_sentence(row))
    if not rows:
        # Below admin a page is filtered after it is cut: it may be empty with older ones left.
        older = payload.get("next_before") is not None
        _say(
            f"none of the last {limit} decisions is about your tenants; try a larger --limit"
            if older
            else "no decision to show"
        )
    _say(counters_line(_dict(payload.get("counters"))))


@queue_app.command("rehearse")
def queue_rehearse(json_out: bool = cli.JSON_OPTION) -> None:
    """What a deciding broker would do right now. Nothing is done (admin)."""
    cli.want_json(json_out)
    payload = with_broker(
        lambda client, _found: _ask_why(client, "rehearsal", "rehearse the queue", "admin")
    )
    if cli.want_json(json_out):
        cli.emit(payload)
        return
    _warn(payload.get("held_back"))
    _say(f"a rehearsal: nothing is done (the mode is {payload.get('mode') or '?'})")
    would = _dict(payload.get("would_do"))
    if would:
        steps = ", ".join(f"{_ACTIONS.get(name, name)} x {n}" for name, n in would.items())
        _say(f"it would: {steps}")
    else:
        _say("it would change nothing right now")
    for row in _rows(payload.get("would_decide")):
        _say(f"  would decide: {decision_sentence(row)}")
    _say(
        f"requests waiting: {payload.get('waiting') or 0}; "
        f"models it would protect: {payload.get('protected_models') or 0}"
    )
    memory = _dict(payload.get("host_memory"))
    level = str(memory.get("level") or "unknown")
    text = f"host memory: {level}"
    if isinstance(memory.get("commit_free_gib"), (int, float)):
        text += f", {memory['commit_free_gib']:.0f} GiB of commit free"
    if level in _HOST_EFFECT:
        text += f"; {_HOST_EFFECT[level]}"
    _say(text)


async def _mode_now(client: StudioForgeClient, found: set[str]) -> dict[str, Any]:
    """Mode, ``held_back`` and the broker's features; the decision log carries the first two."""
    doc = await _ask_why(client, "decisions", "read the broker's mode", "read", limit=1)
    return {
        "mode": doc.get("mode"),
        "held_back": doc.get("held_back"),
        "features": [name for name in _BROKER_FEATURES if name in found],
    }


def _print_mode(now: Mapping[str, Any]) -> None:
    mode = now.get("mode")
    if mode:
        _say(f"mode: {mode} ({_MODES.get(str(mode), 'unknown to this sfctl')})")
    else:
        _say("mode: unknown, the broker does not answer now")
    _say(f"features: {', '.join(now.get('features') or []) or 'none'}")
    _warn(now.get("held_back"))


async def _can_be_switched(client: StudioForgeClient) -> None:
    """A broker that is off or has stopped is not in the capabilities, but its setting can still
    be saved. Only a server without the setting is refused."""
    if BROKER_FEATURE in await features(client):
        return
    try:
        payload = await client.get("config")
    except ApiError as exc:
        if exc.status_code not in (404, 405):
            raise
        payload = {}
    if "mode" not in _dict(_dict(_dict(payload).get("config")).get("broker")):
        await require_broker(client)


@queue_app.command("mode")
def queue_mode(
    mode: str | None = typer.Argument(None, help="observe or enforce; without it: show."),
    yes: bool = _YES,
    json_out: bool = cli.JSON_OPTION,
) -> None:
    """Show whether the broker decides or only watches, or change it (admin). `observe` is the
    way to stop it and is never asked about."""
    cli.want_json(json_out)
    if mode is None:
        now = with_broker(_mode_now)
        if cli.want_json(json_out):
            cli.emit(now)
        else:
            _print_mode(now)
        return
    if mode not in _MODES:
        usage(
            f"'{mode}' is not a mode: write observe or enforce (off needs "
            "`sfctl config set broker.mode=off` and a restart)"
        )
    cli.with_client(_can_be_switched)
    if mode == "enforce":
        cli._confirm(
            "let the broker decide (enforce): requests wait in a queue, and higher-priority work "
            "can make lower-priority work give way",
            yes=yes,
        )

    async def work(client: StudioForgeClient) -> dict[str, Any]:
        reply = await allowed(
            client,
            "change the broker's mode",
            "admin",
            lambda: client.set_config({"broker.mode": mode}),
        )
        restart = "broker.mode" in (_dict(reply).get("restart_required") or [])
        # The change is saved by now: not being able to look again must not read as a failure.
        now: dict[str, Any] = {"mode": None, "held_back": None, "features": []}
        try:
            found = await features(client)
            if BROKER_FEATURE in found:
                now = await _mode_now(client, found)
        except CompanionError:
            pass
        restart = restart or (now["mode"] is not None and now["mode"] != mode)
        return {"saved": mode, **now, "restart_required": restart}

    result = cli.with_client(work)
    if cli.want_json(json_out):
        cli.emit(result)
        return
    _say(f"saved: broker.mode = {mode}")
    _print_mode(result)
    if result["restart_required"]:
        _say("restart needed: the change counts after a restart (sfctl recover --restart)")
    else:
        _say("no restart needed")


# ---------------------------------------------------------------------------
# sfctl reservations
# ---------------------------------------------------------------------------


@reservations_app.callback()
def reservations(ctx: typer.Context, json_out: bool = cli.JSON_OPTION) -> None:
    """What is reserved or paused now, and until when."""
    if ctx.invoked_subcommand is not None:
        return

    async def work(client: StudioForgeClient, _found: set[str]) -> Any:
        return await allowed(
            client, "read reservations", "read", lambda: client.get(f"{BASE}/overrides")
        )

    payload = with_broker(work)
    if cli.want_json(json_out):
        cli.emit(payload)
        return
    rows = _rows(payload.get("overrides"))
    if rows:
        cli.STATE.console.print(overrides_table(rows))
    else:
        cli.STATE.console.print("nothing is reserved or paused")


def _fits(row: Mapping[str, Any], body: Mapping[str, Any], cards: list[dict[str, Any]]) -> bool:
    """Whether the cards that the server picked for ``row`` are such as ``body`` asks for now."""
    mine = [c for c in cards if c.get("index") in (row.get("devices") or [])]
    classes, least = body.get("class_keys"), body.get("min_free_gib") or 0
    return len(mine) == body["count"] and all(
        (not classes or c.get("class_key") in classes) and (c.get("total_gib") or 0) >= least
        for c in mine
    )


def _same(
    row: Mapping[str, Any], body: Mapping[str, Any], cards: list[dict[str, Any]] | None = None
) -> bool:
    """Whether a standing override already is what ``body`` asks for, its end aside.

    ``cards``: the server's, for a ``body`` that names a number of them."""
    starts_in = max(0.0, (row.get("from") or 0) - (row.get("server_time") or 0))
    return (
        bool(row.get("mine"))
        and row.get("client_ref") == body.get("client_ref")
        and all(
            row.get(name) == body.get(name)
            for name in ("kind", "tenant", "target")
            if body.get(name) is not None or row.get(name) is not None
        )
        and (
            _fits(row, body, cards or [])
            if "count" in body
            else sorted(row.get("devices") or []) == sorted(body.get("devices") or [])
        )
        and bool(row.get("preempt")) == bool(body.get("preempt"))
        and row.get("host_memory_gib") == body.get("host_memory_gib")
        and abs(starts_in - (body.get("starts_in_s") or 0)) <= 60
    )


async def set_override(
    client: StudioForgeClient, body: dict[str, Any], seconds: float, found: set[str]
) -> dict[str, Any]:
    """Create an override that ends ``seconds`` from now on the SERVER's clock.

    Safe to repeat: with a ``client_ref`` an equal standing override of this key with the same end
    (within a minute) is returned (``already: true``), and a lost reply is asked for again under the
    same idempotency key. ``enforced: false`` says that the broker only watches for now.
    """
    enforced = ENFORCED_FEATURE in found
    if body.get("client_ref"):
        cards = None
        if "count" in body:
            cards = _rows(_dict(await client.get(f"{BASE}/state")).get("devices"))
        listing = await client.get(f"{BASE}/overrides")
        for row in _rows(listing.get("overrides") if isinstance(listing, dict) else None):
            ends_in = seconds + (body.get("starts_in_s") or 0)
            if _same(row, body, cards) and abs((row.get("until_in_s") or 0) - ends_in) <= 60:
                return {"enforced": enforced, **row, "already": True}
    made = await _send(client, "POST", f"{BASE}/overrides", {**body, "for_s": seconds})
    if not isinstance(made, dict) or not made.get("id"):
        raise CompanionError("the server answered without a reservation id; check the list")
    chosen = "count" in body  # the server picked the cards
    if not chosen and sorted(made.get("devices") or []) != sorted(body.get("devices") or []):
        # A server that dropped the cards would have paused the tenant everywhere.
        await client.delete(f"{BASE}/overrides/{made['id']}")
        raise ApiError(
            "the server did not take the list of cards; the reservation was cleared again",
            code="unsupported_by_server",
        )
    return {"enforced": enforced, **made}


async def _send(client: StudioForgeClient, method: str, path: str, body: dict[str, Any]) -> Any:
    """A changing call that survives a lost reply: asked again under the same idempotency key."""
    headers = {"Idempotency-Key": f'"{uuid.uuid4()}"'}
    for attempt in range(4):
        try:
            return await client.request(method, path, json_body=body, headers=headers)
        except ServerUnreachable:
            if attempt:
                raise
        except ApiError as exc:
            # The first call is still being answered: the same key gets its answer in a moment.
            if exc.code != "idempotency_in_progress" or attempt == 3:
                raise
            await asyncio.sleep(1)
    raise CompanionError("the server did not answer")  # not reached


def _print_set(made: dict[str, Any], json_out: bool) -> None:
    if cli.want_json(json_out):
        cli.emit(made)
        return
    already = " (it was set already)" if made.get("already") else ""
    cli.STATE.console.print(
        f"{made.get('id')}: {override_line(made)} for {_override_ends(made)}{already}"
    )
    if not made.get("enforced", True):
        cli.STATE.console.print("note: the broker only watches for now; this has no effect yet")
    if made.get("waiting_for"):
        cli.STATE.console.print(
            "still on the cards: " + ", ".join(str(i) for i in made["waiting_for"])
        )


def _ref(value: str | None) -> dict[str, str]:
    if value is None:
        return {}
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", value):
        usage("--ref is up to 40 letters, digits, - or _ (no content)")
    return {"client_ref": value}


_FOR = typer.Option(..., "--for", help="How long: 45m, 2h, 1d.")
_REF = typer.Option(None, "--ref", help="Your own name for it, to find and clear it again.")
_PREEMPT = typer.Option(
    False, "--preempt", help="Also ask present holders to leave, with notice and grace."
)


@reservations_app.command("set")
def reservations_set(
    gpus: str | None = typer.Argument(None, help="The cards, e.g. 2,3. Or leave out, see --count."),
    duration: str = _FOR,
    starts_in: str | None = typer.Option(
        None, "--in", help="Start later: 30m, 2h. --for then counts from that start."
    ),
    count: int | None = typer.Option(
        None, "--count", help="How many cards of one class; the server picks them."
    ),
    card_class: str | None = typer.Option(
        None, "--class", help="With --count: classes that will do, comma separated (sfctl plan)."
    ),
    min_free: float | None = typer.Option(
        None, "--min-free", help="With --count: GiB each card must have."
    ),
    memory: float | None = typer.Option(
        None, "--memory", help="System memory in GiB it will use. Shown in the plan only."
    ),
    to: str = typer.Option(
        "owner", "--to", help="A tenant's name, 'owner' (the person at the machine) or 'nobody'."
    ),
    preempt: bool = _PREEMPT,
    ref: str | None = _REF,
    yes: bool = _YES,
    json_out: bool = cli.JSON_OPTION,
) -> None:
    """Keep cards for ONE tenant. Everyone else is refused there, whatever their class."""
    cli.want_json(json_out)
    body: dict[str, Any] = {
        "kind": "reserve_devices",
        "tenant": None if to == "nobody" else to,
        "preempt": preempt,
        **needs_of(count, card_class, min_free, memory, None),
        **_ref(ref),
    }
    if (gpus is None) == (count is None):
        usage("name the cards (2,3), or say --count how many")
    if gpus is not None:
        if card_class is not None or min_free is not None:
            usage("--class and --min-free go with --count")
        body["devices"] = parse_gpus(gpus)
    if starts_in is not None:
        body["starts_in_s"] = parse_duration(starts_in)
    seconds = parse_duration(duration)
    if preempt:
        cli._confirm(
            f"keep {f'GPU {gpus}' if gpus else f'{count} GPU(s)'} for {to} for "
            f"{_left(seconds)} and make everyone else leave them",
            yes=yes,
        )

    async def work(client: StudioForgeClient, found: set[str]) -> Any:
        return await allowed(
            client, "reserve cards", "admin", lambda: set_override(client, body, seconds, found)
        )

    _print_set(with_broker(work), json_out)


@reservations_app.command("pause")
def reservations_pause(
    tenants: str = typer.Argument(..., help="Who gets no new cards: a tenant, or several (a,b)."),
    duration: str = _FOR,
    gpus: str | None = typer.Option(None, "--gpus", help="Only these cards, e.g. 0,1."),
    preempt: bool = typer.Option(
        False, "--preempt", help="Also ask the paused tenants to leave, with notice and grace."
    ),
    ref: str | None = _REF,
    yes: bool = _YES,
    json_out: bool = cli.JSON_OPTION,
) -> None:
    """Keep tenants OFF cards. Everyone else goes on as before. For your own tenants an
    inference key is enough."""
    cli.want_json(json_out)
    names = sorted({part.strip() for part in tenants.split(",") if part.strip()})
    if not names or any(not _TENANT.fullmatch(name) for name in names):
        usage(f"'{tenants}' is not a list of tenant names; see `sfctl priorities`")
    body: dict[str, Any] = {
        "kind": "pause_tenant",
        "target": {"tenant": names[0]} if len(names) == 1 else {"tenants": names},
        "preempt": preempt,
        **_ref(ref),
    }
    if gpus is not None:
        body["devices"] = parse_gpus(gpus)
    seconds = parse_duration(duration)
    if preempt:
        where = f"GPU {_cards(body['devices'])}" if gpus is not None else "all GPUs"
        cli._confirm(f"make {', '.join(names)} leave {where} for {_left(seconds)}", yes=yes)

    async def work(client: StudioForgeClient, found: set[str]) -> Any:
        return await allowed(
            client,
            "pause a tenant that is not in its own policy row",
            "admin",
            lambda: set_override(client, body, seconds, found),
        )

    _print_set(with_broker(work), json_out)


@reservations_app.command("extend")
def reservations_extend(
    override: str = typer.Argument(..., help="The id (ov_...)."),
    duration: str = _FOR,
    json_out: bool = cli.JSON_OPTION,
) -> None:
    """Set another end, without a gap: counted from now, or from its start if it has not begun.
    Only for what this key made."""
    cli.want_json(json_out)
    if not _OVERRIDE.fullmatch(override):
        usage(f"'{override}' is not a reservation id (ov_...)")
    seconds = parse_duration(duration)

    async def work(client: StudioForgeClient, found: set[str]) -> Any:
        async def change() -> Any:
            path = f"{BASE}/overrides/{override}"
            made = await _send(client, "PATCH", path, {"for_s": seconds})
            return {"enforced": ENFORCED_FEATURE in found, **made}

        return await allowed(client, "extend a reservation", "admin", change)

    _print_set(with_broker(work), json_out)


@reservations_app.command("clear")
def reservations_clear(
    override: str | None = typer.Argument(None, help="The id (ov_...)."),
    ref: str | None = typer.Option(None, "--ref", help="Or your own name for it."),
    json_out: bool = cli.JSON_OPTION,
) -> None:
    """Clear one. A key clears only what the same key made; already gone counts as done."""
    cli.want_json(json_out)
    if (override is None) == (ref is None):
        usage("name one: an id, or --ref")
    if override is not None and not _OVERRIDE.fullmatch(override):
        usage(f"'{override}' is not a reservation id (ov_...)")

    async def work(client: StudioForgeClient, _found: set[str]) -> Any:
        ids = [override]
        if ref is not None:
            listing = await client.get(f"{BASE}/overrides")
            rows = _rows(listing.get("overrides") if isinstance(listing, dict) else None)
            ids = [r.get("id") for r in rows if r.get("mine") and r.get("client_ref") == ref]
        cleared, gone = [], []

        async def drop(ident: Any) -> None:
            try:
                await client.delete(f"{BASE}/overrides/{ident}")
                cleared.append(ident)
            except ApiError as exc:
                if exc.status_code != 404:
                    raise
                gone.append(ident)

        for ident in ids:
            await allowed(client, "clear a reservation", "admin", partial(drop, ident))
        return {"cleared": cleared, "already_gone": gone}

    result = with_broker(work)
    if cli.want_json(json_out):
        cli.emit(result)
    elif result["cleared"]:
        cli.STATE.console.print("cleared " + ", ".join(result["cleared"]))
    else:
        cli.STATE.console.print("nothing to clear")


# ---------------------------------------------------------------------------
# sfctl priorities, whoami, audit
# ---------------------------------------------------------------------------


@priorities_app.callback()
def priorities(ctx: typer.Context, json_out: bool = cli.JSON_OPTION) -> None:
    """Each tenant's default priority and the best it can reach (1 is best)."""
    if ctx.invoked_subcommand is not None:
        return

    async def work(client: StudioForgeClient, _found: set[str]) -> Any:
        return await allowed(
            client, "read priorities", "read", lambda: client.get(f"{BASE}/tenants")
        )

    payload = with_broker(work)
    if cli.want_json(json_out):
        cli.emit(payload)
        return
    table = cli._table(
        "Tenant", "Default", "Best", "Can be interrupted", "Idle models unload after"
    )
    for row in _rows(payload.get("tenants")):
        opt_in = row.get("preemption") == "opt_in" or row.get("role") == "benchmark"
        idle = row.get("idle_evict_after")
        _row(
            table,
            str(row.get("name")),
            _class(row.get("default_priority", 3)),
            _class(row.get("priority_ceiling", 3)),
            "only if its program agreed" if opt_in else "after notice",
            _left(idle) if idle else "-",
        )
    cli.STATE.console.print(table)


@priorities_app.command("set")
def priorities_set(
    tenant: str,
    default: int | None = typer.Option(None, "--default", min=1, max=3),
    ceiling: int | None = typer.Option(None, "--ceiling", min=1, max=3),
    yes: bool = _YES,
    json_out: bool = cli.JSON_OPTION,
) -> None:
    """Change a tenant's default priority or ceiling (admin)."""
    cli.want_json(json_out)
    if not _TENANT.fullmatch(tenant):
        usage(f"'{tenant}' is not a tenant name; see `sfctl priorities`")
    body = {
        name: value
        for name, value in (("default_priority", default), ("priority_ceiling", ceiling))
        if value is not None
    }
    if not body:
        usage("give --default, --ceiling or both")

    async def look(client: StudioForgeClient, _found: set[str]) -> Any:
        # PATCH creates a row for an unknown name: a typing error would make a new tenant.
        listing = await allowed(
            client, "read priorities", "read", lambda: client.get(f"{BASE}/tenants")
        )
        found = {str(r.get("name")): r for r in _rows(_dict(listing).get("tenants"))}
        if tenant not in found:
            raise ApiError(
                f"no tenant '{tenant}'; the server knows: {', '.join(found)}",
                code="tenant_not_found",
            )
        return found[tenant]

    before = with_broker(look)
    changes = ", ".join(
        f"{word} {before.get(name, 3)} to {body[name]}"
        for name, word in (("default_priority", "default"), ("priority_ceiling", "best"))
        if name in body
    )
    cli._confirm(f"change {tenant}: {changes}", yes=yes)

    async def work(client: StudioForgeClient, _found: set[str]) -> Any:
        return await allowed(
            client,
            "change priorities",
            "admin",
            lambda: client.patch(f"{BASE}/tenants/{tenant}", body),
        )

    row = with_broker(work)
    if cli.want_json(json_out):
        cli.emit(row)
    else:
        cli.STATE.console.print(
            f"{row.get('name')}: default {_class(row.get('default_priority'))}, "
            f"best {_class(row.get('priority_ceiling'))}"
        )


def whoami(json_out: bool = cli.JSON_OPTION) -> None:
    """Test the key: what it counts as and what it may do. Never shows the key."""

    async def work(client: StudioForgeClient, _found: set[str]) -> Any:
        return await client.get(f"{BASE}/whoami")

    me = _dict(with_broker(work))
    # The contract says that no part of a key is ever in it; if a server adds a hint, it ends here.
    me["principal"] = {k: v for k, v in _dict(me.get("principal")).items() if k in _PRINCIPAL}
    if cli.want_json(json_out):
        cli.emit(me)
        return
    who = _dict(me.get("principal"))
    may = _dict(me.get("may"))
    table = cli._table("Field", "Value", title="This key")
    _row(table, "name", str(who.get("key_name") or who.get("kind") or "-"))
    _row(table, "scope", str(me.get("scope")))
    matched = {"name": "", "label": " (by its label)", "default": " (the key's default)"}
    _row(
        table,
        "counts as",
        str(me.get("tenant") or "-") + matched.get(str(me.get("tenant_matched_by")), ""),
    )
    _row(
        table,
        "default / best priority",
        f"{me.get('default_priority')} / {me.get('priority_ceiling')}",
    )
    _row(table, "ends in", _left(who.get("expires_in_s")) if who.get("expires_in_s") else "never")
    _row(
        table,
        "may lease and queue",
        "yes" if may.get("take_leases") else "no: needs scope inference",
    )
    if "pause_own_tenants" in may:
        own = "yes" if may["pause_own_tenants"] else "no: the key has no policy row of its own"
        _row(table, "may keep its own tenants off cards", own)
    _row(
        table,
        "may reserve, set priorities, read the whole audit",
        "yes" if may.get("change_policy") else "no: needs scope admin",
    )
    cli.STATE.console.print(table)


def audit(
    limit: int = typer.Option(50, "--limit", "-n", min=1, max=1000),
    json_out: bool = cli.JSON_OPTION,
) -> None:
    """Who was cut and why, who changed rules or reserved cards. Below admin: your own tenants."""

    async def work(client: StudioForgeClient, _found: set[str]) -> Any:
        return await allowed(
            client,
            "read the audit log",
            "inference",
            lambda: client.get(f"{BASE}/audit", limit=limit),
        )

    payload = with_broker(work)
    if cli.want_json(json_out):
        cli.emit(payload)
        return
    table = cli._table("When", "Who", "What", "On", "Tenant", "Why")
    for row in _rows(payload.get("entries")):
        at = row.get("at")
        _row(
            table,
            cli.datetime.fromtimestamp(at).strftime("%Y-%m-%d %H:%M:%S")
            if isinstance(at, (int, float))
            else "-",
            str(row.get("actor") or "-"),
            str(row.get("action") or "").removeprefix("broker.").replace("_", " "),
            str(row.get("target")),
            str(row.get("tenant") or "-"),
            str(_dict(row.get("new")).get("reason_code") or "-").replace("_", " "),
        )
    cli.STATE.console.print(table)


cli.app.command("plan")(plan)
cli.app.add_typer(queue_app, name="queue")
cli.app.add_typer(reservations_app, name="reservations")
cli.app.add_typer(priorities_app, name="priorities")
cli.app.command("whoami")(whoami)
cli.app.command("audit")(audit)
