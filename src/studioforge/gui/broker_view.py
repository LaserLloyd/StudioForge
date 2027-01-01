"""Words and shapes of the panel's "GPU queue" section (docs/BROKER.md).

Pure functions of the broker's own documents (``GET /api/broker/v1/state``,
``/decisions``, ``/rehearsal``): no NiceGUI, no I/O. A code or a kind this module
does not know is shown as it is, so that a newer broker never breaks the page.

Never shown: a holder's text, a job id, a label, a process name or a key. A model id
only when the caller says the viewer may see it.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from studioforge.gui.state import format_duration

CLASS_WORDS: dict[int, str] = {1: "interactive", 2: "requested", 3: "background"}

#: Every ``blocked_by`` code of ``common.schema.json``.
BLOCKED_BY: dict[str, str] = {
    "held": "another holder has the card",
    "guarded": "its holder is protected from being moved for now",
    "occupied": "a program outside the broker is using the card",
    "reserved": "the card is reserved",
    "set_aside": "the card is being kept for a request ahead of it",
    "host_memory": "not enough free host memory",
    "probe_unhealthy": "the GPU reading is broken",
    "settling": "the server has just started and moves nothing yet",
    "tenant_paused": "its tenant is paused",
    "tenant_not_released": "its tenant has not let go of memory from an earlier lease",
    "resident_busy": "a model on the card is answering",
    "resident_not_idle": "a model on the card has not been idle long enough",
    "resident_protected": "a model on the card belongs to a program that did not agree to be moved",
    "resident_pinned": "a pinned model is on the card",
    "memory_not_free": "the card's memory is not free yet",
    "ahead_in_queue": "an earlier request goes first",
    "preempt_limit": "this tenant has been moved as often as is allowed for now",
    "no_fit": "no set of cards can hold it",
    "reacquire_hold": "the card is kept for the program that just gave it back",
    "dormant": "passed over until its program asks again",
}

#: Why somebody has to give way (lease notices, drains and unloads).
REASONS: dict[str, str] = {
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

#: Why an acquire was refused; a ``blocked_by`` code reads the same way.
REFUSALS: dict[str, str] = {
    **BLOCKED_BY,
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

REQUEST_ENDS: dict[str, str] = {
    "request_expired": "no card in time, or nobody asked for it any more",
    "request_cancelled": "cancelled",
    "broker_disabled": "the broker was switched off",
    "load_failed": "the load failed twice",
    "exact_load_unavailable": "this machine cannot do that exact load",
    "unsatisfiable": "this machine can no longer meet it",
    "key_revoked": "its key was revoked",
}

#: ``would_do`` of the rehearsal, by the server's name of the action.
ACTIONS: dict[str, str] = {
    "GrantLease": "give out a lease",
    "EndLease": "end a lease",
    "ShrinkLease": "change a lease's cards",
    "AskToVacate": "ask a holder to leave",
    "DrainResident": "let a model finish, then unload it",
    "UndrainResident": "let a model stay after all",
    "UnloadResident": "unload a model",
    "RestoreResident": "load a model again",
}

CARD_STATUS: dict[str, str] = {
    "free": "free",
    "resident": "a model is loaded",
    "leased": "leased",
    "reserved": "reserved",
    "occupied": "in use outside the broker",
    "unknown": "cannot be read",
}

NOT_READY: dict[str, str] = {
    "probe_unhealthy": "The GPU reading is broken: nothing is granted.",
    "settling": "Just started: nothing is moved for the first minutes.",
    "starting": "The broker is still starting.",
}

_HOST_EFFECT: dict[str, str] = {
    "low": "new background work that needs RAM waits",
    "short": "work that needs RAM waits and idle models are unloaded",
    "critical": "the broker moves work to free host memory",
}

_HELD_BACK: dict[str, str] = {
    "unclean_stop": "the server did not end in good order while the broker was deciding",
    "damaged_database": "the broker's database was damaged and has been set aside",
    "rounds_failed": "it could not do its work several times in a row",
    "switched_off": "it was switched off, and that could not be saved",
    "leases_unreadable": "the leases from before the restart could not be read",
}

SWITCH_LABEL = "Let the broker decide"
WATCH_LABEL = "Keep it watching"

CONFIRM_ON = (
    "From now on the broker decides. A request that cannot be met waits in a queue, and "
    "higher-priority work can make lower-priority work give way: a holder gets notice first, "
    "and idle models are unloaded. Saved as broker.mode = enforce; it takes effect at once, "
    "and you can turn it off at any time."
)
CONFIRM_OFF = (
    "Stop deciding now? Waiting requests end, notices are withdrawn and leases go on as "
    "before. Nothing is unloaded."
)


# ---------------------------------------------------------------------------
# Small words
# ---------------------------------------------------------------------------


def class_word(priority: Any) -> str:
    return CLASS_WORDS.get(priority, "" if priority is None else f"class {priority}")


def cards_word(devices: Sequence[int] | None) -> str:
    """``card 0``, ``cards 0 and 1``, ``cards 0, 1 and 2``; ``""`` for none."""
    names = [str(d) for d in devices or ()]
    if not names:
        return ""
    if len(names) == 1:
        return f"card {names[0]}"
    return f"cards {', '.join(names[:-1])} and {names[-1]}"


def who(tenant: Any, priority: Any) -> str:
    """``background bench``; what is missing is left out."""
    words = " ".join(x for x in (class_word(priority), str(tenant or "")) if x)
    if not words:
        return "somebody"
    return words if tenant else f"{words} work"


def clock_text(at: float | None, now: float | None = None) -> str:
    """Local ``14:02``; with the date when it is not the day of ``now``."""
    if at is None:
        return ""
    stamp = time.localtime(float(at))
    today = time.localtime(time.time() if now is None else float(now))
    same = (stamp.tm_year, stamp.tm_yday) == (today.tm_year, today.tm_yday)
    return time.strftime("%H:%M" if same else "%d %b %H:%M", stamp)


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def _on(devices: Sequence[int] | None, word: str = "on") -> str:
    cards = cards_word(devices)
    return f" {word} {cards}" if cards else ""


def _reason(code: Any, by_priority: Any = None) -> str:
    if code == "higher_priority" and by_priority in CLASS_WORDS:
        return f"needed by {CLASS_WORDS[by_priority]} work"
    return REASONS.get(str(code), str(code))


# ---------------------------------------------------------------------------
# The header
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Header:
    """``deciding``: what the switch shows. ``can_turn_on``: a stopped broker cannot."""

    text: str
    warning: str
    deciding: bool
    can_turn_on: bool


def header(mode: str, held_back: str | None, stopped_because: str | None) -> Header:
    deciding = mode == "enforce"
    if stopped_because is not None:
        why = (
            "it stopped answering"
            if stopped_because == "hangs"
            else f"it failed several times in a row ({stopped_because})"
        )
        text = f"Stopped: {why}. Models and leases work as they do without it."
    elif deciding:
        text = "Decides: lower priorities give way to higher ones"
    elif mode == "observe":
        text = "Only watches: nothing is changed"
    else:
        text = f"Mode: {mode}"

    warning = ""
    if held_back:
        why = _HELD_BACK.get(held_back, held_back)
        todo = (
            "Restart the server, look at the last decisions, then switch it on again."
            if stopped_because is not None
            else f"Look at the last decisions below, then switch “{SWITCH_LABEL}” on again, "
            f"or choose “{WATCH_LABEL}”."
        )
        warning = f"It is set to decide but only watches: {why}. {todo}"
    elif stopped_because is not None:
        warning = "Restart the server to start the broker again."
    return Header(text, warning, deciding, deciding or stopped_because is None)


def mode_saved_note(wanted: str, mode: str) -> tuple[str, str]:
    """``(message, kind)`` after ``broker.mode`` was saved; ``mode``: what the broker does now."""
    if wanted == "enforce" and mode != "enforce":
        return (
            "Saved, but the broker could not start deciding. Restart the server.",
            "warning",
        )
    if wanted == "enforce":
        return "The broker decides from now on.", "positive"
    return "The broker only watches from now on.", "positive"


# ---------------------------------------------------------------------------
# Cards and host memory
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CardRow:
    title: str
    lines: list[str]
    warn: bool = False


def _lease_line(lease: Mapping[str, Any], now: float | None) -> str:
    text = f"Lease: {who(lease.get('tenant'), lease.get('priority'))}"
    if lease.get("kind") == "benchmark":
        text += " · benchmark"
    since = clock_text(lease.get("acquire_time"), now)
    if since:
        text += f" · since {since}"
    if lease.get("phase") == "preempting":
        text += " · asked to leave"
    elif lease.get("phase") == "pending_claim":
        text += " · not picked up yet"
    return text


def _model_line(row: Mapping[str, Any], show_models: bool) -> str:
    name = f" {row['model_id']}" if show_models and row.get("model_id") else ""
    state = "answering" if row.get("busy") else f"idle {format_duration(row.get('idle_s') or 0)}"
    pinned = " · pinned" if row.get("pinned") else ""
    return f"Model{name}: {who(row.get('tenant'), row.get('priority'))} · {state}{pinned}"


def card_rows(state: Mapping[str, Any], *, show_models: bool = False) -> list[CardRow]:
    """What holds each card, what is set aside or reserved on it."""
    now = state.get("generated_at")
    leases = {x.get("id"): x for x in state.get("leases") or ()}
    requests = {x.get("id"): x for x in state.get("requests") or ()}
    overrides = {x.get("id"): x for x in state.get("overrides") or ()}
    rows = []
    for card in state.get("devices") or ():
        index, status = card.get("index"), str(card.get("status"))
        title = f"Card {index} · {CARD_STATUS.get(status, status)}"
        free, total = card.get("free_gib"), card.get("total_gib")
        if free is not None and total is not None:
            title += f" · {free:.1f} of {total:.0f} GiB free"

        lines = [_lease_line(leases[i], now) for i in card.get("lease_ids") or () if i in leases]
        lines += [
            _model_line(r, show_models)
            for r in state.get("residents") or ()
            if index in (r.get("devices") or ())
        ]
        occupied = card.get("occupied")
        if occupied:
            text = "In use by a program outside the broker"
            if occupied.get("gib") is not None:
                text += f": {occupied['gib']:.1f} GiB"
            since = clock_text(occupied.get("since"), now)
            lines.append(text + (f" · since {since}" if since else ""))
        aside = card.get("set_aside_for")
        if aside:
            ticket = requests.get(aside)
            whom = who(ticket.get("tenant"), ticket.get("priority")) if ticket else aside
            lines.append(f"Set aside for {whom}, waiting in the queue")
        reserved = card.get("reserved_by_override")
        if reserved:
            override = overrides.get(reserved) or {}
            text = f"Reserved for {override.get('tenant') or 'nobody'}"
            until = clock_text(override.get("until"), now)
            lines.append(text + (f" until {until}" if until else ""))
        if status == "unknown":
            lines.append("Nothing is granted here while it cannot be read")
        if not lines:
            lines.append("Nothing holds it")
        rows.append(CardRow(title, lines, warn=status in ("occupied", "unknown")))
    return rows


def _time_left(seconds: Any) -> str:
    return format_duration(max(0.0, float(seconds or 0)))


def _plan_holder_lines(now: Mapping[str, Any], at: float | None) -> list[str]:
    left = now.get("until_in_s")
    if left is None:
        lines = ["Has not said how long"]
    elif left < 0:
        lines = [f"Meant to be done {_time_left(-left)} ago"]
    else:
        lines = [f"Until {clock_text(now.get('until'), at)}, {_time_left(left)} left"]
    if now.get("asked_to_leave"):
        to = cards_word(now.get("move_to"))
        lines.append("Asked to leave" + (f"; it can move to {to}" if to else ""))
    return lines


def _booking_line(row: Mapping[str, Any], at: float | None) -> str:
    whom = {"owner": "the person at the machine", None: "nobody"}.get(
        row.get("tenant"), str(row.get("tenant"))
    )
    end = clock_text(row.get("until"), at)
    if row.get("from_in_s"):
        start = f"{clock_text(row.get('from'), at)}, in {_time_left(row['from_in_s'])}"
        return f"Next: {whom} from {start}" + (f", to {end}" if end else "")
    return f"Booked for {whom} now" + (f", to {end}" if end else "")


def plan_rows(plan: Mapping[str, Any]) -> list[CardRow]:
    """Who has each card until when, and who comes next (``GET /api/broker/v1/plan``)."""
    at = plan.get("generated_at")
    rows = []
    for card in plan.get("cards") or ():
        now, outside = card.get("now"), card.get("outside")
        lines: list[str] = []
        if now:
            holder = now.get("holder") or now.get("tenant") or "somebody"
            word = f"{holder}, {class_word(now.get('priority'))}"
            lines += _plan_holder_lines(now, at)
        else:
            status = str(card.get("status"))
            word = "used without a lease" if outside else CARD_STATUS.get(status, status)
        if outside:
            lines.append(f"{outside.get('gib') or 0:.1f} GiB used by a program without a lease")
        lines += [_booking_line(row, at) for row in card.get("bookings") or ()]
        for row in card.get("kept_off") or ():
            end = clock_text(row.get("until"), at)
            names = ", ".join(row.get("tenants") or ())
            lines.append(f"Kept off: {names}" + (f", to {end}" if end else ""))
        if not now and not outside and not card.get("bookings"):
            lines.append("Nobody has booked it")
        rows.append(CardRow(f"Card {card.get('index')}: {word}", lines, warn=bool(outside)))
    return rows


def plan_facts(plan: Mapping[str, Any]) -> list[tuple[str, str, bool]]:
    """``(name, text, is it a warning)``: who waits, system memory and the disks."""
    waiting = queue_rows({"requests": plan.get("waiting"), "generated_at": plan["generated_at"]})
    facts = [("Waiting", "\n".join(waiting) or "Nobody", False)]
    memory = plan.get("host_memory") or {}
    free = memory.get("commit_free_gib")
    words = ["Not known" if free is None else f"{free:.0f} GiB free"]
    words += [
        f"{row.get('tenant') or 'nobody'} uses up to {row['host_memory_gib']:g} GiB"
        for row in memory.get("promised") or ()
    ]
    facts.append(("System memory", "\n".join(words), memory.get("level") in _HOST_EFFECT))
    for name, label in (("system_disk", "Server disk"), ("model_disk", "Model disk")):
        disk = plan.get(name) or {}
        free, low = disk.get("free_gib"), disk.get("level") in ("low", "critical")
        text = "Not known" if free is None else f"{free:.0f} GiB free"
        facts.append((label, text + (", almost full" if low else ""), low))
    return facts


def host_memory_line(memory: Mapping[str, Any] | None) -> tuple[str, bool]:
    """``(text, is it a warning)``."""
    memory = memory or {}
    level = str(memory.get("level") or "unknown")
    text = f"Host memory: {level}"
    free = memory.get("commit_free_gib")
    if free is not None:
        text += f" · {free:.0f} GiB of commit free"
    if level in _HOST_EFFECT:
        text += f" · {_HOST_EFFECT[level]}"
    return text, level in _HOST_EFFECT


def not_ready_line(state: Mapping[str, Any]) -> str:
    if state.get("ready", True):
        return ""
    reason = str(state.get("not_ready_reason") or "unknown")
    return NOT_READY.get(reason, f"Not ready: {reason}")


# ---------------------------------------------------------------------------
# The queue and who has to go
# ---------------------------------------------------------------------------


def blocked_by_text(block: Mapping[str, Any], now: float | None = None) -> str:
    """One entry of ``blocked_by`` in plain words."""
    code = str(block.get("code"))
    text = BLOCKED_BY.get(code, code)
    extra = []
    if cards := cards_word(block.get("devices")):
        extra.append(cards)
    if block.get("tenant"):
        extra.append(who(block.get("tenant"), block.get("priority")))
    if extra:
        text += f" ({', '.join(extra)})"
    if until := clock_text(block.get("until"), now):
        text += f" until {until}"
    return text


def queue_rows(state: Mapping[str, Any]) -> list[str]:
    """The queue, in order."""
    now = state.get("generated_at")
    rows = []
    for ticket in state.get("requests") or ():
        phase = str(ticket.get("phase"))
        phase = {"queued": "waiting", "preparing": "making room"}.get(phase, phase)
        text = (
            f"{ticket.get('position')}. {who(ticket.get('tenant'), ticket.get('priority'))}"
            f" · {phase}"
        )
        age = ticket.get("age_s")
        if now is not None and age is not None:
            text += f" · since {clock_text(now - age, now)} ({format_duration(age)})"
        if ticket.get("reserved"):
            text += " · cards are being set aside for it"
        elif ticket.get("aged"):
            text += " · moved up after a long wait"
        why = "; ".join(blocked_by_text(b, now) for b in ticket.get("blocked_by") or ())
        if why:
            text += f" · why: {why}"
        rows.append(text)
    return rows


def preemption_rows(state: Mapping[str, Any], *, show_models: bool = False) -> list[str]:
    """Who has been told to go, and how long they have."""
    rows = []
    for lease in state.get("leases") or ():
        notice = lease.get("preemption")
        if not notice:
            continue
        text = who(lease.get("tenant"), lease.get("priority"))
        text += _on(notice.get("devices") or lease.get("devices"))
        left = notice.get("deadline_in_s")
        why = _reason(notice.get("reason_code"), notice.get("by_priority"))
        if notice.get("at_deadline") == "forced":
            text += " has to go"
            if left is not None:
                text += f" in {format_duration(left)}"
            text += f": {why}"
        else:
            text += " is asked to hand over"
            if left:
                text += f" ({format_duration(left)} left)"
            text += f": {why}. Nothing is taken if it stays"
        if notice.get("delivered") is False:
            text += " · it has not seen this yet"
        rows.append(_sentence(text))
    for model in state.get("residents") or ():
        left = model.get("evict_deadline_in_s")
        if left is None:
            continue
        name = f" {model['model_id']}" if show_models and model.get("model_id") else ""
        rows.append(
            _sentence(
                f"{who(model.get('tenant'), model.get('priority'))} model{name}"
                f"{_on(model.get('devices'))} is finishing: unloaded in "
                f"{format_duration(left)} at the latest"
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Decisions, counters, rehearsal
# ---------------------------------------------------------------------------


def _moved(line: Mapping[str, Any], *, noun: str = "") -> str:
    """Who had to give way: ``background model on card 0``."""
    parts = []
    for row in line.get("displaced") or ():
        what = str(row.get("what") or noun or "lease")
        tenant = row.get("tenant")
        head = " ".join(x for x in (class_word(row.get("priority")), what) if x)
        of = f" of {tenant}" if tenant else ""
        parts.append(f"{head}{of}{_on(row.get('devices'))}")
    if parts:
        return " and ".join(parts)
    return f"{noun or 'holder'}{_on(line.get('devices'))}"


def _after(seconds: Any) -> str:
    return f" after {format_duration(seconds)}" if seconds and seconds >= 1 else ""


def _decision_words(line: Mapping[str, Any]) -> str:
    kind, rule = str(line.get("kind")), str(line.get("rule"))
    devices = line.get("devices")
    whom = who(line.get("tenant"), line.get("priority"))
    cards = cards_word(devices) or "the cards"
    if kind == "grant":
        if rule == "lease_book":
            return f"{whom} took {cards} without the queue"
        turn = " (its turn)" if rule == "turn" else ""
        waited = line.get("waited_s")
        after = f" after waiting {format_duration(waited)}" if waited and waited >= 1 else ""
        return f"{whom} was given {cards}{after}{turn}"
    if kind == "grant_failed":
        return f"{whom} could not be given {cards}: the lease book refused"
    if kind == "queue":
        if rule == "stand_in":
            return f"{whom} was refused; a place is kept for it until it asks again"
        return f"{whom} joined the queue"
    if kind == "ready":
        return f"{cards} held for {whom} until it asks again"
    if kind == "wait":
        codes = line.get("codes") or [rule]
        return f"{whom} waits: {'; '.join(BLOCKED_BY.get(c, c) for c in codes)}"
    if kind == "refuse":
        return f"{whom} was refused{_on(devices)}: {REFUSALS.get(rule, rule)}"
    if kind == "notice":
        left = line.get("deadline_in_s")
        if line.get("forced"):
            told = "told to leave"
            if left is not None:
                told += f" within {format_duration(left)}"
        else:
            told = "asked to hand over"
        return f"{_moved(line, noun='lease')} {told}: {_reason(rule, line.get('by_priority'))}"
    if kind == "withdraw":
        return f"{_moved(line, noun='lease')} may stay: no longer needed"
    if kind == "drain":
        why = _reason(rule, line.get("by_priority"))
        return f"{_moved(line, noun='model')} asked to finish: {why}"
    if kind == "undrain":
        return f"{_moved(line, noun='model')} may stay: no longer needed"
    if kind == "unload":
        back = "; it comes back later" if line.get("comes_back") else ""
        why = _reason(rule, line.get("by_priority"))
        return f"{_moved(line, noun='model')} unloaded: {why}{back}"
    if kind == "restore":
        word = class_word(line.get("priority"))
        head = f"the {word} model" if word else "the model"
        return f"{head} moved earlier is loaded again{_on(devices)}"
    if kind == "end":
        held = _after(line.get("held_s"))
        ends = {
            "released": f"{whom} gave back {cards}{held}",
            "yielded": f"{whom} gave back {cards} early and queued again",
            "preempted": f"{whom} made way on {cards}{held}",
            "ttl_expired": f"{whom} stopped renewing: its lease on {cards} ended",
            "holder_gone": f"{whom}'s program is gone: its lease on {cards} ended",
            "claim_missed": f"{whom} did not pick up {cards} in time",
            "grant_failed": f"{whom}'s lease on {cards} was undone: the lease book refused",
        }
        text = ends.get(rule, f"{whom}'s lease on {cards} ended: {rule}")
        if rule == "preempted" and line.get("because"):
            text += f": {_reason(line['because'])}"
        return text
    if kind == "expired":
        if rule == "stand_in_unused":
            return "the place kept for a program was not used and is free again"
        return f"{whom} stopped waiting: {REQUEST_ENDS.get(rule, rule)}"
    if kind == "cancelled":
        more = "" if rule == "request_cancelled" else f": {REQUEST_ENDS.get(rule, rule)}"
        return f"{whom}'s request was cancelled{more}"
    if kind == "failed":
        return f"{whom}'s request failed: {REQUEST_ENDS.get(rule, rule)}"
    if kind == "switch":
        switches = {
            "enforce": "the broker started deciding",
            "observe": "the broker went back to only watching",
        }
        return switches.get(rule, f"the broker switched: {rule}")
    return f"{kind} ({rule}): {whom}{_on(devices)}"


def decision_text(line: Mapping[str, Any], now: float | None = None) -> str:
    """One decision as a sentence, with its time when it has one."""
    text = _sentence(_decision_words(line))
    at = clock_text(line.get("at"), now)
    return f"{at} {text}" if at else text


def counters_line(counters: Mapping[str, Any] | None) -> str:
    counters = counters or {}

    def total(value: Any) -> int:
        return sum(value.values()) if isinstance(value, Mapping) else int(value or 0)

    def count(n: int, word: str) -> str:
        return f"{n} {word}{'' if n == 1 else 's'}"

    waits = counters.get("wait_s") or {}
    longest = ", ".join(
        f"{name} {format_duration((waits.get(name) or {}).get('longest') or 0)}"
        for name in CLASS_WORDS.values()
    )
    done = ", ".join(
        (
            count(total(counters.get("grants")), "grant"),
            count(total(counters.get("preemptions")), "preemption"),
            count(total(counters.get("restores")), "restore"),
            count(total(counters.get("refusals")), "refusal"),
        )
    )
    return f"Since the server started: {done} · longest wait: {longest}"


def rehearsal_lines(document: Mapping[str, Any]) -> list[str]:
    """What the next round of a deciding broker would do; nothing was done."""
    would_do = document.get("would_do") or {}
    decisions = document.get("would_decide") or []
    lines = []
    if would_do:
        lines.append(
            "It would: " + ", ".join(f"{ACTIONS.get(k, k)} × {n}" for k, n in would_do.items())
        )
    else:
        lines.append("It would change nothing right now.")
    lines += [decision_text(d) for d in decisions]
    waiting = document.get("waiting") or 0
    protected = document.get("protected_models") or 0
    lines.append(f"Requests waiting: {waiting} · models it would protect: {protected}")
    lines.append(host_memory_line(document.get("host_memory"))[0])
    return lines
