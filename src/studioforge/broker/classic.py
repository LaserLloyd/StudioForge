# SPDX-License-Identifier: MIT-0
"""What the broker has to say about callers that know nothing of it (docs/BROKER.md section 18).

Decisions only: every function takes the :class:`Broker` it is about, does no I/O and knows no HTTP.
While the broker observes, the same functions run on a :meth:`Broker.twin`; so what the log says
would have happened is what happens once it enforces.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from studioforge.broker import hostmem, wire
from studioforge.broker.core import Broker
from studioforge.broker.errors import CONFLICT_CASES
from studioforge.broker.model import Caller, Claim, Decision, Limits, Request, Spec

#: A stand-in outlives the ``Retry-After`` its caller was given by this much, within these bounds.
KEEP_MORE_S = 30.0
KEEP_S = (60.0, 240.0)
#: How soon to ask again while host memory is being freed.
MEMORY_RETRY_S = 10.0
#: Refusals of today's code that more room can change.
ROOM_HELPS = frozenset({409, 503, 507})


@dataclass(frozen=True)
class Asked:
    """One ``vt.1`` acquire in the broker's words."""

    caller: Caller
    spec: Spec


@dataclass(frozen=True)
class Judgement:
    """``case``: refuse with it. Otherwise today's code decides, on any card but ``avoid``."""

    case: str | None = None
    retry_after_s: float = 0.0
    devices: tuple[int, ...] = ()
    avoid: tuple[int, ...] = ()
    #: The class of its tenant, for a call that states none (``settings.vt1_defaults``).
    priority: int | None = None
    #: Host memory is being freed for it; the deadline in seconds from now, if there is one.
    making_room: bool = False
    deadline_in_s: float | None = None


GO = Judgement()


def read(body: Mapping[str, Any], caller: Caller, holder: str) -> Asked:
    """``holder``: what the lease book will call it. Raises ``BrokerRefusal`` for a body that
    the broker cannot read; then it has no opinion."""
    spec = wire.read_acquire(body, None, Limits(), local=False).spec
    return Asked(caller, replace(spec, holder=holder))


def judge(broker: Broker, asked: Asked) -> Judgement:
    """Before today's code looks: is something in the way that the lease book cannot see?"""
    default = _default_class(broker, asked)
    if default is not None:
        asked = replace(asked, spec=replace(asked.spec, priority=default))
    claim = asked.spec.claims[0]
    bars = broker.vt1_bars(asked.caller, asked.spec)
    cards = {c.index for c in broker.reading.cards} if broker.reading is not None else set()
    wanted = set(claim.devices) if claim.devices is not None else cards - set(claim.avoid)
    barred = {d: case for d, (case, _) in bars.items() if d in wanted}
    if not broker.policy.limits.vt1_reacquire_hold:
        # Among old callers a card that was given back is anybody's, as ever. Tickets do wait.
        barred = {d: case for d, case in barred.items() if case != "reacquire_hold"}
    # A card that is leased is refused by the lease book, in its own words and with the lease.
    leased = {d for x in broker.leases.values() if x.standing for d in x.devices}
    if claim.devices is not None:
        ours = not wanted & leased  # one barred card refuses them all
    else:
        open_ = wanted - leased
        ours = len(open_) >= claim.count > len(open_ - set(barred))
    if barred and ours:
        first = min(barred)
        case, until = bars[first]
        left = None if until is None else until - broker.now()
        wait = min(max(1.0, left), 300.0) if left is not None else CONFLICT_CASES.get(case) or 30
        broker.note_refusal(case, asked.caller, asked.spec, barred)
        return Judgement(case, float(wait), tuple(sorted(barred)))
    if (room := _memory_first(broker, asked)) is not None:
        return room
    return Judgement(avoid=tuple(sorted(barred)), priority=default)


def _default_class(broker: Broker, asked: Asked) -> int | None:
    policy = broker.policy
    if not policy.limits.vt1_defaults or asked.spec.priority is not None:
        return None
    tenant, matched_by = policy.match(asked.caller, asked.spec.holder)
    if matched_by == "default":
        return None
    return policy.effective(asked.caller, tenant, None, present=broker.present).priority


def _memory_first(broker: Broker, asked: Asked) -> Judgement | None:
    """Its tenant is known to need host memory that is not there, and somebody can give it."""
    policy = broker.policy
    tenant = policy.tenant(policy.identify(asked.caller, asked.spec.holder))
    need = tenant.host_memory_gib
    if need is None or broker.reading is None:
        return None
    priority = max(asked.spec.priority or tenant.default_priority, tenant.priority_ceiling)
    if hostmem.admits(policy.limits, broker.memory, priority, need):
        return None
    request = broker.stand_in(asked.caller, asked.spec, keep_s=KEEP_S[0])
    if request is None or not any(b.get("code") == "host_memory" for b in request.blocked_by):
        # Nobody can be moved: it may try its luck, as ever.
        return None
    return Judgement(
        "host_memory", MEMORY_RETRY_S, making_room=True, deadline_in_s=broker.room_in_s(request)
    )


def refused(
    broker: Broker, asked: Asked, status: int, retry_after_s: float | None
) -> Request | None:
    """After today's code said no: make room for the next try, if its class allows it."""
    if status not in ROOM_HELPS:
        return None
    keep = min(max((retry_after_s or 0.0) + KEEP_MORE_S, KEEP_S[0]), KEEP_S[1])
    return broker.stand_in(asked.caller, asked.spec, keep_s=keep)


def room_for_model(
    broker: Broker,
    caller: Caller,
    model_id: str,
    priority: int | None,
    need_gib: float,
    *,
    devices: tuple[int, ...] | None = None,
    memory_gib: float | None = None,
    keep_s: float = KEEP_S[0],
) -> Request | None:
    """A model could not be loaded. ``need_gib``: what it takes on the cards, all together;
    ``memory_gib``: of host memory, when that was what it lacked."""
    if broker.reading is None:
        return None
    who = broker.policy.identify_call(caller, model_id, priority)
    if devices:
        claim = Claim(devices=devices)
    else:
        sizes = sorted((c.total_gib for c in broker.reading.cards), reverse=True)
        fits = next((n for n in range(1, len(sizes) + 1) if sizes[n - 1] * n >= need_gib), None)
        if fits is None:
            return None  # this machine cannot hold it at all
        # Not to the last byte: the planner knows better what it can squeeze in.
        claim = Claim(count=fits, min_free_gib=math.floor(need_gib / fits))
    spec = Spec(
        claims=(claim,),
        priority=who.effective.priority,
        host_memory_gib=memory_gib,
        vt2=False,
        model_ids=(model_id,),
    )
    return broker.stand_in(caller, spec, keep_s=keep_s, key=load_key(model_id))


def room_done(broker: Broker, caller: Caller, model_id: str) -> None:
    broker.end_stand_ins(caller, load_key(model_id))


def load_key(model_id: str) -> str:
    return f"load:{model_id}"


def verdict_of(judgement: Judgement, today: str, made_room: bool) -> str:
    """One word for the log of a broker that only watches."""
    if today == "granted":
        return "same" if judgement.case is None else "would_refuse"
    return "would_make_room" if made_room else "same_refusal"


def as_decision(kind: str, rule: str, broker: Broker, asked: Asked, **detail: Any) -> Decision:
    tenant = broker.policy.identify(asked.caller, asked.spec.holder)
    return Decision(kind, rule, tenant, asked.spec.priority, detail=detail)
