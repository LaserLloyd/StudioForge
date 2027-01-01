# SPDX-License-Identifier: MIT-0
"""The contract's documents, as one caller may see them (docs/BROKER.md sections 7, 10, 13).

A caller below ``admin`` sees of other tenants: tenant, class, resources, times. Never a
``job_id``, a label, a model id or a process name.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from typing import Any

from studioforge.broker.core import Broker
from studioforge.broker.hostmem import disk_level
from studioforge.broker.model import (
    BACKGROUND,
    CLASS_NAMES,
    OWNER,
    REQUESTED,
    Caller,
    Claim,
    Clock,
    Lease,
    Override,
    Preemption,
    Request,
)
from studioforge.broker.policy import PolicyBook, _Unset

#: For a holder that does not listen to the event stream.
RENEW_AT_LEAST_EVERY_S = 20.0
_SCOPES = ("read", "inference", "models", "admin")
#: Fields that change with every second; an ETag that counted them would never match.
_CLOCKED = ("generated_at", "server_time", "age_s", "idle_s", "estimated_wait_s", "free_gib")


#: Fields of a lease that are only for its holder and for admins.
_PRIVATE = frozenset(
    {
        *("model_ids", "reason", "instances", "job_id", "vacate_url", "lease"),
        *("successor_request", "predecessor_lease", "vacate_requested_by"),
    }
)


def _r(value: float | None, digits: int = 1) -> float | None:
    return None if value is None else round(value, digits)


class Views:
    """``kind_of``: the ``vt.1`` kind of a lease; ``listens``: has this actor a stream open?
    ``unmatched``: the labels that no tenant answers to. ``lease_base``: the lease book's record."""

    def __init__(
        self,
        broker: Broker,
        policy: PolicyBook,
        clock: Clock,
        mode: str,
        *,
        kind_of: Callable[[Lease], str] = lambda _lease: "other",
        listens: Callable[[str], bool] = lambda _actor: False,
        unmatched: Callable[[], list[str]] = list,
        lease_table: Callable[[], str] = lambda: "ok",
        lease_base: Callable[[Lease], Mapping[str, Any]] = lambda _lease: {},
    ) -> None:
        self._lease_base = lease_base
        self._lease_table = lease_table
        self._unmatched = unmatched
        self._kind_of = kind_of
        self._listens = listens
        self._broker = broker
        self._policy = policy
        self._clock = clock
        self._mode = mode

    # -- helpers ---------------------------------------------------------------------------

    def use_mode(self, mode: str) -> None:
        self._mode = mode

    def owns(self, caller: Caller, actor: str) -> bool:
        return self._policy.same_owner(caller.actor, actor)

    def _sees(self, caller: Caller, actor: str) -> bool:
        return caller.is_admin or self.owns(caller, actor)

    def tenant_name(self, caller: Caller, tenant: str | None, mine: bool) -> str | None:
        """A tenant that no policy describes has its name from a label or a key: not for others."""
        if tenant is None or mine or caller.is_admin or self._policy.has_row(tenant):
            return tenant
        return "other"

    def _left(self, at: float | None) -> float | None:
        return None if at is None else round(max(0.0, at - self._clock.now()), 1)

    def _wall(self, at: float | None) -> float | None:
        return None if at is None else round(self._clock.to_wall(at), 3)

    def _now(self) -> float:
        return round(self._clock.wall(), 3)

    # -- leases ----------------------------------------------------------------------------

    def kind(self, lease: Lease) -> str:
        """Neighbours stand down for a benchmark; the role says it, not the holder's name."""
        return (
            "benchmark" if self._policy.tenant(lease.tenant).is_benchmark else self._kind_of(lease)
        )

    def _renew_within(self, lease: Lease) -> float | None:
        if not lease.standing:
            return None
        if lease.claimed_at is None:
            return self._left(self._expires_at(lease))
        quarter = None if lease.spec.ttl_s is None else lease.spec.ttl_s / 4
        if not lease.spec.vt2 or self._listens(lease.actor):
            return quarter
        most = min(RENEW_AT_LEAST_EVERY_S, self._policy.limits.notice_delivery_s)
        return most if quarter is None else min(quarter, most)

    def preemption(self, notice: Preemption | None) -> dict[str, Any] | None:
        if notice is None:
            return None
        return {
            "id": notice.id,
            "seq": notice.seq,
            "delivered": notice.delivered_at is not None,
            "reason_code": notice.reason_code,
            "resource": notice.resource,
            "devices": list(notice.devices),
            "by_priority": notice.by_priority,
            "deadline_at": self._wall(notice.deadline_at),
            "deadline_in_s": self._left(notice.deadline_at),
            "at_deadline": "forced" if notice.forced else "asked",
        }

    def _expires_at(self, lease: Lease) -> float | None:
        if not lease.standing:
            return None
        if lease.claimed_at is None:
            return lease.renewed_at + self._policy.limits.claim_s
        return None if lease.spec.ttl_s is None else lease.renewed_at + lease.spec.ttl_s

    def _term_ends(self, lease: Lease) -> float | None:
        limits = self._policy.limits
        term = {REQUESTED: limits.term_class2_s, BACKGROUND: limits.term_class3_s}.get(
            lease.priority
        )
        if term is None or not lease.standing or not lease.spec.vt2:
            return None
        return lease.term_started_at + term - lease.term_used_s

    def lease(
        self, caller: Caller, lease: Lease, base: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """``base``: the ``vt.1`` record of it, which wins on every field it has but ``state``."""
        sees = self._sees(caller, lease.actor)
        expires = self._expires_at(lease)
        missing = [c.name for c in lease.spec.claims if c.name not in lease.placement]
        names = {c.name: c for c in lease.spec.claims}
        out: dict[str, Any] = {
            "id": lease.id,
            "devices": list(lease.devices),
            "holder": lease.spec.holder or lease.tenant,
            "priority": lease.priority,
            "state": "active",
            "idle_ttl_s": lease.spec.ttl_s,
            "expires_at": self._wall(expires),
            "expires_in_s": self._left(expires),
            "holder_family": re.split(r"[-:]", lease.spec.holder or lease.tenant)[0].lower(),
            **(base or {}),
            "kind": self.kind(lease),
            "renew_within_s": _r(self._renew_within(lease)),
            "protocol": "vt.2" if lease.spec.vt2 else "vt.1",
            "tenant": lease.tenant,
            "tenant_matched_by": lease.matched_by,
            "on_behalf_of": lease.spec.on_behalf_of,
            "phase": lease.phase,
            "priority_class_name": CLASS_NAMES[lease.priority],
            "priority_requested": lease.priority_requested,
            "priority_clamped_by": lease.clamped_by,
            "claim_in_s": self._left(expires)
            if lease.standing and lease.claimed_at is None
            else None,
            "host_memory_gib": lease.spec.host_memory_gib,
            "termination_grace_period_seconds": lease.spec.grace_s
            or self._policy.limits.grace_default_s,
            "preempt_mode": lease.preempt_mode,
            "preemption": self.preemption(lease.preemption) if lease.standing else None,
            "no_preempt_until": self._wall(lease.guard_until) if lease.standing else None,
            "no_preempt_in_s": self._left(lease.guard_until) if lease.standing else None,
            "term_ends_in_s": self._left(self._term_ends(lease)),
            "job_id": lease.spec.job_id,
            "usage_mismatch": lease.usage_mismatch,
            "ended_at": self._wall(lease.ended_at),
            "end_reason": lease.end_reason,
            "successor_request": lease.successor_request,
            "predecessor_lease": lease.predecessor_lease,
            "epoch": self._broker.epoch,
            "server_time": self._now(),
            **self.low_disks(),
        }
        notice = lease.preemption
        if lease.standing and notice is not None:
            # An old reader takes "vacating" for "it will be gone soon"; a mere request is not that.
            asked_the_old_way = lease.preempt_mode != "requeue" and bool(lease.spec.vacate_url)
            if notice.forced or asked_the_old_way:
                out["state"] = "vacating"
        placement = dict(out.get("placement") or {})
        placement["claims"] = [
            {
                "name": name,
                "devices": list(devices),
                "optional": names[name].optional if name in names else False,
                "mode": "exclusive",
            }
            for name, devices in lease.placement.items()
        ]
        placement["missing"] = missing
        out["placement"] = placement
        out["filtered"] = False
        return out if sees else self.filtered(caller, out, lease.tenant)

    def filtered(self, caller: Caller, row: Mapping[str, Any], tenant: str) -> dict[str, Any]:
        """Another holder's lease for a ``vt.2`` caller. Fields are left out, never emptied: an
        empty ``model_ids`` would say that nothing may be loaded there."""
        tenant = self.tenant_name(caller, tenant, False) or "other"
        out = {k: v for k, v in row.items() if k not in _PRIVATE}
        if "tenant" in out:
            out["tenant"] = tenant
        out |= {name: tenant for name in ("holder", "holder_identity") if name in out}
        out["holder_family"] = re.split(r"[-:]", tenant)[0]
        out["filtered"] = True
        return out

    # -- tickets ---------------------------------------------------------------------------

    def ticket(self, caller: Caller, request: Request) -> dict[str, Any]:
        sees = self._sees(caller, request.actor)
        mine = self._policy.identify(caller)
        done = not request.waiting
        meta: dict[str, Any] = {
            "phase": request.phase,
            "tenant": self.tenant_name(caller, request.tenant, self.owns(caller, request.actor)),
            "tenant_matched_by": request.matched_by,
            "on_behalf_of": request.spec.on_behalf_of,
            "priority": request.priority,
            "priority_class_name": CLASS_NAMES[request.priority],
            "priority_requested": request.priority_requested,
            "priority_clamped_by": request.clamped_by,
            "created_at": self._wall(request.created_at),
            "age_s": round(max(0.0, self._clock.now() - request.created_at), 1),
            "waited_total_s": round(self._broker.waited_total_s(request.id), 1),
            "dormant": request.dormant,
            "server_time": self._now(),
            "position": None,
            "estimated_wait_s": None,
            "estimate_quality": None,
            "blocked_by": [
                {**b, "tenant": self.tenant_name(caller, b["tenant"], b["tenant"] == mine)}
                if b.get("tenant")
                else b
                for b in request.blocked_by
            ],
            "job_id": request.spec.job_id if sees else None,
            "predecessor_lease": request.predecessor_lease if sees else None,
            "successor_request": request.successor_request if sees else None,
            "mine": self.owns(caller, request.actor),
        }
        if not done:
            queue = self._broker.queue()
            place = [r.id for r in queue].index(request.id)
            aging = self._broker.aging(request.id)
            wait_s, quality = self._broker.estimate(request.id)
            meta |= {
                "position": place + 1,
                "ahead_of_you": {
                    str(c): sum(r.priority == c for r in queue[:place]) for c in (1, 2, 3)
                },
                "aged": aging is not None,
                "reserved": aging == "reserved",
                "estimated_wait_s": _r(wait_s),
                "estimate_quality": quality,
                "expires_in_s": self._left(self._ticket_expires(request)),
            }
        out: dict[str, Any] = {
            "name": f"requests/{request.id}",
            "done": done,
            "metadata": meta,
        }
        if done:
            lease = self._broker.leases.get(request.lease_id or "")
            if request.phase == "granted" and lease is not None:
                out["response"] = {"lease": self.lease(caller, lease)}
            else:
                code = request.error or "request_expired"
                out["error"] = {"code": code, "message": _ENDED.get(code, "The request ended.")}
        return out

    def _ticket_expires(self, request: Request) -> float:
        end = request.queued_at + request.spec.max_wait_s
        if request.has_callback:
            return end
        keep = request.spec.keepalive_s or self._policy.limits.request_keepalive_s
        return min(end, request.last_asked_at + keep)

    # -- overrides -------------------------------------------------------------------------

    def override(self, caller: Caller, override: Override) -> dict[str, Any]:
        wall = self._clock.wall()
        out: dict[str, Any] = {
            "id": override.id,
            "kind": override.kind,
            "origin": override.origin,
            "created_at": round(override.created_wall, 3),
            "from": override.from_wall,
            "until": override.until_wall,
            "until_in_s": None
            if override.until_wall is None
            else round(max(0.0, override.until_wall - wall), 1),
            "mine": override.origin == "key" and self.owns(caller, override.set_by),
            "enforced": self._mode == "enforce",
            "server_time": self._now(),
        }
        paused = override.kind == "pause_tenant"
        if override.kind == "reserve_devices":
            out |= {"devices": list(override.devices), "tenant": override.tenant}
        elif override.devices:
            out["devices"] = list(override.devices)
        if paused or override.kind == "reserve_devices":
            out["preempt"] = override.preempt
            out["waiting_for"] = [
                lease.id
                for lease in self._broker.leases.values()
                if lease.standing
                and (
                    lease.tenant in override.target_tenants
                    if paused
                    else lease.tenant != override.tenant
                )
                and (not override.devices or set(lease.devices) & set(override.devices))
            ]
        if paused:
            out["target"] = {"tenants": list(override.target_tenants)}
        elif override.target:
            out["target"] = dict(override.target)
        if override.priority is not None:
            out["priority"] = override.priority
        if override.host_memory_gib is not None:
            out["host_memory_gib"] = override.host_memory_gib
        if override.client_ref and (caller.is_admin or out["mine"]):
            out["client_ref"] = override.client_ref
        if caller.is_admin:
            out["set_by"] = override.set_by
        return out

    # -- the whole picture -------------------------------------------------------------------

    def _devices(self, caller: Caller) -> list[dict[str, Any]]:
        broker, wall = self._broker, self._clock.wall()
        occupancy = broker.occupancy
        reading = broker.reading
        residents = {d for r in (reading.residents if reading else ()) for d in r.devices}
        reserved = {
            d: o.id
            for o in broker.overrides.values()
            if o.kind == "reserve_devices" and o.active(wall)
            for d in o.devices
        }
        aside = {d: r.id for r in reversed(broker.queue()) for d in r.set_aside}
        rows = []
        for card in reading.cards if reading else ():
            d = card.index
            leases = [x.id for x in broker.leases.values() if x.standing and d in x.devices]
            found = occupancy.occupied.get(d)
            occupied: dict[str, Any] | None = None
            if found is not None:
                occupied = {
                    "by": "outside_broker",
                    "gib": found.gib,
                    "attributed": found.attributed,
                    "since": self._wall(found.since),
                }
                if caller.is_admin:
                    occupied["processes"] = list(found.processes)
            if not occupancy.healthy or d in occupancy.unknown:
                status = "unknown"
            elif leases:
                status = "leased"
            elif occupied:
                status = "occupied"
            elif d in reserved:
                status = "reserved"
            else:
                status = "resident" if d in residents else "free"
            rows.append(
                {
                    "index": d,
                    "class_key": card.class_key,
                    "status": status,
                    "total_gib": card.total_gib,
                    "free_gib": _r(card.free_gib, 2),
                    "lease_ids": leases,
                    "reserved_by_override": reserved.get(d),
                    "set_aside_for": aside.get(d),
                    "occupied": occupied,
                }
            )
        return rows

    def _lease_row(self, caller: Caller, lease: Lease) -> dict[str, Any]:
        full = self.lease(caller, lease)
        names = (
            *("id", "tenant", "on_behalf_of", "priority", "phase", "protocol", "devices"),
            *("host_memory_gib", "expires_in_s", "no_preempt_until", "preempt_mode"),
            *("preemption", "usage_mismatch", "kind", "term_ends_in_s"),
        )
        row = {name: full[name] for name in names}
        mine = self.owns(caller, lease.actor)
        row |= {
            "tenant": self.tenant_name(caller, lease.tenant, mine),
            "mode": "exclusive",
            "acquire_time": self._wall(lease.created_at),
            "mine": mine,
        }
        if self._sees(caller, lease.actor):
            row |= {
                "job_id": lease.spec.job_id,
                "label": lease.spec.label,
                "holder": lease.spec.holder or lease.tenant,
            }
        return row

    def _request_row(self, caller: Caller, request: Request) -> dict[str, Any]:
        meta = self.ticket(caller, request)["metadata"]
        names = (
            *("tenant", "on_behalf_of", "priority", "phase", "position", "age_s", "aged"),
            *("reserved", "estimated_wait_s", "blocked_by", "mine"),
        )
        row = {"id": request.id, **{name: meta[name] for name in names}}
        row["tenant"] = self.tenant_name(caller, request.tenant, bool(meta["mine"]))
        row["claims"] = [_claim_row(c) for c in request.spec.claims]
        if self._sees(caller, request.actor):
            row |= {"job_id": request.spec.job_id, "label": request.spec.label}
        return row

    def _residents(self, caller: Caller) -> list[dict[str, Any]]:
        now = self._clock.now()
        rows = []
        for resident, yields_at, deadline in self._broker.model_times():
            row: dict[str, Any] = {
                "tenant": self.tenant_name(caller, resident.tenant, False),
                "priority": resident.priority,
                "devices": list(resident.devices),
                "busy": resident.busy,
                "pinned": resident.pinned,
                "idle_s": 0.0
                if resident.busy
                else round(max(0.0, now - max(resident.last_used_at, resident.ready_at)), 1),
                "yields_in_s": None if resident.busy else self._left(yields_at),
                "evict_deadline_in_s": self._left(deadline),
            }
            if caller.is_admin:
                row["model_id"] = resident.id
            rows.append(row)
        return rows

    def tenant_rows(self) -> list[dict[str, Any]]:
        rows = []
        for tenant in self._policy.tenants.values():
            after = tenant.evict_after_s
            rows.append(
                {
                    "name": tenant.name,
                    "role": tenant.role,
                    "default_priority": tenant.default_priority,
                    "priority_ceiling": tenant.priority_ceiling,
                    "preemption": "opt_in" if tenant.opt_in_only else "notified",
                    "idle_evict_after": None if isinstance(after, _Unset) else after,
                    "present": self._broker.present(tenant.name),
                }
            )
        return rows

    def _disk(self, total_gib: float | None, free_gib: float | None) -> dict[str, Any]:
        level = disk_level(self._policy.limits, free_gib)
        return {"total_gib": _r(total_gib), "free_gib": _r(free_gib), "level": level}

    def low_disks(self) -> dict[str, Any]:
        """``{"disk_low": [...]}`` for a reply about a lease, or ``{}``: room on every disk.

        Takes no lock: one look at the last measurement.
        """
        reading = self._broker.reading
        rows = [
            {"disk": name, "free_gib": _r(free), "level": level}
            for name, free in (reading.disks() if reading else {}).items()
            if (level := disk_level(self._policy.limits, free)) in ("low", "critical")
        ]
        return {"disk_low": rows} if rows else {}

    def state(self, caller: Caller) -> dict[str, Any]:
        broker = self._broker
        ready, why = broker.ready()
        table = self._lease_table()
        reading, memory = broker.reading, broker.memory
        unleased = []
        for d, found in sorted(broker.occupancy.occupied.items()):
            row: dict[str, Any] = {"device": d, "gib": found.gib, "attributed": found.attributed}
            if caller.is_admin:
                row["processes"] = list(found.processes)
            unleased.append(row)
        return {
            "schema": "studioforge.broker.state/v1",
            "generated_at": round(self._clock.wall(), 3),
            "mode": self._mode,
            "ready": ready,
            "not_ready_reason": why,
            "epoch": broker.epoch,
            "devices": self._devices(caller),
            "host_memory": {
                "commit_limit_gib": _r(reading.commit_limit_gib if reading else None),
                "commit_free_gib": _r(memory.commit_free_gib),
                "available_gib": _r(memory.available_gib),
                "reserve_gib": memory.reserve_gib,
                "level": memory.level,
            },
            "system_disk": self._disk(
                reading.disk_total_gib if reading else None,
                reading.disk_free_gib if reading else None,
            ),
            "model_disk": self._disk(
                reading.model_disk_total_gib if reading else None,
                reading.model_disk_free_gib if reading else None,
            ),
            "leases": [self._lease_row(caller, x) for x in broker.leases.values() if x.standing],
            "requests": [self._request_row(caller, r) for r in broker.queue()],
            "tenants": self.tenant_rows(),
            "residents": self._residents(caller),
            "unleased": unleased,
            "overrides": [self.override(caller, o) for o in broker.overrides.values()],
            "windows": self._policy.window_documents,
            **({"unmatched_labels": self._unmatched()} if caller.is_admin else {}),
            **({"lease_table": table} if table != "ok" else {}),
        }

    # -- the plan ----------------------------------------------------------------------------

    def plan(self, caller: Caller) -> dict[str, Any]:
        """Card by card: who has it until when, and who has booked it next (D116)."""
        state, wall = self.state(caller), self._clock.wall()
        leases = {x.id: x for x in self._broker.leases.values() if x.standing}
        holders = {i: self._plan_holder(caller, lease) for i, lease in leases.items()}
        comes = sorted(
            (
                o
                for o in self._broker.overrides.values()
                if o.kind in ("reserve_devices", "pause_tenant")
                and (o.until_wall is None or o.until_wall > wall)
            ),
            key=lambda o: (o.from_wall or 0.0, o.created_wall, o.id),
        )
        cards = []
        for device in state["devices"]:
            here = [o for o in comes if device["index"] in o.devices or not o.devices]
            held = [holders[i] for i in device["lease_ids"]]
            names = ("index", "class_key", "status", "total_gib", "free_gib")
            cards.append(
                {
                    **{name: device[name] for name in names},
                    "now": held[0] if held else None,
                    "outside": device["occupied"],
                    "bookings": [
                        self._plan_booking(caller, o) for o in here if o.kind == "reserve_devices"
                    ],
                    "kept_off": [
                        {**self._plan_span(o), "tenants": list(o.target_tenants)}
                        for o in here
                        if o.kind == "pause_tenant"
                    ],
                }
            )
        promised = [
            {name: row[name] for name in ("tenant", "host_memory_gib", "from", "until")}
            for row in (
                *holders.values(),
                *(self._plan_booking(caller, o) for o in comes if o.kind == "reserve_devices"),
            )
            if row["host_memory_gib"]
        ]
        return {
            "schema": "studioforge.broker.plan/v1",
            "generated_at": state["generated_at"],
            "mode": self._mode,
            "cards": cards,
            "waiting": state["requests"],
            "host_memory": {**state["host_memory"], "promised": promised},
            "system_disk": state["system_disk"],
            "model_disk": state["model_disk"],
        }

    def _plan_holder(self, caller: Caller, lease: Lease) -> dict[str, Any]:
        base = self._lease_base(lease)
        needs = base.get("needs") or {}
        until = needs.get("expected_end_at")
        if lease.expected_remaining_s is not None:
            until = self._wall(lease.renewed_at + lease.expected_remaining_s)
        sees = self._sees(caller, lease.actor)
        return {
            "lease_id": lease.id,
            "tenant": self.tenant_name(caller, lease.tenant, sees),
            "holder": (lease.spec.holder or lease.tenant) if sees else None,
            "priority": lease.priority,
            "from": self._wall(lease.created_at),
            # What the holder said. Without that nobody knows; the lease goes on by renewal.
            "until": until,
            "until_in_s": None if until is None else round(until - self._clock.wall(), 1),
            "renew_by_in_s": self._left(self._expires_at(lease)),
            "host_memory_gib": needs.get("host_memory_gib") or lease.spec.host_memory_gib,
            "asked_to_leave": base.get("state") == "vacating" or lease.phase == "preempting",
            "move_to": [card["index"] for card in base.get("vacate_move_to") or ()],
        }

    def _plan_span(self, override: Override) -> dict[str, Any]:
        wall = self._clock.wall()
        start = override.from_wall if override.from_wall is not None else override.created_wall
        until = override.until_wall
        return {
            "override_id": override.id,
            "from": start,
            "from_in_s": round(max(0.0, start - wall), 1),
            "until": until,
            "until_in_s": None if until is None else round(until - wall, 1),
        }

    def _plan_booking(self, caller: Caller, override: Override) -> dict[str, Any]:
        return {
            **self._plan_span(override),
            "tenant": self.tenant_name(caller, override.tenant, override.tenant == OWNER),
            "host_memory_gib": override.host_memory_gib,
        }

    # -- who am I ----------------------------------------------------------------------------

    def whoami(
        self, caller: Caller, info: Mapping[str, Any] | None = None, *, version: str = ""
    ) -> dict[str, Any]:
        """``info``: what key management says about the key (``KeyDirectory.key_info``)."""
        details = info or {}
        kind = "key" if caller.key_id else caller.actor
        scopes = list(_SCOPES[: _SCOPES.index(caller.scope) + 1])
        tenant, matched_by = self._policy.match(caller)
        ceiling = self._policy.ceiling(caller, tenant)
        row = self._policy.key(caller.key_id)
        expires = details.get("expires_at")
        rows = []
        for name in self._policy.tenants_of(caller):
            best = self._policy.ceiling(caller, name)
            default = max(self._policy.tenant(name).default_priority, best)
            rows.append({"name": name, "default_priority": default, "priority_ceiling": best})
        return {
            "schema": "studioforge.broker.whoami/v1",
            "authenticated": kind in ("key", "owner"),
            "principal": {
                "kind": kind if kind in ("key", "owner", "local") else "anonymous",
                "key_id": caller.key_id,
                "key_name": details.get("name"),
                "expires_in_s": None
                if expires is None
                else round(max(0.0, float(expires) - self._clock.wall()), 1),
                "replaced_by_rotation": bool(details.get("replaced_by")),
            },
            "scope": caller.scope,
            "scopes": scopes,
            "tenant": tenant,
            "tenant_matched_by": matched_by,
            "server_time": self._now(),
            "tenants": rows,
            "default_priority": max(self._policy.tenant(tenant).default_priority, ceiling),
            "priority_ceiling": ceiling,
            "model_rules": bool(row and row.model_rules),
            "may": {
                "read_state": True,
                "take_leases": caller.scope != "read",
                "change_policy": caller.is_admin,
                "pause_own_tenants": self._policy.may_pause(caller, tenant),
            },
            "server": {"version": version, "protocols": ["vt.1", "vt.2"], "mode": self._mode},
        }


_ENDED = {
    "request_expired": "No card became free in time, or nobody asked for it any more.",
    "request_cancelled": "The request was cancelled.",
    "broker_disabled": "The broker was switched off while the request waited. Ask again.",
    "load_failed": "The same exact load failed twice in a row; it is not tried again.",
    "exact_load_unavailable": "This machine cannot do the exact load as asked.",
    "unsatisfiable": "This machine can no longer meet the request.",
    "key_revoked": "The key that made the request was revoked.",
}


def _claim_row(claim: Claim) -> dict[str, Any]:
    out: dict[str, Any] = {"name": claim.name, "mode": "exclusive", "optional": claim.optional}
    if claim.devices is not None:
        out["devices"] = list(claim.devices)
    else:
        out["count"] = claim.count
    if claim.class_keys:
        out["class_keys"] = list(claim.class_keys)
    if claim.class_key:
        out["class_key"] = claim.class_key
    if claim.min_free_gib:
        out["min_free_gib"] = claim.min_free_gib
    return out


def etag(document: Any) -> str:
    """A tag that changes when the picture does, not with every second."""

    def still(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                k: still(v)
                for k, v in value.items()
                if k not in _CLOCKED and not k.endswith("_in_s")
            }
        return [still(v) for v in value] if isinstance(value, list) else value

    text = json.dumps(still(document), sort_keys=True, default=str)
    return f'"{hashlib.sha256(text.encode()).hexdigest()[:24]}"'
