# SPDX-License-Identifier: MIT-0
"""Status and wording of the broker's refusals (``docs/contracts/broker/errors.json``)."""

from __future__ import annotations

from typing import Any

from studioforge.broker.model import BrokerRefusal

#: ``code -> (HTTP status, seconds after which asking again can help)``; ``None``: it cannot, or
#: only after something was changed. A test compares it with the catalogue.
STATUS: dict[str, tuple[int, float | None]] = {
    "preempted": (503, 5),
    "preempting": (503, 5),
    "priority_hold": (503, 15),
    "model_busy": (503, 15),
    "gpu_leased": (507, 300),
    "broker_not_ready": (503, 5),
    "queue_unavailable": (503, 30),
    "server_starting": (503, 2),
    "leases_unreadable": (503, 30),
    "queue_limit": (429, 30),
    "stream_limit": (429, 30),
    "lease_conflict": (409, 300),
    "lease_vacating": (409, 15),
    "would_hold_and_wait": (409, None),
    "idempotency_in_progress": (409, 2),
    "idempotency_ended": (409, None),
    "broker_disabled": (409, None),
    "exact_load_unavailable": (409, None),
    "load_failed": (409, None),
    "not_preemptible": (409, None),
    "override_conflict": (409, None),
    "idempotency_mismatch": (422, None),
    "unsatisfiable": (422, None),
    "missing_api_key": (401, None),
    "invalid_api_key": (401, None),
    "permission_denied": (403, None),
    "not_your_lease": (403, None),
    "priority_not_allowed": (403, None),
    "owner_session_required": (403, None),
    "not_your_override": (403, None),
    "insecure_transport": (403, None),
    "request_not_found": (404, None),
    "lease_not_found": (404, None),
    "override_not_found": (404, None),
    "key_not_found": (404, None),
    "tenant_not_found": (404, None),
    "no_preempt_too_long": (400, None),
    "credential_in_query": (400, None),
    "callback_refused": (400, None),
    "invalid_policy": (400, None),
    "invalid_request_error": (400, None),
}
#: What ``error.studioforge.code`` can say inside a ``lease_conflict``, with the same seconds.
CONFLICT_CASES: dict[str, float | None] = {
    "lease_conflict": 300,
    "lease_outranked": 300,
    "resident_pinned": None,
    "resident_outranks": 300,
    "occupied": 60,
    "reserved": 300,
    "queued_ahead": 30,
    "set_aside": 30,
    "reacquire_hold": 30,
    "tenant_paused": 300,
}
#: Details that also stand at the top of a problem document.
_TOP = (
    "successor_request",
    "phase",
    "blocked_by",
    "lease_id",
    "request_id",
    "override_id",
    "preemption",
)


def status_of(refusal: BrokerRefusal) -> int:
    return STATUS.get(refusal.code, (500, None))[0]


def retry_after(refusal: BrokerRefusal) -> int | None:
    """Seconds for ``Retry-After``; every refusal that waiting can change has one."""
    default = STATUS.get(refusal.code, (500, None))[1]
    case = refusal.details.get("studioforge_code")
    if refusal.code == "lease_conflict" and case in CONFLICT_CASES:
        default = CONFLICT_CASES[case]
    wait = refusal.retry_after_s if refusal.retry_after_s is not None else default
    return None if wait is None else max(1, round(wait))


def envelope(refusal: BrokerRefusal) -> dict[str, Any]:
    """The ``vt.1`` error object."""
    details = {k: v for k, v in refusal.details.items() if v is not None}
    code = details.pop("studioforge_code", None)
    if code:
        details["code"] = code
    wait = retry_after(refusal)
    if wait is not None:
        details["retry_after_s"] = wait
    return {
        "error": {
            "message": refusal.message,
            "type": "broker_error",
            "code": refusal.code,
            "param": refusal.param,
            "studioforge": details,
        }
    }


def problem(refusal: BrokerRefusal) -> dict[str, Any]:
    """The RFC 9457 document, with the ``vt.1`` object along."""
    legacy = envelope(refusal)
    out: dict[str, Any] = {
        "type": f"urn:studioforge:error:{refusal.code}",
        "title": refusal.code.replace("_", " ").capitalize(),
        "status": status_of(refusal),
        "detail": refusal.message,
        "code": refusal.code,
    }
    if refusal.param is not None:
        out["param"] = refusal.param
    wait = retry_after(refusal)
    if wait is not None:
        out["retry_after_s"] = wait
    out.update({k: refusal.details[k] for k in _TOP if refusal.details.get(k) is not None})
    out["studioforge"] = legacy["error"]["studioforge"]
    out["error"] = legacy["error"]
    return out
