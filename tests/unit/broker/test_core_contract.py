# SPDX-License-Identifier: MIT-0
"""What the core says fits the contract's schemas: events, audit lines, ``blocked_by``."""

from __future__ import annotations

from typing import Any

import pytest
from jsonschema import Draft202012Validator

from studioforge.broker.model import AuditNote, EventNote
from tests.unit.broker.test_contract_files import BASE, REGISTRY
from tests.unit.broker.test_core_rig import ADMIN, OWNER, Rig, as_tenant

PREFIX = "com.laserlloyd.studioforge."


def errors(ref: str, document: Any) -> list[str]:
    schema = {"$ref": f"{BASE}schemas/{ref}"}
    found = Draft202012Validator(schema, registry=REGISTRY).iter_errors(document)
    return [f"{list(e.absolute_path)}: {e.message}" for e in found]


def check_event(note: EventNote) -> None:
    document = {
        "specversion": "1.0",
        "id": "1",
        "source": "/studioforge/broker",
        "type": PREFIX + note.type,
        "time": "2026-12-14T12:00:00Z",
        "datacontenttype": "application/json",
        "data": note.data,
    }
    if note.subject:
        document["subject"] = note.subject
    assert errors("event.schema.json", document) == [], note


def check_audit(note: AuditNote) -> None:
    document = {"at": 1.0, "actor": note.actor, "action": note.action, "target": note.target}
    document |= {"old": note.old, "new": note.new, "tenant": note.tenant}
    assert errors("audit-entry.schema.json", document) == [], note


@pytest.mark.parametrize(
    ("target", "subject"),
    [
        ("tenants/bench", "tenants/bench"),
        ("overrides/ov_1", "overrides/ov_1"),
        ("keys/k1", ""),
        ("policy", ""),
    ],
)
def test_a_policy_event_names_only_what_the_contract_allows(target, subject):
    """``policy.changed`` goes to everybody, so a key's id stays in the audit log."""
    rig = Rig()
    rig.broker.policy_changed(ADMIN, target, None, None)
    rig.drain()
    (event,) = rig.told("policy.changed")
    assert event.subject == subject
    check_event(event)
    assert rig.audit[-1].target == target


def test_a_changed_key_policy_has_an_action_of_its_own():
    rig = Rig()
    rig.broker.policy_changed(ADMIN, "keys/k1", {"keys/k1": None}, {"keys/k1": {}})
    rig.broker.policy_changed(ADMIN, "tenants/bench", None, {"priority_ceiling": 3})
    rig.drain()
    assert [(a.action, a.tenant) for a in rig.audit] == [
        ("broker.key_policy_changed", None),
        ("broker.policy_changed", "bench"),
    ]
    for note in rig.audit:
        check_audit(note)


def test_no_audit_line_ever_names_a_model():
    rig = Rig(1)
    rig.load("example/secret-model", 0, tenant="translator")
    rig.run(65)
    rig.wait("chat-app")
    (note,) = rig.audit
    assert (note.action, note.target, note.tenant) == (
        "broker.forced_unload",
        "devices/0",
        "translator",
    )
    assert "secret" not in repr(note)
    check_audit(note)


def test_every_event_and_audit_line_of_a_busy_day_fits_the_schemas():
    rig = Rig()
    victim = rig.hold("translator", 0, notice=True, grace_s=10)
    rig.load("busy", 1, busy=True)
    rig.load("idle", 2)
    ticket = rig.wait("chat-app", 0, job_id="a")
    rig.wait("chat-app", 1, job_id="b")
    rig.run(60)
    rig.release(rig.lease_of(ticket))
    rig.broker.cancel(ADMIN, rig.successor(victim).id)
    mark = rig.broker.add_override(OWNER, "reserve_devices", devices=(3,), preempt=True)
    rig.broker.clear_override(OWNER, mark.id)
    silent = rig.hold("bench", 3, ttl_s=30)
    rig.silent.add(silent.id)
    rig.commit_free = 20.0
    rig.run(60)
    rig.commit_free = 200.0
    rig.step()
    by_hand = rig.hold("translator", 3, notice=True)
    rig.broker.preempt_by_hand(ADMIN, by_hand.id)
    rig.run(60)
    kinds = {e.type for e in rig.events}
    assert kinds >= {
        "request.queued",
        "request.updated",
        "request.ended",
        "lease.granted",
        "lease.preempt_notice",
        "lease.preempted",
        "lease.released",
        "lease.expired",
        "resident.evict_notice",
        "resident.evicted",
        "host_memory.low",
        "policy.changed",
    }
    for event in rig.events:
        check_event(event)
    for note in rig.audit:
        check_audit(note)


def test_blocked_by_is_in_the_words_of_the_contract():
    rig = Rig(3)
    rig.hold("bench", 0)
    guarded = rig.hold("video-pipeline", 1, notice=True)
    rig.renew(guarded, no_preempt_for_s=600)
    rig.broker.add_override(OWNER, "reserve_devices", devices=(2,), until_wall=rig.wall0 + 900)
    ticket = rig.wait("chat-app", cards=3, job_id="x")
    assert rig.codes(ticket) == {"held", "guarded", "reserved"}
    for block in ticket.blocked_by:
        assert errors("common.schema.json#/$defs/blocked_by", block) == []


def test_a_cancelled_ticket_is_in_the_audit_log_with_who_did_it():
    rig = Rig(1)
    rig.hold("chat-app")
    ticket = rig.wait("translator")
    rig.broker.cancel(as_tenant("translator"), ticket.id)
    rig.drain()
    assert rig.audit == [
        AuditNote(
            "key:translator",
            "broker.request_cancelled",
            f"requests/{ticket.id}",
            tenant="translator",
        )
    ]
