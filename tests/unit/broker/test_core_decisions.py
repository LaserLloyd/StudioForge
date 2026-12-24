# SPDX-License-Identifier: MIT-0
"""What the broker puts on record (docs/BROKER.md section 17, rule 9, and section 13)."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from typing import Any

from studioforge.broker.counters import Counters
from studioforge.broker.model import (
    Caller,
    Claim,
    Decision,
    DrainResident,
    Effect,
    EndLease,
    GrantLease,
    Lease,
    RestoreResident,
    Spec,
    UndrainResident,
    UnloadResident,
)
from studioforge.broker.policy import SCHEMA, PolicyBook
from tests.unit.broker.test_core_rig import OWNER, TENANTS, Rig, as_tenant


class Recorder(Rig):
    """A rig that keeps the decisions beside the effects."""

    def __init__(self, *args: Any, **more: Any) -> None:
        self.decisions: list[Decision] = []
        super().__init__(*args, **more)

    def drain(self) -> list[Effect]:
        before = len(self.decided)
        fresh = super().drain()
        self.decisions += self.decided[before:]
        return fresh

    def of(self, kind: str) -> list[Decision]:
        return [d for d in self.decisions if d.kind == kind]


def model_row(tenant: str, priority: int, *devices: int) -> dict[str, Any]:
    return {"what": "model", "tenant": tenant, "priority": priority, "devices": list(devices)}


# -- one round of everything -----------------------------------------------------------------


def everything() -> tuple[Recorder, dict[str, Any]]:
    """A lease cut, a busy model drained, an idle one unloaded, grants, a release, a restore."""
    rig = Recorder(3)
    victim = rig.hold("translator", 0, notice=True)
    rig.load("busy", 1, tenant="translator", busy=True)
    rig.load("idle", 2, tenant="voice-server")
    asks = {
        "for_lease": rig.wait("chat-app", 0),
        "for_busy": rig.wait("chat-app", 1),
        "for_idle": rig.ask("video-pipeline", 2, priority=1),
    }
    rig.run(60)
    for name in ("for_lease", "for_busy", "for_idle"):
        rig.release(rig.lease_of(asks[name]))
        rig.step()
    rig.run(300)
    return rig, {"victim": victim, **asks}


def test_every_grant_has_its_decision_with_the_request_it_was_for():
    rig, _ = everything()
    granted = rig.done(GrantLease)
    decisions = rig.of("grant")
    assert len(granted) == len(decisions) == 5
    for effect, decision in zip(granted, decisions, strict=True):
        lease = rig.broker.leases[effect.lease_id]
        assert decision.rule in ("free", "in_order", "turn")
        assert (decision.lease_id, decision.request_id) == (lease.id, lease.request_id)
        assert (decision.tenant, decision.priority) == (effect.tenant, effect.priority)
        assert decision.devices == effect.devices


def test_every_end_has_its_decision_and_a_cut_names_who_it_was_for():
    rig, made = everything()
    ends = rig.done(EndLease)
    decisions = rig.of("end")
    assert len(ends) == len(decisions) == 4
    for effect, decision in zip(ends, decisions, strict=True):
        lease = rig.broker.leases[effect.lease_id]
        assert (decision.lease_id, decision.rule) == (effect.lease_id, effect.reason)
        assert (decision.tenant, decision.priority) == (lease.tenant, lease.priority)
        assert decision.devices == effect.devices
    (cut,) = [d for d in decisions if d.rule == "preempted"]
    assert cut.lease_id == made["victim"].id and (cut.tenant, cut.priority) == ("translator", 3)
    assert cut.detail["because"] == "higher_priority" and cut.detail["forced"] is True
    assert cut.detail["for_request"] == made["for_lease"].id
    (notice,) = rig.of("notice")
    assert (notice.rule, notice.request_id) == ("higher_priority", made["for_lease"].id)
    (row,) = notice.displaced
    assert (row["lease_id"], row["tenant"], row["priority"]) == (cut.lease_id, "translator", 3)


def test_every_drain_and_unload_names_whose_model_it_was_and_who_it_made_room_for():
    rig, made = everything()
    (drain,) = rig.of("drain")
    assert [e.resident_id for e in rig.done(DrainResident)] == ["busy"]
    assert (drain.rule, drain.request_id) == ("higher_priority", made["for_busy"].id)
    assert drain.displaced == (model_row("translator", 3, 1),)
    assert (drain.tenant, drain.priority) == ("chat-app", 1)

    effects = rig.done(UnloadResident)
    decisions = rig.of("unload")
    assert [e.resident_id for e in effects] == ["idle", "busy"]
    assert len(decisions) == 2
    whose = [model_row("voice-server", 3, 2), model_row("translator", 3, 1)]
    who = [made["for_idle"].id, made["for_busy"].id]
    for effect, decision, row, request in zip(effects, decisions, whose, who, strict=True):
        assert (decision.rule, decision.devices) == (effect.reason, effect.devices)
        assert decision.detail["forced"] is effect.forced
        assert decision.displaced == (row,)
        assert decision.request_id == request


def test_every_restore_has_its_decision():
    rig, _ = everything()
    (effect,) = rig.done(RestoreResident)
    (decision,) = rig.of("restore")
    assert effect.resident_id == "busy"
    assert (decision.rule, decision.devices, decision.priority) == ("card_free", (1,), 3)


def test_a_restore_is_recorded_with_the_tenant_whose_model_comes_back():
    rig, _ = everything()
    (decision,) = rig.of("restore")
    named = decision.tenant or next((row["tenant"] for row in decision.displaced), None)
    assert named == "translator", decision


def test_an_unload_that_nobody_asked_for_names_the_rule_and_whose_model_it_was():
    rig = Recorder(2)
    rig.load("chat", 0, tenant="chat-app", priority=1)
    rig.run(1800)
    (timer,) = rig.of("unload")
    assert (timer.rule, timer.request_id) == ("timer", None)
    assert timer.displaced == (model_row("chat-app", 1, 0),)

    rig.load("other", 1, tenant="translator")
    rig.run(20)
    rig.load("another", 0, tenant="translator")
    rig.run(70)
    rig.commit_free = 12.0
    rig.step()
    short = rig.of("unload")[-1]
    assert (short.rule, short.request_id) == ("host_memory", None)
    assert short.displaced[0]["tenant"] == "translator"


def test_a_notice_and_a_drain_that_are_taken_back_are_on_record():
    rig = Recorder(2)
    lease = rig.hold("translator", 0, notice=True)
    rig.load("m", 1, tenant="translator", busy=True)
    tickets = [rig.wait("chat-app", 0), rig.wait("chat-app", 1)]
    for ticket in tickets:
        rig.broker.cancel(as_tenant("chat-app"), ticket.id)
    rig.step()
    assert [e.resident_id for e in rig.done(UndrainResident)] == ["m"]
    (withdrawn,) = rig.of("withdraw")
    assert withdrawn.displaced[0]["lease_id"] == lease.id
    (undrained,) = rig.of("undrain")
    assert undrained.displaced == (model_row("translator", 3, 1),)
    assert [d.request_id for d in rig.of("cancelled")] == [t.id for t in tickets]


# -- waiting is not news every tick ----------------------------------------------------------


def test_waiting_is_recorded_once_for_each_change_of_reasons():
    rig = Recorder(1)
    rig.hold("chat-app")
    ticket = rig.wait("translator", 0)

    def why() -> list[str]:
        return [d.rule for d in rig.of("wait") if d.request_id == ticket.id]

    rig.run(200)
    assert why() == ["held"]
    rig.broker.add_override(OWNER, "reserve_devices", devices=[0], tenant="owner", for_s=100)
    rig.drain()
    rig.run(80)
    assert why() == ["held", "reserved"]
    rig.run(100)
    assert why() == ["held", "reserved", "held"]


# -- nothing private -------------------------------------------------------------------------

LABELLED = {
    "name": "secretive",
    "default_priority": 1,
    "priority_ceiling": 1,
    "labels": ["zz-label*"],
}
URL = "http://127.0.0.1/zz-url"


def secret_names() -> Recorder:
    """A run in which every free text that a program may send starts with ``zz``."""
    book = {"schema": SCHEMA, "tenants": [*TENANTS, LABELLED], "settings": {"notice_delivery_s": 0}}
    rig = Recorder(4, policy=PolicyBook(book))
    zed = Caller("key:zz-key", "inference", "zz-label-one", "zz-job")

    def spec(card: int, n: str, **more: Any) -> Spec:
        return Spec(
            claims=(Claim(devices=(card,)),),
            holder=f"zz-holder-{n}",
            job_id=f"zz-job-{n}",
            label=f"zz-own-label-{n}",
            model_ids=(f"zz-model-{n}",),
            **more,
        )

    def submit(who: Caller, what: Spec, *, queue: bool = True) -> Any:
        try:
            return rig.broker.submit(who, what, queue=queue)
        finally:
            rig.drain()

    holder = as_tenant("translator")
    first = submit(holder, spec(0, "a", vt2=False, vacate_url=URL), queue=False)
    assert isinstance(first, Lease)
    rig.load("zz-model-b", 1, tenant="translator", busy=True)
    rig.load("zz-model-c", 2, tenant="translator", busy=True)
    cut = submit(zed, spec(0, "d"))
    drained = submit(zed, spec(1, "e"))
    rig.refused(submit, holder, spec(0, "f", vt2=False), queue=False)
    rig.broker.stand_in(zed, spec(2, "g", vt2=False), keep_s=240)
    rig.drain()
    late = submit(holder, spec(3, "h", priority=3))
    assert isinstance(late, Lease)
    waiting = submit(as_tenant("bench"), spec(3, "i", max_wait_s=100))
    dropped = submit(as_tenant("voice-server"), spec(3, "j"))
    rig.broker.cancel(Caller("key:voice-server"), dropped.id)
    rig.run(200)
    assert (cut.phase, drained.phase, waiting.phase) == ("granted", "granted", "expired")
    rig.broker.release(zed, drained.lease_id)
    rig.run(300)
    submit(holder, spec(0, "k", priority=3))
    rig.broker.step_down()
    rig.broker.step_up()
    rig.drain()
    return rig


def test_no_decision_holds_a_model_id_a_holder_a_label_or_a_job_id():
    rig = secret_names()
    kinds = {d.kind for d in rig.decisions}
    wanted = {"grant", "queue", "wait", "notice", "drain", "unload", "restore", "end", "refuse"}
    assert wanted | {"ready", "expired", "cancelled", "failed", "switch"} <= kinds, kinds
    for decision in rig.decisions:
        assert "zz" not in json.dumps(asdict(decision)), decision
    assert "zz" not in json.dumps(counted(rig.decisions))


# -- counting --------------------------------------------------------------------------------


def counted(decisions: list[Decision]) -> dict[str, Any]:
    counters = Counters()
    counters.note(decisions)
    return counters.document()


def test_the_counters_add_up_to_what_was_done():
    rig, _ = everything()
    counts = counted(rig.decisions)
    assert counts["grants"] == len(rig.done(GrantLease))
    assert counts["drains"] == len(rig.done(DrainResident))
    assert counts["unloads"] == len(rig.done(UnloadResident))
    assert counts["restores"] == len(rig.done(RestoreResident))
    assert counts["queued"] == len(rig.of("queue"))
    assert counts["notices"] == len(rig.of("notice")) == 1
    assert counts["preemptions"] == {"higher_priority": 1}
    for name, priority in (("interactive", 1), ("requested", 2), ("background", 3)):
        waited = [d.detail["waited_s"] for d in rig.of("grant") if d.priority == priority]
        slots = {k: v for k, v in counts["wait_s"][name].items() if k != "longest"}
        assert sum(slots.values()) == len(waited), name
        assert counts["wait_s"][name]["longest"] == max(waited, default=0.0)


def test_the_counters_add_up_refusals_endings_and_waiting_times():
    rig = secret_names()
    counts = counted(rig.decisions)
    by_rule = Counter(d.rule for d in rig.of("refuse"))
    assert counts["refusals"] == dict(by_rule) and by_rule
    assert counts["expired"] == len(rig.of("expired")) == 2, "a ticket and a place"
    cuts = sum(d.rule == "preempted" for d in rig.of("end"))
    assert sum(counts["preemptions"].values()) == cuts > 0

    def grant(waited: float) -> Decision:
        return Decision("grant", "free", priority=1, detail={"waited_s": waited})

    counters = Counters()
    counters.note([grant(0.0), grant(1.0), grant(1.1), grant(7200.0), grant(8000.0)])
    counters.note([grant(2.0)])
    assert counters.document()["wait_s"]["interactive"] == {
        "le_1s": 2,
        "le_10s": 2,
        "le_7200s": 1,
        "longer": 1,
        "longest": 8000.0,
    }


def test_decisions_are_handed_out_once():
    rig = Recorder(1)
    rig.hold("chat-app")
    assert rig.decisions and rig.broker.take_decisions() == []
