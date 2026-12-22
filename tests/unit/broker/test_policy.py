# SPDX-License-Identifier: MIT-0
"""Who counts as which tenant, and which class that gives."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from studioforge.broker.keyhook import KeyPolicyHook
from studioforge.broker.model import Caller, Limits
from studioforge.broker.policy import CHAT_IDLE_EVICT_S, PolicyBook, PolicyError

EXAMPLES = Path(__file__).resolve().parents[3] / "docs" / "contracts" / "broker" / "examples"


def example(name: str) -> PolicyBook:
    return PolicyBook(json.loads((EXAMPLES / f"policy.{name}.json").read_text(encoding="utf-8")))


def book(**parts: Any) -> PolicyBook:
    return PolicyBook({"schema": "studioforge.broker.policy/v1", "tenants": [], **parts})


@pytest.fixture
def shared() -> PolicyBook:
    return example("shared-key")


GENERAL = Caller("key:k-general")


# -- tenants, ceilings, keys -----------------------------------------------------------------


def test_a_label_chooses_among_the_keys_tenants_and_nothing_else(shared: PolicyBook) -> None:
    def as_label(label: str | None) -> str:
        return shared.identify(Caller("key:k-general", label=label))

    assert as_label("translator") == "translator"
    assert as_label("  Translator ") == "translator"
    assert as_label("video-pipeline") == "shared-default", "not one of this key's tenants"
    assert as_label(None) == "shared-default"


def test_the_labels_programs_use_today_are_mapped_and_a_stranger_is_no_benchmark(
    shared: PolicyBook,
) -> None:
    """(review A5) rc1 made every unknown label a benchmark tenant, without a word."""

    def match(label: str) -> tuple[str, str]:
        return shared.match(Caller("key:k-general", label=label))

    assert match("bench") == ("bench", "name")
    assert match("Bench-Lane-2") == ("bench", "label")
    assert match("bench-main-judge-x") == ("bench-judge", "label")
    assert match("translate-tool") == ("translator", "label")
    assert match("video-main") == ("shared-default", "default"), "not this key's"
    assert not shared.tenant("shared-default").is_benchmark
    assert shared.match(Caller("local", label="video-main")) == ("video-pipeline", "label")


def test_a_key_pauses_the_tenants_of_its_own_row_only(shared: PolicyBook) -> None:
    assert shared.may_pause(GENERAL, "bench") and not shared.may_pause(GENERAL, "chat-app")
    assert not shared.may_pause(Caller("key:without-row"), "bench")
    assert not shared.may_pause(Caller("key:k-general", "read"), "bench")
    assert shared.may_pause(Caller("key:any", "admin"), "chat-app")


def test_too_good_a_class_is_lowered_never_refused(shared: PolicyBook) -> None:
    found = shared.effective(GENERAL, "bench", 1)
    assert (found.priority, found.requested, found.clamped_by) == (2, 1, "tenant_ceiling")
    assert shared.effective(GENERAL, "translator", 1).priority == 3
    capped = shared.effective(GENERAL, "chat-fallback", 1)
    assert (capped.priority, capped.clamped_by) == (2, "key_ceiling")


def test_an_unknown_tenant_gets_class_3_and_the_owner_is_no_tenant(shared: PolicyBook) -> None:
    stranger = Caller("key:other", label="brand-new")
    assert shared.identify(stranger) == "brand-new"
    assert shared.effective(stranger, "brand-new", 1).priority == 3
    assert shared.identify(Caller("key:other", label="owner")) != "owner"


def test_nothing_asked_means_the_tenants_default(shared: PolicyBook) -> None:
    assert shared.effective(Caller("local"), "video-pipeline", None).priority == 2


def test_an_old_client_keeps_the_class_it_sent_unless_the_owner_says_otherwise() -> None:
    assert book().effective(GENERAL, "bench", 1, vt2=False).priority == 1
    assert book().effective(GENERAL, "bench", None, vt2=False).priority == 3
    strict = book(settings={"clamp_vt1": True})
    assert strict.effective(GENERAL, "bench", 1, vt2=False).priority == 3


def test_on_behalf_of_takes_the_stricter_of_both(shared: PolicyBook) -> None:
    def front(present: bool | None, behalf: str) -> tuple[int, str | None]:
        found = shared.effective(
            Caller("local"), "video-pipeline", 1, on_behalf_of=behalf, present=lambda _: present
        )
        return found.priority, found.clamped_by

    assert front(True, "image-frontend") == (1, None)
    assert front(False, "image-frontend") == (3, "on_behalf_of")
    assert front(True, "bench") == (2, "on_behalf_of")


def test_absence_lowers_only_a_tenant_with_the_rule_that_ever_reported(shared: PolicyBook) -> None:
    def effective(tenant: str, present: bool | None) -> int:
        return shared.effective(Caller("local"), tenant, 1, present=lambda _: present).priority

    assert effective("image-frontend", False) == 3
    assert effective("image-frontend", True) == 1
    assert effective("image-frontend", None) == 1, "never reported: not known to be away"
    assert effective("voice-server", False) == 1, "it has no such rule"


# -- one shared key, or one per group ------------------------------------------------------------


CALLS = [
    # model, label, tenant, class when asked for 1
    ("example/chat-fallback", "chat-fallback", "chat-fallback", 1),
    ("example/doc-large", "doc-assistant", "doc-assistant", 1),
    ("example/embed-small", "embedder", "embedder", 1),
    ("example/other", "bench", "bench", 2),
    ("example/other", "translator", "translator", 3),
]
SPLIT_KEY = {"bench": "k-bench", "translator": "k-translator"}


@pytest.mark.parametrize(("model", "label", "tenant", "best"), CALLS)
def test_both_key_setups_give_every_caller_the_same_class(
    model: str, label: str, tenant: str, best: int
) -> None:
    one_key = example("shared-key").identify_call(Caller("key:k-general", label=label), model, 1)
    own = Caller(f"key:{SPLIT_KEY.get(tenant, 'k-interactive')}", label=label)
    split = example("split-keys").identify_call(own, model, 1)
    assert (one_key.tenant, one_key.effective.priority) == (tenant, best)
    assert (split.tenant, split.effective.priority) == (tenant, best)


def test_a_model_rule_never_raises_a_lease(shared: PolicyBook) -> None:
    """Rules are asked for calls only; a lease request has the key's cap, whatever it names."""
    call = shared.identify_call(GENERAL, "example/chat-fallback", None)
    assert call.by_rule and call.effective.priority == 1
    assert shared.effective(GENERAL, "chat-fallback", 1).priority == 2


def test_a_rotated_key_is_the_same_owner_with_the_same_row(shared: PolicyBook) -> None:
    shared.key_rotated("k-general", "k-new")
    shared.key_rotated("k-new", "k-newer")
    assert shared.same_owner("key:k-general", "key:k-newer")
    assert not shared.same_owner("key:k-general", "key:other")
    assert shared.identify(Caller("key:k-newer", label="bench")) == "bench"
    assert shared.identify(Caller("key:k-newer")) == "shared-default", "the same row"
    shared.key_revoked("k-general")
    assert shared.key("k-newer") is not None, "the heir keeps the row"
    assert shared.key("k-general") is None


# -- windows, roles, limits -------------------------------------------------------------------


def _wall(text: str) -> float:
    return datetime.fromisoformat(text).replace(tzinfo=UTC).timestamp()


def test_a_window_follows_its_own_clock(shared: PolicyBook) -> None:
    # 01:00 to 06:00 at UTC+9 is 16:00 to 21:00 UTC of the day before.
    assert shared.window("bench", _wall("2026-12-22T16:00:00")) is not None
    assert shared.window("bench", _wall("2026-12-22T20:59:59")) is not None
    assert shared.window("bench", _wall("2026-12-22T21:00:00")) is None
    assert shared.window("bench", _wall("2026-12-22T15:59:59")) is None
    assert shared.window("translator", _wall("2026-12-22T18:00:00")) is None


def test_a_window_over_midnight_belongs_to_the_day_it_starts_on() -> None:
    row = {"days": ["tue"], "from": "23:00", "to": "02:00", "tenants": ["bench"]}
    policy = book(windows=[row])
    assert policy.window("bench", _wall("2026-12-22T23:30:00")) is not None  # a Tuesday
    assert policy.window("bench", _wall("2026-12-23T01:30:00")) is not None
    assert policy.window("bench", _wall("2026-12-23T23:30:00")) is None
    assert policy.window("bench", _wall("2026-12-22T01:30:00")) is None


def test_roles_set_defaults_and_explicit_fields_win() -> None:
    policy = book(
        tenants=[
            {"name": "chat-app", "role": "interactive_chat"},
            {"name": "chat-2", "role": "interactive_chat", "idle_evict_after": None},
            {"name": "bench", "role": "benchmark"},
            {"name": "bench-2", "role": "benchmark", "preemption": "notified"},
        ]
    )
    assert policy.tenant("chat-app").evict_after_s == CHAT_IDLE_EVICT_S == 1800
    assert policy.tenant("chat-2").evict_after_s is None
    limits = policy.limits
    assert policy.tenant("bench").min_runtime_s(limits) == 600
    assert policy.tenant("bench").reacquire_hold_s(limits) == 300
    assert policy.tenant("chat-app").min_runtime_s(limits) == 120
    assert policy.tenant("chat-app").reacquire_hold_s(limits) == 60
    assert policy.tenant("bench").opt_in_only and not policy.tenant("bench-2").opt_in_only
    assert not policy.tenant("chat-app").opt_in_only


@pytest.mark.parametrize(
    ("parts", "param"),
    [
        ({"tenants": [{"name": "Bad Name"}]}, "tenants[0].name"),
        ({"tenants": [{"name": "owner"}]}, "tenants[0].name"),
        ({"tenants": [{"name": "a"}, {"name": "a"}]}, "tenants[1].name"),
        ({"tenants": [{"name": "a", "priority_ceiling": True}]}, "tenants[0].priority_ceiling"),
        ({"tenants": [{"name": "a", "idle_evict_after": 5}]}, "tenants[0].idle_evict_after"),
        ({"tenants": [{"name": "a", "colour": 1}]}, "tenants[0].colour"),
        (
            {"keys": [{"key_id": "k", "tenants": ["a"], "default_tenant": "b"}]},
            "keys[0].default_tenant",
        ),
        ({"windows": [{"from": "25:00", "to": "06:00", "tenants": ["a"]}]}, "windows[0].from"),
        ({"settings": {"grace_default": 1}}, "settings"),
        ({"settings": {"tick_s": "5"}}, "settings"),
        ({"settings": {"clamp_vt1": 1}}, "settings"),
    ],
)
def test_a_wrong_policy_names_the_place_and_changes_nothing(
    parts: dict[str, Any], param: str
) -> None:
    policy = book(tenants=[{"name": "kept"}])
    before = policy.document()
    with pytest.raises(PolicyError) as caught:
        policy.replace({"schema": "studioforge.broker.policy/v1", "tenants": [], **parts})
    assert caught.value.param == param
    assert policy.document() == before


def test_the_document_survives_a_round_trip(shared: PolicyBook) -> None:
    assert PolicyBook(shared.document()).document() == shared.document()


def test_a_tenant_can_be_changed_or_made_by_an_admin(shared: PolicyBook) -> None:
    shared.patch_tenant("translator", {"default_priority": 2, "priority_ceiling": 2})
    assert shared.effective(GENERAL, "translator", None).priority == 2
    shared.patch_tenant("brand-new", {"priority_ceiling": 1})
    assert shared.tenant("brand-new").priority_ceiling == 1
    with pytest.raises(PolicyError):
        shared.patch_tenant("translator", {"role": "benchmark"})


def test_the_settings_are_the_limits() -> None:
    assert book(settings={"claim_s": 5}).limits == Limits(claim_s=5)


# -- the hook for key management --------------------------------------------------------------


class Directory:
    def __init__(self, *active: str) -> None:
        self.active = set(active)

    def key_info(self, key_id: str) -> dict[str, Any] | None:
        return {"name": key_id, "active": True} if key_id in self.active else None


def hook(policy: PolicyBook, *active: str) -> tuple[KeyPolicyHook, list[Any], list[str]]:
    changed: list[Any] = []
    revoked: list[str] = []
    made = KeyPolicyHook(
        policy, Directory(*active), changed=lambda *a: changed.append(a), revoked=revoked.append
    )
    return made, changed, revoked


def test_a_keys_page_can_describe_any_key_in_plain_words(shared: PolicyBook) -> None:
    pages, _, _ = hook(shared, "k-general")
    row = pages.describe_key("k-general", "inference")
    assert row["stored"] and row["priority_ceiling"] == 2 and row["model_rules"] == 3
    assert "at best class 2 (requested)" in row["summary"]
    assert pages.describe_key("unknown", "read")["summary"] == "May only look."
    assert not pages.describe_key("unknown", "inference")["stored"]


def test_setting_a_key_policy_is_checked_and_told(shared: PolicyBook) -> None:
    pages, changed, _ = hook(shared, "k-new")
    row = {"tenants": ["translator"], "default_tenant": "translator"}
    assert pages.set_policy("k-new", row, "owner")["default_tenant"] == "translator"
    assert changed[0][:2] == ("owner", "keys/k-new")
    with pytest.raises(ValueError, match="no key"):
        pages.set_policy("nobody", row, "owner")
    with pytest.raises(ValueError, match="default_tenant"):
        pages.set_policy("k-new", {**row, "default_tenant": "bench"}, "owner")


def test_a_revoked_key_takes_its_requests_along_unless_it_was_rotated(shared: PolicyBook) -> None:
    pages, _, revoked = hook(shared, "k-new")
    pages.key_rotated("k-general", "k-new")
    pages.key_revoked("k-general")
    assert revoked == [], "the new key goes on"
    pages.key_revoked("k-other")
    assert revoked == ["key:k-other"]
