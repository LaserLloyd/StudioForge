# SPDX-License-Identifier: MIT-0
"""Who counts as which tenant, and which class that gives (docs/BROKER.md sections 2, 3, 6, 10).

The policy is one document (``policy.schema.json``). Default priority and ceiling belong to the
**tenant**; a key says which tenants it may act as. Nothing here holds or sees a secret: a key is
its public id.
"""

from __future__ import annotations

import copy
import fnmatch
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from studioforge.broker.model import (
    BACKGROUND,
    INTERACTIVE,
    OWNER,
    REQUESTED,
    Caller,
    Limits,
)

SCHEMA = "studioforge.broker.policy/v1"
CHAT_IDLE_EVICT_S = 1800.0
#: What ``role: benchmark`` sets.
BENCH_MIN_RUNTIME_S = 600.0
BENCH_HOLD_S = 300.0
_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_CLOCK = re.compile(r"^([01][0-9]|2[0-3]):([0-5][0-9])$")
_DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_NETWORKS = ("loopback", "tailnet", "lan-tls")


class PolicyError(ValueError):
    """The document is wrong; ``param`` says where. Nothing was changed."""

    def __init__(self, param: str, message: str) -> None:
        super().__init__(f"{param}: {message}")
        self.param = param


class _Unset:
    """ "The policy does not say", which is not the same as ``null`` ("never")."""

    def __repr__(self) -> str:
        return "UNSET"


UNSET = _Unset()


@dataclass(frozen=True)
class TenantPolicy:
    name: str
    role: str | None = None
    default_priority: int = BACKGROUND
    priority_ceiling: int = BACKGROUND
    preemption: str | None = None
    idle_evict_after: float | None | _Unset = UNSET
    idle_priority: int | None = None
    presence_rule: bool = False
    callback_hosts: tuple[str, ...] = ()
    labels: tuple[str, ...] = ()
    own_min_runtime_s: float | None = None
    own_reacquire_hold_s: float | None = None
    #: Commit charge its programs need, for every acquire that does not say it itself.
    host_memory_gib: float | None = None

    @property
    def is_benchmark(self) -> bool:
        return self.role == "benchmark"

    def min_runtime_s(self, limits: Limits) -> float:
        """How long its leases run before class 2 may cut them."""
        if self.own_min_runtime_s is not None:
            return self.own_min_runtime_s
        return (
            max(BENCH_MIN_RUNTIME_S, limits.min_runtime_s)
            if self.is_benchmark
            else limits.min_runtime_s
        )

    def reacquire_hold_s(self, limits: Limits) -> float:
        """How long a card waits for a ``vt.1`` holder that has just released it."""
        if self.own_reacquire_hold_s is not None:
            return self.own_reacquire_hold_s
        return BENCH_HOLD_S if self.is_benchmark else limits.reacquire_hold_s

    def matches(self, label: str) -> bool:
        return any(fnmatch.fnmatchcase(label, pattern.lower()) for pattern in self.labels)

    @property
    def opt_in_only(self) -> bool:
        """Nothing under this tenant's leases is cut unless its client sent ``preempt_notice``."""
        if self.preemption is not None:
            return self.preemption == "opt_in"
        return self.role == "benchmark"

    @property
    def evict_after_s(self) -> float | None | _Unset:
        """Idle time until the timer unloads its models; ``None`` never; ``UNSET`` no timer."""
        if isinstance(self.idle_evict_after, _Unset) and self.role == "interactive_chat":
            return CHAT_IDLE_EVICT_S
        return self.idle_evict_after

    def document(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name}
        if self.labels:
            out["labels"] = list(self.labels)
        if self.role:
            out["role"] = self.role
        out["default_priority"] = self.default_priority
        out["priority_ceiling"] = self.priority_ceiling
        out["preemption"] = "opt_in" if self.opt_in_only else "notified"
        if not isinstance(self.evict_after_s, _Unset):
            out["idle_evict_after"] = self.evict_after_s
        if self.idle_priority is not None:
            out["idle_priority"] = self.idle_priority
        out["presence_rule"] = self.presence_rule
        if self.own_min_runtime_s is not None:
            out["min_runtime_s"] = self.own_min_runtime_s
        if self.own_reacquire_hold_s is not None:
            out["reacquire_hold_s"] = self.own_reacquire_hold_s
        if self.host_memory_gib is not None:
            out["host_memory_gib"] = self.host_memory_gib
        if self.callback_hosts:
            out["callback_hosts"] = list(self.callback_hosts)
        return out


@dataclass(frozen=True)
class ModelRule:
    models: tuple[str, ...]
    tenant: str
    default_priority: int | None = None
    priority_ceiling: int | None = None

    def matches(self, model_id: str) -> bool:
        low = model_id.lower()
        return any(fnmatch.fnmatchcase(low, pattern.lower()) for pattern in self.models)


@dataclass(frozen=True)
class KeyPolicy:
    key_id: str
    tenants: tuple[str, ...]
    default_tenant: str
    priority_ceiling: int | None = None
    networks: tuple[str, ...] | None = None
    model_rules: tuple[ModelRule, ...] = ()


@dataclass(frozen=True)
class Window:
    start_min: int
    end_min: int
    tenants: frozenset[str]
    days: frozenset[int] = frozenset(range(7))
    utc_offset_minutes: int = 0
    counts_as: int = REQUESTED
    turn_s: float | None = 7200.0
    #: How long a lease granted in the window keeps class 2 after it.
    tail_s: float = 3600.0

    def active(self, wall: float) -> bool:
        """``to`` is exclusive. A window over midnight belongs to the day it starts on."""
        local = int(wall // 60) + self.utc_offset_minutes
        minute = local % 1440
        day = (local // 1440 + 3) % 7  # 1970-01-01 was a Thursday
        if self.start_min < self.end_min:
            return day in self.days and self.start_min <= minute < self.end_min
        if minute >= self.start_min:
            return day in self.days
        return minute < self.end_min and (day - 1) % 7 in self.days


@dataclass(frozen=True)
class Effective:
    """A class, and what was asked for."""

    priority: int
    requested: int
    clamped_by: str | None = None


@dataclass(frozen=True)
class CallIdentity:
    """Whose an inference or load call is, and the class it gets."""

    tenant: str
    effective: Effective
    by_rule: bool


# -- reading the document ------------------------------------------------------------------


def _need(ok: bool, param: str, message: str) -> None:
    if not ok:
        raise PolicyError(param, message)


def _no_extra(row: Mapping[str, Any], known: set[str], param: str) -> None:
    extra = sorted(set(row) - known)
    _need(not extra, f"{param}.{extra[0]}" if extra else param, "is not part of the policy")


def _priority(value: Any, param: str) -> int:
    _need(type(value) is int and value in (1, 2, 3), param, "must be 1, 2 or 3")
    return int(value)


def _name(value: Any, param: str) -> str:
    _need(
        isinstance(value, str) and bool(_NAME.fullmatch(value)),
        param,
        "must be a tenant name: lower-case letters, digits, '.', '_', '-'",
    )
    return str(value)


def _object(value: Any, param: str) -> dict[str, Any]:
    _need(isinstance(value, dict), param, "must be an object")
    return dict(value)


def _strings(value: Any, param: str, *, some: bool = False) -> tuple[str, ...]:
    ok = isinstance(value, list) and all(isinstance(v, str) and v for v in value)
    _need(ok and (bool(value) or not some), param, "must be a list of strings")
    return tuple(value)


def _seconds(data: Mapping[str, Any], name: str, param: str, most: float) -> float | None:
    value = data.get(name)
    if value is None:
        return None
    ok = isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value <= most
    _need(ok, f"{param}.{name}", f"must be 0 to {most:g} seconds")
    return float(value)


def _gib(data: Mapping[str, Any], name: str, param: str) -> float | None:
    value = data.get(name)
    if value is None:
        return None
    ok = isinstance(value, int | float) and not isinstance(value, bool) and 0 < value <= 4096
    _need(ok, f"{param}.{name}", "must be more than 0 and at most 4096 GiB")
    return float(value)


def read_tenant(row: Any, param: str = "tenant") -> TenantPolicy:
    data = _object(row, param)
    _no_extra(
        data,
        {
            "name",
            "role",
            "default_priority",
            "priority_ceiling",
            "preemption",
            "idle_evict_after",
            "idle_priority",
            "presence_rule",
            "callback_hosts",
            "labels",
            "min_runtime_s",
            "reacquire_hold_s",
            "host_memory_gib",
        },
        param,
    )
    name = _name(data.get("name"), f"{param}.name")
    _need(name != OWNER, f"{param}.name", "'owner' is the person at the machine, not a tenant")
    role = data.get("role")
    _need(role in (None, "interactive_chat", "benchmark"), f"{param}.role", "is not a known role")
    preemption = data.get("preemption")
    _need(
        preemption in (None, "notified", "opt_in"),
        f"{param}.preemption",
        "must be 'notified' or 'opt_in'",
    )
    evict: float | None | _Unset = UNSET
    if "idle_evict_after" in data:
        evict = data["idle_evict_after"]
        _need(
            evict is None
            or (isinstance(evict, int | float) and not isinstance(evict, bool) and evict >= 60),
            f"{param}.idle_evict_after",
            "must be 60 seconds or more, or null for never",
        )
    idle_priority = data.get("idle_priority")
    presence = data.get("presence_rule", False)
    _need(isinstance(presence, bool), f"{param}.presence_rule", "must be true or false")
    return TenantPolicy(
        name=name,
        role=role,
        default_priority=_priority(
            data.get("default_priority", BACKGROUND), f"{param}.default_priority"
        ),
        priority_ceiling=_priority(
            data.get("priority_ceiling", BACKGROUND), f"{param}.priority_ceiling"
        ),
        preemption=preemption,
        idle_evict_after=evict,
        idle_priority=None
        if idle_priority is None
        else _priority(idle_priority, f"{param}.idle_priority"),
        presence_rule=presence,
        callback_hosts=_strings(data.get("callback_hosts", []), f"{param}.callback_hosts"),
        labels=_strings(data.get("labels", []), f"{param}.labels"),
        own_min_runtime_s=_seconds(data, "min_runtime_s", param, 3600),
        own_reacquire_hold_s=_seconds(data, "reacquire_hold_s", param, 900),
        host_memory_gib=_gib(data, "host_memory_gib", param),
    )


def read_key(row: Any, param: str = "key") -> KeyPolicy:
    data = _object(row, param)
    _no_extra(
        data,
        {"key_id", "tenants", "default_tenant", "priority_ceiling", "networks", "model_rules"},
        param,
    )
    key_id = data.get("key_id")
    _need(isinstance(key_id, str) and bool(key_id), f"{param}.key_id", "must be a key's id")
    tenants = tuple(
        _name(t, f"{param}.tenants")
        for t in _strings(data.get("tenants"), f"{param}.tenants", some=True)
    )
    default = _name(data.get("default_tenant"), f"{param}.default_tenant")
    _need(default in tenants, f"{param}.default_tenant", "must be one of the key's tenants")
    cap = data.get("priority_ceiling")
    networks = data.get("networks")
    if networks is not None:
        networks = _strings(networks, f"{param}.networks")
        _need(set(networks) <= set(_NETWORKS), f"{param}.networks", f"may hold {_NETWORKS}")
    rules = data.get("model_rules") or []
    _need(isinstance(rules, list), f"{param}.model_rules", "must be a list")
    read = []
    for i, raw in enumerate(rules):
        at = f"{param}.model_rules[{i}]"
        rule = _object(raw, at)
        _no_extra(rule, {"models", "tenant", "default_priority", "priority_ceiling"}, at)
        tenant = _name(rule.get("tenant"), f"{at}.tenant")
        _need(tenant in tenants, f"{at}.tenant", "must be one of the key's tenants")
        default_p, ceiling = rule.get("default_priority"), rule.get("priority_ceiling")
        read.append(
            ModelRule(
                _strings(rule.get("models"), f"{at}.models", some=True),
                tenant,
                None if default_p is None else _priority(default_p, f"{at}.default_priority"),
                None if ceiling is None else _priority(ceiling, f"{at}.priority_ceiling"),
            )
        )
    return KeyPolicy(
        str(key_id),
        tenants,
        default,
        None if cap is None else _priority(cap, f"{param}.priority_ceiling"),
        networks,
        tuple(read),
    )


def read_window(row: Any, param: str = "window") -> Window:
    data = _object(row, param)
    _no_extra(
        data,
        {
            *("days", "from", "to", "utc_offset_minutes", "tenants", "counts_as", "turn_s"),
            "tail_s",
        },
        param,
    )
    minutes = []
    for name in ("from", "to"):
        found = _CLOCK.fullmatch(str(data.get(name)))
        _need(found is not None, f"{param}.{name}", "must be a time like 01:00")
        assert found is not None
        minutes.append(int(found[1]) * 60 + int(found[2]))
    _need(minutes[0] != minutes[1], f"{param}.to", "must differ from 'from'")
    days = data.get("days", "daily")
    if days != "daily":
        days = _strings(days, f"{param}.days", some=True)
        _need(set(days) <= set(_DAYS), f"{param}.days", "must be 'daily' or a list of mon..sun")
    offset = data.get("utc_offset_minutes", 0)
    _need(
        type(offset) is int and -720 <= offset <= 840,
        f"{param}.utc_offset_minutes",
        "must be minutes between -720 and 840",
    )
    _need(data.get("counts_as", 2) == 2, f"{param}.counts_as", "must be 2")
    turn = data.get("turn_s", 7200)
    _need(
        turn is None
        or (isinstance(turn, int | float) and not isinstance(turn, bool) and turn >= 300),
        f"{param}.turn_s",
        "must be 300 seconds or more, or null",
    )
    tail = _seconds(data, "tail_s", param, 7200)
    tenants = _strings(data.get("tenants"), f"{param}.tenants", some=True)
    return Window(
        minutes[0],
        minutes[1],
        frozenset(_name(t, f"{param}.tenants") for t in tenants),
        frozenset(range(7)) if days == "daily" else frozenset(_DAYS.index(d) for d in days),
        offset,
        REQUESTED,
        None if turn is None else float(turn),
        3600.0 if tail is None else tail,
    )


@dataclass(frozen=True)
class _Policy:
    tenants: dict[str, TenantPolicy]
    keys: dict[str, KeyPolicy]
    windows: tuple[Window, ...]
    limits: Limits
    window_rows: tuple[dict[str, Any], ...] = ()
    settings: dict[str, Any] = field(default_factory=dict)


def _read(document: Any) -> _Policy:
    data = _object(document, "policy")
    _no_extra(data, {"$comment", "schema", "tenants", "keys", "windows", "settings"}, "policy")
    _need(data.get("schema") == SCHEMA, "schema", f"must be {SCHEMA!r}")
    for part in ("tenants", "keys", "windows"):
        _need(isinstance(data.get(part, []), list), part, "must be a list")
    tenants: dict[str, TenantPolicy] = {}
    for i, row in enumerate(data.get("tenants", [])):
        tenant = read_tenant(row, f"tenants[{i}]")
        _need(tenant.name not in tenants, f"tenants[{i}].name", "is there twice")
        tenants[tenant.name] = tenant
    keys: dict[str, KeyPolicy] = {}
    for i, row in enumerate(data.get("keys", [])):
        key = read_key(row, f"keys[{i}]")
        _need(key.key_id not in keys, f"keys[{i}].key_id", "is there twice")
        keys[key.key_id] = key
    rows = tuple(copy.deepcopy(data.get("windows", [])))
    windows = tuple(read_window(row, f"windows[{i}]") for i, row in enumerate(rows))
    settings = data.get("settings") or {}
    try:
        limits = Limits.from_settings(_object(settings, "settings"))
    except PolicyError:
        raise
    except ValueError as exc:
        raise PolicyError("settings", str(exc)) from exc
    return _Policy(tenants, keys, windows, limits, rows, dict(settings))


def clean_label(label: str | None) -> str | None:
    """A client label as a tenant name, or ``None`` when nothing usable is left."""
    text = re.sub(r"[^a-z0-9._-]+", "-", (label or "").strip().lower()).strip("-._")[:64]
    return text or None


class PolicyBook:
    """The standing policy. Every change is checked whole before any of it counts."""

    def __init__(self, document: Mapping[str, Any] | None = None) -> None:
        self._lock = threading.RLock()
        self._policy = _read(dict(document) if document else {"schema": SCHEMA, "tenants": []})
        #: rotated key id -> the key it continues, so that both are one owner.
        self._continues: dict[str, str] = {}
        self._reserve_gib: float | None = None

    # -- the document ------------------------------------------------------------------

    @property
    def limits(self) -> Limits:
        limits = self._policy.limits
        return limits if self._reserve_gib is None else limits.with_reserve(self._reserve_gib)

    def use_reserve(self, gib: float) -> None:
        """The host memory that the server's own load check keeps free: there is one number."""
        self._reserve_gib = gib

    @property
    def tenants(self) -> dict[str, TenantPolicy]:
        return dict(self._policy.tenants)

    @property
    def window_documents(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self._policy.window_rows]

    def document(self) -> dict[str, Any]:
        policy = self._policy
        out: dict[str, Any] = {
            "schema": SCHEMA,
            "tenants": [t.document() for t in policy.tenants.values()],
            "keys": [self._key_document(k) for k in policy.keys.values()],
            "windows": self.window_documents,
        }
        if policy.settings:
            out["settings"] = dict(policy.settings)
        return out

    def replace(self, document: Mapping[str, Any]) -> None:
        fresh = _read(dict(document))
        with self._lock:
            self._policy = fresh

    def patch_tenant(self, name: str, changes: Mapping[str, Any]) -> TenantPolicy:
        """Change (or create) one tenant's row."""
        _name(name, "name")
        _need(bool(changes), "body", "has nothing to change")
        _no_extra(
            changes,
            {
                "default_priority",
                "priority_ceiling",
                "preemption",
                "idle_evict_after",
                "idle_priority",
                "presence_rule",
                "labels",
                "min_runtime_s",
                "reacquire_hold_s",
                "host_memory_gib",
            },
            "body",
        )
        with self._lock:
            row = self.tenant(name).document()
            row.update(changes)
            fresh = read_tenant(row, "body")
            tenants = {**self._policy.tenants, name: fresh}
            self._policy = _with(self._policy, tenants=tenants)
            return fresh

    @staticmethod
    def _key_document(key: KeyPolicy) -> dict[str, Any]:
        out: dict[str, Any] = {
            "key_id": key.key_id,
            "tenants": list(key.tenants),
            "default_tenant": key.default_tenant,
            "priority_ceiling": key.priority_ceiling,
        }
        if key.networks is not None:
            out["networks"] = list(key.networks)
        rules = []
        for rule in key.model_rules:
            row: dict[str, Any] = {"models": list(rule.models), "tenant": rule.tenant}
            if rule.default_priority is not None:
                row["default_priority"] = rule.default_priority
            if rule.priority_ceiling is not None:
                row["priority_ceiling"] = rule.priority_ceiling
            rules.append(row)
        if rules:
            out["model_rules"] = rules
        return out

    def key(self, key_id: str | None) -> KeyPolicy | None:
        """The stored row of a key, its predecessor's when it was rotated, or ``None``."""
        seen: set[str] = set()
        while key_id is not None and key_id not in seen:
            found = self._policy.keys.get(key_id)
            if found is not None:
                return found
            seen.add(key_id)
            key_id = self._continues.get(key_id)
        return None

    def key_document(self, key_id: str) -> dict[str, Any] | None:
        found = self.key(key_id)
        return None if found is None else {**self._key_document(found), "key_id": key_id}

    def set_key(self, key_id: str, row: Mapping[str, Any]) -> KeyPolicy:
        fresh = read_key({**row, "key_id": key_id}, "body")
        with self._lock:
            self._policy = _with(self._policy, keys={**self._policy.keys, key_id: fresh})
        return fresh

    def key_rotated(self, old_id: str, new_id: str) -> None:
        if old_id != new_id:
            with self._lock:
                self._continues[new_id] = old_id

    def key_revoked(self, key_id: str) -> None:
        """Drop its row, or hand it on when a rotated key still needs it."""
        with self._lock:
            keys = dict(self._policy.keys)
            row = keys.pop(key_id, None)
            if row is not None:
                for heir in [n for n, old in self._continues.items() if old == key_id]:
                    keys.setdefault(heir, _rekey(row, heir))
            self._policy = _with(self._policy, keys=keys)

    @property
    def rotations(self) -> dict[str, str]:
        return dict(self._continues)

    def restore_rotations(self, rotations: Mapping[str, str]) -> None:
        with self._lock:
            self._continues = dict(rotations)

    def same_owner(self, a: str, b: str) -> bool:
        """Are these actors one owner? A key and the key it was rotated from are."""
        return self._root(a) == self._root(b)

    def movers_of(self, name: str | None) -> frozenset[str] | None:
        """The tenants whose requests may move what this one loaded without a lease. ``None``: the
        ordinary rules. An ``opt_in`` tenant's: only its own; and benchmarks among themselves.
        One that nobody described never agreed to anything: only its own as well."""
        if name is None:
            return None
        if not self.has_row(name):
            return frozenset({name})
        if not self.tenant(name).opt_in_only:
            return None
        bench = [t.name for t in self.tenants.values() if t.is_benchmark]
        return frozenset({name, *(bench if self.tenant(name).is_benchmark else ())})

    def owner_of(self, actor: str) -> str:
        """One name for a key and all those it continues."""
        return self._root(actor)

    def _root(self, actor: str) -> str:
        if not actor.startswith("key:"):
            return actor
        key_id = actor[4:]
        seen = {key_id}
        while (older := self._continues.get(key_id)) is not None and older not in seen:
            key_id = older
            seen.add(key_id)
        return f"key:{key_id}"

    # -- who, and which class --------------------------------------------------------------

    def tenant(self, name: str) -> TenantPolicy:
        """A tenant's policy; an unknown one gets class 3 and nothing better."""
        return self._policy.tenants.get(name) or TenantPolicy(name)

    def identify(self, caller: Caller, holder: str | None = None) -> str:
        """The tenant a call counts as."""
        return self.match(caller, holder)[0]

    def match(self, caller: Caller, holder: str | None = None) -> tuple[str, str]:
        """``(tenant, matched by)``: an exact name, then the tenants' label patterns, then default.

        A label chooses among the key's tenants and nothing else. For a key without a row a label
        that matches nobody is taken as a new tenant's name: class 3, no role, ``default``.
        """
        row = self.key(caller.key_id)
        label = clean_label(caller.label) or (clean_label(holder) if row is None else None)
        among = row.tenants if row is not None else tuple(self._policy.tenants)
        if label and label != OWNER:
            if label in among:
                return label, "name"
            for name in among:
                if self.tenant(name).matches(label):
                    return name, "label"
        if row is not None:
            return row.default_tenant, "default"
        if label and label != OWNER:
            return label, "default"  # guessed: nobody described it
        return clean_label(caller.actor.replace(":", "-")) or "local", "default"

    def has_row(self, tenant: str) -> bool:
        """Did somebody describe this tenant, or was it only guessed from a label?"""
        return tenant in self._policy.tenants

    def may_pause(self, caller: Caller, tenant: str) -> bool:
        """An admin may pause anybody; a key with a stored row, the tenants of that row."""
        if caller.is_admin:
            return True
        row = self.key(caller.key_id)
        return row is not None and caller.scope != "read" and tenant in row.tenants

    def tenants_of(self, caller: Caller) -> list[str]:
        """Every tenant the caller may act as (for ``whoami``)."""
        row = self.key(caller.key_id)
        if row is not None:
            return list(row.tenants)
        return sorted({*self._policy.tenants, self.identify(caller)})

    def ceiling(self, caller: Caller, tenant: str) -> int:
        """The best class this caller can reach as ``tenant``."""
        row = self.key(caller.key_id)
        cap = row.priority_ceiling if row is not None else None
        return max(self.tenant(tenant).priority_ceiling, cap or INTERACTIVE)

    def effective(
        self,
        caller: Caller,
        tenant: str,
        requested: int | None,
        *,
        on_behalf_of: str | None = None,
        present: Callable[[str], bool | None] = lambda _name: None,
        vt2: bool = True,
    ) -> Effective:
        """The class of a lease or request (docs/BROKER.md section 2, steps 1 to 4)."""
        if not vt2 and not self.limits.clamp_vt1:
            value = requested or BACKGROUND  # a vt.1 caller gets what it sent, as ever
            return Effective(value, value)
        own = self.tenant(tenant)
        asked = requested if requested is not None else own.default_priority
        row = self.key(caller.key_id)
        steps = [
            ("tenant_ceiling", own.priority_ceiling),
            ("key_ceiling", (row.priority_ceiling if row else None) or INTERACTIVE),
        ]
        for_another = bool(on_behalf_of) and on_behalf_of != tenant
        if on_behalf_of and for_another:
            other = self.tenant(on_behalf_of)
            away = other.presence_rule and present(on_behalf_of) is False
            steps.append(("on_behalf_of", BACKGROUND if away else other.priority_ceiling))
        # Work for another tenant is that tenant's: whether a person is there is said by its row.
        if own.presence_rule and not for_another and present(tenant) is False:
            steps.append(("presence", BACKGROUND))
        return _clamp(asked, steps)

    def identify_call(
        self, caller: Caller, model_id: str | None, requested: int | None
    ) -> CallIdentity:
        """An inference or load call that is **not** made under a lease (model rules apply).

        Such a call is its own proof of presence, so presence never lowers it.
        """
        row = self.key(caller.key_id)
        if row is not None and model_id:
            for rule in row.model_rules:
                if rule.matches(model_id):
                    own = self.tenant(rule.tenant)
                    asked = requested or rule.default_priority or own.default_priority
                    steps = [
                        ("tenant_ceiling", own.priority_ceiling),
                        ("rule_ceiling", rule.priority_ceiling or INTERACTIVE),
                    ]
                    return CallIdentity(rule.tenant, _clamp(asked, steps), True)
        tenant = self.identify(caller)
        return CallIdentity(tenant, self.effective(caller, tenant, requested), False)

    def window(self, tenant: str, wall: float) -> Window | None:
        """The window that is open for this tenant now."""
        for window in self._policy.windows:
            if tenant in window.tenants and window.active(wall):
                return window
        return None


def _clamp(asked: int, steps: list[tuple[str, int]]) -> Effective:
    value, by = asked, None
    for name, ceiling in steps:
        if ceiling > value:
            value, by = ceiling, name
    return Effective(value, asked, by)


def _with(policy: _Policy, **changes: Any) -> _Policy:
    import dataclasses

    return dataclasses.replace(policy, **changes)


def _rekey(row: KeyPolicy, key_id: str) -> KeyPolicy:
    import dataclasses

    return dataclasses.replace(row, key_id=key_id)
