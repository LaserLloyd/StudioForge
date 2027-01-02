# SPDX-License-Identifier: MIT-0
"""Reading what clients send (``lease-request.schema.json``, ``lease-patch.schema.json``).

Plain dictionaries in, the core's own types out; a wrong field is a :class:`BrokerRefusal` that
names it.
"""

from __future__ import annotations

import base64
import binascii
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from studioforge.broker.model import BrokerRefusal, Claim, Limits, Spec
from studioforge.broker.policy import UNSET, _Unset, clean_label

MAX_WAIT_S = 604800.0
MAX_KEEPALIVE_S = 7200.0
DEFAULT_TTL_S = 90.0
VT1_TTL_S = 3600.0
_CLAIM_NAME = re.compile(r"^[a-z0-9_-]{1,24}$")
_JOB_ID = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
#: Any of these makes the caller a ``vt.2`` one, queueing or not.
VT2_FIELDS = frozenset(
    {
        "claims",
        "client_capabilities",
        "on_behalf_of",
        "job_id",
        "label",
        "host_memory_gib",
        "usage",
        "expected_duration_s",
        "termination_grace_period_seconds",
        "max_wait_s",
        "keepalive_s",
        "exact",
        "callback",
    }
)
_VT1_FIELDS = frozenset(
    {
        "devices",
        "count",
        "min_free_gib",
        "class_keys",
        "prefer",
        "avoid",
        "model_ids",
        "instances",
        "exclusive",
        "force",
        "reason",
        "vacate_url",
        "vacate_token",
        "holder",
        "priority",
        "idle_ttl_s",
        "protocol",
        "queue",
    }
)
_PATCH_FIELDS = frozenset(
    {
        "renew_time",
        "priority",
        "checkpoint",
        "checkpoint_seq",
        "no_preempt_for_s",
        "expected_remaining_s",
        "release_devices",
        "usage",
    }
)


def wrong(param: str, message: str) -> BrokerRefusal:
    return BrokerRefusal("invalid_request_error", f"{param}: {message}", param=param)


def number(
    body: Mapping[str, Any], name: str, *, low: float = 0.0, high: float | None = None
) -> float | None:
    value = body.get(name)
    if value is None:
        return None
    plain = isinstance(value, int | float) and not isinstance(value, bool)
    if not plain or not math.isfinite(value) or value < low:  # JSON's 1e999 is infinity
        raise wrong(name, f"must be a number, {low:g} or more")
    if high is not None and value > high:
        raise wrong(name, f"must be at most {high:g}")
    return float(value)


def flag(body: Mapping[str, Any], name: str, default: bool = False) -> bool:
    value = body.get(name, default)
    if not isinstance(value, bool):
        raise wrong(name, "must be true or false")
    return value


def priority_of(body: Mapping[str, Any]) -> int | None:
    value = body.get("priority")
    if value is not None and (type(value) is not int or value not in (1, 2, 3)):
        raise wrong("priority", "must be 1, 2 or 3")
    return value


def cards(value: Any, param: str) -> tuple[int, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or any(type(d) is not int or not 0 <= d <= 255 for d in value):
        raise wrong(param, "must be a list of card numbers")
    if len(set(value)) != len(value):
        raise wrong(param, "names a card twice")
    return tuple(value)


def texts(body: Mapping[str, Any], name: str) -> tuple[str, ...]:
    value = body.get(name)
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise wrong(name, "must be a list of strings")
    return tuple(value)


def pids_of(body: Mapping[str, Any], *, local: bool) -> tuple[int, ...] | None:
    """``usage.pids``; taken only from callers on this machine, whose pids mean something here."""
    usage = body.get("usage")
    if usage is None:
        return None
    pids = usage.get("pids", []) if isinstance(usage, dict) else None
    ok = isinstance(pids, list) and len(pids) <= 64
    if not ok or any(type(p) is not int or p < 1 for p in pids or ()):
        raise wrong("usage", "must be {pids: [process ids]}, at most 64")
    return tuple(pids or ()) if local else None


@dataclass(frozen=True)
class AcquireCall:
    spec: Spec
    queue: bool
    prefer_wait_s: float = 0.0
    warnings: tuple[str, ...] = field(default=())


def read_prefer(header: str | None) -> tuple[bool, float]:
    """``(respond-async, wait seconds)`` of a ``Prefer`` header (RFC 7240)."""
    wants, wait = False, 0.0
    for part in (header or "").split(","):
        name, _, value = part.strip().partition("=")
        if name.lower() == "respond-async":
            wants = True
        elif name.lower() == "wait" and value.strip().strip('"').isascii():
            text = value.strip().strip('"')
            wait = min(60.0, float(text)) if text.isdigit() else wait
    return wants, wait


def read_acquire(
    body: Mapping[str, Any], prefer: str | None, limits: Limits, *, local: bool
) -> AcquireCall:
    """One ``POST /api/leases``."""
    asked, wait_s = read_prefer(prefer)
    queue = asked or flag(body, "queue")
    protocol = body.get("protocol")
    if protocol not in (None, "vt.1", "vt.2"):
        raise wrong("protocol", "must be 'vt.1' or 'vt.2'")
    vt2 = queue or protocol == "vt.2" or any(body.get(name) is not None for name in VT2_FIELDS)
    warnings = [f"unknown field ignored: {n}" for n in sorted(set(body) - VT2_FIELDS - _VT1_FIELDS)]
    claims = _claims(body, warnings)

    capabilities = texts(body, "client_capabilities")
    if set(capabilities) - {"preempt_notice", "shrink"}:
        raise wrong("client_capabilities", "may hold 'preempt_notice' and 'shrink'")
    job_id, label = body.get("job_id"), body.get("label")
    if job_id is not None and not (isinstance(job_id, str) and _JOB_ID.fullmatch(job_id)):
        raise wrong("job_id", "must be an opaque id of at most 40 letters, digits, '_' or '-'")
    if label is not None and not (isinstance(label, str) and _JOB_ID.fullmatch(label)):
        raise wrong("label", "must be an opaque id of at most 40 letters, digits, '_' or '-'")
    keepalive_s = number(body, "keepalive_s", low=60, high=MAX_KEEPALIVE_S)
    if (keepalive_s or 0) > limits.request_keepalive_s and (priority_of(body) or 3) < 3:
        raise wrong("keepalive_s", f"over {limits.request_keepalive_s:g} is for class 3 only")
    behalf = body.get("on_behalf_of")
    if behalf is not None and (not isinstance(behalf, str) or clean_label(behalf) != behalf):
        raise wrong("on_behalf_of", "must be a tenant name")
    holder = body.get("holder")
    if holder is not None and not (isinstance(holder, str) and len(holder) <= 128):
        raise wrong("holder", "must be a text of at most 128 characters")
    ttl_s: float | None = DEFAULT_TTL_S if vt2 else VT1_TTL_S
    if "idle_ttl_s" in body:
        ttl_s = number(body, "idle_ttl_s", low=0.001)
    grace_s = number(
        body, "termination_grace_period_seconds", low=limits.grace_min_s, high=limits.grace_max_s
    )
    if vt2 and body.get("force"):
        warnings.append("force is ignored")

    passthrough = {
        name: body[name]
        for name in ("instances", "exact", "vacate_token")
        if body.get(name) not in (None, False)
    }
    if body.get("callback") is not None:
        passthrough["callback"] = _callback(body["callback"])
    vacate_url = body.get("vacate_url")
    if vacate_url is not None and not isinstance(vacate_url, str):
        raise wrong("vacate_url", "must be a URL")
    spec = Spec(
        claims=claims,
        priority=priority_of(body),
        host_memory_gib=number(body, "host_memory_gib"),
        expected_duration_s=number(body, "expected_duration_s"),
        grace_s=grace_s,
        ttl_s=ttl_s,
        max_wait_s=number(body, "max_wait_s", low=0.001, high=MAX_WAIT_S) or 86400.0,
        keepalive_s=keepalive_s,
        accepts_preemption="preempt_notice" in capabilities,
        can_shrink="shrink" in capabilities,
        vt2=vt2,
        on_behalf_of=behalf,
        job_id=job_id,
        label=label,
        holder=holder,
        model_ids=texts(body, "model_ids"),
        vacate_url=vacate_url,
        pids=pids_of(body, local=local) or (),
        force=not vt2 and flag(body, "force"),
        passthrough=passthrough,
    )
    return AcquireCall(spec, queue, wait_s, tuple(warnings))


def _claims(body: Mapping[str, Any], warnings: list[str]) -> tuple[Claim, ...]:
    rows = body.get("claims")
    if rows is None:
        return (_plain_claim(body),)
    beside = [n for n in ("devices", "count", "min_free_gib", "prefer", "avoid") if body.get(n)]
    if beside:
        raise wrong(beside[0], "belongs inside claims when claims is sent")
    if not isinstance(rows, list) or not rows:
        raise wrong("claims", "must be a list with at least one claim")
    return tuple(_claim(row, f"claims[{i}]", i, warnings) for i, row in enumerate(rows))


def _plain_claim(body: Mapping[str, Any]) -> Claim:
    """The ``vt.1`` fields: one exclusive claim."""
    named = body.get("devices")
    steering = [n for n in ("count", "min_free_gib", "prefer", "avoid") if body.get(n) is not None]
    if isinstance(named, list):
        if steering:
            raise wrong(steering[0], "steers an automatic placement; devices names the cards")
        if not named:
            raise wrong("devices", "names no card")
        return Claim(devices=cards(named, "devices"))
    if named is not None and str(named).strip().lower() != "auto":
        raise wrong("devices", "must be a list of card numbers, 'auto', or left out")
    return Claim(
        count=count_of(body.get("count"), "count"),
        class_keys=texts(body, "class_keys"),
        min_free_gib=number(body, "min_free_gib") or 0.0,
        prefer=cards(body.get("prefer"), "prefer"),
        avoid=cards(body.get("avoid"), "avoid"),
    )


def count_of(value: Any, param: str) -> int:
    if value is None:
        return 1
    if type(value) is not int or not 1 <= value <= 16:
        raise wrong(param, "must be 1 to 16")
    return value


def _claim(row: Any, at: str, index: int, warnings: list[str]) -> Claim:
    if not isinstance(row, dict):
        raise wrong(at, "must be an object")
    known = {
        *("name", "devices", "count", "class_key", "min_free_gib", "prefer", "avoid"),
        *("mode", "vram_gib", "optional"),
    }
    extra = sorted(set(row) - known)
    if extra:
        raise wrong(f"{at}.{extra[0]}", "is not part of a claim")
    name = row.get("name", "main" if index == 0 else f"claim{index}")
    if not isinstance(name, str) or not _CLAIM_NAME.fullmatch(name):
        raise wrong(f"{at}.name", "must be 1 to 24 of a-z, 0-9, '_' or '-'")
    mode = row.get("mode", "exclusive")
    if mode not in ("exclusive", "shared"):
        raise wrong(f"{at}.mode", "must be 'exclusive' or 'shared'")
    room = number(row, "min_free_gib") or 0.0
    if mode == "shared":
        share = number(row, "vram_gib")
        if share is None:
            raise wrong(f"{at}.vram_gib", "is needed for a shared claim")
        room = max(room, share)
        warnings.append(f"claim {name}: shared cards are switched off; it gets a whole card")
    named = row.get("devices")
    class_key = row.get("class_key")
    if class_key is not None and not isinstance(class_key, str):
        raise wrong(f"{at}.class_key", "must be a text")
    return Claim(
        name=name,
        devices=None if named is None else cards(named, f"{at}.devices"),
        count=count_of(row.get("count"), f"{at}.count"),
        class_key=class_key,
        min_free_gib=room,
        prefer=cards(row.get("prefer"), f"{at}.prefer"),
        avoid=cards(row.get("avoid"), f"{at}.avoid"),
        optional=flag(row, "optional"),
    )


def _callback(value: Any) -> dict[str, str]:
    url = value.get("url") if isinstance(value, dict) else None
    secret = value.get("secret") if isinstance(value, dict) else None
    if not isinstance(url, str) or urlsplit(url).scheme not in ("http", "https"):
        raise wrong("callback.url", "must be an http or https URL")
    try:
        text = str(secret or "")
        raw = base64.b64decode(text.removeprefix("whsec_"), validate=True)
        good = text.startswith("whsec_") and 24 <= len(raw) <= 64
    except (binascii.Error, ValueError):
        good = False
    if not good:
        raise wrong("callback.secret", "must be whsec_ and the base64 of 24 to 64 random bytes")
    return {"url": url, "secret": str(secret)}


@dataclass(frozen=True)
class RenewCall:
    priority: int | None = None
    checkpoint: bool = False
    checkpoint_seq: int | None = None
    no_preempt_for_s: float | None = None
    expected_remaining_s: float | None | _Unset = UNSET
    release_devices: tuple[int, ...] = ()
    pids: tuple[int, ...] | None = None


def read_renew(body: Mapping[str, Any], *, local: bool) -> RenewCall:
    """One ``PATCH /api/leases/{id}``."""
    if not body:
        raise wrong("renew_time", "nothing to change; send {renew_time: now} to renew")
    unknown = sorted(set(body) - _PATCH_FIELDS)
    if unknown:
        raise wrong(unknown[0], "cannot be changed here")
    remaining: float | None | _Unset = UNSET
    if "expected_remaining_s" in body:
        remaining = number(body, "expected_remaining_s")
    seq = body.get("checkpoint_seq")
    if seq is not None and (type(seq) is not int or seq < 0):
        raise wrong("checkpoint_seq", "must be a whole number, 0 or more")
    return RenewCall(
        priority=priority_of(body),
        checkpoint=flag(body, "checkpoint"),
        checkpoint_seq=seq,
        no_preempt_for_s=number(body, "no_preempt_for_s"),
        expected_remaining_s=remaining,
        release_devices=cards(body.get("release_devices"), "release_devices"),
        pids=pids_of(body, local=local),
    )
