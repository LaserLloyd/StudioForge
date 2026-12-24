"""Pure derivations for the Status tab: the health chip and what sits on each GPU.

Presentation only, like the rest of ``gui``: it reads what the backend already reports
(``BootStatus.snapshot()``, ``InstanceInfo``, ``GpuLease``, ``GpuInfo``) and words it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from studioforge.gui import state as st


@dataclass(frozen=True)
class Health:
    label: str
    colour: str
    detail: str


def health_chip(
    boot: Mapping[str, Any] | None,
    *,
    draining: bool = False,
    instances: Sequence[Any] = (),
    gpus_seen: bool = True,
    manager_present: bool = True,
) -> Health:
    """One word for "is it fine", with the reason when it is not.

    Order matters: a start that has not finished or failed outranks everything (nothing else
    is trustworthy yet), a drain is deliberate, a failed child is a fault worth naming, and a
    box with no GPU probe still serves the API but cannot place anything.
    """
    if boot:
        if boot.get("error"):
            return Health("Could not start", "negative", str(boot["error"]))
        if not boot.get("ready", True):
            phase = str(boot.get("phase") or "starting")
            return Health("Starting", "warning", f"Now: {phase}")
    if not manager_present:
        return Health("Not fully started", "warning", "The part that loads models is not running")
    if draining:
        return Health("Finishing up", "warning", "Requests finish first, then it restarts")
    failed = [str(getattr(i, "model_id", "?")) for i in instances if _state(i) == "failed"]
    if failed:
        return Health("Needs attention", "negative", "Did not load: " + ", ".join(failed))
    if not gpus_seen:
        return Health("No graphics card", "warning", "None was found, so no model can load")
    return Health("Ready", "positive", "")


def _state(instance: Any) -> str:
    return str(getattr(instance, "state", "") or "")


@dataclass(frozen=True)
class GpuOccupant:
    model_id: str
    bytes: int | None
    state: str


def gpu_occupants(index: int, instances: Iterable[Any]) -> list[GpuOccupant]:
    """The loaded models whose plan puts weights on GPU ``index`` (bytes when known)."""
    out: list[GpuOccupant] = []
    for instance in instances:
        plan = getattr(instance, "plan", None)
        devices = [int(d) for d in (getattr(plan, "devices", None) or [])]
        if index not in devices:
            continue
        per_gpu = getattr(plan, "per_gpu_bytes", None) or {}
        raw = per_gpu.get(index)
        out.append(GpuOccupant(str(instance.model_id), int(raw) if raw else None, _state(instance)))
    return out


def other_programs_bytes(gpu: Any, occupants: Sequence[GpuOccupant]) -> int | None:
    """VRAM used on the card that none of our children account for, or ``None`` if unknown.

    Only meaningful when every occupant reported its size; otherwise the difference would
    blame another program for what is simply a missing number.
    """
    if any(o.bytes is None for o in occupants):
        return None
    ours = sum(o.bytes or 0 for o in occupants)
    extra = int(getattr(gpu, "used_bytes", 0) or 0) - ours
    return extra if extra > 0 else 0


def leases_on_gpu(index: int, leases: Iterable[Any]) -> list[Any]:
    return [lease for lease in leases if index in (getattr(lease, "devices", None) or [])]


def gpu_occupant_lines(gpu: Any, instances: Sequence[Any], leases: Sequence[Any]) -> list[str]:
    """The "what is on it" lines under one GPU's bar."""
    index = int(getattr(gpu, "index", 0))
    lines: list[str] = []
    occupants = gpu_occupants(index, instances)
    for occupant in occupants:
        size = f" · {st.format_gib(occupant.bytes, precision=1)}" if occupant.bytes else ""
        state = "" if occupant.state in ("", "ready") else f" ({occupant.state})"
        lines.append(f"{occupant.model_id}{size}{state}")
    other = other_programs_bytes(gpu, occupants)
    if other and other >= 256 * 1024 * 1024:
        lines.append(f"Other programs · {st.format_gib(other, precision=1)}")
    for lease in leases_on_gpu(index, leases):
        lines.append(f"Reserved for {getattr(lease, 'holder', '?')}")
    if not lines:
        lines.append("Nothing loaded")
    return lines


def total_active_requests(instances: Iterable[Any]) -> int:
    return sum(int(getattr(i, "active_requests", 0) or 0) for i in instances)


def health_sentence(health: Health, instances: Sequence[Any]) -> str:
    """The line under the health word: the reason when something is wrong, else what runs."""
    if health.detail:
        return health.detail if health.detail.endswith(".") else f"{health.detail}."
    loading = sum(1 for i in instances if _state(i) == "loading")
    loaded = len(instances) - loading
    if not instances:
        return "No model is loaded. One loads when a program asks for it."
    parts = [f"{st.count_of(loaded, 'model')} loaded"] if loaded else []
    if loading:
        parts.append(f"{loading} loading")
    active = total_active_requests(instances)
    parts.append(f"{st.count_of(active, 'request')} running" if active else "no request running")
    return ", ".join(parts) + "."


def speed_text(instance: Any) -> str:
    """``"47.2 tokens a second"``, or nothing when no reply has been timed yet."""
    speed = getattr(instance, "last_tokens_per_second", None)
    return f"{speed} tokens a second" if speed else ""


def loaded_sentence(
    instance: Any, introspection: Mapping[str, Any] | None, *, pinned: bool = False
) -> str:
    """One plain line for a loaded model: what it is doing, how much it can read, how long
    it stays."""
    state = _state(instance)
    if state == "loading":
        return "Loading."
    if state == "failed":
        return "Did not load."
    active = int(getattr(instance, "active_requests", 0) or 0)
    parts = [f"Answering {st.count_of(active, 'request')}" if active else "Ready"]
    actual = st.actual_ctx_text(introspection)
    size: Any = actual if actual != st.UNKNOWN else None
    size = size or getattr(getattr(instance, "plan", None), "ctx_size", None)
    if size:
        parts.append(f"up to {int(size):,} tokens")
    speed = speed_text(instance)
    if speed:
        parts.append(f"last reply {speed}")
    if pinned:
        parts.append("always kept loaded")
    else:
        left = getattr(instance, "ttl_remaining_s", None)
        parts.append(
            "stays loaded" if left is None else f"unloads in {st.format_duration(left)} if idle"
        )
    return ", ".join(parts) + "."


def gpu_memory_text(gpu: Any) -> str:
    """``"15.6 GiB free of 24.0 GiB"``."""
    free = st.format_gib(getattr(gpu, "free_bytes", None), precision=1)
    return f"{free} free of {st.format_gib(getattr(gpu, 'total_bytes', None), precision=1)}"


def gpu_quiet_line(gpu: Any) -> str:
    """``"Card 2 · 10% busy · 42 °C"``, leaving out what the driver does not say."""
    parts = [f"Card {gpu.index}"]
    if getattr(gpu, "utilization_pct", None) is not None:
        parts.append(f"{gpu.utilization_pct:.0f}% busy")
    if getattr(gpu, "temperature_c", None) is not None:
        parts.append(f"{gpu.temperature_c:.0f} °C")
    return " · ".join(parts)


def busy_label(instance: Any) -> tuple[str, str]:
    """``(Busy|Idle|Loading|Failed, colour)`` for a loaded-model row."""
    state = _state(instance)
    if state == "loading":
        return ("Loading", "warning")
    if state == "failed":
        return ("Failed", "negative")
    if int(getattr(instance, "active_requests", 0) or 0) > 0:
        return ("Busy", "primary")
    return ("Idle", "grey")


__all__ = [
    "GpuOccupant",
    "Health",
    "busy_label",
    "gpu_memory_text",
    "gpu_occupant_lines",
    "gpu_occupants",
    "gpu_quiet_line",
    "health_chip",
    "health_sentence",
    "leases_on_gpu",
    "loaded_sentence",
    "other_programs_bytes",
    "speed_text",
    "total_active_requests",
]
