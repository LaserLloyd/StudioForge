# SPDX-License-Identifier: MIT-0
"""What is on the cards and in memory right now, in the broker's words.

The only place where the broker's :class:`~studioforge.broker.model.Reading` meets this server's
probe, performance counters and supervisor. It only looks. Anything it cannot read is ``None``
("not known"), never zero: the broker grants nothing on what it does not know.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import shutil
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil

from studioforge.broker.model import Card, Clock, Process, Reading, Resident
from studioforge.core.leases import card_class_key
from studioforge.core.vram_holders import SeparateCounters
from studioforge.logging import get_logger

log = get_logger(__name__)

GIB = 1024.0**3
#: Below this a process on a card is not worth looking up; the broker ignores it anyway.
MIN_PROCESS_BYTES = 64 * 1024 * 1024
#: The window system itself, not programs a person started.
DESKTOP = frozenset(
    {
        *("dwm.exe", "explorer.exe", "csrss.exe", "winlogon.exe", "searchhost.exe"),
        *("startmenuexperiencehost.exe", "shellexperiencehost.exe", "textinputhost.exe"),
        *("applicationframehost.exe", "lockapp.exe", "xorg", "gnome-shell", "kwin_wayland"),
    }
)


@dataclass(frozen=True)
class _Known:
    started: float
    name: str
    parents: tuple[int, ...]


class BrokerReader:
    """Takes one :class:`Reading` per call. ``leases``: the lease book's standing leases."""

    def __init__(
        self,
        probe: Any,
        instances: Callable[[], Iterable[Any]],
        leases: Callable[[], Iterable[Any]],
        *,
        whose: Callable[[Any], tuple[str | None, int]],
        loaded_for: Callable[[Any], str | None] = lambda _instance: None,
        protected_use: Callable[[Any], bool] = lambda _instance: False,
        data_dir: Path,
        models_dir: Callable[[], Path | None],
        gpu_processes: Callable[[], Mapping[int, Mapping[int, int]]] | None = None,
    ) -> None:
        self._probe = probe
        self._instances = instances
        self._leases = leases
        self._whose = whose
        self._loaded_for = loaded_for
        self._protected_use = protected_use
        self._data_dir = data_dir
        self._models_dir = models_dir
        self._gpu_processes = gpu_processes or SeparateCounters(self.buses)
        self._known: dict[int, _Known] = {}
        self._gpus: list[Any] = []

    def read(self, clock: Clock, wall: float) -> Reading:
        cards, probe_ok = self._cards()
        instances = [i for i in calmly(self._instances) if i.plan is not None]
        limit_gib, free_gib = commit_charge()
        disk_total, disk_free = disk(self._data_dir)
        model_total, model_free = disk(self._models_dir())
        return Reading(
            cards=cards,
            processes=self._processes({int(i.pid) for i in instances if i.pid}),
            residents=self._residents(instances, clock, wall),
            probe_ok=probe_ok,
            commit_limit_gib=limit_gib,
            commit_free_gib=free_gib,
            disk_total_gib=disk_total,
            disk_free_gib=disk_free,
            model_disk_total_gib=model_total,
            model_disk_free_gib=model_free,
            process_commit_gib=self._commit(int(i.pid) for i in instances if i.pid),
        )

    def uuids(self) -> dict[int, str | None]:
        """Of the cards as last read."""
        return {int(g.index): getattr(g, "uuid", None) for g in self._gpus}

    def buses(self) -> dict[int, int]:
        """``{PCI bus: card}`` of the cards as last read."""
        out: dict[int, int] = {}
        for gpu in self._gpus:
            parts = str(getattr(gpu, "pci_bus_id", None) or "").split(":")
            with contextlib.suppress(ValueError, IndexError):  # "00000000:C1:00.0"
                out.setdefault(int(parts[-2], 16), int(gpu.index))
        return out

    def _cards(self) -> tuple[tuple[Card, ...], bool]:
        try:
            gpus = self._gpus = list(self._probe.list_gpus())
            if getattr(self._probe, "stuck", False):
                return (), False  # the driver hangs; these are old figures
            dead = set(getattr(self._probe, "dead_devices", None) or ())
        except Exception as exc:  # noqa: BLE001 - a sick probe is a fact to report, not a crash
            log.debug("broker reading: the GPU probe failed", error=type(exc).__name__)
            return (), False
        cards = []
        for gpu in gpus:
            total = int(gpu.total_bytes)
            free = int(gpu.free_bytes)
            # A card that stopped answering keeps its row, with nothing free (D99). A working
            # one always has some bytes left, however full it is.
            lost = int(gpu.index) in dead or free <= 0
            cards.append(
                Card(
                    int(gpu.index),
                    card_class_key(gpu),
                    round(total / GIB, 2),
                    None if lost else round(free / GIB, 3),
                )
            )
        return tuple(cards), True

    def _processes(self, ours: set[int]) -> tuple[Process, ...] | None:
        """``None`` when the counters cannot be read (then the cards' totals decide)."""
        try:
            found = self._gpu_processes()
        except Exception as exc:  # noqa: BLE001
            log.debug("broker reading: no per-process memory", error=type(exc).__name__)
            return None
        if not found:
            return None
        rows = []
        seen = set()
        for pid, per_card in found.items():
            here = {d: b for d, b in per_card.items() if d >= 0 and b >= MIN_PROCESS_BYTES}
            if not here:
                continue
            known = self._look_up(int(pid))
            if known is None:
                continue  # it ended in between
            seen.add(int(pid))
            kind = "other"
            if int(pid) in ours or ours.intersection(known.parents):
                kind = "server"
            elif known.name.lower() in DESKTOP:
                kind = "desktop"
            for device, used in sorted(here.items()):
                rows.append(
                    Process(
                        int(device),
                        int(pid),
                        known.started,
                        round(used / GIB, 3),
                        kind,  # type: ignore[arg-type]
                        known.name,
                        known.parents,
                    )
                )
        self._known = {pid: row for pid, row in self._known.items() if pid in seen}
        return tuple(rows)

    def _look_up(self, pid: int) -> _Known | None:
        try:
            process = psutil.Process(pid)
            started = process.create_time()
            known = self._known.get(pid)
            if known is None or known.started != started:
                parents = tuple(p.pid for p in process.parents())
                known = self._known[pid] = _Known(started, process.name(), parents)
            return known
        except psutil.Error:
            return None

    def _residents(self, instances: list[Any], clock: Clock, wall: float) -> tuple[Resident, ...]:
        def at(stamp: float | None) -> float:
            return clock.now() - max(0.0, wall - (stamp if stamp is not None else wall))

        held: dict[str, Any] = {}
        for lease in calmly(self._leases):
            held.update(dict.fromkeys(lease.model_ids, lease))
        rows = []
        for instance in instances:
            devices = tuple(int(d) for d in instance.plan.devices)
            lease = held.get(instance.model_id)
            under = lease is not None and set(devices) <= {int(d) for d in lease.devices}
            per_gpu = getattr(instance.plan, "per_gpu_bytes", None) or {}
            tenant, priority = self._whose(instance)
            rows.append(
                Resident(
                    id=instance.model_id,
                    devices=devices,
                    gib={d: round(int(per_gpu.get(d, 0)) / GIB, 3) for d in devices},
                    tenant=tenant,
                    priority=priority,
                    busy=instance.state != "ready" or instance.active_requests > 0,
                    pinned=instance.ttl_s == 0,
                    ready_at=at(instance.started_at),
                    last_used_at=at(instance.last_activity_at or instance.started_at),
                    lease_id=lease.id if lease is not None and under else None,
                    commit_gib=self._commit([instance.pid] if instance.pid else ()).get(
                        instance.pid, 0.0
                    ),
                    loading=instance.state == "loading",
                    loaded_for=self._loaded_for(instance),
                    protected_use=self._protected_use(instance),
                    ttl_s=float(instance.ttl_s) if instance.ttl_s else None,
                )
            )
        return tuple(rows)

    @staticmethod
    def _commit(pids: Iterable[int]) -> dict[int, float]:
        out = {}
        for pid in pids:
            try:
                info = psutil.Process(pid).memory_info()
            except psutil.Error:
                continue
            # Windows calls it private bytes; elsewhere the resident size is the nearest thing.
            out[int(pid)] = round(getattr(info, "private", info.rss) / GIB, 3)
        return out


def calmly(rows: Callable[[], Iterable[Any]]) -> list[Any]:
    """The server's own list, read from another thread: again if it changed meanwhile."""
    for _ in range(3):
        try:
            return list(rows())
        except RuntimeError:  # "dictionary changed size during iteration"
            continue
    return list(rows())


def disk(path: Path | None) -> tuple[float | None, float | None]:
    """``(total, free)`` GiB of the disk ``path`` is on; ``None`` when it is gone."""
    if path is None:
        return None, None
    try:
        usage = shutil.disk_usage(path)
    except OSError:
        return None, None
    return round(usage.total / GIB, 1), round(usage.free / GIB, 1)


def commit_charge() -> tuple[float | None, float | None]:
    """``(limit, free)`` of the system's commit charge in GiB, ``(None, None)`` if it has none.

    Free RAM is the wrong number on Windows: an allocation fails when the *commit limit* is
    reached, however much RAM is unused.
    """
    if os.name != "nt":
        return _linux_commit()

    class Info(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_uint32),
            *[(name, ctypes.c_size_t) for name in ("total", "limit", "peak", "p_total", "p_free")],
            *[(name, ctypes.c_size_t) for name in ("cache", "k_total", "k_paged", "k_non", "page")],
            *[(name, ctypes.c_uint32) for name in ("handles", "processes", "threads")],
        ]

    info = Info()
    info.cb = ctypes.sizeof(Info)
    try:
        if not ctypes.WinDLL("psapi").GetPerformanceInfo(ctypes.byref(info), info.cb):
            return None, None
    except OSError:
        return None, None
    page = info.page / GIB
    return round(info.limit * page, 2), round((info.limit - info.total) * page, 2)


def _linux_commit() -> tuple[float | None, float | None]:
    """Only a kernel that refuses overcommit has a limit that means anything."""
    try:
        if Path("/proc/sys/vm/overcommit_memory").read_text().strip() != "2":
            return None, None
        text = Path("/proc/meminfo").read_text()
        rows = dict(line.split(":", 1) for line in text.splitlines() if ":" in line)
        limit, used = (int(rows[k].split()[0]) / 1024**2 for k in ("CommitLimit", "Committed_AS"))
    except (OSError, KeyError, ValueError):
        return None, None
    return round(limit, 2), round(limit - used, 2)
