"""Management API (mounted under ``/api``).

Consumed by the GUI, ``sfctl`` and the management-plane MCP server, so all three
control surfaces share one implementation. Inference is deliberately absent
here -- it stays on the OpenAI endpoints.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import time
from typing import Any, cast

from fastapi import APIRouter, Body, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from studioforge import __version__
from studioforge.api.auth import (
    PIN_WITHHELD_NOTE,
    _matches,
    is_admin_caller,
    key_owner_of,
    may_reveal_pin,
    principal_of,
    redact_config_dict,
    require_admin_action,
    require_owner,
)
from studioforge.api.broker_routes import Beside, LeaseRoute, acquire_beside
from studioforge.api.holder import caller_of
from studioforge.build import build_id
from studioforge.config import (
    CONFIG_EDIT_LOCK,
    RESTART_REQUIRED_KEYS,
    apply_live,
    apply_overrides,
    restart_required_for,
    saved_dump,
)
from studioforge.core import model_defaults, parallel_bench
from studioforge.core.attribution import attributed_source, client_of
from studioforge.core.attribution import client_label as clean_client_label
from studioforge.core.benchmark import (
    DEFAULT_CTX_SIZE,
    DEFAULT_MAX_TOKENS,
    Benchmarker,
    BenchmarkJob,
    BenchmarkJobs,
    available_modes,
)
from studioforge.core.broker_runtime import follow_config, leave_enforce_first
from studioforge.core.diskspace import disk_report
from studioforge.core.instances import Caller, exact_owners, names_other_holder
from studioforge.core.leases import (
    LEASE_DEPRECATED_FIELDS,
    VACATE_TOKEN_HEADER,
    deprecation_headers,
    gpu_uuid_map,
    holder_family,
    lease_view,
)
from studioforge.core.manager import validate_load_args
from studioforge.core.model_files import carry_hashes, forget_files, former_places
from studioforge.core.model_gate import (
    GateRequirement,
    gate_answer,
    parse_min_params,
    parse_tags,
)
from studioforge.core.monitor import FixAction, MonitorSpec
from studioforge.core.monitor import parse_spec as parse_monitor_spec
from studioforge.core.parallel_bench import (
    DEFAULT_MAX_TOKENS as PARALLEL_MAX_TOKENS,
)
from studioforge.core.parallel_bench import (
    DEFAULT_PROMPT_TOKENS,
    DEFAULT_STREAMS,
    ParallelBenchmarker,
)
from studioforge.core.tested import tested_configs
from studioforge.errors import (
    AuthError,
    BadRequestError,
    ModelBusyError,
    ModelNotFoundError,
    NotSupportedError,
    StudioForgeError,
)
from studioforge.logging import RING_BUFFER, get_logger
from studioforge.tlsutil import scheme_for
from studioforge.types import AdapterAttachment, ModelSettings, VirtualPreset

log = get_logger(__name__)

router = APIRouter()
#: The lease routes: while a broker decides, its own leases are answered by it (D112).
lease_router = APIRouter(route_class=LeaseRoute)

#: How many finished benchmark jobs stay pollable in memory. Completed
#: reports live in SQLite, so evicting an old job loses nothing durable.
BENCHMARK_JOB_HISTORY = 20


def _state(request: Request) -> Any:
    return request.app.state


def may_unload_lease_held(request: Request, state: Any, model_ids: Any) -> bool:
    """Whether this caller may unload models a standing GPU lease holds (D55).

    Residency stays open under D32 -- load and unload from anywhere on the LAN
    is the LM Studio parity the product is built on -- so this is deliberately
    *not* a route-level gate: it is asked only once a lease is actually in the
    way, and it answers for the two callers who legitimately are.

    * **An admin.** D32's own test: a caller on this machine, the MCP pairing
      PIN, or an install with ``server.api_key`` set (where the middleware has
      already authenticated this request).
    * **The holder, with proof.** ``X-SF-Client`` is the label the gateway
      already attributes inference by, matched on the lease's ``holder_family``
      so ``crucibleforge`` and ``crucibleforge-judge`` are one client. It is
      self-declared, so on its own it is not a credential: the first cut of
      D55 accepted the label alone, which meant any LAN peer that could spell
      ``crucibleforge`` could take a benchmark's models down -- the hole the
      guard exists to close, re-opened by a header. The label now has to come
      with one of two proofs, per lease in the way: the request arrives from
      the **same peer address the lease was registered from** (the caller that
      took the lease is the caller that may take its models down; a source
      address is not forgeable over a TCP connection the way a header is), or
      it carries the lease's own **``vacate_token``** in ``X-SF-Vacate-Token``
      (a secret only the holder and this server know). A lease taken from the
      MCP plane has no peer and no token, and its holder is the operator by
      the PIN gate -- an admin under the first rule.

    Returns ``False`` when no lease is in the way at all -- there is nothing to
    waive, and the manager will not raise.
    """
    held = state.manager.leases_holding(list(model_ids))
    if not held:
        return False
    if is_admin_caller(request, state.config):
        return True
    return all(lease_holder_may_act(request, state, lease) for lease in held)


def _owner_key_gone(state: Any, owner: str) -> bool:
    """Whether ``owner`` (``key:<id>``) names a key that can no longer authenticate.

    A revoked, expired or deleted key cannot prove anything, so what it took
    falls back to the D55 holder proof instead of staying admin-only until its
    idle TTL -- a tenant that rotated its key can still release its own stale
    lease (2.0.1). Any other stamp (``owner:``, ``legacy:``, ``pin``) is an
    admin credential's and is never "gone" here.
    """
    if not owner.startswith("key:"):
        return False
    accounts = getattr(state, "accounts", None)
    if accounts is None:
        return False
    key_id = owner[len("key:") :]
    try:
        record = next((k for k in accounts.list_keys() if k.id == key_id), None)
    except Exception:  # noqa: BLE001 - an unreadable key table proves nothing either way
        return False
    return record is None or not record.active()


def lease_holder_may_act(request: Request, state: Any, lease: Any) -> bool:
    """Whether a non-admin caller proves it holds ``lease`` (D55, bound to keys in 2.0.1).

    * **The owning key.** A lease taken with a scoped key (``holder_key``)
      belongs to that key, whoever else shares the machine: the key proves it.
    * **The lease's own token** (``X-SF-Vacate-Token``) with the holder's
      ``X-SF-Client`` label -- a secret only the holder and this server know.
    * **The registering peer** with the label -- only for a lease no live key
      owns (taken with no credential, before 2.0.1, or by a key since revoked).
      On this rig every tenant is a loopback peer, so for a key-bound lease the
      peer proves nothing: it would let one tenant's key act on another's.

    **Holder identity first (D91, 8a).** A caller that names ANOTHER lease
    (``X-SF-Lease`` / ``lease_id``) or another standing lease's holder exactly
    is not this lease's holder -- by any proof. And the key that took the lease
    proves holdership only for a caller whose ``X-SF-Client`` vouches for the
    holder (none, the holder's name, or exactly its family root): every bench
    run on one client shares one inference key, and on 2026-11-14 that key made
    holder B holder A -- B's unload of A's model ran as a forced unload and cut
    A's streams. The token and peer proofs keep D55's family match.
    """
    caller = caller_of(request, state)
    if caller.lease_ids and lease.id not in caller.lease_ids:
        return False
    try:
        standing = list(state.manager.leases.all())
    except Exception:  # noqa: BLE001 - a stub state without a book has nobody else to name
        standing = []
    exact = exact_owners(caller.client, [*standing, lease])
    if exact and lease.id not in exact:
        # The label IS another standing holder (or the label one was taken
        # with): that exact match wins over any family reading (D91, R2).
        return False
    principal = principal_of(request)
    owner = getattr(lease, "holder_key", None)
    if (
        owner
        and principal is not None
        and principal.kind == "key"
        and principal.actor == owner
        and not names_other_holder(caller, lease, standing)
    ):
        return True
    headers = getattr(request, "headers", None)
    label = ((headers.get("x-sf-client") if headers is not None else None) or "").strip()
    if not label or holder_family(label) != holder_family(lease.holder):
        return False
    presented = ((headers.get(VACATE_TOKEN_HEADER) if headers is not None else None) or "").strip()
    token = getattr(lease, "vacate_token", None)
    if token and presented and _matches(presented, str(token)):
        return True
    if owner and not _owner_key_gone(state, owner):
        return False
    peer = str(getattr(getattr(request, "client", None), "host", None) or "")
    return _holder_proof(lease, peer=peer, presented="")


def _peer_host(request: Request) -> str | None:
    """The address a request came from, or ``None`` for an in-process call."""
    host = getattr(getattr(request, "client", None), "host", None)
    return str(host) if host else None


def _holder_proof(lease: Any, *, peer: str, presented: str) -> bool:
    """One lease's proof of holdership: the registering peer, or its own token."""
    registered = getattr(lease, "holder_peer", None)
    if registered and peer and registered == peer:
        return True
    token = getattr(lease, "vacate_token", None)
    return bool(token and presented and _matches(presented, str(token)))


# ---------------------------------------------------------------------------
# Status / health
# ---------------------------------------------------------------------------


@router.get("/health")
async def health(request: Request) -> dict[str, Any]:
    state = _state(request)
    return {
        "status": "ok",
        "version": __version__,
        "build": build_id(),
        "uptime_s": round(time.time() - state.started_at, 1),
        # Not a model that crashed for good: it is listed as failed, not served (D99).
        "loaded_models": [i.model_id for i in state.supervisor.list() if i.state != "failed"],
        "busy": state.manager.busy_snapshot(),
        "draining": state.manager.draining,
        # Monitored runs whose last check raised an issue (D95); in memory only.
        "monitor_issues": _monitor_issues(state.manager),
    }


@router.get("/status")
async def status(request: Request) -> dict[str, Any]:
    """Live server snapshot: GPUs, residents, queue, downloads, VRAM holders.

    Two keys on every ``loaded[]`` row are worth naming because nothing else
    reports them per instance: ``priority`` is the tier that load was actually
    made at (1 active chat, 2 dispatched agent, 3 background) -- the hard
    answer, not the soft prediction ``GET /api/models`` gives for an unloaded
    model -- and ``speculative`` is what drafting resolved to, where ``null``
    means the launch has not decided yet and ``{"type": "none", "reason": ...}``
    means it was considered and declined.

    ``busy.priority_hold`` alongside says whether a chat/agent load is
    currently holding worse-tier traffic off.

    ``in_flight`` on each row lists the requests behind ``active_requests``,
    oldest first, as ``{id, started_at, client}`` (D70, S6) -- a bounded
    window, never longer than the count -- and ``loaded_by_client`` is the
    ``X-SF-Client`` label (else peer address) behind ``loaded_by``. A bench
    that wants to wait for a two-second call and stand down for a
    forty-minute stream reads the first; "who loaded that?" reads the second.
    """
    state = _state(request)
    engine = state.engine_manager.active()
    downloads = 0
    if state.downloader is not None:
        downloads = len(state.downloader.active())
    payload = state.manager.status(engine=engine, active_downloads=downloads)
    data = payload.model_dump(mode="json")
    # The derived clocks are @property on GpuLease, so a plain model_dump drops
    # them: /api/status showed a lease with no idle_s and no expiry while
    # /api/leases showed both, and `sfctl status` rendered "-" in the two
    # columns that answer "is this lease alive?". One projection, everywhere.
    data["leases"] = [
        lease_view(lease, live=_live(state, lease)) for lease in state.manager.leases.all()
    ]
    table = getattr(state.manager.leases, "table", "ok")
    if table != "ok":
        data["lease_table"] = table  # "unreadable": the list above may lack leases
    _attach_instance_owners(state, data)
    # The tenant registry (D77): who shares the cards and whether each is up.
    # Same projection GET /api/tenants gives a LAN reader -- URLs withheld.
    data["tenants"] = _tenant_views(state, request)
    # A running benchmark was invisible here -- REST clients had to learn of
    # it from a 503 on their next POST. Present while one runs, null after.
    running = _benchmark_jobs(state).running()
    data["benchmark"] = (
        None
        if running is None
        else {
            "job_id": running.job_id,
            "model_id": running.model_id,
            "mode": running.mode,
            "phase": running.phase,
            "fraction": running.fraction,
        }
    )
    # Who used inference in the trailing hour, busiest first (X-SF-Client
    # label or peer IP). The open :1234 trade makes this the whole defence
    # until a key is set: the next mystery client names itself here.
    data["clients"] = state.manager.clients_snapshot()
    # The checkout this process runs from (D70): `version` names the last
    # release, `build` the commit (`unknown` from a wheel). Here as well as
    # on /health because `sfctl status` renders this payload.
    data["build"] = build_id()
    from studioforge.tlsutil import describe_tls

    data["tls"] = describe_tls(state.config)
    _attach_child_metrics(state, data)
    # Names every VRAM holder, says which GPU each one's memory is actually on
    # (``device_bytes``/``per_gpu_bytes``), and collapses desktop noise. Off the
    # event loop: it walks the process table. See DECISIONS.md D23 and D39.
    await run_in_threadpool(_attach_vram_attribution, state, data)
    return data


def _attach_instance_owners(state: Any, data: dict[str, Any]) -> None:
    """Each ``loaded[]`` row says whose it is (D91): ``lease_id``, ``holder``, ``ephemeral``.

    ``ephemeral`` rows are instances a lease created (``<model>:<n>`` or
    ``<model>@<tag>``, ``base_model_id`` naming the model they copy); a named
    model's row carries the lease that names it. ``null`` lease for anything
    else.
    """
    manager = state.manager
    for entry in data.get("loaded", []):
        model_id = str(entry.get("model_id"))
        found = manager.instance_of(model_id) if hasattr(manager, "instance_of") else None
        lease = found[0] if found is not None else None
        if lease is None and len(manager.leases):
            lease = manager.leases.for_model(model_id)
        record = state.registry.get(model_id)
        entry["ephemeral"] = bool(getattr(record, "ephemeral", False))
        entry["base_model_id"] = getattr(record, "base_model_id", None) if record else None
        entry["lease_id"] = lease.id if lease is not None else None
        entry["holder"] = lease.holder if lease is not None else None


def _attach_vram_attribution(state: Any, data: dict[str, Any]) -> None:
    """Annotate the VRAM holders in ``/api/status``; never fail the endpoint."""
    from studioforge.core.vram_holders import annotate_status_payload

    try:
        annotate_status_payload(
            data,
            engines_dir=state.config.engines_dir,
            own_pids=_own_child_pids(state),
        )
    except Exception as exc:  # noqa: BLE001 - status must answer even when this cannot
        log.debug("vram attribution failed", error=str(exc))


def _own_child_pids(state: Any) -> set[int]:
    """Pids of the llama-server children this process owns."""
    supervisor = getattr(state, "supervisor", None)
    if supervisor is None:
        return set()
    getter = getattr(supervisor, "child_pids", None)
    if getter is not None:
        try:
            return set(getter())
        except Exception:  # noqa: BLE001 - pragma: no cover - defensive
            return set()
    return {i.pid for i in supervisor.list() if i.pid is not None}


def _attach_child_metrics(state: Any, data: dict[str, Any]) -> None:
    """Add each loaded model's live llama-server gauges to ``/api/status``.

    ``requests_deferred`` is the one that matters operationally: llama.cpp
    queues a request that arrives when every slot is busy rather than refusing
    it (which is the right behaviour and is why there is no 429 here), so a
    server that looks healthy and feels slow shows it *only* in this counter.
    Surfacing it next to ``max_parallel`` lets a client see that it is asking
    for more concurrency than the load was planned for.

    Read from the collector's cache, never scraped inline -- the GUI polls this
    endpoint continuously.
    """
    from studioforge.core import throughput

    snapshot = state.manager.metrics_snapshot()
    for entry in data.get("loaded", []):
        gauges = snapshot.get(entry.get("model_id"))
        plan = entry.get("plan") or {}
        entry["requests_deferred"] = (
            gauges.get(throughput.METRIC_REQUESTS_DEFERRED) if gauges else None
        )
        entry["requests_processing"] = (
            gauges.get(throughput.METRIC_REQUESTS_PROCESSING) if gauges else None
        )
        entry["busy_slots_per_decode"] = (
            gauges.get(throughput.METRIC_BUSY_SLOTS) if gauges else None
        )
        entry["metrics_sampled_at"] = gauges.get("sampled_at") if gauges else None
        # The live monitor's last word on this run (D95), when it is monitored.
        watched = state.manager.monitor.get(entry.get("model_id") or "")
        entry["monitor"] = watched.summary() if watched is not None else None
        # Is this child's prompt cache WORKING -- as opposed to configured,
        # which `effective` on the same row answers (D54). Lifetime totals
        # from the child's own counters; null until the first scrape and on
        # an engine without `prompt_tokens_cached_total`, never a fake zero.
        entry["prompt_cache"] = throughput.prompt_cache_block(
            gauges, started_at=entry.get("started_at")
        )
        entry["max_parallel"] = plan.get("max_parallel")
        entry["ctx_per_slot"] = plan.get("ctx_per_slot") or plan.get("ctx_size")


@router.get("/gpus")
async def gpus(request: Request) -> dict[str, Any]:
    state = _state(request)
    from studioforge.core.gpu import probe_diagnostics, system_ram

    total_ram, used_ram = system_ram()

    def snapshot() -> dict[str, Any]:
        # The ROCm / Vulkan / Metal probes wait on a vendor tool: keep that off
        # the event loop.
        return {
            "backend": state.probe.backend,
            # Which backend the auto-selector used and why the earlier ones were
            # skipped (empty for a forced / fake probe).
            "probe": probe_diagnostics(state.probe),
            "driver_version": state.probe.driver_version(),
            "cuda_driver_version": state.probe.cuda_driver_version(),
            "gpus": [g.model_dump(mode="json") for g in state.probe.list_gpus()],
        }

    return {
        **await run_in_threadpool(snapshot),
        "system_ram_total_bytes": total_ram,
        "system_ram_used_bytes": used_ram,
    }


@router.get("/vram/holders")
async def vram_holders(request: Request) -> dict[str, Any]:
    """Every process holding VRAM, with who launched it and whether it is safe to kill.

    Answers the question ``/api/gpus`` cannot: "10 GiB is gone and nothing is
    loaded -- who has it?". Each holder carries ``classification``:

    * ``ours`` -- a child of this server. Unload the model.
    * ``child-of-live-process`` -- someone else's running llama-server (a test
      run, a second instance). Reported, never killed automatically; the parent
      is named so you can go and stop it.
    * ``orphan`` -- our engine binary with a dead parent. Pure leak; reclaim it.
    * ``other-instance`` -- a ``llama-server`` from a different install, named
      by its own ``--alias``/``--port`` in ``detail``. Never killed from here.
    * ``foreign`` -- not one of our binaries at all (browser, compositor,
      ComfyUI).

    Desktop noise is summarised in ``desktop_processes_count`` instead of being
    listed. ``used_bytes_source`` says where each byte figure came from: NVML
    cannot measure per-process VRAM on Windows, so ``pdh`` numbers are
    per-process totals across adapters and must not be summed across GPUs.

    ``per_gpu_bytes`` splits that total per CUDA ordinal (D39) --
    ``{"0": 16660000000, "1": 15550000000}`` -- and ``gpu_indices`` lists only
    the devices holding at least 256 MiB. ``gpu_indices_source`` says which
    question was answered: ``pdh`` means "this is where the memory is",
    ``nvml-context`` means "these are the devices the process has a CUDA
    context on", which llama.cpp opens on every visible card.
    """
    state = _state(request)
    from studioforge.core.vram_holders import holders_view

    view = await run_in_threadpool(
        holders_view,
        state.probe,
        state.config.engines_dir,
        own_pids=_own_child_pids(state),
    )
    if is_admin_caller(request, state.config):
        return view
    return _public_holders(view)


def _public_holders(view: dict[str, Any]) -> dict[str, Any]:
    """The holders view with every foreign command line taken out (D55).

    This route answers "who has my VRAM", and it answered it by publishing
    ``parent_cmdline`` verbatim -- for *every* process on the box, not only
    ours. On this rig that meant the operator's username, the ComfyUI install's
    full launch flags and any co-tenant's arguments went to anyone who could
    reach the port; a ``docker run -e TOKEN=...`` parent would have gone with
    them. Nothing on this path redacts, and nothing branched on the peer.

    The shape is unchanged, so no client breaks: ``parent_cmdline`` becomes
    ``None``, ``exe`` and ``engines_dir`` are reduced to their basenames, and
    ``detail`` (another instance's ``--alias``/``--port``) is dropped. The
    numbers, the pids and the classification -- everything the question is
    actually about -- are untouched. An admin caller (loopback, the PIN, or a
    key-bearing request) still gets today's payload verbatim.
    """
    from studioforge.core.supervisor import _basename

    holders = []
    for row in view.get("holders") or []:
        row = dict(row)
        row["parent_cmdline"] = None
        row["detail"] = None
        if row.get("exe"):
            row["exe"] = _basename(str(row["exe"]))
        if row.get("parent_name"):
            row["parent_name"] = _basename(str(row["parent_name"]))
        holders.append(row)
    return {
        **view,
        "holders": holders,
        "engines_dir": _basename(str(view.get("engines_dir") or "")),
        "redacted": True,
    }


@router.post("/vram/reclaim")
async def vram_reclaim(request: Request, dry_run: bool = Body(False, embed=True)) -> dict[str, Any]:
    """Kill orphaned llama-server processes and free their VRAM.

    Only ``orphan`` holders are touched: our own engine binary, under our own
    engines directory, with a parent that no longer exists. Nothing else on the
    box launches binaries from there, so such a process cannot belong to anyone
    else and nothing is waiting on it.

    A ``child-of-live-process`` is deliberately never killed here, however much
    VRAM it holds -- it belongs to something that is still running, and taking
    its model away is not recovery. Use ``dry_run: true`` to see what would go.
    """
    state = _state(request)
    from studioforge.core.vram_holders import reclaim_orphans

    actions = await run_in_threadpool(
        reclaim_orphans,
        state.config.engines_dir,
        own_pids=_own_child_pids(state),
        dry_run=dry_run,
    )
    return {
        "dry_run": dry_run,
        "orphans_found": len(actions),
        "killed": sum(1 for action in actions if action.get("killed")),
        "actions": actions,
    }


# ---------------------------------------------------------------------------
# GPU leases (D43)
# ---------------------------------------------------------------------------


def _live(state: Any, lease: Any) -> dict[str, Any] | None:
    """``{instance id: running child}`` for a lease's instance rows (D91); ``None`` without."""
    reader = getattr(state.manager, "live_instances", None)
    return reader(lease) if reader is not None else None


def _lease_uuids(state: Any) -> dict[int, str | None]:
    """``{index: uuid}`` for the lease records' ``allocation.devices[]`` (D87)."""
    planner = getattr(state.manager, "planner", None)
    return gpu_uuid_map(getattr(planner, "probe", None))


def _low_disks(state: Any) -> dict[str, Any]:
    """``disk_low`` for the holder of a lease, while a disk is low (D116); nothing otherwise."""
    runtime = getattr(state, "broker", None)
    return {} if runtime is None else dict(runtime.api.views.low_disks())


@router.post("/leases/declare-empty")
async def declare_leases_empty(
    request: Request, confirm: bool = Body(False, embed=True)
) -> dict[str, Any]:
    """The owner's way out while the table of GPU leases cannot be read (D111).

    Until it can, every GPU counts as leased: nothing is loaded or leased. This says that no
    program holds a GPU besides the leases this server still knows, which stay. It also ends what
    stands for damaged rows (``lease_table: damaged_rows``) and deletes them. ``admin`` only;
    the body must be ``{"confirm": true}``. ``409 leases_readable`` when there is nothing to
    declare. When the table can be read again, its old rows are deleted.
    """
    state = _state(request)
    if not confirm:
        raise BadRequestError(
            'send {"confirm": true}: a program that does hold a GPU would lose it to the next load',
            param="confirm",
        )
    standing = state.manager.leases.declare_empty()
    request.state.audit_target = "gpu_leases"
    from studioforge.api.app import tell_lease_table

    tell_lease_table(state)
    return {"lease_table": state.manager.leases.table, "standing": standing}


@lease_router.get("/leases")
async def list_leases(request: Request) -> dict[str, Any]:
    """Every standing GPU lease: which cards, held by whom, for which models.

    Each row carries ``priority`` (the D46 class of the claim), ``state``
    (``vacating`` while the holder has been asked to leave, D56),
    ``vacate_registered`` and ``vacate_deadline``. The holder's ``vacate_url``
    itself is shown only to an admin caller (D32 as ``is_admin_caller``: this
    machine, the MCP PIN, or a key-bearing request); the token is never shown
    to anyone.

    The rows also carry the Kubernetes Lease names (D87) -- ``holder_identity``,
    ``lease_duration_seconds``, ``acquire_time``, ``renew_time``,
    ``lease_transitions``, ``allocation.devices[{index, uuid}]`` -- with the
    same values as the StudioForge names they replace, which stay as
    deprecated aliases for the transition window (``deprecated_fields`` lists
    them; docs/MIGRATION.md maps each to its successor).
    """
    state = _state(request)
    reveal = is_admin_caller(request, state.config)
    uuids = _lease_uuids(state)
    leases = [
        lease_view(lease, reveal_vacate_url=reveal, gpu_uuids=uuids, live=_live(state, lease))
        for lease in state.manager.leases.all()
    ]
    return {
        "leases": leases,
        "count": len(leases),
        "deprecated_fields": list(LEASE_DEPRECATED_FIELDS),
        **({"lease_table": table} if (table := state.manager.leases.table) != "ok" else {}),
    }


@lease_router.post("/leases")
async def create_lease(
    request: Request,
    devices: list[int] | str | None = Body(None),
    model_ids: list[str] | None = Body(None),
    holder: str | None = Body(None),
    reason: str = Body(""),
    idle_ttl_s: float | None = Body(3600.0),
    force: bool = Body(False),
    priority: int | None = Body(None),
    vacate_url: str | None = Body(None),
    vacate_token: str | None = Body(None),
    min_free_gib: float | None = Body(None),
    prefer: list[int] | None = Body(None),
    avoid: list[int] | None = Body(None),
    exclusive: bool = Body(True),
    count: int | None = Body(
        None,
        description=(
            'With devices "auto": how many cards, all of one class (class_key). Default 1.'
        ),
    ),
    class_keys: list[str] | None = Body(
        None,
        description=(
            'Card classes the program can run on, e.g. ["sm_120-32g"] (class_key of a card). An '
            "automatic placement keeps to them. Default: any."
        ),
    ),
    host_memory_gib: float | None = Body(
        None, description="System memory the program will use. Shown in the plan."
    ),
    expected_duration_s: float | None = Body(
        None,
        description=(
            "How long the program expects to keep the cards. Shown in the plan as the end of the "
            "lease; nothing ends because of it (idle_ttl_s does that)."
        ),
    ),
    instances: list[Any] | None = Body(
        None,
        description=(
            "Copies of models to create on the lease's cards (D91): "
            '[{"model": "<id>", "count"?: 1, "gpus"?: [..], "tag"?: "<tag>", '
            '"launch"?: {ctx_size, parallel, min_slots, max_slots, kv_cache_type, '
            'kv_cache_type_v}, "load"?: true}]. Each is <model>:<n> (or <model>@<tag>) and '
            "lives and dies with the lease; all are granted, or none."
        ),
    ),
) -> dict[str, Any]:
    """Give CUDA ``devices`` to ``model_ids`` -- or, with none, to something outside this server.

    **Instances (D91).** ``instances`` asks for copies of a model on these cards,
    in Triton's ``instance_group`` shape: ``[{"model": X, "count"?: 1, "gpus"?:
    [..], "tag"?: "mb-a", "launch"?: {...}, "load"?: true}]``. Each copy's id is
    LM Studio's ``X:<n>`` (numbered from 2, never reused while the server runs;
    the base is plain ``X``) or ``X@<tag>`` -- the string to put in ``model`` on every
    OpenAI-shape and native route. ``launch`` may set ``ctx_size`` (alias
    ``context_length``), ``parallel`` or ``min_slots``/``max_slots``,
    ``kv_cache_type``, ``kv_cache_type_v``; any other key is 400
    ``launch_key_not_allowed`` -- the rest is a deep copy of the base's settings.
    Copies with ``load: true`` (the default) are loaded before this returns and
    reported in ``instances[]`` as actually loaded (``id``, ``model``,
    ``devices``, ``ctx_per_slot``, ``parallel``, ``kv_cache_type(_v)``,
    ``state``, ``engine_tag``). All or nothing: one failure unloads the rest,
    releases the lease and answers one error with ``error.studioforge.instances[]``.
    A taken tag is 409 ``instance_id_conflict``.

    **A second holder never replaces the first (D91).** A model in ``model_ids``
    that another holder holds (another lease names it, or it is serving another
    client's requests on other cards) gets a copy of its own on these cards,
    listed in ``instances`` with ``origin: "second_holder"`` and loaded on first
    use -- the other holder's instance is never moved, reloaded or unloaded.

    ``devices`` may be ``"auto"`` or omitted (D78): the server picks the card(s)
    the way this grant judges a card -- never one with a busy resident, never a
    leased one (automatic placement asks nobody to vacate), never a pinned or
    better-tier idle resident without ``force``, never one
    ``planner.excluded_devices`` names or the named models' saved
    ``device_override``/``allowed_devices`` leaves out (D87); then fewest
    evictions first, the caller's ``prefer`` order, most free VRAM, lowest
    index. ``count`` asks for that many cards of ONE class (``class_key``; D87).
    ``min_free_gib`` is measured against the card once its evictable idle
    residents are gone; ``avoid`` rules cards out. The reply carries the chosen
    ``devices`` and a ``placement`` block with every card ``considered``; so
    does a refusal, in ``error.studioforge.considered``, under the usual codes.
    ``class_keys`` names the card classes that will do. With ``leases.plan_ahead`` a card nobody
    has booked for ``expected_duration_s`` comes before one somebody has (D116).
    ``exclusive`` must be ``true``: a lease is a whole card (the partial-card
    share lease is the documented extension point, docs/TENANTS.md).

    **A lease reserves cards; it does not load anything.** While it stands
    nothing else is planned onto those cards and no other model's eviction
    ladder stops the models it names (D87). The named models' next load -- a
    plain ``/load``, ``load-recommended`` (which then walks the lease's cards
    alone), a load sent with ``lease_id``, or a JIT request -- lands on exactly
    them, sized for as many slots as their context allows, in the split mode
    their own benchmark measured fastest there. Idle residents on the cards are
    unloaded and listed in the reply's ``evicted`` (``[{model_id, reason,
    devices, priority}]``); a resident copy of a named base (``<base>@<tag>``)
    is kept and named in the lease instead (``adopted``); a model mid-request
    refuses the call (503, ``retry_after_s``); a pinned idle resident refuses
    unless ``force``. ``idle_ttl_s`` (default 3600) is how long the lease
    survives without activity before the server releases it -- and unloads the
    models it names (F-2); ``null`` holds it until ``DELETE``.

    ``holder`` defaults to the ``X-SF-Client`` header when one is sent, else
    ``"api"``. ``priority`` is the D46 class of the claim (1 chat, 2 dispatched
    agent, 3 background -- the default). ``vacate_url`` / ``vacate_token``
    register where a *better* class may ask this holder to leave (D56): the
    server POSTs ``{lease_id, devices, requester, requester_priority,
    deadline_s, deadline_at}`` there with the token in ``X-SF-Vacate-Token``,
    and the asker is answered ``409 lease_vacating`` (``retry_after_s``,
    ``Retry-After``) until this lease is released or ``leases.vacate_timeout_s``
    passes. A card already leased by an equal or better class, or by a holder
    that registered no URL, is a plain ``409 lease_conflict`` -- also with
    ``Retry-After`` now. ``force`` never overrides a standing lease. Every 409
    keeps ``error.code: lease_conflict``; ``error.studioforge.code`` names the
    specific case (``lease_outranked``, ``resident_outranks``,
    ``resident_pinned``, ``lease_conflict``; D87).

    The reply is the lease record at the top level (``id``/``lease_id`` and
    every field, as before) and again under ``lease`` -- the canonical place to
    read it from (D87) -- plus ``evicted``, ``adopted`` and
    ``deprecated_fields``.
    """
    state = _state(request)
    if exclusive is not True:
        raise NotSupportedError(
            "exclusive=false (a partial-card share lease) is not implemented: a lease is a "
            "whole card. See docs/TENANTS.md, 'Extension point: share leases'.",
            param="exclusive",
        )
    if vacate_url is not None and not is_admin_caller(request, state.config):
        # 2.0.1: an ``inference`` key may take a lease, and a lease's vacate URL
        # is a URL this server will POST to on the holder's say-so -- the same
        # outbound call that keeps ``/warm`` admin. A non-admin holder's URL
        # therefore obeys the tenant URL rule (loopback, tailnet,
        # ``tenants.allowed_hosts``) instead of "any host but this server".
        from studioforge.netguard import TenantUrlError, validate_tenant_url

        try:
            validate_tenant_url(
                vacate_url,
                field="vacate_url",
                allowed_hosts=state.config.tenants.allowed_hosts,
            )
        except TenantUrlError as exc:
            raise BadRequestError(str(exc), code="tenant_url_refused", param="vacate_url") from exc
    if isinstance(devices, str) and devices.strip().lower() != "auto":
        raise BadRequestError(
            'devices must be a list of CUDA indices, "auto", or omitted', param="devices"
        )
    # "Until released": FastAPI puts the default in place of an explicit null.
    with contextlib.suppress(ValueError):  # a body that is no JSON gave every default
        sent = await request.json()
        if isinstance(sent, dict) and sent.get("idle_ttl_s", idle_ttl_s) is None:
            idle_ttl_s = None
    client_label = (request.headers.get("x-sf-client") or "").strip()
    # The registering peer is the holder's proof on the open unload routes
    # (D55, ``may_unload_lease_held``): stored on the lease, never shown.
    peer = str(getattr(getattr(request, "client", None), "host", None) or "") or None
    name = (holder or "").strip() or client_label or "api"
    beside = await _broker_beside(request, state, name)
    if isinstance(beside, Response):
        return cast("dict[str, Any]", beside)  # it asked to queue, and there is no queue here
    if beside.avoid and not isinstance(devices, list):
        avoid = sorted({*(avoid or []), *beside.avoid})
    try:
        grant = await state.manager.grant_lease(
            devices,
            holder=name,
            model_ids=model_ids or [],
            reason=reason,
            idle_ttl_s=idle_ttl_s,
            force=force,
            priority=priority if priority is not None else beside.priority,
            vacate_url=vacate_url,
            vacate_token=vacate_token,
            holder_peer=peer,
            # 2.0.1: the key that took the lease is the only non-admin key that may
            # renew or release it (``require_owner``).
            holder_key=key_owner_of(request),
            min_free_gib=min_free_gib,
            prefer=prefer or [],
            avoid=avoid or [],
            count=count,
            instances=instances,
            # D91: the exact label this holder sends, which then vouches for it even
            # when it differs from the holder name (``openclaw`` / ``openclaw-main``).
            # Stored in the form every later request is compared in (whitespace
            # collapsed, parentheses dropped, capped), never the raw header.
            holder_label=clean_client_label(request.headers.get("x-sf-client")),
            class_keys=class_keys or [],
            host_memory_gib=host_memory_gib,
            expected_duration_s=expected_duration_s,
        )
    except StudioForgeError as exc:
        beside.refused(exc)
        raise
    except BaseException:  # also a client that went away
        beside.abandoned()
        raise
    beside.granted(grant.lease.id)
    reply = lease_grant_reply(grant, gpu_uuids=_lease_uuids(state), live=_live(state, grant.lease))
    return {**reply, **_low_disks(state)}


async def _broker_beside(request: Request, state: Any, holder: str) -> Any:
    """The broker next to this acquire (D110, D112); it is told how it ended.

    While it observes, today's code decides and the broker only compares, after the fact and off
    this request. The one exception is a caller that asks to be queued: it is told that there is no
    queue (docs/BROKER.md section 1) rather than given an answer it did not ask for. While it
    enforces, it may refuse first (``409``), and learns of a refusal in order to make room.
    """
    runtime = getattr(state, "broker", None)
    if runtime is None:
        return Beside()
    return await acquire_beside(request, runtime, holder)


def lease_grant_reply(grant: Any, *, gpu_uuids: Any = None, live: Any = None) -> dict[str, Any]:
    """The ``POST /api/leases`` body for a :class:`~studioforge.core.manager.LeaseGrant` (D87).

    The registrant just sent the vacate URL, so echoing it back tells it what
    was stored. The flat top level is the pre-D87 reply (CrucibleForge reads
    ``lease_id``/``id`` there); ``lease`` is the canonical place. ``instances``
    (D91) sits at the top level and inside ``lease``.
    """
    view = lease_view(grant.lease, reveal_vacate_url=True, gpu_uuids=gpu_uuids, live=live)
    body: dict[str, Any] = {
        **view,
        "lease": dict(view),
        "evicted": list(grant.evicted),
        "adopted": list(grant.adopted),
        "deprecated_fields": list(LEASE_DEPRECATED_FIELDS),
    }
    if grant.placement is not None:
        body["placement"] = grant.placement.view()
    return body


def _require_lease_owner(
    state: Any, request: Request, lease_id: str, *, caller: Caller | None = None
) -> None:
    """403 unless this caller may act on lease ``lease_id`` (see ``auth.require_owner``).

    An unknown id is left for the manager to answer with its usual 404, so the
    ownership check never turns "no such lease" into a different status for an
    admin. Besides an admin and the owning key, the holder's D55 proof
    (:func:`lease_holder_may_act`) is accepted, so a lease no live key owns --
    taken keyless or before 2.0.1, or by a key since revoked -- can still be
    released by the tenant that took it instead of holding its card until the
    idle TTL.

    D91 (8a): a non-admin caller that identifies as another holder -- it names
    another lease, or its ``X-SF-Client`` does not vouch for this holder -- is
    refused 403 before the key is consulted, whatever key it shares. That
    covers binding a load to the lease (body or query ``lease_id``), releasing
    and renewing it, and naming it in ``X-SF-Lease``.
    """
    lease = state.manager.leases.get(lease_id)
    if lease is None or lease_holder_may_act(request, state, lease):
        return
    who = caller if caller is not None else caller_of(request, state)
    if not is_admin_caller(request, state.config):
        try:
            standing = list(state.manager.leases.all())
        except Exception:  # noqa: BLE001 - a stub book
            standing = []
        if names_other_holder(who, lease, standing):
            raise AuthError(
                f"lease {lease_id} is held by {lease.holder!r}, and this caller identifies as "
                f"someone else ("
                + (f"X-SF-Client {who.client!r}" if who.client else f"lease {who.lease_ids}")
                + "). A shared API key does not make one holder another (D91): send the "
                "holder's own X-SF-Client, or act on your own lease.",
                code="permission_denied",
                status_code=403,
                details={"lease_id": lease_id, "holder": lease.holder},
            )
    require_owner(request, lease.holder_key, f"lease {lease_id}")


@lease_router.delete("/leases/{lease_id}")
async def release_lease(
    lease_id: str,
    request: Request,
    unload: bool = Query(
        True,
        description=(
            "Unload the models the lease names once it is released (the default, F-2). "
            "false keeps them resident, the pre-D87 behaviour."
        ),
    ),
) -> dict[str, Any]:
    """Release a lease -- also how a holder answers a vacate request (D56).

    An ``admin`` caller may release any lease; an ``inference`` key only the
    one it took (``403 permission_denied`` otherwise, 2.0.1).

    The lease is the resource boundary (D87, lead decision F-2): the models it
    names -- the ones it was taken for, a resident copy the grant adopted, a
    model a ``lease_id`` load bound to it -- are unloaded with it and listed in
    ``unloaded``. ``?unload=false`` keeps them resident. A model serving a
    request, a pinned one, or one another lease names is never unloaded here;
    it is listed in ``kept`` with the reason.

    The lease's own instances (D91) always end with it, ``unload=false`` or not,
    busy or not: a request in flight on one ends with ``instance_released``
    (410, or an SSE error frame mid-stream), a later request naming its id is
    404 ``instance_not_found``. They are listed in ``instances_ended``.
    """
    state = _state(request)
    _require_lease_owner(state, request, lease_id)
    result = await state.manager.release_and_unload(lease_id, unload_owned=unload)
    return {
        "released": lease_view(result.lease, gpu_uuids=_lease_uuids(state)),
        "unloaded": list(result.unloaded),
        "kept": list(result.kept),
        # D91: the lease's own instances, which always end with it (unload=false
        # keeps named models resident, never an instance).
        "instances_ended": list(getattr(result, "instances_ended", []) or []),
    }


@lease_router.patch("/leases/{lease_id}")
async def renew_lease(
    lease_id: str, request: Request, body: dict[str, Any] = Body(...)
) -> dict[str, Any]:
    """Renew a lease the Kubernetes way: ``{"renew_time": <anything>}`` (D87).

    The canonical twin of ``POST /api/leases/{id}/touch``: the server stamps its
    OWN clock into ``renew_time`` whatever value was sent (a holder's clock
    neither shortens nor stretches its lease), and the idle TTL
    (``lease_duration_seconds``) runs from there. ``expected_remaining_s`` beside it
    says anew how long the holder will need (D116; ``null``: it does not know).
    Any other key is a 400 naming it. Same ownership
    rule as the release: an ``inference`` key renews only its own lease.
    """
    state = _state(request)
    if "renew_time" not in body:
        raise BadRequestError(
            'nothing to change: send {"renew_time": "<now>"} to renew this lease (the server '
            "stamps its own clock)",
            param="renew_time",
        )
    unknown = sorted(set(body) - {"renew_time", "expected_remaining_s"})
    if unknown:
        raise BadRequestError(
            f"PATCH /api/leases/{{id}} changes renew_time only; not changeable here: "
            f"{', '.join(unknown)}. Release the lease and take a new one to change anything else.",
            param=unknown[0],
        )
    left = body.get("expected_remaining_s")
    if left is not None and (isinstance(left, bool) or not isinstance(left, int | float)):
        raise BadRequestError("expected_remaining_s must be a number", param="expected_remaining_s")
    _require_lease_owner(state, request, lease_id)
    lease = state.manager.renew_lease(lease_id)
    if "expected_remaining_s" in body:
        lease = state.manager.leases.expect_end(lease_id, left)
    return {**lease_view(lease, gpu_uuids=_lease_uuids(state)), **_low_disks(state)}


@lease_router.post("/leases/{lease_id}/touch")
async def touch_lease(lease_id: str, request: Request, response: Response) -> dict[str, Any]:
    """Restart the idle clock -- for a holder outside this server that is still busy.

    Same ownership rule as the release: an ``inference`` key renews only its own lease.
    Deprecated alias (D87) of ``PATCH /api/leases/{id} {"renew_time": ...}``: the
    response carries ``Deprecation`` and ``Link: <docs/MIGRATION.md>;
    rel="deprecation"``; the route keeps working for the transition window.
    """
    state = _state(request)
    _require_lease_owner(state, request, lease_id)
    response.headers.update(deprecation_headers())
    lease = state.manager.touch_lease(lease_id)
    return {**lease_view(lease, gpu_uuids=_lease_uuids(state)), **_low_disks(state)}


router.include_router(lease_router)


# ---------------------------------------------------------------------------
# Tenants (D77): the programs that share this rig's cards
# ---------------------------------------------------------------------------


def _tenant_owner_gone(state: Any, record: Any) -> bool:
    """A registration whose registering key was revoked: any key may take it over."""
    owner = getattr(record, "owner", None)
    return bool(owner) and _owner_key_gone(state, str(owner))


def _tenants(state: Any) -> Any:
    registry = getattr(state, "tenants", None)
    if registry is None:
        # A state composed without one (older callers, some test harnesses):
        # an empty registry rather than a 500 on every status read.
        from studioforge.core.tenants import TenantRegistry

        registry = TenantRegistry(leases=getattr(getattr(state, "manager", None), "leases", None))
        state.tenants = registry
    return registry


def _tenant_views(state: Any, request: Request) -> list[dict[str, Any]]:
    try:
        reveal = is_admin_caller(request, state.config)
        return list(_tenants(state).views(reveal_urls=reveal))
    except Exception as exc:  # noqa: BLE001 - status must answer even when this cannot
        log.debug("tenant views failed", error=str(exc))
        return []


@router.get("/tenants")
async def list_tenants(request: Request) -> dict[str, Any]:
    """Every known tenant: the operator's declarations merged with self-registrations.

    Each row carries ``kind`` (``module`` = an optional add-on this server may
    ask to warm, ``tenant`` = anything else that leases cards here), ``family``
    (the ``holder_family`` its leases carry), ``registered`` and ``version``
    (from its own ``POST /api/tenants/register``), ``health`` (the last probe of
    its ``health_url``: ``healthy`` / ``unhealthy`` / ``unreachable`` /
    ``unpolled``), its standing ``leases`` and the ``devices`` they cover. The
    URLs themselves travel only to an admin caller (D32 as ``is_admin_caller``);
    everyone else sees ``*_registered`` and the health endpoint's ``host:port``.
    """
    state = _state(request)
    rows = _tenant_views(state, request)
    return {"tenants": rows, "count": len(rows), "protocol": "vt.1"}


@router.get("/tenants/{name}")
async def get_tenant(name: str, request: Request) -> dict[str, Any]:
    state = _state(request)
    registry = _tenants(state)
    return registry.view(registry.require(name), reveal_urls=is_admin_caller(request, state.config))


@router.post("/tenants/register")
async def register_tenant(
    request: Request,
    name: str = Body(...),
    family: str | None = Body(None),
    kind: str = Body("tenant"),
    version: str | None = Body(None),
    protocol: str | None = Body(None),
    health_url: str | None = Body(None),
    status_url: str | None = Body(None),
    warm_url: str | None = Body(None),
    vacate_url: str | None = Body(None),
    default_priority: int = Body(3),
    capabilities: list[str] | None = Body(None),
    notes: str = Body(""),
) -> dict[str, Any]:
    """A tenant announces itself (D77). Re-sent at every boot; idempotent.

    Same gate as ``POST /api/leases`` (D32): this machine, the MCP PIN, or a
    key -- an ``inference`` key is enough (2.0.1), and the registration is then
    bound to it: another non-admin key may not refresh or deregister it.
    ``name`` is the registry key and should be the tenant's ``holder_family``
    (lower-case); a name the operator declared in ``tenants.registry`` keeps
    its declared ``kind``/``family``/``notes`` and takes the URLs sent here.
    Every URL must be loopback, a tailnet address or a host in
    ``tenants.allowed_hosts`` (``400 tenant_url_refused`` otherwise);
    ``health_url`` is then polled every ``tenants.health_interval_s``.
    ``protocol`` may be sent and must be ``vt.1``. StudioForge never starts or
    stops the registrant (D79); registering says "I exist, here is where to
    look", nothing more. The reply is the row as stored, URLs included.
    """
    state = _state(request)
    peer = str(getattr(getattr(request, "client", None), "host", None) or "") or None
    payload: dict[str, Any] = {
        "name": name,
        "family": family,
        "kind": kind,
        "version": version,
        "protocol": protocol,
        "health_url": health_url,
        "status_url": status_url,
        "warm_url": warm_url,
        "vacate_url": vacate_url,
        "default_priority": default_priority,
        "capabilities": capabilities or [],
        "notes": notes,
    }
    registry = _tenants(state)
    owner = key_owner_of(request)
    existing = registry.get(str(name).strip().lower())
    if existing is not None and existing.registered and not _tenant_owner_gone(state, existing):
        # Re-registering is the normal boot path -- for the key that registered.
        # A different inference key may not take over (and re-point the URLs of)
        # a live registration (2.0.1) -- unless the key that registered it has
        # since been revoked (a tenant that rotated its key re-registers).
        require_owner(request, existing.owner, f"tenant {existing.name!r}")
    record = registry.register(payload, peer=peer, owner=owner)
    return registry.view(record, reveal_urls=True)


@router.delete("/tenants/{name}")
async def deregister_tenant(name: str, request: Request) -> dict[str, Any]:
    """The tenant says goodbye. A row the operator declared stays, unregistered."""
    state = _state(request)
    registry = _tenants(state)
    existing = registry.require(name)
    if not _tenant_owner_gone(state, existing):
        require_owner(request, existing.owner, f"tenant {name!r}")
    record = registry.deregister(name)
    return {"deregistered": registry.view(record, reveal_urls=True)}


@router.post("/tenants/{name}/warm")
async def warm_tenant(name: str, request: Request) -> dict[str, Any]:
    """Ask a ``module`` to warm up, by relaying one POST to its ``warm_url``.

    The module decides what that means (load its models, open its session) and
    answers; this returns its status and a bounded summary of its JSON body.
    A tenant that is not a module, or registered no ``warm_url``, is a 400
    ``tenant_not_warmable``; a module that does not answer 2xx is a 502
    ``tenant_unreachable``. Nothing is launched: a module that is not running
    is unreachable, and starting it is the operator's (D79).
    """
    state = _state(request)
    registry = _tenants(state)
    client_label = (request.headers.get("x-sf-client") or "").strip() or "studioforge"
    return await registry.warm(name, requested_by=client_label)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


@router.get("/models")
async def list_models(
    request: Request,
    include_ephemeral: bool = Query(
        False,
        description="Also list the instances leases created (<model>:<n>, <model>@<tag>; D91).",
    ),
    tag: list[str] | None = Query(
        None, description="Only models with this tag; repeat it, or use commas, for several."
    ),
) -> dict[str, Any]:
    """The whole library, each row's saved record plus what it is doing now.

    Additive per-row keys on top of the stored ``ModelRecord``: ``loaded`` /
    ``state`` / ``port`` (is there a child, and where), ``ttl_remaining_s`` and
    ``effective_ttl_s`` (0 means pinned), ``active_requests`` and
    ``last_tokens_per_second``, and ``priority`` -- the tier this model would
    load at right now (D46/D48): the running instance if there is one, else the
    in-memory memo of what clients have been asking for, else the saved
    ``settings.priority``, else background.

    ``priority`` and ``effective_ttl_s`` share a caveat: both are **soft
    answers** about the *next* load, not promises. A request may still name its
    own tier, and a tier that outranks the standing one wins.

    ``effective`` (D54) is the opposite kind of answer: the launch settings a
    *running* child was really started with -- prompt cache, continuous
    batching, KV pool shape, slots -- parsed from its argv with the engine's
    defaults filled in. ``null`` for anything not loaded.

    ``arch_supported`` (D66): whether the llama.cpp build that would serve the
    next load (the model's ``engine_tag`` pin, else the active build) can load
    its architecture -- ``false`` with a short ``arch_note``, ``engine_supported:
    false`` and the full ``unsupported_reason`` when it certainly cannot, ``null``
    when that cannot be told. Every load of a ``false`` model is refused ``400
    unsupported_architecture``. ``last_load_failure`` (``{at, code, message,
    engine_tag}``) is the last launch of the model that died, until one works:
    the failed child is gone, so ``state`` alone would just say ``stopped``.

    ``file_integrity`` (D93): one ``{file, role, sha256, verified, revision}``
    per file a load reads, from the completed download row of that path --
    ``null`` values for a file this server did not download.

    ``gpu_bytes`` / ``cpu_bytes`` (D94): the weight bytes a load puts on GPUs
    and the bytes llama.cpp keeps in host memory (the per-layer n-gram /
    token-embedding lookup table, D73), from the GGUF tensor table. They sum to
    ``size_bytes``; ``mmproj_bytes`` and the KV cache are separate.

    ``tags`` / ``note`` (D100): the owner's own, from ``/api/models/{id}/notes``;
    ``?tag=`` keeps the rows that have every tag named.
    """
    state = _state(request)
    from studioforge.api.app import wait_for_boot
    from studioforge.core.downloader import completed_download_index, file_integrity
    from studioforge.core.model_notes import ModelNote, ModelNotes, has_tags, parse_tag_filter
    from studioforge.core.planner import resident_weight_bytes

    wanted_tags = parse_tag_filter(tag)

    await wait_for_boot(state, timeout_s=60.0, scan_only=True)  # D33: not an empty list mid-boot
    loaded = {i.model_id: i for i in state.supervisor.list()}
    records = list(
        state.registry.all(include_ephemeral=True) if include_ephemeral else state.registry.all()
    )
    # D66: can the build that would serve each model load its architecture, and
    # did its last launch die? One lookup per build for the whole list.
    arch_memo: dict[Any, Any] = {}
    # D93: one read of the completed download rows for the whole list.
    integrity_index: dict[str, Any] = {}
    db = getattr(state, "db", None)
    if db is not None:
        try:
            integrity_index = await asyncio.to_thread(
                completed_download_index, db, state.config.model_dirs()
            )
        except Exception as exc:  # noqa: BLE001 - a listing never fails on integrity
            log.debug("models.integrity_unavailable", error=str(exc))
    notes: dict[str, ModelNote] = {}
    if db is not None:
        try:
            notes = await asyncio.to_thread(ModelNotes(db).all)
        except Exception as exc:  # noqa: BLE001 - nor on a note
            log.warning("models.notes_unavailable", error=str(exc))
    if wanted_tags:
        records = [r for r in records if has_tags(notes.get(r.id), wanted_tags)]
    # Off the loop: for a file that moved since its download this asks the disk.
    integrity = await asyncio.to_thread(
        lambda: {record.id: file_integrity(record, integrity_index) for record in records}
    )
    models = []
    for record in records:
        # Preset-only virtual models serve from their base's instance; report
        # them loaded whenever the base is.
        serving = state.manager.serving_record(record)
        instance = loaded.get(serving.id)
        try:
            support = state.manager.load_support_fields(record, memo=arch_memo)
        except Exception:  # noqa: BLE001 - a listing never fails on a verdict
            support = {"arch_supported": None}
        models.append(
            {
                **record.model_dump(mode="json"),
                "loaded": instance is not None,
                "state": instance.state if instance else "stopped",
                "port": instance.port if instance else None,
                "ttl_remaining_s": instance.ttl_remaining_s if instance else None,
                "effective_ttl_s": state.manager.ttl_for(record),
                # The soft "what tier would the next load use" answer -- see
                # the docstring. The serving record this loop already resolved
                # is passed in, so the accessor does not repeat that registry
                # lookup on the way to the same answer.
                "priority": state.manager.effective_priority_for(serving),
                "active_requests": instance.active_requests if instance else 0,
                "last_tokens_per_second": (instance.last_tokens_per_second if instance else None),
                # What the running child was REALLY launched with (D54), so a
                # `null` in `settings` on the same row is never read as "off".
                # Null when not loaded: there is no argv to be honest about.
                "effective": (
                    instance.effective.model_dump(mode="json")
                    if instance is not None and instance.effective is not None
                    else None
                ),
                "file_integrity": integrity[record.id],
                # D100: the owner's own words, not the model gate's derived tags.
                "tags": list(notes[record.id].tags) if record.id in notes else [],
                "note": notes[record.id].note if record.id in notes else "",
                # D94: gpu_bytes / cpu_bytes -- size a placement from these,
                # not size_bytes (host-resident lookup tables never reach a GPU).
                **resident_weight_bytes(record),
                **support,
            }
        )
    return {"models": models, "count": len(models)}


@router.get("/catalog")
async def catalog(
    request: Request,
    refresh: bool = Query(False, description="Rebuild instead of serving the short cache"),
    model: str | None = Query(None, description="Restrict to one model id or alias"),
    compact: bool = Query(False, description="Keep only each model's recommended row"),
) -> dict[str, Any]:
    """Every model with its loading options, newest download first.

    One call answers "what can I run, at what context, how fast, and how many
    at once" for the whole library. Each option row carries a ``load_args``
    object that ``POST /api/models/{id}/load`` (and the MCP ``load_model``
    tool) accept verbatim.

    Built off the event loop: a full catalog walks the planner once per model
    per context tier, which is pure arithmetic but enough of it to stall a
    stream if it ran inline.
    """
    state = _state(request)
    return await run_in_threadpool(
        state.manager.catalog, model=model, compact=compact, refresh=refresh
    )


# Deliberately "/model-gate" and NOT "/models/gate": every other per-model route
# is "/models/{model_id:path}/...", and a :path converter is greedy enough that a
# literal sibling under the same prefix is a standing invitation to shadowing
# bugs the day someone adds a model whose id starts with "gate/". A hyphenated
# sibling of /models cannot collide with anything.
@router.get("/model-gate")
async def model_gate(
    request: Request,
    min_params: str | None = Query(
        None, description="Size bar in billions: 20, '20b', '500m', '0.5b'"
    ),
    vision: bool = Query(False, description="Require image input"),
    audio: bool = Query(False, description="Require audio input"),
    tools: bool = Query(False, description="Require tool calling"),
    thinking: bool = Query(False, description="Require a reasoning/thinking mode"),
    uncensored: bool = Query(False, description="Require an uncensored/abliterated model"),
    tags: str | None = Query(
        None, description="Comma-separated extra tags, e.g. 'coding,roleplay,vietnamese'"
    ),
) -> dict[str, Any]:
    """Is a loaded model above this bar, and which one should I send work to? (D52)

    The routing question an agent asks *before* it decides between three
    options: send this task to the local ``/v1`` API, spend 40 seconds loading
    something bigger, or pay a cloud provider. The operator usually has
    something loaded and most loaded models can do most jobs, so "is what is
    already resident good enough" is the cheap question that avoids the other
    two -- but only if it can be asked in one call.

    The answer therefore carries the **model id**, not just a yes: a caller told
    "yes, something qualifies" would still have to fetch ``/v1/models`` and
    guess which of three resident models was meant. ``model`` goes straight into
    the next ``/v1/chat/completions`` request. ``instances`` shows the working
    for every resident model, and on a "no" ``reason`` names the gap and
    ``hint`` points at the fix.

    ``vision``/``audio``/``tools``/``thinking``/``uncensored`` are sugar for the
    ``tags`` list -- every one of them lands in the same requirement set -- and
    ``tags`` itself is free-form, so a caller can ask for something nobody
    anticipated and get a truthful "yes" or "unknown" without a server change.

    Read-only, and therefore **not** behind the D32 admin gate: that gate is
    ``auth.is_admin_mutation``, which returns False for any verb outside
    ``{POST, PUT, PATCH, DELETE}``, so a GET is open by construction and this
    route needs no entry in any admin list. That is correct here -- routing
    decisions are exactly what LAN clients are supposed to make, and this
    endpoint reveals no more than ``GET /api/models`` already does.
    """
    state = _state(request)
    try:
        min_params_b = parse_min_params(min_params)
    except ValueError as exc:
        raise BadRequestError(str(exc), param="min_params") from exc

    sugar = {
        "vision": vision,
        "audio": audio,
        "tools": tools,
        "thinking": thinking,
        "uncensored": uncensored,
    }
    try:
        requested = parse_tags(tags, extra=[name for name, on in sugar.items() if on])
    except ValueError as exc:
        raise BadRequestError(str(exc), param="tags") from exc

    return await gate_answer(
        GateRequirement(min_params_b=min_params_b, tags=requested),
        registry=state.registry,
        supervisor=state.supervisor,
        introspect=state.manager.introspect,
    )


@router.post("/models/scan")
async def scan_models(request: Request, force: bool = Query(False)) -> dict[str, Any]:
    state = _state(request)
    # Off the event loop: scanning parses GGUF headers and stats every file in
    # the library, which would otherwise stall in-flight requests and streams.
    result = await asyncio.to_thread(state.registry.scan, force=force)
    return {
        "added": result.added,
        "removed": result.removed,
        "unchanged": result.unchanged,
        # Models kept from the previous scan because this one could not parse
        # them but the file is still there. A transient read error must not make
        # a model disappear from a client's list.
        "stale": list(getattr(result, "stale", []) or []),
        "errors": [{"path": p, "error": e} for p, e in result.errors],
        "duration_s": round(result.duration_s, 3),
    }


@router.get("/models/{model_id:path}/introspect")
async def introspect(model_id: str, request: Request) -> dict[str, Any]:
    """Real running settings from llama-server's own /props and /slots."""
    state = _state(request)
    record = state.registry.resolve(model_id)
    if record is None:
        raise ModelNotFoundError(model_id, known=state.registry.known_ids())
    return await state.manager.introspect(record.id)


@router.get("/models/{model_id:path}/plan")
async def plan(
    model_id: str,
    request: Request,
    ctx_size: int | None = Query(None),
    kv_cache_type: str | None = Query(None),
    kv_cache_type_v: str | None = Query(None),
    parallel: int | None = Query(None),
    devices: list[int] | None = Query(None),
    allowed_devices: list[int] | None = Query(None),
    priority: int | None = Query(None),
) -> dict[str, Any]:
    """The dry-run planner: what would happen if this model were loaded now.

    Nothing is loaded. The same planner that decides a real load answers
    against the GPUs as they stand, through the same one-shot ``devices`` /
    ``allowed_devices`` copies the load route makes (D36/D59) and at the tier
    the load would run at (``priority``, else the model's remembered tier).
    The GUI's live fit check and the MCP ``plan_load`` tool are this route.
    Repeat ``devices`` / ``allowed_devices`` per index
    (``?allowed_devices=2&allowed_devices=3``); sending both is a 400, as on
    the load route.

    **Units.** ``estimate_mb`` is the estimate breakdown in MiB (1024 * 1024
    bytes) -- its keys keep the terms' ``*_bytes`` names, the values are MiB --
    and is unchanged for existing clients. ``estimate_bytes`` is the same
    breakdown in bytes, like ``per_gpu_bytes`` and ``shortfall_bytes``; prefer
    it (D64).
    """
    state = _state(request)
    return state.manager.plan_preview(
        model_id,
        ctx_size=ctx_size,
        kv_cache_type=kv_cache_type,
        kv_cache_type_v=kv_cache_type_v,
        parallel=parallel,
        devices=devices,
        allowed_devices=allowed_devices,
        priority=priority,
    )


@router.get("/models/{model_id:path}/plan-recommended")
async def plan_recommended(
    model_id: str,
    request: Request,
    ctx_size: int = Query(..., description="Tokens per slot, exactly -- as on load-recommended."),
    prefer_mode: str | None = Query(None),
    kv_min: str | None = Query(
        None, description="Lowest KV cache quality to accept: 'f16', 'q8_0' or 'q4_0'."
    ),
    max_slots: int | None = Query(None, description="Ceiling on the slot count (>= 1)."),
    allowed_devices: list[int] | None = Query(
        None, description="The CUDA indices the walk may use; repeat per index."
    ),
    priority: int | None = Query(
        None, description="Load tier: 1 active chat, 2 dispatched agent, 3 (or omitted) background."
    ),
    min_slots: int | None = Query(
        None, description="The fewest slots this load may have (>= 1, <= max_slots)."
    ),
    kv_unified: bool | None = Query(
        None,
        description=(
            "true: the slots share ONE KV pool of ctx_size tokens. Omitted or false: "
            "ctx_size per slot."
        ),
    ),
    lease_id: str | None = Query(
        None,
        description=(
            "Answer for the load bound to this standing lease: the walk offers its cards "
            "alone (B.6). Nothing is bound by the dry run."
        ),
    ),
) -> dict[str, Any]:
    """The dry run of ``POST /api/models/{id}/load-recommended`` (D64).

    What that call would do right now, without doing it: nothing is loaded,
    evicted, leased, held, re-tiered or persisted. It takes the same inputs
    (``ctx_size``, ``prefer_mode``, ``kv_min``, ``max_slots``, ``min_slots``,
    ``kv_unified``, ``allowed_devices`` repeated per index, ``priority``;
    ``persist`` has no meaning for a dry run) and refuses a bad one with the
    same 400. A fit also reports ``kv_unified``, ``ctx_per_slot`` and
    ``ctx_total`` -- all equal to ``ctx_size`` for a shared pool (D72).

    **It is the same decision, not a model of it.** The real call and this
    route run one function -- the mode walk, leases included -- so the answer
    cannot drift from what the load would choose. That is the point: on
    2026-09-12 two paths answered one question two ways and chat was down for
    seven minutes.

    A separate route rather than ``?recommended=true`` on ``/plan``, because
    the two answer different questions with different inputs and shapes:
    ``/plan`` is a dry run of ``/load`` (one planner call, the D14 ladder);
    this is a dry run of the strict-context mode walk.

    Always **200**. ``fits: true`` carries ``mode``, ``devices``, ``ctx_size``,
    ``kv_cache_type`` / ``kv_cache_type_v``, ``parallel``, ``evict_model_ids``,
    ``notes`` (a lease the walk routed around is named there, with its holder
    and how it ends), ``lease_skipped_modes``, ``placement_tier`` and
    ``estimate_bytes`` (bytes, every term plus ``total``); ``already_loaded``
    says the call would return the resident unchanged. ``fits: false`` carries
    ``status_code`` and ``error`` -- exactly the body the real call would answer
    with -- plus ``code``, ``retry_after_s``, ``shortfall_bytes``,
    ``largest_term`` and ``max_ctx_that_fits`` lifted to the top. ``modes``
    lists every mode tried either way.

    Not previewed: the D46 ``priority_hold`` 503 (a transient admission wait,
    not a placement decision). The D51 observed correction IS (D88): the walk
    reads the same history the load applies, and a fit reports how much room
    it leaves -- ``needs_bytes``, ``usable_bytes``, ``margin_bytes``,
    ``observed_applied``, ``max_parallel_that_fits`` and ``alternatives``
    (every slot count up to the first that does not fit, with its margin).
    Same auth as ``/plan``: a GET, ungated.
    """
    state = _state(request)
    return await state.manager.plan_recommended(
        model_id,
        int(ctx_size),
        prefer_modes=[prefer_mode] if prefer_mode else None,
        kv_min=kv_min,
        max_slots=max_slots,
        allowed_devices=allowed_devices,
        priority=priority,
        min_slots=min_slots,
        kv_unified=kv_unified,
        # Only when sent: a dry run without a lease forwards exactly what it did.
        **({"lease_id": lease_id} if lease_id else {}),
    )


@router.get("/models/{model_id:path}/options")
async def model_options(
    model_id: str, request: Request, refresh: bool = Query(False)
) -> dict[str, Any]:
    """Every loading option for one model -- the MCP ``model_options`` table, over REST.

    Read-only capacity math (context/KV matrices, per-placement fit, the
    ``load_args`` recipes), previously reachable only through the MCP plane --
    so a planning agent without MCP credentials had to *estimate* the very
    numbers this server computes exactly. GET, ungated, like every other
    read surface.
    """
    state = _state(request)
    catalog = await run_in_threadpool(
        state.manager.catalog, model=model_id, compact=False, refresh=refresh
    )
    entries = catalog["models"]
    if not entries:
        raise ModelNotFoundError(model_id, known=state.registry.known_ids())
    return {"catalog_hint": catalog["catalog_hint"], "model": entries[0]}


@router.get("/models/{model_id:path}/profiles")
async def placement_profiles(model_id: str, request: Request) -> dict[str, Any]:
    """Best achievable load per hardware mode, so an agent can pick one.

    Saves OpenClaw from probing context sizes by trial and error: one call says
    what this model can do on the 5090 pair, on the 3090 pair, and on the whole
    rig, with the KV cache type each choice implies.
    """
    state = _state(request)
    return await run_in_threadpool(state.manager.placement_profiles, model_id)


@router.post("/models/{model_id:path}/load")
async def load_model(
    model_id: str,
    request: Request,
    ctx_size: int | None = Body(None),
    kv_cache_type: str | None = Body(None),
    kv_cache_type_v: str | None = Body(None),
    parallel: int | None = Body(None),
    devices: list[int] | None = Body(None),
    allowed_devices: list[int] | None = Body(
        None,
        description=(
            "The CUDA indices the planner may choose among for this load only -- a bound, "
            "not a placement. Mutually exclusive with 'devices'. Never persisted, and it "
            "only ever narrows: a card a saved setting, an exclusion or a lease forbids "
            "stays forbidden."
        ),
    ),
    force: bool = Body(False),
    priority: int | None = Body(None),
    lease_id: str | None = Body(
        None,
        description=(
            "Bind this load to a standing lease you hold (B.6): the model joins the lease "
            "and loads onto its cards. Also accepted as ?lease_id=."
        ),
    ),
    lease_id_query: str | None = Query(None, alias="lease_id", include_in_schema=False),
    monitor: bool | MonitorSpec | list[FixAction] | None = Body(
        None,
        description=(
            "Opt this run into the live monitor (D95): true for checks and reports only, "
            "a list of fixes it may apply on its own (restart, drop_slots, drop_context, "
            "add_devices), or an object {interval_s, fixes, min_gen_tps, min_slots, "
            "min_ctx_per_slot}. Off unless sent; false turns it off."
        ),
    ),
) -> dict[str, Any]:
    """Load one model, optionally onto named GPUs.

    ``devices`` is a one-shot placement for this load only (D36) -- the
    catalog's per-hardware-mode ``load_args`` carry one -- and never touches the
    model's saved settings. A CUDA index this box does not have is a 400 naming
    the parameter, not a planner refusal that reads like a VRAM problem.

    ``allowed_devices`` is the other one-shot, and the distinction is the whole
    of D59: ``devices`` says *use exactly these cards, all of them* -- more than
    one becomes a split -- while ``allowed_devices`` says *choose among these*
    and leaves the ranking, the split and the arithmetic to the planner. A
    tenant that needs a load kept off the card ComfyUI renders on wants the
    second; forcing the first made it pick placements this server picks better.
    Sending both is a 400: one would have decided nothing.

    It **narrows and never widens**. The request's set is intersected with the
    model's saved ``settings.allowed_devices``; ``planner.excluded_devices`` and
    standing GPU leases (D43) still remove cards afterwards; and a saved
    ``settings.device_override`` still outranks every allow-list, so a request
    excluding a card the override names is a 400 rather than a silent placement
    onto exactly the card it asked to avoid. Nothing is persisted -- the next
    load without the field is the model's own business again. An empty list is a
    400, not a no-op: "every card except that one", computed to nothing, means
    *nowhere*, and treating it as *anywhere* would place the load on the one
    card the caller was avoiding. When the set is real but nothing in it fits,
    the answer is the ordinary honest 507 -- ``allowed_devices_unavailable``, or
    ``gpu_leased`` when a lease is why (D53).

    ``priority`` is the load's tier (D46): 1 the active chat model, 2 a
    dispatched agent, 3 (or omitted) background. A tier-1/2 load takes the
    fastest placement -- displacing idle worse-tier models from the cards it
    picks and reloading the recently active ones afterwards where they fit --
    jumps the load queue, and holds new worse-tier traffic off (503 +
    Retry-After) while it loads. The tier is remembered per model, so a JIT
    reload keeps it -- and since D48 a saved ``settings.priority`` is the floor
    that survives a restart.

    The mirror image: while a better-tier load holds the server, this route
    answers 503 with the code ``priority_hold`` (not the generic busy code),
    ``Retry-After`` and ``details.priority_hold`` naming the model being loaded
    and its tier. It is a wait, not a failure -- honour the header.

    ``lease_id`` (body, or ``?lease_id=``) binds the load to a standing lease
    (D87, B.6): the model is named in the lease -- so no other model's eviction
    ladder stops it and releasing the lease unloads it -- and the lease's cards
    are the placement (``devices`` may name a subset of them; a resident
    elsewhere is moved onto them). Only the lease's holder may bind to it: the
    key that took it, the holder's D55 proof, or an admin (403
    ``permission_denied`` otherwise); an unknown lease is 404
    ``lease_not_found``; a model another lease already names is 409
    ``lease_conflict``. The instance reports ``loaded_by: "api:/api/leases/<id>"``.
    """
    state = _state(request)
    lease = _bound_lease_id(state, request, lease_id, lease_id_query)
    route = f"api:/api/leases/{lease}" if lease else "api:/api/models/{id}/load"
    caller = request_caller(state, request, [lease] if lease else ())
    instance = await state.manager.load(
        model_id,
        ctx_size=ctx_size,
        kv_cache_type=kv_cache_type,
        kv_cache_type_v=kv_cache_type_v,
        parallel=parallel,
        devices=devices,
        allowed_devices=allowed_devices,
        force=force,
        source=attributed_source(route, client_of(request)),
        priority=priority,
        lease_id=lease,
        caller=caller,
        monitor=monitor,
    )
    body = instance.model_dump(mode="json")
    watched = state.manager.monitor.get(instance.model_id)
    if watched is not None:
        body["monitor"] = watched.summary()
    return body


# ---------------------------------------------------------------------------
# Live run monitor (D95)
# ---------------------------------------------------------------------------


def _monitor_target(state: Any, request: Request, model_id: str) -> str:
    """The serving id a monitor route means, ownership-checked like a load.

    A base id resolves to the caller's own instance the way an unload does; a
    leased model needs its lease's holder or an admin to change its monitor.
    """
    caller = request_caller(state, request)
    targeter = getattr(state.manager, "unload_target", None)
    target = targeter(model_id, caller) if targeter is not None else model_id
    lease = state.manager.leases.for_model(target)
    if lease is not None and request.method != "GET":
        _require_lease_owner(state, request, lease.id)
    return target


@router.get("/monitor")
async def monitor_list(request: Request) -> dict[str, Any]:
    """Every monitored run: its last check, issues, speed and verdict (D95).

    ``monitors`` holds one summary per model being monitored now; ``finished``
    the last runs that were unloaded (or switched off) while monitored, with
    their final report and any fixes applied -- the record of what each
    configuration really used and how fast it ran.
    """
    state = _state(request)
    runner = state.manager.monitor
    return {
        "enabled": bool(state.config.monitor.enabled),
        "interval_s": int(state.config.monitor.interval_s),
        "monitors": [s.summary() for s in runner.states.values()],
        "finished": list(runner.finished),
    }


@router.get("/models/{model_id:path}/monitor")
async def monitor_get(model_id: str, request: Request) -> dict[str, Any]:
    """One monitored run in full: spec, last report, issues, fixes and history (D95).

    The report compares the plan with what the child really holds, per card
    (``verdict``: ``ok`` / ``planner_under`` / ``planner_over``), says how many
    more slots or how much more context the free memory would hold
    (``could_add_slots``, ``could_raise_ctx_per_slot_to``), and gives the live
    speed: ``throughput.aggregate_tps`` is every stream together per wall-clock
    second, ``per_stream_tps`` what one request sees. 404 ``monitor_off`` when
    the model is not being monitored.
    """
    state = _state(request)
    target = _monitor_target(state, request, model_id)
    watched = state.manager.monitor.get(target)
    if watched is None:
        raise StudioForgeError(
            f"'{target}' is not being monitored; load it with monitor, or PUT this route",
            code="monitor_off",
            status_code=404,
        )
    return watched.view()


@router.put("/models/{model_id:path}/monitor")
async def monitor_put(
    model_id: str, request: Request, spec: MonitorSpec = Body(...)
) -> dict[str, Any]:
    """Start monitoring a loaded model, or change what its monitor may do (D95).

    The body is the same object a load's ``monitor`` takes. ``fixes`` names the
    actions the monitor may take **on its own** when the run is over-burdened
    (a card out of headroom: at once; generation collapsed: after
    ``monitor.strikes_to_fix`` checks): ``restart`` (same shape; only for slow
    generation with memory to spare, once per run), ``drop_slots``,
    ``drop_context``, ``add_devices``. A fix reloads the model and cuts its in-flight requests.
    ``{"enabled": false}`` turns monitoring off. 409 ``model_not_loaded`` when
    the model is not loaded.
    """
    state = _state(request)
    manager = state.manager
    target = _monitor_target(state, request, model_id)
    if not spec.enabled:
        manager.monitor.disable(target)
        return {"model_id": target, "enabled": False}
    if not state.config.monitor.enabled:
        raise BadRequestError(
            "the live monitor is switched off on this server (monitor.enabled: false)",
            param="enabled",
        )
    instance = manager.supervisor.get(target)
    if instance is None:
        raise StudioForgeError(
            f"'{target}' is not loaded", code="model_not_loaded", status_code=404
        )
    parsed = parse_monitor_spec(spec)
    assert parsed is not None
    return manager.monitor.enable(target, parsed).view()


@router.delete("/models/{model_id:path}/monitor")
async def monitor_delete(model_id: str, request: Request) -> dict[str, Any]:
    """Stop monitoring a model. Its final summary moves to ``GET /api/monitor``'s ``finished``."""
    state = _state(request)
    target = _monitor_target(state, request, model_id)
    return {"model_id": target, "was_enabled": state.manager.monitor.disable(target)}


@router.post("/models/{model_id:path}/monitor/check")
async def monitor_check(
    model_id: str,
    request: Request,
    allow_fix: bool = Body(False, embed=True),
) -> dict[str, Any]:
    """Run one check now and return it (report, issues, any fix) (D95).

    The live speed needs two ``/slots`` samples, so the first check of a run
    reports memory only. ``allow_fix`` (default false) lets this check apply an
    enabled fix too, as the scheduled check would.
    """
    state = _state(request)
    target = _monitor_target(state, request, model_id)
    if state.manager.monitor.get(target) is None:
        raise StudioForgeError(
            f"'{target}' is not being monitored", code="monitor_off", status_code=404
        )
    return await state.manager.monitor.check(target, allow_fix=allow_fix)


def request_caller(state: Any, request: Request, lease_ids: Any = ()) -> Caller:
    """The caller of a load or unload route, its named leases ownership-checked (D91).

    A lease named in ``X-SF-Lease`` decides which instance a base id means, so
    naming one is held to the same rule as binding to it (D80, D87): the key
    that took it, the holder's D55 proof, or an admin -- 403 otherwise. Routing
    an inference request needs no such proof (it changes nothing).
    """
    caller = caller_of(request, state, lease_ids=lease_ids)
    for lease_id in caller.lease_ids:
        _require_lease_owner(state, request, lease_id, caller=caller)
    return caller


async def unload_for_request(
    state: Any, request: Request, name: str, *, force: bool, source: str = "rest"
) -> tuple[str, bool]:
    """One unload rule for every route (D91, 8a): ``(the id taken down, whether it was up)``.

    The target is the caller's own instance when it names a base it holds a
    copy of; another holder's instance only on its exact id with an admin
    credential and ``force``. The D55 lease waiver is decided for THAT target by
    holder identity (:func:`may_unload_lease_held`), and ``force`` is only ever
    what the caller sent -- never derived from the waiver: without it, a
    lease-held model serving another client's requests is a 409
    ``instance_in_use`` naming them.
    """
    caller = request_caller(state, request)
    manager = state.manager
    targeter = getattr(manager, "unload_target", None)
    target = targeter(name, caller, force=force) if targeter is not None else name
    unloaded = await manager.unload(
        target,
        force=force,
        lease_ok=may_unload_lease_held(request, state, [target]),
        caller=caller,
        source=source,
        client=client_of(request),
        peer=_peer_host(request),
    )
    return target, bool(unloaded)


def _bound_lease_id(
    state: Any, request: Request, body_value: str | None, query_value: str | None
) -> str | None:
    """The ``lease_id`` a load route was given, ownership-checked (D87, B.6; D80).

    Accepted in the body or the query string; both, disagreeing, is a 400. The
    caller must be allowed to act on the lease the way a renew or a release
    is (:func:`_require_lease_owner`): binding a model to someone else's lease
    would put it on their cards and take it down with their release.
    """
    values = {v.strip() for v in (body_value, query_value) if v is not None and v.strip()}
    if len(values) > 1:
        raise BadRequestError(
            "lease_id was sent twice with different values (body and query); send one",
            param="lease_id",
        )
    if not values:
        return None
    lease_id = values.pop()
    _require_lease_owner(state, request, lease_id)
    return lease_id


@router.post("/models/{model_id:path}/load-recommended")
async def load_recommended(
    model_id: str,
    request: Request,
    ctx_size: int = Body(..., embed=True),
    prefer_mode: str | None = Body(None),
    kv_min: str | None = Body(
        None,
        description=(
            "Lowest KV cache quality to accept: 'f16', 'q8_0' or 'q4_0'. The window is "
            "refused rather than reached with a worse cache than this."
        ),
    ),
    priority: int | None = Body(
        None,
        description="Load tier: 1 active chat, 2 dispatched agent, 3 (or omitted) background.",
    ),
    max_slots: int | None = Body(
        None,
        description=(
            "Ceiling on the slot count this load may choose (>= 1). Omitted, the "
            "estimator's own recommendation stands."
        ),
    ),
    allowed_devices: list[int] | None = Body(
        None,
        description=(
            "The CUDA indices this walk may use, for this call only. The server still "
            "chooses among them and still refuses honestly when nothing fits. Never "
            "persisted, and it only ever narrows."
        ),
    ),
    persist: bool = Body(
        False,
        description=(
            "Write the resolved context, KV cache types, slot count and tier into the "
            "model's saved settings. Admin: needs server.api_key, a local caller or the "
            "MCP PIN."
        ),
    ),
    min_slots: int | None = Body(
        None,
        description=(
            "The fewest slots this load may have (>= 1, <= max_slots). The fit is judged "
            "at this count; a window it cannot reach is refused, never loaded short."
        ),
    ),
    kv_unified: bool | None = Body(
        None,
        description=(
            "true: the slots share ONE KV pool of ctx_size tokens -- each may use all of "
            "it, together they may not exceed it -- for the VRAM of one slot plus each "
            "extra slot's sliding window. Omitted or false: ctx_size per slot."
        ),
    ),
    lease_id: str | None = Body(
        None,
        description=(
            "Bind this load to a standing lease you hold (B.6): the model joins the lease "
            "and the walk offers the lease's cards alone. Also accepted as ?lease_id=."
        ),
    ),
    lease_id_query: str | None = Query(None, alias="lease_id", include_in_schema=False),
) -> dict[str, Any]:
    """Load at exactly ``ctx_size`` per slot; the server picks everything else.

    Name the model and the context you need. This walks the hardware modes in
    headline order, asks for that exact context per slot under the quality-first
    KV rule with the recommended slot count, and loads the first placement that
    fits -- evicting only idle models, never a busy one.

    **Strict about context, unlike every other load path.** A window that does
    not fit is a structured 507 naming, per mode, the largest context that would
    work and what is in the way, with ``retry_after_s`` when the cause is a
    model that is serving right now. Above the model's trained window it is a
    400 with the number that would be accepted.

    ``kv_min`` is the lowest KV cache quality this call will accept -- ``f16``,
    ``q8_0`` or ``q4_0``. It floors the quality-first ladder rather than
    steering it: a window that needs a worse cache than the floor is refused
    with the same structured 507, never quietly quantized to reach the number.
    Omitted, the whole ladder is available (and a q4_0 K cache is still never
    chosen automatically).

    ``max_slots`` caps the slot count for this load only. The estimator's
    answer is what a placement *could* sustain; a caller that knows it has
    three bots wanting one window each does not want the other five slots' KV
    cache priced into the fit. Must be >= 1 (400 naming the parameter
    otherwise). The cap applies before the descent loop, so the winning plan is
    really planned at the capped count rather than planned larger and launched
    smaller.

    ``allowed_devices`` bounds the walk to those CUDA indices, for this call
    only (D59). It is a bound, not a placement: the mode walk still chooses
    within it, still applies the quality-first KV rule, and still returns the
    same structured 507 when nothing in the set reaches the window. It is
    applied where ``planner.excluded_devices`` is -- to the card list the
    hardware modes are built from -- so the modes offered are the real ones over
    the permitted cards and ``prefer_mode`` names one of those; a mode outside
    the set is unreachable rather than merely unpreferred. Narrows only: it is
    intersected with the model's saved ``settings.allowed_devices``, contradicts
    a saved ``settings.device_override`` with a 400 rather than quietly
    overruling it, and never widens past a lease or an exclusion. An empty list
    is a 400. Nothing about it is persisted, ``persist: true`` included -- a
    placement is a one-shot load argument (D36), and so is a bound on one.

    ``persist`` writes the *resolved* profile -- context per slot, both KV
    cache types, the slot count and the tier -- into the model's saved settings
    once the load succeeds, so the next plain load (a JIT reload included)
    reproduces it. The trade: it freezes the KV ladder and the slot estimator
    for this model, which then stop responding to a changed machine; null those
    fields with ``PATCH /api/models/{id}/settings`` to hand the decision back.
    Devices are deliberately **not** persisted -- a placement is a one-shot
    load argument (D36). It is refused for a preset-only virtual model (the
    write would land on the base model and every persona sharing it -- call it
    on the base id instead) and while the model is being benchmarked; both are
    checked before the walk begins, so the 400 arrives with nothing loaded.
    Afterwards the write is best-effort: anything that refuses it once the load
    has succeeded -- a benchmark that started *during* the load, or the settings
    validation rejecting the resolved row (a resident whose slot count predates
    a ``max_parallel_cap`` lowered under it) -- leaves the load standing and
    skips only the write, with a warning in the server log.

    ``priority`` is the load's tier (D46): 1 the active chat model, 2 a
    dispatched agent, 3 (or omitted) background.

    ``min_slots`` and ``kv_unified`` shape the slots (D72). ``min_slots`` is a
    floor on the count the walk picks -- the fit, the KV cache type and any
    refusal are all judged at it, so a mode that reaches the window only with
    fewer slots is a 507 carrying ``max_ctx_that_fits`` and
    ``max_parallel_that_fits``, never a shorter load. ``kv_unified: true``
    makes ``ctx_size`` ONE shared pool: the child runs ``--parallel N
    --kv-unified --ctx-size ctx_size --no-cache-idle-slots``, every slot may
    use the whole pool, and VRAM is one slot's KV plus each extra slot's
    sliding window and recurrent state. ClawChat asks for ``min_slots: 2,
    max_slots: 2, kv_unified: true``: one slot for the chat, one for
    everything else, at the price of one. A resident is "already exactly
    that" only at or above the floor and, when the caller names a pool shape,
    in that shape. ``persist`` with ``kv_unified: true`` is a 400: the saved
    settings keep ``ctx_size`` per slot and cannot hold a shared pool.

    **Auth.** The route itself is ungated (residency is open, LM Studio
    parity), but ``persist: true`` writes settings -- the same box change
    ``PUT /settings`` is gated for (D32) -- so that field alone needs
    ``server.api_key``, a caller on this machine, or the MCP pairing PIN. The
    refusal is a 403 ``remote_admin_requires_credential`` and the same request
    without ``persist`` still loads.

    A load held off by a higher-tier load in flight is a 503 with code
    ``priority_hold``, ``Retry-After`` and ``details.priority_hold`` naming the
    holder -- distinct from the other 503s this route can return, so honour the
    header rather than retrying immediately.

    **Leases (D87).** A standing lease that names this model makes its cards the
    walk's only placement (unless the model saves a ``device_override``, which
    wins as on ``/load``): the holder's load lands on the cards it leased, not
    on the headline mode. ``lease_id`` (body or ``?lease_id=``) binds the load
    to a lease the caller holds, exactly as on ``/load`` (B.6): named in the
    lease, walked on its cards alone, ``loaded_by: "api:/api/leases/<id>"``.
    """
    state = _state(request)
    lease = _bound_lease_id(state, request, lease_id, lease_id_query)
    if persist:
        # The path-based D32 middleware cannot see a body field, and this one
        # writes settings that outlive the instance.
        require_admin_action(
            request,
            state.config,
            "persisting the resolved load profile to this model's saved settings",
        )
    instance = await state.manager.load_recommended(
        model_id,
        int(ctx_size),
        prefer_modes=[prefer_mode] if prefer_mode else None,
        kv_min=kv_min,
        max_slots=max_slots,
        allowed_devices=allowed_devices,
        persist=persist,
        source=attributed_source(
            f"api:/api/leases/{lease}" if lease else "api:/api/models/{id}/load-recommended",
            client_of(request),
        ),
        priority=priority,
        min_slots=min_slots,
        kv_unified=kv_unified,
        lease_id=lease,
        caller=request_caller(state, request, [lease] if lease else ()),
    )
    return instance.model_dump(mode="json")


@router.post("/models/{model_id:path}/unload")
async def unload_model(
    model_id: str,
    request: Request,
    body: dict[str, Any] | None = Body(None),
    force_query: bool | None = Query(None, alias="force", include_in_schema=False),
) -> dict[str, Any]:
    """Stop the child serving this model. Open, except against a GPU lease (D55).

    Logged with the caller (D70): the peer address, the ``X-SF-Client`` label
    and what the model was serving at that moment. This route does not
    drain -- requests in flight are cut -- and until D70 nothing recorded who
    had asked.

    **Whose instance (D91).** A base id from a caller holding its own instance
    of the model (by ``X-SF-Lease``, its ``X-SF-Client`` label against the
    lease's holder, or the key that took the lease) unloads THAT instance; the
    reply's ``unloaded_id`` names it. Another holder's instance is touched only
    on its exact id, with an admin credential and ``force: true`` (409
    ``instance_held`` otherwise). A model a lease holds that is serving another
    client's requests is a 409 ``instance_in_use`` naming them unless the body
    (or query) says ``force: true`` -- the lease waiver never implies it.
    """
    state = _state(request)
    force = bool((body or {}).get("force")) or bool(force_query)
    target, unloaded = await unload_for_request(state, request, model_id, force=force)
    return {"model_id": model_id, "unloaded": unloaded, "unloaded_id": target}


@router.post("/models/{model_id:path}/test")
async def test_model(
    model_id: str,
    request: Request,
    prompt: str | None = Body(None),
    keep_loaded: bool = Body(False),
) -> dict[str, Any]:
    """One canned request through the model, on an otherwise idle server (D36).

    A cold model is loaded small (one slot, the default context) and unloaded
    again unless ``keep_loaded``. Refused with a 503 and ``retry_after_s`` while
    anything is serving, loading or benchmarking, and while another test runs.
    """
    state = _state(request)
    return await state.manager.test_model(model_id, prompt, keep_loaded=keep_loaded)


@router.get("/model-defaults")
async def list_model_defaults(request: Request) -> dict[str, Any]:
    """The curated launch defaults, the models here each is for, and which are verified (D115).

    ``verified``: a benchmark with exactly these settings finished on this machine.
    """
    return await asyncio.to_thread(model_defaults.listing, _state(request))


@router.put("/model-defaults")
async def put_model_default(
    request: Request, payload: dict[str, Any] = Body(...)
) -> dict[str, Any]:
    """Add a default, or replace the one with the same ``match``.

    Body: ``match`` (a model id, or a pattern with ``*``), ``cards`` (``"2x RTX 5090"``: only on
    these; empty = any), ``preferred`` (the one to start with, of several), ``settings`` (the
    per-model settings fields to start with), ``source`` (where the maker's recommended values were
    read, normally the model card's address) and an optional ``note``. Use the maker's values
    wherever the maker gives one, and say in ``note`` why one differs. Models without saved settings
    of their own launch with it from their next load; saved settings always win.
    """
    match, settings = payload.get("match"), payload.get("settings")
    if not isinstance(match, str):
        raise BadRequestError("'match' must be a model id or a pattern", param="match")
    if not isinstance(settings, dict):
        raise BadRequestError("'settings' must be an object", param="settings")
    source, note = str(payload.get("source") or ""), str(payload.get("note") or "")
    return await model_defaults.save_default(
        _state(request),
        match,
        settings,
        source,
        note,
        cards=str(payload.get("cards") or ""),
        preferred=bool(payload.get("preferred")),
    )


@router.delete("/model-defaults")
async def delete_model_default(
    request: Request, match: str = Query(...), cards: str = Query("")
) -> dict[str, Any]:
    """Forget a default that was added here."""
    return await model_defaults.delete_default(_state(request), match, cards)


@router.get("/models/{model_id:path}/default")
async def get_model_default(model_id: str, request: Request) -> dict[str, Any]:
    """One model against its defaults: in use, do they fit now, were they measured (D115)."""
    return await asyncio.to_thread(model_defaults.check, _state(request), model_id)


@router.post("/models/{model_id:path}/default/use")
async def use_model_default(
    model_id: str, request: Request, cards: str | None = Query(None)
) -> dict[str, Any]:
    """Follow a default from the next load, giving up the saved settings it names.

    ``cards`` chooses among several (``2x RTX 3090``); without it, the one it starts with.
    """
    return await model_defaults.use_default(_state(request), model_id, cards)


@router.post("/models/{model_id:path}/default/verify")
async def verify_model_default(
    model_id: str, request: Request, cards: str | None = Query(None)
) -> JSONResponse:
    """Measure a default: a benchmark on the cards it is for. Returns a job id."""
    return JSONResponse(await run_default_check(_state(request), model_id, cards), status_code=202)


async def run_default_check(state: Any, model_id: str, cards: str | None = None) -> dict[str, Any]:
    """Start the benchmark that verifies a model's default (D115). Saves no settings."""
    record = state.registry.resolve(model_id)
    if record is None:
        raise ModelNotFoundError(model_id, known=state.registry.known_ids())
    entry = model_defaults.pick(state, record, cards)
    where = entry.placement(state.registry.cards()) or {}
    settings = ModelSettings.model_validate({**entry.settings, **where})
    candidate = record.model_copy(update={"settings": settings})
    pair = model_defaults.parse_cards(entry.cards)
    allowed = set(where.get("allowed_devices") or ())
    ctx_size = settings.ctx_size or DEFAULT_CTX_SIZE
    split = settings.split_mode or "layer"
    fitting = [
        (mode, ok, why)
        for mode, ok, why in _benchmarker(state).modes_for(candidate, ctx_size=ctx_size)
        if (pair is None or (len(mode.devices) == pair[0] and set(mode.devices) <= allowed))
        and (len(mode.devices) == 1 or mode.split_mode == split)
    ]
    ready = [mode.key for mode, ok, _ in fitting if ok]
    if not ready:
        why = next((why for _, _, why in fitting if why), "no such cards here")
        raise BadRequestError(f"the default cannot run now: {why}", code="no_benchmark_modes")
    data = {"ctx_size": ctx_size, "modes": ready[:1]}
    return _start_benchmark(state, record, data, settings=settings)


@router.get("/models/{model_id:path}/settings")
async def get_settings(model_id: str, request: Request) -> dict[str, Any]:
    state = _state(request)
    record = state.registry.resolve(model_id)
    if record is None:
        raise ModelNotFoundError(model_id, known=state.registry.known_ids())
    return record.settings.model_dump(mode="json")


@router.put("/models/{model_id:path}/settings")
async def put_settings(
    model_id: str, request: Request, payload: dict[str, Any] = Body(...)
) -> dict[str, Any]:
    """Save per-model settings, validating expert flags against the engine.

    Validation happens here rather than at load time so an unknown flag is a
    save-time error the user sees immediately, not a mystery crash later.

    **This is a full-object REPLACE**: a field the payload omits is reset to
    its default, silently. That has already cost a deliberate
    ``reasoning_format`` once -- a client that means "change one field" wants
    ``PATCH`` below, and should only PUT a payload it first GETs and merges.

    ``priority`` saved here is the **standing default** a restart falls back to
    (D48); a tier this server session already remembers from an explicit load
    still outranks it until the next restart or the next explicitly tiered load.
    """
    state = _state(request)
    record = state.registry.resolve(model_id)
    if record is None:
        raise ModelNotFoundError(model_id, known=state.registry.known_ids())
    try:
        settings = ModelSettings.model_validate(payload)
    except Exception as exc:
        raise BadRequestError(f"invalid settings: {exc}") from exc
    return await _validated_settings_save(state, record, settings)


@router.patch("/models/{model_id:path}/settings")
async def patch_settings(
    model_id: str, request: Request, payload: dict[str, Any] = Body(...)
) -> dict[str, Any]:
    """Merge-patch per-model settings (RFC 7386): change ONLY the named fields.

    A present key is set, an explicit ``null`` clears that field, and an
    absent key is left byte-identical -- so ``{"ctx_size": 131072}`` touches
    nothing else. This exists because the full-object PUT punishes the natural
    call shape: sending only the field you mean to change silently nulls every
    other field, and the loss surfaces later as a different symptom (thinking
    leaking into ``content``, a model sprawling across cards). A key that is
    not a settings field is a 400 naming it, not an ignored no-op -- a typoed
    field that "worked" is the same failure class this verb exists to close.

    ``priority`` saved here is the **standing default** a restart falls back to
    (D48); a tier this server session already remembers from an explicit load
    still outranks it until the next restart or the next explicitly tiered load.
    """
    state = _state(request)
    record = state.registry.resolve(model_id)
    if record is None:
        raise ModelNotFoundError(model_id, known=state.registry.known_ids())
    current = record.settings.model_dump(mode="json")
    unknown = sorted(set(payload) - set(current))
    if unknown:
        raise BadRequestError(
            f"unknown settings field(s): {', '.join(unknown)}",
            param=unknown[0],
        )
    try:
        settings = ModelSettings.model_validate({**current, **payload})
    except Exception as exc:
        raise BadRequestError(f"invalid settings: {exc}") from exc
    return await _validated_settings_save(state, record, settings)


async def _validated_settings_save(state: Any, record: Any, settings: Any) -> dict[str, Any]:
    """The shared tail of PUT and PATCH: guards, expert-flag checks, save."""
    # A benchmark rewrites this record's settings per mode and restores them at
    # the end, so a save landing mid-run reaches SQLite and is then silently
    # reverted in memory -- the change appears to have worked and has not.
    benchmarker = getattr(state, "benchmarker", None)
    if benchmarker is not None and getattr(benchmarker, "benchmarking", None) == record.id:
        raise BadRequestError(
            f"{record.id} is being benchmarked right now; the run rewrites its "
            "settings and would overwrite this save. Wait for it to finish, or "
            "cancel it, then save again.",
            code="model_benchmarking",
            param="model",
        )

    if settings.extra_flags.strip():
        # The build that will read these flags: the pin, a rule, else the default.
        choice = getattr(getattr(state, "manager", None), "engine_choice", None)
        chosen = choice(record.model_copy(update={"settings": settings})) if choice else None
        tag = (
            settings.engine_tag
            or (chosen.resolved if chosen is not None else None)
            or state.config.engine.pinned_tag
        )
        errors = await state.engine_manager.validate_extra_flags(
            tag,
            settings.extra_flags,
            allow_partial_cpu_offload=settings.allow_partial_cpu_offload,
        )
        if errors:
            raise BadRequestError("extra_flags rejected: " + "; ".join(errors), param="extra_flags")

    if settings.draft_model_id:
        problems = _check_draft_compatibility(state, record, settings.draft_model_id)
        if problems:
            raise BadRequestError("; ".join(problems), param="draft_model_id")

    refuse_serving_flip_while_resident(state, record, settings)
    updated = state.registry.save_settings(record.id, settings)
    # A pin or ttl change must bite now, not at the next load.
    state.manager.refresh_ttl(updated.id)
    return updated.settings.model_dump(mode="json")


def _check_draft_compatibility(state: Any, record: Any, draft_id: str) -> list[str]:
    """Block obviously incompatible draft pairings; warn on uncertain ones.

    Speculative decoding requires the draft and target to share a tokenizer:
    a mismatched vocab produces garbage, and llama.cpp will not always refuse.
    """
    draft = state.registry.resolve(draft_id)
    if draft is None:
        return [f"draft model '{draft_id}' is not in the registry"]
    if draft.id == record.id:
        return ["a model cannot be its own draft model"]
    problems: list[str] = []
    target_meta, draft_meta = record.meta, draft.meta
    if target_meta is None or draft_meta is None:
        return problems
    if target_meta.n_vocab and draft_meta.n_vocab and target_meta.n_vocab != draft_meta.n_vocab:
        problems.append(
            f"vocab size mismatch: target '{record.id}' has {target_meta.n_vocab} tokens, "
            f"draft '{draft.id}' has {draft_meta.n_vocab}. Speculative decoding requires a "
            f"shared vocabulary."
        )
    elif (
        target_meta.tokenizer_model
        and draft_meta.tokenizer_model
        and target_meta.tokenizer_model != draft_meta.tokenizer_model
    ):
        log.warning(
            "draft tokenizer differs from target; pairing may be unreliable",
            model_id=record.id,
            draft_model_id=draft.id,
            target=target_meta.tokenizer_model,
            draft=draft_meta.tokenizer_model,
        )
    return problems


@router.post("/models/{model_id:path}/pin")
async def pin_model(
    model_id: str, request: Request, pinned: bool = Body(True, embed=True)
) -> dict[str, Any]:
    state = _state(request)
    updated, effective_ttl = state.manager.set_pinned(model_id, pinned)
    return {
        "model_id": updated.id,
        "pinned": updated.settings.pinned,
        "effective_ttl_s": effective_ttl,
    }


def _instance_holding(state: Any, model_id: str) -> str | None:
    """Id of any resident instance whose weights are *model_id*'s, else None.

    Walks every loaded instance and resolves it back to the record actually
    served, so a virtual model riding a base (or a base whose persona is
    loaded) is reported rather than missed.
    """
    if state.supervisor.get(model_id) is not None:
        return str(model_id)
    # ``list()`` -- the supervisor has no ``all()``; the old call raised
    # AttributeError, so DELETE on any model that was not itself loaded came
    # back as a 500 (and the guard never ran for the persona-on-base case it
    # was written for).
    for instance in state.supervisor.list():
        candidate = state.registry.resolve(instance.model_id)
        if candidate is None:
            continue
        try:
            serving = state.manager.serving_record(candidate)
        except Exception:  # noqa: BLE001 - display/guard only
            serving = candidate
        if str(serving.id) == str(model_id) or str(candidate.id) == str(model_id):
            return str(instance.model_id)
        # An own-server copy (``base@b``) opens the BASE's GGUF under its own
        # id: deleting the base would pull the file out from under it (A-5).
        if candidate.is_virtual and str(candidate.base_model_id) == str(model_id):
            return str(instance.model_id)
        # A child running speculative decoding has its draft model's GGUF open.
        if _drafts_with(state, candidate, model_id):
            return str(instance.model_id)
    return None


def _drafts_with(state: Any, record: Any, model_id: str) -> bool:
    """Whether ``record``'s saved settings name ``model_id`` (id or alias) as its draft."""
    draft = getattr(getattr(record, "settings", None), "draft_model_id", None)
    if not draft:
        return False
    resolved = state.registry.resolve(str(draft))
    return str(resolved.id if resolved is not None else draft) == str(model_id)


def _model_loaded_error(model_id: str, holder: str, action: str) -> BadRequestError:
    """409 ``model_loaded`` naming the resident instance that blocks *action*."""
    return BadRequestError(
        f"model '{model_id}' is loaded"
        + (f" (serving as '{holder}')" if holder != model_id else "")
        + f"; unload it before {action}",
        code="model_loaded",
        param="model",
        status_code=409,
        details={"model_id": model_id, "holder": holder},
    )


def refuse_serving_flip_while_resident(state: Any, record: Any, settings: Any) -> None:
    """A-18: refuse a settings save that would strand a resident own-server copy.

    A copy owns its instance only while its settings differ from the defaults
    (``serving_record``). Reverting them while that instance is resident would
    send every request to the base and leave the copy's child running, unreachable
    by its serving id until the TTL sweep. Unload first, then revert.
    """
    if not getattr(record, "is_virtual", False):
        return
    if state.supervisor.get(record.id) is None:
        return
    if state.manager.serving_record(record).id != record.id:
        return
    after = record.model_copy(update={"settings": settings})
    if state.manager.serving_record(after).id == record.id:
        return
    raise BadRequestError(
        f"model '{record.id}' is loaded on its own instance and these settings would "
        f"make it share '{record.base_model_id}'s; unload it before reverting its "
        "launch settings to the defaults",
        code="model_loaded",
        param="model",
        status_code=409,
        details={"model_id": record.id, "base_model_id": record.base_model_id},
    )


@router.delete("/models/{model_id:path}")
async def delete_model(
    model_id: str,
    request: Request,
    delete_files: bool = Query(False),
    confirm: bool = Query(False),
    force: bool = Query(
        False, description="Delete the files even though another model names this one as its draft"
    ),
) -> dict[str, Any]:
    state = _state(request)
    record = state.registry.resolve(model_id)
    if record is None:
        raise ModelNotFoundError(model_id, known=state.registry.known_ids())
    if delete_files and not confirm:
        raise BadRequestError(
            "deleting files requires confirm=true", param="confirm", code="confirmation_required"
        )
    # A virtual model with launch-time overrides gets its OWN instance that
    # opens the BASE model's GGUF. Checking only this id let a base be deleted
    # -- files and all -- while a child still had them open under a different
    # id. Refuse if anything resident resolves to these files.
    holder = _instance_holding(state, record.id)
    if holder is not None:
        raise _model_loaded_error(record.id, holder, "deleting")
    body = await delete_model_everywhere(state, record, delete_files=delete_files, force=force)
    if body["failed"]:
        raise BadRequestError(
            delete_failure_text(record.id, body),
            code="delete_incomplete",
            status_code=500,
            details=body,
        )
    return body


def refuse_delete_while_leased(state: Any, record: Any) -> None:
    """409 ``model_leased`` when a standing GPU lease names this model (or a copy of it).

    A lease is the promise that a model's cards -- and so its files -- belong
    to that work for now (D43). The "is it loaded" check above does not see a
    lease taken for a model that is between loads, which is exactly when a
    benchmark holder reloads it.
    """
    leases = getattr(getattr(state, "manager", None), "leases", None)
    if leases is None:
        return
    names = {record.id}
    for other in state.registry.all():
        if getattr(other, "base_model_id", None) == record.id:
            names.add(other.id)
    for lease in leases.all():
        held = names.intersection(getattr(lease, "model_ids", None) or [])
        if held:
            raise BadRequestError(
                f"model '{record.id}' is named by the GPU lease '{lease.id}' "
                f"(holder '{lease.holder}'); release the lease before deleting it",
                code="model_leased",
                param="model",
                status_code=409,
                details={
                    "model_id": record.id,
                    "lease_id": lease.id,
                    "holder": lease.holder,
                    "held": sorted(held),
                },
            )


def refuse_delete_while_downloading(state: Any, record: Any) -> None:
    """409 ``download_active`` when a live download writes this model's files.

    Live means queued, running or paused. The rows checked are the ones whose
    destination is one of the model's files, or another shard of the same set
    (shard 2 still arriving while shard 1 is already listed). Deleting under a
    running transfer would leave the transfer to publish a fresh file into the
    folder the delete just emptied, and report a model the operator removed.
    """
    downloader = getattr(state, "downloader", None)
    if downloader is None or getattr(record, "is_virtual", False):
        return
    paths = list(record.shards) if record.shards else [record.path]
    if record.mmproj_path is not None:
        paths.append(record.mmproj_path)
    rows = downloader.rows_writing(record.id, paths)
    if rows:
        groups = sorted({row["group_id"] for row in rows})
        raise BadRequestError(
            f"model '{record.id}' has {len(rows)} file(s) still being downloaded "
            f"(group {', '.join(groups)}); cancel the download or let it finish, then delete",
            code="download_active",
            param="model",
            status_code=409,
            details={"model_id": record.id, "downloads": rows},
        )


def refuse_delete_of_a_draft(state: Any, record: Any) -> None:
    """409 ``model_in_use`` when other models' saved settings draft with this one (D100).

    Their next load would fail on a file that is gone, and nothing would connect
    that failure to this delete.
    """
    users = sorted(
        str(other.id)
        for other in state.registry.all()
        if other.id != record.id and _drafts_with(state, other, record.id)
    )
    if users:
        raise BadRequestError(
            f"model '{record.id}' is the draft model of {', '.join(users)}; clear "
            "'draft_model_id' there first, or repeat the delete with force=true",
            code="model_in_use",
            param="model",
            status_code=409,
            details={"model_id": record.id, "draft_for": users},
        )


def delete_failure_text(model_id: str, body: dict[str, Any]) -> str:
    """What a delete with ``failed`` paths left behind, in one sentence."""
    failed = len(body["failed"])
    if not body["removed"]:
        return (
            f"model '{model_id}' was not deleted and is unchanged: {failed} path(s) could not "
            "be deleted; see error.studioforge.failed"
        )
    return (
        f"model '{model_id}' was removed from the registry but "
        f"{failed} path(s) could not be deleted; see error.studioforge.failed"
    )


def _not_there(paths: list[Any]) -> list[Any]:
    return [path for path in paths if not os.path.lexists(path)]


async def delete_model_everywhere(
    state: Any, record: Any, *, delete_files: bool, force: bool = False
) -> dict[str, Any]:
    """Registry entry, files, download debris and download rows, reported honestly.

    Shared by ``DELETE /api/models/{id}``, the MCP ``delete_model`` tool and the
    panel's Models tab, so every one of them refuses alike before anything is
    touched: 409 ``model_leased`` (:func:`refuse_delete_while_leased`) and, when
    files are to go, 409 ``download_active`` (:func:`refuse_delete_while_downloading`)
    and, unless ``force``, 409 ``model_in_use`` (:func:`refuse_delete_of_a_draft`).
    Virtual copies built on the model go with it and no rescan brings them back:
    ``virtual_models_removed`` names them.
    The "is it loaded" check stays with each caller, which words it its own way.
    ``removed`` keeps its old meaning for a dry run (the model's files, which a
    rescan will find again) and lists only what is really gone when files were
    deleted; ``failed`` lists every path that could not be removed and why.
    ``other_copy``, only when there is one, is the same model under another
    library folder: its settings, note and copies were kept for it.

    Our own hashing of these files is stopped first, in a thread: it lets go
    within one read, which on a slow drive is not something to wait for on the
    event loop. Everything is asked again afterwards, as a load may have started
    in between.
    """

    def refuse() -> None:
        refuse_delete_while_leased(state, record)
        if delete_files:
            refuse_delete_while_downloading(state, record)
            if not force and not getattr(record, "is_virtual", False):
                refuse_delete_of_a_draft(state, record)

    refuse()
    jobs = getattr(state, "verify_jobs", None)
    if delete_files and jobs is not None and not getattr(record, "is_virtual", False):
        await asyncio.to_thread(jobs.release, record.all_files)
        holder = _instance_holding(state, record.id)
        if holder is not None:
            raise _model_loaded_error(record.id, holder, "deleting")
        refuse()
    downloader = getattr(state, "downloader", None)
    keep = downloader.owns_part if delete_files and downloader is not None else None
    outcome = state.registry.delete_model_detailed(record.id, delete_files=delete_files, keep=keep)
    forgotten: list[str] = []
    if delete_files and downloader is not None and outcome.targets:
        gone = [p for p in outcome.targets if p in set(outcome.removed)]
        if gone:
            folders = state.config.model_dirs()
            if outcome.other_copy is not None:
                copies = {p: state.registry.copy_elsewhere(p) for p in gone}
                carry_hashes(
                    downloader.db, {old: new for old, new in copies.items() if new}, folders
                )
            gone += _not_there([p for p in record.all_files if p not in gone])
            gone += former_places(gone, folders)
        forgotten = downloader.forget_finished_rows(gone)
        if gone:
            forget_files(downloader.db, gone)
    removed = outcome.removed if delete_files else outcome.targets
    return {
        "model_id": record.id,
        "files_deleted": delete_files,
        "removed": [str(p) for p in removed],
        "failed": [{"path": str(path), "reason": reason} for path, reason in outcome.failed],
        "download_rows_removed": forgotten,
        # Only when there were any: the answer to an ordinary delete is relied on
        # byte for byte (tests/unit/test_upgrade_from_2_4_0.py).
        **({"virtual_models_removed": outcome.copies_removed} if outcome.copies_removed else {}),
        **({"other_copy": str(outcome.other_copy)} if outcome.other_copy is not None else {}),
    }


# ---------------------------------------------------------------------------
# Adapters and virtual models
# ---------------------------------------------------------------------------


@router.get("/adapters")
async def list_adapters(request: Request) -> dict[str, Any]:
    state = _state(request)
    return {"adapters": [a.model_dump(mode="json") for a in state.registry.adapters()]}


@router.post("/adapters/scan")
async def scan_adapters(request: Request) -> dict[str, Any]:
    state = _state(request)
    # Off the event loop for the same reason as /models/scan: this re-walks and
    # re-parses the whole library, which would stall in-flight streams.
    found = await asyncio.to_thread(state.registry.scan_adapters)
    return {"adapters": [a.model_dump(mode="json") for a in found], "count": len(found)}


def refuse_delete_of_a_used_adapter(state: Any, adapter_id: str, *, force: bool) -> None:
    """409 ``adapter_in_use``; see :func:`delete_adapter`."""
    users = [
        str(record.id)
        for record in state.registry.all(include_ephemeral=True)
        if any(a.adapter_id == adapter_id for a in record.settings.adapters)
    ]
    loaded = [model_id for model_id in users if state.supervisor.get(model_id) is not None]
    if loaded:
        why = f"applied to the loaded {', '.join(loaded)}; unload it first"
    elif users and not force:
        why = f"attached to {', '.join(users)}; detach it there first, or repeat with force=true"
    else:
        return
    raise BadRequestError(
        f"adapter '{adapter_id}' is {why}",
        code="adapter_in_use",
        param="adapter_id",
        status_code=409,
        details={"adapter_id": adapter_id, "used_by": users, "loaded": loaded},
    )


@router.delete("/adapters/{adapter_id:path}")
async def delete_adapter(
    adapter_id: str,
    request: Request,
    delete_file: bool = Query(False),
    confirm: bool = Query(False),
    force: bool = Query(False, description="Delete it even though saved settings attach it"),
) -> dict[str, Any]:
    """Forget a LoRA adapter, and with ``delete_file`` its GGUF too.

    409 ``adapter_in_use`` (D100) while a loaded model has it applied and,
    unless ``force=true``, while any model's saved settings attach it: that
    model would refuse to load afterwards.
    """
    state = _state(request)
    if delete_file and not confirm:
        raise BadRequestError("deleting files requires confirm=true", param="confirm")
    refuse_delete_of_a_used_adapter(state, adapter_id, force=force)
    state.registry.delete_adapter(adapter_id, delete_file=delete_file)
    return {"adapter_id": adapter_id, "deleted": True}


#: Request-time preset fields accepted at the top level of the create payload.
_PRESET_FIELDS = (
    "system_prompt",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repeat_penalty",
    "max_tokens",
)


@router.post("/virtual-models")
async def create_virtual_model(
    request: Request, payload: dict[str, Any] = Body(...)
) -> dict[str, Any]:
    """A named base + adapters + preset combination, selectable through the
    OpenAI API -- the Modelfile/persona experience.

    The OpenAI protocol has no LoRA, system-prompt or preset parameter, so a
    virtual model id is how a client picks all of them: by model name, with no
    client changes. ``system_prompt`` and the sampler defaults are applied per
    request by the gateway, so any number of such presets over one base share
    a single llama-server instance. ``ctx_size``/``kv_cache_type`` are
    launch-time overrides: they are stored as the virtual model's settings
    (the planner honours those) and cost the model its own instance.
    """
    state = _state(request)
    model_id = payload.get("id")
    base = payload.get("base_model_id")
    if not model_id or not base:
        raise BadRequestError("'id' and 'base_model_id' are required")
    attachments = []
    for item in payload.get("adapters") or []:
        try:
            attachments.append(AdapterAttachment.model_validate(item))
        except Exception as exc:
            raise BadRequestError(f"invalid adapter attachment: {exc}") from exc

    try:
        preset = VirtualPreset.model_validate({k: payload.get(k) for k in _PRESET_FIELDS})
    except Exception as exc:
        raise BadRequestError(f"invalid preset: {exc}", param="preset") from exc

    launch, ignored = _virtual_launch_fields(payload)
    settings = None
    if launch:
        try:
            settings = ModelSettings.model_validate(launch)
        except Exception as exc:
            raise BadRequestError(f"invalid settings: {exc}", param="settings") from exc
        await _check_virtual_launch_flags(state, str(base), settings)

    # Re-POSTing a virtual id replaces its adapters/preset/launch fields; the
    # child already running was started from the old ones (A-7).
    existing = state.registry.get(str(model_id).strip())
    if existing is not None and existing.is_virtual:
        holder = _instance_holding(state, existing.id)
        if holder is not None:
            raise _model_loaded_error(existing.id, holder, "re-creating it")

    record = state.registry.create_virtual_model(
        id=str(model_id),
        base_model_id=str(base),
        name=payload.get("name"),
        adapters=attachments,
        preset=None if preset.is_empty() else preset,
        settings=settings,
    )
    body = record.model_dump(mode="json")
    if ignored:
        # Additive: a field this route does not know is named, not swallowed.
        body["ignored_fields"] = ignored
        log.warning("virtual_models.ignored_fields", model_id=record.id, fields=ignored)
    return body


#: Keys of the create payload that are not launch settings.
_VIRTUAL_RESERVED = frozenset(
    {"id", "base_model_id", "name", "adapters", "settings", *_PRESET_FIELDS}
)


def _virtual_launch_fields(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Launch settings of a create payload: top-level fields and/or a ``settings`` object.

    Top-level keys win over the nested object. Keys that are neither reserved
    nor a ``ModelSettings`` field come back in the second element (reported,
    not applied). ``adapters`` is handled separately (attachments).
    """
    nested = payload.get("settings")
    if nested is not None and not isinstance(nested, dict):
        raise BadRequestError("'settings' must be an object", param="settings")
    known = set(ModelSettings.model_fields)
    launch: dict[str, Any] = dict(nested or {})
    ignored: list[str] = []
    for key, value in payload.items():
        if key in _VIRTUAL_RESERVED:
            continue
        if key in known:
            if value is not None:
                launch[key] = value
        else:
            ignored.append(key)
    unknown_nested = sorted(set(launch) - known)
    if unknown_nested:
        raise BadRequestError(
            f"unknown settings field(s): {', '.join(unknown_nested)}", param=unknown_nested[0]
        )
    return {k: v for k, v in launch.items() if v is not None}, sorted(ignored)


async def _check_virtual_launch_flags(state: Any, base_id: str, settings: Any) -> None:
    """The expert-flag and draft-pairing checks every settings save runs."""
    if settings.extra_flags.strip():
        tag = settings.engine_tag or state.config.engine.pinned_tag
        errors = await state.engine_manager.validate_extra_flags(
            tag,
            settings.extra_flags,
            allow_partial_cpu_offload=settings.allow_partial_cpu_offload,
        )
        if errors:
            raise BadRequestError("extra_flags rejected: " + "; ".join(errors), param="extra_flags")
    if settings.draft_model_id:
        base = state.registry.get(base_id)
        if base is not None:
            problems = _check_draft_compatibility(state, base, settings.draft_model_id)
            if problems:
                raise BadRequestError("; ".join(problems), param="draft_model_id")


@router.delete("/virtual-models/{model_id:path}")
async def delete_virtual_model(model_id: str, request: Request) -> dict[str, Any]:
    state = _state(request)
    record = state.registry.get(model_id)
    # Dropping the record of a running copy orphans its child (no record,
    # invisible to the pin reconciler): unload first (A-6).
    if record is not None and record.is_virtual and state.supervisor.get(record.id) is not None:
        raise _model_loaded_error(record.id, record.id, "deleting")
    state.registry.delete_virtual_model(model_id)
    return {"model_id": model_id, "deleted": True}


@router.post("/models/{model_id:path}/adapter-scales")
async def set_adapter_scales(
    model_id: str, request: Request, payload: dict[str, Any] = Body(...)
) -> dict[str, Any]:
    """Change LoRA scales on a running instance without a reload.

    llama-server exposes runtime adapter scaling, so a scale change on an
    already-loaded model is a POST rather than a multi-second reload.
    """
    state = _state(request)
    record = state.registry.resolve(model_id)
    if record is None:
        raise ModelNotFoundError(model_id, known=state.registry.known_ids())
    scales = payload.get("scales")
    if not isinstance(scales, list):
        raise BadRequestError("'scales' must be a list of {id, scale} objects", param="scales")
    ok = await state.supervisor.set_lora_scales(record.id, scales)
    return {"model_id": record.id, "applied": ok, "reload_required": not ok}


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


#: What an activation does *not* do, said in the response because this is the
#: single most-reported surprise about switching engines: a running
#: llama-server child holds its own binary open and keeps it until it is
#: replaced. Names the route that does the replacing so the answer to "and now
#: what?" is in the same payload.
ENGINE_ACTIVATE_NOTE = (
    "Loaded models are not disturbed: each llama-server child keeps the build it was "
    "launched with until it is reloaded. Call POST /api/restart/backend (Dashboard -> "
    "Restart engines) to move the resident models onto the newly activated build."
)


def _extra_flags_text(value: Any) -> str:
    """One flag string from either accepted shape (D49-11).

    Callers disagree about how a flag list travels: the GUI holds one editable
    string, while ``sfctl`` and most scripts hold an argv-shaped list. Refusing
    the list form produced a raw pydantic dump that never named the shape it
    wanted, so both are accepted here and a list is joined with spaces -- which
    is exactly how the saved ``settings.extra_flags`` string is split again.

    Raises:
        BadRequestError: 400 naming both accepted shapes.
    """
    shapes = (
        "'extra_flags' must be a string of flags (\"--foo 1 --bar\") or a list of "
        'strings (["--foo", "1", "--bar"])'
    )
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        # Named per element, because "got list" to someone who did send a list
        # is the same unhelpful answer the raw pydantic dump gave.
        for index, item in enumerate(value):
            if not isinstance(item, str):
                raise BadRequestError(
                    f"{shapes}; item {index} is {type(item).__name__}, not a string",
                    param="extra_flags",
                )
        return " ".join(value)
    raise BadRequestError(f"{shapes}; got {type(value).__name__}", param="extra_flags")


async def _flag_revalidation_sweep(state: Any, tag: str) -> list[dict[str, Any]]:
    """Every saved ``extra_flags`` re-checked against ``tag`` (D49-6).

    Saved flags are validated once, at save time, against whatever engine was
    current then -- and llama.cpp renames and removes flags between builds while
    llama-server ignores what it does not recognise. So a switch can silently
    drop a setting the operator believes is in force (the D2 failure). The sweep
    never blocks the switch: a stale flag is a warning, which is precisely why
    it has to be a loud one.
    """
    # A model that runs on another build (a pin, a rule: D98) is not affected.
    choice = getattr(getattr(state, "manager", None), "engine_choice", None)
    memo: dict[Any, Any] = {}
    records = [
        r for r in state.registry.all() if choice is None or choice(r, memo).tag in (None, tag)
    ]
    return list(await state.engine_manager.revalidate_extra_flags(tag, records))


@router.get("/engine")
async def engine_status(request: Request) -> dict[str, Any]:
    """The engine inventory: what is pinned, what is live, what is installed.

    ``drift`` is non-null when ``engine.pinned_tag`` and the actually-active
    build disagree -- ``active.json`` wins at load time, so a pin edited on its
    own (via ``PATCH /api/config``) changes nothing until something activates
    it, and before D49 that disagreement was a boot-time log line and nothing
    else. ``install_progress`` is the latest snapshot from an in-flight
    ``POST /api/engine/install`` (tag, phase, fraction, done/error) or ``null``
    when no install has run in this process; a ~600 MB download is otherwise a
    blind wait for the caller.

    ``update_channel`` and ``stable`` (D62) put upstream's stable channel beside
    the inventory: ``stable`` is ``{version, tag, published_at}`` from the
    manager's cached :meth:`~studioforge.core.engine.EngineManager.stable_release`
    (``null`` with ``stable_error`` saying why when it cannot be read) and
    ``stable_installed`` says whether that build is already under
    ``engines/``. The full recommendation -- which needs the newest build's
    asset probed as well -- is ``/api/capabilities?check_update=true``.
    """
    state = _state(request)
    manager = state.engine_manager
    active = manager.active()
    pinned = state.config.engine.pinned_tag
    active_tag = active.tag if active else None
    drift = {"pinned": pinned, "active": active_tag} if active_tag != pinned else None
    # Cached on the manager, so a timer polling this costs GitHub nothing between
    # refreshes; a manager without the method (a stub) reports null, not a 500.
    read_stable = getattr(manager, "stable_release", None)
    stable = await read_stable() if read_stable is not None else None
    stable_tag = str(stable.get("tag") or "") if isinstance(stable, dict) else ""
    return {
        "pinned_tag": pinned,
        "active": active.model_dump(mode="json") if active else None,
        "installed": [e.model_dump(mode="json") for e in manager.installed()],
        "drift": drift,
        # getattr, not attribute access: an engine manager that has never run an
        # install in this process reports nothing rather than making the status
        # card -- polled by the Dashboard on a timer -- fail.
        "install_progress": getattr(manager, "install_progress", None),
        "update_channel": state.config.engine.update_channel,
        "stable": stable,
        "stable_error": getattr(manager, "last_stable_error", None),
        "stable_installed": bool(stable_tag) and manager.get(stable_tag) is not None,
    }


@router.get("/engine/releases")
async def engine_releases(request: Request, limit: int = Query(20)) -> dict[str, Any]:
    """Installable llama.cpp builds, newest first.

    Upstream publishes build releases with GitHub's ``prerelease`` flag set, so
    the answer is filtered on asset eligibility rather than on that flag (D49-1);
    an empty list means no build carried an asset for this OS/arch/CUDA variant,
    not that no build exists.
    """
    state = _state(request)
    return {"releases": await state.engine_manager.list_releases(limit)}


@router.post("/engine/install")
async def engine_install(
    request: Request,
    tag: str = Body(...),
    force: bool = Body(False),
    activate: bool = Body(False),
) -> dict[str, Any]:
    """Download and unpack a llama.cpp build. Does not switch to it.

    **Behaviour change (D49-4).** Installing used to activate the new build as
    its last step, unconditionally -- which is how a failed smoke test could
    leave ``active.json`` pointing at the build that had just failed while the
    CLI printed "keeping <current>". Install and activate are now separate
    decisions: this route unpacks the binary and leaves the live engine exactly
    where it was. Pass ``activate: true`` for the old behaviour, or -- better --
    call ``POST /api/engine/activate`` afterwards, which additionally pins the
    tag in ``engine.pinned_tag`` (so it survives a restart) and revalidates
    saved expert flags against the new build.

    ``force`` re-downloads a build that is already present. Poll ``GET
    /api/engine`` for ``install_progress`` while this runs; the response itself
    arrives only on completion.
    """
    state = _state(request)
    info = await state.engine_manager.install(tag, force=force, activate=activate)
    return info.model_dump(mode="json")


@router.post("/engine/activate")
async def engine_activate(request: Request, tag: str = Body(..., embed=True)) -> dict[str, Any]:
    """Make an installed build the live engine, and pin it (D49-5).

    Three things, because doing fewer of them is what produced pin/active drift:
    ``active.json`` is rewritten (that is what new loads read),
    ``engine.pinned_tag`` is set and saved (that is what survives a restart, and
    what a rollback edits), and every saved ``extra_flags`` string is
    revalidated against the new build.

    ``offenders`` is ``[{model_id, errors}]`` for models whose saved flags no
    longer parse -- a warning, never a refusal: llama-server ignores flags it
    does not know, so the switch would otherwise take effect with a setting
    silently dropped. ``previous`` is the tag that was live before, for an
    undo. ``note`` is :data:`ENGINE_ACTIVATE_NOTE`.

    The tag must already be installed (``POST /api/engine/install`` first);
    activating a missing build is an error rather than an implicit download.
    """
    state = _state(request)
    before = state.engine_manager.active()
    previous = before.tag if before else None

    # From here on the folder's own spelling: Windows would open "B100" as "b100",
    # and a pin spelled another way no longer matches the engine it names (D98).
    tag = (await state.engine_manager.activate(tag)).tag

    # Same persistence path as PATCH /api/config: the dotted-path override so
    # the value is validated by the config model, save() to disk, then the
    # section swapped onto the live config object -- which every component
    # shares by reference, so the new pin is in force without a restart.
    with CONFIG_EDIT_LOCK:
        updated = apply_overrides(state.config, {"engine.pinned_tag": tag})
        updated.save()
        state.config.engine = updated.engine

    offenders = await _flag_revalidation_sweep(state, tag)
    log.info(
        "engine activated",
        tag=tag,
        previous=previous,
        offenders=[entry.get("model_id") for entry in offenders],
    )
    return {
        "tag": tag,
        "previous": previous,
        "offenders": offenders,
        "note": ENGINE_ACTIVATE_NOTE,
    }


@router.post("/engine/smoke-test")
async def engine_smoke_test(request: Request, tag: str = Body(..., embed=True)) -> dict[str, Any]:
    """Load a tiny model on the GPU with this build and report whether it ran.

    A real micro-load, not a ``--version`` check: it is the only thing that
    catches a driver too old for the CUDA build. It costs a few seconds of GPU,
    which is why the route is D32-gated like the rest of ``/api/engine/``.
    """
    state = _state(request)
    ok, smoke_result, detail = await state.engine_manager.smoke_check(tag)
    # ``ok`` is "acceptable to run": a full pass, or ``smoke_result`` =
    # "binary-only (no model available)" when the library had no GGUF to
    # micro-load (the binary itself ran). Read ``smoke_result`` to tell them apart.
    return {"tag": tag, "ok": ok, "smoke_result": smoke_result, "detail": detail}


@router.post("/engine/validate-flags")
async def engine_validate_flags(
    request: Request, extra_flags: Any = Body(...), tag: str | None = Body(None)
) -> dict[str, Any]:
    """Check expert flags against a build's own ``--help`` before saving them.

    ``extra_flags`` takes either shape: a single string (``"--foo 1 --bar"``) or
    a list of strings (``["--foo", "1", "--bar"]``, joined with spaces). Anything
    else is a 400 naming both (D49-11). ``tag`` defaults to the pinned build.

    Open without a credential even on an install with no ``server.api_key``:
    unlike its neighbours under ``/api/engine/`` this changes nothing on the box
    -- it reads one binary's help text -- and pre-checking a flag is exactly what
    a remote operator should be able to do before ``PUT /api/models/{id}/settings``
    (which is gated) makes it stick. The first validation run for a tag execs
    that build's ``--help`` and caches the accepted flags in
    ``engines/<tag>/flags.txt``, so it is slower than the runs after it.
    """
    state = _state(request)
    effective = tag or state.config.engine.pinned_tag
    errors = await state.engine_manager.validate_extra_flags(
        effective, _extra_flags_text(extra_flags)
    )
    return {"tag": effective, "ok": not errors, "errors": errors}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@router.get("/config")
async def get_config(request: Request) -> dict[str, Any]:
    """Config with every credential redacted to a short fingerprint.

    ``server.api_key``, ``mcp.pin`` and ``hf.token`` all go through
    :func:`~studioforge.api.auth.redact_config_dict`. The PIN matters most here:
    on the shipped default (``server.api_key`` unset) this route needs no
    credential at all, so returning the PIN in full handed the MCP control
    plane to any caller who could reach the port.
    """
    state = _state(request)
    data = state.config.to_yaml_dict()
    redact_config_dict(data)
    return {
        "config": data,
        "config_path": str(state.config.config_path),
        "restart_required_keys": sorted(RESTART_REQUIRED_KEYS),
    }


@router.get("/settings/schema")
async def settings_schema() -> dict[str, Any]:
    """Every config key with its type, default, range, level and env override.

    Read-only metadata derived from the config model itself
    (:mod:`studioforge.settings_schema`); it carries defaults, never the
    running values, so it needs no more protection than the other ``GET /api``
    reads. The same body is committed as ``docs/contracts/settings-schema.json``.
    """
    from studioforge import settings_schema as registry

    return registry.export()


@router.patch("/config")
async def set_config(request: Request, updates: dict[str, Any] = Body(...)) -> dict[str, Any]:
    """Apply dotted-path updates, validate, persist, and report restart needs.

    One key here does less than it looks: ``engine.pinned_tag`` records which
    build *should* be live, but ``active.json`` is what a load actually reads, so
    setting the pin alone leaves the running engine untouched and shows up as
    ``drift`` on ``GET /api/engine``. Use ``POST /api/engine/activate`` to switch
    engines -- it does both, and revalidates saved expert flags (D49-5).
    """
    state = _state(request)
    # apply_overrides also enforces the bind rule (the next start exits 4 when a
    # network-bound service has no owner account or admin key, so such an edit is
    # refused now) and the credential rules, for dotted and section-form updates.
    # A local-only key (server.min_password_length) also needs a caller on this
    # machine holding an admin credential; every other surface refuses it.
    from studioforge.api.auth import is_local_admin_caller

    await leave_enforce_first(state, updates)
    with CONFIG_EDIT_LOCK:
        previous = saved_dump(state.config)
        updated = apply_overrides(
            state.config,
            updates,
            accounts=getattr(state, "accounts", None),
            local_admin=is_local_admin_caller(request, state.config),
        )
        updated.save()
        changed = sorted(updates)
        needs_restart = sorted(
            {k for k in changed if k in RESTART_REQUIRED_KEYS}
            | set(restart_required_for(previous, updated.to_yaml_dict()))
        )

        # Apply live where it is safe to do so: the running config object is shared
        # by reference with every component, so mutating the sub-models in place is
        # what makes a change take effect without a restart. The list of what is
        # live lives in config.apply_live, shared with the MCP set_config tool.
        apply_live(state.config, updated)
    if "server.api_key" in updates:
        accounts = getattr(state, "accounts", None)
        if accounts is not None:
            # The deprecated key is mirrored into the key table (and the watchdog's
            # snapshot) the moment it changes, so `keys list` never lags the config.
            accounts.adopt_legacy_key(updated.server.api_key)
    # The panel calls this handler with a stand-in request that has no .state.
    with contextlib.suppress(AttributeError):
        request.state.audit_target = ", ".join(changed)

    if await follow_config(state, updates, updated, previous):
        needs_restart = [key for key in needs_restart if key != "broker.mode"]

    log.info("config updated", keys=changed, restart_required=needs_restart)
    return {"updated": changed, "restart_required": needs_restart}


# ---------------------------------------------------------------------------
# Logs
# ---------------------------------------------------------------------------


#: An absolute path inside a line of log prose. Two branches, both deliberately
#: narrow: a Windows drive/UNC path, and a POSIX path under one of the roots a
#: filesystem path actually starts with. The POSIX branch is root-anchored
#: rather than "any ``/a/b``" so that URL paths, route names and JSON pointers
#: in log text -- ``/api/models/vendor/Some-Model`` -- are left alone. Redacting
#: those would turn a readable log into a puzzle and protect nothing.
_ABS_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/]|\\\\[^\\/\s]+[\\/])[^\s\"'<>|]*"
    r"|/(?:home|root|Users|usr|opt|var|etc|mnt|media|srv|tmp)/[^\s\"'<>|]*"
)


def _redact_paths(text: str) -> str:
    """Every absolute path in ``text`` reduced to its basename (D55).

    The same reduction :func:`studioforge.core.supervisor.redact_argv` applies
    to a launch line, applied to log prose for a caller who is not an admin.
    The line stays readable -- ``model=Qwen3-30B-Q5_K_M.gguf`` still answers
    every question a log answers -- while the username, the drive layout and
    the data-dir path stop going out to anyone who can reach the port.
    """
    from studioforge.core.supervisor import _basename

    return _ABS_PATH_RE.sub(lambda m: _basename(m.group(0)) or m.group(0), text)


def _redact_log_entry(entry: Any) -> Any:
    """``_redact_paths`` over every string in one ring-buffer row."""
    if isinstance(entry, str):
        return _redact_paths(entry)
    if isinstance(entry, dict):
        return {key: _redact_log_entry(value) for key, value in entry.items()}
    if isinstance(entry, list):
        return [_redact_log_entry(value) for value in entry]
    return entry


@router.get("/logs")
async def get_logs(
    request: Request,
    n: int = Query(200, le=5000),
    level: str | None = Query(None),
) -> dict[str, Any]:
    """The server's own log ring buffer.

    Open, because a log is how a client finds out why its load failed -- but
    **path-redacted for a caller who is not an admin** (D55). Absolute paths in
    a log line name the operator's username and the whole disk layout, and this
    route had no credential in front of it at all. ``redacted: true`` says which
    answer this is, so a client is never guessing.
    """
    state = _state(request)
    lines: Any = RING_BUFFER.tail(n, level)
    if is_admin_caller(request, state.config):
        return {"lines": lines, "redacted": False}
    return {"lines": [_redact_log_entry(entry) for entry in lines], "redacted": True}


@router.get("/logs/models/{model_id:path}")
async def get_model_log(
    model_id: str, request: Request, n: int = Query(200, le=5000)
) -> dict[str, Any]:
    """Per-model llama-server stderr, which is where load failures explain
    themselves.

    Same rule as ``GET /api/logs`` (D55): the lines and the log's own ``path``
    are reduced to basenames for a caller who is not an admin. The route stays
    open because "why did my load fail" is a question any client on an open
    install is entitled to ask -- it is the *layout* that was never theirs.

    ``last_failure`` (D99, ``null`` when there was none since the server
    started) is the answer in one piece: ``summary`` (what happened, the usual
    cause, what to do next), ``exit_code`` / ``exit_reason``, the ``output``
    lines that carry the reason, ``retried``, and ``recovered_at`` once a later
    launch worked. Its paths follow the same rule.
    """
    state = _state(request)
    record = state.registry.resolve(model_id)
    resolved = record.id if record else model_id
    # File I/O: keep it off the event loop.
    lines = await asyncio.to_thread(state.supervisor.tail_log, resolved, n)
    path = str(state.supervisor.log_path(resolved) or "")
    finder = getattr(state.supervisor, "last_failure", None)
    failure = finder(resolved) if finder is not None else None
    last_failure = failure.to_dict() if failure is not None else None
    if is_admin_caller(request, state.config):
        return {
            "model_id": resolved,
            "path": path,
            "lines": lines,
            "last_failure": last_failure,
            "redacted": False,
        }
    return {
        "model_id": resolved,
        "path": _redact_paths(path),
        "lines": [_redact_paths(line) for line in lines],
        "last_failure": _redact_log_entry(last_failure),
        "redacted": True,
    }


# ---------------------------------------------------------------------------
# Shutdown / restart helpers used by the watchdog and CLI
# ---------------------------------------------------------------------------


@router.post("/models/unload-all")
async def unload_all(request: Request) -> dict[str, Any]:
    """Unload every resident model, freeing all VRAM.

    Refused with 409 ``lease_conflict`` when a standing GPU lease holds one of
    them and the caller is neither the holder nor an admin (D55). Answers 500
    ``unload_failed`` -- naming every survivor in ``error.studioforge.failed``
    and what did unload in ``error.studioforge.unloaded`` -- when a child
    outlived the teardown; it never reports a count for children still alive.
    """
    state = _state(request)
    resident = [i.model_id for i in state.supervisor.list()]
    retrying = getattr(state.manager, "awaiting_retry", None)
    if retrying is not None:
        resident += retrying()
    unloaded = await state.manager.unload_all(
        force=may_unload_lease_held(request, state, resident),
        source="rest",
        client=client_of(request),
        peer=_peer_host(request),
    )
    log.info("unloaded all models", count=len(unloaded))
    return {"unloaded": unloaded, "count": len(unloaded)}


#: The API families this server speaks, each with its own version. Additive
#: bookkeeping for clients and docs: ``openai`` is the OpenAI-compatible ``/v1``
#: surface, ``lmstudio_v0`` the LM Studio ``/api/v0`` mirror, ``studioforge_api``
#: this management API under ``/api``.
API_VERSIONS: dict[str, str] = {
    "openai": "v1",
    "lmstudio_v0": "v0",
    "studioforge_api": "v1",
}


@router.get("/version")
async def version() -> dict[str, Any]:
    """What this server is: product, release, build and the API versions it speaks.

    ``version`` and ``build`` are what this route has always returned; ``product``
    and ``api_versions`` were added alongside them.
    """
    return {
        "product": "StudioForge",
        "version": __version__,
        "build": build_id(),
        "api_versions": dict(API_VERSIONS),
    }


@router.get("/openclaw-setup")
async def openclaw_setup(request: Request) -> JSONResponse:
    """Everything needed to point OpenClaw at this server.

    Three blocks, not two: ``inference`` (the OpenAI-compatible env), ``mcp``
    (the stdio server registration) and ``companion_config`` (what ``sfctl``
    needs locally).

    ``next_steps`` rides along because the reader is often the agent itself:
    knowing the URL is not the same as knowing which of the merged tools to call
    first, and the answer has been stable since the catalog landed.
    """
    from studioforge.core.netinfo import reachable_urls

    state = _state(request)
    config = state.config
    # Give an address the other machine can actually use. `server.host` is a
    # BIND address and is normally 0.0.0.0, so echoing it produced a placeholder
    # the user had to substitute by hand -- and the Tailscale address is the one
    # that keeps working across network changes, so it goes first.
    scheme = scheme_for(config)
    endpoints = reachable_urls(config.server.port, host=config.server.host, scheme=scheme)
    host = endpoints[0]["ip"] if endpoints else "127.0.0.1"
    key = config.server.api_key or "not-required"
    # Same rule as /api/mcp/info: the PIN only goes out when a credential was
    # needed to get here, or when the caller is on this machine. See
    # studioforge.api.auth.may_reveal_pin.
    reveal = may_reveal_pin(request, config)
    return JSONResponse(
        {
            "inference": {
                "OPENAI_BASE_URL": f"{scheme}://{host}:{config.server.port}/v1",
                "OPENAI_API_KEY": key,
            },
            # Two spellings, because clients disagree. OpenClaw's key is
            # `mcp.servers` (docs.openclaw.ai/cli/mcp); Claude Code, Cline,
            # LibreChat and most others take a top-level `mcpServers` map.
            # Handing back only one of them is how a paste-this-in snippet ends
            # up silently registering nothing.
            "mcp": {
                "openclaw_cli": "openclaw mcp add studioforge --command sfctl --arg mcp",
                "openclaw_config": {
                    "mcp": {
                        "servers": {
                            "studioforge": {"command": "sfctl", "args": ["mcp"]},
                        }
                    }
                },
                "generic_config": {
                    "mcpServers": {
                        "studioforge": {"command": "sfctl", "args": ["mcp"]},
                    }
                },
            },
            "companion_config": {
                "server.url": f"{scheme}://{host}:{config.server.port}",
                "server.api_key": key,
            },
            "endpoints": endpoints,
            "mcp_pin": (config.mcp.pin if config.mcp.pin_required else None) if reveal else None,
            "mcp_pin_note": (
                None
                if reveal or not (config.mcp.pin_required and config.mcp.pin)
                else PIN_WITHHELD_NOTE
            ),
            # The first line is the D52 gate, not the catalog: this list is
            # read by the agent itself, and "start with list_models" taught the
            # pre-gate loop -- load something, every time. Asking whether what
            # is already resident will do is the cheapest call on the box and
            # the only one that can end the sequence immediately.
            "next_steps": [
                'Ask check_loaded_model(min_params="20b", vision=true) FIRST. answer "yes" '
                "-> send the work to /v1 with the model id it returns and load nothing.",
                'answer "no" -> list_models, take the recommended row, load_model(**load_args) '
                "(or load_recommended(model_id, ctx_size)) with priority=2 for a dispatched agent.",
                f"Send prompts to {scheme}://{host}:{config.server.port}/v1/chat/completions with "
                "X-SF-Client: <your agent name> and priority in the body (omitted = background).",
                "507 gpu_leased: read error.studioforge.lease.kind -- benchmark means stand down, "
                "render/agent means wait retry_after_s. 400 context_exceeded: shorten the prompt "
                "or reload at a larger ctx_size.",
                "New model: search_models -> repo_details(repo_id) -> download_model.",
                "VRAM missing: server_status names every holder; reclaim_orphan_engines "
                "(watchdog) kills leaked engine processes and nothing else.",
                "`sfctl mcp` merges the app's 37 management tools with the "
                "watchdog's 10 recovery tools into one stdio tool list (43).",
            ],
        }
    )


# ---------------------------------------------------------------------------
# Self-update
# ---------------------------------------------------------------------------


@router.get("/update")
async def update_status(request: Request, check: bool = Query(False)) -> dict[str, Any]:
    """Current vs latest version. ``check=true`` queries GitHub."""
    state = _state(request)
    updater = state.updater
    if not check:
        return updater.status_sync().to_dict()
    return (await updater.check()).to_dict()


@router.get("/update/releases")
async def update_releases(request: Request, limit: int = Query(20)) -> dict[str, Any]:
    state = _state(request)
    releases = await state.updater.list_releases(limit)
    return {
        "releases": [
            {
                "tag": r.tag,
                "version": r.version,
                "name": r.name,
                "published_at": r.published_at,
                "prerelease": r.prerelease,
                "asset_name": r.asset_name,
                "asset_size": r.asset_size,
                "has_checksum": r.checksum_url is not None,
                "newer": r.is_newer_than_current,
            }
            for r in releases
        ]
    }


async def _drain_for_update(state: Any) -> None:
    """Settle in-flight work before an update switches the release.

    Refusing to update while a download is mid-flight (rather than waiting it
    out) is deliberate: a model download can run for an hour, and silently
    killing it would lose the bytes AND leave a half-written file in the user's
    model library.
    """
    if state.downloader is not None:
        active = state.downloader.active()
        if active:
            raise BadRequestError(
                f"{len(active)} download(s) are in progress; pause or cancel them before updating",
                code="downloads_active",
            )
    deadline = time.time() + state.config.server.drain_timeout_s
    while time.time() < deadline:
        in_flight = sum(i.active_requests for i in state.supervisor.list())
        if in_flight == 0:
            return
        await asyncio.sleep(0.25)
    remaining = sum(i.active_requests for i in state.supervisor.list())
    if remaining:
        log.warning("update draining timed out", in_flight=remaining)


@router.post("/update/install")
async def update_install(
    request: Request,
    tag: str | None = Body(None),
    confirm: bool = Body(False),
    restart: bool = Body(True),
) -> dict[str, Any]:
    """Install a release, then health-check and auto-rollback on failure."""
    state = _state(request)
    if not confirm:
        raise BadRequestError(
            "installing an update restarts the server; pass confirm=true",
            param="confirm",
            code="confirmation_required",
        )
    return await state.updater.install(tag, drain=lambda: _drain_for_update(state), restart=restart)


@router.post("/update/rollback")
async def update_rollback(
    request: Request, confirm: bool = Body(False, embed=True)
) -> dict[str, Any]:
    state = _state(request)
    if not confirm:
        raise BadRequestError(
            "rolling back restarts the server; pass confirm=true",
            param="confirm",
            code="confirmation_required",
        )
    return await state.updater.rollback()


# ---------------------------------------------------------------------------
# HuggingFace search + downloads
# ---------------------------------------------------------------------------


def _require_downloader(state: Any) -> Any:
    if state.downloader is None:
        raise BadRequestError(
            "downloads are not available on this server", code="downloads_unavailable"
        )
    return state.downloader


#: Largest ``limit`` for which ``GET /api/hf/search?with_context=1`` is allowed.
#: One header read is a few MB of range requests; twenty of them would be a
#: couple of hundred MB per keystroke-driven search, which is why the search
#: route does not do it by default. Opening one repo (``/hf/repo/{id}``) always
#: does, because that is one read for a user who has already chosen.
CONTEXT_SEARCH_LIMIT = 5


@router.get("/hf/search")
async def hf_search(
    request: Request,
    q: str = Query(..., min_length=1),
    limit: int = Query(20, le=100),
    author: str | None = Query(None),
    sort: str = Query("downloads"),
    newer_than_days: int | None = Query(None, ge=1, le=3650),
    date_field: str = Query("updated"),
    with_context: bool = Query(False),
) -> dict[str, Any]:
    """Search HuggingFace for GGUF repos, with per-quant fit verdicts.

    ``sort`` and ``date_field`` are validated in :mod:`studioforge.core.hf_search`
    rather than by an ``enum`` annotation here, so the HTTP route, the GUI and
    the MCP tool all reject the same values with the same message -- and so the
    allowed set lives next to the HF names it maps to.

    ``with_context=1`` adds the per-quant context matrix, which costs one remote
    GGUF header read *per repo*. It is refused above ``limit``
    :data:`CONTEXT_SEARCH_LIMIT` rather than silently made slow: a 20-result
    search would pull a couple of hundred megabytes of headers.

    The response echoes the options back under ``sort_options`` /
    ``date_field_options``. The reader is often an LLM driving this endpoint
    with no schema in hand, and a discoverable menu is the difference between
    one wrong guess and three.
    """
    from studioforge.core.hf_search import DATE_FIELDS, SORT_KEYS, HfSearch

    state = _state(request)
    if with_context and limit > CONTEXT_SEARCH_LIMIT:
        raise BadRequestError(
            f"with_context reads one GGUF header per repo, so it is limited to "
            f"limit<={CONTEXT_SEARCH_LIMIT} (got {limit}). Search without it, then call "
            f"GET /api/hf/repo/{{repo_id}} for the repo you care about.",
            param="with_context",
        )
    search = HfSearch(state.config)
    try:
        repos = await search.search(
            q,
            limit=limit,
            author=author,
            sort=sort,
            newer_than_days=newer_than_days,
            date_field=date_field,
        )
        truncated = search.last_search_truncated
    finally:
        await search.aclose()
    return {
        "repos": [await _repo_payload(state, repo, with_context=with_context) for repo in repos],
        "sort": sort,
        "newer_than_days": newer_than_days,
        "date_field": date_field,
        "sort_options": list(SORT_KEYS),
        "date_field_options": list(DATE_FIELDS),
        # True means "the window holds more than this"; see HfSearch's page cap.
        "truncated": truncated,
    }


@router.get("/hf/repo/{repo_id:path}")
async def hf_repo(repo_id: str, request: Request) -> dict[str, Any]:
    """One repo's quants, each with a fit verdict and a context matrix.

    Unlike search this always reads the model's GGUF header (once per repo, from
    the smallest quant -- every quant shares the geometry), because the user has
    stopped browsing and is choosing. That read is what turns ``fit.approximate``
    off and fills in ``context_fit``.
    """
    from studioforge.core.hf_search import HfSearch

    state = _state(request)
    search = HfSearch(state.config)
    try:
        repo = await search.repo_info(repo_id)
    finally:
        await search.aclose()
    return await _repo_payload(state, repo, with_context=True)


async def _repo_payload(state: Any, repo: Any, *, with_context: bool = False) -> dict[str, Any]:
    """Repo summary plus a fit verdict (and optionally a context matrix) per quant.

    The verdict is attached here rather than in the GUI so the CLI and MCP get
    the same steering -- "won't fit" is the single most useful thing to know
    before spending an hour downloading.

    With ``with_context`` the model's real KV geometry is fetched once for the
    whole repo (from a sibling quant already in the registry if there is one,
    otherwise over HTTP range requests) and then reused for every quant: it is
    passed to ``fit_verdict`` as ``arch_hint``, which is what makes
    ``fit.approximate`` False, and it drives ``context_fit``. A failed header
    read degrades to today's bounded estimate with the reason attached; it never
    fails the request, because "could not read the header" is not a reason to
    stop the user browsing a repo.

    ``with_context`` also settles ``mtp`` per quant from each file's own header
    (one small range request per quant, bounded concurrency, cached), because
    a repo can ship the same quant with and without its multi-token-prediction
    heads and the geometry read above cannot speak for the siblings. Without it
    the fields carry the name hint only (``mtp_source: "name"``) or ``null``.
    """
    from studioforge.core.downloader import fit_verdict
    from studioforge.core.hf_meta import (
        ArchMeta,
        MtpStatus,
        idle_planner,
        mtp_from_name,
        repo_arch_meta,
        repo_mtp_status,
    )

    options = repo.logical_models()
    arch = ArchMeta()
    # Built once for the whole repo: constructing it enumerates the GPUs, and
    # every quant of a repo is answered against the same idle inventory.
    idle = None
    mtp: dict[str, MtpStatus] = {}
    if with_context and options:
        arch = await repo_arch_meta(state.config, repo, registry=state.registry)
        idle = idle_planner(state.planner)
        # After the geometry read on purpose: that read leaves the smallest
        # quant's full header cached, and its probe then costs nothing.
        mtp = await repo_mtp_status(state.config, options, registry=state.registry)

    entries = []
    for option in options:
        verdict: dict[str, Any] = {}
        try:
            verdict = fit_verdict(
                option, planner=state.planner, siblings=options, arch_hint=arch.meta
            )
        except Exception as exc:  # pragma: no cover - never block browsing
            log.debug("fit verdict failed", repo=repo.repo_id, error=str(exc))
        refusal = option.subfolder_refusal
        entry: dict[str, Any] = {
            "quant": option.quant,
            "total_bytes": option.total_bytes,
            "files": [f.filename for f in option.files],
            "mmproj": option.mmproj.filename if option.mmproj else None,
            "group_id": option.group_id,
            # Repo-folder layouts: where the files will be stored (flat, in
            # publisher/repo/), or null plus the reason when the shape is refused.
            "in_subfolder": option.in_subfolder,
            "dest_files": option.dest_files() if refusal is None else None,
            "subfolder_refusal": refusal,
            "fit": verdict,
            **(mtp.get(option.group_id) or mtp_from_name(option.mtp_hint)).as_dict(),
        }
        if with_context:
            entry["context_fit"] = _context_fit(idle, option, arch)
        entries.append(entry)
    return {
        "repo_id": repo.repo_id,
        "publisher": repo.publisher,
        "name": repo.name,
        # HF's "downloads" is the trailing-30-day count, not an all-time total.
        # Named plainly here because that is the key clients already read; the
        # meaning is documented on hf_search.SORT_KEYS.
        "downloads": repo.downloads,
        "likes": repo.likes,
        # None whenever HF was not asked to sort by it -- absent, never zero.
        "trending_score": repo.trending_score,
        "gated": repo.gated,
        "private": repo.private,
        "last_modified": repo.last_modified,
        "created_at": repo.created_at,
        # Both ages are sent rather than one "age" keyed off date_field, so a
        # client can render "updated 3d ago (created 2y ago)" without a second
        # request and without knowing which field the search was filtered on.
        "updated_days_ago": repo.updated_days_ago,
        "created_days_ago": repo.created_days_ago,
        # Name-based, free at search time: the repo or a loadable file says
        # MTP. The per-quant ``mtp`` fields are what a header actually proved.
        "mtp_likely": repo.mtp_hint,
        "quants": entries,
    }


def _context_fit(planner: Any, option: Any, arch: Any) -> dict[str, Any]:
    """The context matrix for one quant, or an empty dict if it cannot be built.

    ``LogicalDownload.total_bytes`` already includes the projector, so the two
    are separated again here: the planner charges an mmproj its own compute
    buffer, and folding it into the weights would under-count a vision model by
    a few hundred MB on every row.
    """
    from studioforge.core.hf_meta import context_matrix

    if planner is None:  # pragma: no cover - guarded by the caller
        return {}
    mmproj_bytes = option.mmproj.size_bytes if option.mmproj else 0
    weights = max(0, int(option.total_bytes) - int(mmproj_bytes))
    try:
        return context_matrix(
            arch.meta,
            weights,
            planner=planner,
            mmproj_bytes=mmproj_bytes,
            model_id=f"hf:{option.repo_id}#{option.quant}",
            source=arch.source,
            unavailable=arch.unavailable,
        )
    except Exception as exc:  # pragma: no cover - never block browsing
        log.debug("context matrix failed", repo=option.repo_id, error=str(exc))
        return {}


@router.get("/downloads")
async def list_downloads(request: Request) -> dict[str, Any]:
    """The queue, plus how much room is left where it is landing.

    ``disk`` rides along on the list rather than living on its own endpoint
    because every consumer that renders a queue wants both, and asking twice
    would let the two answers disagree by a poll interval. It is ``None`` when
    the volume cannot be measured (no ``models.dir`` yet, an unmapped drive) --
    never an invented zero, which a client would render as a full disk.
    """
    downloader = _require_downloader(_state(request))
    try:
        disk: dict[str, Any] | None = disk_report(
            downloader.models_dir(), downloader.queued_remaining_bytes()
        )
    except Exception as exc:  # noqa: BLE001 - a missing figure must not fail the list
        log.debug("downloads.disk_unavailable", error=str(exc))
        disk = None
    return {
        "downloads": [_progress_payload(p) for p in downloader.all()],
        "active": [_progress_payload(p) for p in downloader.active()],
        "disk": disk,
    }


def _progress_payload(progress: Any) -> dict[str, Any]:
    """One file's transfer as JSON.

    Built by hand rather than from ``DownloadProgress.to_dict()`` so the wire
    shape is a deliberate choice, which means the retry fields below have to be
    added here too: without them an API client sees a ``running`` download that
    has not moved for thirty seconds and no way to learn it is mid-backoff, and
    a ``failed`` one with no way to learn what Resume would keep.
    """
    return {
        "id": progress.id,
        "group_id": progress.group_id,
        "repo_id": progress.repo_id,
        "filename": progress.filename,
        "status": progress.status,
        "downloaded_bytes": progress.downloaded_bytes,
        "total_bytes": progress.total_bytes,
        "percent": progress.percent,
        "speed_bps": progress.speed_bps,
        "eta_s": progress.eta_s,
        "error": progress.error,
        "attempt": progress.attempt,
        "max_attempts": progress.max_attempts,
        "next_retry_at": progress.next_retry_at,
        "retry_in_s": progress.retry_in_s,
        "last_error": progress.last_error,
        "part_bytes": progress.part_bytes,
        # Was the finished file hash-checked? "sha256", "length-only", or null
        # until it finishes -- the question a remote caller cannot answer from
        # the file system.
        "sha256": progress.sha256,
        "verified": progress.verified,
        # The commit the file is fetched from (D93); null means "main".
        "revision": getattr(progress, "revision", None),
    }


@router.get("/downloads/leftovers")
async def list_download_leftovers(request: Request) -> dict[str, Any]:
    """Stale ``*.gguf.part`` and ``*.corrupt-*`` files no download row owns.

    Admin to read (absolute paths). 503 ``leftovers_unavailable`` on a
    secondary instance and before the queue is loaded. Each entry carries
    ``path``, ``kind`` (``part``/``corrupt``), ``size_bytes``, ``modified_at``
    and ``age_s``; ``total_bytes`` is what a ``DELETE`` would free.
    """
    downloader = _require_downloader(_state(request))
    entries = await downloader.leftovers()
    return {
        "leftovers": entries,
        "count": len(entries),
        "total_bytes": sum(int(e["size_bytes"]) for e in entries),
    }


@router.delete("/downloads/leftovers")
async def delete_download_leftovers(request: Request, confirm: bool = Query(False)) -> JSONResponse:
    """Delete every stale leftover (see the GET); needs ``confirm=true``.

    Answers 200 with ``removed[]`` when every file went, and 500
    ``delete_incomplete`` with ``removed[]`` and ``failed[]`` (path + reason)
    in ``error.studioforge`` when any could not be removed.
    """
    if not confirm:
        raise BadRequestError(
            "deleting leftover download files requires confirm=true",
            param="confirm",
            code="confirmation_required",
        )
    downloader = _require_downloader(_state(request))
    removed, failed = await downloader.remove_leftovers()
    body = {
        "removed": removed,
        "failed": failed,
        "freed_bytes": sum(int(e["size_bytes"]) for e in removed),
    }
    if failed:
        raise BadRequestError(
            f"{len(failed)} leftover file(s) could not be removed; {len(removed)} were",
            code="delete_incomplete",
            status_code=500,
            details=body,
        )
    return JSONResponse(body)


@router.post("/downloads")
async def start_download(
    request: Request,
    repo_id: str = Body(...),
    quant: str | None = Body(None),
    group_id: str | None = Body(None),
    file: str | None = Body(None),
    include_mmproj: bool = Body(False),
    force: bool = Body(False),
    revision: str | None = Body(None),
) -> dict[str, Any]:
    """Queue a download, picking the quant when nothing selects one.

    ``quant``, ``group_id`` (exactly as ``GET /api/hf/repo`` lists it) and
    ``file`` (a repo path from an option's ``files``, or its basename when that
    is unique) are mutually exclusive selectors; a ``quant`` shared by several
    options is refused with ``ambiguous_quant``. The answer names the registry
    id the finished download will have (``model_id``) and the file names it
    will be stored under (``dest_files``).

    D93: the vision projector comes only when asked (``include_mmproj: true``;
    the default is ``false``), and ``revision`` -- a 40-hex commit sha, or
    ``main`` -- pins the commit every file is fetched from. The answer's
    ``revision`` is the commit actually used (``null`` when the listing named
    none, which fetches ``main``).
    """
    from studioforge.core.downloader import resolve_download_choice

    state = _state(request)
    downloader = _require_downloader(state)
    # ``revision`` only when given, so the pick is the same call it always was.
    pinned = {"revision": revision} if revision else {}
    chosen = await resolve_download_choice(
        state.config, state.planner, repo_id, quant, group_id=group_id, file=file, **pinned
    )
    queued_group = await downloader.enqueue(chosen, include_mmproj=include_mmproj, force=force)
    return {
        "group_id": queued_group,
        "repo_id": repo_id,
        "quant": chosen.quant,
        "total_bytes": chosen.total_bytes,
        "files": [f.filename for f in chosen.files],
        "mmproj": chosen.mmproj.filename if chosen.mmproj else None,
        "model_id": downloader.planned_model_id(chosen),
        "dest_files": chosen.dest_files(include_mmproj=include_mmproj),
        "revision": getattr(chosen, "revision", None),
        "downloads": [_progress_payload(p) for p in downloader.group(queued_group)],
    }


@router.post("/downloads/{group_id}/pause")
async def pause_download(group_id: str, request: Request) -> dict[str, Any]:
    downloader = _require_downloader(_state(request))
    await downloader.pause(group_id)
    return {"group_id": group_id, "status": downloader.group_status(group_id)}


@router.post("/downloads/{group_id}/resume")
async def resume_download(group_id: str, request: Request) -> dict[str, Any]:
    downloader = _require_downloader(_state(request))
    await downloader.resume(group_id)
    return {"group_id": group_id, "status": downloader.group_status(group_id)}


@router.delete("/downloads/{group_id}")
async def cancel_download(
    group_id: str, request: Request, delete_partial: bool = Query(True)
) -> dict[str, Any]:
    downloader = _require_downloader(_state(request))
    await downloader.cancel(group_id, delete_partial=delete_partial)
    return {"group_id": group_id, "canceled": True}


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------


def _benchmarker(state: Any) -> Benchmarker:
    """The process-wide benchmarker, created on first use.

    Lazily attached to ``app.state`` rather than built in the app factory so a
    server that never benchmarks pays nothing, and so the object -- which owns
    the "only one run at a time" lock -- is genuinely a singleton.
    """
    benchmarker = getattr(state, "benchmarker", None)
    if benchmarker is None:
        benchmarker = Benchmarker(state.manager, probe=state.probe)
        state.benchmarker = benchmarker
    return benchmarker


def _benchmark_jobs(state: Any) -> BenchmarkJobs:
    jobs = getattr(state, "benchmark_jobs", None)
    if jobs is None:
        jobs = BenchmarkJobs(limit=BENCHMARK_JOB_HISTORY)
        state.benchmark_jobs = jobs
    return jobs


@router.get("/evictions")
async def evictions(request: Request, since: float | None = Query(None)) -> dict[str, Any]:
    """Recent eviction events, newest first: who was unloaded, by what, and why.

    "Why did that model disappear?" used to need log archaeology once the
    evicting plan scrolled out of /api/status -- and it is the first question
    asked whenever a companion's model goes missing mid-conversation. Each
    event carries ``{ts, evicted, evicted_by, reason, freed_bytes, priority}``
    with ``reason`` in {plan, oom-retry, ttl, lease, removed, rebalance-failed}
    -- the last one is a D42 move whose relaunch died and whose rollback to
    the previous placement failed too, so the model is down (D70). In-memory ring:
    survives as long as the process, which is when the question is asked.
    """
    events = _state(request).manager.evictions(since)
    return {"evictions": list(reversed(events)), "count": len(events)}


def _require_job(state: Any, job_id: str) -> BenchmarkJob:
    job = _benchmark_jobs(state).get(job_id)
    if job is None:
        raise BadRequestError(
            f"unknown benchmark job {job_id!r}", code="job_not_found", status_code=404
        )
    return job


def _gpu_summary(gpu: Any) -> dict[str, Any]:
    return {
        "index": gpu.index,
        "name": gpu.name,
        "total_bytes": gpu.total_bytes,
        "compute_capability": (
            list(gpu.compute_capability) if gpu.compute_capability is not None else None
        ),
        "class_key": gpu.class_key,
        "product": gpu.product,
        "memory_mib": gpu.memory_mib,
        "studioforge": gpu.studioforge,
    }


@router.get("/benchmark/modes")
async def benchmark_modes(request: Request) -> dict[str, Any]:
    """Every GPU placement this machine can benchmark, model-independent."""
    state = _state(request)
    gpus = await run_in_threadpool(state.probe.list_gpus)
    return {
        "modes": [mode.to_dict() for mode in available_modes(gpus)],
        "gpus": [_gpu_summary(gpu) for gpu in gpus],
    }


@router.get("/models/{model_id:path}/benchmark/modes")
async def model_benchmark_modes(
    model_id: str,
    request: Request,
    ctx_size: int = Query(DEFAULT_CTX_SIZE, ge=1),
) -> dict[str, Any]:
    """Modes for one model, each carrying the planner's applicability verdict.

    Inapplicable modes are listed with the rejection reason rather than hidden,
    so the GUI can grey out a placement *and* say why it is unavailable.
    """
    state = _state(request)
    record = state.registry.resolve(model_id)
    if record is None:
        raise ModelNotFoundError(model_id, known=state.registry.known_ids())
    entries = _benchmarker(state).modes_for(record, ctx_size=ctx_size)
    return {
        "model_id": record.id,
        "modes": [
            {**mode.to_dict(), "applicable": applicable, "skipped_reason": reason}
            for mode, applicable, reason in entries
        ],
    }


def _positive_int(value: Any, default: int, param: str) -> int:
    if value is None:
        return default
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise BadRequestError(f"{param!r} must be an integer", param=param) from exc
    if number <= 0:
        raise BadRequestError(f"{param!r} must be greater than zero", param=param)
    return number


@router.post("/models/{model_id:path}/benchmark")
async def start_benchmark(
    model_id: str, request: Request, payload: dict[str, Any] | None = Body(None)
) -> JSONResponse:
    """Start a benchmark in the background and return a job id.

    A background job rather than a synchronous response because a four-mode run
    on a 17 GiB model is minutes of loading and generating -- far past any
    sensible HTTP timeout. Clients poll ``/api/benchmark/jobs/{job_id}``.
    """
    state = _state(request)
    record = state.registry.resolve(model_id)
    if record is None:
        raise ModelNotFoundError(model_id, known=state.registry.known_ids())
    return JSONResponse(_start_benchmark(state, record, payload or {}), status_code=202)


def _start_benchmark(
    state: Any, record: Any, data: dict[str, Any], settings: ModelSettings | None = None
) -> dict[str, Any]:
    # D66: a 400 now, not a job whose every mode leases cards (evicting their
    # residents) and then fails to load.
    state.manager.arch_check(record.id)

    ctx_size = _positive_int(data.get("ctx_size"), DEFAULT_CTX_SIZE, "ctx_size")
    max_tokens = _positive_int(data.get("max_tokens"), DEFAULT_MAX_TOKENS, "max_tokens")
    prompt = data.get("prompt")
    if prompt is not None and not isinstance(prompt, str):
        raise BadRequestError("'prompt' must be a string or null", param="prompt")
    requested = data.get("modes")
    if requested is not None and not isinstance(requested, list):
        raise BadRequestError("'modes' must be a list of mode keys or null", param="modes")

    benchmarker = _benchmarker(state)
    if benchmarker.busy:
        raise ModelBusyError(
            "a benchmark is already running; benchmarks are serialized because "
            "concurrent runs would compete for the VRAM being measured",
            code="benchmark_busy",
        )

    candidate = record.model_copy(update={"settings": settings}) if settings else record
    available = [mode.key for mode, _, _ in benchmarker.modes_for(candidate, ctx_size=ctx_size)]
    if requested:
        wanted = [str(key) for key in requested]
        unknown = [key for key in wanted if key not in available]
        if unknown:
            raise BadRequestError(
                "unknown benchmark mode(s): "
                + ", ".join(unknown)
                + "; available: "
                + (", ".join(available) or "none"),
                param="modes",
            )
        selected = [key for key in available if key in set(wanted)]
    else:
        selected = available
    if not selected:
        raise BadRequestError(
            "no GPU placements are available to benchmark on this machine",
            code="no_benchmark_modes",
        )

    job = _benchmark_jobs(state).create(record.id, selected)
    job.task = asyncio.create_task(
        _run_benchmark_job(
            state,
            benchmarker,
            record,
            job,
            ctx_size=ctx_size,
            max_tokens=max_tokens,
            prompt=prompt,
            settings=settings,
        ),
        name=f"sf-benchmark-{job.job_id}",
    )
    return {"job_id": job.job_id, "model_id": record.id, "modes": selected}


async def _run_benchmark_job(
    state: Any,
    benchmarker: Benchmarker,
    record: Any,
    job: BenchmarkJob,
    *,
    ctx_size: int,
    max_tokens: int,
    prompt: str | None,
    settings: ModelSettings | None = None,
) -> None:
    """Drive one job to a terminal state; never lets an exception escape."""
    try:
        report = await benchmarker.run(
            record,
            modes=job.modes,
            ctx_size=ctx_size,
            max_tokens=max_tokens,
            prompt=prompt,
            on_progress=job.on_progress,
            cancel_event=job.cancel_event,
            settings=settings,
        )
    except asyncio.CancelledError:
        job.state = "canceled"
        job.error = "benchmark canceled"
        raise
    except StudioForgeError as exc:
        job.state = "failed"
        job.error = exc.message
        log.warning("benchmark job failed", job_id=job.job_id, error=exc.message)
    except Exception as exc:
        job.state = "failed"
        job.error = str(exc)
        log.error("benchmark job failed", job_id=job.job_id, error=str(exc))
    else:
        job.report = report.to_dict()
        job.phase = "done"
        job.fraction = 1.0
        job.state = "canceled" if job.cancel_event.is_set() else "completed"
        if job.state == "completed":
            # Off the event loop: sqlite writes block, and the report is a few
            # kilobytes of JSON.
            try:
                await asyncio.to_thread(state.db.save_benchmark, record.id, job.report)
            except Exception as exc:  # pragma: no cover - history is not critical
                log.warning(
                    "could not persist benchmark report", model_id=record.id, error=str(exc)
                )


@router.get("/benchmark/jobs")
async def benchmark_jobs(request: Request) -> dict[str, Any]:
    """Every known benchmark job, newest first.

    Without this the job table was write-only -- ``job_id`` or nothing. A
    second client, or the same client after a crash, could not discover a
    running benchmark except by getting ``503 benchmark_busy`` on its next
    POST; the playbook literally said "poll the job_id you started".
    """
    jobs = _benchmark_jobs(_state(request)).all()
    return {"jobs": [job.to_dict() for job in reversed(jobs)], "count": len(jobs)}


@router.get("/benchmark/jobs/{job_id}")
async def benchmark_job(job_id: str, request: Request) -> dict[str, Any]:
    return _require_job(_state(request), job_id).to_dict()


@router.delete("/benchmark/jobs/{job_id}")
async def cancel_benchmark_job(job_id: str, request: Request) -> dict[str, Any]:
    """Ask a running job to stop.

    The stop happens at a mode boundary rather than mid-load: killing a
    half-started llama-server would leak a child process and leave the model's
    device override unrestored, which is exactly the surprise this subsystem
    must not create.
    """
    job = _require_job(_state(request), job_id)
    if job.state != "running":
        return {**job.to_dict(), "canceled": False}
    job.cancel_event.set()
    return {**job.to_dict(), "canceled": True}


@router.get("/tested-configs")
async def tested_configurations(
    request: Request, model: str | None = Query(None), limit: int = Query(1000, ge=1, le=5000)
) -> dict[str, Any]:
    """What has really run here: one entry per model and configuration, newest first (D114).

    Read from the saved benchmarks (``limit``: how many runs to look at) and the library as it
    is now, so a removed or replaced model is not in it. ``pp_tps`` and ``tg_tps`` are tokens
    per second for the prompt and the generation, over ``pp_tokens`` and ``tg_tokens``.
    """
    state = _state(request)
    records = state.registry.all()
    if model is not None:
        record = state.registry.resolve(model)
        if record is None:
            raise ModelNotFoundError(model, known=state.registry.known_ids())
        records = [record]
        rows = await asyncio.to_thread(state.db.list_benchmarks, record.id, limit)
    else:
        rows = await asyncio.to_thread(state.db.list_benchmarks, None, limit)
    found = tested_configs(rows, records)
    return {"configs": found, "count": len(found)}


@router.get("/models/{model_id:path}/benchmarks")
async def list_model_benchmarks(
    model_id: str, request: Request, limit: int = Query(10, ge=1, le=100)
) -> dict[str, Any]:
    """Persisted benchmark history for one model, newest first."""
    state = _state(request)
    record = state.registry.resolve(model_id)
    if record is None:
        raise ModelNotFoundError(model_id, known=state.registry.known_ids())
    rows = await asyncio.to_thread(state.db.list_benchmarks, record.id, limit)
    return {
        "model_id": record.id,
        "benchmarks": [{"id": row["id"], "ts": row["ts"], "report": row["report"]} for row in rows],
    }


# ---------------------------------------------------------------------------
# Parallel benchmark (WP19 / D37)
# ---------------------------------------------------------------------------


def _parallel_benchmarker(state: Any) -> ParallelBenchmarker:
    """The process-wide parallel benchmarker, created on first use.

    Shares the placement benchmarker's lock rather than owning one: two
    measurement runs at once compete for exactly the resource each is
    measuring, and a concurrency sweep is no less a benchmark than a placement
    sweep.
    """
    # The factory lives in core so the MCP tool reaches the SAME object: two
    # runners would be two locks, which is no lock. `_benchmarker` is called
    # first so the placement benchmarker is this route's usual singleton rather
    # than one the factory happens to create.
    _benchmarker(state)
    return parallel_bench.for_state(state)


@router.post("/models/{model_id:path}/benchmark-parallel")
async def start_parallel_benchmark(
    model_id: str, request: Request, payload: dict[str, Any] | None = Body(None)
) -> JSONResponse:
    """Measure how many parallel slots this model is worth running (WP19).

    Loads the model once at the chosen placement with as many slots as it holds,
    fires 1 / 2 / 4 / 8 concurrent completions, records the curve, and leaves the
    rig as it found it. A background job for the same reason the placement
    benchmark is one -- minutes of loading and generating past any HTTP timeout
    -- and pollable through the same ``/api/benchmark/jobs/{job_id}``.

    Body: ``mode`` (a hardware-mode key such as ``dual_5090``), ``devices``,
    ``ctx_size``, ``kv_cache_type``, ``streams``, ``prompt_tokens``,
    ``max_tokens``. All optional; the default is the placement's own optimal on
    the planner's choice of cards, which is the load the catalog recommends and
    therefore the one worth measuring.
    """
    state = _state(request)
    record = state.registry.resolve(model_id)
    if record is None:
        raise ModelNotFoundError(model_id, known=state.registry.known_ids())
    # D66: refused before the 202, like a bad argument -- see start_benchmark.
    state.manager.arch_check(record.id)

    data = payload or {}
    mode = data.get("mode")
    if mode is not None and not isinstance(mode, str):
        raise BadRequestError("'mode' must be a hardware-mode key or null", param="mode")
    devices = data.get("devices")
    if devices is not None and not (
        isinstance(devices, list) and all(isinstance(d, int) for d in devices)
    ):
        raise BadRequestError("'devices' must be a list of CUDA indices or null", param="devices")
    streams = data.get("streams")
    if streams is not None and not (
        isinstance(streams, list) and all(isinstance(n, int) and n >= 1 for n in streams)
    ):
        raise BadRequestError(
            "'streams' must be a list of positive concurrency levels or null", param="streams"
        )
    ctx_size = data.get("ctx_size")
    if ctx_size is not None:
        ctx_size = _positive_int(ctx_size, 0, "ctx_size")
    prompt_tokens = _positive_int(data.get("prompt_tokens"), DEFAULT_PROMPT_TOKENS, "prompt_tokens")
    max_tokens = _positive_int(data.get("max_tokens"), PARALLEL_MAX_TOKENS, "max_tokens")
    # The same validation an ordinary load gets, BEFORE the 202: a bad cache
    # type or a CUDA index this box does not have would otherwise be accepted
    # here and fail minutes later inside the job, where the caller has to go
    # and read it off /api/benchmark/jobs.
    validate_load_args(
        ctx_size=ctx_size,
        parallel=None,
        kv_cache_type=data.get("kv_cache_type"),
        kv_cache_type_v=data.get("kv_cache_type_v"),
        devices=devices,
        known_devices=state.manager._known_devices(),
    )

    runner = _parallel_benchmarker(state)
    # Refused here, as a 503 with retry_after_s, rather than accepted as a job
    # that fails on its first line: the MCP tool answers the same way, and a
    # caller polling a job for "the server was busy" learns it minutes late.
    runner.refuse_if_busy()
    levels = [int(n) for n in (streams or DEFAULT_STREAMS)]
    job = _benchmark_jobs(state).create(record.id, [str(n) for n in sorted(set(levels))])
    job.task = asyncio.create_task(
        _run_parallel_job(
            state,
            runner,
            record,
            job,
            mode=mode,
            devices=devices,
            ctx_size=ctx_size,
            kv_cache_type=data.get("kv_cache_type"),
            kv_cache_type_v=data.get("kv_cache_type_v"),
            streams=levels,
            prompt_tokens=prompt_tokens,
            max_tokens=max_tokens,
        ),
        name=f"sf-parallel-{job.job_id}",
    )
    return JSONResponse(
        {"job_id": job.job_id, "model_id": record.id, "streams": sorted(set(levels)), "mode": mode},
        status_code=202,
    )


async def _run_parallel_job(
    state: Any,
    runner: ParallelBenchmarker,
    record: Any,
    job: BenchmarkJob,
    **kwargs: Any,
) -> None:
    """Drive one parallel sweep to a terminal state; never lets one escape.

    Deliberately the same job table and the same terminal-state handling as the
    placement benchmark: a client that already polls ``/api/benchmark/jobs`` has
    nothing new to learn, and a second job mechanism would be a second set of
    ways to leak a running task.
    """
    try:
        report = await runner.run(
            record, on_progress=job.on_progress, cancel_event=job.cancel_event, **kwargs
        )
    except asyncio.CancelledError:
        job.state = "canceled"
        job.error = "parallel benchmark canceled"
        raise
    except StudioForgeError as exc:
        job.state = "failed"
        job.error = exc.message
        log.warning("parallel benchmark job failed", job_id=job.job_id, error=exc.message)
    except Exception as exc:
        job.state = "failed"
        job.error = str(exc)
        log.error("parallel benchmark job failed", job_id=job.job_id, error=str(exc))
    else:
        job.report = report.to_dict()
        job.phase = "done"
        job.fraction = 1.0
        job.state = "canceled" if job.cancel_event.is_set() else "completed"


@router.get("/models/{model_id:path}/parallel-observations")
async def list_parallel_observations(
    model_id: str, request: Request, limit: int = Query(64, ge=1, le=500)
) -> dict[str, Any]:
    """The measured slot sweeps behind this model's ``recommended_parallel``."""
    state = _state(request)
    record = state.registry.resolve(model_id)
    if record is None:
        raise ModelNotFoundError(model_id, known=state.registry.known_ids())
    # Through the manager, which answers [] for a data directory that predates
    # the table (or a test's db=None) instead of a 500.
    rows = await asyncio.to_thread(state.manager.parallel_observations, record.id, limit=limit)
    return {"model_id": record.id, "observations": rows}


def _monitor_issues(manager: Any) -> int:
    """Monitored runs with an open issue (D95); 0 for a manager without a monitor."""
    runner = getattr(manager, "monitor", None)
    return int(runner.issue_count()) if runner is not None else 0
