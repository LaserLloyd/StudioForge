"""FastAPI application factory and wiring.

The app object carries the composed system on ``app.state`` (config, db,
registry, planner, supervisor, manager, engine manager, downloader, http
client) so route handlers stay thin and tests can build the whole stack with
substituted parts.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import re
import time
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from studioforge import __version__
from studioforge.api import (
    admin_routes,
    anthropic_routes,
    backup_routes,
    broker_routes,
    engines_routes,
    health_routes,
    lmstudio_routes,
    mgmt_routes,
    model_files_routes,
    native_routes,
    notices_routes,
    openai_routes,
    responses_routes,
    security_routes,
    usage_routes,
)
from studioforge.api.auth import (
    check_request,
    extract_key,
    extract_pin,
    is_mcp_path,
    origin_allowed,
    principal_of,
    request_path,
    required_scope,
)
from studioforge.api.identity import IdentityMiddleware
from studioforge.api.problem import error_response
from studioforge.auditlog import AuditLog
from studioforge.authkeys import key_warnings, lapse_notice
from studioforge.build import build_id
from studioforge.config import Config, load_config
from studioforge.core.accounts import AccountStore
from studioforge.core.benchmark import _display_name
from studioforge.core.broker_reading import commit_charge
from studioforge.core.broker_runtime import build_broker
from studioforge.core.downloader import Downloader
from studioforge.core.engine import EngineManager, same_tag
from studioforge.core.engine_library import EngineLibrary, protected_tags
from studioforge.core.gpu import probe_for_config
from studioforge.core.health import PROBE_MAX_TOKENS, PROBE_TIMEOUT_S, deep_health
from studioforge.core.held_secrets import HeldSecrets
from studioforge.core.key_notices import KeyNotices
from studioforge.core.leases import LeaseBook, configure_holder_kinds
from studioforge.core.manager import ModelManager
from studioforge.core.metrics import GatewayMetrics
from studioforge.core.notices import NoticeService, NoticeStore
from studioforge.core.planner import Planner
from studioforge.core.registry import Registry
from studioforge.core.supervisor import Supervisor
from studioforge.core.updater import Updater
from studioforge.core.usage import UsageMiddleware, UsageRecorder
from studioforge.db import Database
from studioforge.error_catalog import HTTP_STATUS_CODES, envelope_extras
from studioforge.errors import AuthError, StudioForgeError
from studioforge.logging import configure_logging, get_logger

log = get_logger(__name__)


#: Paths that answer during the boot without waiting for the first library
#: scan: liveness for the watchdog/tray/load balancers, and the API docs.
_NO_BOOT_WAIT_PATHS = frozenset(
    {
        "/health",
        "/healthz",
        "/api/health",
        "/docs",
        "/openapi.json",
        "/v2/health/live",
        "/v2/health/ready",
    }
)

#: Refusals an operator should see in a WARNING filter (D64, CR-3): the ones
#: whose documented client behaviour is to stop and escalate or change the
#: request, never to retry unchanged. ``lease_conflict`` is the terminal end of
#: the D56 vacate protocol (1,745 of them at INFO between 09-04 and 09-12, where
#: no filter saw them); ``insufficient_vram`` is "it does not fit" and is not
#: retryable. An explicit list, not a status-code heuristic: the status of a
#: refusal says how HTTP should carry it, not how much an operator cares.
#: ``unsupported_architecture`` (D66) is a model the installed llama.cpp build
#: cannot load at all -- an operator's problem, however patiently it is asked.
WARNING_REJECTION_CODES = frozenset(
    {"lease_conflict", "insufficient_vram", "unsupported_architecture"}
)

#: The wait-and-retry family (D64, CR-3): exactly the StudioForge codes
#: ``docs/OPENCLAW-RIG.md`` lists as "wait and retry unchanged", each carrying
#: ``retry_after_s``. Routine by definition, so INFO -- even the 503s and the
#: 507 ``gpu_leased``, which used to be logged as ERROR "request failed" only
#: because their status is >= 500, burying real faults under busy signals.
RETRY_REJECTION_CODES = frozenset(
    {
        "priority_hold",
        "model_busy",
        "benchmark_busy",
        "model_benchmarking",
        "lease_vacating",
        "gpu_leased",
    }
)


def log_rejection(exc: StudioForgeError) -> None:
    """Log a refused request at the level its code means (D64, CR-3).

    WARNING for :data:`WARNING_REJECTION_CODES`, INFO for
    :data:`RETRY_REJECTION_CODES`; any other code keeps the status rule --
    ERROR ``request failed`` for a 5xx (a fault), INFO ``request rejected``
    below that.
    """
    if exc.code in WARNING_REJECTION_CODES:
        log.warning("request rejected", error=exc.message, code=exc.code, status=exc.status_code)
    elif exc.code in RETRY_REJECTION_CODES:
        log.info("request rejected", error=exc.message, code=exc.code, status=exc.status_code)
    elif exc.status_code >= 500:
        log.error("request failed", error=exc.message, code=exc.code, type=exc.error_type)
    else:
        log.info("request rejected", error=exc.message, code=exc.code)


#: One "auth refused" line per (address, code) per this many seconds; the
#: refusals in between are counted and reported on the next line as
#: ``suppressed``. A locked-out client retrying in a loop would otherwise write a
#: line per request.
AUTH_REFUSAL_LOG_INTERVAL_S = 10.0
#: Ceiling on the (address, code) pairs the throttle remembers; past it the
#: table starts over (a spray from many addresses must not grow it unbounded).
_AUTH_REFUSAL_MAX_TRACKED = 1024
_auth_refusal_seen: dict[tuple[str, str], list[float]] = {}


def _short_header(request: Request, name: str, limit: int = 64) -> str | None:
    """A request header trimmed for a log line: printable ASCII only, ``limit`` chars."""
    raw = request.headers.get(name)
    if not raw:
        return None
    cleaned = "".join(ch for ch in raw.strip() if 32 <= ord(ch) < 127)
    return cleaned[:limit] or None


def log_auth_refusal(request: Request, exc: StudioForgeError) -> None:
    """Log a request the auth middleware refused: which rule, from where, as whom.

    Until this line, a refused credential (401), a scope refusal (403), the
    per-address lockout (429 ``too_many_credential_attempts``) and a key over
    its rate limit (429 ``key_rate_limited``) left no trace but a metrics
    counter: on 2026-11-15 a client's lockout stopped a long run and nothing
    on the server could say which rule fired or which caller tripped it.

    Never logs the credential. It logs the refusal code and status, method and
    path, the peer address, the ``X-SF-Client`` label and user agent (trimmed),
    the message (which names a key only for revoked, expired and rate-limited
    keys) and ``retry_after_s``. WARNING for 401 and 429, INFO otherwise;
    throttled per (address, code) to one line every
    :data:`AUTH_REFUSAL_LOG_INTERVAL_S`.
    """
    peer = request.client.host if request.client else "-"
    code = str(exc.code or "")
    now = time.monotonic()
    seen = _auth_refusal_seen.get((peer, code))
    if seen is not None and now - seen[0] < AUTH_REFUSAL_LOG_INTERVAL_S:
        seen[1] += 1
        return
    suppressed = int(seen[1]) if seen is not None else 0
    if len(_auth_refusal_seen) >= _AUTH_REFUSAL_MAX_TRACKED:
        _auth_refusal_seen.clear()
    _auth_refusal_seen[(peer, code)] = [now, 0.0]
    fields: dict[str, Any] = {
        "code": code,
        "status": exc.status_code,
        "method": request.method,
        "path": request.url.path,
        "peer": peer,
        "client": _short_header(request, "x-sf-client"),
        "user_agent": _short_header(request, "user-agent", 96),
        "error": exc.message,
    }
    retry = exc.details.get("retry_after_s") if isinstance(exc.details, dict) else None
    if retry is not None:
        fields["retry_after_s"] = retry
    if suppressed:
        fields["suppressed"] = suppressed
    if exc.status_code in (401, 429):
        log.warning("auth refused", **fields)
    else:
        log.info("auth refused", **fields)


#: How long a request waits for the boot's first library scan (D33). A cold
#: scan of a large library is tens of seconds; past this the request proceeds
#: against whatever is indexed so far, and /health says why.
SCAN_WAIT_S = 60.0


def _route_label(scope: Mapping[str, Any]) -> str:
    """The route *template* a request matched (``/api/models/{model_id}/load``), not its URL.

    Metric labels must be bounded by the code, not by the traffic. The matched
    route's own ``path`` is the template, so nothing is rebuilt by substituting
    parameter values into the URL (a value such as ``a`` or ``api`` that repeats a
    substring of the path would mislabel it). A router included with a prefix
    stores a path without it; the prefix is recovered as the part of the real path
    in front of the route's own anchored pattern.
    """
    route = scope.get("route")
    template = getattr(route, "path", None)
    if not template:
        return "(unmatched)"
    prefix = ""
    regex = getattr(route, "path_regex", None)
    if regex is not None:
        path = str(scope.get("path", ""))
        pattern = regex.pattern.removeprefix("^")
        found = re.search(pattern, path)
        if found and found.end() == len(path):
            prefix = path[: found.start()]
    # ``{model_id:path}`` -> ``{model_id}``: the converter is routing detail, not label.
    return prefix + re.sub(r"\{(\w+):\w+\}", r"{\1}", str(template))


_MUTATING = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def _audited(method: str, path: str, config: Config) -> bool:
    """Whether a request is an admin mutation worth an audit line.

    Every mutating route an ``admin`` scope is needed for, plus the LM Studio
    native model verbs (load/unload/download). Inference traffic is not audited
    (volume, and the content is not the point) and neither is MCP here: its
    mutating tool calls are audited per tool by ``mcp_policy``.
    """
    if method not in _MUTATING or is_mcp_path(path, config):
        return False
    return required_scope(method, path, config) in {"admin", "models"} or path.startswith(
        "/api/v1/models/"
    )


#: Refusals of a credential itself. Audited on EVERY route when a credential was
#: actually presented (D101): a wrong, revoked or expired key tried against
#: ``GET /v1/models`` is the same event as one tried against ``PATCH /api/config``.
_CREDENTIAL_REFUSALS = frozenset(
    {
        "invalid_api_key",
        "invalid_mcp_pin",
        "api_key_revoked",
        "api_key_expired",
        "too_many_credential_attempts",
    }
)


def _audited_refusal(request: Request, exc: StudioForgeError) -> bool:
    """Whether a refusal belongs in the audit log even though the route is a read.

    A credential that was refused, and a known caller asking for more than its
    scope. Not a request that simply carried no credential (a poller would fill
    the log with nothing), and not a rate limit.
    """
    code = str(exc.code or "")
    if code == "permission_denied":
        return True
    if code in _CREDENTIAL_REFUSALS:
        return bool(extract_key(request) or extract_pin(request))
    return False


def _refusal_detail(exc: StudioForgeError) -> str:
    """The refusal's code, plus the sentence naming the key for a key we know."""
    code = str(exc.code or "")
    if code in {"api_key_revoked", "api_key_expired"}:
        return f"{code}: {exc.message}"
    return code


class AuthMiddleware(BaseHTTPMiddleware):
    """Applies authentication and scopes to every route in one place -- and holds
    every request but liveness until the boot's first library scan is in (D33),
    so a client that connects the moment the port answers is not told the
    library is empty or a model does not exist.

    Also the two cross-cutting security duties of the gateway: the Origin check
    on the MCP endpoint (a browser page not on the allowlist gets 403 before any
    credential is looked at) and the audit line for every admin mutation."""

    def __init__(self, app: Any, config: Config) -> None:
        super().__init__(app)
        self.config = config

    def _audit(self, request: Request, *, result: str, detail: str | None = None) -> None:
        audit = getattr(request.app.state, "audit", None)
        if audit is None:
            return
        principal = principal_of(request)
        client = request.client.host if request.client else None
        path = request_path(request)
        target = getattr(request.state, "audit_target", None) or path
        audit.record(
            actor=principal.actor if principal else "anonymous",
            action=f"api.{request.method} {path}",
            target=str(target),
            result=result,
            surface="api",
            peer=client,
            detail=detail,
        )

    async def dispatch(self, request: Request, call_next: Any) -> Any:
        method = request.method.upper()
        path = request_path(request)
        if method != "OPTIONS" and is_mcp_path(path, self.config):
            origin = request.headers.get("origin")
            if not origin_allowed(origin, self.config.server.cors_origins):
                refusal = AuthError(
                    f"Refused: the request's Origin '{origin}' is not allowed to reach the MCP "
                    "endpoint. Call MCP from a non-browser client (no Origin header) or from a "
                    "loopback page, or add the page's origin to server.cors_origins.",
                    code="origin_not_allowed",
                    status_code=403,
                )
                log.warning("mcp request refused: Origin not allowed", origin=origin, path=path)
                self._audit(request, result="denied", detail=f"origin {origin}")
                return JSONResponse(refusal.to_payload(), status_code=403)
        audited = _audited(method, path, self.config)
        metrics = getattr(request.app.state, "metrics", None)
        started = time.monotonic()
        if metrics is not None:
            metrics.begin()
        broker = getattr(request.app.state, "broker", None)
        if broker is not None:
            refused = broker_routes.credential_in_url(request, path)
            if refused is not None:
                return refused
        try:
            check_request(request, self.config)
        except StudioForgeError as exc:
            headers: dict[str, str] = {}
            if exc.status_code == 429 and exc.details.get("retry_after_s"):
                # The middleware short-circuits before the exception handler
                # below ever runs, so the header has to be set here too or a
                # locked-out client gets the wait only in the JSON body.
                headers["Retry-After"] = str(exc.details["retry_after_s"])
            log_auth_refusal(request, exc)
            if audited or _audited_refusal(request, exc):
                self._audit(request, result="denied", detail=_refusal_detail(exc))
            if metrics is not None:
                metrics.observe(method, "(rejected)", exc.status_code, time.monotonic() - started)
            return error_response(request, exc.to_payload(), exc.status_code, headers)
        if path not in _NO_BOOT_WAIT_PATHS:
            await wait_for_boot(request.app.state, timeout_s=SCAN_WAIT_S, scan_only=True)
        unknown = leases_refusal(request.app.state, method, path)
        if unknown is not None:
            wait = {"Retry-After": str(unknown.details["retry_after_s"])}
            return error_response(request, unknown.to_payload(), 503, wait)
        try:
            response = None
            if broker is not None and broker.mode == "enforce":
                response = await broker_routes.check_inference(request, path)
            if response is None:
                response = await call_next(request)
        except Exception as exc:
            # An unhandled error is answered outside this middleware, so without
            # this line a change that crashed half way left no audit trail (D101).
            if audited:
                self._audit(request, result="error", detail=f"HTTP 500 {type(exc).__name__}")
            raise
        if metrics is not None:
            metrics.observe(
                method,
                _route_label(request.scope),
                response.status_code,
                time.monotonic() - started,
            )
        principal = principal_of(request)
        if principal is not None and self.config.server.identity_headers:
            # The program that holds a key is the one that has to act before it lapses,
            # and the owner's keys page is not somewhere it looks (D101).
            notice = lapse_notice(principal)
            if notice:
                response.headers["X-SF-Key-Notice"] = notice
        if audited:
            self._audit(
                request,
                result="ok" if response.status_code < 400 else "error",
                detail=None if response.status_code < 400 else f"HTTP {response.status_code}",
            )
        return response


#: Strong references to in-flight post-download scan tasks, keyed by download
#: group. Two jobs in one: the event loop holds only weak references to tasks,
#: so without this a scan scheduled by the completion callback could be
#: garbage-collected mid-flight and simply never run -- the download would say
#: "completed" and the model would stay invisible. And keying by group
#: deduplicates: re-enqueueing an already-complete multi-shard group emits one
#: "completed" event per file, which would otherwise queue one full library
#: scan per shard.
_RESCAN_TASKS: dict[str, asyncio.Task[Any]] = {}


def _forget_rescan_task(task: asyncio.Task[Any], *, group_id: str) -> None:
    if _RESCAN_TASKS.get(group_id) is task:
        _RESCAN_TASKS.pop(group_id, None)


def _file_in_use_check(supervisor: Any, registry: Any) -> Any:
    """ "Does a loaded model have this file open?" for the downloader.

    A forced re-download unlinks the destination first, and the quarantine path
    renames it; doing either to a file llama-server has mmapped is worse than
    refusing the download.

    **This guard did not work.** It called ``supervisor.all()``, which does not
    exist -- the method is ``supervisor.list()``. Every call therefore raised
    ``AttributeError``, and at the one call site that mattered
    (``Downloader.enqueue`` with ``force=True``) the exception either propagated
    as an opaque 500 or, worse, the guard was simply never reached, so a forced
    download could unlink the weights of a *running* model. Nothing failed
    loudly enough to be noticed, because the guard only fires on a path nobody
    exercises until the day it matters.

    A raising predicate must not decide "not in use" by accident either, so the
    supervisor and registry calls are wrapped: an unreadable registry answers
    *conservatively*. Returning False on an error would mean "go ahead, delete
    it", which is the wrong default for a question about live weights.
    """

    def check(path: Any) -> bool:
        try:
            target = Path(path).resolve()
        except OSError:  # pragma: no cover - unresolvable path
            return False
        try:
            instances = supervisor.list()
        except Exception as exc:  # noqa: BLE001 - see the docstring: be conservative
            log.warning("could not list loaded models; treating the file as in use", error=str(exc))
            return True
        for instance in instances:
            try:
                record = registry.resolve(instance.model_id)
            except Exception:  # noqa: BLE001 - one unresolvable model is not an answer
                continue
            if record is None:
                continue
            files = [*getattr(record, "shards", []), record.mmproj_path]
            # A speculative-decoding child holds its draft model's files open too.
            settings = getattr(record, "settings", None)
            files.append(getattr(settings, "mtp_draft_file", None))
            draft = getattr(settings, "draft_model_id", None)
            draft_record = registry.resolve(draft) if draft else None
            files.extend(getattr(draft_record, "shards", None) or [])
            for candidate in files:
                if candidate is None:
                    continue
                try:
                    if Path(candidate).resolve() == target:
                        return True
                except OSError:  # pragma: no cover
                    continue
        return False

    return check


def _tag_in_use_check(supervisor: Any, engine_manager: Any) -> Any:
    """ "Which loaded models are running this engine build?" for the installer.

    A reinstall over an already-present tag re-extracts the zip over a directory
    whose ``llama-server.exe`` a running child holds open: on Windows that is a
    ``WinError 32`` partway through the extraction, which is how a live engine
    directory ends up half-overwritten (D49-7). The installer refuses instead,
    naming the models that would have to be unloaded first, and this is where it
    gets the names.

    **The attribution is exact since D50**, and it was not before. An instance
    used to record only the tag it was *asked* for, and the overwhelmingly
    common load asks for nothing -- ``engine_tag`` is ``None``, "whatever was
    active at spawn" -- with no record of what that turned out to be, so a
    ``None`` was attributed to whatever is active *now*. Right up until somebody
    activated a different build: a child launched from b1 and still running it
    was then counted against b2, and reinstalling b1 over its own open
    ``llama-server.exe`` was not refused. The supervisor now stamps
    :attr:`~studioforge.types.InstanceInfo.resolved_engine_tag` at spawn, so
    that guess is only the fallback for an instance predating the stamp (or one
    whose engine could not be identified), where the old approximation stands.

    Failure is answered conservatively, like :func:`_file_in_use_check`: a
    supervisor that cannot be listed reports a placeholder holder rather than
    "nothing is using it", because the wrong answer here overwrites a running
    binary.
    """

    def in_use(tag: str) -> list[str]:
        wanted = str(tag)
        try:
            instances = supervisor.list()
        except Exception as exc:  # noqa: BLE001 - see the docstring: be conservative
            log.warning(
                "could not list loaded models; treating the engine as in use",
                engine_tag=wanted,
                error=str(exc),
            )
            return ["(could not list loaded models)"]
        try:
            active = engine_manager.active()
            active_tag = active.tag if active is not None else None
        except Exception as exc:  # noqa: BLE001 - an unreadable active.json is not fatal
            log.warning("could not read the active engine", error=str(exc))
            active_tag = None
        holders: list[str] = []
        for instance in instances:
            launched_with = (
                getattr(instance, "resolved_engine_tag", None)
                or getattr(instance, "engine_tag", None)
                or active_tag
            )
            if same_tag(launched_with, wanted):
                holders.append(instance.model_id)
        return holders

    return in_use


def _engine_tag_resolver(engine_manager: Any) -> Any:
    """ "Which build does a request for this tag actually land on?" (D50).

    The supervisor stamps the answer on every child it starts, so "activate +
    reload" can skip the residents that are already current instead of
    restarting all of them -- twice, when the button is double-clicked.

    ``None`` in means "whatever is active", which is what nearly every load
    asks for; a pinned tag is looked up so that a pin naming a build that is
    not installed comes back as itself rather than as the active one -- the
    spawn is going to fail on that pin a moment later, and the recorded tag
    should say what it tried, not what it would have used instead. ``None`` out
    means the engine could not be identified at all, which every reader treats
    as "cannot prove this child is current".
    """

    def resolve(tag: str | None) -> str | None:
        try:
            info = engine_manager.get(tag) if tag else engine_manager.active()
        except Exception as exc:  # noqa: BLE001 - naming a build is never fatal
            log.warning("could not resolve the engine tag", engine_tag=tag, error=str(exc))
            return tag
        if info is None:
            return tag
        return str(info.tag)

    return resolve


def rescan_when_group_completes(downloader: Any, registry: Any) -> Any:
    """Progress callback that rescans the registry when a download group finishes.

    Without this, a completed download sits on disk invisible to ``/v1/models``,
    the Models tab and the MCP ``list_models`` tool until someone happens to run
    a manual scan -- while the queue says "completed" and the ``download_model``
    tool's own docstring promises the model will appear. The scan runs off the
    event loop (it stats and parses GGUF headers) and only when the *whole*
    group is complete: a model missing shard 3 of 5 is not a model.

    The callback must never raise: the downloader drops a subscriber that
    throws, which would silently disable this for every later download.
    """
    from studioforge.core.downloader import DownloadProgress

    def _on_progress(progress: DownloadProgress) -> None:
        if progress.status != "completed":
            return
        try:
            if downloader.group_status(progress.group_id) != "completed":
                return
        except Exception:  # noqa: BLE001 - a status hiccup must not kill the subscriber
            return

        def _scan() -> None:
            try:
                result = registry.scan()
                log.info(
                    "registry rescanned after download",
                    group_id=progress.group_id,
                    added=len(result.added),
                )
            except Exception as exc:  # noqa: BLE001 - never propagate into the transfer task
                log.warning(
                    "post-download registry scan failed; run a manual scan",
                    group_id=progress.group_id,
                    error=str(exc),
                )

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            _scan()
        else:
            pending = _RESCAN_TASKS.get(progress.group_id)
            if pending is not None and not pending.done():
                return
            task = loop.create_task(asyncio.to_thread(_scan))
            _RESCAN_TASKS[progress.group_id] = task
            task.add_done_callback(
                functools.partial(_forget_rescan_task, group_id=progress.group_id)
            )

    return _on_progress


async def _reclaim_orphaned_engines(state: Any) -> None:
    """Kill leaked ``llama-server`` processes before this server does anything.

    Runs after the supervisor exists and **before** models are auto-loaded, for
    the obvious reason: a leaked child holding 15 GiB makes the first pinned
    load fail with an insufficient-VRAM rejection that names no cause.

    Only orphans are killed -- our engine binary, our engines directory, and a
    dead parent. That combination cannot be anyone else's process, so the sweep
    is safe by construction; a llama-server belonging to a *live* process
    (another instance, a test run) is left alone and shows up in
    ``/api/vram/holders`` instead. See DECISIONS.md D23.

    Never fatal. A boot that stops because the safety sweep failed would be a
    worse bug than the leak it was cleaning up.
    """
    from studioforge.core.vram_holders import reclaim_orphans

    try:
        actions = await asyncio.to_thread(
            reclaim_orphans,
            state.config.engines_dir,
            own_pids=state.supervisor.child_pids(),
        )
    except Exception as exc:  # noqa: BLE001 - a failed sweep must not stop startup
        log.warning("orphan engine sweep failed", error=str(exc))
        return
    if actions:
        log.warning(
            "reclaimed orphaned llama-server processes left over from a previous run",
            count=len(actions),
            killed=sum(1 for action in actions if action.get("killed")),
            pids=[action["pid"] for action in actions],
        )


#: How often the watchdog's key list is compared with the key table.
KEY_LIST_CHECK_S = 5.0


async def _keep_key_list(accounts: Any) -> None:
    """Keep ``keys.snapshot.json`` in step with the key table (D101).

    A revocation made with the CLI, a write that failed because the file was in use, an
    older list that overtook a newer one: whatever happened, the file is right again
    within seconds.
    """
    while True:
        await asyncio.sleep(KEY_LIST_CHECK_S)
        try:
            await asyncio.to_thread(accounts.repair_snapshot)
        except Exception as exc:  # noqa: BLE001 - the next round may do better
            log.warning("could not check the watchdog's key list", error=str(exc))


class BootStatus:
    """Where startup is, for /health and for the routes that wait on it.

    ``phase`` is a short human string (``"scanning models"``, ``"installing
    engine b10425"``, ``"ready"``); ``scanned`` fires when the registry has its
    first index and ``done`` when the whole boot has run -- successfully or
    not, so nothing that waits on it can wait forever.
    """

    def __init__(self) -> None:
        self.phase = "starting"
        self.started_at = time.time()
        self.finished_at: float | None = None
        self.error: str | None = None
        self.scanned = asyncio.Event()
        self.done = asyncio.Event()
        #: The leases from before the restart are not back yet. Until they are, nobody may be told
        #: that there are none, or be given a card that one of them holds.
        self.leases_pending = False

    def set_phase(self, phase: str) -> None:
        self.phase = phase
        log.info("boot phase", phase=phase, elapsed_s=round(time.time() - self.started_at, 1))

    def set_progress(self, phase: str) -> None:
        """Update the phase text without a log line (per-tick progress)."""
        if self.phase != phase:
            self.phase = phase

    def finish(self, error: str | None = None) -> None:
        self.error = error
        self.finished_at = time.time()
        self.phase = "ready" if error is None else f"failed: {error}"
        self.leases_pending = False
        self.scanned.set()
        self.done.set()

    @property
    def ready(self) -> bool:
        return self.done.is_set()

    def snapshot(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "ready": self.ready,
            "elapsed_s": round((self.finished_at or time.time()) - self.started_at, 1),
            "error": self.error,
        }


#: How often an unreadable lease table is tried again during the start, and how long the start waits
#: for it. After that the server serves the models it can, which is none on a GPU.
LEASES_RETRY_S = 2.0
LEASES_START_WAIT_S = 60.0
#: How often the table is looked at while the server runs, readable or not.
LEASES_CHECK_S = 30.0
#: The owner's way out (``mgmt_routes.declare_leases_empty``).
DECLARE_PATH = "/api/leases/declare-empty"
#: Routes that read or change the lease book.
LEASE_PATHS = ("/api/leases", "/api/status", "/api/broker/")


def leases_refusal(state: Any, method: str, path: str) -> StudioForgeError | None:
    """Why this call cannot be answered while the leases are not known. ``None``: it can."""
    path = path.rstrip("/")
    if path == DECLARE_PATH:
        return None
    boot = getattr(state, "boot", None)
    book = getattr(getattr(state, "manager", None), "leases", None)
    declared = getattr(book, "declared", False)
    pending = getattr(boot, "leases_pending", False) and not declared
    if pending and path.startswith(LEASE_PATHS):
        return StudioForgeError(
            "The server is starting and has not read its leases yet. Retry in a moment; "
            "leases from before the restart are still valid.",
            code="server_starting",
            status_code=503,
            details={"retry_after_s": 2},
        )
    if not isinstance(book, LeaseBook) or not book.blocked or not path.startswith("/api/leases"):
        return None
    lost = path.split("/")[3] in book.lost if path.count("/") > 2 else False
    if book.known and not lost and not (method == "POST" and path == "/api/leases"):
        return None  # the book is right, only its table is away: holders renew and leave as ever
    try:
        book.refuse_if_blocked()
    except StudioForgeError as exc:
        return exc
    return None


async def _watch_leases(state: Any) -> None:
    """Look at the lease table for as long as the server runs, and say loudly when it is away."""
    while True:
        await asyncio.sleep(LEASES_CHECK_S)
        try:
            await state.manager.check_leases()
        except Exception as exc:  # noqa: BLE001 - the next look comes
            log.error("the lease table could not be looked at", error=repr(exc))
        tell_lease_table(state)


def tell_lease_table(state: Any) -> None:
    table, told = state.manager.leases.table, getattr(state, "lease_table_told", "ok")
    if table == told:
        return
    state.lease_table_told = table
    notices = getattr(state, "notices", None)
    if table == "ok":
        log.info("the GPU leases can all be read again")
        if notices is not None:
            notices.clear("leases:unreadable")
        return
    log.error("the table of GPU leases cannot be read", treated_as=table)
    if notices is None:
        return
    from studioforge.core.notices import Condition

    notices.clear("leases:unreadable")
    if table == "damaged_rows":
        damaged = [x for x in state.manager.leases.all() if x.id in state.manager.leases.damaged]
        rows = ", ".join(f"{x.id} (GPU {', '.join(str(d) for d in x.devices)})" for x in damaged)
        notices.report(
            Condition(
                "leases:unreadable",
                "leases",
                "error",
                "GPU leases",
                f"Stored GPU leases are damaged: {rows}. Those GPUs count as leased by somebody "
                "unknown; the others work as ever.",
                "If no program uses them: `sfctl leases declare-empty`, or the button on the "
                "Status page.",
            )
        )
        return
    blocked = table == "unreadable"
    notices.report(
        Condition(
            "leases:unreadable",
            "leases",
            "error" if blocked else "warning",
            "GPU leases",
            "The table of GPU leases cannot be read. "
            + (
                "Every GPU counts as leased: nothing is loaded or leased, loaded models serve on."
                if blocked
                else "It was declared empty, so models load; leases do not survive a restart now."
            ),
            "Look at the disk and the database in the data directory; the server tries again every "
            "30 s and recovers by itself."
            + (
                " If you know that no program holds a GPU: `sfctl leases declare-empty`, or the "
                "button on the Status page."
                if blocked
                else ""
            ),
        )
    )


async def wait_for_boot(state: Any, *, timeout_s: float, scan_only: bool = False) -> bool:
    """Block until the boot has scanned (or finished), or ``timeout_s`` passes.

    Returns True when the awaited phase is reached. Callers proceed either way:
    a scan that is still running after the wait yields the ordinary "unknown
    model" answer, which is honest -- and the wait is what makes it rare.
    """
    boot = getattr(state, "boot", None)
    if boot is None:
        return True
    event = boot.scanned if scan_only else boot.done
    if event.is_set():
        return True
    try:
        await asyncio.wait_for(event.wait(), timeout=max(0.0, timeout_s))
    except TimeoutError:
        return False
    return True


async def _boot(state: Any, *, start_background: bool) -> None:
    """The slow half of startup, after the port is bound (D33).

    Every step is individually non-fatal and the phase is published as it
    goes; ``BootStatus.finish`` always runs, so ``/health`` never sits on a
    stale phase and no waiter is stranded.
    """
    boot: BootStatus = state.boot
    try:
        boot.set_phase("scanning models")
        # Off the event loop (a cold scan of a large library stats and parses
        # every GGUF header), and never fatal: a failing scan means an empty
        # model list and a loud log line, not a server that will not boot.
        try:
            scan = await asyncio.to_thread(state.registry.scan)
        except Exception as exc:  # noqa: BLE001
            log.error(
                "model scan failed at startup; serving with an empty model list",
                error=str(exc),
            )
        else:
            log.info(
                "model scan complete",
                added=len(scan.added),
                removed=len(scan.removed),
                unchanged=scan.unchanged,
                errors=len(scan.errors),
                duration_s=round(scan.duration_s, 2),
            )
            for path, error in scan.errors[:10]:
                log.warning("model scan error", path=path, error=error)
        if boot.leases_pending:
            # Needs the library (a lease's own instances are copies of its models) and nothing
            # else; the engine, which may take minutes to install, comes after it.
            restore = getattr(state.manager, "restore_leases", None)  # a test's stand-in has none
            until = time.monotonic() + LEASES_START_WAIT_S
            while restore is not None and not restore():
                # "Cannot be read" must never look like "there are none" (D111).
                boot.set_phase("waiting: the leases cannot be read from the database")
                if time.monotonic() >= until:
                    break
                await asyncio.sleep(LEASES_RETRY_S)
            if restore is not None:
                tell_lease_table(state)
                state.leases_watch = asyncio.create_task(_watch_leases(state))
            boot.leases_pending = False
        boot.scanned.set()

        # A secondary instance does nothing in the background at all -- no
        # orphan sweep, no auto-load, no TTL sweeper, and above all no download
        # resume. See _claim_data_dir for the incident this is guarding.
        secondary = getattr(state, "instance_role", "primary") != "primary"
        if start_background and secondary:
            log.warning(
                "background workers are disabled in this process because another "
                "instance owns the data directory",
                holder_pid=(getattr(state, "instance_holder", None) or {}).get("pid"),
            )
            # A secondary may show the queue but must never write into the
            # shared model directory (D24): enqueue/resume from the API, the
            # MCP tool and the GUI all refuse with the holder's pid.
            holder_pid = (getattr(state, "instance_holder", None) or {}).get("pid")
            state.downloader.disable_transfers(
                f"another StudioForge instance (pid {holder_pid}) owns this data directory; "
                "queue the download there, or stop it and restart this one"
            )
        if start_background and not secondary:
            boot.set_phase("sweeping orphaned engines")
            await _reclaim_orphaned_engines(state)
            pinned = getattr(state.config.engine, "pinned_tag", "")
            boot.set_phase(f"checking engine {pinned}".rstrip())
            try:
                # An install on a fresh box streams ~600 MB; its progress is the
                # phase, updated in place (no log line per tick).
                engine = await state.engine_manager.ensure_engine(
                    progress=lambda step, fraction: boot.set_progress(
                        f"installing engine {pinned}: {step} {fraction:.0%}"
                    )
                )
                log.info("engine ready", tag=engine.tag, variant=engine.variant)
                state.engine_status = {
                    "ok": True,
                    "tag": engine.tag,
                    "variant": engine.variant,
                    "smoke_tested": engine.smoke_tested,
                }
            except Exception as exc:  # noqa: BLE001
                log.error("engine not ready", error=str(exc))
                state.engine_status = {"ok": False, "tag": None, "error": str(exc)}
            # D66: read the active build's architecture table now, off the event
            # loop (a 3 MB read and scan, ~0.1 s), so the first load's preflight
            # is a cached lookup. Outside the engine's try on purpose: whatever
            # happens here says nothing about whether the engine is ready.
            with contextlib.suppress(Exception):
                await asyncio.to_thread(state.engine_manager.architecture_table, None)
            # The other builds' tables too (D98), in a thread of their own: several MB
            # each, and the first listing with a model the default lacks needs them.
            library = getattr(state, "engine_library", None)
            if library is not None:
                library.warm_in_background = True
                library.forget()
            boot.set_phase("starting model manager")
            await state.manager.start()
            # The tenant health poller (D77): one GET per tenant per interval,
            # loopback/tailnet only. Primary instance only, like every other
            # background worker here.
            tenants = getattr(state, "tenants", None)
            if tenants is not None:
                with contextlib.suppress(Exception):
                    tenants.start()
            # After the lease book is back (D61), so that the first look sees every lease.
            broker = getattr(state, "broker", None)
            if broker is not None:
                with contextlib.suppress(Exception):
                    broker.start()
            notices = getattr(state, "key_notices", None)
            if notices is not None:
                with contextlib.suppress(Exception):
                    notices.start()
            if getattr(state, "notices", None) is not None:
                with contextlib.suppress(Exception):
                    state.notices.start()
            state.key_list_keeper = asyncio.create_task(
                _keep_key_list(state.accounts), name="studioforge-key-list"
            )
            # Resumes anything a crash left half-downloaded. Never fatal --
            # but never silent either: a queue that could not be read stays
            # "running" with no task behind it, and the log is the only place
            # that says why.
            try:
                await state.downloader.start()
            except Exception as exc:  # noqa: BLE001 - see above
                log.error("download queue did not start; downloads will not resume", error=str(exc))
    except asyncio.CancelledError:
        boot.finish("shut down before boot completed")
        raise
    except Exception as exc:  # noqa: BLE001 - the boot must always finish, and say how
        log.exception("boot failed", error=str(exc))
        boot.finish(str(exc))
        return
    boot.finish()
    log.info("boot complete", elapsed_s=boot.snapshot()["elapsed_s"])


def build_state(config: Config, *, version: str = __version__) -> Any:
    """Compose the object graph. Separated from the app so tests can reuse it."""

    class State:
        pass

    state = State()
    config.ensure_dirs()

    db = Database(config.db_path)
    # Recovery, not plain migrate(): a corrupt registry.sqlite3 must degrade
    # the server (fresh DB, corrupt file kept aside), never stop it booting.
    db.migrate_with_recovery()

    probe = probe_for_config(config)
    engine_manager = EngineManager(config, probe=probe)
    registry = Registry(config, db)
    registry.read_cards = lambda: [(g.index, _display_name(g.name)) for g in probe.list_gpus()]
    # One lease book shared by the planner (which honours leases) and the
    # manager (which grants and expires them) -- D43.
    leases = LeaseBook()
    # The operator's own holder families for the descriptive lease kind (D84).
    configure_holder_kinds(config.leases.holder_kinds)
    planner = Planner(
        config,
        probe,
        observation_sink=lambda row: db.record_load_observation(**row),
        # The read side of the same table (D51): the sink has been writing
        # predicted-vs-actual since D18 and nothing read it back at plan time.
        observation_lookup=db.matching_observation,
        leases=leases,
    )
    planner.card_wish = registry.preferred_placement
    # The probe goes in so an unload can log the VRAM it actually reclaimed
    # rather than asserting that it did. `resolve_engine_tag` is the same shape
    # of injection as `resolve_binary` -- a callable, so core keeps knowing
    # nothing about the engine manager -- and answers the question a Path
    # cannot: which build a request for `tag` (None = the active one) lands on,
    # taken from the EngineInfo rather than parsed off a directory name (D50).
    # No-GPU staging (D85): `engine.stub` makes every child a stub llama-server
    # (the engine manager already refused to start without the fake probe), so
    # the supervisor launches it through the stub prefix, reads its features
    # from the stub's own --help and charges it to the fake probe's ledger.
    stub = engine_manager.stub_mode
    supervisor = Supervisor(
        config,
        resolve_binary=engine_manager.server_binary,
        resolve_engine_tag=_engine_tag_resolver(engine_manager),
        probe=probe,
        launch_prefix=engine_manager.launch_prefix(),
        engine_features=engine_manager.stub_features if stub else None,
        stub_children=stub,
    )
    # Late-bound rather than a constructor argument: the supervisor already
    # depends on the engine manager for `resolve_binary`, and the reverse
    # dependency (D49-7's "is this build in use?") would otherwise be a cycle.
    engine_manager.tag_in_use = _tag_in_use_check(supervisor, engine_manager)
    manager = ModelManager(
        config,
        registry=registry,
        planner=planner,
        supervisor=supervisor,
        db=db,
        version=version,
        leases=leases,
    )
    # D66: an engine install or activation (route, GUI or boot) forgets the
    # launches the manager remembered as "unknown architecture" -- the build that
    # serves the next load may well know it. Late-bound like tag_in_use above.
    engine_manager.on_engine_change = manager.forget_arch_rejections
    # D98: several builds side by side. The library answers "which build does this
    # model use", and prune() keeps every build something depends on.
    engine_library = EngineLibrary(engine_manager)
    engine_library.models = lambda: registry.all()
    engine_library.saved_pins = lambda: {
        model_id: str(saved["engine_tag"])
        for model_id, saved in db.all_model_settings().items()
        if saved.get("engine_tag")
    }
    engine_library.loading = lambda: set(manager._loading)
    engine_manager.protected = lambda: protected_tags(
        engine_library, [info.tag for info in engine_manager.installed()]
    )
    manager.engine_library = engine_library
    state.engine_library = engine_library  # type: ignore[attr-defined]

    state.config = config  # type: ignore[attr-defined]
    state.db = db  # type: ignore[attr-defined]
    # Who may call this server (owner account, scoped keys) and the append-only
    # record of what they changed.
    # The password minimum is read from the live config on every check, so a
    # saved server.min_password_length applies without a restart.
    state.accounts = AccountStore(  # type: ignore[attr-defined]
        db, config.data_dir, min_password_length=lambda: config.server.min_password_length
    )
    state.metrics = GatewayMetrics()  # type: ignore[attr-defined]
    # Per-key usage totals (D102), written off the request path.
    state.usage = UsageRecorder(db, config)  # type: ignore[attr-defined]
    state.audit = AuditLog(  # type: ignore[attr-defined]
        config.logs_dir,
        max_mb=config.logging.audit_file_max_mb,
        backups=config.logging.audit_file_backups,
    )
    state.accounts.audit = state.audit  # type: ignore[attr-defined]
    state.accounts.notice_hosts = lambda: list(config.tenants.allowed_hosts)  # type: ignore[attr-defined]
    state.key_notices = KeyNotices(  # type: ignore[attr-defined]
        state.accounts,  # type: ignore[attr-defined]
        state.audit,  # type: ignore[attr-defined]
        allowed_hosts=lambda: list(config.tenants.allowed_hosts),
    )
    # Where a policy layer registers itself, and the secrets this server keeps (D101).
    state.key_policy = state.accounts.policy  # type: ignore[attr-defined]
    state.held_secrets = HeldSecrets(  # type: ignore[attr-defined]
        config,
        state.accounts,  # type: ignore[attr-defined]
        db,
    )
    # What a person would want to hear about (D104): the inbox and its webhook.
    state.notices = NoticeService(state, NoticeStore(db))  # type: ignore[attr-defined]
    state.probe = probe  # type: ignore[attr-defined]
    state.engine_manager = engine_manager  # type: ignore[attr-defined]
    state.registry = registry  # type: ignore[attr-defined]
    state.planner = planner  # type: ignore[attr-defined]
    state.supervisor = supervisor  # type: ignore[attr-defined]
    state.manager = manager  # type: ignore[attr-defined]
    state.leases = leases  # type: ignore[attr-defined]
    # The tenant registry (D77): the operator's declared tenants, joined at
    # runtime by whatever registers itself. Shares the lease book so each
    # tenant's row can show the leases its family holds.
    from studioforge.core.tenants import TenantRegistry

    state.tenants = TenantRegistry(config.tenants, leases=leases)  # type: ignore[attr-defined]
    downloader = Downloader(config, db)
    # A finished download must show up in /v1/models without a manual scan.
    downloader.subscribe(rescan_when_group_completes(downloader, registry))
    downloader.set_in_use_check(_file_in_use_check(supervisor, registry))
    state.downloader = downloader  # type: ignore[attr-defined]
    state.updater = Updater(config)  # type: ignore[attr-defined]
    state.started_at = time.time()  # type: ignore[attr-defined]
    # What this process listens on. The live config moves when a new address is
    # saved, long before the restart that applies it.
    state.bound_address = f"{config.server.host}:{config.server.port}"  # type: ignore[attr-defined]
    state.version = version  # type: ignore[attr-defined]
    # Defaults, so every composed state answers the question even when nobody
    # asked for the lock. `create_app` overwrites these when it is the process
    # that will actually run the background workers -- see _claim_data_dir.
    state.instance_lock = None  # type: ignore[attr-defined]
    state.instance_role = "primary"  # type: ignore[attr-defined]
    # The GPU broker beside today's lease logic (D110): made by ``create_app``, in the process
    # that owns the data directory.
    state.broker = None  # type: ignore[attr-defined]
    return state


def _claim_data_dir(config: Config) -> tuple[Any, str]:
    """Take exclusive ownership of the data directory, or report that we cannot.

    Returns ``(lock_or_None, role)`` where role is ``"primary"`` or
    ``"secondary"``.

    **Why.** On 2026-08-18 a test process built a second ``create_app`` against
    the live data directory. Its Downloader read the live queue out of
    ``registry.sqlite3`` and started writing the same ``.part`` the live server
    was streaming into; the live transfer died with ``WinError 32`` and the
    other writer published an interleaved 22.58 GB file. Every background worker
    in this process has the same shape of hazard -- the TTL sweeper evicts
    models it does not own, the orphan sweep inspects children it did not spawn,
    auto-load starts engines on GPUs another instance is planning around.

    So a second instance still *builds*: it serves reads, and its ``/health``
    says plainly what it is. What it does not do is act. The port preflight
    normally catches a duplicate ``serve`` long before this, which is exactly
    why this matters -- the case it misses is the in-process embedder, a test or
    a script that never binds a port at all.

    Acquisition is never fatal: a data directory on a filesystem with no working
    locks (some network shares) must degrade to today's behaviour, loudly,
    rather than refuse to start.
    """
    from studioforge.core.instance_lock import InstanceLock

    try:
        lock = InstanceLock(config.data_dir)
        if lock.acquire():
            return lock, "primary"
    except OSError as exc:
        log.warning(
            "could not take the instance lock; continuing without it",
            data_dir=str(config.data_dir),
            error=str(exc),
        )
        return None, "primary"
    holder = lock.holder() or {}
    log.error(
        "another StudioForge instance owns this data directory: background workers "
        "(download resume, TTL sweeper, auto-load, orphan sweep) will NOT start in this "
        "process. Point this one at a different data_dir, or stop the other instance.",
        data_dir=str(config.data_dir),
        holder_pid=holder.get("pid"),
        holder_started_at=holder.get("started_at"),
        lock_path=str(lock.path),
    )
    return lock, "secondary"


def create_app(
    config: Config | None = None,
    *,
    state: Any = None,
    start_background: bool = True,
) -> FastAPI:
    config = config or load_config(create=True)
    # The process that builds the app is the server, so it owns -- and
    # rotates -- studioforge.log (D69 §15, studioforge.logfiles).
    configure_logging(
        config.logging.level,
        json_logs=config.logging.json_logs,
        log_dir=config.logs_dir,
        max_bytes=config.logging.file_max_mb * (1 << 20),
        backup_count=config.logging.file_backups,
    )

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.client = httpx.AsyncClient(
            timeout=httpx.Timeout(config.server.request_timeout_s, connect=10.0),
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
        )
        # Bind first, boot after (D33). Everything slow -- the library scan,
        # the orphan sweep, an engine install on a fresh box (~600 MB), the
        # pinned auto-loads -- runs in a background task, and uvicorn starts
        # answering as soon as this yields. /health reports the phase; the
        # routes that need the registry or the engine wait for the phase they
        # need (bounded), so an early caller sees a slow answer instead of a
        # wrong one.
        app.state.usage.start()
        app.state.boot = BootStatus()
        app.state.boot.leases_pending = (
            start_background and getattr(app.state, "instance_role", "primary") == "primary"
        )
        app.state.manager.boot_gate = app.state.boot.done
        book = getattr(app.state.manager, "leases", None)
        if app.state.boot.leases_pending and book is not None:
            book.known = False  # until the boot has restored them
        app.state.boot_task = asyncio.create_task(
            _boot(app.state, start_background=start_background), name="studioforge-boot"
        )
        try:
            yield
        finally:
            watch = getattr(app.state, "leases_watch", None)
            if watch is not None:
                watch.cancel()
            boot_task = getattr(app.state, "boot_task", None)
            if boot_task is not None and not boot_task.done():
                boot_task.cancel()
                with contextlib.suppress(BaseException):
                    await boot_task
            # Cancelling the boot does not reach the thread its scan runs in, which
            # would go on reading the library, and writing, behind a stopped server.
            stop_scan = getattr(getattr(app.state, "registry", None), "stop_scan", None)
            if stop_scan is not None:
                with contextlib.suppress(Exception):
                    if not await asyncio.to_thread(stop_scan):
                        log.warning("the library scan did not stop in time")
            # Stops the hashing thread (D100); it may be hours into a 200 GB model.
            if getattr(app.state, "verify_jobs", None) is not None:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(app.state.verify_jobs.close)
            with contextlib.suppress(Exception):
                await app.state.downloader.stop()
            # Before the models are stopped: a broker that went on deciding would see them leave
            # and act on it. Its leases stay in the lease book.
            if getattr(app.state, "broker", None) is not None:
                with contextlib.suppress(Exception):
                    await app.state.broker.stop()
            tenants = getattr(app.state, "tenants", None)
            if tenants is not None:
                with contextlib.suppress(Exception):
                    await tenants.stop()
            keeper = getattr(app.state, "key_list_keeper", None)
            if keeper is not None:
                keeper.cancel()
                with contextlib.suppress(BaseException):
                    await keeper
            notices = getattr(app.state, "key_notices", None)
            if notices is not None:
                with contextlib.suppress(Exception):
                    await notices.stop()
            if getattr(app.state, "notices", None) is not None:
                with contextlib.suppress(Exception):
                    await app.state.notices.stop()
            with contextlib.suppress(Exception):
                await app.state.manager.stop()
            # After the manager has stopped every model: the supervisor's own
            # close is what releases the Windows job object (D23) -- and a
            # child that somehow survived stop_all dies with it. It was never
            # called before (WP17 F11), so the safety net only ever fired by
            # accident, at interpreter exit.
            with contextlib.suppress(Exception):
                await app.state.supervisor.aclose()
            with contextlib.suppress(Exception):
                await app.state.client.aclose()
            # The engine manager and updater lazily open their own httpx
            # clients (GitHub release checks); without these they leak and
            # warn "Unclosed client session" at every shutdown.
            with contextlib.suppress(Exception):
                await app.state.engine_manager.aclose()
            with contextlib.suppress(Exception):
                await app.state.updater.aclose()
            # The last usage totals, before the database closes (D102).
            with contextlib.suppress(Exception):
                await app.state.usage.stop()
            with contextlib.suppress(Exception):
                await asyncio.to_thread(app.state.db.close)
            # Last, and after the DB: the lock is the statement "this process is
            # still using this directory", and it must outlive everything that
            # is still using it.
            if getattr(app.state, "instance_lock", None) is not None:
                with contextlib.suppress(Exception):
                    app.state.instance_lock.release()

    app = FastAPI(
        title="StudioForge",
        version=__version__,
        description="GPU-only OpenAI-compatible LLM gateway over llama.cpp llama-server",
        lifespan=lifespan,
        docs_url="/docs",
        openapi_url="/openapi.json",
    )

    composed = state if state is not None else build_state(config)
    for key, value in vars(composed).items():
        setattr(app.state, key, value)
    app.state.client = None

    # The deprecated server.api_key is mirrored into the key table (and the
    # watchdog's snapshot) so it appears in `keys list` and can be revoked; it
    # keeps authenticating from config either way.
    accounts = getattr(app.state, "accounts", None)
    if accounts is not None:
        # A pre-2.3.0 mirror stored the key's first characters as its prefix.
        scrub = getattr(accounts, "scrub_legacy_prefixes", None)
        if callable(scrub):
            try:
                scrub()
            except Exception as exc:  # noqa: BLE001 - cosmetic; must not stop the boot
                log.warning("could not scrub old legacy key prefixes", error=str(exc))
        try:
            accounts.adopt_legacy_key(config.server.api_key)
            accounts.sync_snapshot()
            if start_background and accounts.has_active_keys():
                # Authentication is on, so the helpers on this machine (the CLI, the
                # tray, the watchdog hand-off) need their own admin key; make sure
                # <data-dir>/cli.key exists rather than waiting for the first 401.
                accounts.local_cli_key()
            for key in accounts.list_keys():
                for warning in key_warnings(key):
                    if warning["kind"] in {"expired", "expires_soon", "previous_in_use"}:
                        log.warning(
                            "api key needs attention",
                            key_name=key.name,
                            key_id=key.id,
                            problem=warning["message"],
                        )
        except Exception as exc:  # noqa: BLE001 - key bookkeeping must not stop the server booting
            log.warning("could not mirror server.api_key into the key table", error=str(exc))
    if "*" in [o.strip() for o in config.server.cors_origins]:
        log.warning(
            "server.cors_origins contains '*': any website may read this API from a visitor's "
            "browser. It does not let a page reach the MCP endpoints (those need an explicit "
            "origin). Remove it unless you serve a web app from another origin."
        )

    # Claimed here rather than in build_state because the lock is about *acting*
    # on a data directory, not about composing an object graph: the stdio MCP
    # server and every `start_background=False` test build the same graph and
    # must not be able to lock the live server out of its own downloads.
    app.state.instance_holder = None
    if start_background:
        lock, role = _claim_data_dir(config)
        app.state.instance_lock = lock if role == "primary" else None
        app.state.instance_role = role
        if role != "primary" and lock is not None:
            app.state.instance_holder = lock.holder()
        app.state.manager.commit_free_gib = lambda: commit_charge()[1]
        if role == "primary" and app.state.broker is None:
            app.state.broker = build_broker(app.state)  # None unless broker.mode says so

    app.add_middleware(AuthMiddleware, config=config)
    # Outside auth, so it sees how every request ended; it reads the principal
    # auth stored and changes no byte (D102).
    app.add_middleware(UsageMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.server.cors_origins,
        allow_credentials=config.server.cors_allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Outermost: the request id and identity headers reach every response,
    # including a CORS preflight and an authentication refusal (D90).
    app.add_middleware(IdentityMiddleware, config=config)

    app.include_router(openai_routes.router, tags=["openai"])
    app.include_router(native_routes.router, tags=["llama-server"])
    app.include_router(lmstudio_routes.router, tags=["lmstudio"])
    app.include_router(anthropic_routes.router, tags=["anthropic"])
    app.include_router(responses_routes.router, tags=["openai"])
    app.include_router(mgmt_routes.router, prefix="/api", tags=["management"])
    app.include_router(model_files_routes.router, prefix="/api", tags=["management"])
    app.include_router(engines_routes.router, prefix="/api", tags=["management"])
    app.include_router(admin_routes.router, prefix="/api", tags=["admin"])
    app.include_router(health_routes.router, prefix="/api", tags=["health"])
    app.include_router(security_routes.router, prefix="/api", tags=["security"])
    app.include_router(security_routes.metrics_router)
    app.include_router(usage_routes.router, prefix="/api", tags=["management"])
    app.include_router(notices_routes.router, prefix="/api", tags=["management"])
    app.include_router(backup_routes.router, prefix="/api", tags=["management"])
    if getattr(app.state, "broker", None) is not None:
        app.include_router(broker_routes.router)

    # Management-plane MCP over streamable HTTP, behind the same API key.
    # Failure here must not stop the server from serving inference.
    if config.mcp.enabled:
        try:
            from studioforge.mcp.management import mount_management_mcp

            # Follow the CONFIGURED path. Hardcoding "/mcp" while auth
            # (`is_mcp_path`) and `/api/mcp/info` both honoured `mcp.path` meant
            # a customised path mounted MCP where the PIN was not accepted, and
            # advertised a URL that 404s -- defeating the PIN entirely.
            mount_management_mcp(app, app.state, path=config.mcp.path or "/mcp")
        except Exception as exc:
            log.error("management MCP not mounted", error=str(exc))
    else:
        # `mcp.enabled: false` used to be inert: the endpoint stayed mounted
        # and accepted the PIN while /api/mcp/info reported it disabled.
        log.info("management MCP disabled by config (mcp.enabled: false)")

    _install_error_handlers(app)

    # The build identity is resolved here, once, on the startup path: /health
    # is polled constantly and must never wait on a subprocess (D70).
    build_id()

    @app.get("/health", tags=["health"])
    async def health(
        deep: bool = Query(
            False,
            description=(
                "Run a real streamed completion against every loaded model "
                "instead of only reporting that this process is up."
            ),
        ),
        timeout_s: float | None = Query(None, gt=0, le=300),
    ) -> dict[str, Any]:
        """Liveness by default; genuine generation when ``deep=true``.

        The shallow answer stays the default because the watchdog and load
        balancers poll it constantly, and it must stay free. But shallow is
        also exactly the check that lied for hours during the incident behind
        the deep mode -- a 200 here proves this process is alive and nothing
        more. ``?deep=true`` is the one that proves models generate.
        """
        loaded = app.state.supervisor.list()
        payload: dict[str, Any] = {
            "status": "ok",
            # Who is answering (D90): a client that probes /health on "an
            # OpenAI-compatible server" tells StudioForge from stock
            # llama-server by this key, then reads /api/capabilities?brief=true.
            "product": "StudioForge",
            "api": {
                "openai": "v1",
                "studioforge": "v1",
                "capabilities": "/api/capabilities",
            },
            "version": __version__,
            # The commit this process runs from (D70): `version` names the
            # last release and a server past its tag still reports the tag;
            # `build` is the short SHA, `-dirty` when uncommitted changes are
            # running, `unknown` from a wheel.
            "build": build_id(),
            "uptime_s": round(time.time() - app.state.started_at, 1),
            "loaded_models": _resident_ids(loaded),
            # What this server is in the middle of (D36). Cheap by
            # construction -- in-memory state only, no NVML and no HTTP to a
            # child -- because the watchdog polls this endpoint constantly. A
            # caller about to load or smoke-test a model on a shared box reads
            # this first: a load that would have to evict a model mid-request
            # is refused, and test_model refuses outright while anything here
            # is non-zero.
            "busy": app.state.manager.busy_snapshot(),
            "draining": app.state.manager.draining,
            # Monitored runs whose last check raised an issue (D95). In memory.
            "monitor_issues": _monitor_issues(app.state.manager),
            # "secondary" means another process owns this data directory, so
            # this one runs no background work: downloads do not resume, models
            # are not evicted on TTL and nothing is auto-loaded. A poller that
            # cannot see this reads a perfectly healthy 200 from a process that
            # is deliberately inert, which is precisely the confusion the
            # 2026-08-18 incident produced.
            "instance": getattr(app.state, "instance_role", "primary"),
        }
        holder = getattr(app.state, "instance_holder", None)
        if payload["instance"] != "primary" and holder:
            payload["instance_holder_pid"] = holder.get("pid")
        # A restart that did not happen is invisible otherwise: the API answered
        # {"restarting": true} and this process is still the one replying. Say
        # so here, where the watchdog and every poller will see it.
        restart = getattr(app.state, "restart_status", None)
        if restart is not None and restart.get("outcome") == "failed":
            payload["restart_failed"] = restart
        # "Up" and "able to serve a model" are different claims, and a poller
        # that only sees the first reads a healthy 200 from a box with no engine
        # and no GPU. Say which it is, and why not, in the same payload.
        boot = getattr(app.state, "boot", None)
        if boot is not None:
            payload["boot"] = boot.snapshot()
        payload.update(await _serving_readiness(app.state))
        if not deep:
            return payload
        gateway = app.state.config.gateway
        result = await deep_health(
            app.state.supervisor,
            app.state.client,
            registry=app.state.registry,
            timeout_s=timeout_s
            if timeout_s is not None
            else getattr(gateway, "deep_probe_timeout_s", PROBE_TIMEOUT_S),
            max_tokens=getattr(gateway, "deep_probe_max_tokens", PROBE_MAX_TOKENS),
        )
        payload["status"] = result.status
        payload["probe"] = result.model_dump(mode="json")
        return payload

    return app


async def _serving_readiness(state: Any) -> dict[str, Any]:
    """The part of ``/health`` that says whether a model could be served.

    ``engine`` is what the lifespan's ``ensure_engine`` concluded (``ok``,
    ``tag``, ``variant``, or ``ok: false`` with the error), ``gpu_count`` what
    the probe sees now, ``models_indexed`` the registry size. ``can_serve`` is
    the conjunction that matters -- engine present, at least one GPU -- and
    ``cannot_serve_reason`` names the first thing missing and its fix, so a
    watchdog, the tray or an agent reading ``/health`` learns the next action
    without opening the GUI. Never raises: a probe that fails reads as zero
    GPUs, which is the honest answer for the purpose.
    """
    engine = getattr(state, "engine_status", None)
    if engine is None or not engine.get("ok"):
        # A secondary instance, or a composed app that never ran ensure_engine:
        # report what is installed rather than nothing. The same after a boot
        # that found no engine: one installed since then (the Setup tab, the
        # CLI) serves models, and /health went on denying it until the next
        # restart (D99).
        at_boot = engine
        try:
            info = state.engine_manager.active()
        except Exception:  # noqa: BLE001 - readiness must never fail /health
            info = None
        if info is not None:
            engine = {
                "ok": True,
                "tag": info.tag,
                "variant": info.variant,
                "smoke_tested": info.smoke_tested,
            }
        else:
            engine = at_boot or {
                "ok": False,
                "tag": None,
                "error": "no llama-server engine is installed",
            }

    # Off the event loop: the ROCm / Vulkan / Metal probes wait on a vendor tool.
    def usable_gpus() -> int:
        probe = state.planner.probe
        rows = probe.list_gpus()
        # A card that stopped answering is still listed and cannot serve (D99); one that
        # never answered is dead without being listed, so the rows are what is counted.
        dead = set(getattr(probe, "dead_devices", None) or [])
        return sum(getattr(row, "index", None) not in dead for row in rows)

    try:
        gpu_count = await asyncio.to_thread(usable_gpus)
    except Exception:  # noqa: BLE001
        gpu_count = 0
    blocked = getattr(state.planner.probe, "blocked_reason", None) if gpu_count == 0 else None
    problems = [str(p) for p in getattr(state.planner.probe, "problems", None) or []]
    try:
        models_indexed = len(state.registry.all())
    except Exception:  # noqa: BLE001
        models_indexed = 0

    reason: str | None = None
    boot = getattr(state, "boot", None)
    if boot is not None and not boot.ready:
        reason = f"still starting ({boot.phase}); the port is up, the rest is on its way"
    elif not engine.get("ok"):
        reason = (
            "no usable llama-server engine: install one from the Setup tab or run "
            "`studioforge engine --update`"
            + (f" ({engine.get('error')})" if engine.get("error") else "")
        )
    elif blocked:
        # A CUDA engine with a failing NVML: say so (and the fix), not "no GPU".
        reason = str(blocked)
    elif gpu_count == 0 and problems:
        reason = (
            " ".join(problems) + " Check it with nvidia-smi (restarting the computer usually "
            "brings a card back); the server looks again every minute"
        )
    elif gpu_count == 0:
        reason = (
            "no GPU detected (this server is GPU-only): check the driver and its query "
            "tool (nvidia-smi, rocm-smi / amd-smi, vulkaninfo). The server looks again every "
            "minute, or re-probe from the Setup tab. GET /api/gpus shows which backends were "
            "tried and why they failed"
        )
    elif models_indexed == 0:
        reason = (
            "no models indexed: point models.dir at a GGUF library on the Setup tab "
            "(or download one), then rescan"
        )
    payload: dict[str, Any] = {
        "engine": engine,
        "gpu_count": gpu_count,
        "models_indexed": models_indexed,
        "can_serve": reason is None,
    }
    if reason is not None:
        payload["cannot_serve_reason"] = reason
    if problems:
        payload["gpu_problems"] = problems
    return payload


def _resident_ids(instances: Any) -> list[str]:
    """``loaded_models``: what is resident or coming up, not what crashed for good (D99).

    A model given up on stays in the supervisor's table as ``failed`` so the
    listings can say why; on ``/health`` it read as loaded and being served.
    """
    return [i.model_id for i in instances if getattr(i, "state", None) != "failed"]


def _install_error_handlers(app: FastAPI) -> None:
    """Every error leaves as an OpenAI-shaped envelope.

    The ``openai`` client builds its exception hierarchy by parsing this
    envelope, so a FastAPI/Starlette default error body would surface to users
    as an unhelpful generic APIError.
    """

    @app.exception_handler(StudioForgeError)
    async def _studioforge_error(request: Request, exc: StudioForgeError) -> JSONResponse:
        log_rejection(exc)
        headers: dict[str, str] = {}
        # A 503 here means "busy / transient", so tell the client how long to
        # wait instead of leaving it to guess a backoff (and hammer us).
        if exc.status_code == 503:
            headers["Retry-After"] = str(exc.details.get("retry_after_s", 5))
        # Any other status that KNOWS the wait says so in the header every HTTP
        # client already understands, not only in the JSON body: 429 is the
        # credential lockout, and a 507 refused by a GPU lease (D53) carries the
        # lease's own countdown. A 507 that is a genuine shortfall has no
        # retry_after_s and gets no header -- "come back later" is bad advice
        # when nothing is going to change.
        elif exc.details.get("retry_after_s"):
            headers["Retry-After"] = str(int(exc.details["retry_after_s"]))
        return error_response(request, exc.to_payload(), exc.status_code, headers)

    from fastapi.exceptions import RequestValidationError
    from starlette.exceptions import HTTPException as StarletteHTTPException

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        error_type = "invalid_request_error" if exc.status_code < 500 else "server_error"
        code = HTTP_STATUS_CODES.get(exc.status_code)
        return error_response(
            request,
            {
                "error": {
                    "message": str(exc.detail),
                    "type": error_type,
                    "code": code,
                    "param": None,
                    **envelope_extras(code),
                }
            },
            exc.status_code,
            dict(exc.headers or {}),
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors: Any = exc.errors()
        if request_path(request).startswith(("/api/users", "/api/secrets")):
            # Pydantic quotes the offending input, which here is a secret (D101).
            errors = [{k: v for k, v in e.items() if k not in ("input", "ctx")} for e in errors]
        return error_response(
            request,
            {
                "error": {
                    "message": f"Invalid request: {errors}",
                    "type": "invalid_request_error",
                    "code": "invalid_request",
                    "param": None,
                    **envelope_extras("invalid_request"),
                }
            },
            400,
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        # D55: the body used to be f"Internal server error: {exc}". An unhandled
        # exception's text is written for the operator, not for a caller -- it
        # carries absolute paths, SQL, httpx URLs -- and on an open install
        # every route that can 500 handed it to anyone who could reach the port.
        # The caller now gets a reference; the full text stays in the log, where
        # the same reference makes it findable in one grep. The `openai` client
        # only ever reads `type` and `code`, so nothing downstream changes.
        import uuid

        ref = uuid.uuid4().hex[:8]
        log.exception("unhandled error", error=str(exc), ref=ref)
        return error_response(
            request,
            {
                "error": {
                    "message": (
                        f"Internal server error. Quote ref={ref} -- the full detail is in "
                        f"the server log (GET /api/logs, or the control panel's Logs tab)."
                    ),
                    "type": "server_error",
                    "code": "internal_error",
                    "param": None,
                    **envelope_extras("internal_error"),
                    "studioforge": {"ref": ref},
                }
            },
            500,
        )


def _monitor_issues(manager: Any) -> int:
    """Monitored runs with an open issue (D95); 0 for a manager without a monitor."""
    runner = getattr(manager, "monitor", None)
    return int(runner.issue_count()) if runner is not None else 0
