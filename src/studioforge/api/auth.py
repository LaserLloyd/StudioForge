"""Authentication and authorization for the API, the control panel and MCP.

Credentials, in the order they are tried:

1. ``server.api_key`` -- the legacy single shared key (**deprecated**). It is an
   ``admin`` credential, mirrored into the key table as the key named ``legacy``.
2. A scoped API key (``sf-<r|i|a>-...``), stored hashed: ``read`` < ``inference``
   < ``admin``, optional expiry and per-minute limit (``core/accounts.py``).
3. ``mcp.pin`` -- the eight-digit pairing code (**deprecated**). Accepted on the
   MCP path only, as an ``admin`` credential, with a logged warning.

Whether a credential is *required* is a posture, not a flag: it is when
``server.api_key`` is set, when any key exists, or when any of the three services
binds a non-loopback address (:func:`auth_enforced`). A loopback-only install
with no keys stays open, exactly as before, so a first run needs no setup. And
a server that would listen on the network with no owner account or admin key
refuses to start (:func:`check_bind_rule`).

When a credential *is* presented its scope is enforced whatever the posture:
:func:`required_scope` maps every route to ``read``, ``inference`` or ``admin``.
"""

from __future__ import annotations

import contextlib
import hmac
import math
import re
import time
from collections.abc import Mapping
from typing import Any

from fastapi import Request
from starlette.routing import Match

from studioforge.authkeys import (
    LOCAL_ADMIN,
    Principal,
    cross_site_origin,
    host_names_this_server,
    is_issued_token,
    looks_like_key,
    origin_allowed,
    origin_key,
    passes_lockout,
)
from studioforge.config import (
    SECRET_CONFIG_PATHS,
    Config,
    redact,
    redact_config_dict,
    remote_services,
)
from studioforge.core.attribution import client_label
from studioforge.credential_guard import CredentialGuard, client_key

# Re-exported: these live in ``studioforge.config`` (a leaf the watchdog may import)
# but every API/MCP surface has always taken them from here.
__all__ = [
    "LOCAL_ADMIN",
    "SECRET_CONFIG_PATHS",
    "origin_allowed",
    "redact",
    "redact_config_dict",
    "remote_services",
]
from studioforge.errors import AuthError

# Endpoints reachable without a key: liveness probes and CORS preflight. Keeping
# /health open lets the watchdog and load balancers check the server without
# being handed a credential.
PUBLIC_PATHS = frozenset(
    {
        "/health",
        "/healthz",
        "/api/health",
        "/favicon.ico",
        # KServe v2 server probes (D90): same audience as /health -- an
        # orchestrator that holds no credential.
        "/v2/health/live",
        "/v2/health/ready",
    }
)

#: The one capabilities form that needs no key (lead decision F-5): product,
#: version, feature names and decision numbers -- no hardware, engine or paths.
#: Gated by ``server.public_capabilities_brief``.
BRIEF_CAPABILITIES_PATH = "/api/capabilities"


def is_public_brief_capabilities(path: str, query: Any, config: Any) -> bool:
    """``GET /api/capabilities?brief=true`` on a server that publishes it."""
    if path != BRIEF_CAPABILITIES_PATH:
        return False
    if not getattr(getattr(config, "server", None), "public_capabilities_brief", True):
        return False
    raw = ""
    try:
        raw = (query.get("brief") or "").strip().lower()
    except Exception:  # noqa: BLE001 - a malformed query is simply not the brief form
        return False
    return raw in {"1", "true", "yes", "on"}


#: "Which key am I, and what may I do?": any valid key may ask (D101).
WHOAMI_PATH = "/api/whoami"
#: New routes, so no old client matches on their codes: "no key" and "a wrong key" differ here.
BROKER_PATH = "/api/broker/v1"

#: Query values meaning "false" for the /health ``deep`` flag. Anything else
#: (including junk) fails closed: ``/health?deep=true`` runs a real completion
#: against every loaded model, which must never be reachable without the key.
_FALSY = frozenset({"", "0", "false", "no", "off"})

#: Process-wide lockout for repeated wrong credentials. One instance for the
#: whole API: the thing being protected is a single eight-digit PIN, so a
#: per-router or per-request counter would count nothing.
GUARD = CredentialGuard()


def _client_of(request: Any) -> str | None:
    client = getattr(request, "client", None)
    return client_key(getattr(client, "host", None) if client else None)


def _used_from(request: Any) -> str | None:
    """``address`` or ``address (label)``: where a key was used from, for the keys list.

    The ``X-SF-Client`` label is the only thing that tells the programs of one
    machine apart: every one of them is 127.0.0.1.
    """
    peer = _client_of(request)
    label = client_label(request.headers.get("x-sf-client"))
    if peer and label:
        return f"{peer} ({label})"
    return peer or label


def _throttled(client: str | None) -> AuthError | None:
    """The 429 to raise if this client is locked out, else ``None``."""
    wait = GUARD.retry_after(client)
    if wait <= 0:
        return None
    seconds = max(1, math.ceil(wait))
    return AuthError(
        f"Too many incorrect credentials from this address. Wait {seconds}s and try again. "
        "This lockout exists because the MCP pairing PIN is only eight digits: without it the "
        "whole keyspace is reachable by one machine in hours. Set server.api_key for a real "
        "credential, or run from the server's own machine.",
        code="too_many_credential_attempts",
        status_code=429,
        details={"retry_after_s": seconds},
    )


def _matches(provided: str, expected: str) -> bool:
    """Constant-time comparison that cannot 500 on odd header bytes.

    Starlette decodes headers as latin-1, so a byte >= 0x80 yields a non-ASCII
    ``str`` -- and ``hmac.compare_digest`` raises ``TypeError`` for those,
    which would escape the auth middleware as a 500. Comparing bytes keeps the
    constant-time property and turns any such probe into an ordinary 401.
    """
    return hmac.compare_digest(
        provided.encode("utf-8", "surrogateescape"),
        expected.encode("utf-8", "surrogateescape"),
    )


def extract_key(request: Request) -> str | None:
    """Accept the key the way every OpenAI-compatible client sends it."""
    header = request.headers.get("authorization")
    if header:
        prefix, _, value = header.partition(" ")
        if prefix.lower() == "bearer" and value:
            return value.strip()
        if header.strip() and not _:
            return header.strip()
    api_key = request.headers.get("x-api-key")
    if api_key:
        return api_key.strip()
    return None


#: Rejected, not merely unadvertised. ``?pin=`` used to be accepted so that an
#: MCP connector configurable only by URL could pair; the cost was that the
#: credential then sat in reverse-proxy access logs, browser history, shell
#: history, referrer headers and any crash report -- places nothing ever
#: expires from, for a secret with no expiry either. A header costs a
#: connector one configuration field. This constant exists so the 401 can say
#: *why* a URL that used to work now does not, instead of looking like a wrong
#: PIN.
PIN_IN_QUERY_NOTE = (
    "The MCP pairing PIN is no longer accepted as a '?pin=' query parameter: a URL is "
    "written to access logs, shell history and browser history, which is no place for a "
    "credential. Send it as the 'X-MCP-Pin' header or as 'Authorization: Bearer <pin>'."
)


def pin_in_query(request: Any) -> bool:
    """Whether the caller tried the retired ``?pin=`` form."""
    params = getattr(request, "query_params", None)
    if params is None:
        return False
    value = params.get("pin")
    return bool(value and value.strip())


def extract_pin(request: Request) -> str | None:
    """The MCP pairing PIN, from a header or the bearer slot -- never a URL.

    See :data:`PIN_IN_QUERY_NOTE` for why the query form is refused rather
    than quietly deprecated.
    """
    pin = request.headers.get("x-mcp-pin") or request.headers.get("x-studioforge-pin")
    if pin and pin.strip():
        return pin.strip()
    return None


def is_mcp_path(path: str, config: Config) -> bool:
    mcp_path = getattr(getattr(config, "mcp", None), "path", "/mcp") or "/mcp"
    return path == mcp_path or path.startswith(mcp_path.rstrip("/") + "/")


#: Management routes that change the box -- its config, its files, its
#: processes -- rather than its models' residency. On an install with no
#: ``server.api_key`` these need a caller on this machine or the MCP PIN
#: (D32); everything else stays open for LM Studio parity (JIT loading from any
#: client on the LAN is the product). Prefix-matched on the path, and only for
#: mutating methods.
_ADMIN_MUTATION_PREFIXES: tuple[str, ...] = (
    "/api/model-defaults",  # D115: launch settings that outlive a restart
    "/api/config",
    # D102: a restore rewrites the config and the saved settings; a backup reads them all.
    "/api/backup",
    "/api/restart/",
    "/api/engine/",
    "/api/engines/",
    "/api/update/",
    "/api/vram/reclaim",
    "/api/downloads",
    # LM Studio's native twin of POST /api/downloads: same disk write, same gate.
    "/api/v1/models/download",
    "/api/leases",
    # W3: accounts, keys, the support bundle and the first-run wizard decide who
    # may use the server -- the most box-changing routes there are.
    "/api/keys",
    "/api/users",
    "/api/support-bundle",
    "/api/setup",
    # D77: registering, deregistering or warming a tenant is the same class of
    # change as taking a lease -- it names URLs this server will then call.
    "/api/tenants",
    # D55: creating one persists a registry row carrying a ``system_prompt``
    # that the gateway then applies to every request routed to that id, and the
    # id appears in ``/v1/models``. Deleting one was already gated by
    # ``_ADMIN_DELETE_PREFIXES``; planting one was not, so an open install could
    # be given a restart-surviving system-prompt backdoor over any base model by
    # anyone who could reach the port. Creation is the box change here.
    "/api/virtual-models",
    # D104: marking notices read and testing the webhook; saving and applying presets.
    "/api/notices",
    "/api/presets",
)
#: Deletions of things on disk / in the registry: same rule, DELETE only.
_ADMIN_DELETE_PREFIXES: tuple[str, ...] = (
    "/api/models/",
    "/api/adapters/",
    "/api/virtual-models/",
)
#: Per-model writes that persist across restarts: saved settings and the pin.
#: Residency stays open (load/unload from the LAN is the product), but these
#: two outlive the instance -- a pin drives the boot autoload and the
#: reconciler (D41), and saved settings shape every future load -- so they are
#: box changes under D32, matched as ``(verb, path suffix)`` under /api/models/.
_ADMIN_SETTINGS_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("POST", "/default/use"),  # D115: gives up saved settings
    ("POST", "/pin"),
    ("PUT", "/settings"),
    ("PATCH", "/settings"),
)
_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

#: The tenant half of the VRAM Tenant Protocol (D43/D56/D77, ``docs/TENANTS.md``):
#: the calls a program that SHARES this rig's cards makes about itself -- take,
#: renew and release its own lease (a release is also the vacate
#: acknowledgement: a holder asked to leave answers by releasing), register and
#: deregister itself. A tenant such as a speech or image server holds an
#: ``inference`` key and must never need an ``admin`` one for these (2.0.1).
#: The matching routes check ownership in the handler (:func:`require_owner`):
#: a non-admin key reaches only what it created. Everything else under
#: ``/api/leases`` and ``/api/tenants`` stays ``admin`` -- notably
#: ``POST /api/tenants/{name}/warm``, where the SERVER makes an outbound call to
#: a registered URL on someone's say-so.
_TENANT_PROTOCOL_ROUTES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("POST", re.compile(r"/api/leases/?")),
    ("DELETE", re.compile(r"/api/leases/[^/]+/?")),
    # D87: the Kubernetes-style renew, canonical twin of ``.../touch``.
    ("PATCH", re.compile(r"/api/leases/[^/]+/?")),
    ("POST", re.compile(r"/api/leases/[^/]+/touch/?")),
    ("POST", re.compile(r"/api/tenants/register/?")),
    ("DELETE", re.compile(r"/api/tenants/(?!register/?$)[^/]+/?")),
)


def is_tenant_protocol(method: str, path: str) -> bool:
    """Whether ``method path`` is one of the calls a tenant makes for itself."""
    verb = (method or "").upper()
    return any(verb == v and pattern.fullmatch(path) for v, pattern in _TENANT_PROTOCOL_ROUTES)


#: Exact paths that are POSTs by shape but reads by effect, and so stay open
#: even under an admin prefix. Checked FIRST, ahead of the prefix match,
#: because the prefix rule is deliberately body-blind and path-only: that is
#: the right coarseness for ``/api/engine/install`` (600 MB onto this disk) and
#: the wrong one for ``/api/engine/validate-flags``, which execs the engine's
#: own ``--help`` and compares strings. Nothing on the box changes, so gating it
#: only stopped a remote operator checking expert flags *before* saving them --
#: while the save itself stays gated by ``_ADMIN_SETTINGS_SUFFIXES``, which is
#: where the box change actually happens. D49.
_OPEN_POST_PATHS = frozenset({"/api/engine/validate-flags"})


def is_admin_mutation(method: str, path: str) -> bool:
    """Whether ``method path`` is one of the routes D32 guards on an open install.

    ``_OPEN_POST_PATHS`` wins over the prefix match: a POST that only reads is
    not a box change, whatever prefix it happens to live under (D49).
    """
    verb = (method or "").upper()
    if verb not in _MUTATING_METHODS:
        return False
    if path in _OPEN_POST_PATHS:
        return False
    if any(path == p.rstrip("/") or path.startswith(p) for p in _ADMIN_MUTATION_PREFIXES):
        return True
    if path.startswith("/api/models/") and any(
        verb == m and path.endswith(s) for m, s in _ADMIN_SETTINGS_SUFFIXES
    ):
        return True
    if verb == "DELETE" and path.startswith("/api/models/") and path.endswith("/monitor"):
        return False  # D95: stops a live monitor; deletes nothing on disk
    return verb == "DELETE" and any(path.startswith(p) for p in _ADMIN_DELETE_PREFIXES)


#: Admin-scope writes an install with NO credentials still takes from any caller.
#: Residency and its upkeep (rescans, unload-all, benchmarks, restarting one
#: model's child) have been open there since D32 for LM Studio parity. Everything
#: else a scoped key would need ``admin`` or ``models`` for is refused to an
#: untrusted caller, listed in ``_ADMIN_MUTATION_PREFIXES`` or not (D101).
#: That list was the only gate, so a route added beside it was open until somebody
#: remembered it -- ``POST /api/server/stop`` was, to any page that re-pointed its
#: name at 127.0.0.1.
_OPEN_INSTALL_ADMIN_ROUTES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("POST", re.compile(r"/api/engine/validate-flags")),
    ("POST", re.compile(r"/api/(models|adapters)/scan")),
    ("POST", re.compile(r"/api/models/unload-all")),
    (
        "POST",
        re.compile(
            r"/api/models/.+/"
            r"(adapter-scales|benchmark|benchmark-parallel|probe|restart|default/verify)"
        ),
    ),
    ("DELETE", re.compile(r"/api/benchmark/jobs/[^/]+")),
    ("POST", re.compile(r"/props")),  # only ever answers 405
)


def needs_trusted_caller(method: str, path: str, config: Config | None = None) -> bool:
    """Whether an install with no credentials takes ``method path`` only from this machine.

    The D32 list, plus (D101) every other write whose scope is ``models`` or
    ``admin`` unless :data:`_OPEN_INSTALL_ADMIN_ROUTES` names it, plus the reads
    that are ``admin`` or ``models`` with a key: accounts, keys, the audit log,
    the doctor and the download leftovers say who may log in and how the disk is
    laid out, which is nobody's business merely because no key exists yet.
    """
    verb = (method or "").upper()
    if config is not None and is_mcp_path(path, config):
        return verb in _MUTATING_METHODS
    if verb not in _MUTATING_METHODS:
        return path.startswith(_ADMIN_READ_PREFIXES)
    if is_admin_mutation(verb, path):
        return True
    if any(verb == v and pattern.fullmatch(path) for v, pattern in _OPEN_INSTALL_ADMIN_ROUTES):
        return False
    return required_scope(verb, path, config) in {"models", "admin"}


def _is_served(request: Any) -> bool:
    """Whether some route answers this method and path; ``True`` when it cannot be told.

    Nothing is behind a write no route takes, so the router says 404 or 405 as it
    always did rather than this module saying 403: clients probe for endpoints.
    """
    try:
        return any(
            route.matches(request.scope)[0] is Match.FULL for route in request.app.router.routes
        )
    except Exception:  # noqa: BLE001 - a stand-in request, or a route type of its own mind
        return True


def request_path(request: Any) -> str:
    """The path the router will match, straight from the ASGI scope.

    ``request.url`` is rebuilt from the ``Host`` header and re-parsed, so its path
    is only as good as that round trip; Starlette releases before the ``Host`` was
    validated there let ``Host: x/health?`` turn any path into a public one. The
    rule and the router must read the same string.
    """
    scope = getattr(request, "scope", None)
    raw = scope.get("path") if isinstance(scope, Mapping) else None
    return raw if isinstance(raw, str) and raw else str(request.url.path)


def _is_ip_literal(host_header: str | None) -> bool:
    """Whether a ``Host`` header is an address, which DNS cannot re-point."""
    import ipaddress

    key = origin_key(host_header, "http")
    if key is None:
        return False
    try:
        ipaddress.ip_address(key[0])
    except ValueError:
        return False
    return True


def foreign_page_request(request: Any, config: Config) -> bool:
    """A web page of another site sending a write to an install with no credentials (D101).

    Inference and residency are open there, and a browser sends a ``text/plain``
    POST to ``http://127.0.0.1:1234`` for any page that asks: it cannot read the
    answer, but the model has loaded and the GPU has run. ``Host``-based checks do
    not see it. Allowed: no ``Origin`` (every non-browser client), a loopback page,
    an origin listed in ``server.cors_origins`` (``*`` included: that setting means
    any page may use the API), a page this server served itself under an address or
    a name it answers to, and non-web origins such as a browser extension's.
    """
    headers = getattr(request, "headers", None)
    origin = ((headers.get("origin") if headers is not None else None) or "").strip()
    if not origin:
        return False
    if origin.lower() != "null" and not origin.lower().startswith(("http://", "https://")):
        return False
    allowed = list(config.server.cors_origins)
    if any(entry.strip() == "*" for entry in allowed) or origin_allowed(origin, allowed):
        return False
    if cross_site_browser_request(request):
        return True
    host = headers.get("host") if headers is not None else None
    return not (_is_ip_literal(host) or host_header_trusted(request, config))


def is_local_request(request: Any) -> bool:
    """A caller on this machine, or an in-process call (no peer at all).

    The in-process case is the GUI invoking a route handler directly and the
    tests' ``TestClient`` shims; both are trusted the way ``may_reveal_pin``
    trusts them. Behind a reverse proxy the peer is the proxy -- a documented
    limit of any peer-address check; put the proxy behind ``server.api_key``.
    """
    client = getattr(request, "client", None)
    host = getattr(client, "host", None)
    if not host:
        return True
    return _is_loopback(str(host))


def cross_site_browser_request(request: Any) -> bool:
    """True for a browser request whose ``Origin`` is not this server's own origin.

    The D32 gate trusts a loopback peer -- and the operator's browser *is* a
    loopback peer. With the shipped ``cors_origins: ["*"]`` any page the
    operator visits can preflight and send ``PATCH /api/config`` to
    ``http://127.0.0.1:1234`` and arrive looking local, so a peer-address
    check alone leaves every box-changing route (and the PIN reveal) one
    malicious tab away. The GUI's websocket gate already refuses a cross-site
    upgrade for exactly this reason; this is the same rule for the API.

    The comparison includes the port, unlike the websocket gate: a page served
    by another local web app (a ComfyUI custom node, a dev server) is also a
    loopback peer, and it is not this server. Non-browser clients send no
    ``Origin`` and pass; so does an in-process call with no headers at all.
    ``Origin: null`` (sandboxed frames, some redirects) is foreign.
    """
    headers = getattr(request, "headers", None)
    if headers is None:
        return False
    scheme = str(getattr(getattr(request, "url", None), "scheme", "") or "http")
    return cross_site_origin(headers.get("origin"), headers.get("host"), scheme)


def host_header_trusted(request: Any, config: Config) -> bool:
    """Whether the ``Host`` header names this server, not an attacker's domain.

    DNS rebinding: a page on ``evil.test`` whose name is re-pointed at 127.0.0.1
    reaches this server from a loopback peer, and (for a same-origin request)
    its ``Origin`` equals its ``Host``, so :func:`cross_site_browser_request`
    waves it through. Only the ``Host`` it must send gives it away. Accepted:
    no ``Host`` at all (HTTP/1.0, an in-process call), a loopback literal or
    ``localhost`` (any port), the host of an explicit ``server.cors_origins``
    entry, or an entry of ``server.allowed_hosts`` (host, host:port or a URL;
    without a port it matches any port). The rule itself lives in
    :func:`studioforge.authkeys.host_names_this_server` so the watchdog applies
    the same one.
    """
    headers = getattr(request, "headers", None)
    if headers is None:
        return True
    server = getattr(config, "server", None)
    return host_names_this_server(
        headers.get("host"),
        allowed_hosts=list(getattr(server, "allowed_hosts", None) or []),
        cors_origins=list(getattr(server, "cors_origins", None) or []),
    )


def trusted_local_request(request: Any, config: Config) -> bool:
    """The "caller on this machine" shortcut behind every D32 / PIN-reveal decision.

    True only for: an in-process call (no peer), or a loopback peer that is
    not a cross-site browser page, whose ``Host`` names this server
    (:func:`host_header_trusted`), on an install that is not
    ``server.behind_proxy`` (where a loopback peer is the proxy, so it says
    nothing about the real client).
    """
    client = getattr(request, "client", None)
    if not getattr(client, "host", None):
        return True
    if getattr(getattr(config, "server", None), "behind_proxy", False):
        return False
    return (
        is_local_request(request)
        and not cross_site_browser_request(request)
        and host_header_trusted(request, config)
    )


REMOTE_ADMIN_NOTE = (
    "this management route changes the server itself and server.api_key is not set, so it "
    "is only accepted from this machine or with the MCP pairing PIN (header 'X-MCP-Pin', "
    "or as the bearer token -- sfctl sends it that way). A browser request from another "
    "origin is not 'this machine', even on loopback. Set server.api_key on the Setup "
    "tab to manage the server remotely with a real credential."
)


#: The D32 refusal for a body-gated action rather than a whole route. Same
#: three ways out as :data:`REMOTE_ADMIN_NOTE`, worded for a request whose
#: other fields are perfectly acceptable: the caller is told the route itself
#: stays open, so dropping the one field is a working retry.
REMOTE_ADMIN_ACTION_NOTE = (
    "server.api_key is not set, so a field that changes the server's own saved state is "
    "only accepted from this machine or with the MCP pairing PIN (header 'X-MCP-Pin', or "
    "as the bearer token -- sfctl sends it that way). A browser request from another origin "
    "is not 'this machine', even on loopback. Set server.api_key on the Setup tab to manage "
    "the server remotely with a real credential. The rest of this route stays open: the same "
    "request without that field is accepted."
)


def is_admin_caller(request: Any, config: Config) -> bool:
    """D32's "may change the box" test, as a boolean rather than a refusal (D55).

    Same three acceptances as :func:`require_admin_action`, in the same order:
    ``server.api_key`` configured (the middleware already authenticated this
    request), a caller on this machine that is not a cross-site browser page,
    or the MCP pairing PIN.

    Used where the answer *shapes* a response rather than refusing it -- how
    much of a log or a process listing this caller may see, whether a
    lease-held model may be unloaded. The difference in that answer says whether
    a PIN was right, so a wrong one feeds the lockout and none is compared
    during one (D101, :func:`_pin_opens`). A caller that sends no PIN, which is
    nearly all of them, is being measured and counts as nothing.
    """
    established = principal_of(request)
    if established is not None and established.kind in _CREDENTIAL_KINDS:
        # A scoped key is only as powerful as its scope: an inference key on
        # this machine is not an admin because it is on this machine.
        return established.allows("admin")
    if config.server.api_key:
        return True
    if trusted_local_request(request, config):
        return True
    return _pin_opens(request, config)


def _pin_opens(request: Any, config: Config) -> bool:
    """Whether this request carries the pairing PIN, for :func:`is_admin_caller`.

    A program that needs no key often sends a made-up one (``Bearer lm-studio``), and an
    open install serves it; only something that looks like a PIN is taken for a guess.
    Asked several times per request by some routes, so the answer is kept on it.
    """
    mcp_config = getattr(config, "mcp", None)
    pin = str(getattr(mcp_config, "pin", None) or "") if mcp_config else ""
    if not pin:
        return False
    candidate = extract_pin(request)
    if candidate is None:
        bearer = extract_key(request)
        if bearer and (bearer.isdigit() or not pin.isdigit()):
            candidate = bearer
    if not candidate:
        return False
    state = getattr(request, "state", None)
    known = getattr(state, "pin_opens", None) if state is not None else None
    if isinstance(known, bool):
        return known
    client = _client_of(request)
    opens = GUARD.retry_after(client) <= 0 and _matches(candidate, pin)
    if not opens and GUARD.retry_after(client) <= 0:
        GUARD.record_guess(client, candidate)
    if state is not None:
        with contextlib.suppress(Exception):
            state.pin_opens = opens
    return opens


def is_local_admin_caller(request: Any, config: Config) -> bool:
    """A caller on this machine that ALSO presented an admin credential.

    Stricter than :func:`is_admin_caller`, for the settings in
    :data:`studioforge.config.LOCAL_ONLY_CONFIG_PATHS` (keys that weaken a
    security floor): the D32 shortcuts do not count. A credential alone is not
    enough -- the caller must be :func:`trusted_local_request` (loopback, not a
    cross-site page, a ``Host`` naming this server, not ``behind_proxy``) -- and
    being local is not enough either: it needs an owner session, an admin-scope
    key or ``server.api_key``. The MCP PIN never counts.

    An in-process call (no peer at all: the panel, which checks its own viewer
    with :func:`studioforge.gui.tabs.viewer_is_local_admin` before calling the
    route) is trusted the way :func:`is_local_request` trusts it.
    """
    client = getattr(request, "client", None)
    if not getattr(client, "host", None):
        return True
    if not trusted_local_request(request, config):
        return False
    established = principal_of(request)
    return bool(
        established is not None
        and established.kind in {"key", "legacy", "owner"}
        and established.allows("admin")
    )


def require_admin_action(request: Request, config: Config, action: str) -> None:
    """D32 for an admin action the path-based middleware cannot see (D48).

    :func:`is_admin_mutation` decides from ``method`` + ``path`` alone, which is
    everything it can know before the body is read. Some routes are deliberately
    open as a whole and carry ONE optional flag that writes settings --
    ``POST /api/models/{id}/load-recommended`` with ``persist: true`` is the
    first: residency stays open for LM Studio parity, but the persisted profile
    outlives the instance exactly like the ``PUT /settings`` that
    ``_ADMIN_SETTINGS_SUFFIXES`` guards. A handler calls this once it has parsed
    the body and knows the box change is really being asked for.

    Same three acceptances as the middleware's D32 branch, in the same order:
    ``server.api_key`` configured means :func:`check_request` already
    authenticated this request and there is nothing left to prove; otherwise a
    caller on this machine that is not a cross-site browser page; otherwise the
    MCP pairing PIN. Anything else is the existing 403
    ``remote_admin_requires_credential``, with ``action`` naming the thing being
    refused so the message is about the flag, not the route.

    Args:
        request: the live request -- its peer, ``Origin`` and headers are read.
        config: the server config, for ``server.api_key`` and ``mcp.pin``.
        action: what is being refused, as a noun phrase for the message
            ("persisting the resolved profile to this model's settings").

    Raises:
        AuthError: 403 ``remote_admin_requires_credential``.
    """
    established = principal_of(request)
    if established is not None and established.kind in _CREDENTIAL_KINDS:
        if established.allows("admin"):
            return
        raise deny_scope(established, "admin", action)
    if config.server.api_key:
        return
    if trusted_local_request(request, config):
        return

    mcp_config = getattr(config, "mcp", None)
    pin = getattr(mcp_config, "pin", None) if mcp_config else None
    candidate = extract_pin(request) or extract_key(request)
    client = _client_of(request) if candidate else None
    if pin and candidate and _matches(candidate, str(pin)):
        GUARD.record_success(client)
        return
    # Fed into the same process-wide lockout the middleware consults on the way
    # in, so a wrong PIN costs the same here as it does on a gated path.
    if candidate:
        GUARD.record_failure(client)
    note = " " + PIN_IN_QUERY_NOTE if pin_in_query(request) else ""
    raise AuthError(
        f"Refusing {action}: " + REMOTE_ADMIN_ACTION_NOTE + note,
        code="remote_admin_requires_credential",
        status_code=403,
    )


# ---------------------------------------------------------------------------
# Scopes, posture and the bind rule
# ---------------------------------------------------------------------------

#: Paths that expose or change who may log in. Admin even to read.
_ADMIN_READ_PREFIXES: tuple[str, ...] = (
    "/api/keys",
    "/api/users",
    "/api/audit",
    # Who used which model how much (D102).
    "/api/usage",
    # What this server itself holds: whether each secret is set and where it lives (D101).
    "/api/secrets",
    # Notices name keys, drive paths and downloads (D104).
    "/api/notices",
    # Which addresses are locked out, and the button that clears one (D101).
    "/api/auth/lockouts",
    "/api/doctor",
    "/api/support-bundle",
    # Absolute paths into the model directories (the username, the drive
    # layout), and the list a DELETE acts on: for whoever may run that DELETE.
    "/api/downloads/leftovers",
)
#: What a ``models`` key adds to ``inference`` (D93): the download queue --
#: queue, pause, resume and cancel (``POST``/``DELETE /api/downloads...``), the
#: stale-leftovers list and its delete, and LM Studio's native download. Nothing
#: else ``admin`` guards: deleting a model, pins, settings, config, engines,
#: keys, users and restarts stay ``admin``. Matched as the path or a path below it.
_MODELS_PATHS: tuple[str, ...] = ("/api/downloads", "/api/v1/models/download")


def _is_models_path(path: str) -> bool:
    return any(path == p or path.startswith(p + "/") for p in _MODELS_PATHS)


#: Per-model writes an ``inference`` key may make: loading is what a first
#: request does anyway (JIT), and ``test`` is one short completion.
_INFERENCE_MODEL_SUFFIXES: tuple[str, ...] = (
    "/load",
    "/load-recommended",
    "/unload",
    "/test",
    # D95: a check is part of running a load, like the load that asked for it.
    "/monitor/check",
)
#: Browser-reachable inference surfaces (prefix-matched, so routes added later
#: -- LM Studio's ``/api/v1``, Anthropic's ``/v1/messages`` -- are covered
#: without an edit here).
_INFERENCE_PREFIXES: tuple[str, ...] = ("/v1/", "/api/v0/")
#: LM Studio's native ``/api/v1`` is NOT prefix-matched: a mutating route added
#: there later must be a deliberate decision (``admin`` until listed here), not
#: an ``inference`` key's accidental permission. Model download stays ``admin``.
_INFERENCE_NATIVE_POSTS: frozenset[str] = frozenset(
    {
        "/api/v1/chat",
        "/api/v1/models/load",
        "/api/v1/models/unload",
        # llama-server's own root routes (D90). Loading and unloading through the
        # router vocabulary is the same residency right the per-model routes give
        # an ``inference`` key; the natives are inference.
        "/models/load",
        "/models/unload",
        "/tokenize",
        "/detokenize",
        "/apply-template",
        "/completion",
        "/embedding",
        "/infill",
        "/reranking",
        "/rerank",
    }
)


def required_scope(
    method: str, path: str, config: Config | None = None, *, deep: bool = False
) -> str:
    """The weakest scope that may call ``method path``: read, inference, models or admin.

    * ``/mcp``: ``read`` here -- each tool then demands its own scope
      (:mod:`studioforge.mcp_policy`).
    * Reads (GET/HEAD) are ``read``, except the account/audit/doctor pages.
    * ``/v1/*`` and ``/api/v0/*`` POSTs, plus the three native ``/api/v1`` ones (chat,
      models/load, models/unload), are ``inference``; any other ``/api/v1`` write is
      ``admin``.
    * The download queue (:data:`_MODELS_PATHS`: every write under ``/api/downloads``,
      the native ``/api/v1/models/download``, and reading the leftovers list) is
      ``models`` (D93).
    * The tenant half of the VRAM protocol (:func:`is_tenant_protocol`: take,
      renew or release a lease; register or deregister a tenant) is
      ``inference``; the handlers then bind each lease and registration to the
      key that created it. The rest of ``/api/leases`` and ``/api/tenants`` is
      ``admin``.
    * Every route the D32 prefix list guards is ``admin``, and so is every
      other mutating ``/api`` route, except loading/unloading/testing a model.
    * ``/health?deep=true`` runs a real completion per model: ``inference``.
    """
    verb = (method or "").upper()
    if config is not None and is_mcp_path(path, config):
        return "read"
    if path in PUBLIC_PATHS:
        return "inference" if deep else "read"
    if verb in {"GET", "HEAD", "OPTIONS"}:
        if path.startswith(_ADMIN_READ_PREFIXES):
            return "models" if _is_models_path(path) else "admin"
        return "read"
    if is_tenant_protocol(verb, path):
        return "inference"
    if path.startswith("/api/broker/v1/"):
        # The broker asks for ``admin`` itself where docs/BROKER.md section 10 says so; what an
        # ``inference`` key may do there depends on whose it is, not on the path.
        return "inference"
    if _is_models_path(path):
        return "models"
    if is_admin_mutation(verb, path):
        return "admin"
    if path.startswith(_INFERENCE_PREFIXES) or path.rstrip("/") in _INFERENCE_NATIVE_POSTS:
        return "inference"
    if (
        path.startswith("/api/models/")
        and verb == "POST"
        and path.endswith(_INFERENCE_MODEL_SUFFIXES)
    ):
        return "inference"
    if path.startswith("/api/models/") and verb in {"PUT", "DELETE"} and path.endswith("/monitor"):
        # D95: turning the monitor on is what a load's own `monitor` does, and
        # a load is ``inference``; the handler checks lease ownership.
        return "inference"
    return "admin"


def auth_enforced(config: Config, accounts: Any = None) -> bool:
    """Whether a request must carry a valid credential.

    True when ``server.api_key`` is set, when any active API key exists, or when
    a listener is reachable from the network *and* an owner account exists or
    a key or an account ever did (revoking the last key, or deleting the last account,
    at runtime must not reopen a network-bound server: the bind rule is only checked at
    start).
    False for a loopback-only install with no credentials (the first-run state)
    -- and for a network-bound one that never had any, a state
    ``studioforge serve`` refuses to start in (:func:`check_bind_rule`), so it
    is only reachable by embedding the app, where the legacy open rules (D32)
    still apply.
    """
    if config.server.api_key:
        return True
    if accounts is None:
        return False
    if accounts.has_active_keys_cached():
        return True
    if not remote_services(config):
        return False
    had_keys = getattr(accounts, "had_keys_cached", None)
    had_owner = getattr(accounts, "had_owner_cached", None)
    return bool(
        accounts.has_owner_cached()
        or (callable(had_keys) and had_keys())
        or (callable(had_owner) and had_owner())
    )


def panel_sign_in_required(config: Config, accounts: Any = None) -> bool:
    """Whether the control panel asks for a sign-in: :func:`auth_enforced`, plus one case.

    ``server.behind_proxy`` with an owner account and no API key. The API stays
    open there (inference keeps its LM Studio parity; box changes need an admin
    key or the PIN, since loopback trust is off), but the panel cannot tell this
    machine from a proxied client either, so without a sign-in nobody -- the
    owner included -- could change anything from it, and the owner session the
    doctor points at would be unreachable. Asking for the owner's sign-in gives
    that session back. Only when an owner exists: a sign-in page nobody can pass
    would lock the panel's reads away too.
    """
    if auth_enforced(config, accounts):
        return True
    if accounts is None or not getattr(config.server, "behind_proxy", False):
        return False
    return bool(accounts.has_owner_cached())


def has_admin_credential(config: Config, accounts: Any = None) -> bool:
    """An owner account, an active admin key, or the (deprecated) ``server.api_key`` exists."""
    if config.server.api_key:
        return True
    return bool(accounts is not None and accounts.has_admin_credential())


def check_bind_rule(config: Config, accounts: Any = None) -> None:
    """Refuse to start a network-reachable server that nobody has to log in to.

    Raises ``auth_required_for_remote_bind`` (catalogued) naming the exposed
    services and the two commands that fix it. Loopback-only binds always pass.
    """
    exposed = remote_services(config)
    if not exposed or has_admin_credential(config, accounts):
        return
    services = ", ".join(name for name, _host in exposed)
    hosts = ", ".join(host for _name, host in exposed)
    raise AuthError(
        f"Refusing to start: {services} would listen on a non-loopback address ({hosts}) but "
        "no owner account or admin API key exists, so anyone on the network could drive this "
        "server. Fix: run `studioforge setup` (creates the owner account) or "
        "`studioforge keys create --name admin --scope admin`, then start again. To stay "
        "local-only instead, set server.host, gui.host and watchdog.host to 127.0.0.1 "
        "(config.yaml).",
        code="auth_required_for_remote_bind",
        status_code=503,
        details={"exposed": [{"service": n, "host": h} for n, h in exposed]},
    )


def accounts_of(request: Any) -> Any:
    """The :class:`~studioforge.core.accounts.AccountStore` of the app serving ``request``."""
    try:
        app = request.app
    except (AttributeError, KeyError):  # a bare scope (tests, in-process calls) has no app
        return None
    return getattr(getattr(app, "state", None), "accounts", None)


def principal_of(request: Any) -> Principal | None:
    """The principal :func:`check_request` established for ``request``, if any."""
    state = getattr(request, "state", None)
    found = getattr(state, "principal", None) if state is not None else None
    return found if isinstance(found, Principal) else None


#: Principal kinds that came from a presented credential (not "no credential at all").
_CREDENTIAL_KINDS = frozenset({"key", "legacy", "owner", "pin"})

_PIN_WARN_INTERVAL_S = 600.0
_last_pin_warning = 0.0


def _warn_pin_deprecated() -> None:
    """One WARNING per ten minutes when the deprecated PIN authenticates a call."""
    global _last_pin_warning
    now = time.monotonic()
    if _last_pin_warning and now - _last_pin_warning < _PIN_WARN_INTERVAL_S:
        return
    _last_pin_warning = now
    from studioforge.logging import get_logger

    get_logger(__name__).warning(
        "a client authenticated with the deprecated mcp.pin; switch it to a scoped API key "
        "(`studioforge keys create --scope admin`) -- the PIN will stop being minted in a "
        "future release"
    )


def resolve_principal(
    provided: str | None,
    header_pin: str | None,
    config: Config,
    accounts: Any = None,
    *,
    on_mcp: bool = False,
    count: bool = True,
    used_from: str | None = None,
) -> Principal | None:
    """Who a presented credential belongs to, or ``None`` if it is nobody's.

    Order: ``server.api_key`` -> scoped key -> ``mcp.pin`` (MCP path only).
    Raises :class:`AuthError` for a stored key that cannot be used (revoked,
    expired, over its rate limit). ``count=False`` re-checks a credential the
    middleware already admitted without spending the key's rate-limit budget.
    """
    expected = config.server.api_key
    if expected and provided and _matches(provided, expected):
        if accounts is not None:
            return accounts.authenticate_legacy(expected, count=count, used_from=used_from)
        return Principal("legacy", "", "legacy", "admin")
    if provided and accounts is not None and looks_like_key(provided):
        found = accounts.authenticate(provided, count=count, used_from=used_from)
        if found is not None:
            return found
    if on_mcp:
        pin = getattr(getattr(config, "mcp", None), "pin", None)
        candidate = header_pin or provided
        if pin and candidate and _matches(candidate, str(pin)):
            if count:
                _warn_pin_deprecated()
            return Principal("pin", "", "mcp-pin", "admin")
    return None


def key_during_lockout(
    provided: str | None, accounts: Any, *, used_from: str | None = None, count: bool = True
) -> Principal | None:
    """The scoped key a locked-out address presented, when it is a good one (D101).

    ``None`` for everything else, a revoked or expired key included: the caller then
    answers with the lockout. A key over its own rate limit raises that refusal.
    """
    if accounts is None or not is_issued_token(provided):
        return None
    try:
        found = accounts.authenticate(provided, count=count, used_from=used_from)
    except AuthError as exc:
        if exc.code == "key_rate_limited":
            raise
        return None
    return found if passes_lockout(provided, found) else None


def key_owner_of(request: Any) -> str | None:
    """The ownership tag a lease or tenant row is stamped with.

    Only a scoped key has one: ``key:<id>``, the only tag an ``inference``
    key can ever match. An owner session, ``server.api_key``, the PIN and a
    local or in-process caller are ``None`` -- shared or keyless credentials
    that name no particular tenant. A ``None`` row (those, and every lease
    written before 2.0.1) is administered by an ``admin`` caller, or by its
    holder's D55 proof (``mgmt_routes.lease_holder_may_act``: the label plus
    the registering peer or the lease's own token) -- the same proof that
    already lets that holder unload the lease's models.
    """
    found = principal_of(request)
    if found is not None and found.kind == "key" and found.id:
        return found.actor
    return None


def owner_check(principal: Principal | None, owner: str | None, what: str) -> None:
    """403 unless ``principal`` may act on a row stamped with ``owner`` (2.0.1).

    The principal-level rule behind :func:`require_owner`, shared with the MCP
    tools (which have a principal but no request). ``None`` is an in-process
    caller that never crossed a network and passes, like ``admin``.
    """
    if principal is None or principal.allows("admin"):
        return
    if owner and principal.kind == "key" and principal.actor == owner:
        return
    raise AuthError(
        f"{what} was not created by this API key. A key with the `inference` scope may renew, "
        "release or deregister only what it created itself; an `admin` key may act on any.",
        code="permission_denied",
        status_code=403,
        details={"scope": principal.scope, "needed": "owner-or-admin"},
    )


def require_owner(request: Any, owner: str | None, what: str) -> None:
    """403 unless the caller may act on a row stamped with ``owner`` (2.0.1).

    An ``admin`` caller may act on any row; so may a request with no
    established principal (an in-process call that never crossed a network).
    Anyone else -- an ``inference`` key -- only on a row its own key created.
    The message names the row kind and the rule but not the owner: which key
    holds a card is not the asker's business.
    """
    owner_check(principal_of(request), owner, what)


def deny_scope(principal: Principal, need: str, action: str) -> AuthError:
    return AuthError(
        f"This credential's scope ({principal.scope}) is not enough for {action}; it needs "
        f"{need}. Use a key with the scope the message names (read < inference < models < "
        "admin): "
        "`studioforge keys create --scope admin`, or the panel's Users & Keys page.",
        code="permission_denied",
        status_code=403,
        details={"scope": principal.scope, "needed": need},
    )


def _remember(request: Any, principal: Principal) -> None:
    """Attach the established principal to the request for handlers and the audit log."""
    try:
        request.state.principal = principal
    except Exception:  # noqa: BLE001 - a stand-in request without .state still authenticates
        return


def check_request(request: Request, config: Config, accounts: Any = None) -> None:
    """Raise :class:`AuthError` unless the request is authorized.

    Three credentials are accepted, tried in this order (see the module
    docstring): ``server.api_key`` (deprecated, admin), a scoped API key, and
    ``mcp.pin`` (deprecated, admin, **MCP path only** -- a short pairing code
    that grants the management tools, never inference or the rest of the API).

    A valid credential establishes a :class:`~studioforge.authkeys.Principal`
    (stored on ``request.state``) whose scope must cover the route
    (:func:`required_scope`): a read-only key cannot POST, an inference key
    cannot change configuration. That holds even on an install that otherwise
    needs no credential.

    When no credential matches: if auth is not enforced (:func:`auth_enforced`:
    loopback-only, no keys, no ``server.api_key``) the server is open, which
    matches how LM Studio behaves out of the box -- but an MCP PIN is still
    enforced when one is configured, so the control plane is never accidentally
    the *least* protected surface. And on that open install the routes that
    change the *box* -- edit config, delete files, restart, install an engine or
    an update, queue downloads, kill processes -- need a caller on this machine
    or the PIN (D32): the MCP ``set_config`` tool demanded the PIN while
    ``PATCH /api/config`` -- same capability, same process -- demanded nothing,
    and anyone on the LAN could set ``server.api_key`` and lock the owner out.
    """
    path = request_path(request)
    if request.method == "OPTIONS":
        return
    deep = False
    if is_public_brief_capabilities(path, request.query_params, config):
        return
    if path in PUBLIC_PATHS:
        # The liveness form stays credential-free for watchdogs and load
        # balancers -- but /health?deep=true is genuine inference against
        # every loaded model, so it needs the key like any other request.
        raw_deep = (request.query_params.get("deep") or "").strip().lower()
        if raw_deep in _FALSY:
            return
        deep = True

    accounts = accounts if accounts is not None else accounts_of(request)
    mcp_config = getattr(config, "mcp", None)
    on_mcp = is_mcp_path(path, config)
    pin = getattr(mcp_config, "pin", None) if mcp_config else None
    pin_required = bool(getattr(mcp_config, "pin_required", False)) and bool(pin)

    provided = extract_key(request)
    header_pin = extract_pin(request)

    # Only credentialed traffic is throttled. An open install serves plenty of
    # requests that carry nothing at all (that is the LM Studio parity the
    # product depends on), and counting those would let a chatty poller lock
    # the operator's own address out of a server neither of them was attacking.
    client = _client_of(request) if (provided or header_pin) else None
    throttled = _throttled(client) if client is not None else None
    try:
        if throttled is not None:
            # Nothing that can be guessed is compared, so a correct guess that lands
            # during a lockout still buys nothing. A scoped key cannot be guessed and
            # is let through (D101).
            principal = key_during_lockout(provided, accounts, used_from=_used_from(request))
            if principal is None:
                raise throttled
        else:
            principal = resolve_principal(
                provided,
                header_pin,
                config,
                accounts,
                on_mcp=on_mcp,
                count=True,
                used_from=_used_from(request),
            )
    except AuthError as exc:
        # A revoked or expired key is a wrong credential for lockout purposes;
        # a rate-limited one is a right credential used too fast. An attempt made
        # during a lockout does not lengthen it.
        if throttled is None and exc.code != "key_rate_limited":
            GUARD.record_failure(client)
        raise
    if principal is not None:
        if throttled is None and principal.allows("admin"):
            # Only a credential as strong as the ones being guessed (the PIN,
            # the owner password: both admin) forgives earlier failures. A
            # read or inference key clearing the record would let its holder
            # interleave one good request between every three PIN guesses and
            # walk the 8-digit space with no lockout at all -- a privilege
            # escalation from the weakest key to admin.
            GUARD.record_success(client)
        _remember(request, principal)
        need = required_scope(request.method, path, config, deep=deep)
        if not principal.allows(need):
            raise deny_scope(principal, need, f"{request.method} {path}")
        return

    enforced = auth_enforced(config, accounts)

    if on_mcp and pin and pin_required:
        candidate = header_pin or provided
        if candidate:
            GUARD.record_failure(client)
        note = " " + PIN_IN_QUERY_NOTE if pin_in_query(request) else ""
        raise AuthError(
            "This MCP endpoint needs a credential: an API key (preferred) or the pairing PIN. "
            "Send it as 'Authorization: Bearer <key-or-pin>' or 'X-MCP-Pin: <pin>'. The PIN is "
            "on the server: the startup banner, `studioforge config`, or the control panel "
            "(Setup -> Network & access). GET /api/mcp/info returns 'pin': null "
            "to a caller in your position -- it only reveals the PIN to someone "
            "who is already on the box or already authenticated, which is the "
            "point of it being a credential." + note,
            code="invalid_mcp_pin",
        )

    if not enforced:
        # D32 covers the MCP plane too. Every streamable-HTTP JSON-RPC call is
        # a POST, and the tools behind it (set_config, delete_model,
        # download_model, reserve_gpus) are the same box changes the HTTP
        # routes gate -- so with no key, a remote caller needs the PIN here
        # even when `mcp.pin_required` is off. That toggle used to be the one
        # way to make the control plane the *least* protected surface: on an
        # open install it opened set_config to the LAN with no credential at
        # all. It now relaxes same-machine callers only. The GET side (the SSE
        # stream) stays open, like every other read.
        gated = needs_trusted_caller(request.method, path, config)
        local = trusted_local_request(request, config)
        if gated and not local and (is_admin_mutation(request.method, path) or _is_served(request)):
            candidate = header_pin or provided
            if pin and candidate and _matches(candidate, str(pin)):
                # D32: on an open install the PIN also opens the box-changing
                # HTTP routes, not only /mcp (deprecated, like the PIN itself).
                GUARD.record_success(client)
                _warn_pin_deprecated()
                _remember(request, Principal("pin", "", "mcp-pin", "admin"))
                return
            if candidate:
                GUARD.record_failure(client)
            note = " " + PIN_IN_QUERY_NOTE if pin_in_query(request) else ""
            raise AuthError(
                REMOTE_ADMIN_NOTE + note,
                code="remote_admin_requires_credential",
                status_code=403,
            )
        writes = (request.method or "").upper() in _MUTATING_METHODS and not on_mcp
        # ``GET /health?deep=true`` is the one read that runs the models, and an <img>
        # tag sends it: no Origin on that, but the browser still says where it is from.
        embedded = deep and request.headers.get("sec-fetch-site") == "cross-site"
        if embedded or ((writes or deep) and foreign_page_request(request, config)):
            origin = request.headers.get("origin") or "another site"
            raise AuthError(
                f"Refused: a page from '{origin}' may not send requests to this server. Add the "
                "page's origin to server.cors_origins if it is an app you use.",
                code="origin_not_allowed",
                status_code=403,
            )
        _remember(
            request,
            Principal("local", "", "unauthenticated", "admin")
            if local
            else Principal("anonymous", "", "unauthenticated", "inference"),
        )
        return
    if provided or header_pin:
        # A wrong X-MCP-Pin header is a failed credential too: without this a
        # caller could walk the 8-digit PIN space through the header without
        # ever tripping the per-address lockout (only the bearer form counted).
        GUARD.record_failure(client)
    asks_the_broker = path.startswith(BROKER_PATH)
    if (path == WHOAMI_PATH or asks_the_broker) and not (provided or header_pin):
        # The one route a program calls to find out what is wrong with its key, so "none
        # arrived" and "that one is wrong" are different codes here. Every other route
        # keeps ``invalid_api_key`` for both, which clients match on.
        raise missing_key()
    if provided and looks_like_key(provided):
        message = "Incorrect API key provided."
    else:
        message = "An API key is required."
    raise AuthError(
        message + " Send it as 'Authorization: Bearer <key>' (or 'X-API-Key'). Create one with "
        "`studioforge keys create`, or in the panel under Users & Keys."
    )


def missing_key() -> AuthError:
    return AuthError(
        "No API key was sent. Send it as 'Authorization: Bearer <key>' (or 'X-API-Key').",
        code="missing_api_key",
    )


def _is_loopback(host: str) -> bool:
    import ipaddress

    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def may_reveal_pin(request: Any, config: Config) -> bool:
    """Whether this caller may be handed the MCP pairing PIN in full.

    ``/api/mcp/info`` and ``/api/openclaw-setup`` return ``mcp.pin`` verbatim so
    that pairing a client is one request. That reasoning ("the caller is already
    authenticated to reach this route") holds only when ``server.api_key`` is
    set -- and the shipped default leaves it unset, which is precisely the
    install where the PIN is the *only* credential guarding the MCP control
    plane. On such a box, bound to ``0.0.0.0`` by default, anything on the LAN
    could read the PIN off an open endpoint and then use it to load, unload,
    delete and download models. The PIN was theatre exactly when it mattered.

    So: reveal when a credential was actually required to get here, and
    otherwise only to a caller on this machine. A request with no peer at all is
    an in-process call (the GUI renders these panels by invoking the route
    handler directly) and is trusted -- it never crossed a network. A browser
    request from another origin is refused even on loopback: with
    ``Access-Control-Allow-Origin: *`` the response body is readable
    cross-origin, so a page the operator visits could otherwise read the PIN
    off ``http://127.0.0.1:1234/api/mcp/info`` and then use it.
    """
    established = principal_of(request)
    if established is not None and established.kind in _CREDENTIAL_KINDS:
        return established.allows("admin")
    if config.server.api_key:
        return True
    return trusted_local_request(request, config)


#: What to say instead of the PIN when it is withheld. Actionable on purpose:
#: the two ways to read it locally, and the one setting that makes this endpoint
#: safe to ask remotely.
PIN_WITHHELD_NOTE = (
    "withheld: server.api_key is not set, so this endpoint requires no "
    "credential and returning the PIN to a remote caller would defeat it. Read "
    "the PIN from the server's startup banner or `studioforge config` on the "
    "host itself, or set server.api_key and ask again."
)


def auth_dependency(config: Config) -> Any:
    async def _dependency(request: Request) -> None:
        check_request(request, config)

    return _dependency
