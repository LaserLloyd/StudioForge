"""studioforge-tenant: the tenant side of StudioForge's VRAM Tenant Protocol (vt.1, vt.2).

A program that shares a GPU box with StudioForge -- an image server, a speech
server, a benchmark harness -- is a *tenant*: it leases a card before it
allocates on it, keeps the lease touched while it works, releases it when done,
and lets a better class ask it to leave (StudioForge DECISIONS.md D43, D56,
D61, D77-D79; the contract is ``docs/TENANTS.md`` in the server repo).

This package is that behaviour, once, as a thin client over the documented
HTTP routes: :class:`TenantClient` (acquire / touch / release / release_stale /
register / deregister / touch_loop) and :func:`vacate_asgi_route` (the D56
callback as an ASGI app a tenant mounts on its own server). ``httpx`` is the
only dependency, needed by :class:`TenantClient` alone, and nothing here imports ``studioforge``.

``vt.2`` (``docs/BROKER.md``) adds a queue, priorities and polite preemption:
:class:`BrokerSession`, for programs that work in threads. Against a server without it, it
speaks ``vt.1``. Keys come from a :class:`KeySource`; ``studioforge_tenant.testing`` has a fake
broker to test against.

What it never does: start StudioForge, start anything else, or ``force`` a
lease. Each program stays its own repo, port, launcher and update path; the
protocol is how they share the cards.
"""

from __future__ import annotations

from studioforge_tenant._wire import (
    PROTOCOL_VERSION,
    Granted,
    Outcome,
    Refused,
    Unreachable,
    Unsupported,
)
from studioforge_tenant.broker import (
    BROKER_PROTOCOL,
    BrokerLease,
    BrokerRequest,
    BrokerSession,
    Failed,
    NotGranted,
    Notice,
    ServerDown,
    Waiting,
    WhoAmI,
    claim,
    wait_async,
)
from studioforge_tenant.events import (
    WebhookVerifier,
    new_webhook_secret,
    sign_webhook,
    webhook_asgi_route,
)
from studioforge_tenant.keys import KEY_NAME, KeyProblem, KeySource
from studioforge_tenant.vacate import (
    VACATE_LEASE_HEADER,
    VACATE_TOKEN_HEADER,
    VacateRequest,
    constant_time_matcher,
    vacate_asgi_route,
)

try:
    from studioforge_tenant.client import TenantClient
except ModuleNotFoundError as _missing:  # everything but the vt.1 client works without httpx
    if _missing.name != "httpx":
        raise

    class TenantClient:  # type: ignore[no-redef]
        """Stands in for the asynchronous client, which needs ``httpx``."""

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            raise ImportError("TenantClient needs the package httpx; BrokerSession does not.")


__version__ = "2.4.0"

__all__ = [
    "BROKER_PROTOCOL",
    "KEY_NAME",
    "PROTOCOL_VERSION",
    "VACATE_LEASE_HEADER",
    "VACATE_TOKEN_HEADER",
    "BrokerLease",
    "BrokerRequest",
    "BrokerSession",
    "Failed",
    "Granted",
    "KeyProblem",
    "KeySource",
    "NotGranted",
    "Notice",
    "Outcome",
    "Refused",
    "ServerDown",
    "TenantClient",
    "Unreachable",
    "Unsupported",
    "VacateRequest",
    "Waiting",
    "WebhookVerifier",
    "WhoAmI",
    "__version__",
    "claim",
    "constant_time_matcher",
    "new_webhook_secret",
    "sign_webhook",
    "vacate_asgi_route",
    "wait_async",
    "webhook_asgi_route",
]
