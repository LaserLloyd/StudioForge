"""OpenAI-shaped error types.

Every error surfaced by the HTTP API is rendered as::

    {"error": {"message": ..., "type": ..., "code": ..., "param": ...}}

which is what the ``openai`` client expects; it parses this envelope to build
its exception hierarchy. A catalogued code (:mod:`studioforge.error_catalog`)
additionally carries the additive ``fix`` and ``docs`` keys. Deviating from the
envelope breaks client-side error handling,
so all API errors flow through :class:`StudioForgeError`.
"""

from __future__ import annotations

from typing import Any

from studioforge.error_catalog import envelope_extras


class StudioForgeError(Exception):
    """Base class for errors that map onto an OpenAI-shaped HTTP response."""

    status_code: int = 500
    error_type: str = "server_error"
    code: str | None = None

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        param: str | None = None,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.param = param
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        self.details = details or {}

    def to_payload(self) -> dict[str, Any]:
        """Render the OpenAI error envelope."""
        error: dict[str, Any] = {
            "message": self.message,
            "type": self.error_type,
            "code": self.code,
            "param": self.param,
        }
        # Additive and catalogue-driven: a code with a row in error_catalog gains
        # `fix` (what to do about it) and `docs` (its slug). The four keys above
        # are untouched, so every client keeps parsing exactly what it did.
        error.update(envelope_extras(self.code))
        if self.details:
            # Extra diagnostic context (planner numbers, suggestions, stderr tail).
            # Additive only -- the four keys above stay exactly where clients expect them.
            error["studioforge"] = self.details
        return {"error": error}


class BadRequestError(StudioForgeError):
    status_code = 400
    error_type = "invalid_request_error"


class AuthError(StudioForgeError):
    status_code = 401
    error_type = "invalid_request_error"
    code = "invalid_api_key"


class ModelNotFoundError(StudioForgeError):
    status_code = 404
    error_type = "invalid_request_error"
    code = "model_not_found"

    def __init__(self, model: str, *, known: list[str] | None = None) -> None:
        msg = f"The model '{model}' does not exist."
        if known:
            preview = ", ".join(sorted(known)[:8])
            msg += f" Known models include: {preview}."
        super().__init__(msg, param="model")


class ModelLoadError(StudioForgeError):
    """llama-server failed to start or never became healthy."""

    status_code = 502
    error_type = "server_error"
    code = "model_load_failed"
    #: The supervisor's :class:`~studioforge.core.load_failure.LoadFailure`, when a child
    #: was there to fail (D99). Not serialised; its words are already in the message.
    failure: Any = None


class UnsupportedArchitectureError(StudioForgeError):
    """The llama.cpp build that would serve this model cannot load its architecture (D66).

    Known *before* anything is planned, held, leased, evicted or spawned: the
    build's own ``llama`` library carries every architecture name it can load,
    and a name that is not in it is a certain ``unknown model architecture`` at
    startup -- as is a launch that already died of exactly that.

    **400, like** ``context_exceeded`` **-- change the request, never retry it
    unchanged.** Not a 503 or a 507: both mean "wait", and nothing about this
    changes by waiting; it changes when a build that includes the architecture
    is installed. Not a 502 ``model_load_failed``, which is what it used to be
    and which read like a fault to report rather than a fact to act on. No
    OpenAI SDK retries a 400. ``param`` is ``model``; ``error.studioforge``
    carries ``architecture``, ``engine_tag``, ``source`` (``binary`` -- the
    build's library does not name it -- or ``runtime`` -- a launch on it already
    failed), ``first_failed_at`` (runtime only), ``remedy`` and ``model_id``.
    """

    status_code = 400
    error_type = "invalid_request_error"
    code = "unsupported_architecture"


class ModelUnloadError(StudioForgeError):
    """An unload could not be verified: the child process is still alive.

    Deliberately an error rather than a silent success. An unload API that
    reports success while the process stays resident (and keeps its CUDA
    context, i.e. all of its VRAM) is the single most expensive lie this
    system can tell: every later load is planned against VRAM that is not
    actually free, so it either fails to fit or OOMs at launch, and nothing in
    the logs points at the unload that never happened.
    """

    status_code = 500
    error_type = "server_error"
    code = "unload_failed"


class InsufficientVramError(StudioForgeError):
    """The model cannot fit in VRAM. GPU-only: there is no CPU fallback."""

    status_code = 507  # Insufficient Storage -- closest standard code for "no room"
    error_type = "server_error"
    code = "insufficient_vram"


class InsufficientMemoryError(StudioForgeError):
    """The cards have room and the system has not: a load would use up its commit charge (D111)."""

    status_code = 507
    error_type = "server_error"
    code = "insufficient_memory"


class ModelBusyError(StudioForgeError):
    status_code = 503
    error_type = "server_error"
    code = "model_busy"


class NoLoadedModelError(StudioForgeError):
    """The ``loaded`` model alias (D58) has nothing of the requested kind to pick.

    A 404, not a 503. The only way :func:`~studioforge.api.openai_routes.
    _largest_ready_instance` comes up empty is that no resident, ready
    instance's record matches the route's ``want`` -- and that is not
    transient. Nothing about it changes on its own; it changes only when an
    operator loads a model of that kind, which may be minutes or may be
    never. A 503 would make the error handler attach a ``Retry-After``
    (the ``StudioForgeError`` handler gives every 503 one, defaulting to 5s
    absent a more specific ``retry_after_s``), and re-sending the request after
    that wait would fail exactly the same way -- "come back later" is bad
    advice when nothing is going to change on its own. 404 with
    ``invalid_request_error`` says instead what is true: the request, as
    given, names something that does not currently exist.
    """

    status_code = 404
    error_type = "invalid_request_error"
    code = "no_loaded_model"

    def __init__(self, kind: str) -> None:
        msg = (
            "'loaded' means 'the largest model already resident that can serve "
            f"this request', but no {kind} model is currently loaded and ready. "
            "Load one, or name a model explicitly."
        )
        super().__init__(msg, param="model")


class LeaseConflictError(StudioForgeError):
    """The devices are held by an existing GPU lease, or by a pinned resident (D43)."""

    status_code = 409
    error_type = "invalid_request_error"
    code = "lease_conflict"


class LeaseNotFoundError(StudioForgeError):
    status_code = 404
    error_type = "invalid_request_error"
    code = "lease_not_found"


class TenantNotFoundError(StudioForgeError):
    """No tenant of that name in the registry (D77)."""

    status_code = 404
    error_type = "invalid_request_error"
    code = "tenant_not_found"


class TenantUnreachableError(StudioForgeError):
    """A relayed request to a tenant (its ``warm_url``) did not get a 2xx (D77)."""

    status_code = 502
    error_type = "server_error"
    code = "tenant_unreachable"


class UpstreamError(StudioForgeError):
    """llama-server returned an error or died mid-request."""

    status_code = 502
    error_type = "server_error"
    code = "upstream_error"


class ConfigError(StudioForgeError):
    status_code = 400
    error_type = "invalid_request_error"
    code = "invalid_config"


class NotSupportedError(StudioForgeError):
    status_code = 400
    error_type = "invalid_request_error"
    code = "unsupported"
