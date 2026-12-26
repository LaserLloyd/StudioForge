"""Per-key usage metering: requests, tokens and errors by API key, model and day (D102).

Three parts, and the rule that shapes all of them: **metering can never slow down
or fail an inference request.**

* :class:`UsageMiddleware` wraps the inference routes. It reads who asked (the
  principal the auth middleware stored) and how the exchange ended, and never
  touches a byte of the response.
* The forwarding code reports what the engine said through :func:`begin_upstream`.
  A streamed answer is only *kept by reference* while it passes (a bounded tail);
  it is parsed once, after the last byte, for the usage the engine put at the end.
* :class:`UsageRecorder` adds each request to an in-memory total under a lock and
  writes the totals to ``usage_daily`` in one transaction every few seconds, off
  the request path. A database that cannot be written delays the numbers; it does
  not reach a request.

Tokens are never estimated. When the engine reports none (the client hung up, an
embedding shape with no ``usage``), the request is counted and marked unknown.

Nothing here ever holds prompt or response text beyond the in-flight tail, and no
key secret: a key is its audit actor (``key:<id>``) and its name.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from starlette.requests import ClientDisconnect

from studioforge.errors import BadRequestError
from studioforge.logging import get_logger

__all__ = [
    "METERED_PATHS",
    "UsageMiddleware",
    "UsageRecorder",
    "begin_upstream",
    "note_failure",
    "note_model",
    "query_usage",
]

log = get_logger(__name__)

#: The POST routes that are metered: the inference surfaces of the OpenAI,
#: Anthropic, Responses, LM Studio and llama-server native APIs. Tokenize,
#: detokenize, apply-template and token counting generate nothing and are left out.
METERED_PATHS = frozenset(
    {
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/embeddings",
        "/v1/rerank",
        "/v1/messages",
        "/v1/responses",
        "/api/v0/chat/completions",
        "/api/v0/completions",
        "/api/v0/embeddings",
        "/completion",
        "/infill",
        "/embedding",
        "/reranking",
        "/rerank",
    }
)

#: Seconds between batched writes.
FLUSH_INTERVAL_S = 5.0
#: Ceiling on the (day, key, model) totals held while the database cannot be
#: written; past it new combinations are dropped (and counted), never queued.
MAX_PENDING = 10_000
#: Distinct keys that get their own ``/metrics`` label; the rest share "other".
MAX_METRIC_KEYS = 100
#: Bytes of a stream's tail kept for reading the engine's closing usage frame.
#: Generous because llama-server's native final frame repeats the whole prompt.
TAIL_BYTES = 1 << 20
#: ``data:`` lines examined from the end of a stream.
_TAIL_FRAMES = 8
#: Substrings without which a JSON reply cannot carry any usage.
_USAGE_MARKERS = (b'"usage"', b'"tokens_evaluated"', b'"timings"')

Tokens = tuple[int | None, int | None]


def _count(value: Any) -> int | None:
    """A token count as the engine reported it, else ``None`` (never a guess)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _tokens_of(data: Any, *, final: bool) -> Tokens | None:
    """``(prompt, completion)`` from one reply object or stream frame, or ``None``.

    ``final`` says the object closes the answer. Only a closing object's
    ``timings`` or native counters are read: a client may ask for timings on
    every token, and a half-finished count is not the request's usage.
    """
    if not isinstance(data, dict):
        return None
    usage = data.get("usage")
    if isinstance(usage, dict):
        prompt = _count(usage.get("prompt_tokens"))
        completion = _count(usage.get("completion_tokens"))
        # Embeddings and rerank report prompt == total and no completion field.
        if completion is None and prompt is not None and usage.get("total_tokens") == prompt:
            completion = 0
        return prompt, completion
    if not final:
        return None
    if "tokens_evaluated" in data or "tokens_predicted" in data:
        return _count(data.get("tokens_evaluated")), _count(data.get("tokens_predicted"))
    timings = data.get("timings")
    if isinstance(timings, dict):
        # prompt_n leaves out what came from the cache, so without cache_n the
        # prompt total is not known.
        cached, fresh = _count(timings.get("cache_n")), _count(timings.get("prompt_n"))
        prompt = cached + fresh if cached is not None and fresh is not None else None
        return prompt, _count(timings.get("predicted_n"))
    return None


def _is_final_frame(data: Any) -> bool:
    if not isinstance(data, dict):
        return False
    if data.get("stop") is True:
        return True
    choices = data.get("choices")
    return isinstance(choices, list) and any(
        isinstance(c, dict) and c.get("finish_reason") for c in choices
    )


class UpstreamCall:
    """One exchange with the engine, as far as its usage goes."""

    __slots__ = ("_chunks", "_size", "_tokens")

    def __init__(self) -> None:
        self._chunks: deque[bytes] = deque()
        self._size = 0
        self._tokens: Tokens | None = None

    def chunk(self, data: bytes) -> None:
        """Keep a streamed chunk by reference; O(1), nothing is parsed here."""
        self._chunks.append(data)
        self._size += len(data)
        while len(self._chunks) > 1 and self._size - len(self._chunks[0]) >= TAIL_BYTES:
            self._size -= len(self._chunks.popleft())

    def reply(self, data: Any) -> None:
        """A non-streamed reply that is already parsed."""
        self._tokens = _tokens_of(data, final=True)

    def reply_bytes(self, content: bytes) -> None:
        """A non-streamed reply that is passed through unparsed (the native routes)."""
        if any(marker in content for marker in _USAGE_MARKERS):
            with contextlib.suppress(ValueError, RecursionError):
                self.reply(json.loads(content))

    def tokens(self) -> Tokens:
        """What the engine reported; ``(None, None)`` when it reported nothing."""
        if self._tokens is None and self._chunks:
            self._tokens = self._from_tail()
            self._chunks.clear()
        return self._tokens or (None, None)

    def _from_tail(self) -> Tokens | None:
        seen = 0
        for line in reversed(b"".join(self._chunks).split(b"\n")):
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                continue
            seen += 1
            if seen > _TAIL_FRAMES:
                break
            try:
                frame = json.loads(payload)
            except (ValueError, RecursionError):
                continue
            found = _tokens_of(frame, final=_is_final_frame(frame))
            if found is not None:
                return found
        return None


class RequestUsage:
    """What the forwarding code learned about the request being handled."""

    __slots__ = ("calls", "failed", "model")

    def __init__(self) -> None:
        self.model = ""
        self.failed = False
        self.calls: list[UpstreamCall] = []


_current: contextvars.ContextVar[RequestUsage | None] = contextvars.ContextVar(
    "sf_usage", default=None
)


def note_model(model_id: str | None) -> None:
    """The model this request resolved to. A no-op outside a metered request."""
    slot = _current.get()
    if slot is not None and model_id:
        slot.model = str(model_id)


def note_failure() -> None:
    """The request failed in band (an error frame inside a 200 stream)."""
    slot = _current.get()
    if slot is not None:
        slot.failed = True


def begin_upstream(model_id: str | None = None) -> UpstreamCall | None:
    """Call just before asking the engine; ``None`` when this request is not metered."""
    slot = _current.get()
    if slot is None:
        return None
    if model_id and not slot.model:
        slot.model = str(model_id)
    call = UpstreamCall()
    slot.calls.append(call)
    return call


class UsageRecorder:
    """In-memory totals, written to ``usage_daily`` in batches."""

    def __init__(self, db: Any, config: Any, *, clock: Callable[[], float] = time.time) -> None:
        self._db = db
        self._config = config
        self._clock = clock
        self._lock = threading.Lock()
        self._flush_lock = threading.Lock()
        #: (day, key_id, model_id) -> [requests, errors, prompt, completion, unknown]
        self._pending: dict[tuple[str, str, str], list[int]] = {}
        self._names: dict[str, str] = {}
        #: key_id -> the same five counters since start, for /metrics.
        self._totals: dict[str, list[int]] = {}
        self._task: asyncio.Task[None] | None = None
        self._pruned_for: tuple[str, int] | None = None
        self.dropped = 0

    @property
    def enabled(self) -> bool:
        return bool(self._config.usage.enabled)

    # -- the request path --------------------------------------------------

    def add(
        self,
        key_id: str,
        key_name: str,
        model_id: str,
        *,
        prompt: int,
        completion: int,
        error: bool,
        unknown: bool,
    ) -> None:
        """Count one request. Memory only: never blocks on the database."""
        day = time.strftime("%Y-%m-%d", time.gmtime(self._clock()))
        delta = (1, int(error), prompt, completion, int(unknown))
        with self._lock:
            self._names[key_id] = key_name
            row = self._pending.get((day, key_id, model_id))
            if row is not None:
                _accumulate(row, delta)
            elif len(self._pending) < MAX_PENDING:
                self._pending[(day, key_id, model_id)] = list(delta)
            else:
                self.dropped += 1
            label = key_id
            if label not in self._totals and len(self._totals) >= MAX_METRIC_KEYS:
                label = "other"
            _accumulate(self._totals.setdefault(label, [0] * 5), delta)

    def finish(
        self, principal: Any, slot: RequestUsage, *, status: int, crashed: bool = False
    ) -> None:
        """Turn one finished request into counters.

        A request the auth middleware refused has no principal and is not usage.
        """
        if principal is None:
            return
        # 499: the client left before its answer was ready, which is nobody's error.
        error = crashed or slot.failed or (status >= 400 and status != 499)
        prompt = completion = 0
        # An answer that reports success without the engine ever being asked (a
        # client that left during a model load) has no numbers to report.
        unknown = not slot.calls and not error
        for call in slot.calls:
            used_prompt, used_completion = call.tokens()
            prompt += used_prompt or 0
            completion += used_completion or 0
            unknown = unknown or used_prompt is None or used_completion is None
        self.add(
            principal.actor,
            principal.name,
            slot.model,
            prompt=prompt,
            completion=completion,
            error=error,
            unknown=unknown,
        )

    # -- the writer --------------------------------------------------------

    def flush(self) -> int:
        """Write what is pending in one transaction; returns the rows written.

        Never raises: on a failure the totals are put back for the next try.
        """
        with self._flush_lock:
            with self._lock:
                pending, self._pending = self._pending, {}
                names = dict(self._names)
            try:
                self._write(pending, names)
            except Exception as exc:  # noqa: BLE001 - usage numbers never break the server
                log.warning("usage flush failed; will retry", error=str(exc), rows=len(pending))
                with self._lock:
                    for key, row in pending.items():
                        current = self._pending.get(key)
                        if current is None:
                            self._pending[key] = row
                        else:
                            _accumulate(current, row)
                return 0
            return len(pending)

    def _write(self, pending: dict[tuple[str, str, str], list[int]], names: dict[str, str]) -> None:
        retention = int(self._config.usage.retention_days)
        today = time.strftime("%Y-%m-%d", time.gmtime(self._clock()))
        prune = self._pruned_for != (today, retention)
        if not pending and not prune:
            return
        cutoff = time.strftime("%Y-%m-%d", time.gmtime(self._clock() - (retention - 1) * 86400))
        with self._db.transaction() as conn:
            conn.executemany(
                "INSERT INTO usage_daily (day, key_id, model_id, key_name, requests, errors, "
                "prompt_tokens, completion_tokens, unknown_usage) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (day, key_id, model_id) DO UPDATE SET "
                "key_name = excluded.key_name, "
                "requests = requests + excluded.requests, "
                "errors = errors + excluded.errors, "
                "prompt_tokens = prompt_tokens + excluded.prompt_tokens, "
                "completion_tokens = completion_tokens + excluded.completion_tokens, "
                "unknown_usage = unknown_usage + excluded.unknown_usage",
                [
                    (day, key_id, model, names.get(key_id, ""), *row)
                    for (day, key_id, model), row in pending.items()
                ],
            )
            if prune:
                conn.execute("DELETE FROM usage_daily WHERE day < ?", (cutoff,))
        self._pruned_for = (today, retention)

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(FLUSH_INTERVAL_S)
            await asyncio.to_thread(self.flush)

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run(), name="studioforge-usage")

    async def stop(self) -> None:
        """Stop the writer and write what is left."""
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        await asyncio.to_thread(self.flush)

    # -- /metrics ----------------------------------------------------------

    def metric_lines(self) -> list[str]:
        """Per-key counters since start, in Prometheus text."""
        with self._lock:
            totals = {key: list(row) for key, row in self._totals.items()}
            names = dict(self._names)
        lines: list[str] = []
        for index, name, help_text in (
            (0, "requests", "Inference requests by API key."),
            (1, "errors", "Inference requests that failed, by API key."),
            (2, "prompt_tokens", "Prompt tokens the engine reported, by API key."),
            (3, "completion_tokens", "Completion tokens the engine reported, by API key."),
            (4, "unknown_usage", "Requests whose token counts were not reported, by API key."),
        ):
            metric = f"studioforge_key_{name}_total"
            lines += [f"# HELP {metric} {help_text}", f"# TYPE {metric} counter"]
            for key, row in sorted(totals.items()):
                labels = f'key="{_escape(key)}",name="{_escape(names.get(key, ""))}"'
                lines.append(f"{metric}{{{labels}}} {row[index]}")
        return lines


def _accumulate(row: list[int], delta: Any) -> None:
    for index, value in enumerate(delta):
        row[index] += value


_ESCAPES = str.maketrans({"\\": "\\\\", '"': '\\"', "\n": "\\n"})


def _escape(value: str) -> str:
    return value.translate(_ESCAPES)


class UsageMiddleware:
    """Pure ASGI, so a streamed body is never buffered or rewritten."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        recorder: UsageRecorder | None = None
        if (
            scope["type"] == "http"
            and scope.get("method") == "POST"
            and scope.get("path", "").rstrip("/") in METERED_PATHS
        ):
            recorder = getattr(getattr(scope.get("app"), "state", None), "usage", None)
        if recorder is None or not recorder.enabled:
            await self.app(scope, receive, send)
            return
        slot = RequestUsage()
        # The auth middleware (inside this one) writes the principal into this dict.
        state = scope.setdefault("state", {})
        status = 0
        crashed = False

        async def observe(message: Any) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = int(message["status"])
            await send(message)

        token = _current.set(slot)
        try:
            await self.app(scope, receive, observe)
        except (ClientDisconnect, OSError):
            raise  # the client left: not the server's error
        except Exception:
            crashed = True
            raise
        finally:
            _current.reset(token)
            try:
                recorder.finish(state.get("principal"), slot, status=status, crashed=crashed)
            except Exception as exc:  # noqa: BLE001 - metering never fails a request
                log.warning("usage not recorded", error=str(exc))


_GROUP_COLUMNS = {"day": "day", "key": "key_id", "model": "model_id"}
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
MAX_ROWS = 10_000


def _day_param(value: str | None, name: str) -> str | None:
    if value is None or value == "":
        return None
    valid = bool(_DAY.fullmatch(value))
    if valid:
        try:
            time.strptime(value, "%Y-%m-%d")
        except ValueError:
            valid = False
    if not valid:
        raise BadRequestError(f"'{name}' must be a date as YYYY-MM-DD, not {value!r}", param=name)
    return value


def query_usage(
    db: Any,
    *,
    since: str | None = None,
    until: str | None = None,
    key: str | None = None,
    model: str | None = None,
    group_by: str | None = None,
    limit: int = 1000,
) -> dict[str, Any]:
    """Totals from ``usage_daily``, filtered and grouped. Days are UTC, both ends included.

    ``key`` matches a key id (with or without ``key:``) or a key name; ``model``
    is exact. ``group_by`` is a comma list of ``day``, ``key`` and ``model``
    (empty string: one total).
    """
    since = _day_param(since, "from")
    until = _day_param(until, "to")
    names = "day,key,model" if group_by is None else group_by
    groups = list(dict.fromkeys(part.strip() for part in names.split(",") if part.strip()))
    unknown = [part for part in groups if part not in _GROUP_COLUMNS]
    if unknown:
        raise BadRequestError(
            f"'group_by' accepts day, key and model (comma separated), not {unknown[0]!r}",
            param="group_by",
        )
    limit = max(1, min(int(limit), MAX_ROWS))

    where: list[str] = []
    params: list[Any] = []
    if since:
        where.append("day >= ?")
        params.append(since)
    if until:
        where.append("day <= ?")
        params.append(until)
    if key:
        where.append("(key_id = ? OR key_id = 'key:' || ? OR key_name = ?)")
        params += [key, key, key]
    if model:
        where.append("model_id = ?")
        params.append(model)
    clause = f" WHERE {' AND '.join(where)}" if where else ""

    sums = (
        "COALESCE(SUM(requests), 0) AS requests, COALESCE(SUM(errors), 0) AS errors, "
        "COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens, "
        "COALESCE(SUM(completion_tokens), 0) AS completion_tokens, "
        "COALESCE(SUM(unknown_usage), 0) AS unknown_usage_requests"
    )
    # Column names come from _GROUP_COLUMNS, never from the caller.
    columns = [_GROUP_COLUMNS[part] for part in groups]
    selected = [*columns, *(["MAX(key_name) AS key_name"] if "key" in groups else []), sums]
    sql = f"SELECT {', '.join(selected)} FROM usage_daily{clause}"  # noqa: S608
    if columns:
        order = ["day DESC"] if "day" in groups else []
        order += ["requests DESC", *columns]
        sql += f" GROUP BY {', '.join(columns)} ORDER BY {', '.join(order)} LIMIT {limit + 1}"
    rows = db.query(sql, params) if columns else []
    totals = db.query(f"SELECT {sums} FROM usage_daily{clause}", params)[0]  # noqa: S608

    truncated = len(rows) > limit
    out: list[dict[str, Any]] = []
    for row in rows[:limit]:
        if "model_id" in row:
            row["model"] = row.pop("model_id")
        row["total_tokens"] = row["prompt_tokens"] + row["completion_tokens"]
        out.append(row)
    totals["total_tokens"] = totals["prompt_tokens"] + totals["completion_tokens"]
    return {
        "from": since,
        "to": until,
        "group_by": groups,
        "rows": out,
        "totals": totals,
        "truncated": truncated,
    }
