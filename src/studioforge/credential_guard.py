"""Lockout for repeated wrong credentials, shared by the API and the watchdog.

The MCP pairing PIN is eight digits -- a keyspace of 10^8. That is a
deliberate trade (you read it off a startup banner and type it into a
connector), and it is only defensible if guessing is *slow*. It was not: the
gate answered a wrong PIN in about 13 ms flat, with no counter and no lockout,
so the whole keyspace was reachable by one machine in hours. The PIN is what
stands in front of ``restart_server``, ``nuke_all_models``, ``rollback_update``,
``reclaim_orphan_engines`` and ``set_config`` on an install with no
``server.api_key`` -- which is the shipped default.

The policy, deliberately shaped so that an operator fat-fingering the PIN is
barely inconvenienced while a script is stopped dead:

* Failures are counted per client address, and forgotten after
  :data:`WINDOW_S` of quiet.
* The first :data:`FREE_ATTEMPTS` wrong answers are free.
* Every failure after that locks the client out for a doubling backoff --
  1s, 2s, 4s ... capped at :data:`MAX_LOCKOUT_S`. A locked-out client is
  refused *before* the comparison runs, so a correct guess arriving during a
  lockout wins nothing.
* Any success clears the client's record.
* A valid scoped API key (256 random bits, so nothing to guess) is let through a
  lockout without clearing it: one program with a stale key must not shut out the
  others on its machine (D101, ``authkeys.passes_lockout``).

At the cap that is 300 s per attempt, i.e. under 300 guesses a day from one
address -- roughly a million years for a 10^8 keyspace, against hours before.

This is a leaf module: stdlib only, no imports from the rest of the package.
The watchdog runs as a separate process whose whole point is to work when the
main server does not, and it keeps its import surface minimal; it gets its own
independent instance of this guard, which is correct -- the two surfaces are
separate doors and neither should be able to lock the other.

Not a substitute for a real credential. It is a rate limiter keyed on a
client-supplied address, so a caller with many source addresses degrades it.
Setting ``server.api_key`` is still the answer for anything reachable off the
box; this makes the default install defensible rather than perfect.
"""

from __future__ import annotations

import hashlib
import ipaddress
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any

#: Wrong answers allowed before the backoff starts. Three is enough for a
#: mistyped PIN and a retry; the fourth is already a pattern.
FREE_ATTEMPTS = 3

#: A client's failure record is dropped after this long with no failures, so
#: an operator who got it wrong last Tuesday starts clean.
WINDOW_S = 900.0

#: First lockout, doubled on each subsequent failure.
BASE_LOCKOUT_S = 1.0

#: Cap. Long enough to make brute force pointless, short enough that an
#: operator locked out by a stale script is not stuck for the afternoon.
MAX_LOCKOUT_S = 300.0

#: Unique local addresses (RFC 4193).
_PRIVATE_V6 = ipaddress.IPv6Network("fc00::/7")

#: Ceiling on how many client records are tracked at once. Reached only under
#: a spray from many addresses -- exactly when unbounded growth would be a
#: memory-exhaustion bug -- and the oldest records are evicted first.
MAX_TRACKED = 4096


@dataclass
class _Record:
    failures: int = 0
    locked_until: float = 0.0
    last_seen: float = field(default_factory=time.monotonic)
    #: Fingerprints of the values :meth:`CredentialGuard.record_guess` has counted.
    guesses: set[bytes] = field(default_factory=set)


class CredentialGuard:
    """Per-client failure counter with a doubling lockout.

    Thread-safe: the API runs the auth check on the event loop but Starlette's
    ``BaseHTTPMiddleware`` and the GUI's own callers can reach it from worker
    threads, and the watchdog's ASGI wrapper is bare.
    """

    def __init__(
        self,
        *,
        free_attempts: int = FREE_ATTEMPTS,
        window_s: float = WINDOW_S,
        base_lockout_s: float = BASE_LOCKOUT_S,
        max_lockout_s: float = MAX_LOCKOUT_S,
        max_tracked: int = MAX_TRACKED,
    ) -> None:
        self.free_attempts = free_attempts
        self.window_s = window_s
        self.base_lockout_s = base_lockout_s
        self.max_lockout_s = max_lockout_s
        self.max_tracked = max_tracked
        self._records: dict[str, _Record] = {}
        self._lock = threading.Lock()

    # -- queries ---------------------------------------------------------

    def retry_after(self, client: str | None) -> float:
        """Seconds this client must wait, or 0.0 if it may try now.

        ``None`` means "no identifiable peer" -- an in-process call, which
        never crossed a network -- and is never throttled.
        """
        if not client:
            return 0.0
        now = time.monotonic()
        with self._lock:
            record = self._records.get(client)
            if record is None:
                return 0.0
            if now - record.last_seen >= self.window_s:
                del self._records[client]
                return 0.0
            remaining = record.locked_until - now
        # Round up: reporting "0 seconds" while still refusing would send a
        # well-behaved client straight back into the wall.
        return max(0.0, remaining)

    # -- updates ---------------------------------------------------------

    def record_failure(self, client: str | None) -> float:
        """Count a wrong credential. Returns the new lockout in seconds."""
        if not client:
            return 0.0
        now = time.monotonic()
        with self._lock:
            record = self._records.get(client)
            if record is None or now - record.last_seen >= self.window_s:
                record = _Record()
                self._records[client] = record
            record.failures += 1
            record.last_seen = now
            over = record.failures - self.free_attempts
            if over <= 0:
                lockout = 0.0
            else:
                # 1, 2, 4, 8 ... capped. `min` on the exponent as well as the
                # result: 2 ** (a few thousand) is a real number in Python and
                # computing it would be the denial of service.
                lockout = min(
                    self.max_lockout_s,
                    self.base_lockout_s * (2 ** min(over - 1, 32)),
                )
            record.locked_until = now + lockout
            self._evict_locked()
        return lockout

    def record_guess(self, client: str | None, value: str) -> float:
        """Count a wrong credential on a route that did not ask for one.

        ``/health``, a log listing or the panel's pages answer without a credential and
        say a little more with one, so a difference in the answer is a way to guess
        (D101). The same wrong value again tells nobody anything new and is not
        counted: a poller or a browser holding one stale credential sends it forever, and
        must not lock out its address. Returns the lockout in seconds.
        """
        if not client:
            return 0.0
        mark = hashlib.sha256(value.encode("utf-8", "surrogateescape")).digest()
        with self._lock:
            record = self._records.get(client)
            fresh = record is not None and time.monotonic() - record.last_seen < self.window_s
            if record is not None and fresh and mark in record.guesses:
                return 0.0
        lockout = self.record_failure(client)
        with self._lock:
            record = self._records.get(client)
            if record is not None and len(record.guesses) < 256:
                record.guesses.add(mark)
        return lockout

    def guessed_before(self, client: str | None, value: str) -> bool:
        """Whether :meth:`record_guess` has this value of this client on record."""
        mark = hashlib.sha256(value.encode("utf-8", "surrogateescape")).digest()
        with self._lock:
            record = self._records.get(client or "")
            return record is not None and mark in record.guesses

    def record_success(self, client: str | None) -> None:
        """Forget a client's failures. Called on any accepted credential."""
        if not client:
            return
        with self._lock:
            self._records.pop(client, None)

    def locked(self) -> list[dict[str, Any]]:
        """The addresses that are locked out right now, longest wait first."""
        now = time.monotonic()
        with self._lock:
            rows = [
                {
                    "address": client,
                    "failures": record.failures,
                    "retry_after_s": math.ceil(record.locked_until - now),
                }
                for client, record in self._records.items()
                if record.locked_until > now and now - record.last_seen < self.window_s
            ]
        return sorted(rows, key=lambda row: -int(str(row["retry_after_s"])))

    def forget(self, client: str) -> bool:
        """Drop one address's record on an operator's say-so; whether there was one."""
        with self._lock:
            return self._records.pop(client, None) is not None

    def reset(self) -> None:
        with self._lock:
            self._records.clear()

    # -- internals -------------------------------------------------------

    def _evict_locked(self) -> None:
        """Drop the least recently seen records once over the cap.

        Called with ``self._lock`` held.
        """
        if len(self._records) <= self.max_tracked:
            return
        ordered = sorted(self._records.items(), key=lambda item: item[1].last_seen)
        for key, _ in ordered[: len(self._records) - self.max_tracked]:
            del self._records[key]


def client_key(host: str | None) -> str | None:
    """Normalise a peer address into a bucket key.

    A routed IPv6 address counts by its /64: that is what one subscriber is handed, so
    per-address counting would give a single machine 2**64 fresh sets of free guesses
    (D101). Link-local addresses share one /64 across the whole LAN, and private ones
    (``fc00::/7``, which a tailnet hands out) one across every machine of the owner's:
    both stay separate, or one stale key would lock out all of them.
    """
    text = (host or "").strip().lower()
    if ":" in text:
        try:
            address = ipaddress.IPv6Address(text.split("%", 1)[0])
        except ValueError:
            return text
        if address.ipv4_mapped is not None:
            return str(address.ipv4_mapped)
        if not (address.is_loopback or address.is_link_local or address in _PRIVATE_V6):
            return str(ipaddress.IPv6Network((address, 64), strict=False))
    return text or None
