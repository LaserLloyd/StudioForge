"""API-key primitives shared by the gateway, the control panel and the watchdog.

A stdlib-only leaf, on purpose: the watchdog is a separate process that must not
import the app's machinery (``tests/unit/test_watchdog.py`` enforces it), yet it
has to recognise the same scoped keys as the gateway. So everything both sides
need lives here -- the key format, the hash, the scope ordering, the loopback
test, and the *snapshot* file the gateway keeps beside ``config.yaml`` so the
watchdog can verify a key without ever opening ``registry.sqlite3``.

Key format
----------
``sf-<scope letter>-<base62>``: ``r`` read, ``i`` inference, ``a`` admin, then
43 base62 characters (256 bits). The scope letter is a *hint for humans and
secret scanners*, never trusted: the scope that counts is the one stored beside
the hash. Only the SHA-256 of the whole token is stored, so a stolen database or
snapshot yields nothing usable; the token itself is shown once, at creation.
SHA-256 (not argon2) is right for a 256-bit random secret: there is nothing to
brute-force, and the check runs on every request.

Scopes are ordered: ``read < inference < models < admin``. "inference+" means
inference or anything above it. ``models`` (D93) adds only the download queue.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from studioforge.secure_files import write_private

__all__ = [
    "LEGACY_KEY_NAME",
    "LOCAL_CLI_KEY_NAME",
    "OWNER_EVER_FILE",
    "RESERVED_KEY_NAMES",
    "SCOPES",
    "SCOPE_ADDS",
    "SCOPE_LETTER",
    "KeyRecord",
    "Principal",
    "SnapshotVerifier",
    "abilities",
    "cross_site_origin",
    "generate_token",
    "hash_token",
    "host_names_this_server",
    "is_issued_token",
    "is_loopback_host",
    "iso_time",
    "key_warnings",
    "lapse_notice",
    "looks_like_key",
    "mask_tokens",
    "origin_allowed",
    "origin_key",
    "passes_lockout",
    "renewal_days",
    "owner_marker_exists",
    "scope_at_least",
    "scopes_of",
    "snapshot_path",
    "snapshot_payload",
    "snapshot_says",
    "write_snapshot",
]

Scope = Literal["read", "inference", "models", "admin"]

#: Weakest to strongest. ``models`` (D93) is ``inference`` plus the download
#: queue -- start, pause, resume, cancel, leftovers -- and nothing else ``admin``
#: may do; each scope's routes are a superset of the one before it, which is
#: what makes a plain ordering enough.
SCOPES: tuple[str, ...] = ("read", "inference", "models", "admin")
SCOPE_LETTER: dict[str, str] = {"read": "r", "inference": "i", "models": "m", "admin": "a"}
_LETTER_SCOPE = {v: k for k, v in SCOPE_LETTER.items()}

_BASE62 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_TOKEN_LENGTH = 43  # 62**43 > 2**256
KEY_PREFIX = "sf-"

#: File beside ``config.yaml`` that the watchdog reads (see module docstring).
SNAPSHOT_NAME = "keys.snapshot.json"

#: Written into the data directory by the account store when an account is created
#: (or is about to be deleted): "an owner existed here". Defined in this leaf so the
#: watchdog, which never opens the database, can read the same marker.
OWNER_EVER_FILE = ".had-owner"


def scope_at_least(have: str | None, need: str) -> bool:
    """Whether scope ``have`` satisfies ``need`` (admin >= models >= inference >= read)."""
    if have not in SCOPES or need not in SCOPES:
        return False
    return SCOPES.index(have) >= SCOPES.index(need)


def generate_token(scope: str) -> str:
    """A fresh ``sf-<letter>-<base62>`` token for ``scope``. Shown once, never stored."""
    if scope not in SCOPE_LETTER:
        raise ValueError(f"unknown scope {scope!r}; expected one of {', '.join(SCOPES)}")
    number = int.from_bytes(secrets.token_bytes(32), "big")
    digits: list[str] = []
    while number:
        number, rem = divmod(number, 62)
        digits.append(_BASE62[rem])
    body = "".join(reversed(digits)).rjust(_TOKEN_LENGTH, "0")
    return f"{KEY_PREFIX}{SCOPE_LETTER[scope]}-{body}"


def hash_token(token: str) -> str:
    """SHA-256 hex of the whole token."""
    return hashlib.sha256(token.encode("utf-8", "surrogateescape")).hexdigest()


#: An issued key inside other text, whole or cut short, with its random part long enough
#: to be worth hiding.
_TOKEN_IN_TEXT = re.compile(r"\bsf-([rima])-[0-9A-Za-z]{12,}", re.IGNORECASE)


def mask_tokens(text: str) -> str:
    """``text`` with every issued key in it reduced to ``sf-i-***`` (D101).

    People paste a key where its id belongs, and a path, a target or an error message
    then carries it into a log.
    """
    return _TOKEN_IN_TEXT.sub(lambda m: f"sf-{m.group(1).lower()}-***", text)


def looks_like_key(value: str | None) -> bool:
    """Cheap shape test (``sf-r|i|m|a-...``) used to skip a lookup for obviously other tokens."""
    return (
        bool(value)
        and str(value).startswith(KEY_PREFIX)
        and str(value)[3:5] in {f"{letter}-" for letter in SCOPE_LETTER.values()}
    )


#: What a scope adds to the one before it, in the words shown to people: the panel,
#: ``GET /api/whoami`` and ``sfctl keys test`` all say the same.
SCOPE_ADDS: dict[str, tuple[str, ...]] = {
    "read": ("see the server's status, models, settings (without secrets) and logs",),
    "inference": (
        "chat with models and use embeddings",
        "load, test and unload models",
        "reserve GPUs for itself and release them",
    ),
    "models": ("download models and cancel downloads",),
    "admin": (
        "change settings and install updates and engines",
        "delete models",
        "create, change and revoke keys and accounts, and read the audit log",
    ),
}


def scopes_of(scope: str) -> list[str]:
    """Every scope ``scope`` includes, weakest first; ``[]`` for an unknown one."""
    return list(SCOPES[: SCOPES.index(scope) + 1]) if scope in SCOPES else []


def abilities(scope: str) -> dict[str, bool]:
    """What ``scope`` may do, as switches a program can test.

    ``read_state``, ``take_leases`` and ``change_policy`` are the broker contract's names
    (``docs/contracts/broker/schemas/whoami.schema.json``) for the same three things.
    """
    use = scope_at_least(scope, "inference")
    admin = scope_at_least(scope, "admin")
    return {
        "read_state": scope_at_least(scope, "read"),
        "run_models": use,
        "load_models": use,
        "take_leases": use,
        "download_models": scope_at_least(scope, "models"),
        "delete_models": admin,
        "change_settings": admin,
        "manage_keys": admin,
        "change_policy": admin,
    }


def is_issued_token(value: str | None) -> bool:
    """Whether ``value`` has the exact shape :func:`generate_token` gives: 43 random
    base62 characters. Such a key cannot be guessed, which is what lets a valid one past
    a lockout (D101); a hand-written ``server.api_key`` that merely starts alike has not
    this shape or is caught by its reserved name (:func:`passes_lockout`)."""
    text = str(value or "")
    return (
        looks_like_key(text)
        and len(text) == len(KEY_PREFIX) + 2 + _TOKEN_LENGTH
        and all(ch in _BASE62 for ch in text[len(KEY_PREFIX) + 2 :])
    )


def scope_hint(token: str) -> str | None:
    """The scope a token's letter claims -- a hint only, the stored scope decides."""
    return _LETTER_SCOPE.get(token[3:4]) if looks_like_key(token) else None


def is_loopback_host(host: str | None) -> bool:
    """Whether a *bind address* only accepts connections from this machine.

    ``0.0.0.0``, ``::`` and the empty string are wildcards (every interface) and
    are not loopback; a hostname other than ``localhost`` is treated as remote
    because it may resolve to anything.
    """
    text = (host or "").strip().strip("[]").lower()
    if text in {"localhost", "ip6-localhost", "ip6-loopback"}:
        return True
    try:
        return ipaddress.ip_address(text).is_loopback
    except ValueError:
        return False


def origin_allowed(origin: str | None, allowed: list[str] | tuple[str, ...] = ()) -> bool:
    """Whether a browser ``Origin`` may reach the management (MCP) endpoints.

    No ``Origin`` header means a non-browser client (agents, curl, SDKs): allowed.
    A present one must be a loopback page (``http(s)://127.0.0.1|localhost|[::1]``,
    any port) or exactly one of ``allowed`` (``server.cors_origins``). A wildcard
    ``*`` in ``allowed`` is deliberately **not** honoured here: it means "any page
    may *read* the API", and must not also mean "any page may drive the management
    tools". ``Origin: null`` (sandboxed frames) is refused.

    The point is DNS rebinding and drive-by cross-site pages: both arrive with an
    ``Origin`` naming the attacker's site, which a same-``Host`` comparison would
    wave through (the rebound name *is* the Host), so only an allowlist works.
    """
    if origin is None or not origin.strip():
        return True
    from urllib.parse import urlsplit

    text = origin.strip()
    if text.lower() == "null":
        return False
    wanted = text.rstrip("/").lower()
    if any(wanted == a.strip().rstrip("/").lower() for a in allowed if a.strip() != "*"):
        return True
    try:
        parts = urlsplit(text)
        host = parts.hostname or ""
    except ValueError:
        return False
    return parts.scheme in {"http", "https"} and is_loopback_host(host)


# ---------------------------------------------------------------------------
# "Is this request addressed to this server?" (DNS rebinding), for every surface
# ---------------------------------------------------------------------------

_DEFAULT_PORTS = {"http": 80, "https": 443, "ws": 80, "wss": 443}


def origin_key(value: str | None, scheme: str = "http") -> tuple[str, int] | None:
    """``(hostname, port)`` for an origin or a ``Host`` header, defaults filled in.

    Both are parsed with ``urlsplit`` so IPv6 brackets, case and an implicit
    port are handled one way. ``None`` means unparseable, which callers treat
    as foreign.
    """
    from urllib.parse import urlsplit

    text = (value or "").strip()
    if not text:
        return None
    try:
        parts = urlsplit(text if "//" in text else "//" + text)
        hostname = (parts.hostname or "").lower()
        port = parts.port
    except ValueError:
        return None
    if not hostname:
        return None
    if port is None:
        port = _DEFAULT_PORTS.get((parts.scheme or scheme or "http").lower(), 80)
    return hostname, port


def _explicit_port(entry: str) -> int | None:
    """The port an ``allowed_hosts`` entry spells out, or ``None`` for "any port".

    Read with ``urlsplit`` rather than by looking for a colon: ``http://box.lan``
    has one (the scheme's) and no port, and treating it as port 80 made the entry
    match nothing on a server listening anywhere else.
    """
    from urllib.parse import urlsplit

    text = entry.strip()
    try:
        return urlsplit(text if "//" in text else "//" + text).port
    except ValueError:
        return None


def host_names_this_server(
    raw_host: str | None,
    *,
    allowed_hosts: list[str] | tuple[str, ...] = (),
    cors_origins: list[str] | tuple[str, ...] = (),
) -> bool:
    """Whether a ``Host`` header names this server, not an attacker's domain.

    DNS rebinding: a page on ``evil.test`` whose name is re-pointed at 127.0.0.1
    reaches this server from a loopback peer, and only the ``Host`` it must send
    gives it away. Accepted: no ``Host`` at all (HTTP/1.0, an in-process call), a
    loopback literal or ``localhost`` (any port), the host of an explicit
    ``server.cors_origins`` entry, or an ``allowed_hosts`` entry (``host``,
    ``host:port`` or a URL; without a port it matches any port).
    """
    if not raw_host or not raw_host.strip():
        return True
    key = origin_key(raw_host, "http")
    if key is None:
        return False
    hostname, port = key
    if is_loopback_host(hostname):
        return True
    for entry in list(allowed_hosts or []):
        entry_key = origin_key(str(entry), "http")
        if entry_key is None or entry_key[0] != hostname:
            continue
        wanted = _explicit_port(str(entry))
        if wanted is None or wanted == port:
            return True
    for origin in list(cors_origins or []):
        text = str(origin).strip()
        if not text or text == "*":
            continue
        cors_key = origin_key(text, "http")
        if cors_key is not None and cors_key[0] == hostname:
            return True
    return False


def cross_site_origin(origin: str | None, host: str | None, scheme: str = "http") -> bool:
    """True for a browser request whose ``Origin`` is not the origin it was sent to.

    Host *and* port are compared: a page served by another local web app is a
    loopback peer too, and it is not this server. No ``Origin`` (a non-browser
    client) or no ``Host`` passes; ``Origin: null`` is foreign.
    """
    if not origin or not host:
        return False
    if origin.strip().lower() == "null":
        return True
    origin_parts = origin_key(origin, scheme)
    host_parts = origin_key(host, scheme)
    if origin_parts is None or host_parts is None:
        return True
    return origin_parts != host_parts


def owner_marker_exists(data_dir: Path | Any) -> bool:
    """Whether an owner account was ever created in ``data_dir`` (:data:`OWNER_EVER_FILE`)."""
    try:
        return (Path(data_dir) / OWNER_EVER_FILE).is_file()
    except (OSError, TypeError, ValueError):
        return False


@dataclass(frozen=True)
class KeyRecord:
    """One API key as stored: everything except the secret."""

    id: str
    name: str
    scope: str
    key_hash: str
    prefix: str
    created_at: float
    expires_at: float | None = None
    last_used_at: float | None = None
    rate_limit_rpm: int | None = None
    revoked_at: float | None = None
    #: The secret before the last rotation, still accepted until ``prev_expires_at`` (D101).
    prev_hash: str | None = None
    prev_prefix: str | None = None
    prev_expires_at: float | None = None
    prev_last_used_at: float | None = None
    rotated_at: float | None = None
    #: The address of the last recorded use (written with ``last_used_at``).
    last_used_from: str | None = None
    #: How long the key was made for; a renewal without a length uses it (D101).
    lifetime_s: float | None = None
    #: Where its owner is told that it is about to lapse, and what was sent so far.
    notice_url: str | None = None
    notice_state: str | None = None

    @property
    def revoked(self) -> bool:
        return self.revoked_at is not None

    def previous_active(self, now: float | None = None) -> bool:
        """Whether the secret from before the last rotation still authenticates."""
        moment = now if now is not None else time.time()
        return (
            self.prev_hash is not None
            and self.prev_expires_at is not None
            and moment < self.prev_expires_at
            and self.active(moment)
        )

    def expired(self, now: float | None = None) -> bool:
        return self.expires_at is not None and (now if now is not None else time.time()) >= (
            self.expires_at
        )

    def active(self, now: float | None = None) -> bool:
        return not self.revoked and not self.expired(now)

    def public(self) -> dict[str, Any]:
        """The row as an API/CLI/panel shows it: never the hash."""
        return {
            "id": self.id,
            "name": self.name,
            "scope": self.scope,
            "prefix": self.prefix,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "last_used_at": self.last_used_at,
            "rate_limit_rpm": self.rate_limit_rpm,
            "revoked": self.revoked,
            "expired": self.expired(),
            "rotated_at": self.rotated_at,
            "last_used_from": self.last_used_from,
            "renewal_days": renewal_days(self),
            "notice_url": self.notice_url,
            # Null unless an old secret still works; the other two describe that secret.
            "previous_valid_until": self.prev_expires_at if self.previous_active() else None,
            "previous_prefix": self.prev_prefix if self.previous_active() else None,
            "previous_last_used_at": self.prev_last_used_at if self.previous_active() else None,
            "warnings": key_warnings(self),
        }


#: The length of a renewal for a key that was made without an expiry.
DEFAULT_RENEWAL_DAYS = 30.0


def renewal_days(record: KeyRecord) -> float:
    """How long a renewal lasts when nobody says: as long as the key was made for."""
    if record.lifetime_s and record.lifetime_s > 0:
        return round(record.lifetime_s / 86400, 4)
    return DEFAULT_RENEWAL_DAYS


def iso_time(when: float | None) -> str:
    """``2026-12-23T01:00Z`` for an audit line, ``never`` for no expiry."""
    return "never" if when is None else time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(when))


#: A key is reported as lapsing this long before it does.
EXPIRY_WARNING_DAYS = 14.0
#: A key not used for this long is reported as unused.
UNUSED_AFTER_DAYS = 90.0

#: Names the server gives keys it manages itself. ``legacy`` mirrors
#: ``server.api_key``; ``local-cli`` is this machine's own admin key
#: (``<data-dir>/cli.key``), re-created whenever it is missing.
LEGACY_KEY_NAME = "legacy"
LOCAL_CLI_KEY_NAME = "local-cli"
RESERVED_KEY_NAMES = frozenset({LEGACY_KEY_NAME, LOCAL_CLI_KEY_NAME})


def _in_days(seconds: float) -> str:
    """``5 hours`` / ``1 day`` / ``12 days`` for a positive span, rounded down."""
    hours = int(seconds // 3600)
    if hours < 1:
        return "less than an hour"
    if hours < 48:
        return f"{hours} hour{'' if hours == 1 else 's'}"
    return f"{hours // 24} days"


def passes_lockout(token: str | None, principal: Principal | None) -> bool:
    """Whether a credential that proved to be ``principal`` is let in while its address
    is locked out (D101).

    Only a scoped key this server generated. The lockout exists because an eight-digit
    PIN, a password or a hand-picked ``server.api_key`` can be guessed; those stay
    refused, right or wrong, until the wait ends. One program with a stale key must not
    shut out every other program of its machine, whose keys nobody is guessing. The
    caller must not clear the address's record for such a request: the guesses it
    counts are somebody else's.
    """
    return (
        principal is not None
        and principal.kind == "key"
        and principal.name != LEGACY_KEY_NAME
        and is_issued_token(token)
    )


def lapse_notice(principal: Principal, now: float | None = None) -> str | None:
    """What to tell a client whose own secret is about to stop working, else ``None``."""
    if principal.valid_until is None:
        return None
    left = principal.valid_until - (now if now is not None else time.time())
    if left <= 0 or (left > EXPIRY_WARNING_DAYS * 86400 and not principal.previous_secret):
        return None
    if principal.previous_secret:
        return f"this key has a new secret; the one you sent stops working in {_in_days(left)}"
    return f"this key expires in {_in_days(left)}"


def key_warnings(record: KeyRecord, now: float | None = None) -> list[dict[str, str]]:
    """What the owner of ``record`` should look at: ``[{kind, message}]``, worst first.

    The one rule behind the keys list, the panel, the doctor and the start-up log,
    so they cannot disagree. ``expired`` and ``expires_soon`` are about clients that
    stopped or will stop; ``previous_in_use`` is a client still on the old secret of
    a rotated key; ``unused`` and ``admin_never_expires`` are keys to revoke or
    limit. A revoked key has nothing left to warn about, and the two keys the server
    manages itself (:data:`RESERVED_KEY_NAMES`) are not the owner's to tidy.
    """
    moment = now if now is not None else time.time()
    if record.revoked or record.name in RESERVED_KEY_NAMES:
        return []
    found: list[tuple[str, str]] = []
    if record.expired(moment):
        return [
            {
                "kind": "expired",
                "message": "It has expired: clients that use it are refused. Renew or revoke it.",
            }
        ]
    if record.expires_at is not None:
        left = record.expires_at - moment
        if left <= EXPIRY_WARNING_DAYS * 86400:
            found.append(
                (
                    "expires_soon",
                    f"It expires in {_in_days(left)}. Renew it, or give its client a new key.",
                )
            )
    if (
        record.previous_active(moment)
        and record.prev_last_used_at is not None
        and record.prev_expires_at is not None
    ):
        found.append(
            (
                "previous_in_use",
                "A client still uses the old secret, which stops working in "
                f"{_in_days(record.prev_expires_at - moment)}. Give that client the new one.",
            )
        )
    last_seen = record.last_used_at if record.last_used_at is not None else record.created_at
    if moment - last_seen >= UNUSED_AFTER_DAYS * 86400:
        since = "It has never been used" if record.last_used_at is None else "It has not been used"
        found.append(
            ("unused", f"{since} in {_in_days(moment - last_seen)}. Revoke it if nothing needs it.")
        )
    if record.scope == "admin" and record.expires_at is None:
        found.append(
            (
                "admin_never_expires",
                "It is an admin key with no expiry. Set one, or use a smaller scope.",
            )
        )
    return [{"kind": kind, "message": message} for kind, message in found]


@dataclass(frozen=True)
class Principal:
    """Who a request is, once authenticated.

    ``kind``: ``key`` (a scoped key), ``legacy`` (``server.api_key``), ``owner``
    (a signed-in account), ``pin`` (the deprecated MCP pairing PIN), ``local``
    (an unauthenticated caller on this machine, or an in-process/stdio call) or
    ``anonymous`` (open install, remote caller).
    """

    kind: str
    id: str
    name: str
    scope: str
    #: When the presented secret stops working: the key's expiry, or the end of the
    #: overlap for the old secret of a rotated key. ``None``: no end.
    valid_until: float | None = None
    #: The old secret of a rotated key was presented (D101).
    previous_secret: bool = False
    #: When the key was last used before this request (written at most twice a minute).
    last_used_at: float | None = None

    @property
    def actor(self) -> str:
        """The string audit lines carry."""
        return f"{self.kind}:{self.id}" if self.id else self.kind

    def allows(self, need: str) -> bool:
        return scope_at_least(self.scope, need)


#: Trusted in-process callers: the stdio MCP server, tests, the panel calling a
#: handler directly. They never crossed a network.
LOCAL_ADMIN = Principal("local", "", "local process", "admin")


# ---------------------------------------------------------------------------
# The snapshot the watchdog reads
# ---------------------------------------------------------------------------


def snapshot_path(data_dir: Path) -> Path:
    return Path(data_dir) / SNAPSHOT_NAME


def snapshot_payload(
    records: list[KeyRecord], *, revoked_legacy: Iterable[str] = (), now: float | None = None
) -> dict[str, Any]:
    """What the watchdog's file should say: the active keys (hash, scope, expiry -- no secrets).

    Only keys that could still authenticate are in it; a revoked key simply
    disappears, so the watchdog needs no revocation logic of its own -- except
    for the legacy ``server.api_key``, which the watchdog compares against
    ``config.yaml`` rather than this file. ``revoked_legacy`` lists the hashes that
    must not be accepted there: revoked ``legacy`` mirrors, so ``keys revoke legacy``
    disables the config key on the watchdog too, and secrets a rotation replaced.
    """
    moment = time.time() if now is None else now

    def row(r: KeyRecord, key_hash: str, expires_at: float | None) -> dict[str, Any]:
        return {
            "id": r.id,
            "name": r.name,
            "scope": r.scope,
            "hash": key_hash,
            "expires_at": expires_at,
        }

    rows = [row(r, r.key_hash, r.expires_at) for r in records if r.active(moment)]
    # The old secret of a rotated key is one more row that expires on its own, so a
    # watchdog from before D101 honours the overlap without knowing about it.
    for r in records:
        if r.previous_active(moment) and r.prev_hash and r.prev_expires_at is not None:
            ends = min(r.prev_expires_at, r.expires_at or r.prev_expires_at)
            rows.append(row(r, r.prev_hash, ends))
    return {
        "version": 1,
        "written_at": moment,
        "revoked_legacy": sorted(set(revoked_legacy)),
        "keys": rows,
    }


def snapshot_says(data_dir: Path, payload: dict[str, Any]) -> bool:
    """Whether the file already holds ``payload`` (its time of writing aside)."""
    try:
        found = json.loads(snapshot_path(data_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(found, dict):
        return False
    return {**found, "written_at": 0} == {**json.loads(json.dumps(payload)), "written_at": 0}


def write_snapshot(data_dir: Path, payload: dict[str, Any]) -> bool:
    """Replace the watchdog's file; ``False`` when it could not be changed.

    The caller serialises writers (``AccountStore.sync_snapshot``). On Windows a file
    another process has open cannot be replaced; after a second of trying it is
    rewritten in place instead, which an ordinary reader does allow. A reader that
    catches it half written finds no valid JSON and accepts nobody until the next look.
    """
    target = snapshot_path(data_dir)
    text = json.dumps(payload, indent=1)
    # Per-process and thread: a writer that gave up waiting for the lock may be here too.
    tmp = target.with_name(f"{target.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    try:
        write_private(tmp, text)
        for attempt in range(6):
            try:
                tmp.replace(target)
                return True
            except PermissionError:  # Windows: the watchdog has it open for a read
                time.sleep(0.05 * (attempt + 1))
        write_private(target, text)
        return True
    except OSError:
        return False
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


class SnapshotVerifier:
    """Verify a presented token against the snapshot file, re-reading on change.

    Used by the watchdog. Cheap: ``stat`` per call, parse only when the mtime
    moved. Never writes (no ``last_used``) and never raises: an unreadable or
    absent snapshot simply verifies nothing, which is the safe direction.
    """

    def __init__(self, data_dir: Path | Any) -> None:
        self._path = snapshot_path(Path(data_dir))
        self._lock = threading.Lock()
        #: What the file looked like when it was read: time, size and file id. The time
        #: alone missed a revocation written within one tick of the write before it, on a
        #: drive with coarse timestamps, and the revoked key went on working (D101).
        self._seen: tuple[int, int, int] | None = None
        self._by_hash: dict[str, dict[str, Any]] = {}
        self._revoked_legacy: frozenset[str] = frozenset()

    def _refresh(self) -> None:
        try:
            stat = self._path.stat()
            seen = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        except OSError:
            self._seen = None
            self._by_hash = {}
            self._revoked_legacy = frozenset()
            return
        if seen == self._seen:
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            rows = data.get("keys", [])
            self._by_hash = {str(r["hash"]): r for r in rows if isinstance(r, dict) and "hash" in r}
            revoked = data.get("revoked_legacy") or []
            self._revoked_legacy = frozenset(str(h) for h in revoked if isinstance(h, str))
            self._seen = seen
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            self._by_hash = {}
            self._revoked_legacy = frozenset()
            self._seen = None

    def legacy_revoked(self, api_key: str | None) -> bool:
        """Whether the operator revoked the ``legacy`` mirror of this ``server.api_key``."""
        if not api_key:
            return False
        digest = hash_token(api_key)
        with self._lock:
            self._refresh()
            return digest in self._revoked_legacy

    def has_keys(self) -> bool:
        with self._lock:
            self._refresh()
            return bool(self._by_hash)

    def has_admin(self) -> bool:
        with self._lock:
            self._refresh()
            return any(r.get("scope") == "admin" for r in self._by_hash.values())

    def verify(self, token: str | None) -> Principal | None:
        if not token or not looks_like_key(token):
            return None
        digest = hash_token(token)
        with self._lock:
            self._refresh()
            row = self._by_hash.get(digest)
        if row is None:
            return None
        expires = row.get("expires_at")
        if expires is not None and time.time() >= float(expires):
            return None
        # Re-compare in constant time: the dict lookup above already narrowed it
        # to one stored hash, this just keeps the habit.
        if not hmac.compare_digest(digest, str(row["hash"])):
            return None
        scope = str(row.get("scope", "read"))
        if scope not in SCOPES:
            return None
        return Principal("key", str(row.get("id", "")), str(row.get("name", "")), scope)
