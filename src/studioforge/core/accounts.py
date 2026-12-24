"""Accounts and scoped API keys.

The one place that knows how credentials are stored and checked, so the gateway
middleware (``api/auth.py``), the control panel's sign-in, the CLI and the MCP
policy all agree:

* **Owner account** -- a username plus an argon2id password hash. The hash is
  *not* in the database: it goes through :class:`studioforge.secret_store.SecretStore`
  (OS keyring, else an owner-only file), so a copied ``registry.sqlite3`` carries
  no login material. The ``accounts`` row holds only the username and clocks.
* **API keys** -- ``sf-<scope letter>-<base62>`` tokens (see :mod:`studioforge.authkeys`).
  Only the SHA-256 is stored. Each key has a scope (``read`` < ``inference`` <
  ``models`` < ``admin``; D93), an optional expiry and requests-per-minute limit, a last-used time
  and a revoked flag. **Rotating** a key gives the same key a new secret and keeps the
  old one working for a while (D101), so its clients can be moved one at a time.
* **Legacy key** -- an existing ``server.api_key`` is mirrored into the table as
  an ``admin`` key named ``legacy`` the first time it is seen, so it shows up in
  key lists and can be revoked, while the config key keeps working unchanged.

Every mutation rewrites ``keys.snapshot.json`` beside ``config.yaml`` -- the
file the watchdog (which must never open the database) verifies keys against.

Thread-safe: sqlite access goes through :class:`studioforge.db.Database`, the
rate limiter and last-used throttle are guarded by their own lock.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from studioforge.authkeys import (
    LEGACY_KEY_NAME,
    LOCAL_CLI_KEY_NAME,
    OWNER_EVER_FILE,
    RESERVED_KEY_NAMES,
    SCOPES,
    KeyRecord,
    Principal,
    generate_token,
    hash_token,
    iso_time,
    looks_like_key,
    mask_tokens,
    renewal_days,
    snapshot_payload,
    snapshot_says,
    write_snapshot,
)
from studioforge.config import MIN_PASSWORD_LENGTH_DEFAULT
from studioforge.core.instance_lock import _lock_fd, _unlock_fd
from studioforge.db import Database
from studioforge.errors import AuthError, BadRequestError
from studioforge.key_policy import KeyPolicy
from studioforge.logging import get_logger
from studioforge.netguard import TenantUrlError, validate_tenant_url
from studioforge.secret_store import SecretStore
from studioforge.secure_files import write_private

log = get_logger(__name__)

#: A key made under the name of one that expired within this many days continues it.
CONTINUES_DAYS = 30

__all__ = ["Account", "AccountStore", "LEGACY_KEY_NAME", "MIN_PASSWORD_LENGTH"]

LOCAL_CLI_KEY_FILE = "cli.key"
#: ``OWNER_EVER_FILE`` (defined in :mod:`studioforge.authkeys` so the watchdog can read it)
#: is written when an account is created or about to be deleted: "an owner existed here".
#: Lets a network-bound server keep requiring a credential after its last account is
#: force-deleted, the way ``had_keys_cached`` does for keys (a bind rule is only checked
#: at start).

#: The constant ``prefix`` of the ``legacy`` mirror: no plaintext character of the config key.
LEGACY_KEY_PREFIX = "legacy"

#: Long enough that argon2id's cost is the weak point, not the password. The
#: default of ``server.min_password_length``; an :class:`AccountStore` built
#: without that setting enforces this.
MIN_PASSWORD_LENGTH = MIN_PASSWORD_LENGTH_DEFAULT

#: ``last_used_at`` is written at most this often per key: a busy inference
#: client would otherwise turn every request into a database write.
_TOUCH_INTERVAL_S = 30.0

#: How long a rotated key's old secret keeps working when nothing else is asked for,
#: and the longest anyone may ask for.
DEFAULT_OVERLAP_HOURS = 24.0
MAX_OVERLAP_HOURS = 24.0 * 90

#: For an UPDATE that moves a key's expiry: the old secret of a rotated key ends when it
#: would have, at the overlap's end or the expiry before this change, whichever is first
#: (parameters: that expiry, twice; NULL compares as "no change"). Fixed text.
_OLD_SECRET_KEEPS_ITS_END = (
    "prev_expires_at = CASE WHEN prev_expires_at > ? THEN ? ELSE prev_expires_at END"
)

#: "Leave this field alone" for :meth:`AccountStore.update_key`, where ``None`` is a value.
_KEEP: Any = object()

#: What a change says when the watchdog's key list could not be rewritten with it.
WATCHDOG_NOT_TOLD = (
    "The recovery watchdog could not be told yet: its key list was in use, so it goes by the old "
    "one. The running server tries again every few seconds."
)

#: Serialises the writers of ``keys.snapshot.json``, and how long one waits for another.
SNAPSHOT_LOCK_FILE = "keys.snapshot.lock"
SNAPSHOT_LOCK_WAIT_S = 3.0

#: How long "are there any active keys?" is remembered between requests.
_POSTURE_TTL_S = 2.0


@dataclass(frozen=True)
class Account:
    id: str
    username: str
    role: str
    created_at: float
    last_login_at: float | None = None
    disabled: bool = False

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "username": self.username,
            "role": self.role,
            "created_at": self.created_at,
            "last_login_at": self.last_login_at,
            "disabled": self.disabled,
        }


def _row_to_key(row: dict[str, Any]) -> KeyRecord:
    return KeyRecord(
        id=str(row["id"]),
        name=str(row["name"]),
        scope=str(row["scope"]),
        key_hash=str(row["key_hash"]),
        prefix=str(row["prefix"]),
        created_at=float(row["created_at"]),
        expires_at=None if row["expires_at"] is None else float(row["expires_at"]),
        last_used_at=None if row["last_used_at"] is None else float(row["last_used_at"]),
        rate_limit_rpm=None if row["rate_limit_rpm"] is None else int(row["rate_limit_rpm"]),
        revoked_at=None if row["revoked_at"] is None else float(row["revoked_at"]),
        prev_hash=row["prev_hash"],
        prev_prefix=row["prev_prefix"],
        prev_expires_at=None if row["prev_expires_at"] is None else float(row["prev_expires_at"]),
        prev_last_used_at=(
            None if row["prev_last_used_at"] is None else float(row["prev_last_used_at"])
        ),
        rotated_at=None if row["rotated_at"] is None else float(row["rotated_at"]),
        last_used_from=row["last_used_from"],
        lifetime_s=None if row["lifetime_s"] is None else float(row["lifetime_s"]),
        notice_url=row["notice_url"],
        notice_state=row["notice_state"],
    )


def refuse_secret_as_id(ident: str) -> None:
    """A key pasted where its id belongs is refused before it is repeated anywhere (D101)."""
    if mask_tokens(ident or "") != (ident or ""):
        raise BadRequestError(
            "That is a key's secret, not its id. Use the id or the name from the list of keys. "
            "If it was typed into a command or an address, treat it as leaked and rotate the key.",
            code="invalid_request",
            param="key_id",
        )


def _row_to_account(row: dict[str, Any]) -> Account:
    return Account(
        id=str(row["id"]),
        username=str(row["username"]),
        role=str(row["role"]),
        created_at=float(row["created_at"]),
        last_login_at=None if row["last_login_at"] is None else float(row["last_login_at"]),
        disabled=bool(row["disabled"]),
    )


@contextlib.contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    """Hold ``path`` against other processes, or go on without after a short wait.

    Going on is the lesser evil: a revocation written out of turn is put right within
    seconds by a running server, one that is not written at all is not. The system drops
    the lock when its holder dies.
    """
    descriptor = None
    locked = False
    try:
        with contextlib.suppress(OSError):
            path.parent.mkdir(parents=True, exist_ok=True)
            descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        deadline = time.monotonic() + SNAPSHOT_LOCK_WAIT_S
        while descriptor is not None and not locked:
            try:
                _lock_fd(descriptor)
                locked = True
            except OSError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.02)
        yield
    finally:
        if descriptor is not None:
            if locked:
                with contextlib.suppress(OSError):
                    _unlock_fd(descriptor)
            os.close(descriptor)


@dataclass(frozen=True)
class Renewal:
    """What :meth:`AccountStore.renew_key` did."""

    key: KeyRecord
    previous_expires_at: float | None
    #: The key had expired and works again.
    had_lapsed: bool
    changed: bool
    #: One or two sentences for the person who asked.
    message: str

    @property
    def audit_target(self) -> str:
        return (
            f"{self.key.name} id={self.key.id}: expires "
            f"{iso_time(self.previous_expires_at)} -> {iso_time(self.key.expires_at)}"
        )


class AccountStore:
    """Owner accounts and API keys over the registry database."""

    def __init__(
        self,
        db: Database,
        data_dir: Path,
        *,
        secrets: SecretStore | None = None,
        clock: Callable[[], float] = time.time,
        min_password_length: int | Callable[[], int] = MIN_PASSWORD_LENGTH,
    ) -> None:
        """``min_password_length`` is ``server.min_password_length``: a number, or
        a callable read on every check (the server passes one over its live
        config, so a saved change applies without a restart)."""
        self.db = db
        self.data_dir = Path(data_dir)
        self.secrets = secrets or SecretStore(self.data_dir)
        self._clock = clock
        self._lock = threading.Lock()
        self._touched: dict[str, float] = {}
        self._windows: dict[str, deque[float]] = {}
        self._posture: tuple[float, bool, bool, bool, bool] | None = None
        #: ``hash -> (stamp, record)`` for the live ``legacy`` mirror, so a
        #: request carrying ``server.api_key`` does not scan the key table each
        #: time (:meth:`adopt_legacy_key`). Dropped on any key write here and
        #: after ``_POSTURE_TTL_S`` for a revoke made by another process (the CLI).
        self._legacy_mirror: dict[str, tuple[float, KeyRecord]] = {}
        self._min_password_length = min_password_length
        self._snapshot_lock = threading.Lock()
        self._deferred = threading.local()
        #: Whether the last write of the watchdog's key list succeeded.
        self.snapshot_current = True
        #: The audit log, when the process has one. Only for the changes the store
        #: makes on its own (this machine's admin key, the ``legacy`` mirror); a
        #: change somebody asked for is recorded by the surface they asked.
        self.audit: Any = None
        #: ``tenants.allowed_hosts``, for the address a key's notices go to.
        self.notice_hosts: Callable[[], list[str]] = list
        #: An optional policy layer's view of these keys (:mod:`studioforge.key_policy`).
        self.policy = KeyPolicy(self._by_id)

    def _by_id(self, key_id: str) -> KeyRecord | None:
        rows = self.db.query("SELECT * FROM api_keys WHERE id = ?", (key_id,))
        return _row_to_key(rows[0]) if rows else None

    def key_info(self, key_id: str) -> dict[str, Any] | None:
        """``{"name", "scope", "active", "expires_at", "replaced_by"}`` for a policy layer."""
        return self.policy.key_info(key_id)

    def _audit_own(self, action: str, record: KeyRecord) -> None:
        if self.audit is None:
            return
        with contextlib.suppress(Exception):  # bookkeeping never fails the change
            self.audit.record(
                actor="server",
                action=action,
                target=f"{record.name} ({record.scope}) id={record.id}",
                surface="internal",
            )

    # ------------------------------------------------------------------
    # Keys: create / list / revoke
    # ------------------------------------------------------------------

    def create_key(
        self,
        name: str,
        scope: str,
        *,
        expires_at: float | None = None,
        expires_in_days: float | None = None,
        rate_limit_rpm: int | None = None,
        created_by: str | None = None,
        notice_url: str | None = None,
    ) -> tuple[KeyRecord, str]:
        """Create a key. Returns ``(record, token)``; the token is shown once and not stored."""
        clean = self._check_name(name)
        return self._create(
            clean,
            scope,
            expires_at=expires_at,
            expires_in_days=expires_in_days,
            rate_limit_rpm=rate_limit_rpm,
            created_by=created_by,
            notice_url=self._check_notice_url(notice_url),
        )

    def _check_notice_url(self, url: str | None) -> str | None:
        """The rule for every address a caller has this server call (``netguard``)."""
        if url is None or not url.strip():
            return None
        try:
            return validate_tenant_url(url, field="notice_url", allowed_hosts=self.notice_hosts())
        except TenantUrlError as exc:
            raise BadRequestError(str(exc), code="tenant_url_refused", param="notice_url") from exc

    @staticmethod
    def _check_name(name: str) -> str:
        """A usable key name. The server's own names are refused: it revokes whatever
        carries them (``legacy`` at every start without ``server.api_key``, ``local-cli``
        whenever this machine's key is re-created), so a client's key would just die."""
        clean = (name or "").strip()
        if not clean:
            raise BadRequestError("A key needs a name.", code="invalid_request", param="name")
        refuse_secret_as_id(clean)
        if clean in RESERVED_KEY_NAMES:
            raise BadRequestError(
                f"'{clean}' is a name the server uses for a key of its own. Choose another.",
                code="invalid_request",
                param="name",
            )
        return clean

    def _expiry(self, days: float, now: float) -> float:
        if days <= 0:
            raise BadRequestError(
                "expires_in_days must be positive.", code="invalid_request", param="expires"
            )
        return now + days * 86400.0

    def _check_rpm(self, rate_limit_rpm: int | None) -> None:
        if rate_limit_rpm is not None and rate_limit_rpm < 1:
            raise BadRequestError(
                "rate_limit_rpm must be at least 1 request per minute (omit it for no limit).",
                code="invalid_request",
                param="rate_limit_rpm",
            )

    def _create(
        self,
        name: str,
        scope: str,
        *,
        expires_at: float | None = None,
        expires_in_days: float | None = None,
        rate_limit_rpm: int | None = None,
        created_by: str | None = None,
        notice_url: str | None = None,
    ) -> tuple[KeyRecord, str]:
        if scope not in SCOPES:
            raise BadRequestError(
                f"Unknown scope {scope!r}; use one of {', '.join(SCOPES)}.",
                code="invalid_request",
                param="scope",
            )
        self._check_rpm(rate_limit_rpm)
        now = self._clock()
        if expires_at is None and expires_in_days is not None:
            expires_at = self._expiry(expires_in_days, now)
        token = generate_token(scope)
        record = KeyRecord(
            id=uuid.uuid4().hex[:12],
            name=name,
            scope=scope,
            key_hash=hash_token(token),
            prefix=token[:9],
            created_at=now,
            expires_at=expires_at,
            rate_limit_rpm=rate_limit_rpm,
            lifetime_s=None if expires_at is None else expires_at - now,
            notice_url=notice_url,
        )
        before = self._continues(record) if self.policy.installed else None
        self._insert(record, created_by=created_by)
        log.info("api key created", key_id=record.id, name=record.name, scope=record.scope)
        if before is not None:
            self.policy.continued(before.id, record.id)
        return record, token

    def _continues(self, record: KeyRecord) -> KeyRecord | None:
        """The key that a new one of the same name goes on for: live, or expired not long ago."""
        since = record.created_at - CONTINUES_DAYS * 86400.0
        same = [
            key
            for key in self.list_keys(include_revoked=False)
            if key.name == record.name and (key.expires_at is None or key.expires_at >= since)
        ]
        return same[-1] if same else None

    def _insert(self, record: KeyRecord, *, created_by: str | None) -> None:
        self.db.execute_write(
            "INSERT INTO api_keys (id, name, scope, key_hash, prefix, created_at, expires_at, "
            "rate_limit_rpm, created_by, lifetime_s, notice_url) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                record.id,
                record.name,
                record.scope,
                record.key_hash,
                record.prefix,
                record.created_at,
                record.expires_at,
                record.rate_limit_rpm,
                created_by,
                record.lifetime_s,
                record.notice_url,
            ),
        )
        self._invalidate_posture()
        self.sync_snapshot()

    def list_keys(self, *, include_revoked: bool = True) -> list[KeyRecord]:
        rows = self.db.query("SELECT * FROM api_keys ORDER BY created_at, id")
        keys = [_row_to_key(r) for r in rows]
        return keys if include_revoked else [k for k in keys if not k.revoked]

    def find_key(self, ident: str) -> KeyRecord | None:
        """By id, or by name when that is unambiguous among live keys."""
        keys = self.list_keys()
        for key in keys:
            if key.id == ident:
                return key
        named = [k for k in keys if k.name == ident and not k.revoked]
        return named[0] if len(named) == 1 else None

    def revoke_key(self, ident: str) -> KeyRecord | None:
        refuse_secret_as_id(ident)
        key = self.find_key(ident)
        if key is None:
            return None
        if not key.revoked:
            self.db.execute_write(
                "UPDATE api_keys SET revoked_at = ? WHERE id = ?", (self._clock(), key.id)
            )
            self._invalidate_posture()
            self.sync_snapshot()
            log.info("api key revoked", key_id=key.id, name=key.name)
            self.policy.revoked(key.id)
        return self.find_key(key.id)

    def _own_key(self, ident: str, verb: str) -> KeyRecord:
        """The live key ``ident`` names, for a change its owner may make to it."""
        refuse_secret_as_id(ident)
        key = self.find_key(ident)
        if key is None:
            named = [k for k in self.list_keys() if k.name == ident and not k.revoked]
            hint = (
                f"{len(named)} keys are named '{ident}'; use the id of the one you mean."
                if named
                else f"There is no key '{ident}'."
            )
            raise BadRequestError(
                f"{hint} List them with `studioforge keys list`.",
                code="invalid_request",
                param="key_id",
            )
        if key.revoked:
            raise BadRequestError(
                f"The API key '{key.name}' was revoked, which is final. Create a new one.",
                code="invalid_request",
                param="key_id",
            )
        if key.name in RESERVED_KEY_NAMES:
            how = (
                "change server.api_key (or clear it and use scoped keys)"
                if key.name == LEGACY_KEY_NAME
                else "revoke it and the server makes a new one"
            )
            raise BadRequestError(
                f"The server manages the key '{key.name}' itself, so you cannot {verb} it: {how}.",
                code="invalid_request",
                param="key_id",
            )
        return key

    def rotate_key(
        self,
        ident: str,
        *,
        overlap_hours: float = DEFAULT_OVERLAP_HOURS,
        expires_in_days: float | None = None,
        replace_previous: bool = False,
    ) -> tuple[KeyRecord, str]:
        """Give a key a new secret. Returns ``(record, token)``; the token is shown once.

        The key stays the same key -- id, name, scope, limits, and the leases and
        tenant registrations bound to its id. The secret it had keeps working for
        ``overlap_hours`` (0: it stops now, for a leaked key), never past the key's own
        expiry. A lapsed key must be given a new expiry (``expires_in_days``) here.

        Only one old secret is remembered. Rotating again inside the overlap would cut
        off the clients still on it, the thing the overlap is for, so that is refused
        with ``key_rotation_pending`` unless ``replace_previous`` says it is meant (or
        ``overlap_hours`` is 0, where cutting clients off is the point).
        """
        key = self._own_key(ident, "rotate")
        now = self._clock()
        if not 0 <= overlap_hours <= MAX_OVERLAP_HOURS:
            raise BadRequestError(
                f"overlap_hours must be between 0 and {MAX_OVERLAP_HOURS:g}.",
                code="invalid_request",
                param="overlap_hours",
            )
        expires_at = key.expires_at
        if expires_in_days is not None:
            expires_at = self._expiry(expires_in_days, now)
        elif key.expired(now):
            raise BadRequestError(
                f"The API key '{key.name}' has expired, and a new secret would be refused like the "
                "old one. Give it a new expiry too (--expires-in-days / expires_in_days).",
                code="invalid_request",
                param="expires_in_days",
            )
        if key.previous_active(now) and overlap_hours > 0 and not replace_previous:
            raise BadRequestError(
                f"'{key.name}' was rotated already and its old secret still works. Rotating again "
                "now would cut off any client that has not moved. Wait for the overlap to end, end "
                "it first, or confirm with replace_previous (--replace-previous).",
                code="key_rotation_pending",
                status_code=409,
                details={"previous_valid_until": key.prev_expires_at},
            )
        token = generate_token(key.scope)
        # Never past the end the key had: a later renewal must not bring the old secret
        # back along with the key.
        old_ends = now + overlap_hours * 3600.0
        if expires_at is not None:
            old_ends = min(old_ends, expires_at)
        # An expired key's old secret is dead already; a new expiry must not revive it.
        overlap = overlap_hours > 0 and not key.expired(now)
        # The WHERE keeps two rotations at once from both reporting success: the
        # second would otherwise hand out a secret the first had already replaced.
        changed = self.db.execute_write(
            "UPDATE api_keys SET key_hash = ?, prefix = ?, expires_at = ?, rotated_at = ?, "
            "prev_hash = ?, prev_prefix = ?, prev_expires_at = ?, prev_last_used_at = NULL "
            "WHERE id = ? AND key_hash = ? AND revoked_at IS NULL",
            (
                hash_token(token),
                token[:9],
                expires_at,
                now,
                key.key_hash,
                key.prefix,
                old_ends if overlap else now,
                key.id,
                key.key_hash,
            ),
        )
        if not changed:
            raise BadRequestError(
                f"'{key.name}' was rotated or revoked by someone else just now; nothing was "
                "changed. List the keys and try again.",
                code="key_rotation_pending",
                status_code=409,
            )
        self.db.execute_write(
            "INSERT OR IGNORE INTO retired_key_hashes (key_hash, key_id, retired_at) "
            "VALUES (?, ?, ?)",
            (key.key_hash, key.id, now),
        )
        self._invalidate_posture()
        self.sync_snapshot()
        log.info("api key rotated", key_id=key.id, name=key.name, overlap_hours=overlap_hours)
        self.policy.rotated(key.id)
        return self._reread(key.id), token

    def update_key(
        self,
        ident: str,
        *,
        name: str | None = None,
        expires_in_days: float | None = _KEEP,
        rate_limit_rpm: int | None = _KEEP,
        end_overlap: bool = False,
        notice_url: str | None = _KEEP,
    ) -> KeyRecord:
        """Rename a key, change when it expires, its rate limit or where its owner is told
        that it is about to lapse, or end a rotation's overlap.

        ``None`` for ``expires_in_days`` means never expires, for ``rate_limit_rpm`` no
        limit; left out, each stays as it is. The scope is fixed: a key that needs more
        is a new key, so a token already handed out never grows.
        """
        key = self._own_key(ident, "change")
        now = self._clock()
        sets: list[str] = []
        values: list[Any] = []
        if name is not None:
            sets.append("name = ?")
            values.append(self._check_name(name))
        if expires_in_days is not _KEEP:
            sets.append("expires_at = ?")
            values.append(None if expires_in_days is None else self._expiry(expires_in_days, now))
            if not end_overlap:
                sets.append(_OLD_SECRET_KEEPS_ITS_END)
                values += [key.expires_at, key.expires_at]
        if rate_limit_rpm is not _KEEP:
            self._check_rpm(rate_limit_rpm)
            sets.append("rate_limit_rpm = ?")
            values.append(rate_limit_rpm)
        if notice_url is not _KEEP:
            sets.append("notice_url = ?")
            values.append(self._check_notice_url(notice_url))
            sets.append("notice_state = NULL")
        if end_overlap and key.previous_active(now):
            sets.append("prev_expires_at = ?")
            values.append(now)
        if sets:
            self.db.execute_write(
                f"UPDATE api_keys SET {', '.join(sets)} WHERE id = ?",  # noqa: S608 - fixed names
                (*values, key.id),
            )
            self._invalidate_posture()
            self.sync_snapshot()
            log.info("api key updated", key_id=key.id, name=key.name)
        return self._reread(key.id)

    def renew_key(
        self, ident: str, *, days: float | None = None, allow_shorter: bool = False
    ) -> Renewal:
        """Extend a key's life. Its secret, id, scope, limits and leases stay as they are.

        The new expiry is ``days`` from now, by default as long as the key was made for
        (30 days if it was made without an end). It never comes sooner than the one the
        key has, and a key that never expires stays so, unless ``allow_shorter``. A key
        that lapsed works again; a revoked one is refused, because revoking is final.
        """
        key = self._own_key(ident, "renew")
        now = self._clock()
        length = renewal_days(key) if days is None else days
        wanted = self._expiry(length, now)
        lapsed = key.expired(now)
        if not allow_shorter and (key.expires_at is None or wanted <= key.expires_at):
            why = (
                "It has no expiry, so there is nothing to renew."
                if key.expires_at is None
                else f"It already lasts longer than {length:g} days from now, so it was left as "
                "it is."
            )
            return Renewal(key, key.expires_at, False, False, why)
        # On the expiry it was read with: two renewals at once must not undo each other.
        changed = self.db.execute_write(
            f"UPDATE api_keys SET expires_at = ?, {_OLD_SECRET_KEEPS_ITS_END} "  # noqa: S608
            "WHERE id = ? AND expires_at IS ? AND revoked_at IS NULL",
            (wanted, key.expires_at, key.expires_at, key.id, key.expires_at),
        )
        if not changed:
            raise BadRequestError(
                f"'{key.name}' was changed by someone else just now; nothing was renewed. Look at "
                "it and try again.",
                code="invalid_request",
                status_code=409,
            )
        self._invalidate_posture()
        self.sync_snapshot()
        log.info("api key renewed", key_id=key.id, name=key.name, days=length)
        message = f"It now lasts {length:g} days from now. The key itself is the same."
        if lapsed:
            message = f"It had lapsed on {iso_time(key.expires_at)} and works again. {message}"
        return Renewal(self._reread(key.id), key.expires_at, lapsed, True, message)

    def store_notice_state(self, key_id: str, state: str) -> None:
        """What :mod:`studioforge.core.key_notices` has told the key's owner."""
        self.db.execute_write("UPDATE api_keys SET notice_state = ? WHERE id = ?", (state, key_id))

    def _reread(self, key_id: str) -> KeyRecord:
        return _row_to_key(self.db.query("SELECT * FROM api_keys WHERE id = ?", (key_id,))[0])

    def has_active_keys(self) -> bool:
        return any(k.active(self._clock()) for k in self.list_keys())

    def posture(self) -> tuple[bool, bool]:
        """``(any active key, any owner account)``, remembered for a few seconds.

        Asked on every request (is a credential required?), so it must not be a
        query each time. The CLI creates keys straight in the database while the
        server runs, hence a short TTL rather than only invalidating on our own
        writes.
        """
        cached = self._cached_posture()
        return cached[1], cached[2]

    def _cached_posture(self) -> tuple[float, bool, bool, bool, bool]:
        """``(stamp, active key, enabled account, any key ever, any account ever)``."""
        now = self._clock()
        with self._lock:
            cached = self._posture
            if cached is not None and now - cached[0] < _POSTURE_TTL_S:
                return cached
        rows = self.list_keys()
        self.policy.notice_revoked(rows)
        owner = self.has_owner()
        ever = owner or self._had_owner()
        fresh = (now, any(k.active(now) for k in rows), owner, bool(rows), ever)
        with self._lock:
            self._posture = fresh
        return fresh

    def has_active_keys_cached(self) -> bool:
        return self._cached_posture()[1]

    def has_owner_cached(self) -> bool:
        return self._cached_posture()[2]

    def had_keys_cached(self) -> bool:
        """Whether any key was ever created here (revoked and expired ones count).

        A network-bound server keeps requiring a credential after its last key
        is revoked: the bind rule is only checked at start, and revoking the last
        key must not silently reopen the server to the network.
        """
        return self._cached_posture()[3]

    def had_owner_cached(self) -> bool:
        """Whether an account ever existed here (deleted ones count).

        Same reason as :meth:`had_keys_cached`: deleting the last account must not
        silently reopen a network-bound server whose bind rule is only checked at start.
        """
        return self._cached_posture()[4]

    def _had_owner(self) -> bool:
        return (self.data_dir / OWNER_EVER_FILE).is_file()

    def _mark_had_owner(self) -> None:
        with contextlib.suppress(OSError):
            self.data_dir.mkdir(parents=True, exist_ok=True)
            (self.data_dir / OWNER_EVER_FILE).write_text("an account existed", encoding="utf-8")

    def has_active_admin_key(self) -> bool:
        return any(k.active(self._clock()) and k.scope == "admin" for k in self.list_keys())

    def _invalidate_posture(self) -> None:
        with self._lock:
            self._posture = None
            self._legacy_mirror.clear()

    def _snapshot_payload(self) -> dict[str, Any]:
        keys = self.list_keys()
        refused = [k.key_hash for k in keys if k.revoked and k.name == LEGACY_KEY_NAME]
        refused += [str(r["key_hash"]) for r in self.db.query("SELECT * FROM retired_key_hashes")]
        return snapshot_payload([k for k in keys if not k.revoked], revoked_legacy=refused)

    def sync_snapshot(self) -> bool:
        """Rewrite ``keys.snapshot.json`` (what the watchdog verifies against).

        ``False``: the file could not be changed, so the watchdog still goes by the old
        one. A running server tries again every few seconds (:meth:`repair_snapshot`).

        The keys are read and the file written under one lock, held against the other
        threads and the other processes (the CLI writes too): without it two writers can
        cross, and the older list, with a key in it that was just revoked, wins (D101).
        """
        if getattr(self._deferred, "on", False):
            return False
        with self._snapshot_lock, _file_lock(self.data_dir / SNAPSHOT_LOCK_FILE):
            written = write_snapshot(self.data_dir, self._snapshot_payload())
            self.snapshot_current = written
        if not written:
            log.warning("could not write the key snapshot for the watchdog; it keeps the old one")
        return written

    def repair_snapshot(self) -> bool:
        """Rewrite the snapshot when it does not say what the key table says.

        That is how a write that failed is made good, and how a change the CLI made
        straight in the database reaches the watchdog whatever became of the CLI's own
        write. Cheap when nothing changed: one query and one small file read.
        """
        return snapshot_says(self.data_dir, self._snapshot_payload()) or self.sync_snapshot()

    @contextlib.contextmanager
    def snapshot_later(self) -> Iterator[None]:
        """Leave the snapshot to the caller, who follows with :meth:`sync_snapshot`.

        For the routes: writing it can take a second and does not belong on the event
        loop. Only for calls made by this thread inside the block.
        """
        self._deferred.on = True
        try:
            yield
        finally:
            self._deferred.on = False

    # ------------------------------------------------------------------
    # Keys: authenticate
    # ------------------------------------------------------------------

    def authenticate(
        self, token: str | None, *, count: bool = True, used_from: str | None = None
    ) -> Principal | None:
        """The principal for a presented token, ``None`` if it is not a stored key.

        Raises :class:`AuthError` for a key that *is* ours but cannot be used:
        revoked, expired, or over its rate limit -- each with its own catalogued
        code, so the client is told which of the three it is instead of "wrong
        key". ``count=False`` re-checks a token that was already admitted (the
        MCP tool layer) without spending the key's rate-limit budget or touching
        ``last_used_at``. ``used_from`` is recorded with the time.
        """
        if not token or not looks_like_key(token):
            return None
        digest = hash_token(token)
        rows = self.db.query(
            "SELECT * FROM api_keys WHERE key_hash = ? OR prev_hash = ?", (digest, digest)
        )
        if not rows:
            return None
        key = _row_to_key(rows[0])
        return self._admit(key, count=count, used_from=used_from, previous=key.key_hash != digest)

    def _admit(
        self,
        key: KeyRecord,
        *,
        count: bool = True,
        used_from: str | None = None,
        previous: bool = False,
    ) -> Principal:
        now = self._clock()
        if key.revoked:
            raise AuthError(
                f"The API key '{key.name}' was revoked.",
                code="api_key_revoked",
            )
        if key.expired(now):
            raise AuthError(
                f"The API key '{key.name}' expired.",
                code="api_key_expired",
            )
        if previous and not key.previous_active(now):
            raise AuthError(
                f"The API key '{key.name}' has a new secret and this old one no longer works.",
                code="api_key_revoked",
            )
        if count:
            wait = self._rate_check(key, now)
            if wait > 0:
                seconds = max(1, int(wait + 0.999))
                raise AuthError(
                    f"The API key '{key.name}' is limited to {key.rate_limit_rpm} requests per "
                    f"minute. Retry in {seconds}s.",
                    code="key_rate_limited",
                    status_code=429,
                    details={"retry_after_s": seconds, "limit_rpm": key.rate_limit_rpm},
                )
            self._touch(key.id, now, used_from=used_from, previous=previous)
        ends = [t for t in (key.expires_at, key.prev_expires_at if previous else None) if t]
        return Principal(
            "key",
            key.id,
            key.name,
            key.scope,
            valid_until=min(ends) if ends else None,
            previous_secret=previous,
            last_used_at=key.last_used_at,
        )

    def _rate_check(self, key: KeyRecord, now: float) -> float:
        """Seconds to wait if ``key`` is over its limit, else 0 (and count this request)."""
        limit = key.rate_limit_rpm
        if not limit:
            return 0.0
        with self._lock:
            window = self._windows.setdefault(key.id, deque())
            while window and now - window[0] >= 60.0:
                window.popleft()
            if len(window) >= limit:
                return max(0.0, 60.0 - (now - window[0]))
            window.append(now)
        return 0.0

    def _touch(
        self, key_id: str, now: float, *, used_from: str | None = None, previous: bool = False
    ) -> None:
        # The two secrets of a rotated key are throttled apart, or a busy client on the
        # new one would hide the client still on the old one.
        slot = f"{key_id}/previous" if previous else key_id
        with self._lock:
            last = self._touched.get(slot)
            if last is not None and now - last < _TOUCH_INTERVAL_S:
                return
            self._touched[slot] = now
        try:
            self.db.execute_write(
                "UPDATE api_keys SET last_used_at = ?, last_used_from = ?, "
                "prev_last_used_at = CASE WHEN ? THEN ? ELSE prev_last_used_at END WHERE id = ?",
                (now, used_from, previous, now, key_id),
            )
        except Exception as exc:  # noqa: BLE001 - bookkeeping must never fail a request
            log.debug("could not record key use", error=str(exc))

    # ------------------------------------------------------------------
    # The legacy server.api_key
    # ------------------------------------------------------------------

    def adopt_legacy_key(self, api_key: str | None) -> KeyRecord | None:
        """Mirror ``server.api_key`` into the table as the admin key ``legacy``.

        Idempotent. A changed config key revokes the old mirror and adds a new
        one; a cleared key revokes it. A mirror the operator revoked stays
        revoked (the hash is remembered), so ``keys revoke legacy`` really
        disables the config key too.
        """
        if api_key:
            digest = hash_token(api_key)
            now = self._clock()
            with self._lock:
                hit = self._legacy_mirror.get(digest)
            if hit is not None and now - hit[0] < _POSTURE_TTL_S:
                return hit[1]
        live = [k for k in self.list_keys() if k.name == LEGACY_KEY_NAME and not k.revoked]
        if not api_key:
            for key in live:
                self.revoke_key(key.id)
            return None
        digest = hash_token(api_key)
        if self.is_retired(digest):
            log.warning(
                "server.api_key holds a secret that was replaced by a rotation; it is refused. "
                "Clear it or set another"
            )
            for key in live:
                self.revoke_key(key.id)
            return None
        existing = self.db.query("SELECT * FROM api_keys WHERE key_hash = ?", (digest,))
        if existing:
            found = _row_to_key(existing[0])
            if not found.revoked:
                with self._lock:
                    self._legacy_mirror[digest] = (self._clock(), found)
            return found
        for key in live:
            self.revoke_key(key.id)
        record = KeyRecord(
            id=uuid.uuid4().hex[:12],
            name=LEGACY_KEY_NAME,
            scope="admin",
            key_hash=digest,
            prefix=LEGACY_KEY_PREFIX,  # no plaintext character of the config key is stored
            created_at=self._clock(),
        )
        self._insert(record, created_by="migration")
        self._audit_own("key.adopt_legacy", record)
        with self._lock:
            self._legacy_mirror[digest] = (self._clock(), record)
        log.info(
            "server.api_key migrated into the key table as the admin key 'legacy'; the config "
            "key still works but is deprecated (create scoped keys with `studioforge keys create`)"
        )
        return record

    def scrub_legacy_prefixes(self) -> int:
        """Replace the plaintext head a pre-2.3.0 ``legacy`` mirror stored as its prefix.

        Before 2.3.0 the mirror of ``server.api_key`` kept the key's first four
        characters as its display prefix (``abcd...``), so ``keys list``, the panel
        and the database itself held part of the secret. New mirrors store the
        constant :data:`LEGACY_KEY_PREFIX`; this rewrites the old rows, revoked ones
        included. Idempotent and cheap (one UPDATE on a small table),
        so it runs at every start. Returns the number of rows rewritten.
        """
        changed = self.db.execute_write(
            "UPDATE api_keys SET prefix = ? WHERE name = ? AND created_by = ? AND prefix <> ?",
            (LEGACY_KEY_PREFIX, LEGACY_KEY_NAME, "migration", LEGACY_KEY_PREFIX),
        )
        if changed:
            self._invalidate_posture()
            log.info("scrubbed the stored prefix of old legacy key rows", rows=changed)
        return int(changed or 0)

    def is_retired(self, digest: str) -> bool:
        """Whether a rotation replaced the secret with this hash, however long ago."""
        return bool(self.db.query("SELECT 1 FROM retired_key_hashes WHERE key_hash = ?", (digest,)))

    def authenticate_legacy(
        self, api_key: str, *, count: bool = True, used_from: str | None = None
    ) -> Principal | None:
        """The principal for a presented ``server.api_key`` that matched the config.

        A value that was once the secret of an issued key and was rotated out is not an
        admin credential because it also stands in the config: it is what it is to
        :meth:`authenticate`, the old secret of that key until its overlap ends (D101).
        """
        if self.is_retired(hash_token(api_key)):
            found = self.authenticate(api_key, count=count, used_from=used_from)
            if found is not None:
                return found
            raise AuthError(
                "server.api_key holds a secret that was replaced by a rotation. Clear it, or "
                "set another.",
                code="api_key_revoked",
            )
        record = self.adopt_legacy_key(api_key)
        if record is None:
            return Principal("legacy", "", LEGACY_KEY_NAME, "admin")
        if record.revoked:
            raise AuthError("The legacy server.api_key was revoked.", code="api_key_revoked")
        if record.expired(self._clock()):
            raise AuthError("The legacy server.api_key expired.", code="api_key_expired")
        self._touch(record.id, self._clock())
        return Principal("legacy", record.id, LEGACY_KEY_NAME, "admin")

    # ------------------------------------------------------------------
    # The local CLI key
    # ------------------------------------------------------------------

    @property
    def local_cli_key_path(self) -> Path:
        return self.data_dir / LOCAL_CLI_KEY_FILE

    def local_cli_key(self) -> str:
        """The admin token the CLI on this machine uses. Created on first need.

        A file in the data directory (owner-only): whoever can read it can already
        read the database, so it widens nothing. If the file's key was revoked or
        removed, a fresh one replaces it.
        """
        path = self.local_cli_key_path
        try:
            token = path.read_text(encoding="utf-8").strip()
        except OSError:
            token = ""
        if token:
            rows = self.db.query("SELECT * FROM api_keys WHERE key_hash = ?", (hash_token(token),))
            if rows and _row_to_key(rows[0]).active(self._clock()):
                return token
        for key in self.list_keys():
            if key.name == LOCAL_CLI_KEY_NAME and not key.revoked:
                self.revoke_key(key.id)
        record, fresh = self._create(LOCAL_CLI_KEY_NAME, "admin", created_by="cli")
        self._audit_own("key.create_local", record)
        write_private(path, fresh)
        return fresh

    def renew_local_cli_key(self) -> None:
        """Replace this machine's own admin key; whatever read the old file reads the new one."""
        for key in self.list_keys():
            if key.name == LOCAL_CLI_KEY_NAME and not key.revoked:
                self.revoke_key(key.id)
        self.local_cli_key()

    # ------------------------------------------------------------------
    # Owner accounts
    # ------------------------------------------------------------------

    @staticmethod
    def _hasher() -> Any:
        from argon2 import PasswordHasher

        return PasswordHasher()

    def _hash_name(self, username: str) -> str:
        return f"owner.{username.lower()}.hash"

    def has_owner(self) -> bool:
        rows = self.db.query("SELECT COUNT(*) AS n FROM accounts WHERE disabled = 0")
        return bool(rows and rows[0]["n"])

    def list_accounts(self) -> list[Account]:
        rows = self.db.query("SELECT * FROM accounts ORDER BY created_at")
        return [_row_to_account(r) for r in rows]

    def get_account(self, username: str) -> Account | None:
        rows = self.db.query(
            "SELECT * FROM accounts WHERE lower(username) = lower(?)", ((username or "").strip(),)
        )
        return _row_to_account(rows[0]) if rows else None

    @property
    def min_password_length(self) -> int:
        """The shortest password a new password may have (``server.min_password_length``)."""
        value = self._min_password_length
        return int(value() if callable(value) else value)

    def _check_password(self, password: str) -> None:
        # Only a password being set is measured: an existing account keeps
        # signing in with whatever it was given under an earlier minimum.
        minimum = self.min_password_length
        if len(password or "") < minimum:
            raise BadRequestError(
                f"The password must be at least {minimum} characters.",
                code="invalid_request",
                param="password",
            )

    def create_account(self, username: str, password: str) -> Account:
        """Create an account. The first one is the ``owner``; later ones are ``admin``."""
        name = (username or "").strip()
        if not name or len(name) > 64 or any(c.isspace() or c in "/\\:" for c in name):
            raise BadRequestError(
                "The username must be 1-64 characters with no spaces, slashes or colons.",
                code="invalid_request",
                param="username",
            )
        self._check_password(password)
        if self.get_account(name) is not None:
            raise BadRequestError(
                f"An account named '{name}' already exists. Use `studioforge users passwd` to "
                "change its password.",
                code="invalid_request",
                param="username",
            )
        role = "admin" if self.has_owner() else "owner"
        now = self._clock()
        account_id = uuid.uuid4().hex[:12]
        self.secrets.set(self._hash_name(name), self._hasher().hash(password))
        self.db.execute_write(
            "INSERT INTO accounts (id, username, role, created_at, password_changed_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (account_id, name, role, now, now),
        )
        self._mark_had_owner()
        self._invalidate_posture()
        log.info("account created", username=name, role=role)
        return Account(account_id, name, role, now)

    def set_password(self, username: str, password: str) -> Account:
        account = self.get_account(username)
        if account is None:
            raise BadRequestError(
                f"There is no account named '{username}'. List accounts with "
                "`studioforge users list`.",
                code="invalid_request",
                param="username",
            )
        self._check_password(password)
        self.secrets.set(self._hash_name(account.username), self._hasher().hash(password))
        self.db.execute_write(
            "UPDATE accounts SET password_changed_at = ? WHERE id = ?", (self._clock(), account.id)
        )
        log.info("account password changed", username=account.username)
        return account

    def owner_username(self) -> str | None:
        """The owner's username (else the oldest account's), ``None`` when there are none."""
        accounts = self.list_accounts()
        for account in accounts:
            if account.role == "owner":
                return account.username
        return accounts[0].username if accounts else None

    def reset_login(self, username: str, password: str) -> tuple[Account, bool]:
        """Set ``username``'s password, creating the account when it does not exist.

        Returns ``(account, created)``. An existing account is also re-enabled.
        The lockout recovery path (``<data>/RESET_LOGIN``, see
        :mod:`studioforge.login_reset`); the CLI uses ``create_account`` and
        ``set_password`` directly.
        """
        existing = self.get_account(username)
        if existing is None:
            return self.create_account(username, password), True
        account = self.set_password(existing.username, password)
        if existing.disabled:
            self.db.execute_write("UPDATE accounts SET disabled = 0 WHERE id = ?", (account.id,))
            self._invalidate_posture()
        return account, False

    def delete_account(self, username: str, *, force: bool = False) -> Account:
        """Remove an account and its password hash; its panel sessions end with it.

        Refuses, unless ``force``, a deletion that would leave no ENABLED account and
        no active admin key: nothing could sign in, and a network-bound server would
        refuse to start (``auth_required_for_remote_bind``). Even forced, an account
        having existed is remembered (``.had-owner``), so a running network-bound
        server keeps requiring a credential instead of opening up. When the owner is
        removed and enabled accounts remain, the oldest becomes the owner. API keys
        are not touched (they are revoked with ``keys revoke``).
        """
        account = self.get_account(username)
        if account is None:
            raise BadRequestError(
                f"There is no account named '{username}'. List accounts with "
                "`studioforge users list`.",
                code="invalid_request",
                param="username",
            )
        others = [a for a in self.list_accounts() if a.id != account.id]
        enabled_others = [a for a in others if not a.disabled]
        if not enabled_others and not self.has_active_admin_key() and not force:
            raise BadRequestError(
                f"'{account.username}' is the last account that can sign in and no active admin "
                "key exists; deleting it would leave nothing to sign in with (and a "
                "network-bound server would keep refusing everyone). Create another with "
                "`studioforge users add <name>` or an admin key (`studioforge keys create "
                "--scope admin`) first, or pass --force to delete it anyway.",
                code="last_account",
                param="username",
            )
        self._mark_had_owner()
        self.db.execute_write("DELETE FROM accounts WHERE id = ?", (account.id,))
        self.secrets.delete(self._hash_name(account.username))
        if (
            account.role == "owner"
            and enabled_others
            and not any(a.role == "owner" for a in enabled_others)
        ):
            self.db.execute_write(
                "UPDATE accounts SET role = 'owner' WHERE id = ?", (enabled_others[0].id,)
            )
        self._invalidate_posture()
        log.info("account deleted", username=account.username, role=account.role)
        return account

    def verify_password(self, username: str, password: str) -> Account | None:
        """The account when ``password`` is right, else ``None``. Constant-ish time on a miss."""
        account = self.get_account(username)
        hasher = self._hasher()
        stored = self.secrets.get(self._hash_name(account.username)) if account else None
        if account is None or account.disabled or not stored:
            # Burn a hash so "no such user" is not faster than "wrong password".
            with contextlib.suppress(Exception):
                hasher.verify(_dummy_hash(hasher), password or "x")
            return None
        try:
            hasher.verify(stored, password or "")
        except Exception:  # noqa: BLE001 - VerifyMismatch, InvalidHash, ...
            return None
        if hasher.check_needs_rehash(stored):
            self.secrets.set(self._hash_name(account.username), hasher.hash(password))
        self.db.execute_write(
            "UPDATE accounts SET last_login_at = ? WHERE id = ?", (self._clock(), account.id)
        )
        return account

    def password_fingerprint(self, username: str) -> str:
        """A value that changes whenever the password does -- binds panel sessions to it."""
        stored = self.secrets.get(self._hash_name(username)) or ""
        return hash_token(stored)[:16]

    # ------------------------------------------------------------------
    # Posture
    # ------------------------------------------------------------------

    def has_admin_credential(self) -> bool:
        """An owner account or an active admin key exists (the bind rule's test)."""
        return self.has_owner() or self.has_active_admin_key()

    def summary(self) -> dict[str, Any]:
        now = self._clock()
        keys = self.list_keys()
        active = [k for k in keys if k.active(now)]
        return {
            "owner_exists": self.has_owner(),
            "accounts": len(self.list_accounts()),
            "keys_active": len(active),
            "keys_by_scope": {s: sum(1 for k in active if k.scope == s) for s in SCOPES},
            "keys_revoked": sum(1 for k in keys if k.revoked),
            "secret_backend": self.secrets.backend,
        }


_DUMMY: list[str] = []


def _dummy_hash(hasher: Any) -> str:
    """A real argon2id hash of a throwaway string, made once, only ever verified against
    to equalise timing for unknown users."""
    if not _DUMMY:
        _DUMMY.append(hasher.hash("studioforge-timing-equaliser"))
    return _DUMMY[0]
