"""Where API keys meet an optional policy layer (D101).

Key management (:mod:`studioforge.core.accounts`) creates, rotates and revokes keys and
owns the Keys page. A policy layer, when one is installed, decides what a key *counts as*:
which tenants it may act as, at what priority, and which model ids mean another tenant.
Neither reads the other's storage. They share one thing, the key's public id: no token and
no hash crosses this module.

**For the policy side.** Install an object with the five methods of
:class:`KeyPolicyHook` on the running server's ``app.state.key_policy``::

    app.state.key_policy.install(my_hook)
    app.state.key_policy.key_info(key_id)   # name, scope, active, expires_at, replaced_by

**What ``key_rotated`` receives.** A rotation here gives the *same* key a new secret, so
the id does not change: the call is ``key_rotated(key_id, key_id)``. The key's policy row,
its leases and its queue entries already belong to that id and nothing has to be copied.
For the same reason ``replaced_by`` in :meth:`KeyPolicy.key_info` is always ``None``. With two
different ids the second is a new key made under the name of the first (live, or expired less than
30 days ago): it goes on with the first one's policy row, leases and queue entries.

**``key_revoked``** is called once for a key that was revoked, whichever process did it
(the ``studioforge keys revoke`` command writes the database itself, and the server
notices within seconds). After a restart it is called again for the keys that are revoked
by then, so the hook must take an id it has already forgotten. It is *not* called for a
key that merely expired: that key can be renewed, with the same id, and must then find its
policy where it was. ``key_info(key_id)["active"]`` is ``False`` in the meantime.

**A hook cannot break key management.** Every call is made through :class:`KeyPolicy`,
which turns a raised exception into a log line and "nothing to show". Only
:meth:`KeyPolicy.set_policy` reports a failure, because a person is waiting for the answer.
With no hook installed every method answers ``None`` and nothing about policy is shown.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from studioforge.authkeys import KeyRecord
from studioforge.errors import BadRequestError, StudioForgeError
from studioforge.logging import get_logger

__all__ = ["KeyPolicy", "KeyPolicyHook"]

log = get_logger(__name__)

#: A hook that fails is asked again on every row of every repaint; say so this often.
_LOG_EVERY_S = 60.0


@runtime_checkable
class KeyPolicyHook(Protocol):
    """What a policy layer provides. All calls are synchronous and quick, and only
    ``set_policy`` may raise (``ValueError`` with a sentence for the person who asked)."""

    def describe_key(self, key_id: str, scope: str) -> dict[str, Any]:
        """``{"stored", "tenants": [{"name", "default_priority", "priority_ceiling"}],
        "default_tenant", "priority_ceiling", "model_rules": <count>, "summary"}``."""

    def get_policy(self, key_id: str) -> dict[str, Any]:
        """The key's row: ``key_id``, ``tenants``, ``default_tenant``, ``priority_ceiling``,
        ``networks``, ``model_rules``."""

    def set_policy(self, key_id: str, row: dict[str, Any], actor: str) -> dict[str, Any]:
        """Check and store the row; returns it as stored."""

    def key_rotated(self, old_id: str, new_id: str) -> None:
        """A key has a new secret; the old one still works for its overlap."""

    def key_revoked(self, key_id: str) -> None:
        """A key was revoked, which is final. Not called for one that expired."""


class KeyPolicy:
    """The one place a :class:`KeyPolicyHook` is held and called. See the module docstring."""

    def __init__(self, find: Callable[[str], KeyRecord | None]) -> None:
        self._find = find
        self._hook: KeyPolicyHook | None = None
        #: Keys whose end the hook has been told about.
        self._told: set[str] = set()
        self._logged: dict[str, float] = {}

    # -- registration -------------------------------------------------------

    @property
    def installed(self) -> bool:
        return self._hook is not None

    def install(self, hook: KeyPolicyHook) -> None:
        """Use ``hook`` from now on, in place of any earlier one."""
        self._hook = hook
        self._told.clear()
        log.info("key policy hook installed", hook=type(hook).__name__)

    def uninstall(self) -> None:
        self._hook = None
        self._told.clear()

    # -- what the policy side asks key management ----------------------------

    def key_info(self, key_id: str) -> dict[str, Any] | None:
        """``{"name", "scope", "active", "expires_at", "replaced_by"}``, or ``None`` for an
        id that is not a key. ``expires_at`` is a unix time or ``None``."""
        record = self._find(key_id)
        if record is None:
            return None
        return {
            "name": record.name,
            "scope": record.scope,
            "active": record.active(),
            "expires_at": record.expires_at,
            "replaced_by": None,
        }

    # -- what key management asks the policy side -----------------------------

    def describe(self, key_id: str, scope: str) -> dict[str, Any] | None:
        return self._dict("describe_key", key_id, scope)

    def get_policy(self, key_id: str) -> dict[str, Any] | None:
        """A copy of the key's row, safe to edit; ``None`` with no hook, or if it failed."""
        return self._dict("get_policy", key_id)

    def set_policy(self, key_id: str, row: dict[str, Any], actor: str) -> dict[str, Any]:
        """Hand an edited row over. Raises a readable error; the caller shows it."""
        if self._hook is None:
            raise BadRequestError(
                "This server has no key policy to change.", code="invalid_request"
            )
        try:
            stored = self._hook.set_policy(key_id, copy.deepcopy(row), actor)
        except ValueError as exc:
            raise BadRequestError(str(exc), code="invalid_request", param="policy") from exc
        except StudioForgeError:
            raise
        except Exception as exc:
            log.error("the key policy hook could not save a policy", key_id=key_id, error=str(exc))
            raise StudioForgeError(
                "The policy could not be saved. The key itself is unchanged; the server log says "
                "why.",
                code="internal_error",
                status_code=500,
            ) from exc
        return dict(stored) if isinstance(stored, dict) else row

    def rotated(self, key_id: str) -> None:
        self._call("key_rotated", key_id, key_id)

    def continued(self, old_id: str, new_id: str) -> None:
        """A new key was made under the name of another one: the two are one principal."""
        self._call("key_rotated", old_id, new_id)

    def revoked(self, key_id: str) -> None:
        self._told.add(key_id)
        self._call("key_revoked", key_id)

    def notice_revoked(self, records: list[KeyRecord]) -> None:
        """Tell the hook about keys that were revoked without this process being asked."""
        if self._hook is None:
            return
        for record in records:
            if record.revoked and record.id not in self._told:
                self.revoked(record.id)

    # -- the safety ----------------------------------------------------------

    def _dict(self, method: str, *args: Any) -> dict[str, Any] | None:
        answer = self._call(method, *args)
        return copy.deepcopy(answer) if isinstance(answer, dict) else None

    def _call(self, method: str, *args: Any) -> Any:
        if self._hook is None:
            return None
        try:
            return getattr(self._hook, method)(*args)
        except Exception as exc:  # noqa: BLE001 - see the module docstring
            now = time.monotonic()
            if now - self._logged.get(method, -_LOG_EVERY_S) >= _LOG_EVERY_S:
                self._logged[method] = now
                log.warning("the key policy hook failed", call=method, error=str(exc))
            return None
