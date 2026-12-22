# SPDX-License-Identifier: MIT-0
"""The small interface between key management and the broker's policy.

See ``docs/contracts/broker/KEY-POLICY-HOOK.md``. Only a key's public id crosses here, never a
token or its hash.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Protocol

from studioforge.broker.model import CLASS_NAMES, Caller
from studioforge.broker.policy import PolicyBook


class KeyDirectory(Protocol):
    """What the broker asks of key management."""

    def key_info(self, key_id: str) -> Mapping[str, Any] | None:
        """``{"name", "scope", "active", "expires_at", "replaced_by"}``, or ``None``."""


class KeyPolicyHook:
    """What key management calls. Unknown ids are answered, not refused (``set_policy`` excepted).

    ``changed(actor, target, old, new)`` is told of each change, ``revoked(actor)`` of a key whose
    waiting requests should go.
    """

    def __init__(
        self,
        policy: PolicyBook,
        keys: KeyDirectory,
        *,
        changed: Callable[[str, str, Any, Any], None],
        revoked: Callable[[str], None],
    ) -> None:
        self._policy = policy
        self._keys = keys
        self._changed = changed
        self._revoked = revoked

    def describe_key(self, key_id: str, scope: str) -> dict[str, Any]:
        """For one row of a Keys page."""
        caller = Caller(f"key:{key_id}", scope)  # type: ignore[arg-type]
        row = self._policy.key(key_id)
        names = self._policy.tenants_of(caller) if row else sorted(self._policy.tenants)
        tenants = [
            {
                "name": name,
                "default_priority": max(
                    self._policy.tenant(name).default_priority, self._policy.ceiling(caller, name)
                ),
                "priority_ceiling": self._policy.ceiling(caller, name),
            }
            for name in names
        ]
        return {
            "stored": row is not None,
            "tenants": tenants,
            "default_tenant": row.default_tenant if row else None,
            "priority_ceiling": row.priority_ceiling if row else None,
            "model_rules": len(row.model_rules) if row else 0,
            "summary": _summary(scope, row is not None, tenants),
        }

    def get_policy(self, key_id: str) -> dict[str, Any] | None:
        return self._policy.key_document(key_id)

    def set_policy(self, key_id: str, row: Mapping[str, Any], actor: str) -> dict[str, Any]:
        """``ValueError`` with a plain message when the row or the key is wrong."""
        if self._keys.key_info(key_id) is None:
            raise ValueError(f"there is no key with the id {key_id}")
        old = self._policy.key_document(key_id)
        self._policy.set_key(key_id, row)
        new = self._policy.key_document(key_id)
        self._changed(actor, f"keys/{key_id}", old, new)
        assert new is not None
        return new

    def key_rotated(self, old_id: str, new_id: str) -> None:
        """A new secret for the same id (this server's rotation) moves nothing."""
        if old_id == new_id:
            return
        self._policy.key_rotated(old_id, new_id)
        self._changed("broker", f"keys/{new_id}", {"continues": None}, {"continues": old_id})

    def key_revoked(self, key_id: str) -> None:
        """Revoked for good, and perhaps told before. Not called for a key that only expired."""
        old = self._policy.key_document(key_id)
        self._policy.key_revoked(key_id)
        if old is not None:
            self._changed("broker", f"keys/{key_id}", old, None)
        heirs = [new for new, before in self._policy.rotations.items() if before == key_id]
        live = [h for h in heirs if (self._keys.key_info(h) or {}).get("active")]
        if not live:
            self._revoked(f"key:{key_id}")


def _summary(scope: str, stored: bool, tenants: list[dict[str, Any]]) -> str:
    if scope == "read":
        return "May only look."
    if not stored:
        return "May act as any tenant, within that tenant's ceiling."
    best = min((t["priority_ceiling"] for t in tenants), default=3)
    names = ", ".join(t["name"] for t in tenants)
    return f"May act as {names}; at best class {best} ({CLASS_NAMES[best]})."
