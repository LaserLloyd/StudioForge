"""The secrets StudioForge itself holds, in one place (D101).

API keys the server *issues* are hashed and live in the key table. This is about the few
values it has to *keep*: the token it shows Hugging Face, the two deprecated credentials
in ``config.yaml``, this machine's own admin key, and a GitHub token taken from the
environment. For each: what it is for, whether it is set, where it lives, whether it
worked the last time it was tried, and which of Set, Replace, Test and Remove the program
can do safely.

A value never leaves through here. :meth:`HeldSecrets.list` carries a fingerprint (the
form every config dump uses), a test says in words what the secret opens, and the one
value that is returned is a pairing PIN made a moment earlier at the caller's request.
What a test found is kept with the fingerprint of the value it was made with, so it
disappears when the secret changes.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

from studioforge.config import (
    CONFIG_EDIT_LOCK,
    HF_TOKEN_SECRET,
    Config,
    apply_live,
    apply_overrides,
    generate_pin,
    redact,
    remote_services,
)
from studioforge.errors import AuthError, BadRequestError
from studioforge.logging import get_logger
from studioforge.secret_store import SecretStore

__all__ = ["SECRET_NAMES", "HeldSecrets"]

log = get_logger(__name__)

HF_TOKEN = "hf.token"
MCP_PIN = "mcp.pin"
SERVER_KEY = "server.api_key"
CLI_KEY = "cli.key"
GITHUB = "github.token"
SECRET_NAMES: tuple[str, ...] = (HF_TOKEN, SERVER_KEY, MCP_PIN, CLI_KEY, GITHUB)

_GITHUB_ENV = ("GITHUB_TOKEN", "GH_TOKEN")
_TEST_TIMEOUT_S = 15.0


@dataclass(frozen=True)
class _Spec:
    title: str
    purpose: str
    can_set: bool = True
    can_remove: bool = True
    note: str = ""


_SPECS: dict[str, _Spec] = {
    HF_TOKEN: _Spec(
        "Hugging Face token",
        "Sent to Hugging Face to download gated and private models, and for higher limits.",
        note="Make a read token at https://huggingface.co/settings/tokens.",
    ),
    SERVER_KEY: _Spec(
        "Shared server key",
        "The old single key of this server. It gives full admin access.",
        note="Deprecated: give each program a key of its own, then remove this one.",
    ),
    MCP_PIN: _Spec(
        "MCP pairing PIN",
        "Eight digits that open this server's MCP tools with admin rights.",
        note="Deprecated: give agents an API key instead, then remove it.",
    ),
    CLI_KEY: _Spec(
        "This computer's own key",
        "The admin key the studioforge command, the tray and the watchdog hand-off use here.",
        can_remove=False,
        note="Made by the server and made again whenever it is missing.",
    ),
    GITHUB: _Spec(
        "GitHub token",
        "Sent to GitHub when checking for engine and app updates, for a higher request limit.",
        can_set=False,
        can_remove=False,
        note="Set GITHUB_TOKEN (or GH_TOKEN) in the environment StudioForge starts with, then "
        "restart it. The server cannot change its own environment.",
    ),
}


class HeldSecrets:
    """List, set, test and remove the secrets the server keeps. See the module docstring."""

    def __init__(
        self,
        config: Config,
        accounts: Any,
        db: Any,
        *,
        http: Callable[[], httpx.AsyncClient] | None = None,
    ) -> None:
        self.config = config
        self.accounts = accounts
        self.db = db
        self._http = http or (lambda: httpx.AsyncClient(timeout=_TEST_TIMEOUT_S))

    # -- reading -------------------------------------------------------------

    def _value(self, name: str) -> str | None:
        if name == HF_TOKEN:
            return self.config.hf.token or None
        if name == SERVER_KEY:
            return self.config.server.api_key or None
        if name == MCP_PIN:
            return self.config.mcp.pin or None
        if name == CLI_KEY:
            try:
                return self.accounts.local_cli_key_path.read_text(encoding="utf-8").strip() or None
            except (OSError, AttributeError):
                return None
        return next((os.environ[v] for v in _GITHUB_ENV if os.environ.get(v)), None)

    def _where(self, name: str) -> str:
        if name == CLI_KEY:
            return str(self.config.data_dir / "cli.key")
        if name == GITHUB:
            found = next((v for v in _GITHUB_ENV if os.environ.get(v)), _GITHUB_ENV[0])
            return f"environment variable {found}"
        if name == HF_TOKEN:
            with contextlib.suppress(Exception):
                store = SecretStore(self.config.data_dir)
                if store.backend == "keyring" and store.get(HF_TOKEN_SECRET):
                    return "the operating system's keyring"
        return str(self.config.config_path)

    def _tested(self, name: str, fingerprint: str | None) -> dict[str, Any] | None:
        try:
            row = json.loads(self.db.get_meta(f"held_secret:{name}") or "null")
        except Exception:  # noqa: BLE001 - a lost note is "never tested"
            return None
        if not isinstance(row, dict) or row.pop("fingerprint", None) != fingerprint:
            return None
        return row

    def describe(self, name: str) -> dict[str, Any]:
        spec = self._spec(name)
        value = self._value(name)
        fingerprint = redact(value)
        return {
            "name": name,
            "title": spec.title,
            "purpose": spec.purpose,
            "note": spec.note,
            "set": value is not None,
            "fingerprint": fingerprint,
            "where": self._where(name),
            "last_test": self._tested(name, fingerprint) if value is not None else None,
            "can": {
                "set": spec.can_set and value is None,
                "replace": spec.can_set and value is not None,
                "test": value is not None,
                "remove": spec.can_remove and value is not None,
            },
        }

    def list(self) -> list[dict[str, Any]]:
        return [self.describe(name) for name in SECRET_NAMES]

    @staticmethod
    def _spec(name: str) -> _Spec:
        spec = _SPECS.get(name)
        if spec is None:
            raise BadRequestError(
                f"There is no secret '{name}'. They are: {', '.join(SECRET_NAMES)}.",
                code="invalid_request",
                param="name",
            )
        return spec

    # -- changing --------------------------------------------------------------

    def _save(self, updates: dict[str, Any]) -> None:
        """The same path as every other setting: validate, write owner-only, apply live."""
        with CONFIG_EDIT_LOCK:
            updated = apply_overrides(self.config, updates, accounts=self.accounts)
            updated.save()
            apply_live(self.config, updated)
        if SERVER_KEY in updates:
            self.accounts.adopt_legacy_key(updated.server.api_key)

    def set(self, name: str, value: str | None = None) -> str | None:
        """Set or replace a secret. Returns a value only for a PIN generated here.

        ``cli.key`` and the PIN can be made by the server and need no ``value``.
        """
        spec = self._spec(name)
        if not spec.can_set:
            raise BadRequestError(f"{spec.title}: {spec.note}", code="invalid_request")
        if name == CLI_KEY:
            if value:
                raise BadRequestError(
                    "The server makes this key itself; leave the value out to get a new one.",
                    code="invalid_request",
                    param="value",
                )
            self.accounts.renew_local_cli_key()
            return None
        text = (value or "").strip()
        if name == MCP_PIN:
            made = None if text else generate_pin()
            text = text or str(made)
            if not (text.isascii() and text.isdigit() and len(text) >= 8):
                raise BadRequestError(
                    "The PIN must be at least eight digits.", code="invalid_request", param="value"
                )
            self._save({MCP_PIN: text, "mcp.pin_required": True})
            return made
        if not text or any(c.isspace() for c in text) or not text.isprintable():
            raise BadRequestError(
                "Give the secret as one line without spaces.", code="invalid_request", param="value"
            )
        self._save({name: text})
        return None

    def remove(self, name: str) -> None:
        """Forget a secret. The last way in to a server on the network is not removed."""
        spec = self._spec(name)
        if not spec.can_remove:
            raise BadRequestError(
                f"{spec.title} cannot be removed here. {spec.note}", code="invalid_request"
            )
        if name == MCP_PIN:
            # With pin_required on, an empty PIN is made anew at the next start.
            self._save({MCP_PIN: None, "mcp.pin_required": False})
            return
        if (
            name == SERVER_KEY
            and remote_services(self.config)
            and not self._has_other_admin_credential()
        ):
            raise BadRequestError(
                "This key is the only way to sign in, and the server is on the network: without "
                "it the server would refuse to start. Create an owner account or an admin key "
                "first.",
                code="auth_required_for_remote_bind",
            )
        self._save({name: None})

    def _has_other_admin_credential(self) -> bool:
        from studioforge.authkeys import RESERVED_KEY_NAMES

        return bool(
            self.accounts.has_owner()
            or any(
                k.active() and k.scope == "admin" and k.name not in RESERVED_KEY_NAMES
                for k in self.accounts.list_keys()
            )
        )

    # -- testing ---------------------------------------------------------------

    async def test(self, name: str) -> dict[str, Any]:
        """Try the secret where it is used, change nothing, and say what came of it.

        ``ok`` is ``None`` when the other side could not be asked: that says nothing
        about the secret.
        """
        self._spec(name)
        value = self._value(name)
        if value is None:
            return {"ok": False, "message": "It is not set.", "at": time.time()}
        if name == HF_TOKEN:
            ok, message = await self._test_huggingface(value)
        elif name == GITHUB:
            ok, message = await self._test_github(value)
        elif name == MCP_PIN:
            ok, message = self._test_pin()
        else:
            ok, message = self._test_own_key(name, value)
        result = {"ok": ok, "message": message, "at": time.time()}
        with contextlib.suppress(Exception):  # the answer matters more than the note of it
            self.db.set_meta(
                f"held_secret:{name}", json.dumps({**result, "fingerprint": redact(value)})
            )
        return result

    async def _get(self, url: str, value: str) -> httpx.Response | None:
        try:
            async with self._http() as client:
                return await client.get(url, headers={"Authorization": f"Bearer {value}"})
        except (httpx.HTTPError, ValueError) as exc:
            log.info("could not test a secret", host=httpx.URL(url).host, error=type(exc).__name__)
            return None

    async def _test_huggingface(self, value: str) -> tuple[bool | None, str]:
        from studioforge.core.hf_search import DEFAULT_HF_ENDPOINT

        reply = await self._get(f"{DEFAULT_HF_ENDPOINT}/api/whoami-v2", value)
        if reply is None:
            return None, "Hugging Face could not be reached, so the token was not checked."
        if reply.status_code in (401, 403):
            return False, "Hugging Face does not accept this token. Make a new one and replace it."
        if reply.status_code != 200:
            return None, f"Hugging Face answered {reply.status_code}; try again later."
        role = None
        with contextlib.suppress(Exception):
            role = reply.json()["auth"]["accessToken"]["role"]
        can = {
            "read": "It may read what your account may read.",
            "write": "It may also WRITE to your account, which StudioForge never needs: a read "
            "token is safer.",
        }.get(str(role), "")
        return True, f"It works. {can}".strip()

    async def _test_github(self, value: str) -> tuple[bool | None, str]:
        # Asking for the rate limit does not count against it.
        reply = await self._get("https://api.github.com/rate_limit", value)
        if reply is None:
            return None, "GitHub could not be reached, so the token was not checked."
        if reply.status_code in (401, 403):
            return False, "GitHub does not accept this token. Update checks fail until it is fixed."
        if reply.status_code != 200:
            return None, f"GitHub answered {reply.status_code}; try again later."
        with contextlib.suppress(Exception):
            core = reply.json()["resources"]["core"]
            return (
                True,
                f"It works: {int(core['remaining'])} of {int(core['limit'])} requests left.",
            )
        return True, "It works."

    def _test_pin(self) -> tuple[bool | None, str]:
        if not self.config.mcp.enabled:
            return False, "MCP is turned off, so the PIN opens nothing."
        return True, "It opens the MCP tools with admin rights, and nothing else."

    def _test_own_key(self, name: str, value: str) -> tuple[bool | None, str]:
        """Whether this server would accept its own key."""
        try:
            if name == SERVER_KEY:
                principal = self.accounts.authenticate_legacy(value)
            else:
                principal = self.accounts.authenticate(value, count=False)
        except AuthError as exc:
            return False, f"{exc.message} Replace it."
        if principal is None:
            return False, "This server does not know the key any more. Replace it."
        return True, "It works, with full admin access to this server."
