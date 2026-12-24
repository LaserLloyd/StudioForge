"""Network and access: the parts of that section that are not one row per setting.

The start-up warning (a server open to the network that nobody has to sign in to), and the
certificate's fingerprint. The controls themselves are rows in
:mod:`studioforge.gui.settings_map`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from studioforge.gui.tabs import GuiContext
from studioforge.gui.tabs import native as n
from studioforge.gui.tabs.widgets import is_remote_without_admin

#: What the API calls the three listeners, and what this panel calls them.
SERVICE_NAMES = {
    "the gateway": "this server",
    "the control panel": "the control panel",
    "the watchdog": "the watchdog",
}


def start_warning(ctx: GuiContext, open_accounts: Callable[[], Any]) -> bool:
    """Say that the server will refuse to start: open to the network, and no sign-in.

    ``True`` when there was something to say.
    """
    if not is_remote_without_admin(ctx):
        return False
    from studioforge.api.auth import remote_services

    where = " and ".join(
        f"{SERVICE_NAMES.get(str(name), str(name))} ({host})"
        for name, host in remote_services(ctx.config)
    )
    place = f"{where[:1].upper()}{where[1:]}"
    with n.Tag("div", cls="ui-callout ui-callout--danger", role="alert"):
        n.markup(n.icon_html("shield-alert"), tag="span", cls="sf-contents")
        with n.Tag("div", cls="sf-stack"):
            n.Tag("strong", "The server will refuse to start", cls="ui-callout__title")
            n.Tag(
                "span",
                f"{place} would be open to your network, but there is no owner account or "
                "admin key, so anyone on the network could run this server. Create one first, or "
                "set Who can reach it back to Only this computer.",
            )
            with n.Tag("div", cls="sf-actions"):
                n.button("Create an account or key", open_accounts, icon="key")
    return True


def fingerprint_lines(ctx: GuiContext) -> None:
    """The certificate in use, to compare with what a browser shows."""
    from studioforge.gui.tabs.native import note
    from studioforge.tlsutil import describe_tls

    info = describe_tls(ctx.config)
    if info.get("mode") == "off":
        note("HTTPS is off. What travels over your network is not encrypted.")
        return
    fingerprint = info.get("fingerprint_sha256")
    if not fingerprint:
        note(
            "There is no certificate yet. It is made the first time the server starts with "
            "this setting."
        )
        return
    n.copy_field(str(fingerprint), label="Certificate fingerprint (SHA-256)")
    if info.get("not_after"):
        note(f"Valid until {info['not_after']}.")
    note("Compare it with what your browser shows before you trust a certificate made here.")


__all__ = ["SERVICE_NAMES", "fingerprint_lines", "start_warning"]
