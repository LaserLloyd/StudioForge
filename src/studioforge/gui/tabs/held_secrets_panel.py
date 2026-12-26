"""The "Secrets this server holds" card of the Keys page (D101).

One line per secret of :class:`studioforge.core.held_secrets.HeldSecrets`: what it is for,
set or not, where it lives, how the last test went, and the buttons that make sense for
it. A value is typed into a password field and goes straight to the store; none is ever
drawn, except a pairing PIN the server has just made, once.
"""

from __future__ import annotations

from typing import Any

from nicegui import ui

from studioforge.gui.tabs import (
    GuiContext,
    audit_panel,
    notify_error,
    require_local_admin,
    run_blocking,
)
from studioforge.gui.tabs import native as n
from studioforge.gui.tabs.widgets import confirm, fmt_ts, one_time_secret_dialog

#: The server can make these itself, so Set and Replace offer that instead of a field.
_MADE_HERE = {"mcp.pin", "cli.key"}


async def set_secret(ctx: GuiContext, name: str, value: str | None) -> str | None:
    require_local_admin(ctx, "set a secret", name, audit=False)
    made: str | None = await run_blocking(ctx.api_state.held_secrets.set, name, value)
    audit_panel(ctx, "panel.secret.set", name)
    return made


async def remove_secret(ctx: GuiContext, name: str) -> None:
    require_local_admin(ctx, "remove a secret", name, audit=False)
    await run_blocking(ctx.api_state.held_secrets.remove, name)
    audit_panel(ctx, "panel.secret.remove", name)


async def test_secret(ctx: GuiContext, name: str) -> dict[str, Any]:
    require_local_admin(ctx, "test a secret", name, audit=False)
    result: dict[str, Any] = await ctx.api_state.held_secrets.test(name)
    audit_panel(ctx, "panel.secret.test", name, result="error" if result["ok"] is False else "ok")
    return result


test_secret.__test__ = False  # type: ignore[attr-defined]  # not a pytest test


def status_text(row: dict[str, Any]) -> tuple[str, str, str]:
    """``(icon, class, text)`` for one secret's state."""
    if not row["set"]:
        return "key", "", "Not set"
    last = row["last_test"]
    if not last:
        return "info", "", "Set, not tested yet"
    when = fmt_ts(last["at"])
    if last["ok"] is None:
        return "info", "", f"Set. {when}: {last['message']}"
    if last["ok"]:
        return "circle-check", "sf-good", f"Tested {when}. {last['message']}"
    return "circle-x", "sf-bad", f"Tested {when}. {last['message']}"


def _set_dialog(ctx: GuiContext, row: dict[str, Any], refresh: Any) -> None:
    name, made_here = row["name"], row["name"] in _MADE_HERE
    verb = "Replace" if row["set"] else "Set"
    with ui.dialog() as dialog, ui.card().classes("min-w-[min(24rem,95vw)] max-w-[34rem]"):
        ui.label(f"{verb}: {row['title']}").classes("font-medium")
        ui.label(row["purpose"]).classes("text-sm opacity-80")
        field = None
        if made_here:
            ui.label("The server makes a new one. The old one stops working at once.").classes(
                "text-sm"
            )
        else:
            field = ui.input("New value", password=True).props(
                'dense outlined autocomplete="new-password"'
            )
        if row["note"]:
            ui.label(row["note"]).classes("text-xs opacity-70")

        async def save() -> None:
            value = field.value if field is not None else None
            if field is not None:
                field.set_value("")
            try:
                made = await set_secret(ctx, name, value)
            except Exception as exc:  # noqa: BLE001
                notify_error(exc, what=f"{verb.lower()} {name}")
                return
            dialog.close()
            if made:
                one_time_secret_dialog(
                    f"New {row['title']}", made, hint="Give it to the MCP clients that pair by PIN."
                )
            else:
                ui.notify(f"{row['title']} saved. Use Test to try it.", type="positive")
            refresh()

        if field is not None:
            field.on("keydown.enter", save)
        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Cancel", on_click=dialog.close).props("flat")
            ui.button("Make a new one" if made_here else "Save", on_click=save).props(
                "color=primary"
            )
    dialog.open()


def _secret_line(ctx: GuiContext, row: dict[str, Any], refresh: Any) -> None:
    name, title, can = row["name"], row["title"], row["can"]
    icon, kind, text = status_text(row)

    async def run_test() -> None:
        try:
            result = await test_secret(ctx, name)
        except Exception as exc:  # noqa: BLE001
            notify_error(exc, what=f"test {name}")
            return
        colour = {True: "positive", False: "negative", None: "warning"}[result["ok"]]
        ui.notify(f"{title}: {result['message']}", type=colour, multi_line=True)
        refresh()

    async def ask_remove() -> None:
        body = f"{row['purpose']} Whatever uses it stops working. {row['note']}"
        if not await confirm(f"Remove the {title}?", body, action="Remove"):
            return
        try:
            await remove_secret(ctx, name)
        except Exception as exc:  # noqa: BLE001
            notify_error(exc, what=f"remove {name}")
            return
        ui.notify(f"{title} removed.", type="positive")
        refresh()

    with n.Tag("details", cls="sf-item"):
        with n.Tag("summary"):
            n.markup(n.icon_html(icon), tag="span", cls=f"sf-ico {kind}".strip())
            with n.Tag("div", cls="sf-row__text"):
                n.Tag("strong", title, title=name)
                n.note(text)
        with n.Tag("div", cls="sf-item__body sf-stack"):
            n.note(row["purpose"])
            if row["note"]:
                n.note(row["note"])
            n.note(f"Kept in: {row['where']}")
            with n.actions():
                for label, wanted, action in (
                    ("Set", can["set"], lambda: _set_dialog(ctx, row, refresh)),
                    ("Replace", can["replace"], lambda: _set_dialog(ctx, row, refresh)),
                    ("Test", can["test"], run_test),
                    ("Remove", can["remove"], ask_remove),
                ):
                    if wanted:
                        variant = "danger" if label == "Remove" else ""
                        n.button(label, action, variant=variant, label=f"{label} {title}")


def held_secrets_card(ctx: GuiContext, refresh: Any) -> None:
    held = getattr(ctx.api_state, "held_secrets", None)
    if held is None:
        return
    with n.group(
        "Secrets this server holds",
        "Not the keys above, which it only recognises: these it has to keep. Their values are "
        "never shown. The files are readable by your account only.",
    ):
        for row in held.list():
            _secret_line(ctx, row, refresh)
