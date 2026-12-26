"""The parts of the Settings tab that are not one row per setting.

Each builder draws one :class:`studioforge.gui.settings_map.Panel`: the addresses to copy,
the installed engines, the live log, the buttons for when something is stuck. A builder
takes the open page (its context, its form, and a way to another part of Settings) and
draws into the current slot. The page puts the heading above it and builds it the first
time its section is opened, so a section nobody opens costs nothing.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Final

from nicegui import ui

from studioforge import __version__
from studioforge.gui import settings_map as smap
from studioforge.gui import state as st
from studioforge.gui.tabs import (
    GuiContext,
    error_text,
    notify_error,
    run_blocking,
    viewer_may_change_box,
)
from studioforge.gui.tabs import native as n
from studioforge.gui.tabs.native import actions, box, fold, note
from studioforge.gui.tabs.settings_form import Field
from studioforge.gui.tabs.widgets import confirm, copy_to_clipboard
from studioforge.logging import get_logger

if TYPE_CHECKING:
    from studioforge.gui.tabs.settings_page import SettingsPage

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Small parts
# ---------------------------------------------------------------------------


def code(text: str, *, name: str, copied: str | None = None) -> None:
    """A block of text to paste somewhere. ``copied`` is what Copy takes, if not the same."""
    with n.Tag("div", cls="ui-codeblock"):
        with n.Tag("div", cls="ui-codeblock__bar"):
            n.Tag("span", name)
            if copied is None or copied == text:
                n.Tag("button", "Copy", cls="ui-codeblock__button", type="button")
            else:
                button = n.Tag("button", "Copy", cls="ui-codeblock__button", type="button")
                button._props["data-ui-copy"] = "off"
                button._props["aria-label"] = f"Copy {name} with the real values"
                button.on("click", lambda: copy_to_clipboard(copied, what=f"Copied {name}"))
        n.markup(n.esc(text), tag="pre")


def facts(rows: list[tuple[str, str, bool]]) -> None:
    """Names and values, with a copy button where ``True``."""
    with n.Tag("dl", cls="sf-facts"):
        for name, value, can_copy in rows:
            n.Tag("dt", name)
            with n.Tag("dd"):
                n.Tag("span", value, cls="sf-mono")
                if can_copy:
                    n.button(
                        "",
                        lambda value=value, name=name: copy_to_clipboard(
                            value, what=f"Copied: {name.lower()}"
                        ),
                        variant="ghost",
                        icon="copy",
                        label=f"Copy: {name}",
                    )


def lock(control: Any, *, unless: bool) -> Any:
    """Disable a control the viewer may not use. The page's banner says why."""
    if not unless:
        control.disable()
    return control


async def _nothing() -> None:
    return None


# ---------------------------------------------------------------------------
# Connect apps
# ---------------------------------------------------------------------------


def address(page: SettingsPage) -> None:
    from studioforge.gui.tabs import overview

    rows = overview.base_urls(page.ctx)
    first, others = rows[0], rows[1:]
    n.copy_field(first["url"], label="Address for your programs")
    if others:
        with fold("Other addresses", names=", ".join(r["label"] for r in others if r["label"])):
            for row in others:
                if row["label"]:
                    note(row["label"])
                n.copy_field(row["url"], label=f"Address: {row['label'] or row['url']}")


def snippets(page: SettingsPage) -> None:
    from studioforge.core.integrations import KEY_PLACEHOLDER
    from studioforge.gui.tabs import integrations as it

    ctx = page.ctx
    chosen: dict[str, Any] = {"key": it.ANY_KEY, "model": None}
    keys = it.key_choices(ctx)
    models = it.library_model_ids(ctx)
    if models:
        chosen["model"] = models[0]

    def choose(**changes: Any) -> None:
        chosen.update(changes)
        draw()

    with n.Tag("div", cls="sf-choices"):
        with n.Tag("label", cls="sf-field"):
            n.Tag("span", "Which key will it use?")
            names = {it.ANY_KEY: "Any key", **{key: key for key in keys}}
            n.select(names, it.ANY_KEY, on_change=lambda value: choose(key=value))
        if models:
            with n.Tag("label", cls="sf-field"):
                n.Tag("span", "Model in the example")
                n.select(
                    {model: model for model in models},
                    str(chosen["model"]),
                    on_change=lambda value: choose(model=value),
                )
    holder = n.Tag("div", cls="sf-stack")

    def draw() -> None:
        texts = it.snippet_set(ctx, chosen["key"], chosen["model"])
        for name, _title in it.SNIPPET_TITLES:
            blocks[name].set_content(n.esc(texts[name]))

    blocks: dict[str, Any] = {}
    start = it.snippet_set(ctx, chosen["key"], chosen["model"])
    with holder:
        with n.Tag("div", cls="sf-folds"):
            for name, title in it.SNIPPET_TITLES:
                with fold(title), n.Tag("div", cls="ui-codeblock"):
                    with n.Tag("div", cls="ui-codeblock__bar"):
                        n.Tag("span", title)
                        n.Tag("button", "Copy", cls="ui-codeblock__button", type="button")
                    blocks[name] = n.markup(n.esc(start[name]), tag="pre")
        note(
            "For an agent, make a key of its own instead of sharing your password. A key that "
            "can look cannot change anything; one that can use models may load them; only an "
            "admin key may delete models or change settings."
        )
        note(
            "The text never holds a real key: put yours where the placeholder is."
            if keys
            else f"There are no keys yet, so {KEY_PLACEHOLDER} stands in for one. While nobody has "
            "to sign in, programs on this computer can use any text."
        )
        with actions():
            n.button("Make a key", lambda: page.show("panel-accounts"), icon="plus")


def openclaw(page: SettingsPage) -> None:
    from studioforge.gui.tabs import server

    ctx = page.ctx
    trusted = viewer_may_change_box(ctx)
    revealed = {"on": False}
    if trusted:
        with n.Tag("label", cls="sf-check"):
            n.switch(False, on_change=lambda value: reveal(value))
            n.Tag("span", "Show keys and PINs here")
        note("Copy always takes the real values, even while they are hidden here.")
    else:
        note(
            "Keys and PINs are hidden, because you are on another computer and nobody has to "
            "sign in. Read them on the server itself."
        )
    body = n.Tag("div", cls="sf-stack")

    async def load() -> None:
        try:
            payload = await server.openclaw_payload(ctx)
        except Exception as exc:  # noqa: BLE001 - said in place
            body.clear()
            with body:
                note(f"This could not be put together: {error_text(exc)}", cls="sf-bad")
            return
        secrets = [ctx.config.server.api_key, ctx.config.mcp.pin, ctx.config.hf.token]
        blocks = list(server.snippets(payload))
        pin = payload.get("mcp_pin")
        if pin:
            url = (payload.get("companion_config") or {}).get("server.url", "")
            blocks.append(
                ("Pair the companion (sfctl)", f"sfctl servers add rig {url} --api-key {pin}")
            )
        body.clear()
        with body:
            for title, text in blocks:
                masked = st.mask_secrets(text, secrets)
                shown = text if trusted and revealed["on"] else masked
                code(shown, name=title, copied=text if trusted else masked)

    async def reveal(value: bool) -> None:
        revealed["on"] = bool(value)
        await load()

    ui.timer(0.05, load, once=True)


# ---------------------------------------------------------------------------
# Network and access
# ---------------------------------------------------------------------------


def start_warning(page: SettingsPage) -> None:
    from studioforge.gui.tabs import serving

    holder = n.Tag("div", cls="sf-stack")

    def draw(_keys: Any = None) -> None:
        holder.clear()
        with holder:
            serving.start_warning(page.ctx, lambda: page.show("panel-accounts"))

    draw()
    page.form.on_saved.append(draw)


def fingerprint(page: SettingsPage) -> None:
    from studioforge.gui.tabs import serving

    with box():
        serving.fingerprint_lines(page.ctx)


def reachable(page: SettingsPage) -> None:
    from studioforge.gui.tabs import setup

    try:
        rows = setup._endpoints(page.ctx)
    except Exception as exc:  # noqa: BLE001 - interface enumeration can fail
        log.debug("could not list addresses", error=str(exc))
        rows = []
    if not rows:
        note("This computer's addresses could not be read.")
        return
    with box():
        for row in rows:
            words = str(row.get("label") or row.get("kind") or "Address")
            if row.get("kind") == "bound":
                local = str(row.get("ip")) in ("127.0.0.1", "::1", "localhost")
                words = "Only on this computer" if local else "The one address it listens on"
            note(words)
            n.copy_field(str(row["url"]), label=f"Address: {words}")


# ---------------------------------------------------------------------------
# Accounts and keys
# ---------------------------------------------------------------------------


def accounts(page: SettingsPage) -> None:
    from studioforge.gui.tabs import users_keys

    users_keys.render(page.ctx)


#: What stops working when a stored secret goes, asked before it does.
CLEAR_CONFIRM: Final[Mapping[str, tuple[str, str, str]]] = {
    "server.api_key": (
        "Clear the shared API key?",
        "Every program that sends this key stops working at once, and anyone signed in here "
        "with it is signed out. Keys listed under Accounts and keys go on working. If it is the "
        "only sign-in there is, other computers can then use this server without one, and the "
        "server will not start again while it is open to your network.",
        "Clear the key",
    ),
    "hf.token": (
        "Clear the Hugging Face token?",
        "Models that ask you to sign in can no longer be downloaded. The token is not shown "
        "again, so to undo this you need a copy of it or a new one.",
        "Clear the token",
    ),
    "notices.webhook_url": (
        "Stop sending notices to this address?",
        "Notices stay on the Status page. The address is not shown again.",
        "Clear the address",
    ),
}

NEW_PIN_CONFIRM: Final = (
    "Make a new PIN?",
    "The old PIN stops working at once. Every agent that paired with it has to pair again with "
    "the new one, and so does anything that uses it with the watchdog.",
    "Make a new PIN",
)

UNSET_NOTES: Final[Mapping[str, str]] = {
    "server.api_key": "Not set.",
    "mcp.pin": "Not set.",
    "hf.token": "Not set. Public models still download.",
    "notices.webhook_url": "Not set. Notices stay on the Status page.",
}

#: Secrets the owner has to be able to read back: agents and tools are given them by hand.
SHOWABLE: Final = frozenset({"server.api_key", "mcp.pin"})


def secret_tools(page: SettingsPage, field: Field) -> None:
    """Under a secret's field: whether there is one, Show, Copy, a new one, and Clear."""
    ctx, key, name = page.ctx, field.key, field.row.label
    may_change = viewer_may_change_box(ctx)
    section, _, leaf = key.partition(".")
    shown = {"on": False}

    def value() -> str:
        return str(getattr(getattr(ctx.config, section), leaf) or "")

    with n.Tag("div", cls="sf-secret"):
        state = n.Tag("span", cls="sf-secret__state")

        def paint(_keys: Any = None) -> None:
            current = value()
            if not current:
                shown["on"] = False
                state.set_text(UNSET_NOTES[key])
            elif shown["on"]:
                state.set_text(current)
            else:
                state.set_text(f"Set: {st.secret_state_text(current)}")
            for button in only_when_set:
                button.set_visibility(bool(current))

        only_when_set: list[Any] = []

        def toggle() -> None:
            # Checked again here: a hidden button is one message away from being pressed.
            if viewer_may_change_box(ctx):
                shown["on"] = not shown["on"]
                paint()

        def copy() -> None:
            if viewer_may_change_box(ctx):
                copy_to_clipboard(value(), what=f"Copied: {field.row.label.lower()}")

        async def clear() -> None:
            title, body, action = CLEAR_CONFIRM[key]
            if not await confirm(title, body, action=action):
                return
            try:
                await page.form.save_key(key, None)
            except Exception as exc:  # noqa: BLE001
                notify_error(exc, what=field.row.label)
                return
            page.form.say(field, "saved", "Cleared")

        async def renew() -> None:
            from studioforge.config import generate_pin

            title, body, action = NEW_PIN_CONFIRM
            if not await confirm(title, body, action=action, colour="primary"):
                return
            try:
                await page.form.save_key(key, generate_pin())
            except Exception as exc:  # noqa: BLE001
                notify_error(exc, what="new PIN")
                return
            page.form.say(field, "saved", "New PIN saved")

        if key in SHOWABLE and may_change:
            only_when_set.append(
                n.button("Show", toggle, variant="ghost", icon="eye", label=f"Show: {name}")
            )
            only_when_set.append(
                n.button("Copy", copy, variant="ghost", icon="copy", label=f"Copy: {name}")
            )
        if key == "mcp.pin":
            lock(
                n.button("Make a new PIN", renew, variant="ghost", icon="refresh-cw"),
                unless=may_change,
            )
        else:
            only_when_set.append(
                lock(
                    n.button("Clear", clear, variant="ghost", icon="x", label=f"Clear: {name}"),
                    unless=may_change,
                )
            )
        paint()
    page.form.on_saved.append(paint)


# ---------------------------------------------------------------------------
# Models and memory
# ---------------------------------------------------------------------------


def library(page: SettingsPage) -> None:
    from studioforge.config import detect_model_dir
    from studioforge.gui.tabs import setup

    ctx = page.ctx
    may_change = viewer_may_change_box(ctx)
    with box():
        status = note()

        async def look(_keys: Any = None) -> None:
            exists, count = await run_blocking(setup._library_facts, ctx.config.models.dir)
            disk = await run_blocking(lambda: setup._safe(lambda: setup._disk_report(ctx), None))
            status.set_text(library_text(ctx, exists=exists, count=count, disk=disk))

        def look_soon() -> None:
            ui.timer(0.01, look, once=True)

        async def detect() -> None:
            found = await run_blocking(detect_model_dir)
            now = str(ctx.config.models.dir or "")
            if not found or str(found) == now:
                ui.notify(
                    st.lmstudio_detection_note(found, ctx.config.models.dir),
                    type="info" if found else "warning",
                    multi_line=True,
                )
                return
            if now and not await confirm(
                "Use the LM Studio folder?",
                f"Your model folder changes from {now} to {found}. No file is moved.",
                action="Use this folder",
                colour="primary",
            ):
                return
            try:
                await page.form.save_key("models.dir", str(found))
            except Exception as exc:  # noqa: BLE001
                notify_error(exc, what="model folder")
                return
            field = page.form.fields.get("models.dir")
            if field is not None:
                page.form.say(field, "saved")
            ui.notify(f"Model folder: {found}", type="positive", multi_line=True)

        with actions():
            n.button(
                "Read the folders again",
                lambda: setup._rescan(ctx, look_soon),
                icon="refresh-cw",
            )
            lock(n.button("Find the LM Studio folder", detect, icon="search"), unless=may_change)
            n.button(
                "Where it looks",
                lambda: setup._show_candidates(ctx, looked),
                variant="ghost",
                icon="list",
            )
        looked = note(cls="sf-pre")

        def saved(keys: list[str]) -> None:
            if {"models.dir", "models.extra_dirs"} & set(keys):
                with status:
                    look_soon()

    ui.timer(0.05, look, once=True)
    page.form.on_saved.append(saved)


def library_text(
    ctx: GuiContext, *, exists: bool, count: int, disk: Mapping[str, Any] | None
) -> str:
    """ "128 model files here. 412 GiB free." """
    if not ctx.config.models.dir:
        return "No model folder yet. Type one above, or find the one LM Studio uses."
    if not exists:
        return "That folder does not exist yet. The first download makes it."
    from studioforge.gui.tabs.setup import GGUF_COUNT_LIMIT

    many = f"{count} or more" if count >= GGUF_COUNT_LIMIT else str(count)
    text = f"{many} model file{'' if count == 1 else 's'} in this folder."
    line = st.disk_line(disk)
    return f"{text} {line}." if line else text


# ---------------------------------------------------------------------------
# Graphics cards
# ---------------------------------------------------------------------------


def cards(page: SettingsPage) -> None:
    """A switch and a reserve for every card, saved as the two lists the planner reads."""
    from studioforge.gui.tabs import setup

    ctx, form = page.ctx, page.form
    holder = n.Tag("div", cls="sf-stack")

    def draw() -> None:
        typed = {f.key: str(f.raw) for f in form.dirty if f.key.startswith(CARD_KEYS)}
        for key in [key for key in form.fields if key.startswith(CARD_KEYS)]:
            del form.fields[key]
        holder.clear()
        gpus = setup._safe(lambda: list(ctx.probe.list_gpus()) if ctx.probe else [], [])
        holders = setup._safe(lambda: setup._holder_dicts(ctx), [])
        rows = st.gpu_setup_rows(gpus, holders=holders)
        form.section = "gpus"
        with holder:
            if not rows:
                with box():
                    note(
                        "No graphics card was found, so no model can load. Check that the driver "
                        "is installed and that nvidia-smi lists the card, then look again."
                    )
            for row in rows:
                _card(page, row)
            with actions():
                n.button("Look for cards again", look, icon="refresh-cw")
                driver = setup._safe(lambda: ctx.probe.driver_version(), None)
                if driver:
                    note(f"Driver {driver}")
        form.retype(typed)

    async def look() -> None:
        await setup._reprobe_gpus(ctx)
        draw()

    draw()


CARD_KEYS: Final = ("planner.excluded_devices.", "planner.reserved_mb.")


def _card(page: SettingsPage, row: Any) -> None:
    form, index = page.form, int(row.index)

    def excluded() -> list[int]:
        return [int(i) for i in form.saved_value("planner.excluded_devices") or []]

    def write(use: bool) -> dict[str, Any]:
        rest = [i for i in excluded() if i != index]
        return {"planner.excluded_devices": sorted(rest if use else [*rest, index])}

    size = f"{row.total_bytes / 1024**3:.0f} GiB, {row.free_bytes / 1024**3:.1f} GiB free"
    with n.Tag("div", cls="ui-settings"):
        with n.Tag("div", cls="sf-cardhead"):
            n.Tag("strong", str(row.name))
            n.Tag("span", f"Card {index} · {size}", cls="sf-note")
        form.place(
            Field(
                row=smap.Row(
                    f"planner.excluded_devices.{index}",
                    "Let models use this card",
                    "A card set on one model still wins.",
                    keywords="excluded devices never place models here gpu",
                ),
                kind="bool",
                saved=True,
                save_mode="now",
                read_own=lambda: index not in excluded(),
                write_own=write,
            )
        )
        form.place(
            Field(
                row=smap.Row(
                    f"planner.reserved_mb.{index}",
                    "Memory to leave alone",
                    "Kept free for another program, such as ComfyUI.",
                    unit="MiB",
                    keywords="reserve mib reserved vram neighbour",
                    empty="None",
                ),
                kind="int",
                saved="",
                limits={"ge": 0},
                nullable=True,
            )
        )


def holders(page: SettingsPage) -> None:
    from studioforge.gui.tabs import dashboard

    with box():
        dashboard.holders_list(page.ctx)


def leases(page: SettingsPage) -> None:
    from studioforge.gui.tabs import dashboard

    def saved() -> None:
        page.form.reread()
        page.form.changed_elsewhere(["broker.mode"])

    with box():
        dashboard.placement_panels(page.ctx, shown=lambda: page.current == "gpus", on_saved=saved)


def affinity(page: SettingsPage) -> None:
    form = page.form
    table = form.saved_value("planner.quant_affinity") or {}
    if not table:
        note("No rules. Every card takes every kind of model file.")
        return
    with n.Tag("div", cls="ui-settings"):
        for family, rule in sorted(table.items()):
            newest = rule.get("min_compute_capability", "0.0")
            row = smap.Row(
                f"planner.quant_affinity.{family}.mode",
                f"{str(family).upper()} model files",
                f"Fastest on cards with compute capability {newest} or newer.",
                options={
                    "prefer": "Prefer the fast cards",
                    "require": "Only use the fast cards",
                },
                keywords="quant affinity prefer require",
            )
            form.place(
                Field(row=row, kind="select", saved="", options=("prefer", "require"))
            ).save_mode = "now"
    with fold("What this does"):
        note(st.QUANT_AFFINITY_NOTE)


# ---------------------------------------------------------------------------
# Engines
# ---------------------------------------------------------------------------


def engine_library(page: SettingsPage) -> None:
    from studioforge.gui.tabs import engines

    page.refresh_engines = engines.library_panel(page.ctx)
    if page.refresh_engines is None:
        note("The list of engines is not available on this server.")


def engine_install(page: SettingsPage) -> None:
    from studioforge.gui.tabs import setup

    async def changed() -> None:
        if page.refresh_engines is not None:
            await page.refresh_engines()

    setup.engine_card(page.ctx, changed)


def engine_restart(page: SettingsPage) -> None:
    from studioforge.gui.tabs import dashboard

    with box():
        note(
            "Loads every model again on the engine that is the default now. Replies being "
            "written are cut off; the server, downloads and this panel keep going."
        )
        with actions():
            lock(
                n.button(
                    "Restart engines",
                    lambda: dashboard.restart_engines_dialog(page.ctx, _nothing),
                    icon="refresh-cw",
                ),
                unless=viewer_may_change_box(page.ctx),
            )


def capabilities(page: SettingsPage) -> None:
    from studioforge.gui.tabs import server

    with box():
        server.engine_panels(page.ctx)


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------


def disk(page: SettingsPage) -> None:
    from studioforge.gui.tabs import setup

    with box():
        line = note("Reading…")

        async def look() -> None:
            report = await run_blocking(
                lambda: setup._safe(lambda: setup._disk_report(page.ctx), None)
            )
            text = st.disk_line(report)
            line.set_text(text or "Set a model folder first: its drive is where downloads go.")
            if text and st.disk_is_low(report):
                line.classes("sf-bad")

        ui.timer(0.05, look, once=True)


def protocol(page: SettingsPage) -> None:
    from studioforge.gui.tabs import server

    with box():
        server.protocol_body(page.ctx)


# ---------------------------------------------------------------------------
# Notices and logs
# ---------------------------------------------------------------------------


def logs(page: SettingsPage) -> None:
    from studioforge.gui.tabs import logs as logs_tab

    logs_tab.render(page.ctx)


def metrics(page: SettingsPage) -> None:
    from studioforge.gui.tabs import logs as logs_tab

    logs_tab.metrics_panel(page.ctx)


# ---------------------------------------------------------------------------
# Start-up and recovery
# ---------------------------------------------------------------------------


def autostart(page: SettingsPage) -> None:
    from studioforge.gui.tabs import setup

    ctx = page.ctx
    windows = os.name == "nt"
    with box():
        state = note()
        with actions():
            on = n.button("Start it by itself", lambda: change(True), variant="primary")
            off = n.button("Stop starting it by itself", lambda: change(False))
        for control in (on, off):
            lock(control, unless=viewer_may_change_box(ctx))
        note(
            "Uses a hidden entry in your own Startup folder. It needs no administrator rights."
            if windows
            else "Uses a systemd unit for your own user. The units for a server without a desktop "
            "are in the deploy folder."
        )

        def paint() -> None:
            enabled, how = setup._autostart_facts(ctx.config)
            state.set_text(
                (
                    "StudioForge starts when you sign in to this computer"
                    if enabled
                    else "Off: you start StudioForge yourself"
                )
                + (f" ({how})." if how and enabled else ".")
            )
            on.set_visibility(not enabled)
            off.set_visibility(enabled)

        async def change(enable: bool) -> None:
            await setup._set_autostart(ctx, enable, paint)

        paint()


def stuck(page: SettingsPage) -> None:
    from studioforge.gui.tabs import dashboard

    ctx = page.ctx
    with box():
        note(
            "Start with the first one. Unloading frees every card; the next request loads its "
            "model again. A restart also cuts off every program for a few seconds."
        )

        def unload_all() -> None:
            loaded = [i.model_id for i in ctx.supervisor.list()] if ctx.supervisor else []
            dashboard._unload_all_dialog(ctx, loaded, _nothing)

        with actions():
            n.button("Unload all models", unload_all, icon="eraser")
            n.button("Restart engines", lambda: page.show("panel-engine-restart"), icon="zap")
            n.button("Restart the server", page.restart_server, variant="danger", icon="power")


# ---------------------------------------------------------------------------
# Appearance
# ---------------------------------------------------------------------------


def _setting(label: str, help_: str, control: str, for_id: str) -> None:
    n.markup(
        f'<div class="ui-setting"><div class="ui-setting__text"><div class="ui-setting__label">'
        f'<label for="{for_id}">{n.esc(label)}</label></div>'
        f'<p class="ui-setting__desc">{n.esc(help_)}</p></div>'
        f'<div class="ui-setting__control">{control}</div></div>',
        cls="ui-settings",
    )


def theme(_page: SettingsPage) -> None:
    # The theme's own script fills this menu, shows the theme in use, and follows a change
    # made anywhere else.
    _setting(
        "Theme",
        "Dark, light and high contrast. Kept on this device.",
        '<select id="sf-theme-select" class="ui-select" data-ui-theme-picker></select>',
        "sf-theme-select",
    )


def language(_page: SettingsPage) -> None:
    # static/sf-i18n.js owns this menu: it keeps the choice and sets <html lang>.
    _setting(
        "Language",
        "For the menus and tabs. The pages themselves are in English for now.",
        '<select id="sf-lang-select" class="ui-select"><option value="en">English</option>'
        '<option value="ja">日本語</option></select>',
        "sf-lang-select",
    )


# ---------------------------------------------------------------------------
# About and updates
# ---------------------------------------------------------------------------


def version(page: SettingsPage) -> None:
    from studioforge.gui.tabs import overview, server, status

    try:
        from studioforge.build import build_id

        build = build_id()
    except Exception:  # noqa: BLE001 - a missing build stamp is not an error
        build = st.UNKNOWN
    with box():
        facts(
            [
                ("Version", f"v{__version__}", True),
                ("Build", build, True),
                ("Running for", status.uptime_text(page.ctx), False),
                ("Settings file", str(page.ctx.config.config_path), True),
            ]
        )
        with actions():
            n.Tag("a", "Open the setup guide", cls="ui-btn ui-btn--sm", href=overview.SETUP_PATH)
        with fold("Details"):
            for line in server.listening_lines(page.ctx):
                note(line, cls="sf-mono")
            if getattr(page.ctx.manager, "draining", False):
                note("Draining: no new requests are taken.")
        with fold("Several computers"):
            note(
                "One StudioForge that places models on other computers is planned (milestone M3). "
                "Nothing is set up or sent today."
            )


def updates(page: SettingsPage) -> None:
    from studioforge.gui.tabs import updates as updates_tab

    updates_tab.render(page.ctx)


def backup(page: SettingsPage) -> None:
    from studioforge.gui.tabs import backup_panel

    def restored() -> None:
        page.form.reread()
        page.form.changed_elsewhere([])

    backup_panel.backup_card(page.ctx, restored)


def checklist(page: SettingsPage) -> None:
    from studioforge.gui.tabs import setup

    def changed() -> None:
        page.form.reread()
        page.form.changed_elsewhere([])

    setup.checklist_cards(page.ctx, changed)


def checks(page: SettingsPage) -> None:
    from studioforge.gui.tabs import diagnostics

    diagnostics.render(page.ctx)


def places(page: SettingsPage) -> None:
    from studioforge.gui.tabs import setup

    ctx = page.ctx
    source = st.data_dir_source(os.environ.get("SF_DATA_DIR"), setup._checkout_dir())
    may_change = viewer_may_change_box(ctx)
    with box():
        where = st.where_things_live(ctx.config, source=source)
        facts([(name, value, True) for name, value in where])
        with actions():
            for label, path in (
                ("Open the data folder", ctx.config.data_dir),
                ("Open the logs folder", ctx.config.logs_dir),
            ):
                lock(
                    n.button(label, lambda path=path: setup._open_path(ctx, path), icon="folder"),
                    unless=may_change,
                )
        note("They open on the computer that runs StudioForge, not on the one you are using.")


def every(page: SettingsPage) -> None:
    from studioforge.gui.tabs import advanced

    advanced.render(page)


#: Builders by the name a :class:`~studioforge.gui.settings_map.Panel` gives.
PANELS: Final[Mapping[str, Callable[[SettingsPage], None]]] = {
    "address": address,
    "snippets": snippets,
    "openclaw": openclaw,
    "start_warning": start_warning,
    "fingerprint": fingerprint,
    "reachable": reachable,
    "accounts": accounts,
    "library": library,
    "cards": cards,
    "holders": holders,
    "leases": leases,
    "affinity": affinity,
    "engine_library": engine_library,
    "engine_install": engine_install,
    "engine_restart": engine_restart,
    "capabilities": capabilities,
    "disk": disk,
    "protocol": protocol,
    "logs": logs,
    "metrics": metrics,
    "autostart": autostart,
    "stuck": stuck,
    "theme": theme,
    "language": language,
    "version": version,
    "updates": updates,
    "backup": backup,
    "checklist": checklist,
    "checks": checks,
    "places": places,
    "every": every,
}

__all__ = ["CLEAR_CONFIRM", "NEW_PIN_CONFIRM", "PANELS", "secret_tools"]
