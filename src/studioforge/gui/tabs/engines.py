"""The panel's side of several engines (D98): the installed list, custom builds, rules,
and the engine picker of one model.

Everything here calls :class:`~studioforge.core.engine_library.EngineLibrary` and the same
helpers the API routes use, so a pin made here, by ``sfctl engine`` or over REST is one
thing. Anything that reads the engine folders runs in a worker thread: every viewer of the
panel shares one event loop, and listing engines reads files.

Dialogs are drawn at page level (``_Page``): the list repaints itself when something
changes, and a dialog that lived inside it would vanish with what had been typed.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Final

from nicegui import ui

from studioforge.core.engine_library import EngineRule
from studioforge.gui import nav
from studioforge.gui import state as st
from studioforge.gui.tabs import (
    GuiContext,
    admin_control,
    busy,
    element_alive,
    error_text,
    notify_error,
    panel_guard,
    remote_viewer_banner,
    require_local_admin,
    run_blocking,
    single_flight,
    viewer_may_change_box,
)
from studioforge.logging import get_logger

log = get_logger(__name__)

SOURCE_LABELS: Final[Mapping[str, tuple[str, str]]] = {
    "official": ("official", "A build published by the llama.cpp project."),
    "source-build": ("built here", "Compiled on this machine from the official source."),
    "fork": ("fork", "A release of somebody's fork of llama.cpp."),
    "url": ("archive", "Downloaded from a web address, checked against its sha256."),
    "local": ("local", "Copied from this machine."),
    "unknown": ("unknown source", "Installed before the source was recorded."),
}

HEALTH_COLOURS: Final[Mapping[str, str]] = {
    "ok": "positive",
    "warning": "warning",
    "failed": "negative",
    "unknown": "grey",
}

LIST_POLL_S: Final = 5.0

#: Up to this many installed engines, every one has its row. Above it, the ones nobody
#: uses are folded away: they are the reason the list is long, not what it is read for.
FOLD_ABOVE: Final = 6


# ---------------------------------------------------------------------------
# Words (pure: tested without a browser)
# ---------------------------------------------------------------------------


def short_name(row: Mapping[str, Any]) -> str:
    """The display name without a tag that is shown beside it anyway."""
    name, tag = str(row.get("name") or ""), str(row.get("tag") or "")
    return name.removesuffix(f" {tag}") or tag


def used_by_text(row: Mapping[str, Any]) -> str:
    """Who depends on an engine, naming up to three models of each kind."""
    used = row.get("used_by") or {}

    def names(items: Sequence[Any]) -> str:
        shown = ", ".join(str(item) for item in items[:3])
        return shown + (f" and {len(items) - 3} more" if len(items) > 3 else "")

    parts = []
    if row.get("is_default"):
        parts.append("every model without its own choice")
    if used.get("running"):
        parts.append(f"running now: {names(used['running'])}")
    if used.get("pinned"):
        parts.append(f"chosen for: {names(used['pinned'])}")
    if used.get("automatic"):
        parts.append(f"chosen automatically for: {names(used['automatic'])}")
    if used.get("rules"):
        count = len(used["rules"])
        parts.append(f"{count} rule{'s' if count != 1 else ''}")
    return " · ".join(parts) or "nothing"


def remove_blocker(row: Mapping[str, Any], pinned_tag: str | None) -> str | None:
    """Why this engine cannot be removed now and what to do, or ``None``. The library decides
    again when the button is pressed; this only saves the person the refusal."""
    used = row.get("used_by") or {}
    if row.get("is_default"):
        return "It is the default engine. Make another one the default first."
    if row.get("tag") == pinned_tag:
        return "The configuration names it (engine.pinned_tag)."
    if used.get("running"):
        return f"Running now: {', '.join(used['running'])}. Unload it first."
    if used.get("pinned"):
        return f"Chosen for {', '.join(used['pinned'])}. Change that model's engine first."
    if used.get("rules"):
        return "A rule uses it. Remove the rule first."
    return None


def removed_text(tag: str, result: Mapping[str, Any]) -> str:
    """What a removal did, naming the folder when part of the build is still there."""
    text = f"{tag} removed, {st.format_bytes(result.get('freed_bytes') or 0)} freed"
    if result.get("leftovers"):
        text += (
            f". Some of its files are in use and stayed in the folder {result['leftovers']} "
            "beside the other engines; delete that folder later"
        )
    return text


def cannot_load_text(tag: str, models: Sequence[str]) -> str:
    """The warning after a rule sends models to an engine without their architecture."""
    named = ", ".join(models[:4]) + (f" and {len(models) - 4} more" if len(models) > 4 else "")
    return (
        f"{tag} cannot load {named}: it does not include the architecture. With this rule "
        f"{'it' if len(models) == 1 else 'they'} will not load; change or remove the rule."
    )


def split_rows(
    rows: Sequence[Mapping[str, Any]], previous: str | None
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """``(shown, folded)``: the default first, then what is used, custom or failing.

    A short list is never folded. The newest official build stays visible too: somebody
    who has just installed one is looking for it.
    """
    ordered = sorted(rows, key=lambda row: not row.get("is_default"))
    if len(ordered) <= FOLD_ABOVE:
        return ordered, []
    newest = max(
        (row for row in rows if not row.get("custom")),
        key=lambda row: float(row.get("installed_at") or 0.0),
        default=None,
    )

    def matters(row: Mapping[str, Any]) -> bool:
        return bool(
            row.get("is_default")
            or row.get("custom")
            or row is newest
            or row.get("tag") == previous
            or any((row.get("used_by") or {}).values())
            or (row.get("health") or {}).get("state") == "failed"
        )

    return [r for r in ordered if matters(r)], [r for r in ordered if not matters(r)]


def cleanup_lines(plan: Mapping[str, Any]) -> tuple[str, str]:
    """What a clean-up would remove, and what stays and why, as two sentences."""
    removed = plan.get("removed") or []
    if removed:
        goes = (
            f"{len(removed)} engine{'s' if len(removed) != 1 else ''} would be removed, freeing "
            f"{st.format_bytes(plan.get('freed_bytes') or 0)}."
        )
    else:
        goes = "Nothing to remove."
    reasons: dict[str, list[str]] = {}
    for row in plan.get("kept") or []:
        reasons.setdefault(str(row["why"]), []).append(str(row["tag"]))
    stays = "; ".join(f"{', '.join(tags)} ({why})" for why, tags in reasons.items())
    return goes, f"Stays: {stays}. Custom engines always stay." if stays else ""


def engine_options(payload: Mapping[str, Any]) -> dict[str, str]:
    """The picker of one model: ``{tag or "": label}``; ``""`` is "no choice of its own"."""
    choice = payload.get("choice") or {}
    default = payload.get("default") or "none installed"
    source = choice.get("source")
    if source in ("rule", "automatic"):
        how = "your rule" if source == "rule" else "chosen automatically"
        options = {"": f"No fixed choice: {choice.get('engine_tag')} ({how})"}
    else:
        options = {"": f"Default ({default})"}
    # Those that can load the model first: a long list is read from the top.
    rows = payload.get("engines") or []
    for row in sorted(rows, key=lambda r: r.get("includes_architecture") is False):
        tag, name = str(row.get("tag")), short_name(row)
        label = tag if name in (tag, "llama.cpp") else f"{name} ({tag})"
        if row.get("includes_architecture") is False:
            label += " · does not include this architecture"
        elif row.get("health") == "failed":
            label += " · failed its last check"
        options[tag] = label
    pinned = payload.get("pinned")
    if pinned and pinned not in options:
        options[str(pinned)] = f"{pinned} · not installed"
    return options


def choice_text(payload: Mapping[str, Any]) -> str:
    """Which engine the next load uses and why, as a sentence."""
    choice = payload.get("choice") or {}
    tag = choice.get("engine_tag")
    if not tag:
        return "No engine is installed."
    return f"Uses {tag}: {choice.get('reason') or 'no reason given'}."


def suggestion_text(suggestion: Mapping[str, Any]) -> str:
    """The server's advice without the shell commands: the button beside it does that."""
    text = re.sub(r" \(`sfctl [^`]*`\)", "", str(suggestion.get("text") or ""))
    return text.replace("add that with `sfctl engine add`", "add that on the Engines page")


def matching_models(rule: EngineRule, records: Sequence[Any]) -> list[str]:
    """The library's models a rule would match, whatever is pinned. A copy follows its base."""

    def hit(record: Any) -> bool:
        arch = str(getattr(record, "architecture", "") or "").lower()
        names = (record.id, getattr(record, "base_model_id", None))
        return any(rule.matches(str(name), arch) for name in names if name)

    return [str(record.id) for record in records if hit(record)]


def running_engine_badge(
    ctx: GuiContext, instance: Any, default: str | None
) -> tuple[str, str, str] | None:
    """``(text, colour, tooltip)`` for a loaded model that is not on the default engine.

    Two different things look alike here. A model on the engine chosen for it is where it
    should be, and says so quietly. One on an engine that is no longer its own needs a
    reload, which is the D50 warning.
    """
    running = str(getattr(instance, "resolved_engine_tag", None) or "")
    if not running or not default or running == default:
        return None
    expected = getattr(ctx.manager, "_expected_engine_tag", None)
    wanted = None
    if expected is not None:
        with contextlib.suppress(Exception):
            wanted = expected(instance.model_id)
    if wanted == running:
        return (
            f"engine {running}",
            "info",
            f"This model runs on its own engine, {running}. The default is {default}. "
            "Change it in the model's details, Engine.",
        )
    drift = st.instance_engine_drift(running, wanted or default)
    return None if drift is None else (drift[0], "warning", drift[1])


# ---------------------------------------------------------------------------
# Shared plumbing
# ---------------------------------------------------------------------------


def _page() -> Any:
    from studioforge.gui.tabs.dashboard import _Page

    return _Page.capture()


def _forget_refusals(ctx: GuiContext) -> None:
    """A model may use another build now; its remembered refusals are about the old one."""
    forget = getattr(ctx.manager, "forget_arch_rejections", None)
    if forget is not None:
        forget(None, "engine rule")


def custom_engine_refusal(ctx: GuiContext) -> str | None:
    """Why this viewer may not add a custom engine, in the API's own words, or ``None``.

    The API's rule (``engine.custom_engines``) is asked about the *page's* request: with
    ``local``, being signed in as an admin is not enough, the browser has to be on this
    machine.
    """
    from studioforge.api.engines_routes import require_custom_engines

    try:
        request: Any = ui.context.client.request
    except (RuntimeError, AttributeError):
        request = None  # an in-process call: no peer, which the rule reads as local
    try:
        require_custom_engines(request, ctx.config)
    except Exception as exc:  # noqa: BLE001 - the refusal is the answer
        return error_text(exc)
    return None


async def _act(
    ctx: GuiContext,
    what: str,
    target: str,
    action: Callable[[], Awaitable[Any]],
    *,
    message: str,
) -> tuple[bool, Any]:
    """Run one change: the admin rule, a spinner, and the error in a toast. ``(done, result)``."""
    page = _page()
    try:
        require_local_admin(ctx, what, target)
    except Exception as exc:  # noqa: BLE001
        page.error(exc, what=what)
        return False, None
    with page, busy(message=message):
        try:
            return True, await action()
        except Exception as exc:  # noqa: BLE001 - the server's sentence is the useful part
            page.error(exc, what=what)
            return False, None


# ---------------------------------------------------------------------------
# The installed engines
# ---------------------------------------------------------------------------


def library_panel(ctx: GuiContext) -> Callable[[], Awaitable[None]] | None:
    """The one list of installed engines, its actions, and the rules under it."""
    if ctx.engine_library is None:
        return None
    seen: dict[str, Any] = {"signature": None, "busy": False, "unfolded": False}
    may_change = viewer_may_change_box(ctx)
    with ui.card().classes("w-full"):
        with ui.row().classes("w-full items-center gap-2 flex-wrap"):
            ui.label("Installed engines").classes("text-lg font-medium grow")
            back = ui.button(
                "Back to previous", icon="undo", on_click=lambda: _go_back(ctx, refresh)
            ).props("outline dense no-caps")
            clean = ui.button(
                "Clean up old engines",
                icon="cleaning_services",
                on_click=lambda: _cleanup_dialog(ctx, refresh),
            ).props("outline dense no-caps")
            add = ui.button(
                "Add custom engine", icon="add", on_click=lambda: _add_dialog(ctx, refresh)
            ).props("outline dense no-caps")
        ui.label(
            "Several llama.cpp builds can live side by side. Every model uses the default one, "
            "unless you choose another in the model's details or a rule below says so. "
            "Installing or adding an engine changes no model by itself."
        ).classes("text-xs opacity-70")
        if not may_change:
            remote_viewer_banner()
        admin_control(
            add,
            may_change=may_change,
            what="add an engine",
            tooltip="A fork's release, an archive, or a build of your own",
        )
        admin_control(
            back,
            may_change=may_change,
            what="change the default engine",
            tooltip="Make the engine that was the default before the default again",
        )
        admin_control(
            clean,
            may_change=may_change,
            what="remove old engines",
            tooltip="Shows what would go and how much space it frees before anything is removed",
        )
        back.set_visibility(False)
        stale = ui.label("").classes("text-xs text-warning")
        body = ui.column().classes("w-full gap-2")
        with body:
            ui.spinner(size="sm")
    with ui.card().classes("w-full"):
        rules_box = ui.column().classes("w-full gap-2")

    async def refresh(*, force: bool = True) -> None:
        if seen["busy"] or not element_alive(body):
            return
        seen["busy"] = True
        try:
            overview = await run_blocking(ctx.engine_library.overview)
        except Exception as exc:  # noqa: BLE001 - keep the last good list, say so once
            if element_alive(stale):
                stale.set_text(st.poll_failure_note(exc))
            return
        finally:
            seen["busy"] = False
        if not element_alive(body):
            return
        stale.set_text("")
        signature = repr(overview)
        if signature == seen["signature"] and not force:
            return
        rules_changed = seen["signature"] is None or overview["rules"] != seen.get("rules")
        seen.update(signature=signature, rules=overview["rules"])
        back.set_visibility(bool(overview.get("previous_default")))
        body.clear()
        with body, panel_guard("Installed engines"):
            _engine_rows(ctx, overview, refresh, seen, may_change=may_change)
        # The rule form holds what is being typed: rebuilt only when the rules moved, or
        # when the engines it offers did.
        tags = [row["tag"] for row in overview["engines"]]
        if rules_changed or tags != seen.get("tags"):
            seen["tags"] = tags
            rules_box.clear()
            with rules_box, panel_guard("Rules"):
                _rules_section(ctx, overview, refresh, may_change=may_change)

    ui.timer(0.05, refresh, once=True)
    ui.timer(LIST_POLL_S, lambda: refresh(force=False))
    return refresh


def _engine_rows(
    ctx: GuiContext,
    overview: Mapping[str, Any],
    refresh: Any,
    seen: dict[str, Any],
    *,
    may_change: bool,
) -> None:
    rows = overview.get("engines") or []
    if not rows:
        ui.label("No engine is installed. Install one below.").classes("text-sm text-warning")
        return
    shown, folded = split_rows(rows, overview.get("previous_default"))

    def draw(group: Sequence[Mapping[str, Any]]) -> None:
        for row in group:
            with ui.column().classes("w-full gap-1 border-b border-white/10 pb-2"):
                before = row.get("tag") == overview.get("previous_default")
                _engine_row(ctx, row, refresh, may_change=may_change, previous=before)

    draw(shown)
    if folded:
        more = ui.expansion(
            f"{len(folded)} more that nothing uses", icon="inventory_2", value=seen["unfolded"]
        ).classes("w-full")
        # Remembered here, because the list repaints itself and would close it again.
        more.on_value_change(lambda e: seen.update(unfolded=bool(e.value)))
        with more:
            draw(folded)


def _engine_row(
    ctx: GuiContext, row: Mapping[str, Any], refresh: Any, *, may_change: bool, previous: bool
) -> None:
    tag = str(row["tag"])
    health = row.get("health") or {}
    state = str(health.get("state") or "unknown")
    # Two groups, so that on a narrow page the buttons go to the next line together.
    with ui.row().classes("w-full items-center gap-x-2 gap-y-1 flex-wrap"):
        with ui.row().classes("items-center gap-2 flex-wrap grow"):
            ui.label(short_name(row)).classes("text-sm font-medium")
            ui.label(tag).classes("text-xs font-mono opacity-80")
            if row.get("version") and row["version"] != tag:
                ui.label(str(row["version"])).classes("text-xs font-mono opacity-80")
            if row.get("is_default"):
                ui.badge("default", color="primary").classes("text-xs")
            elif previous:
                was = ui.badge("previous default", color="blue-grey")
                was.props("outline").classes("text-xs")
            label, meaning = SOURCE_LABELS.get(
                str(row.get("source")), (str(row.get("source")), "Where it came from.")
            )
            ui.badge(label, color="blue-grey").classes("text-xs").tooltip(
                f"{meaning} {row['origin']}" if row.get("origin") else meaning
            )
            if row.get("backend"):
                ui.badge(str(row["backend"]), color="blue-grey").props("outline").classes("text-xs")
            ui.badge(
                {"unknown": "not checked"}.get(state, state),
                color=HEALTH_COLOURS.get(state, "grey"),
            ).classes("text-xs").tooltip(str(health.get("summary") or "not checked yet"))
        with ui.row().classes("items-center gap-1 flex-wrap ml-auto"):
            if not row.get("is_default"):
                admin_control(
                    ui.button(
                        "Make default",
                        icon="star",
                        on_click=lambda: _ask_default(ctx, tag, refresh),
                    ).props("flat dense no-caps"),
                    may_change=may_change,
                    what="change the default engine",
                    tooltip="Every model without its own choice uses it from its next load",
                )
            admin_control(
                ui.button(
                    "Check", icon="fact_check", on_click=lambda: check_engine(ctx, tag, refresh)
                ).props("flat dense no-caps"),
                may_change=may_change,
                what="check an engine",
                tooltip="Files unchanged, program runs, options present, GPUs seen; no model load",
            )
            ui.button(
                "Details", icon="info", on_click=lambda: _details_dialog(ctx, tag, refresh)
            ).props("flat dense no-caps")
            blocker = remove_blocker(row, ctx.config.engine.pinned_tag)
            remove = ui.button(
                "Remove", icon="delete", on_click=lambda: _ask_remove(ctx, row, refresh)
            ).props("flat dense no-caps color=negative")
            if blocker and may_change:
                remove.disable()
                remove.tooltip(blocker)
            else:
                admin_control(remove, may_change=may_change, what="remove an engine")
    if state in ("warning", "failed"):
        ui.label(str(health.get("summary"))).classes(
            "text-xs " + ("text-negative" if state == "failed" else "text-warning")
        )
    ui.label(f"Used by: {used_by_text(row)}").classes("text-xs opacity-80 break-words")
    if row.get("notes"):
        ui.label(str(row["notes"])).classes("text-xs opacity-80 whitespace-pre-line")


async def check_engine(
    ctx: GuiContext, tag: str, refresh: Any, *, load_test: bool = False
) -> dict[str, Any] | None:
    """The API's check; with ``load_test`` a small model is loaded on a GPU for a moment."""
    with single_flight("engine.check", f"check of {tag}") as claimed:
        if not claimed:
            return None
        page = _page()
        done, health = await _act(
            ctx,
            "check an engine",
            tag,
            lambda: ctx.engine_library.check(tag, load_test=load_test),
            message=f"Checking {tag}" + (" with a small model…" if load_test else "…"),
        )
        if done:
            with page:
                page.notify(
                    f"{tag}: {health['summary']}",
                    type={"ok": "positive", "failed": "negative"}.get(health["state"], "warning"),
                    multi_line=True,
                    close_button=True,
                )
            await refresh()
        return health if done else None


def _ask_default(ctx: GuiContext, tag: str, refresh: Any) -> None:
    """Make an engine the default, asking what to do with the models running on the old one."""
    from studioforge.gui.tabs.server import activate_engine

    following = []
    with contextlib.suppress(Exception):
        for instance in ctx.supervisor.list():
            record = ctx.registry.resolve(instance.model_id)
            choice = ctx.manager.engine_choice(record)
            if choice.source == "default" and instance.resolved_engine_tag != tag:
                following.append(str(instance.model_id))

    async def go(*, reload: bool) -> None:
        dialog.close()

        def repaint() -> None:
            asyncio.ensure_future(refresh())  # noqa: RUF006 - a repaint nobody waits for

        await activate_engine(ctx, tag, repaint, reload=reload)

    with _page(), ui.dialog() as dialog, ui.card().classes("min-w-[min(30rem,95vw)]"):
        ui.label(f"Make {tag} the default engine?").classes("font-medium")
        ui.label(
            "Every model without its own engine or a rule uses it from its next load. "
            "'Back to previous' undoes this."
        ).classes("text-sm")
        if following:
            ui.label(
                f"Loaded now on the current default: {', '.join(following)}. A loaded model keeps "
                "its engine until it is reloaded; reloading interrupts what it is answering."
            ).classes("text-sm")
        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Cancel", on_click=dialog.close).props("flat no-caps")
            if following:
                ui.button("Only from the next load", on_click=lambda: go(reload=False)).props(
                    "outline no-caps"
                )
                ui.button("Make default and reload", on_click=lambda: go(reload=True)).props(
                    "color=primary no-caps"
                )
            else:
                ui.button("Make default", on_click=lambda: go(reload=False)).props(
                    "color=primary no-caps"
                )
    dialog.open()


async def _go_back(ctx: GuiContext, refresh: Any) -> None:
    page = _page()
    previous = await run_blocking(ctx.engine_library.previous_default)
    with page:
        if previous is None:
            page.notify("there is no earlier default engine to go back to", type="warning")
            return
        _ask_default(ctx, previous, refresh)


def _ask_remove(ctx: GuiContext, row: Mapping[str, Any], refresh: Any) -> None:
    tag = str(row["tag"])
    automatic = list((row.get("used_by") or {}).get("automatic") or [])

    async def confirm() -> None:
        page = _page()
        done, result = await _act(
            ctx,
            "remove an engine",
            tag,
            lambda: run_blocking(ctx.engine_library.remove, tag),
            message=f"Removing {tag}…",
        )
        dialog.close()
        if done:
            with page:
                left = bool(result.get("leftovers"))
                page.notify(
                    removed_text(tag, result),
                    type="warning" if left else "positive",
                    multi_line=left,
                    timeout=0 if left else 5000,
                    close_button=left,
                )
        await refresh()

    with _page(), ui.dialog() as dialog, ui.card().classes("min-w-[min(26rem,95vw)]"):
        ui.label(f"Remove {tag}?").classes("font-medium")
        ui.label(
            "Its files are deleted from this server. An official build can be installed again; "
            "for your own build, keep a copy."
        ).classes("text-sm")
        if automatic:
            named = ", ".join(automatic[:4])
            more = f" and {len(automatic) - 4} more" if len(automatic) > 4 else ""
            ui.label(
                f"Chosen automatically for {named}{more}, which the default engine cannot load. "
                "Another installed engine takes over; if there is none, this one is not removed."
            ).classes("text-sm break-words")
        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Cancel", on_click=dialog.close).props("flat no-caps")
            ui.button("Remove engine", on_click=confirm).props("color=negative no-caps")
    dialog.open()


def _cleanup_dialog(ctx: GuiContext, refresh: Any) -> None:
    """Remove old official builds: always the list first, then the question."""
    page = _page()
    with page, ui.dialog() as dialog, ui.card().classes("min-w-[min(34rem,95vw)] max-w-[95vw]"):
        ui.label("Clean up old engines").classes("text-lg font-medium")
        ui.label(
            "Removes official builds nothing uses. Any of them can be installed again."
        ).classes("text-sm")
        keep = ui.number(
            "Newest official engines to keep",
            value=int(ctx.config.engine.keep_versions),
            min=1,
            precision=0,
        )
        keep.props("dense outlined").classes("w-64 max-w-full")
        body = ui.column().classes("w-full gap-1")
        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Cancel", on_click=dialog.close).props("flat no-caps")
            go = ui.button("Remove", icon="delete", on_click=lambda: confirm())
            go.props("color=negative no-caps")
    go.disable()
    asked = {"count": 0}

    async def plan() -> None:
        """The dry run for the number in the box; only the latest question is answered."""
        asked["count"] += 1
        mine = asked["count"]
        go.disable()
        try:
            count = int(keep.value or 0)
            answer = await run_blocking(ctx.engine_library.prune, count, dry_run=True)
        except Exception as exc:  # noqa: BLE001 - "keep at least 1" among others
            if element_alive(body) and mine == asked["count"]:
                body.clear()
                with body:
                    ui.label(error_text(exc)).classes("text-sm text-warning")
            return
        if not element_alive(body) or mine != asked["count"]:
            return
        body.clear()
        goes, stays = cleanup_lines(answer)
        with body:
            ui.label(goes).classes("text-sm font-medium").props('role="status"')
            with ui.column().classes("w-full gap-0 max-h-[30vh] overflow-auto no-wrap"):
                for row in answer["removed"]:
                    ui.label(f"{row['tag']} · {st.format_bytes(row['size_bytes'])}").classes(
                        "text-xs font-mono"
                    )
            if stays:
                ui.label(stays).classes("text-xs opacity-80 break-words")
        go.set_text(f"Remove {len(answer['removed'])}")
        go.set_enabled(bool(answer["removed"]))

    async def confirm() -> None:
        count = int(keep.value or 0)
        done, result = await _act(
            ctx,
            "remove old engines",
            f"keep={count}",
            lambda: run_blocking(ctx.engine_library.prune, count, dry_run=False),
            message="Removing old engines…",
        )
        if not done:
            return
        dialog.close()
        failed = result.get("failed") or []
        text = (
            f"{len(result['removed'])} engine(s) removed, "
            f"{st.format_bytes(result['freed_bytes'])} freed"
        )
        if failed:
            text += ". Not removed: " + "; ".join(f"{r['tag']}: {r['why']}" for r in failed)
        with page:
            page.notify(
                text,
                type="warning" if failed else "positive",
                multi_line=True,
                close_button=bool(failed),
            )
        await refresh()

    keep.on_value_change(plan)
    dialog.open()
    with dialog:
        ui.timer(0.05, plan, once=True)


# ---------------------------------------------------------------------------
# Details
# ---------------------------------------------------------------------------


def _details_dialog(ctx: GuiContext, tag: str, refresh: Any) -> None:
    library = ctx.engine_library
    may_change = viewer_may_change_box(ctx)
    with _page(), ui.dialog() as dialog, ui.card().classes("min-w-[min(44rem,95vw)] max-w-[95vw]"):
        with ui.row().classes("w-full items-center justify-between no-wrap"):
            ui.label(f"Engine {tag}").classes("text-lg font-medium")
            ui.button(icon="close", on_click=dialog.close).props(
                'flat round dense aria-label="Close the engine details"'
            )
        body = ui.column().classes("w-full gap-2")
        with body:
            ui.spinner(size="sm")

    async def fill() -> None:
        try:
            row = await run_blocking(lambda: library.row(library._require(tag), detail=True))
        except Exception as exc:  # noqa: BLE001 - removed meanwhile, unreadable folder
            dialog.close()
            notify_error(exc, what="engine details")
            return
        if not element_alive(body):
            return
        body.clear()
        with body, panel_guard("Engine details"):
            _details_body(row)
            name = (
                ui.input("Name", value=str(row.get("name") or ""))
                .props("dense outlined")
                .classes("w-full")
            )
            notes = (
                ui.textarea("Notes", value=str(row.get("notes") or ""))
                .props("dense outlined autogrow")
                .classes("w-full")
            )

            async def save() -> None:
                page = _page()
                done, _ = await _act(
                    ctx,
                    "edit an engine",
                    tag,
                    lambda: run_blocking(
                        library.describe, tag, name=str(name.value or ""), notes=notes.value or ""
                    ),
                    message="Saving…",
                )
                if done:
                    with page:
                        page.notify(f"{tag} saved", type="positive")
                    await refresh()

            async def load_test() -> None:
                if await check_engine(ctx, tag, refresh, load_test=True) is not None:
                    await fill()

            with ui.row().classes("gap-2"):
                admin_control(
                    ui.button("Save name and notes", icon="save", on_click=save).props(
                        "outline dense no-caps"
                    ),
                    may_change=may_change,
                    what="edit an engine",
                )
                admin_control(
                    ui.button("Check with a test load", icon="science", on_click=load_test).props(
                        "outline dense no-caps"
                    ),
                    may_change=may_change,
                    what="check an engine",
                    tooltip="Also loads a small model on a GPU for a few seconds",
                )

    dialog.open()
    with dialog:
        ui.timer(0.05, fill, once=True)


def _details_body(row: Mapping[str, Any]) -> None:
    abilities = row.get("capabilities") or {}
    if row.get("verified"):
        checked = f"yes, by {row.get('verified_by') or 'its published checksum'}"
    elif row.get("verified") is False:
        checked = "no: there was nothing to compare it with"
    else:
        checked = "not recorded"
    facts = (
        ("Version", row.get("version")),
        ("Reports itself as", row.get("version_string")),
        ("Source", SOURCE_LABELS.get(str(row.get("source")), (row.get("source"), ""))[0]),
        ("From", row.get("origin")),
        ("Backend", " ".join(str(v) for v in (row.get("backend"), row.get("variant")) if v)),
        ("Checksum verified", checked),
        ("Installed", st.format_when(row["installed_at"]) if row.get("installed_at") else None),
        ("Size", st.format_bytes(row.get("size_bytes") or 0)),
        ("Speculative decoding", ", ".join(abilities.get("spec_types") or [])),
        ("Split modes", ", ".join(abilities.get("split_modes") or [])),
        ("Used by", used_by_text(row)),
    )
    with ui.element("div").classes("grid grid-cols-[10rem_1fr] gap-x-3 gap-y-1 w-full"):
        for label, value in facts:
            if value:
                ui.label(label).classes("text-xs opacity-70")
                ui.label(str(value)).classes("text-xs font-mono break-words")
    for warning in row.get("warnings") or []:
        ui.label(str(warning)).classes("text-xs text-warning")
    health = row.get("health") or {}
    ui.label(f"Health: {health.get('summary') or 'not checked yet'}").classes("text-sm font-medium")
    for entry in health.get("checks") or []:
        colour = HEALTH_COLOURS.get(str(entry.get("state")), "grey")
        with ui.row().classes("items-center gap-2 no-wrap"):
            ui.badge(str(entry.get("check")), color=colour).classes("text-xs")
            ui.label(str(entry.get("text") or "")).classes("text-xs break-words")
    files = row.get("files") or {}
    if files:
        with ui.expansion(f"Files ({len(files)}) with their sha256").classes("w-full"):
            for name, digest in sorted(files.items())[:200]:
                ui.label(f"{digest}  {name}").classes("text-xs font-mono break-words opacity-80")
            if len(files) > 200:
                ui.label(f"and {len(files) - 200} more").classes("text-xs opacity-70")


# ---------------------------------------------------------------------------
# Add a custom engine
# ---------------------------------------------------------------------------

_SOURCES: Final[Mapping[str, tuple[str, str]]] = {
    "github": (
        "A fork on GitHub",
        "For a model whose page says it needs somebody's fork of llama.cpp. Give the "
        "repository and the release; the build for this machine is picked from it.",
    ),
    "url": (
        "An archive on the web",
        "A .zip or .tar.gz with llama-server in it. Its sha256 is required, so that what "
        "arrives is what its author published.",
    ),
    "local": (
        "A build on this machine",
        "llama-server itself, the folder it is in, or an archive, on the server's own disk. "
        "It is copied; your folder is left as it is.",
    ),
}


def _add_dialog(ctx: GuiContext, refresh: Any) -> None:
    refusal = custom_engine_refusal(ctx)
    page = _page()
    with page, ui.dialog().props("persistent") as dialog:
        card = ui.card().classes("min-w-[min(38rem,95vw)] max-w-[95vw]")
    with card:
        ui.label("Add custom engine").classes("text-lg font-medium")
        if refusal is not None:
            ui.label(refusal).classes("text-sm text-warning").props('role="alert"')
            ui.button("Close", on_click=dialog.close).props("flat no-caps")
            dialog.open()
            return
        ui.label(
            "An engine is a program this server runs, so only add one you trust. It is kept "
            "beside the others, checked before it can be used, and no model uses it until "
            "you say so."
        ).classes("text-sm")
        source = ui.toggle({key: label for key, (label, _) in _SOURCES.items()}, value="github")
        source.props("no-caps dense")
        help_line = ui.label(_SOURCES["github"][1]).classes("text-xs opacity-80")

        def text(label: str, placeholder: str = "") -> Any:
            return (
                ui.input(label, placeholder=placeholder).props("dense outlined").classes("w-full")
            )

        fields = {
            "repo": text("Repository", "owner/llama.cpp"),
            "release": text("Release tag", "v1.2"),
            "asset": text("Archive name (optional)", "Only if the release has several that fit"),
            "url": text("Address (https) of the archive"),
            "path": text("Path on the server"),
            "sha256": text("sha256 of the archive"),
        }
        shown = {
            "github": ("repo", "release", "asset"),
            "url": ("url", "sha256"),
            "local": ("path",),
        }
        name = text("Name", "What you want to call it")
        version = text("Version (optional)", "Default: the release tag, or today's date")
        notes = (
            ui.textarea("Notes, for example which model needs it")
            .props("dense outlined autogrow")
            .classes("w-full")
        )

        def show_fields() -> None:
            help_line.set_text(_SOURCES[source.value][1])
            for key, widget in fields.items():
                widget.set_visibility(key in shown[source.value])

        source.on_value_change(lambda _: show_fields())
        show_fields()
        progress = ui.linear_progress(value=0, show_value=False, size="8px").props("rounded")
        line = ui.label("").classes("text-xs font-mono").props('role="status"')
        problem = ui.label("").classes("text-sm text-negative break-words").props('role="alert"')
        progress.set_visibility(False)

        def tick() -> None:
            if not progress.visible:
                return
            seen = getattr(ctx.engine_manager, "install_progress", None) or {}
            if seen and not seen.get("done"):
                progress.set_value(float(seen.get("fraction") or 0.0))
                line.set_text(
                    st.install_progress_line(
                        str(seen.get("tag")), seen.get("phase"), seen.get("fraction")
                    )
                )

        ui.timer(0.5, tick)

        async def submit() -> None:
            problem.set_text("")
            values = {
                key: str(fields[key].value or "").strip() or None for key in shown[source.value]
            }
            missing = [
                label
                for key, label in (
                    ("repo", "the repository"),
                    ("release", "the release tag"),
                    ("url", "the address"),
                    ("sha256", "the sha256"),
                    ("path", "the path"),
                )
                if key in values and not values[key]
            ]
            if not str(name.value or "").strip():
                missing.append("a name")
            if missing:
                problem.set_text(f"Please give {', '.join(missing)}.")
                return
            with single_flight("engine.install", "adding an engine") as claimed:
                if not claimed:
                    return
                buttons.set_enabled(False)
                progress.set_visibility(True)
                line.set_text("Starting…")
                try:
                    require_local_admin(ctx, "add an engine", f"{source.value}: {name.value}")
                    again = custom_engine_refusal(ctx)  # the policy may have changed meanwhile
                    if again is not None:
                        problem.set_text(again)
                        return
                    row = await ctx.engine_library.add(
                        source.value,
                        name=str(name.value),
                        version=str(version.value or ""),
                        notes=str(notes.value or ""),
                        **values,
                    )
                except Exception as exc:  # noqa: BLE001 - shown where the form still is
                    problem.set_text(error_text(exc))
                    return
                finally:
                    buttons.set_enabled(True)
                    progress.set_visibility(False)
                    line.set_text("")
            _forget_refusals(ctx)
            dialog.close()
            with page:
                page.notify(
                    f"{row['tag']} added: {row['health']['summary']}. Choose it in a model's "
                    "details, or add a rule.",
                    type="positive" if row["health"]["state"] == "ok" else "warning",
                    multi_line=True,
                    close_button=True,
                )
            await refresh()

        with ui.row().classes("w-full justify-end gap-2") as buttons_row:
            ui.button("Cancel", on_click=dialog.close).props("flat no-caps")
            ui.button("Add engine", icon="add", on_click=submit).props("color=primary no-caps")
        buttons = _Together(buttons_row)
    dialog.open()


class _Together:
    """Several buttons switched on and off as one."""

    def __init__(self, row: Any) -> None:
        self._row = row

    def set_enabled(self, value: bool) -> None:
        for child in list(self._row):
            child.set_enabled(value)


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def _rules_section(
    ctx: GuiContext, overview: Mapping[str, Any], refresh: Any, *, may_change: bool
) -> None:
    ui.label("Rules").classes("text-lg font-medium")
    ui.label(
        "A rule gives every matching model an engine, now and for models added later. The first "
        "match wins; an engine chosen in a model's details comes before any rule."
    ).classes("text-xs opacity-70")
    rules = overview.get("rules") or []
    if not rules:
        ui.label("No rules.").classes("text-xs opacity-70")
    for row in rules:
        rule = EngineRule(
            id=str(row["id"]),
            engine_tag=str(row["engine_tag"]),
            architecture=str(row.get("architecture") or ""),
            model=str(row.get("model") or ""),
        )
        with ui.row().classes("w-full items-center gap-2"):
            what = f"{rule.describe()} → {rule.engine_tag}"
            ui.label(what[:1].upper() + what[1:]).classes("text-sm")
            if not row.get("engine_installed"):
                ui.badge("engine not installed: skipped", color="warning").classes("text-xs")
            if row.get("note"):
                ui.label(str(row["note"])).classes("text-xs opacity-80")
            ui.space()
            admin_control(
                ui.button(
                    "Remove rule",
                    icon="delete",
                    on_click=lambda r=rule: _remove_rule(ctx, r, refresh),
                ).props("flat dense no-caps"),
                may_change=may_change,
                what="remove an engine rule",
            )
    tags = [str(row["tag"]) for row in overview.get("engines") or []]
    if not tags:
        return
    records = list(ctx.registry.all()) if ctx.registry is not None else []
    archs = sorted({str(r.architecture) for r in records if getattr(r, "architecture", None)})
    with ui.row().classes("w-full items-start gap-2 flex-wrap"):
        arch = (
            ui.input("Architecture", placeholder="any", autocomplete=archs)
            .props("dense outlined")
            .classes("w-44")
        )
        pattern = (
            ui.input("Model name", placeholder="publisher/Name-*")
            .props("dense outlined")
            .classes("w-64")
        )
        engine = ui.select(tags, value=tags[0], label="Use engine").props("dense outlined")
        engine.classes("w-52")
        note = ui.input("Note").props("dense outlined").classes("w-52")
    preview = ui.label("").classes("text-xs opacity-80")

    def draft() -> EngineRule:
        return EngineRule(
            id="",
            engine_tag=str(engine.value or ""),
            architecture=str(arch.value or "").strip().lower(),
            model=str(pattern.value or "").strip(),
        )

    def show_matches() -> None:
        rule = draft()
        if not rule.architecture and not rule.model:
            preview.set_text("")
            return
        hits = matching_models(rule, records)
        named = ", ".join(hits[:4]) + (f" and {len(hits) - 4} more" if len(hits) > 4 else "")
        preview.set_text(f"Matches now: {named}" if hits else "Matches no model in the library yet")

    for widget in (arch, pattern):
        widget.on_value_change(lambda _: show_matches())

    async def add() -> None:
        rule = draft()

        def work() -> list[str]:
            added = ctx.engine_library.add_rule(
                rule.engine_tag,
                architecture=rule.architecture,
                model=rule.model,
                note=str(note.value or ""),
            )
            # The same answer as POST /api/engines/rules.
            _affected, cannot_load = ctx.engine_library.rule_effect(added, records)
            return list(cannot_load)

        page = _page()
        done, cannot_load = await _act(
            ctx,
            "add an engine rule",
            rule.describe(),
            lambda: run_blocking(work),
            message="Adding the rule…",
        )
        if done:
            _forget_refusals(ctx)
            if cannot_load:
                with page:
                    page.notify(
                        cannot_load_text(rule.engine_tag, cannot_load),
                        type="warning",
                        multi_line=True,
                        timeout=0,
                        close_button=True,
                    )
            await refresh()

    admin_control(
        ui.button("Add rule", icon="add", on_click=add).props("outline dense no-caps"),
        may_change=may_change,
        what="add an engine rule",
        tooltip="Matching models use the engine from their next load",
    )


async def _remove_rule(ctx: GuiContext, rule: EngineRule, refresh: Any) -> None:
    done, _ = await _act(
        ctx,
        "remove an engine rule",
        rule.describe(),
        lambda: run_blocking(ctx.engine_library.remove_rule, rule.id),
        message="Removing the rule…",
    )
    if done:
        _forget_refusals(ctx)
    await refresh()


# ---------------------------------------------------------------------------
# One model's engine
# ---------------------------------------------------------------------------


def model_payload(ctx: GuiContext, record: Any) -> dict[str, Any]:
    """``GET /api/models/{id}/engine`` in process. Reads engine folders: not on the loop."""
    from studioforge.api.engines_routes import _with_running

    payload: dict[str, Any] = _with_running(
        ctx.api_state, record, ctx.engine_library.for_model(record)
    )
    return payload


async def set_model_engine(ctx: GuiContext, model_id: str, tag: str | None) -> None:
    """Pin or unpin, through the settings save every other surface uses."""
    from studioforge.api.mgmt_routes import _validated_settings_save

    record = ctx.registry.resolve(model_id)
    if record is None:
        raise ValueError(f"{model_id} is no longer in the library")
    if tag is not None:
        await run_blocking(ctx.engine_library._require, tag)
    settings = record.settings.model_copy(update={"engine_tag": tag})
    await _validated_settings_save(ctx.api_state, record, settings)


def model_section(
    ctx: GuiContext,
    record: Any,
    on_change: Callable[[], Any],
    go: Callable[[nav.Location], None],
) -> None:
    """The drawer's Engine section: the picker, why, what is wrong, and the fix as a button."""
    if ctx.engine_library is None:
        return
    with ui.expansion("Engine", icon="memory", value=True).classes("w-full"):
        if st.shares_base_instance(record):
            ui.label(
                f"This runs on {record.base_model_id}'s server, so it uses that model's engine. "
                "Choose the engine there."
            ).classes("text-xs opacity-80")
            return
        box = ui.column().classes("w-full gap-1")
        with box:
            ui.spinner(size="sm")

    async def paint() -> None:
        fresh = ctx.registry.resolve(record.id) or record
        try:
            payload = await run_blocking(model_payload, ctx, fresh)
        except Exception as exc:  # noqa: BLE001 - the rest of the drawer still works
            if element_alive(box):
                box.clear()
                with box:
                    ui.label(f"The engine list cannot be read: {error_text(exc)}").classes(
                        "text-xs text-warning"
                    )
            return
        if not element_alive(box):
            return
        box.clear()
        with box, panel_guard("The engine picker"):
            _picker(payload)

    async def choose(tag: str | None) -> None:
        done, _ = await _act(
            ctx,
            "change a model's engine",
            f"{record.id} -> {tag or 'default'}",
            lambda: set_model_engine(ctx, record.id, tag),
            message="Saving the engine choice…",
        )
        await paint()
        if done:
            _forget_refusals(ctx)
            on_change()

    async def reload_now() -> None:
        from studioforge.gui.tabs import dashboard, models

        async def after() -> None:
            await paint()
            on_change()

        await dashboard._restart_model(ctx, models._serving_id(ctx, record), after)

    async def install(tag: str) -> None:
        from studioforge.gui.tabs.server import install_engine

        await install_engine(ctx, tag, lambda: None)
        await paint()
        on_change()

    def _picker(payload: dict[str, Any]) -> None:
        may_change = viewer_may_change_box(ctx)
        picker = (
            ui.select(
                engine_options(payload), value=payload.get("pinned") or "", label="Engine to use"
            )
            .props("dense outlined options-dense")
            .classes("w-full")
        )
        picker.on_value_change(lambda e: choose(e.value or None))
        admin_control(picker, may_change=may_change, what="change a model's engine")
        ui.label(choice_text(payload)).classes("text-xs opacity-80")
        if payload.get("reload_needed"):
            with ui.row().classes("items-center gap-2"):
                ui.label(
                    f"It is running on {payload.get('running')} now: reload to apply."
                ).classes("text-xs text-warning")
                ui.button("Reload to apply", icon="autorenew", on_click=reload_now).props(
                    "outline dense no-caps"
                )
        suggestion = payload.get("suggestion")
        if not suggestion:
            return
        with ui.column().classes("w-full gap-1 border-l-4 border-warning pl-2"):
            ui.label("This engine cannot load the model.").classes("text-sm font-medium")
            ui.label(suggestion_text(suggestion)).classes("text-xs")
            tag = suggestion.get("engine_tag")
            action = suggestion.get("action")
            if action == "pin":
                fix = ui.button(f"Use {tag} for this model", on_click=lambda: choose(str(tag)))
            elif action == "unpin":
                fix = ui.button("Use the default engine", on_click=lambda: choose(None))
            elif action == "install":
                fix = ui.button(
                    f"Install {tag}", icon="download", on_click=lambda: install(str(tag))
                )
            else:
                ui.button(
                    "Open Engines",
                    icon="open_in_new",
                    on_click=lambda: go(nav.Location(nav.ADVANCED, page="engines")),
                ).props("outline dense no-caps")
                return
            admin_control(
                fix.props("outline dense no-caps"),
                may_change=may_change,
                what="change a model's engine",
            )

    ui.timer(0.05, paint, once=True)


def settings_picker(ctx: GuiContext, record: Any, current: str | None) -> Any:
    """The same choice in the full settings dialog; saved with the rest of the form.

    The list is filled in after the dialog is open, because it reads the engine folders.
    """
    now = str(current or "")
    options = {"": "Default engine", **({now: now} if now else {})}
    picker = (
        ui.select(options, value=now, label="Engine")
        .props("dense outlined options-dense")
        .classes("w-96 max-w-full")
    )

    async def fill() -> None:
        try:
            payload = await run_blocking(ctx.engine_library.for_model, record)
        except Exception as exc:  # noqa: BLE001 - the saved choice is still offered
            log.debug("engine options unavailable", model_id=record.id, error=str(exc))
            return
        if element_alive(picker):
            picker.set_options(
                {**options, **engine_options({**payload, "pinned": now or None})},
                value=picker.value,
            )

    if ctx.engine_library is not None:
        ui.timer(0.05, fill, once=True)
    return picker


__all__ = [
    "check_engine",
    "choice_text",
    "custom_engine_refusal",
    "engine_options",
    "library_panel",
    "matching_models",
    "model_payload",
    "model_section",
    "remove_blocker",
    "running_engine_badge",
    "set_model_engine",
    "settings_picker",
    "suggestion_text",
    "used_by_text",
]
