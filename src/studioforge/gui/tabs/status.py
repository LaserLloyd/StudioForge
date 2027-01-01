"""Status: what a person checks first, and nothing to configure.

Is it working, what is loaded, what is on each graphics card. The only actions are Unload
(a model), Open in Models and Open logs; every setting lives under Settings. Exact figures
stay one drop-down away.

The numbers come from the supervisor, the probe, the reservations and ``BootStatus``; the
words come from :mod:`studioforge.gui.status_view`.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from nicegui import ui

from studioforge import __version__
from studioforge.core.load_failure import short_failure_text
from studioforge.gui import nav
from studioforge.gui import state as st
from studioforge.gui import status_view as sv
from studioforge.gui.tabs import GuiContext, element_alive, engines, panel_guard
from studioforge.gui.tabs import native as n

#: What a Status button calls to move to another place in the panel. The shell
#: (``app.py``) supplies the real one; tests and direct calls get a no-op.
Go = Callable[[nav.Location], None]


def _noop(_location: nav.Location) -> None:
    return None


def render(ctx: GuiContext, go: Go = _noop) -> None:
    from studioforge.gui.tabs import lease_table_panel, notices_panel, overview

    with n.Tag("div", cls="sf-groups"):
        with panel_guard("The setup banner"):
            overview._setup_banner(ctx)
        with panel_guard("The health summary"):
            _health_card(ctx, go)
        with panel_guard("The lease table"):
            lease_table_panel.render(ctx)
        with panel_guard("The notices"):
            notices_panel.render(ctx)
        with panel_guard("The loaded models"):
            _loaded_section(ctx, go)
        with panel_guard("The graphics cards"):
            _gpu_section(ctx)
        with panel_guard("The plan of the graphics cards"):
            _plan_section(ctx)


# ---------------------------------------------------------------------------
# Reads (every one tolerates a missing subsystem)
# ---------------------------------------------------------------------------


def _gpus(ctx: GuiContext) -> list[Any]:
    try:
        return list(ctx.probe.list_gpus()) if ctx.probe is not None else []
    except Exception:  # noqa: BLE001 - a probe gap is a display gap
        return []


def _instances(ctx: GuiContext) -> list[Any]:
    try:
        return list(ctx.supervisor.list()) if ctx.supervisor is not None else []
    except Exception:  # noqa: BLE001
        return []


def _leases(ctx: GuiContext) -> list[Any]:
    try:
        return list(ctx.manager.leases.all()) if ctx.manager is not None else []
    except Exception:  # noqa: BLE001
        return []


def _boot(ctx: GuiContext) -> dict[str, Any] | None:
    boot = getattr(ctx.api_state, "boot", None)
    try:
        return dict(boot.snapshot()) if boot is not None else None
    except Exception:  # noqa: BLE001
        return None


def _engine_tag(ctx: GuiContext) -> str:
    try:
        active = ctx.engine_manager.active() if ctx.engine_manager is not None else None
    except Exception:  # noqa: BLE001
        active = None
    tag = getattr(active, "tag", None)
    return str(tag) if tag else "none installed"


def _boot_text(boot: dict[str, Any]) -> str:
    """``ready (6.1s)`` / ``scanning models (2.0s)`` / a dash when the app reports no boot."""
    if not boot:
        return st.UNKNOWN
    phase = str(boot.get("phase") or st.UNKNOWN)
    elapsed = boot.get("elapsed_s")
    return f"{phase} ({elapsed}s)" if isinstance(elapsed, int | float) else phase


def _build() -> str:
    try:
        from studioforge.build import build_id

        return build_id()
    except Exception:  # noqa: BLE001
        return st.UNKNOWN


def uptime_text(ctx: GuiContext) -> str:
    started = float(getattr(ctx.api_state, "started_at", 0.0) or 0.0)
    return st.format_duration(time.time() - started) if started else st.UNKNOWN


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


#: The health word -> the theme's icon and tone. The word always says it; colour repeats it.
_HEALTH_LOOK = {
    "positive": ("circle-check", "good"),
    "warning": ("triangle-alert", "warn"),
    "negative": ("circle-x", "bad"),
}


def _health_card(ctx: GuiContext, go: Go) -> None:
    from studioforge.gui.tabs.overview import base_urls

    with n.Tag("section", cls="sf-box sf-health", aria_label="Is it working"):
        with n.Tag("div", cls="sf-row"):
            mark = n.markup("", tag="span", cls="sf-health__icon")
            with n.Tag("div", cls="sf-row__text", role="status"):
                headline = n.Tag("h1", cls="sf-health__word")
                detail = n.Tag("p", cls="sf-health__detail")
            n.button(
                "Open logs",
                lambda: go(nav.Location(nav.SETTINGS, page="notices", setting="panel-logs")),
                icon="file-text",
                variant="ghost",
            )
        with n.Tag("div", cls="sf-row sf-health__address"):
            n.Tag("span", "Address for your programs", cls="sf-note")
            url = base_urls(ctx)[0]["url"]
            n.copy_field(url, label="Address for your programs")
        with n.fold("Details"):
            facts = n.facts()

    def paint() -> None:
        if not element_alive(facts):
            return
        instances = _instances(ctx)
        gpus = _gpus(ctx)
        boot = _boot(ctx)
        health = sv.health_chip(
            boot,
            draining=bool(getattr(ctx.manager, "draining", False)),
            instances=instances,
            gpus_seen=bool(gpus) or ctx.probe is None,
            manager_present=ctx.manager is not None,
        )
        icon, tone = _HEALTH_LOOK.get(health.colour, _HEALTH_LOOK["warning"])
        mark.set_content(n.icon_html(icon, cls=f"sf-{tone}"))
        headline.set_text(health.label)
        detail.set_text(sv.health_sentence(health, instances))
        n.fill_facts(
            facts,
            (
                ("Start-up", _boot_text(boot or {})),
                ("Models", st.loaded_count_text(instances)),
                ("Requests running now", str(sv.total_active_requests(instances))),
                ("Engine", _engine_tag(ctx)),
                ("Version", f"{__version__}, build {_build()}"),
                ("Running for", uptime_text(ctx)),
            ),
        )

    paint()
    ui.timer(max(2.0, ctx.refresh_interval), paint)


# ---------------------------------------------------------------------------
# Loaded models
# ---------------------------------------------------------------------------


class _Row:
    """One loaded model. Drawn once and then kept up to date in place.

    Drawing the list again on every refresh would close an open drop-down and take the
    keyboard away from whoever is on a button, every few seconds.
    """

    def __init__(self, ctx: GuiContext, model_id: str, refresh: Any, go: Go) -> None:
        from studioforge.gui.tabs import dashboard

        self.ctx = ctx
        with n.Tag("div", cls="sf-model"):
            with n.Tag("div", cls="sf-row"):
                self.mark = n.markup("", tag="span", cls="sf-ico")
                with n.Tag("div", cls="sf-row__text"):
                    n.Tag("strong", model_id, cls="sf-model__name")
                    self.line = n.note()
                n.button(
                    "Open in Models",
                    lambda: go(nav.Location(nav.MODELS, model=model_id)),
                    variant="ghost",
                    label=f"Open {model_id} in Models",
                )
                n.button(
                    "Unload",
                    lambda: dashboard._unload_one(ctx, model_id, refresh),
                    label=f"Unload {model_id}",
                    title="Frees its memory. It loads again when a program asks for it.",
                )
            self.error = n.note(cls="sf-bad sf-pre")
            self.engine = n.note(cls="sf-warn")
            with n.fold("Details"):
                self.facts = n.facts()
                self.slots = n.note(cls="sf-mono sf-pre")

    def update(
        self,
        instance: Any,
        introspection: dict[str, Any] | None,
        pinned: bool,
        active_engine: str | None,
    ) -> None:
        word, _colour = sv.busy_label(instance)
        icon, tone = {
            "Loading": ("refresh-cw", ""),
            "Failed": ("circle-x", "sf-bad"),
            "Busy": ("activity", "sf-good"),
        }.get(word, ("circle-check", "sf-good"))
        self.mark.set_content(n.icon_html(icon, cls=tone))
        self.line.set_text(sv.loaded_sentence(instance, introspection, pinned=pinned))
        self.error.set_text(
            short_failure_text(instance.last_error)[:900] if instance.last_error else ""
        )
        drift = engines.running_engine_badge(self.ctx, instance, active_engine)
        self.engine.set_text(drift[2] if drift else "")
        facts = [
            ("Graphics cards", st.device_text(instance)),
            ("Context", _ctx_text(instance, introspection)),
            ("Requests at once", _slots_text(instance, introspection)),
            (
                "Requests",
                f"{instance.active_requests} running, {instance.total_requests} in total",
            ),
            ("Speed", sv.speed_text(instance) or "Not measured yet"),
            ("Written so far", st.count_of(st.tokens_generated(introspection), "token")),
            ("Accepts", st.modalities_text(introspection)),
            ("Unloads when idle", st.instance_ttl_text(instance, pinned=pinned)),
            ("Priority", st.priority_label(instance.priority)),
            ("Port", str(instance.port) if instance.port is not None else st.UNKNOWN),
            ("Engine", _build_text(instance, introspection)),
        ]
        if st.is_speculative(introspection):
            facts.append(("Draft model", "In use (speculative decoding)"))
        slower = st.fp4_plan_note(instance)
        if slower:
            # Informative, never alarming (D9): the model runs correctly here.
            facts.append(("Prompt reading", f"{slower}. Writing speed is not affected"))
        n.fill_facts(self.facts, facts)
        self.slots.set_text(
            "\n".join(st.slot_line(slot) for slot in st.activity_slot_rows(introspection) or [])
        )


def _loaded_section(ctx: GuiContext, go: Go) -> None:
    from studioforge.gui.tabs import dashboard

    in_flight = {"busy": False}
    shown: dict[str, _Row] = {}
    drawn: dict[str, Any] = {"ids": None}
    with n.Tag("section", cls="ui-settings-group"):
        n.Tag("h2", "Loaded models", cls="ui-settings-group__title")
        stale = n.note(cls="sf-warn").props('aria-live="polite"')
        container = n.Tag("div", cls="sf-box sf-models")

    def paint(entries: list[Any]) -> None:
        ids = [str(instance.model_id) for instance, _, _ in entries]
        if ids != drawn["ids"]:
            drawn["ids"] = ids
            shown.clear()
            container.clear()
            with container:
                if not ids:
                    with n.Tag("div", cls="sf-row"):
                        with n.Tag("div", cls="sf-row__text"):
                            n.Tag("strong", "Nothing is loaded")
                            n.note("A model loads when a program first asks for it.")
                        n.button(
                            "Open Models",
                            lambda: go(nav.Location(nav.MODELS)),
                            variant="primary",
                        )
                for model_id in ids:
                    shown[model_id] = _Row(ctx, model_id, refresh, go)
        if not entries:
            return
        # Once per repaint, not once per row: ``active()`` reads disk.
        active_engine = dashboard._active_engine_tag(ctx)
        for instance, introspection, pinned in entries:
            shown[str(instance.model_id)].update(instance, introspection, pinned, active_engine)

    async def refresh() -> None:
        if not element_alive(container) or in_flight["busy"]:
            return
        in_flight["busy"] = True
        try:
            entries = await dashboard._loaded_state(ctx)
        except Exception as exc:  # noqa: BLE001 - keep the last good rows, say so once
            stale.set_text(st.poll_failure_note(exc))
            return
        finally:
            in_flight["busy"] = False
        if not element_alive(container):
            return
        stale.set_text("")
        paint(entries)

    # First paint from the supervisor alone (no round trip to each child), so the page is
    # never blank; the timer then adds what only the child can say (slots, build, context).
    paint([(instance, None, _is_pinned(ctx, instance)) for instance in _instances(ctx)])
    ui.timer(ctx.refresh_interval, refresh)
    ui.timer(0.1, refresh, once=True)


def _is_pinned(ctx: GuiContext, instance: Any) -> bool:
    try:
        record = ctx.registry.resolve(instance.model_id) if ctx.registry is not None else None
        return bool(record.settings.pinned) if record is not None else False
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# Graphics cards
# ---------------------------------------------------------------------------


class _Card:
    """One graphics card, kept up to date in place."""

    def __init__(self, gpu: Any) -> None:
        with n.Tag("div", cls="sf-box sf-gpu"):
            with n.Tag("div"):
                n.Tag("strong", str(gpu.name), cls="sf-gpu__name")
                self.sub = n.note()
            self.bar = n.Tag("progress", cls="ui-progress", max=100, value=0)
            self.free = n.Tag("p", cls="sf-gpu__free")
            self.what = n.note(cls="sf-pre")

    def update(self, gpu: Any, instances: list[Any], leases: list[Any]) -> None:
        percent = round(st.vram_fraction(gpu) * 100)
        self.bar.attr("value", str(percent))
        self.bar.attr("aria-label", f"Card {gpu.index} memory used: {percent} percent")
        self.free.set_text(sv.gpu_memory_text(gpu))
        self.sub.set_text(sv.gpu_quiet_line(gpu))
        self.what.set_text("\n".join(sv.gpu_occupant_lines(gpu, instances, leases)))


def _gpu_section(ctx: GuiContext) -> None:
    cards: dict[int, _Card] = {}
    drawn: dict[str, Any] = {"cards": None}
    with n.Tag("section", cls="ui-settings-group"):
        n.Tag("h2", "Graphics cards", cls="ui-settings-group__title")
        empty = n.note()
        container = n.Tag("div", cls="sf-gpus")
        with n.fold("Exact figures"):
            figures = n.note(cls="sf-mono sf-pre")

    def refresh() -> None:
        if not element_alive(container):
            return
        gpus = _gpus(ctx)
        instances = _instances(ctx)
        leases = _leases(ctx)
        try:
            from studioforge.core.gpu import system_ram

            total, used = system_ram()
        except Exception:  # noqa: BLE001
            total, used = (0, 0)
        backend = getattr(ctx.probe, "backend", "unknown")
        empty.set_text(
            ""
            if gpus
            else f"No graphics card found (asked {backend}). The server still answers, but it "
            "cannot load a model."
        )
        names = [(int(gpu.index), str(gpu.name)) for gpu in gpus]
        if names != drawn["cards"]:
            drawn["cards"] = names
            cards.clear()
            container.clear()
            with container:
                for gpu in gpus:
                    cards[int(gpu.index)] = _Card(gpu)
        for gpu in gpus:
            cards[int(gpu.index)].update(gpu, instances, leases)
        figures.set_text(
            "\n".join(
                [f"{st.gpu_headline(gpu)}: {'; '.join(st.gpu_detail_lines(gpu))}" for gpu in gpus]
                + [st.ram_text(total, used)]
            )
        )

    refresh()
    ui.timer(ctx.refresh_interval, refresh)


def _plan_section(ctx: GuiContext) -> None:
    """Who has which card until when (docs/BROKER.md section 20); nothing without a broker."""
    from studioforge.gui import broker_view as bv
    from studioforge.gui.tabs import broker_panel

    runtime = getattr(ctx.api_state, "broker", None)
    if runtime is None:
        return
    drawn: dict[str, Any] = {"busy": False, "rows": None, "facts": None}
    with n.Tag("section", cls="ui-settings-group"):
        n.Tag("h2", "Plan", cls="ui-settings-group__title")
        stale = n.note(cls="sf-warn").props('aria-live="polite"')
        cards = n.Tag("div", cls="sf-gpus")
        facts = n.Tag("div", cls="sf-box sf-gpus")
        watching = n.note()

    async def refresh() -> None:
        if drawn["busy"] or not element_alive(cards) or not broker_panel.on_screen(cards):
            return
        drawn["busy"] = True
        try:
            plan = await broker_panel.in_worker(lambda: broker_panel.read_plan(runtime))
            rows, lines = bv.plan_rows(plan), bv.plan_facts(plan)
        except Exception as exc:  # noqa: BLE001 - keep the last good picture, say so once
            if element_alive(stale):
                stale.set_text(st.poll_failure_note(exc))
            return
        finally:
            drawn["busy"] = False
        if not element_alive(cards):
            return
        stale.set_text("")
        watching.set_text(
            "Bookings are shown here and not enforced: the GPU queue only watches."
            if plan["mode"] == "observe"
            else ""
        )
        if rows != drawn["rows"]:
            drawn["rows"] = rows
            cards.clear()
            with cards:
                for row in rows:
                    with n.Tag("div", cls="sf-box sf-gpu"):
                        n.Tag("strong", row.title, cls=f"sf-gpu__name{' sf-warn' * row.warn}")
                        n.note("\n".join(row.lines), cls="sf-pre")
        if lines != drawn["facts"]:
            drawn["facts"] = lines
            facts.clear()
            with facts:
                for name, text, warn in lines:
                    with n.Tag("div"):
                        n.Tag("strong", name, cls="sf-gpu__name")
                        n.note(text, cls="sf-pre sf-warn" if warn else "sf-pre")

    ui.timer(max(broker_panel.MIN_REFRESH_S, ctx.refresh_interval), refresh)
    ui.timer(0.1, refresh, once=True)


def _ctx_text(instance: Any, introspection: dict[str, Any] | None) -> str:
    """The context the child really runs with; the plan's figure when it cannot be asked."""
    actual = st.actual_ctx_text(introspection)
    plan = getattr(instance, "plan", None)
    if actual == st.UNKNOWN and plan is not None and getattr(plan, "ctx_size", None):
        return f"{int(plan.ctx_size):,} tokens (planned)"
    return f"{int(actual):,} tokens" if actual.isdigit() else actual


def _slots_text(instance: Any, introspection: dict[str, Any] | None) -> str:
    text = st.activity_slots_text(introspection)
    plan = getattr(instance, "plan", None)
    if introspection is None and plan is not None and getattr(plan, "parallel", None):
        return str(plan.parallel)
    return text


def _build_text(instance: Any, introspection: dict[str, Any] | None) -> str:
    text = st.build_info_text(introspection)
    tag = getattr(instance, "resolved_engine_tag", None)
    return str(tag) if text == st.UNKNOWN and tag else text


__all__ = ["render", "uptime_text"]
