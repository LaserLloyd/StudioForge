"""The controls of the Settings tab: one row per setting, and how each one saves.

Two rules decide when something is written:

* A switch or an ordinary menu saves the moment it is changed, and says Saved beside itself.
* Typed values, and choices that can cut somebody off (who may reach the server, HTTPS),
  wait in one "Unsaved changes" bar with Discard and Save. They are written together, so
  half a change never is.

Every write goes through :func:`studioforge.gui.tabs.apply_config_updates`, the one path
every setting takes. A value that cannot be used is explained beside its field, in plain
words, and what was typed stays there.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Any, Final

from studioforge.gui import settings_map as smap
from studioforge.gui import state as st
from studioforge.gui.tabs import (
    GuiContext,
    apply_config_updates,
    error_text,
    viewer_is_local_admin,
    viewer_may_change_box,
)
from studioforge.gui.tabs import native as n
from studioforge.gui.tabs.widgets import confirm
from studioforge.logging import get_logger

log = get_logger(__name__)

#: The host menu's own value for "type an address".
OTHER_HOST: Final = "*"

#: What a viewer on another computer is told while nobody has to sign in.
REMOTE_PLAIN: Final = (
    "Settings can only be changed from the server itself until there is a sign-in. Open this "
    "panel there, or create an owner account or an admin key there, then sign in here."
)


class FieldError(ValueError):
    """What is wrong with a typed value, in words for the person who typed it."""


# ---------------------------------------------------------------------------
# What is saved, and what still waits for a restart
# ---------------------------------------------------------------------------


def saved_values(ctx: GuiContext) -> dict[str, Any]:
    """The settings as saved, with values that wait for a restart read from the file.

    The running configuration keeps the old port until the restart; a form drawn from it
    would show the old number right after somebody saved a new one.
    """
    from studioforge.config import saved_dump

    try:
        return saved_dump(ctx.config)
    except Exception as exc:  # noqa: BLE001 - an unreadable file must not hide the page
        log.debug("could not read the saved settings", error=str(exc))
        return dict(ctx.config.to_yaml_dict())


def local_only_keys() -> frozenset[str]:
    """Keys that only a signed-in viewer on this machine may change."""
    from studioforge.config import LOCAL_ONLY_CONFIG_PATHS

    return frozenset(f"{section}.{key}" for section, key in LOCAL_ONLY_CONFIG_PATHS)


@functools.cache
def registry() -> dict[str, Any]:
    """Every setting's type, limits and default, by key.

    Cached: it comes from source files that cannot change under a running process.
    """
    from studioforge.settings_schema import build_registry

    return {row.key: row for row in build_registry()}


def restart_pending(ctx: GuiContext) -> list[str]:
    """Settings that were saved since the server started and only count after a restart."""
    from studioforge.config import restart_required_for

    boot = ctx.boot_values
    if not boot:
        return []
    try:
        saved = saved_values(ctx)
        waiting = restart_required_for(boot, saved)
        if getattr(ctx.api_state, "broker", None) and saved["broker"]["mode"] != "off":
            # A running broker follows the setting at once (broker_runtime.follow_config).
            waiting = [key for key in waiting if key != "broker.mode"]
        return waiting
    except Exception as exc:  # noqa: BLE001 - a notice is never worth the page
        log.debug("could not compare with the start-up settings", error=str(exc))
        return []


# ---------------------------------------------------------------------------
# Values: shown, typed, checked
# ---------------------------------------------------------------------------


def _number_text(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def shown_text(kind: str, value: Any) -> str:
    """A saved value as its field shows it."""
    if value is None or kind == "secret":
        return ""
    if kind == "list":
        return ", ".join(str(item) for item in value)
    if kind in {"int", "float"}:
        return _number_text(value)
    return str(value)


def limits_text(limits: Mapping[str, Any]) -> str:
    """ "Use a number from 1 to 65535." from the setting's own limits."""
    low, above = limits.get("ge"), limits.get("gt")
    high, below = limits.get("le"), limits.get("lt")
    if low is not None and high is not None:
        return f"Use a number from {_number_text(low)} to {_number_text(high)}."
    parts = []
    if low is not None:
        parts.append(f"{_number_text(low)} or more")
    if above is not None:
        parts.append(f"more than {_number_text(above)}")
    if high is not None:
        parts.append(f"{_number_text(high)} or less")
    if below is not None:
        parts.append(f"less than {_number_text(below)}")
    return f"Use {' and '.join(parts)}." if parts else "Use a number."


def _within(value: float, limits: Mapping[str, Any]) -> bool:
    checks = {
        "ge": lambda bound: value >= bound,
        "gt": lambda bound: value > bound,
        "le": lambda bound: value <= bound,
        "lt": lambda bound: value < bound,
    }
    return all(
        checks[name](bound)
        for name, bound in limits.items()
        if name in checks and bound is not None
    )


_GROUPED = re.compile(r"^-?\d{1,3}(,\d{3})+$")


def parse_number(text: str, *, whole: bool, limits: Mapping[str, Any]) -> float | int:
    typed = text.strip().replace(" ", "").replace("\u00a0", "")
    if _GROUPED.match(typed):
        typed = typed.replace(",", "")
    try:
        number: float | int = float(typed)
    except ValueError:
        raise FieldError(f"“{text.strip()}” is not a number.") from None
    if number != number or number in (float("inf"), float("-inf")):
        raise FieldError(limits_text(limits))
    if whole:
        if not float(number).is_integer():
            raise FieldError("Use a whole number.")
        number = int(number)
    if not _within(number, limits):
        raise FieldError(limits_text(limits))
    return number


def friendly(unit: str, text: str) -> str:
    """The same amount in words people use: 600 seconds is "10 minutes"."""
    try:
        amount = float(text.strip().replace(",", ""))
    except ValueError:
        return ""
    if unit == "of 1":
        return f"{amount * 100:g}%" if 0 <= amount <= 1 else ""
    if unit == "seconds":
        if amount < 120:
            return ""
        for size, one, many in ((86400, "day", "days"), (3600, "hour", "hours")):
            if amount >= size and amount % (size / 2) == 0:
                count = amount / size
                return f"{count:g} {one if count == 1 else many}"
        return f"{amount / 60:.3g} minutes" if amount < 60 * 1000 else ""
    if unit == "bytes" and amount >= 1024 * 1024:
        return f"{amount / 1024**2:.4g} MiB"
    if unit == "MiB" and amount >= 1024:
        return f"{amount / 1024:.3g} GiB"
    return ""


# ---------------------------------------------------------------------------
# Errors from the server, put beside the field they are about
# ---------------------------------------------------------------------------

_PREFIX = re.compile(r"^.*?\(nothing was saved\):\s*")
_GOT = re.compile(r"\s*\[got .*\]\s*$")
#: A "; " that is not inside a "[got ...; allowed: ...]" note.
_NEXT_ERROR = re.compile(r";\s+(?=[^\[\]]*(?:\[|$))")
_KEY = re.compile(r"\b[a-z_]+(?:\.[a-z_]+)+\b")

NEEDS_ADMIN = (
    "Create an owner account or an admin key first, under Accounts and keys. Without one, "
    "anyone on your network could run this server."
)
THIS_COMPUTER_ONLY = (
    "For safety this can only be changed from this computer, signed in as an owner or with "
    "an admin key."
)

#: What the server's validator says, and what a person can do about it. The first match wins.
_PLAIN: Final[tuple[tuple[re.Pattern[str], str], ...]] = (
    (re.compile(r"'auto'"), "Enter a whole number, or auto."),
    (re.compile(r"needs both server\.tls"), "Add the certificate file and its private key file."),
    (re.compile(r"requires explicit server\.cors_origins"), "Name the websites first, without *."),
    (re.compile(r"child_port_start must be"), "The first port must be lower than the last."),
    (re.compile(r"child port range"), "That port is in the range used for loaded models."),
    (
        re.compile(r"which this server will not call"),
        (
            "This server may not send there. Use this computer, a tailnet address, or a computer "
            "listed under Graphics cards, Sharing rules."
        ),
    ),
    (re.compile(r"points at a file"), "That is a file. Give the folder it is in."),
    (re.compile(r"non-root path"), "Use a path such as /mcp."),
    (re.compile(r"must be at least (\d+) characters"), "Use at least {0} characters."),
    (re.compile(r"collides with ([\w.]+)"), "Another part of this server uses it: “{0}”."),
    (re.compile(r"should be (?:a valid|an?) (?:integer|number)"), "Enter a number."),
)


def _reason(text: str) -> str:
    """The server's reason in plain words; its own words when there is no better."""
    for pattern, plain in _PLAIN:
        found = pattern.search(text)
        if found:
            return plain.format(*(smap.label_for(group) for group in found.groups()))
    out = _GOT.sub("", text).replace(" (nothing was saved)", "").strip()
    out = re.sub(r"^(?:\(root\)|[a-z_]+(?:\.[\w-]+)+):\s*", "", out)
    out = _KEY.sub(lambda m: _quoted(m.group(0)), out)
    out = out[:1].upper() + out[1:]
    return out if out.endswith((".", "!", "?")) else out + "."


def _quoted(key: str) -> str:
    label = smap.label_for(key)
    return key if label == key else f"“{label}”"


def split_errors(exc: BaseException, keys: list[str]) -> tuple[dict[str, str], str]:
    """``({key: message}, the rest)`` from a refused save.

    The server names each key it refuses; a message about something else stays whole and
    goes on the save bar.
    """
    code = str(getattr(exc, "code", "") or "")
    if code == "auth_required_for_remote_bind":
        hosts = [key for key in ("server.host", "gui.host", "watchdog.host") if key in keys]
        return (dict.fromkeys(hosts, NEEDS_ADMIN), "") if hosts else ({}, NEEDS_ADMIN)
    if code == "local_only_setting":
        named = (getattr(exc, "details", None) or {}).get("keys") or []
        hits = [key for key in keys if key in named]
        return (dict.fromkeys(hits, THIS_COMPUTER_ONLY), "") if hits else ({}, THIS_COMPUTER_ONLY)
    if code == "remote_admin_requires_credential":
        return ({keys[0]: REMOTE_PLAIN}, "") if len(keys) == 1 else ({}, REMOTE_PLAIN)
    message = error_text(exc)
    param = str(getattr(exc, "param", "") or "")
    if param and param in keys:
        return {param: _reason(message)}, ""
    found: dict[str, str] = {}
    rest: list[str] = []
    for part in _NEXT_ERROR.split(_PREFIX.sub("", message)):
        reason = _reason(part)
        about = [key for key in keys if key in part]
        if not about and "server.tls" in part:
            about = [key for key in keys if key.startswith("server.tls")]
        for key in about:
            found.setdefault(key, reason)
        if not about:
            rest.append(reason)
    if found:
        return found, ""
    if len(keys) == 1:
        return {keys[0]: " ".join(rest)}, ""
    return {}, " ".join(rest)


# ---------------------------------------------------------------------------
# The form
# ---------------------------------------------------------------------------


@dataclass
class Field:
    """One control on the page."""

    row: smap.Row
    kind: str
    saved: str | bool
    options: tuple[str, ...] = ()
    limits: Mapping[str, Any] = dc_field(default_factory=dict)
    nullable: bool = False
    save_mode: str = "bar"
    raw: str | bool = ""
    error: str = ""
    control: Any = None
    other: Any = None  # the address box of a host menu
    unit: Any = None
    badge: Any = None
    section: str = ""
    #: For a control that stands for part of a setting (one card in a list of cards): how to
    #: read its part from what is saved, and which setting to write for a new value.
    read_own: Callable[[], Any] | None = None
    write_own: Callable[[Any], dict[str, Any]] | None = None

    @property
    def key(self) -> str:
        return self.row.key

    @property
    def dirty(self) -> bool:
        return self.raw != self.saved

    def parse(self) -> Any:
        """The value to save, or :class:`FieldError`."""
        if self.kind == "bool":
            return bool(self.raw)
        text = str(self.raw).strip()
        if self.kind == "list":
            return st.coerce_config_value("list", text)
        if not text:
            if self.nullable:
                return None
            raise FieldError(
                "Enter a number." if self.kind in {"int", "float"} else "This cannot be empty."
            )
        if self.kind in {"int", "float"}:
            return parse_number(text, whole=self.kind == "int", limits=self.limits)
        if self.kind == "text" and text.lstrip("-").isdigit():
            # ``4`` in a field that also takes ``auto``.
            return int(text)
        return text


def updates_for(field: Field) -> dict[str, Any]:
    """``{config key: value}`` that saves what the control shows now."""
    value = field.parse()
    return field.write_own(value) if field.write_own is not None else {field.key: value}


class SettingsForm:
    """Every control of one open Settings tab, and its save bar."""

    def __init__(self, ctx: GuiContext) -> None:
        self.ctx = ctx
        self.values = saved_values(ctx)
        self.specs = st.spec_by_key(st.config_field_specs())
        self.registry = registry()
        self.fields: dict[str, Field] = {}
        self.section = ""  # the section being drawn
        #: Drawn under a control, by config key: Show, Copy and Clear for a secret.
        self.tools: dict[str, Callable[[Field], Any]] = {}
        self.may_change = viewer_may_change_box(ctx)
        self.on_saved: list[Callable[[list[str]], Any]] = []
        self.on_unsaved: Callable[[bool], Any] | None = None
        self.bar: Any = None
        self.bar_text: Any = None
        self.bar_save: Any = None
        self.saving = False
        #: Turns the values of a map's own fields into the one value that is saved.
        self.composites: dict[str, Callable[[dict[str, Any]], Any]] = {
            "models.ttl_by_priority": self._ttl_map,
            "planner.reserved_mb": self._reserve_map,
        }

    # -- reading -----------------------------------------------------------

    def saved_value(self, key: str) -> Any:
        value: Any = self.values
        for part in key.split("."):
            if not isinstance(value, Mapping):
                return None
            value = value.get(part, value.get(int(part)) if part.isdigit() else None)
        return value

    def _ttl_map(self, parts: dict[str, Any]) -> dict[int, int]:
        return st.ttl_by_priority_map({int(key): value for key, value in parts.items()})

    def _reserve_map(self, parts: dict[str, Any]) -> dict[int, int]:
        return st.reserved_mb_map({int(key): value for key, value in parts.items()})

    def read(self, field: Field) -> str | bool:
        """The saved value as the field shows it."""
        value = field.read_own() if field.read_own is not None else self.saved_value(field.key)
        return bool(value) if field.kind == "bool" else shown_text(field.kind, value)

    # -- drawing -----------------------------------------------------------

    def describe(self, row: smap.Row) -> Field:
        """The field behind a row, from the config model: kind, limits, saved value."""
        spec = self.specs.get(row.key)
        meta = self.registry.get(row.key)
        if smap.base_key(row.key) != row.key:
            kind, options, nullable = "int", (), True
            limits: Mapping[str, Any] = {"ge": 0}
        elif spec is not None:
            kind, options = spec.kind, spec.options
            limits = dict(meta.constraints) if meta else {}
            nullable = bool(meta and "null" in str(meta.type))
        else:  # the nested HTTPS settings
            choices = tuple(str(c) for c in (meta.choices if meta and meta.choices else ()))
            kind, options = ("select", choices) if choices else ("text", ())
            limits, nullable = {}, not choices
        at_once = kind in {"bool", "select"} or row.control == "model"
        mode = row.save or ("now" if at_once else "bar")
        return Field(
            row=row,
            kind=kind,
            saved="",
            options=options,
            limits=limits,
            nullable=nullable,
            save_mode=mode,
        )

    def tooltip(self, key: str) -> str:
        """The config key and the developer's note, for the label's tooltip."""
        whole = smap.base_key(key)
        meta = self.registry.get(whole)
        note = str(meta.description) if meta and meta.description else ""
        if not note:
            note = st.CONFIG_FIELD_HELP.get(whole, "")
        restart = " Takes effect after a restart." if self.needs_restart(whole) else ""
        return f"{whole}: {note}{restart}" if note or restart else whole

    def needs_restart(self, key: str) -> bool:
        meta = self.registry.get(smap.base_key(key))
        return bool(meta and meta.restart_required)

    def draw_row(self, row: smap.Row) -> Field:
        return self.place(self.describe(row))

    def place(self, field: Field) -> Field:
        """One setting: its words, its control, and where its state is said."""
        row = field.row
        field.saved = field.raw = self.read(field)
        field.section = self.section
        self.fields[row.key] = field
        whole = smap.base_key(row.key)
        row_el = n.Tag("div", cls="ui-setting", id=smap.row_id(row.key))
        row_el._props["data-keywords"] = f"{whole} {whole.replace('_', ' ')} {row.keywords}"
        locked = not self.may_change or (
            whole in local_only_keys() and not viewer_is_local_admin(self.ctx)
        )
        with row_el:
            text = n.Tag("div", cls="ui-setting__text")
            with n.Tag("div", cls="ui-setting__control"):
                desc = f"{smap.row_id(row.key)}-desc" if row.help else ""
                self._draw_control(field, desc)
                if row.unit:
                    field.unit = n.Tag("span", cls="sf-unit")
                    self._paint_unit(field)
                draw_tools = self.tools.get(row.key)
                if draw_tools is not None:
                    draw_tools(field)
            with text:
                target = field.control.html_id
                title = n.esc(self.tooltip(row.key), quote=True)
                with n.Tag("div", cls="ui-setting__label"):
                    n.markup(
                        f'<label for="{target}" title="{title}">{n.esc(row.label)}</label>',
                        tag="span",
                        cls="sf-contents",
                    )
                    field.badge = n.Tag(
                        "span", "Restart needed", cls="ui-badge ui-badge--warning", hidden=True
                    )
                if row.help:
                    n.Tag("p", row.help, cls="ui-setting__desc", id=desc)
        if locked:
            for control in (field.control, field.other):
                if control is not None:
                    control.disable()
        return field

    def _draw_control(self, field: Field, desc: str) -> None:
        row = field.row
        if field.kind == "bool":
            field.control = n.switch(
                bool(field.saved),
                described_by=desc,
                on_change=lambda value: self.changed_now(field, value),
            )
        elif row.control == "host":
            self._draw_host(field, desc)
        elif row.control == "model" and self._model_ids():
            choices = {"": "Nothing: the program must name one"}
            choices.update({model: model for model in self._model_ids()})
            if field.saved and str(field.saved) not in choices:
                choices[str(field.saved)] = f"{field.saved} (not in the library now)"
            field.kind = "select"
            field.nullable = True
            field.control = n.select(
                choices,
                str(field.saved),
                described_by=desc,
                on_change=lambda value: self.changed_now(field, value),
            )
        elif field.kind == "select":
            choices = {value: row.options.get(value, value) for value in field.options}
            if str(field.saved) not in choices:
                choices[str(field.saved)] = str(field.saved)
            field.control = n.select(
                choices,
                str(field.saved),
                described_by=desc,
                on_change=lambda value: self.chosen(field, value),
            )
        else:
            secret = field.kind == "secret"
            field.control = n.text_input(
                str(field.saved),
                kind="password" if secret else "text",
                mode={"int": "numeric", "float": "decimal"}.get(field.kind, ""),
                placeholder=self._secret_hint(row.key) if secret else row.empty,
                described_by=desc,
                on_input=lambda value: self.typed(field, value),
                on_enter=self.save_all,
            )
            if secret:
                # "off" is ignored for password boxes; this is the value browsers respect.
                field.control._props["autocomplete"] = "new-password"
            if field.kind in {"int", "float"} or row.key == "engine.cache_ram_mb":
                field.control.classes("sf-num")

    def _model_ids(self) -> list[str]:
        try:
            return sorted(str(record.id) for record in self.ctx.registry.all())
        except Exception:  # noqa: BLE001 - no library yet: a plain field
            return []

    def _secret_hint(self, key: str) -> str:
        return "Type a new one to replace it" if self.saved_value(key) else "Not set"

    def _draw_host(self, field: Field, desc: str) -> None:
        """This computer, the network, or an address of their own."""
        saved = str(field.saved)
        choices = dict(smap.HOST_LABELS)
        if saved not in choices:
            choices[saved] = f"Only through {saved}"
        choices[OTHER_HOST] = "Another address…"

        def pick(value: str) -> None:
            other = value == OTHER_HOST
            field.other.attr("hidden", not other)
            self.typed(field, "" if other else value)
            if other:
                n.run_js(f"getHtmlElement({field.other.id})?.focus()")

        field.control = n.select(choices, saved, described_by=desc, on_change=pick)
        field.other = n.text_input(
            "",
            placeholder="192.0.2.10",
            label=f"{field.row.label}: the address",
            on_input=lambda value: self.typed(field, value.strip()),
            on_enter=self.save_all,
        ).attr("hidden", True)

    def _paint_unit(self, field: Field) -> None:
        if field.unit is None:
            return
        unit = field.row.unit
        words = friendly(unit, str(field.raw))
        shown = "" if unit == "of 1" else unit
        field.unit.set_text(" · ".join(part for part in (shown, words) if part))

    def draw_bar(self) -> None:
        """The "Unsaved changes" bar. Hidden until something typed differs from what is saved."""
        self.bar = n.Tag("div", cls="ui-savebar", role="region", hidden=True)
        self.bar._props["aria-label"] = "Unsaved changes"
        with self.bar:
            self.bar_text = n.Tag("span", cls="ui-savebar__text", role="status")
            n.button("Discard", self.discard, small=False)
            self.bar_save = n.button("Save", self.save_all, variant="primary", small=False)

    # -- state -------------------------------------------------------------

    @property
    def dirty(self) -> list[Field]:
        return [field for field in self.fields.values() if field.dirty]

    def say(self, field: Field, state: str | None, message: str = "") -> None:
        """Saving, Saved or what is wrong, beside the control (ThemeForge's own script)."""
        field.error = message if state == "error" else ""
        n.run_js(
            f"(() => {{ const r = document.getElementById({smap.row_id(field.key)!r}); "
            "if (r && window.UIComponents) UIComponents.settingState(r, "
            f"{_js(state)}, {_js(message or None)}); }})()"
        )

    def typed(self, field: Field, value: str) -> None:
        """A value being typed: kept, and offered in the bar. Nothing is written."""
        field.raw = value
        self._paint_unit(field)
        if field.error:
            self.say(field, None)
        self.paint_bar()

    def retype(self, typed: Mapping[str, str]) -> None:
        """Put back what was typed and not saved, after its fields were drawn again."""
        for key, text in typed.items():
            field = self.fields.get(key)
            if field is not None:
                field.raw = text
                n.set_value(field.control, text)
                self._paint_unit(field)
        self.paint_bar()

    def chosen(self, field: Field, value: str) -> Any:
        if field.save_mode == "bar":
            self.typed(field, value)
            return None
        return self.changed_now(field, value)

    def paint_bar(self, error: str = "") -> None:
        dirty = self.dirty
        if self.bar is None:
            return
        self.bar.attr("hidden", not dirty)
        self.bar.attr("data-state", "error" if error and dirty else None)
        names = [field.row.label for field in dirty]
        shown = ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")
        self.bar_text.set_text(error or f"Not saved yet: {shown}")
        n.run_js(f"window.SFSettings && SFSettings.unsaved({_js(bool(dirty))})")
        if self.on_unsaved is not None:
            self.on_unsaved(bool(dirty))

    def _show_in_field(self, field: Field) -> None:
        """Put the field's saved value back on screen."""
        if field.other is not None:
            field.other.attr("hidden", True)
        n.set_value(field.control, field.saved)

    def reread(self) -> None:
        """Take what is saved now as the starting point, keeping what is being typed."""
        self.values = saved_values(self.ctx)
        waiting = set(restart_pending(self.ctx))
        for field in self.fields.values():
            fresh = self.read(field)
            if field.badge is not None:
                field.badge.attr("hidden", smap.base_key(field.key) not in waiting)
            if field.kind == "secret":
                n.run_js(
                    f"(() => {{ const e = getHtmlElement({field.control.id}); "
                    f"if (e) e.placeholder = {_js(self._secret_hint(field.key))}; }})()"
                )
            if fresh == field.saved:
                continue
            untouched = not field.dirty
            field.saved = fresh
            if untouched:
                field.raw = fresh
                self._show_in_field(field)
                self._paint_unit(field)

    # -- saving ------------------------------------------------------------

    def discard(self) -> None:
        for field in self.dirty:
            field.raw = field.saved
            self._show_in_field(field)
            self._paint_unit(field)
            self.say(field, None)
        self.paint_bar()

    async def changed_now(self, field: Field, value: str | bool) -> None:
        """A switch or a menu: written at once, put back if the server refuses."""
        if value == field.saved:
            return
        word = str(value).lower() if isinstance(value, bool) else value
        asked = field.row.confirm.get(word)
        if asked is not None:
            title, body, action = asked
            if not await confirm(title, body, action=action):
                self._show_in_field(field)
                return
        field.raw = value
        self.say(field, "saving")
        try:
            result = await apply_config_updates(self.ctx, updates_for(field))
        except Exception as exc:  # noqa: BLE001 - said beside the control
            errors, rest = split_errors(exc, [field.key])
            field.raw = field.saved
            self._show_in_field(field)
            self.say(field, "error", errors.get(field.key) or rest)
            self.paint_bar()
            return
        field.saved = field.raw = value
        self.finished([field], result)

    def pending_updates(self) -> tuple[dict[str, Any], dict[str, str]]:
        """``({key: value}, {field key: problem})`` for everything typed and not saved."""
        updates: dict[str, Any] = {}
        problems: dict[str, str] = {}
        maps: set[str] = set()
        for field in self.dirty:
            whole = smap.base_key(field.key)
            try:
                if whole in self.composites:
                    field.parse()
                    maps.add(whole)
                else:
                    updates.update(updates_for(field))
            except FieldError as exc:
                problems[field.key] = str(exc)
        for whole in sorted(maps):
            # From what is saved: a card that is switched off now keeps its own entry.
            parts = {str(key): value for key, value in (self.saved_value(whole) or {}).items()}
            try:
                for field in self.fields.values():
                    if smap.base_key(field.key) == whole:
                        parts[field.key.rsplit(".", 1)[1]] = field.parse()
                updates[whole] = self.composites[whole](parts)
            except FieldError:
                continue  # already in ``problems``: that field is dirty
        return updates, problems

    async def save_all(self) -> None:
        """Write everything in the bar together, or nothing."""
        waiting = self.dirty
        if not waiting or self.saving:
            return
        updates, problems = self.pending_updates()
        if problems:
            self.refuse(waiting, problems, "")
            return
        self.saving = True
        self.bar_save.disable()
        self.bar_text.set_text("Saving…")
        try:
            result = await apply_config_updates(self.ctx, updates)
        except Exception as exc:  # noqa: BLE001 - said beside the fields it is about
            by_key, rest = split_errors(exc, list(updates))
            problems = {
                field.key: by_key[smap.base_key(field.key)]
                for field in waiting
                if smap.base_key(field.key) in by_key
            }
            self.refuse(waiting, problems, rest)
            return
        finally:
            self.saving = False
            self.bar_save.enable()
        for field in waiting:
            if field.kind == "secret":
                field.raw = field.saved = ""
                n.set_value(field.control, "")
            else:
                field.saved = field.raw
        self.finished(waiting, result)

    def refuse(self, fields: list[Field], problems: dict[str, str], rest: str) -> None:
        """Nothing was saved: each problem beside its field, and the first one in view."""
        for field in fields:
            if field.key in problems:
                self.say(field, "error", problems[field.key])
            elif field.error:
                self.say(field, None)
        if rest:
            text = f"Nothing was saved. {rest}"
        elif len(problems) == 1:
            label = smap.label_for(next(iter(problems)))
            text = f"Nothing was saved. Check {label}."
        else:
            text = f"Nothing was saved. Check {len(problems)} settings."
        self.paint_bar(error=text)
        if problems:
            first = smap.row_id(next(iter(problems)))
            n.run_js(f"window.SFSettings && SFSettings.show({_js(first)}, true)")

    def finished(self, fields: list[Field], result: Mapping[str, Any]) -> None:
        """Say Saved, and bring everything that shows a setting up to date."""
        restart = {str(key) for key in result.get("restart_required") or []}
        self.reread()
        for field in fields:
            later = smap.base_key(field.key) in restart
            self.say(field, "saved", "Saved, used after a restart" if later else "")
        self.paint_bar()
        self.changed_elsewhere([smap.base_key(field.key) for field in fields])

    def changed_elsewhere(self, keys: list[str]) -> None:
        """Tell the rest of the page that settings were saved (also by a panel's button)."""
        for hook in list(self.on_saved):
            try:
                hook(keys)
            except Exception as exc:  # noqa: BLE001 - a stale line is not a failed save
                log.warning("a settings panel could not refresh", error=str(exc))

    async def save_key(self, key: str, value: Any) -> dict[str, Any]:
        """Save one setting from a button (Clear, Generate), then redraw what shows it."""
        result = await apply_config_updates(self.ctx, {key: value})
        self.reread()
        self.paint_bar()
        self.changed_elsewhere([key])
        return result


def _js(value: Any) -> str:
    return json.dumps(value)


__all__ = [
    "Field",
    "FieldError",
    "SettingsForm",
    "friendly",
    "limits_text",
    "parse_number",
    "registry",
    "restart_pending",
    "saved_values",
    "shown_text",
    "split_errors",
    "updates_for",
]
