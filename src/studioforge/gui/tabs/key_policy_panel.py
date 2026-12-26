"""What a key counts as: the "Priority" form of the Keys page (D101).

Drawn only while a policy layer is installed (:mod:`studioforge.key_policy`). The row it
edits is that layer's ``key_policy``: which tenants the key may act as, the one it is when
it does not say, a cap on its priority, and rules that recognise a tenant by the model a
request names, for a key several programs still share. The layer checks and stores the
row; this module only turns it into a form and back, and leaves every field it does not
know as it was.
"""

from __future__ import annotations

import re
from typing import Any

from nicegui import ui

from studioforge.errors import StudioForgeError
from studioforge.gui.tabs import (
    GuiContext,
    audit_panel,
    notify_error,
    require_local_admin,
    viewer_actor,
)

PRIORITIES = {
    1: "1: a person is waiting",
    2: "2: a person asked for it",
    3: "3: background work",
}
_UNSET = 0
_TENANT = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")


def _bad(message: str) -> StudioForgeError:
    return StudioForgeError(message, code="invalid_request", status_code=400)


def tenant_line(tenant: dict[str, Any]) -> str:
    """``bench: normally 3, at best 2`` for one of ``describe_key``'s tenants."""
    return (
        f"{tenant.get('name')}: normally {tenant.get('default_priority')}, "
        f"at best {tenant.get('priority_ceiling')}"
    )


def rule_from_form(models: str, tenant: str, default: int, ceiling: int) -> dict[str, Any]:
    """One model rule; the two priorities are left out when not chosen."""
    patterns = [m.strip() for m in re.split(r"[,\n]", models or "") if m.strip()]
    name = (tenant or "").strip()
    if not patterns:
        raise _bad("A model rule needs at least one model id (* and ? are wildcards).")
    if not _TENANT.fullmatch(name):
        raise _bad(f"'{name}' is not a tenant id: use small letters, digits, dots and dashes.")
    rule: dict[str, Any] = {"models": patterns, "tenant": name}
    if default:
        rule["default_priority"] = int(default)
    if ceiling:
        rule["priority_ceiling"] = int(ceiling)
    return rule


def edited_row(
    row: dict[str, Any],
    key_id: str,
    *,
    tenants: list[str],
    default_tenant: str,
    ceiling: int,
    rules: list[dict[str, Any]],
) -> dict[str, Any]:
    """``row`` with the form's fields in it; the others (``networks``) are kept."""
    names = list(dict.fromkeys(t.strip() for t in tenants if t and t.strip()))
    default = (default_tenant or "").strip()
    if not names:
        raise _bad("Choose at least one tenant this key may act as.")
    for name in names:
        if not _TENANT.fullmatch(name):
            raise _bad(f"'{name}' is not a tenant id: use small letters, digits, dots and dashes.")
    if default not in names:
        raise _bad("The tenant it is by default must be one of those it may act as.")
    changed = {
        **row,
        "key_id": key_id,
        "tenants": names,
        "default_tenant": default,
        "priority_ceiling": int(ceiling) if ceiling else None,
        "model_rules": rules,
    }
    if not rules and "model_rules" not in row:
        del changed["model_rules"]
    return changed


def save_policy(ctx: GuiContext, key_id: str, row: dict[str, Any]) -> dict[str, Any]:
    """Admin check, hand over, audit line."""
    require_local_admin(ctx, "change a key's priority", audit=False)
    stored: dict[str, Any] = ctx.api_state.accounts.policy.set_policy(key_id, row, viewer_actor())
    audit_panel(
        ctx,
        "panel.key.policy",
        f"id={key_id} tenants={','.join(row['tenants'])} ceiling={row['priority_ceiling'] or '-'}",
    )
    return stored


def policy_dialog(ctx: GuiContext, key: dict[str, Any], refresh: Any) -> None:
    policy = ctx.api_state.accounts.policy
    described = policy.describe(key["id"], key["scope"]) or {}
    row = policy.get_policy(key["id"])
    if row is None:
        ui.notify(
            "The priority settings of this key could not be read. The key itself works; the "
            "server log says why.",
            type="warning",
            multi_line=True,
        )
        return
    known = [t for t in described.get("tenants") or [] if isinstance(t, dict) and t.get("name")]
    chosen = [str(t) for t in row.get("tenants") or []]
    options = list(dict.fromkeys([*chosen, *(str(t["name"]) for t in known)]))
    priorities = {_UNSET: "Not set", **PRIORITIES}
    rule_rows: list[dict[str, Any]] = []

    with ui.dialog() as dialog, ui.card().classes("min-w-[min(28rem,95vw)] max-w-[46rem]"):
        ui.label(f"Priority of '{key['name']}'").classes("font-medium")
        if described.get("summary"):
            ui.label(str(described["summary"])).classes("text-sm opacity-80")
        if known:
            ui.label("; ".join(tenant_line(t) for t in known)).classes("text-xs opacity-70")
        tenants = ui.select(
            options,
            value=chosen,
            label="May act as these tenants (type to add one)",
            multiple=True,
            with_input=True,
            new_value_mode="add-unique",
        ).props("dense outlined use-chips")
        default = ui.input(
            "Counts as this one when it does not say", value=str(row.get("default_tenant") or "")
        ).props('dense outlined autocomplete="off"')
        ceiling = ui.select(
            {**priorities, _UNSET: "No extra limit"},
            value=row.get("priority_ceiling") or _UNSET,
            label="Best priority this key can reach",
        ).props("dense outlined")
        ui.label("Rules by model").classes("text-sm font-medium")
        ui.label(
            "For a key several programs share: a request that names one of these models counts as "
            "the tenant beside it. The first rule that fits is used. They do not apply to leases."
        ).classes("text-xs opacity-70")
        rules_box = ui.column().classes("w-full gap-1")

        def add_rule(rule: dict[str, Any] | None = None) -> None:
            rule = rule or {}
            with rules_box, ui.row().classes("w-full items-center gap-2 no-wrap") as line:
                fields: dict[str, Any] = {
                    "models": ui.input(
                        "Model ids, with commas", value=", ".join(rule.get("models") or [])
                    ),
                    "tenant": ui.input("Tenant", value=str(rule.get("tenant") or "")),
                    "default": ui.select(
                        priorities, value=rule.get("default_priority") or _UNSET, label="Normally"
                    ),
                    "ceiling": ui.select(
                        priorities, value=rule.get("priority_ceiling") or _UNSET, label="At best"
                    ),
                }
                for field in fields.values():
                    field.props("dense outlined")

                def drop() -> None:
                    rule_rows.remove(fields)
                    line.delete()

                ui.button(icon="close", on_click=drop).props(
                    'flat dense aria-label="Remove this rule"'
                )
            rule_rows.append(fields)

        for existing in row.get("model_rules") or []:
            add_rule(existing)
        ui.button("Add a rule", icon="add", on_click=lambda: add_rule()).props("flat dense")

        def save() -> None:
            try:
                rules = [
                    rule_from_form(
                        f["models"].value, f["tenant"].value, f["default"].value, f["ceiling"].value
                    )
                    for f in rule_rows
                ]
                save_policy(
                    ctx,
                    key["id"],
                    edited_row(
                        row,
                        key["id"],
                        tenants=list(tenants.value or []),
                        default_tenant=default.value or "",
                        ceiling=ceiling.value,
                        rules=rules,
                    ),
                )
            except Exception as exc:  # noqa: BLE001
                notify_error(exc, what="save the priority")
                return
            ui.notify(f"Priority of '{key['name']}' saved.", type="positive")
            dialog.close()
            refresh()

        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Cancel", on_click=dialog.close).props("flat")
            ui.button("Save priority", icon="save", on_click=save).props("color=primary")
    dialog.open()
