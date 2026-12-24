"""Integrations: ready-to-paste settings for the programs that will use this server.

One builder, :func:`studioforge.core.integrations.build_snippets`, serves the
first-run wizard, the CLI and this page, so every surface hands out the same
text. The page adds two things: a key picker (with an inline "create a key"
that shows the token once, in a dialog, and never again) and the existing
OpenClaw and protocol-handler panels.

The snippets never contain a real token: a token exists in one place, the
one-time dialog. The picker only decides which *name* the placeholder carries,
so the text says which key to paste where.
"""

from __future__ import annotations

from studioforge.core.integrations import build_snippets
from studioforge.gui.tabs import GuiContext
from studioforge.gui.tabs.overview import server_root
from studioforge.logging import get_logger

log = get_logger(__name__)

#: Snippet key -> title shown above the block, in display order.
SNIPPET_TITLES: tuple[tuple[str, str], ...] = (
    ("openclaw", "OpenClaw"),
    ("openai_sdk", "OpenAI Python SDK"),
    ("anthropic_sdk", "Anthropic Python SDK"),
    ("dispatch", "DisPatch"),
    ("curl", "curl"),
    ("mcp_url", "MCP address (for agents)"),
    ("mcp_claude_cli", "Claude Code: --mcp-config file"),
    ("mcp_agent_sdk", "Claude Agent SDK: mcp_servers"),
)

ANY_KEY = "(any key — show a placeholder)"


def key_choices(ctx: GuiContext) -> list[str]:
    """Names of the active keys, for the picker."""
    accounts = getattr(ctx.api_state, "accounts", None)
    if accounts is None:
        return []
    try:
        return [k.name for k in accounts.list_keys(include_revoked=False) if k.active()]
    except Exception as exc:  # noqa: BLE001
        log.debug("could not list keys for the picker", error=str(exc))
        return []


def library_model_ids(ctx: GuiContext) -> list[str]:
    try:
        if ctx.registry is None:
            return []
        return [r.id for r in ctx.registry.all() if not r.is_virtual]
    except Exception:  # noqa: BLE001
        return []


def key_label(choice: str | None) -> str | None:
    """The placeholder text for a picked key (``None`` = the generic placeholder)."""
    if not choice or choice == ANY_KEY:
        return None
    return f"<paste-the-{choice}-key-here>"


def snippet_set(ctx: GuiContext, choice: str | None, model: str | None) -> dict[str, str]:
    """The snippets for the current choice. Never contains a real token."""
    base = server_root(ctx)
    mcp_path = ctx.config.mcp.path if ctx.config.mcp.enabled else "/mcp"
    return build_snippets(
        base,
        key=key_label(choice),
        mcp_url=f"{base}{mcp_path}",
        model=model or "<model-id>",
    )
