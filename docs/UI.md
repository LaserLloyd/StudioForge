# How the StudioForge panel works

One NiceGUI page (Quasar underneath), four tabs. [panel.md](panel.md) says what is on it,
[DEVELOPMENT.md](DEVELOPMENT.md) ("GUI theming") how it is loaded.

| Change | Where (under `src/studioforge/gui/`) |
|---|---|
| Tabs, the Settings sections and their order, icons | `nav.py`, `shell.py` |
| Which settings a section shows, labels, help, old names for the search | `settings_map.py` |
| How a setting is drawn, checked and saved; the Unsaved changes bar | `tabs/settings_form.py`, `tabs/settings_page.py` |
| Status, Models, Test chat, the set-up guide | `tabs/overview.py`, `tabs/models_page.py`, `tabs/chat.py`, `tabs/setup_wizard_page.py` |
| Calls to the server | `state.py` |
| StudioForge's own look, the `sf-*` classes | `overlays/studioforge-extra.css`, then `python scripts/themeforge/check.py --overlays` |
| The themes in the list | `settings` in `forgeui.json` |
| Japanese and English words | `static/locales/` |

- A new config key needs an entry in `settings_map.py`; a test fails without one.
- A switch or a menu saves at once and says Saved. Typed values wait in the bar. Clearing a key or a PIN asks first.
- Each action has one home; other places link to it.

Try it without a graphics card: `python scripts/panel_demo.py`. Test it: `pytest -q tests/unit/test_gui.py tests/unit/test_settings_map.py tests/unit/test_settings_form.py tests/unit/test_panel_four_tabs.py`.

<!-- themeforge:start 2.2.0, generated: change ThemeForge, not this -->
## Shared parts in this repository

Copied from ThemeForge 2.2.0 into `src/studioforge/gui/theme/`. **Never edit files there.**

| Part | Use it for | Directions |
|---|---|---|
| core | themes, buttons, fields, lists, dialogs, menus, toasts, settings | `src/studioforge/gui/theme/parts/core.md` |

This app carries only these files of core: `ui-theme.js`, `ui-theme-base.css`, `ui-components.css`, `ui-components.js`, `ui-theme.css`, `icons.svg`, `icons-LICENSE.txt`, `themes.json`, `locales/`, `adapters/quasar.js`, `adapters/quasar.css`.

- Read the one page above that you need, never the scripts and stylesheets themselves.
- Something else needed? `src/studioforge/gui/theme/parts/index.md` lists every part; add its name to `parts` in `forgeui.json`.
- Colours, sizes and order on the page: only the `var(--...)` names in `core.md`.
- Wrong in a shared part? Fix it in ThemeForge, then refresh. Needed only here? This app's own files.
- `python scripts/themeforge/check.py`: finds a copied file that was edited, is missing or is out of date.
- Update: `python -m forgeui refresh <this folder>` from a ThemeForge checkout. Undo: revert that one commit. `forgeui.lock.json` says what is here.
<!-- themeforge:end -->
