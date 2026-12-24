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
