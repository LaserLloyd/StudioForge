# StudioForge: how the interface works

## This app (written by hand)

NiceGUI (Quasar) draws the panel from Python: `src/studioforge/gui/app.py` holds the page, the head and the sign-in page, `gui/tabs/`
one file per tab. ThemeForge's files are served at `/sf-theme/`, the panel's own (`gui/static/`) at `/sf-static/`, both with a hash.

- **Parts from Python:** `gui/tabs/kit.py` makes an empty element, `static/sf-kit.js` fills it (log, downloads, waits, steps, secrets,
  following the end of a chat), `static/sf-kit.css` holds the little that is ours. A new part goes the same way.
- **Sign-in:** ThemeForge's `lock` only asks. `POST /login` checks, counts tries and refuses; the page shows its words and its wait.
  The name may stay empty (`userOptional`), for signing in with an API key alone.
- **Downloads:** the rows and their buttons (pause, resume, cancel) are the kit's `jobs`; `download.py` says which buttons a row has.
- **Chat:** Python passes on what the engine sent, new pieces ten times a second at most (`kit.MessageText`); the parts `markdown` and
  `thinking` draw it in the page. Their three libraries load for the panel only, not for the sign-in page (`_TEXT_LIBRARIES` in `app.py`).
  A conversation is kept in memory for its browser tab (`_Chat` in `tabs/chat.py`), so a reloaded page takes it over, mid-reply too.
- **Test:** `tests/unit/test_gui*.py`, `test_panel_*.py`, `test_forgeui_vendor.py`, and `scripts/themeforge/check.py`.

<!-- themeforge:start 2.6.1, generated: change ThemeForge, not this -->
## Shared parts in this repository

Copied from ThemeForge 2.6.1 into `src/studioforge/gui/theme/`. **Never edit files there.**

| Part | Use it for | Directions |
|---|---|---|
| core | themes, buttons, fields, lists, dialogs, menus, toasts, settings | `src/studioforge/gui/theme/parts/core.md` |
| lock | a PIN or password page, locking after a time of quiet | `src/studioforge/gui/theme/parts/lock.md` |
| live | a log that follows, jobs with progress, a lost connection | `src/studioforge/gui/theme/parts/live.md` |
| forms | a field for a secret, a form in steps | `src/studioforge/gui/theme/parts/forms.md` |
| waits | what to show while something takes time: thinking, drafting, loading, queued | `src/studioforge/gui/theme/parts/waits.md` |
| chat | a conversation with a model: growing replies, tools, versions, following the end | `src/studioforge/gui/theme/parts/chat.md` |
| thinking | a model's reasoning told apart from its answer, whatever marks it uses, and the box it is shown in | `src/studioforge/gui/theme/parts/thinking.md` |
| markdown | the text of a message: Markdown, role play or your own rules, drawn steadily while it arrives | `src/studioforge/gui/theme/parts/markdown.md` |

- Read the one page above that you need, never the scripts and stylesheets themselves.
- Something else needed? `src/studioforge/gui/theme/parts/index.md` lists every part; add its name to `parts` in `forgeui.json`.
- Colours, sizes and order on the page: only the `var(--...)` names in `core.md`.
- Wrong in a shared part? Fix it in ThemeForge, then refresh. Needed only here? This app's own files.
- `python scripts/themeforge/check.py`: finds a copied file that was edited, is missing or is out of date.
- Update: `python -m forgeui refresh <this folder>` from a ThemeForge checkout or the installed package. Undo: revert that one commit. `forgeui.lock.json` says what is here.
<!-- themeforge:end -->
