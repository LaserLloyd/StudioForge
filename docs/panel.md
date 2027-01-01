# The control panel: four tabs

The panel (`:8080`) has exactly four top-level tabs, in this order:

| Tab | What it is for |
|---|---|
| **Status** | What a person checks first: is it healthy, the address for your programs, what needs attention, every graphics card and what is on it, the loaded models (busy or idle, tok/s). Actions are limited to Unload, Open in Models and Open logs. No settings. |
| **Models** | One page for the whole library: search, filter chips (All, Loaded, Tested, Downloads) and a tag filter, disk use, a details drawer per model (the planner's recommended placement, a memory bar per card before you press Load, pin, sampler defaults, presets, aliases, files and notes, delete). Adding a model (Hugging Face repo id, URL or search) and the download queue live here too. |
| **Test chat** | Pick a loaded model (or load one through the same drawer), optional system prompt, streaming reply with TTFT and tok/s, copy as curl. |
| **Settings** | Everything else: a list of sections with a search over every setting (below). Nothing was removed: every control the panel had before is reachable here or in Models. |

## Settings

| Section | What is in it |
|---|---|
| **Connect apps** | The address for your programs, settings to copy (one entry per program), OpenClaw, access for agents |
| **Network and access** | Port, who can reach the server, HTTPS, reachable addresses, panel and watchdog addresses, websites and proxies, pictures in requests |
| **Accounts and keys** | Owner accounts, API keys, stored secrets, use by key, the audit log, the older shared key and PIN |
| **Models and memory** | Model folders, the default model, unloading, conversation length and memory quality, thinking output, restarts |
| **Graphics cards** | Your cards (use it or not, memory kept free), what is using the memory, sharing with other programs, placement, the load monitor |
| **Engines** | Installed llama.cpp builds, rules, install and update, restart, what the engine can run |
| **Downloads** | Hugging Face token, simultaneous downloads, disk space, download buttons on web pages |
| **Notices and logs** | Notices and the webhook, the live log, what is written down, Prometheus text |
| **Start-up and recovery** | Starting by itself, unload all, restart the server, the watchdog |
| **Appearance** | Theme and language, for this device only |
| **About and updates** | This version, updates, backup and restore, the readiness checklist, checks and the support file |
| **All settings** | Every setting by its config name, its value, the developer's own note, and a link to its control |

* **Search** finds a setting by its label, its help text, its config key (`models.default_ttl_s`) or the name it had
  in an earlier panel ("watchdog", "Users & Keys"). It reaches rows inside a closed drop-down, and opens it.
* **Rare settings** are in drop-downs named after what they hold ("Timeouts and replies"), closed at first.
* **Saving.** A switch or a menu saves when you change it and says *Saved* beside itself. Typed values wait in one
  **Unsaved changes** bar with **Discard** and **Save**, and are written together or not at all. The choices that can cut
  somebody off (who can reach the server, HTTPS) wait there too. Leaving the section or the tab keeps what you typed.
* **A value that cannot be used** is explained beside its field, in plain words, and stays there to be corrected.
* **Restart needed** appears on the settings that wait for a restart, with **Restart now** at the top.
* **Clear** (the shared key, the Hugging Face token, the webhook address) and **Make a new PIN** first say what stops working.

## Screenshots

Glacier theme, from a scratch rig (`scripts/panel_demo.py`: fake GPUs and invented models, nothing loads on a real
GPU). `scripts/capture_panel.py` takes them again. Both refuse any port outside 18080-18199.

| | |
|---|---|
| ![Status](screenshots/readme/panel-status.png) | ![Models](screenshots/readme/panel-models.png) |
| **Status**: health, cards, loaded models | **Models**: one table, chips, per-row state |
| ![Model drawer](screenshots/readme/panel-model-drawer.png) | ![Downloads](screenshots/readme/panel-downloads.png) |
| **The details drawer**: recommended placement pre-filled, a memory bar per card before Load | **Downloads chip**: add by repo id or link, search, queue |
| ![Test chat](screenshots/readme/panel-test-chat.png) | ![Settings](screenshots/readme/panel-settings.png) |
| **Test chat**: TTFT, tok/s, Copy as curl | **Settings**: sections, search, one control per setting (Network and access shown) |

The setup guide the panel opens on first run, with its eight optional steps:

![Setup guide: eight optional steps from the owner account to network exposure, starting with step 1](screenshots/readme/setup-wizard.png)

## The Models page

* The table: friendly name (the exact id under it), quant badge, size, family, "Fits on" (the catalog's recommended
  placement for the model, in the planner's words: `2x RTX 5090 · 128k`), and state. Click a column header or use
  the sort menu; the search box matches the id, the friendly name, quant, family and capabilities.
* State is one of Not loaded, Loading (with how long it has been going), Loaded (busy or ready, tok/s) or Did not load
  (with the catalog's plain sentence), plus `pinned` and `reserved` badges.
* The drawer (click a row, or `?section=Models&model=<id>`): **Load** is pre-filled in this order, field by field:
  what is running now (for a reload), the model's saved settings, the planner's recommended `load_args`, the
  server's defaults, and stays in view at the foot of the drawer. The bar for each card and the verdict come from
  `manager.plan_preview` and update as you change the GPUs, context, KV type or slots; **Load** is withheld while the check says it cannot fit (a reload of a running model
  is never withheld, because the dry run still counts the running copy). **Restart as it is** is the old "Reload
  this model" (`manager.load(force=True)`, no arguments). Manage holds Pin, Test, Benchmark and Delete; Files &
  notes holds the model's own tags and note, and Verify files with its progress, Stop and the last result; Sampler
  defaults, Virtual models & presets and Aliases follow. "All settings…" opens the original three-tier dialog.
* Every box-changing control (pin, delete, save defaults, restart) is disabled with the reason for a remote viewer on
  an open install (the D32 rule), exactly like the old table's. Loading and unloading stay open, as before.
* **Engine** (in the drawer): which llama.cpp engine the model uses and why, and a picker to choose another. Engines
  that do not include the model's architecture say so in the list. When the current one cannot load the model, the
  fix is a button: use an installed engine that can, go back to the default, or install the build that is known to
  work. A running model keeps its engine until it is reloaded; **Reload to apply** appears when that is needed. The
  full settings dialog has the same picker. A loaded model on an engine of its own shows it as a badge.

## Settings > Engines

* **Installed engines** lists every llama.cpp build once: name, tag, version, where it came from, health and what
  uses it. **Make default** says which loaded models follow the default and asks whether to reload them now;
  **Back to previous** undoes it. **Check** looks at files, options and GPUs without loading a model; **Details** has
  the files with their sha256, the name and notes, and a check with a test load on a GPU. **Remove** is off, with
  the reason, while anything uses the engine. In a long list, builds nothing uses are folded away.
* **Clean up old engines** removes old official builds. It first lists what would go, the space that frees, and what
  stays and why; the default, the one before it, custom engines and anything in use always stay.
* **Add custom engine** takes a fork's GitHub release, an archive with its sha256, or a build on the server's own
  disk. An engine is a program the server runs, so with the default `engine.custom_engines: local` the browser has to
  be on the server itself; elsewhere the dialog explains that instead of the form.
* **Rules** give every model of an architecture, or whose id fits a pattern, an engine. The form shows which models
  match while you type. An engine chosen for one model comes before any rule.
* **Install and update** takes a build tag, or one picked from the list of releases, and checks for a newer build.
  The engine settings are folded into the same card.

## Language and accessibility

* **Language.** Settings > Appearance has a language switch (English, 日本語). The choice is kept in the browser's
  `localStorage` (`studioforge.lang`) and sets `<html lang>`. The catalogues are
  `gui/static/locales/en.json` and `ja.json` (plus the ForgeUI helper strings from
  `gui/theme/locales/`); elements opt in with a `data-i18n="key"` attribute and `gui/static/sf-i18n.js`
  fills them. Today the shell chrome is translated (the four tabs, the Settings section list, the header
  links, Appearance); tab bodies are still English. To translate more, add the key to both
  catalogues and a `data-i18n` prop to the widget; a test keeps the two catalogues in step.
* **Keyboard and screen readers.** Enter submits the account, key and setup-guide forms and the search
  boxes. In-place status text (health detail, setup progress, restart and benchmark messages) is an
  `aria-live` region. Helper text is never dimmed below 85 % and is full strength in the two
  high-contrast themes (`gui/static/sf-a11y.css`). Verifying the wizard buttons' accessible names with a
  real screen reader is still open.

## How it is built

* `src/studioforge/gui/nav.py` is the single registry: `TOP_TABS` (four entries), `SETTINGS_SECTIONS`,
  `LEGACY_ROUTES` (every old tab and section name), `OLD_ADVANCED_PAGES` (the pages of the former Advanced tab) and
  `resolve_location()`.
* `src/studioforge/gui/app.py` and `gui/shell.py` build the shell. Each tab is built the first time it is opened, and so
  is each table or live view inside Settings, so a closed page costs no timers.
* **The words are data.** `gui/settings_map.py` lists every section, group and setting: the label, the help line, the
  unit, the menu's words, what to confirm and the extra search words. A test checks that every config key has exactly
  one place in it.
* **The controls** are `gui/tabs/settings_form.py`: one row per setting, the *Unsaved changes* bar, *Saved*, the errors and
  *Restart needed*. Types, limits and defaults still come from the single settings schema (`settings_schema.py`).
* **The page** is `gui/tabs/settings_page.py`, on ThemeForge's settings page (`.ui-settings-page`, its save bar and row
  states). `gui/static/sf-panel.js` starts ThemeForge's script, keeps the address in step with the open section and
  warns before a page with unsaved values is closed.
* **Tables, live views and buttons** are `gui/tabs/settings_panels.py`; "All settings" is `gui/tabs/advanced.py`.
* `gui/tabs/native.py` writes ThemeForge's own HTML (buttons, badges, switches, fields) where a Quasar widget would look
  different from every other ThemeForge app.
* Every action calls the same backend function as before (`manager.load`, `manager.unload`,
  `manager.set_pinned`, `registry.save_settings`, `registry.delete_model`, `downloader.*`,
  `apply_config_updates`, ...). The D32 rule for remote viewers on an open install is applied by the
  same helpers (`require_local_admin`, `admin_control`).
* No new HTTP route and no new API. The only server behaviour of its own is an HTTP 307 from `/` for an
  old-style link (below).

## Links and old names

`/?section=<Status|Models|Test chat|Settings>` opens a tab; `/?section=Settings&page=<slug>` opens a
section, and `&setting=<config key>` goes to that setting, whichever section it is in; `/?section=Models&filter=<loaded|tested|downloads>&q=<text>&model=<id>&repo=<owner/repo>` opens
the Models page filtered, with a model's drawer or the add-model dialog already open.

The section slugs are `connect`, `network`, `accounts`, `models`, `gpus`, `engines`, `downloads`, `notices`, `recovery`,
`appearance`, `about` and `all`.

Every name an earlier panel accepted (`?tab=` values, `?section=` values and the pages of the Advanced tab) is
redirected (307) to the canonical form above, keeping `repo`, `quant` and `model`. The protocol handler's
`?tab=download&repo=owner/repo` and `?tab=models&model=<id>` links keep working unchanged.
`tests/unit/test_panel_four_tabs.py` enumerates every old name.

| Old (2.0.x) | New |
|---|---|
| `?tab=dashboard`, `?section=Overview` | Status |
| `?tab=setup` | Status (the "Finish setup" banner) |
| `?tab=models`, `?section=Models` (Library) | Models |
| `?tab=download`, `?tab=downloads` (Models > Download) | Models, Downloads chip (+ add-model dialog when `repo` is given) |
| `?tab=chat` (Models > Chat) | Test chat |
| `?tab=server`, `?section=Integrations` | Settings > Connect apps |
| `?tab=settings` | Settings |
| `?tab=logs`, `?tab=log`, `?section=Logs & Metrics` | Settings > Notices and logs |
| `?section=Serving` | Settings > Network and access |
| `?section=Engines` | Settings > Engines |
| `?section=Placement` | Settings > Graphics cards |
| `?section=Users & Keys` (also `users`, `keys`) | Settings > Accounts and keys |
| `?section=Updates`, `?section=Diagnostics` | Settings > About and updates |
| `?section=Advanced` (no `page`: the 2.0.x page of every setting) | Settings > All settings |
| `/setup` (first-run guide) | unchanged |

| Old (`?section=Advanced&page=`, 2.2 to 2.4) | New section |
|---|---|
| `serving` (Serving & network) | Network and access |
| `placement` (GPUs & placement) | Graphics cards |
| `accounts` (Accounts & keys) | Accounts and keys |
| `engines` (Engines) | Engines |
| `watchdog` (Watchdog & recovery) | Start-up and recovery |
| `catalog` (Catalog & downloads) | Models and memory (the token and download limits: Downloads) |
| `integrations` (Integrations) | Connect apps |
| `peers` (Peers) | About and updates (the "Several computers" fold) |
| `logs` (Logs & metrics) | Notices and logs |
| `config` (Config) | All settings |
| `diagnostics`, `about` | About and updates |

## Old control to new place

### Overview (now Status)

| Old control | New place |
|---|---|
| "Finish setup" banner and link to the setup guide | Status banner |
| Base URL card with copy button | Status header strip (also Settings > Connect apps) |
| New in D116: who has each card until when, who booked it next, who waits, system memory, disks | Status, **Plan** (servers with a broker) |
| GPUs panel (VRAM bar, utilisation, temperature) | Status, one card per GPU, plus what is on it and its leases |
| VRAM holders and **Reclaim** (orphaned llama-server) | Settings > Graphics cards (now **Free this memory**) |
| Loaded models cards (busy/idle, slots, tok/s, active requests, engine drift, tier) | Status, loaded models list (same detail lines) |
| Loaded card **Unload** | Status (Unload), Models drawer |
| Loaded card **Pin** | Models drawer, Models row state |
| Loaded card **Reload** (restart model) | Models drawer > "Restart as it is" (the same `manager.load(force=True)` with no arguments) |
| **Unload all** | Settings > Start-up and recovery |
| **Restart engines** | Settings > Engines |
| **Restart server** | Settings > Start-up and recovery |
| Setup checklist (nine items, fix buttons) | Settings > About and updates (Is everything set up?) |

### Models (Library, Download, Chat sub-tabs)

| Old control | New place |
|---|---|
| Library table, search box, sort by column header | Models table, search, same sort headers |
| Row badge: status (loaded/loading/unloaded/failed) | Row state chip (idle, loading with progress, loaded, error with code) plus pinned and leased badges |
| Row: copy model id | Drawer header |
| Row: Load / edit settings (three-tier dialog, optimal settings per GPU set, Load here, Measure parallel, Load at exactly N tokens) | Drawer > Load (recommended placement pre-filled, fit bars); Advanced options expander; "All settings..." opens the original three-tier dialog unchanged |
| Row: Unload | Drawer (and Status, for a loaded model) |
| Row: Pin / unpin | Drawer |
| Row: Test (one short completion) and A/B the draft model | Drawer > Manage |
| Row: Benchmark | Drawer > Manage |
| Row: Delete (registration or files; virtual model removes only the registration) | Drawer > Manage |
| Row: Edit virtual model / persona | Drawer > Virtual models & presets |
| Rescan | Models toolbar |
| LoRA adapters, virtual models, personas panel (Rescan adapters, New virtual model) | Models page, "Virtual models & adapters" section under the table |
| D66 "Unsupported arch" badge and the load refusal text | Row badge and drawer (Load disabled with the reason) |
| Download tab: "From Hugging Face" quant picker for `?repo=` | Models > Add model dialog |
| Download tab: Find a model (search, sort, period, MTP filter, quant picker, queue) | Models > Add model dialog |
| Download tab: Downloads queue (pause, resume, cancel, show finished, disk line) | Models > Downloads chip |
| Setup cards: Where models live, Defaults for every load, Downloads & Hugging Face | Settings > Models and memory, Settings > Downloads |
| Chat sub-tab (model picker, load/unload, details, conversation, attach image, quick tests, request settings, thinking, copy all, clear) | Test chat (unchanged) plus copy as curl and a link to the Models drawer |

### Other sections

| Old section | New section (all under Settings) |
|---|---|
| Serving (Listening, HTTPS, idle unload, CORS, Network & access, credentials) | Network and access |
| Engines (engine controls, activate, smoke test, install, Backend & what you can run, feature support) | Engines |
| Placement (GPU planner settings, GPU leases, Tenants + warm, Peers placeholder) | Graphics cards |
| Integrations (snippets, create key, Point OpenClaw, lmstudio:// protocol) | Connect apps (the protocol: Downloads) |
| Users & Keys (posture, accounts, API keys, audit log) | Accounts and keys |
| Updates | About and updates |
| Logs & Metrics (live log, Prometheus text) | Notices and logs |
| Diagnostics (Run checks, support bundle, Health) | About and updates |
| Advanced (Start with Windows, every remaining setting, raw configuration, planner quant affinity, Unload all models) | Start-up and recovery (autostart, unload all), Graphics cards (affinity), each setting in its own section, all of them under All settings |
| Watchdog port and bind address (inside Serving and the settings catch-all) | Network and access (ports and addresses), Start-up and recovery (the switch) |

Accounts and keys, since D101: each key has **Test** (does it get in, and what may it do), **Renew** (extend
its life), **Edit** (name, expiry, limit, notices), **Rotate** (a new secret, with a choice of how long the
old one keeps working) and **Revoke**, a line under its name that says what needs attention, and *Last used*
names the address and client. **Test a key** below the table takes one you paste. With a policy layer
installed there is also a *Counts as* column and **Priority**: the tenants a key may act as, its best
priority, and rules by model id. **Secrets this server holds** lists what StudioForge itself keeps (the
Hugging Face token, the shared server key, the MCP PIN, this computer's own key, a GitHub token from the
environment), where each is, and **Set**, **Replace**, **Test** and **Remove**. **Locked out** appears while an address is shut out for wrong
credentials. The audit log can be searched, and filtered by result and period.

New in 2.2.0 (presentation only): Status page, Models search/filter chips/drawer/fit bars,
Test chat copy-as-curl. D113 made the Advanced tab into Settings.
