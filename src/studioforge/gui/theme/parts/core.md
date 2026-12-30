# core

Themes, controls, dialogs and settings. Every app has it. Files: `ui-theme.js`, `ui-theme-base.css`, `ui-components.css`, `ui-theme.css`, `ui-components.js`, `icons.svg`.
Full markup of any class: `docs/COMPONENTS.md` in ThemeForge; look up that one heading, not the whole file.

**Head, in this order:** `ui-theme.js` (blocking, first; `data-themes`, `data-default="auto"`, `data-storage-key="myapp.theme"`), `ui-theme-base.css`, `ui-components.css`, your CSS, `ui-theme.css`, then `ui-components.js` with `defer`, then the parts, then your scripts.

**Colours and sizes, only through names:**
- Ground `--surface-0` page, `--surface-1` side, `--surface-2` card, `--surface-raised`, `--surface-hover`, `--surface-input`, `--surface-sunken`; lines `--border`, `--border-strong` (edge of a control).
- Text `--text-primary`, `--text-secondary`, `--text-tertiary` (the quietest that is readable), `--text-link`.
- `--accent` with `--on-accent`; per status (`success` `warning` `danger` `info`): `--danger` with `--on-danger`, `--danger-text`, `--danger-subtle`, `--danger-border`.
- Space `--space-1` to `--space-8` (4 to 64 px), size `--fs-xs` to `--fs-3xl`, corners `--radius-control`, `--radius-container`, shadow `--shadow-1` to `--shadow-4`, time `--dur-fast`, `--dur-base`, `--ease-out`, order `--z-...`. All: `docs/TOKENS.md`.

| Need | Class |
|---|---|
| Lay out | `ui-stack` column, `ui-row` line, `ui-grid`, `ui-spacer`, `ui-container` |
| App frame | `ui-app` with `__header` `__nav` `__main`; `ui-nav__item`; phone: `ui-tabbar` |
| Button | `ui-btn`, one `--primary` per screen, `--ghost`, `--danger`, `--icon` (needs `aria-label`), `aria-busy="true"` while it works |
| Field | `label.ui-field` > `ui-label`, `ui-input` / `ui-select` / `ui-textarea`, `ui-help`; `ui-search` |
| Choice | `ui-check` with `ui-checkbox`, `ui-radio` or `ui-switch`; `ui-segmented`; `ui-chip` |
| Settings | `ui-settings-page`; row `ui-setting` with `data-default`; `ui-savebar` for fields saved together |
| Show | `ui-card`, `ui-item` list row, `ui-table`, `ui-badge`, `ui-callout`, `ui-stat`, `ui-details` |
| Wait | `ui-progress-row` with Cancel, `ui-spinner`, `ui-skeleton` |
| Nothing there | `ui-empty` with one button that starts something |
| Over the page | `dialog.ui-dialog` (`--sheet` slides up), `dialog.ui-drawer`, `ui-menu` with `popover` |
| Chat | `ui-thread`, `ui-bubble`, `ui-composer`, `ui-jump` |

**Script**, `UIComponents`:

```js
await UIComponents.confirm({ title: 'Delete job?', message: 'This cannot be undone.', confirmLabel: 'Delete', danger: true });
UIComponents.toast('Message deleted', { action: { label: 'Undo', onClick: restore } });
UIComponents.validate(field, 'Must be at least 1.');   // beside the field; null clears it
UIComponents.settingState(row, 'saving');              // then 'saved', or 'error' with what to do
UIComponents.icon('settings');                         // an <svg>; UIComponents.icons() lists the names
UIComponents.copy(text); UIComponents.saveBar(bar, { watch: form, onSave });
UIComponents.layers.closeAll();                        // first thing when the app locks
list.replaceChildren(UIComponents.empty({ icon: 'folder', title: 'No jobs yet', text: 'Jobs show up here.', action: { label: 'New job', onClick: add } }));
panel.replaceChildren(UIComponents.fault({ text: 'The list did not load.', retry: load, details: error }));
UIComponents.fileSize(bytes); UIComponents.duration(ms);          // "41 GB", "1 hr 5 min"
UIComponents.timeAgo(date);                            // "just now", "3 minutes ago", "yesterday", then a date
```

**Times that stay current:** `<time datetime="2026-01-05T09:30:00Z" data-ui-ago></time>`; call `UIComponents.init(el)` for one you add later. One timer for the page, asleep in a hidden tab.

`empty` action takes `label` and `onClick` or `href`. `fault` without `title` says "That did not work"; `retry` gives Try again, busy until its promise ends, then replace the card yourself.

**Rules:** no colour code and no `z-index` number in an app's CSS. Never redefine a token; give an app's own the app's prefix. Errors sit beside what failed and say what to do. Ask before a delete, or offer Undo. Mark your own bar at the bottom of the page with `data-ui-bottom`: toasts stand above it, as above `ui-tabbar`. A switch acts at once, a checkbox waits for Save. Every icon button has a name. Test in one dark theme, one light one and at 390 px.

**No script:** pages, forms, links, menus and `<details>` work; themes stay on the default; toasts and copy buttons need the script.
