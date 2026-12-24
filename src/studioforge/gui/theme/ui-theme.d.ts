// TypeScript declarations for the ThemeForge globals.
// Add this file to tsconfig.json's "include" (or reference it with
// /// <reference path="..."/>) to type window.UITheme and window.UIComponents.

export {};

declare global {
  type UIThemeGround = 'oled' | 'dark' | 'light';

  interface UIThemeInfo {
    slug: string;
    name: string;
    family: string;
    ground: UIThemeGround;
    colorScheme: 'dark' | 'light';
    themeColor: string;
    set: 'core' | 'opt-in';
    swatch: string;
    fonts: string[];
    contrastProfile: 'standard' | 'high' | 'night';
  }

  interface UIThemeChange {
    slug: string;
    theme: UIThemeInfo;
    previous: string | null;
    /** true for the temporary switch to a light theme while printing */
    print: boolean;
  }

  interface UIThemeApi {
    readonly version: string;
    readonly config: {
      themes: string[];
      default: string;
      auto: boolean;
      storageKey: string;
      families: boolean;
      printTheme: string;
    };
    current(): string;
    theme(slug?: string): UIThemeInfo | null;
    list(): UIThemeInfo[];
    set(slug: string): string;
    reset(): string;
    partner(slug?: string): string | null;
    toggleFamily(): string | null;
    onChange(listener: (change: UIThemeChange) => void): () => void;
    token(name: string, element?: Element): string;
    tokens<K extends string>(names: K[], element?: Element): Record<K, string>;
    color(name: string): string;
    colors<K extends string>(names: K[]): Record<K, string>;
    mountPicker(
      target: HTMLSelectElement | HTMLElement | string,
      options?: { label?: string; coreLabel?: string; optInLabel?: string; systemLabel?: string }
    ): HTMLSelectElement | null;
    /** The words of every mounted picker that was not given its own (ui-components.js calls this with its string table). */
    setLabels(words: { label?: string; systemLabel?: string; coreLabel?: string; optInLabel?: string }): void;
  }

  interface UIDialogOptions {
    title?: string;
    message?: string;
    label?: string;
    confirmLabel?: string;
    cancelLabel?: string;
    danger?: boolean;
    /** A press outside the box answers as Cancel (default false). */
    dismissable?: boolean;
  }

  interface UIPromptOptions extends UIDialogOptions {
    value?: string;
    placeholder?: string;
    type?: string;
  }

  /** Words ui-components.js puts on the page; see locales/en.json. */
  type UIStringKey = 'cancel' | 'ok' | 'confirm' | 'input' | 'message' | 'value' | 'copy' | 'copied' |
    'copyFailed' | 'reset' | 'resetNamed' | 'basic' | 'advanced' | 'setByEnv' | 'close' | 'dismiss' | 'clear' |
    'notifications' | 'code' | 'table' | 'theme' | 'matchSystem' | 'themesCore' | 'themesOptIn' |
    'back' | 'save' | 'discard' | 'saving' | 'saved' | 'notSaved' | 'unsaved' | 'settingsFound' | 'settingsNone';

  /** An icon in ui-theme/icons.svg (docs/ICONS.md). */
  type UIIconName = /*@icon-names*/'plus' | 'x' | 'check' | 'pencil' | 'trash' | 'copy' | 'save' | 'download' | 'upload' | 'refresh-cw' | 'shuffle' | 'undo-2' | 'reply' | 'search' | 'link' | 'unlink' | 'external-link' | 'pin' | 'archive' | 'tag' | 'flag' | 'eraser' | 'eye' | 'eye-off' | 'sliders-horizontal' | 'user-plus' | 'list-checks' | 'menu' | 'ellipsis' | 'ellipsis-vertical' | 'chevron-down' | 'chevron-up' | 'chevron-right' | 'chevron-left' | 'arrow-left' | 'arrow-right' | 'arrow-up' | 'arrow-down' | 'arrow-up-down' | 'grip-vertical' | 'list' | 'maximize-2' | 'info' | 'triangle-alert' | 'circle-check' | 'circle-x' | 'ban' | 'circle-question-mark' | 'bell' | 'clock' | 'history' | 'activity' | 'cloud-off' | 'settings' | 'wrench' | 'palette' | 'sun' | 'moon' | 'folder' | 'file-text' | 'book-open' | 'clipboard-list' | 'paperclip' | 'image' | 'image-off' | 'camera' | 'message-circle' | 'messages-square' | 'mail' | 'mail-open' | 'inbox' | 'send' | 'chart-column' | 'puzzle' | 'code' | 'music' | 'target' | 'user' | 'users' | 'bot' | 'brain' | 'sparkles' | 'life-buoy' | 'lock' | 'lock-open' | 'log-out' | 'key' | 'shield' | 'shield-check' | 'shield-alert' | 'monitor' | 'smartphone' | 'terminal' | 'cpu' | 'database' | 'gauge' | 'power' | 'plug' | 'globe' | 'flask-conical' | 'zap' | 'play' | 'pause' | 'square' | 'mic' | 'thumbs-up' | 'thumbs-down'/*@end-icon-names*/;

  /** How emojify() draws emoji: as icons, in the text colour, or in their own colours. */
  type UIEmojiStyle = 'icon' | 'text' | 'color';

  interface UISettingController {
    /** Re-read the control and show or hide the reset button. */
    update(): void;
    destroy(): void;
  }

  interface UISettingsPageController {
    /** Open a section by id, or the section that holds the element with that id. False when there is none. */
    show(id: string, options?: { history?: boolean; focus?: boolean }): boolean;
    /** Filter every row; returns how many match. An empty string ends the search. */
    search(text: string): number;
    current(): string | null;
    destroy(): void;
  }

  interface UISaveBarController {
    /** Count the changed fields again and show or hide the bar; returns the count. */
    update(): number;
    save(): Promise<boolean>;
    discard(): void;
    /** Take the values as they stand now for the saved ones. */
    reset(): void;
    dirty(): boolean;
    destroy(): void;
  }

  interface UIComponentsApi {
    readonly version: string;
    /** Compares the release of every bundle file on the page; the ones that differ (also warned about once, at load). */
    checkBundle(): string[] | undefined;
    confirm(options: UIDialogOptions | string): Promise<boolean>;
    alert(options: UIDialogOptions | string): Promise<void>;
    prompt(options: UIPromptOptions | string): Promise<string | null>;
    /** A toast in the top layer. timeout: 4000 ms by default, 0 (until acted on or closed) with an action; the timer waits while the pointer or focus is on it. */
    toast(message: string, options?: {
      kind?: 'info' | 'success' | 'warning' | 'danger';
      timeout?: number;
      action?: { label: string; onClick?: () => void };
      close?: boolean;
    }): HTMLElement;
    /** Close a toast early (with its exit transition). */
    dismissToast(toast: HTMLElement): void;
    /** Every toast shown so far (the last 50), oldest first. */
    toastLog(): Array<{ message: string; kind: 'info' | 'success' | 'warning' | 'danger'; time: number }>;
    /** Grow a textarea with its text where CSS field-sizing is missing; a no-op where it is not. */
    autosize(textarea: HTMLTextAreaElement): { update(): void; destroy(): void };
    /** An <svg class="ui-icon"> that uses the sprite; decorative (aria-hidden) unless it has a label. */
    icon(name: UIIconName, options?: { label?: string; size?: 'sm' | 'md' | 'lg'; className?: string }): SVGSVGElement;
    /** The icon an emoji or symbol stands for ('⚙️' -> 'settings'), or null. */
    iconFor(text: string): UIIconName | null;
    /** Every icon name, in display order. */
    icons(): UIIconName[];
    /** Draw the emoji in an element's text in one style (default 'icon'); returns how many changed. */
    emojify(root: Node, style?: UIEmojiStyle): number;
    /** Copy an element's text (a .ui-copy, a code block, an input's value) or a string. Resolves true on success. */
    copy(target: Element | string): Promise<boolean>;
    /** Mark a field invalid with a message (aria-invalid, aria-describedby, announced); an empty message clears it. */
    validate(field: Element, message: string | null | undefined, options?: { focus?: boolean; announce?: boolean }): HTMLElement | null;
    /** Wire a .ui-setting row: reset-to-default, translated badges, env lock. */
    setting(row: Element, options?: { default?: string | boolean; onReset?: (control: HTMLElement, row: Element) => void }): UISettingController;
    /** Say beside a row's control what happened to it; null clears it. 'saved' clears itself. */
    settingState(row: Element, state: 'saving' | 'saved' | 'error' | null, message?: string): HTMLElement;
    /** Run a .ui-settings-page: one section at a time, search, Back on a narrow page. init() does this for every one on the page. */
    settingsPage(root: Element, options?: { hash?: boolean; onShow?: (id: string, pane: Element) => void }): UISettingsPageController;
    /** Run a .ui-savebar for fields that save together. A rejected onSave keeps the changes and shows its message; false means the app showed what is wrong itself. */
    saveBar(bar: HTMLElement, options?: {
      watch?: Element;
      onSave?: (changed: HTMLElement[]) => unknown;
      onDiscard?: (changed: HTMLElement[]) => void;
      guard?: boolean;
    }): UISaveBarController;
    /** Say something politely to assistive technology; `from` (optional) places the live region inside the modal dialog that holds it. */
    announce(message: string, from?: Element | null): void;
    /** Wire copy buttons and data-default settings rows under a root (default: the document). */
    init(root?: ParentNode): void;
    /** A word by key; data-ui-str-<key> on the element or an ancestor wins. {placeholders} are filled from vars. */
    t(key: UIStringKey | (string & {}), element?: Element | null, vars?: Record<string, string | number>): string;
    strings(): Record<string, string>;
    /** Merge translated words over the table. */
    setStrings(map: Partial<Record<UIStringKey, string>> & Record<string, string>): Record<string, string>;
    resetStrings(): Record<string, string>;
    /** Fetch locales/<lang>.json next to ui-components.js and merge it; resolves true when applied. Until it is called the words follow <html lang>. */
    loadLocale(lang?: string, url?: string): Promise<boolean>;
    /** The page language (<html lang>), else the browser's. */
    locale(): string;
    formatNumber(value: number | bigint, options?: Intl.NumberFormatOptions): string;
    formatDate(value: Date | number | string, options?: Intl.DateTimeFormatOptions): string;
  }

  interface Window {
    UITheme: UIThemeApi;
    UIComponents: UIComponentsApi;
    UI_THEME_MANIFEST?: Partial<{
      themes: string[];
      default: string;
      defaultDark: string;
      defaultLight: string;
      storageKey: string;
      families: boolean;
      legacy: { key: string; map: Record<string, string> };
      mirrorAttr: string;
      fontsHref: string;
      printTheme: string;
    }>;
  }

  interface DocumentEventMap {
    'ui-theme-change': CustomEvent<UIThemeChange>;
    'ui-toast': CustomEvent<{ message: string; kind: 'info' | 'success' | 'warning' | 'danger'; time: number }>;
  }
}
