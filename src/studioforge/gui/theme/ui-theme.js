/* GENERATED theme runtime: ThemeForge 2.6.3, drop-in bundle (ui-theme/).
   https://github.com/LaserLloyd/ThemeForge . Do not edit this copy: update the whole
   folder (python ui-theme/update.py) and keep app styles in the app.
   body sha256: a9349af20896045d */
/* ============================================================================
   ui-theme.js — the theme runtime · ThemeForge
   ----------------------------------------------------------------------------
   Load it as a BLOCKING script in <head>, before the theme stylesheets, so the
   theme is on the page before first paint:

     <script src="ui-theme.js"></script>

   Configuration, first match wins:
     1. window.UI_THEME_MANIFEST, if a page sets an object there before this
        script: themes (array or comma string), default, defaultDark,
        defaultLight, storageKey, families, legacy {key, map}, mirrorAttr,
        fontsHref.
     2. data-* attributes on this <script> tag. This is the usual way: the
        bundle (ui-theme/) carries no app settings of its own:
          data-themes="purple,midnight-gold,glacier,forest,paper,daylight"
          data-default="midnight-gold"      or "auto": follow the OS light/dark
          data-default-dark="midnight-gold"   preference until the user picks a
          data-default-light="daylight"       theme (both optional with auto)
          data-storage-key="myapp.theme"
          data-print-theme="auto"           auto (default): print a dark theme in
                                            a light one; or a slug; or none
          data-families="true"
          data-legacy-key="old-theme-key"
          data-legacy-map="dark:midnight-gold,light:daylight"
          data-mirror-attr="data-skin"
          data-fonts-href="fonts/"
          data-own-themes="acme|Acme|dark|#14100d|#c2410c|acme"
                                            themes of the app's own stylesheet, "; " between
                                            them (python -m forgeui theme writes both)
          data-comfort-key="ui-comfort"     where text size, density and the like are kept
          data-comfort-from="text:old-size-key,motion:old-motion-key"
                                            an app's own earlier switches, taken over once

   Before first paint it:
     - reads the stored slug, migrating a configured legacy key once;
     - validates the slug against the enabled list, falling back to the default;
     - sets <html data-palette>, or removes it for Purple (the :root base);
     - sets the derived <html data-theme>: amoled | dark | light;
     - sets <html data-contrast-profile>: standard | high | night (the theme's
       contrast profile, so component CSS can adapt to a night theme
       without naming a slug);
     - updates <meta name="theme-color"> (created if missing) and any
       <meta name="color-scheme"> the page already has ("only light" for a
       light theme, so forced dark modes leave it alone);
     - puts the person's reading comfort on <html>: text size, density, line
       spacing, font, motion, contrast, solid surfaces (UITheme.comfort).

   Afterwards it exposes window.UITheme (API at the end of this file) and
   mounts every <select data-ui-theme-picker> and [data-ui-theme-toggle] it
   finds once the DOM is ready. Component code never names a slug; it reads
   tokens.
   ============================================================================ */
(function (global) {
  'use strict';

  var doc = global.document;
  var root = doc.documentElement;
  var script = doc.currentScript;

  /* Registry: generated from src/themes.json by `sync_theme.py build`. */
  var REGISTRY = /*@registry*/[
    {"slug": "purple", "name": "Purple", "family": "purple", "ground": "dark", "colorScheme": "dark", "themeColor": "#0e0e1b", "set": "core", "swatch": "#7c3aed", "fonts": ["Inter", "JetBrains Mono"], "contrastProfile": "standard"},
    {"slug": "midnight-gold", "name": "Midnight Gold", "family": "midnight-gold", "ground": "oled", "colorScheme": "dark", "themeColor": "#000000", "set": "core", "swatch": "#e3bf5a", "fonts": ["Inter", "JetBrains Mono"], "contrastProfile": "standard"},
    {"slug": "glacier", "name": "Glacier", "family": "glacier", "ground": "oled", "colorScheme": "dark", "themeColor": "#000000", "set": "core", "swatch": "#7fe0f2", "fonts": ["Inter", "JetBrains Mono"], "contrastProfile": "standard"},
    {"slug": "forest", "name": "Forest", "family": "forest", "ground": "oled", "colorScheme": "dark", "themeColor": "#000000", "set": "core", "swatch": "#b5d59b", "fonts": ["Inter", "JetBrains Mono"], "contrastProfile": "standard"},
    {"slug": "paper", "name": "Paper", "family": "paper", "ground": "light", "colorScheme": "light", "themeColor": "#e6d2a8", "set": "core", "swatch": "#2b3a66", "fonts": ["Inter", "JetBrains Mono"], "contrastProfile": "standard"},
    {"slug": "daylight", "name": "Daylight", "family": "daylight", "ground": "light", "colorScheme": "light", "themeColor": "#ffffff", "set": "core", "swatch": "#2c56c9", "fonts": ["Inter", "JetBrains Mono"], "contrastProfile": "standard"},
    {"slug": "slate", "name": "Slate", "family": "slate", "ground": "dark", "colorScheme": "dark", "themeColor": "#0f1318", "set": "core", "swatch": "#2f6db3", "fonts": ["Inter", "JetBrains Mono"], "contrastProfile": "standard"},
    {"slug": "high-contrast", "name": "High Contrast", "family": "high-contrast", "ground": "dark", "colorScheme": "dark", "themeColor": "#000000", "set": "core", "swatch": "#ffd400", "fonts": ["Inter", "JetBrains Mono"], "contrastProfile": "high"},
    {"slug": "high-contrast-light", "name": "High Contrast Light", "family": "high-contrast", "ground": "light", "colorScheme": "light", "themeColor": "#ffffff", "set": "core", "swatch": "#1a47c8", "fonts": ["Inter", "JetBrains Mono"], "contrastProfile": "high"},
    {"slug": "electric-yellow", "name": "Electric Yellow", "family": "electric-yellow", "ground": "dark", "colorScheme": "dark", "themeColor": "#0a0a0b", "set": "opt-in", "swatch": "#e8ff00", "fonts": ["Archivo", "JetBrains Mono"], "contrastProfile": "standard"},
    {"slug": "laserlloyd", "name": "LaserLloyd", "family": "laserlloyd", "ground": "dark", "colorScheme": "dark", "themeColor": "#080a0d", "set": "opt-in", "swatch": "#2ea8ff", "fonts": ["Inter", "Space Grotesk"], "contrastProfile": "standard"},
    {"slug": "laserlloyd-light", "name": "LaserLloyd Light", "family": "laserlloyd", "ground": "light", "colorScheme": "light", "themeColor": "#f2f5f9", "set": "opt-in", "swatch": "#0b78d0", "fonts": ["Inter", "Space Grotesk"], "contrastProfile": "standard"},
    {"slug": "night-red", "name": "Night Red", "family": "night-red", "ground": "oled", "colorScheme": "dark", "themeColor": "#000000", "set": "opt-in", "swatch": "#ff0000", "fonts": ["Inter", "JetBrains Mono"], "contrastProfile": "night"}
  ]/*@end-registry*/;

  var BASE = 'purple';
  var DATA_THEME = { oled: 'amoled', dark: 'dark', light: 'light' };
  var EVENT = 'ui-theme-change';

  function find(slug) {
    for (var i = 0; i < REGISTRY.length; i++) {
      if (REGISTRY[i].slug === slug) return REGISTRY[i];
    }
    return null;
  }

  function copy(theme) {
    var out = {};
    for (var k in theme) {
      if (Object.prototype.hasOwnProperty.call(theme, k)) {
        out[k] = Array.isArray(theme[k]) ? theme[k].slice() : theme[k];
      }
    }
    return out;
  }

  // Storage can throw (private mode, blocked site data); a theme must still paint.
  function storeGet(key) {
    try { return global.localStorage.getItem(key); } catch (e) { return null; }
  }
  function storeSet(key, value) {
    try { global.localStorage.setItem(key, value); } catch (e) { /* not persisted */ }
  }
  function storeRemove(key) {
    try { global.localStorage.removeItem(key); } catch (e) { /* nothing stored */ }
  }

  function splitList(text) {
    return String(text || '').split(',')
      .map(function (s) { return s.trim(); })
      .filter(Boolean);
  }
  function splitPairs(text) {
    var out = {};
    splitList(text).forEach(function (pair) {
      var i = pair.indexOf(':');
      if (i > 0) out[pair.slice(0, i).trim()] = pair.slice(i + 1).trim();
    });
    return out;
  }

  function readConfig() {
    var m = global.UI_THEME_MANIFEST;
    if (m && typeof m === 'object') {
      return {
        themes: Array.isArray(m.themes) ? m.themes : splitList(m.themes),
        'default': m['default'],
        defaultDark: m.defaultDark,
        defaultLight: m.defaultLight,
        storageKey: m.storageKey,
        families: m.families === true || m.families === 'true',
        legacy: m.legacy && m.legacy.key ? m.legacy : null,
        mirrorAttr: m.mirrorAttr || null,
        fontsHref: m.fontsHref || null,
        printTheme: m.printTheme || null,
        comfortKey: m.comfortKey,
        comfortFrom: m.comfortFrom || {},
        ownThemes: m.ownThemes
      };
    }
    var d = (script && script.dataset) || {};
    return {
      themes: splitList(d.themes),
      'default': d['default'],
      defaultDark: d.defaultDark,
      defaultLight: d.defaultLight,
      storageKey: d.storageKey,
      families: d.families === 'true',
      legacy: d.legacyKey ? { key: d.legacyKey, map: splitPairs(d.legacyMap) } : null,
      mirrorAttr: d.mirrorAttr || null,
      fontsHref: d.fontsHref || null,
      printTheme: d.printTheme || null,
      comfortKey: d.comfortKey,
      comfortFrom: splitPairs(d.comfortFrom),
      ownThemes: d.ownThemes
    };
  }

  /* ---- configuration ---- */

  var raw = readConfig();
  var requested = raw.themes && raw.themes.length
    ? raw.themes
    : REGISTRY.filter(function (t) { return t.set === 'core'; }).map(function (t) { return t.slug; });
  // Themes the bundle does not have: slug|name|ground|page colour|swatch|family. They are offered
  // too, after the others unless data-themes gives them a place.
  requested = requested.slice();
  String(raw.ownThemes || '').split(';').forEach(function (text) {
    var own = text.split('|').map(function (s) { return s.trim(); });
    if (!own[0] || find(own[0])) return;
    REGISTRY.push({ slug: own[0], name: own[1] || own[0], ground: own[2] || 'dark', colorScheme: own[2] === 'light' ? 'light' : 'dark',
      themeColor: own[3] || '', swatch: own[4] || '', family: own[5] || own[0], set: 'core', fonts: [] });
    if (requested.indexOf(own[0]) < 0) requested.push(own[0]);
  });
  var enabled = [];
  requested.forEach(function (slug) {
    if (find(slug) && enabled.indexOf(slug) < 0) enabled.push(slug);
  });
  // Purple is always in the CSS (it is :root), so it is a valid default even
  // when an app leaves it out of its picker.
  function usable(slug) {
    return slug === BASE || enabled.indexOf(slug) >= 0;
  }

  // data-default="auto": the default follows the OS colour-scheme preference
  // (prefers-color-scheme) until the user picks a theme. The light and dark
  // defaults are data-default-light / data-default-dark, or else the first
  // enabled theme of that kind.
  var auto = raw['default'] === 'auto';
  var schemeQuery = global.matchMedia ? global.matchMedia('(prefers-color-scheme: light)') : null;

  function autoDefault() { return forGround(!!(schemeQuery && schemeQuery.matches)); }
  // The person's own two, for day and for night, come first (set('auto', { dark, light })).
  var pair = {};
  function forGround(light) {
    var mine = pair[light ? 'light' : 'dark'];
    if (mine && usable(mine) && (find(mine).ground === 'light') === light) return mine;
    var wanted = light ? raw.defaultLight : raw.defaultDark;
    if (wanted && usable(wanted)) return wanted;
    var own = usable(raw['default']) && find(raw['default']);
    if (own && (own.ground === 'light') === light) return own.slug;
    for (var i = 0; i < enabled.length; i++) {
      if ((find(enabled[i]).ground === 'light') === light) return enabled[i];
    }
    return enabled[0] || BASE;
  }

  var fallback = auto ? autoDefault()
    : usable(raw['default']) ? raw['default']
    : (enabled[0] || BASE);

  var config = {
    themes: enabled.slice(),
    'default': fallback,
    auto: auto,
    storageKey: raw.storageKey || 'ui-theme',
    families: !!raw.families,
    legacy: raw.legacy && raw.legacy.key ? { key: raw.legacy.key, map: raw.legacy.map || {} } : null,
    mirrorAttr: raw.mirrorAttr || null,
    fontsHref: raw.fontsHref || null,
    printTheme: raw.printTheme || 'auto',
    comfortKey: raw.comfortKey || 'ui-comfort',
    ownKey: 'ui-own-theme'
  };

  /* ---- a theme the person made ----
     Kept on the device, stylesheet and all, so it is there before the first paint (the part `colour`
     makes it): { css, themes: [{ slug, name, ground, themeColor, swatch, family }], from }. */
  var mine = null, mineSheet = null;
  function wearOwn(record) {
    REGISTRY = REGISTRY.filter(function (t) { return !t.mine; });
    enabled = enabled.filter(function (slug) { return find(slug); });
    mine = record && record.css && record.themes ? record : null;
    if (mine) mine.themes.forEach(function (t) {
      REGISTRY.push({ slug: t.slug, name: t.name, ground: t.ground, colorScheme: t.ground === 'light' ? 'light' : 'dark', themeColor: t.themeColor,
        swatch: t.swatch, family: t.family, set: 'core', fonts: [], mine: true });
      enabled.push(t.slug);
    });
    // A constructed stylesheet: a page that forbids inline styles allows it, and it comes after the linked ones.
    if (!mineSheet && mine && global.CSSStyleSheet && doc.adoptedStyleSheets) {
      mineSheet = new global.CSSStyleSheet();
      doc.adoptedStyleSheets = [].slice.call(doc.adoptedStyleSheets).concat(mineSheet);
    }
    if (mineSheet) mineSheet.replaceSync(mine ? mine.css : '');
  }
  function readOwn() {
    try { return JSON.parse(storeGet(config.ownKey)); } catch (e) { return null; }
  }
  // own() reads, own(record) keeps and shows it where it is in use, own(null) forgets it.
  function own(record) {
    if (record === undefined) return mine;
    if (record) storeSet(config.ownKey, JSON.stringify(record)); else storeRemove(config.ownKey);
    dressOwn(record);
    return mine;
  }
  function dressOwn(record) {
    var used = find(before === null ? current : before).mine;
    before = null;
    wearOwn(record);
    if (!used) return;
    var theme = paint(follow ? followed() : resolve(current));
    if (!follow && !theme.mine) storeRemove(config.storageKey);
    syncPickers();
    announce(theme, current);
  }

  function allowed(slug) {
    return slug === config['default'] || enabled.indexOf(slug) >= 0;
  }
  function resolve(slug) {
    return allowed(slug) ? slug : config['default'];
  }

  function stored() {
    var value = storeGet(config.storageKey);
    if (value === null && config.legacy) {
      var old = storeGet(config.legacy.key);
      var mapped = old !== null ? config.legacy.map[old] : undefined;
      if (mapped && allowed(mapped)) {
        // One-time migration, and only onto a theme this app offers: a
        // mapping to a disabled theme would be stored and then fall back to
        // the default on every load. The legacy key is left in place so an
        // older build of the app still finds it.
        value = mapped;
        storeSet(config.storageKey, mapped);
      }
    }
    return value;
  }

  /* ---- painting ---- */

  function meta(name, create) {
    var el = doc.querySelector('meta[name="' + name + '"]');
    if (!el && create) {
      el = doc.createElement('meta');
      el.setAttribute('name', name);
      (doc.head || root).appendChild(el);
    }
    return el;
  }

  var loadedFonts = {};
  function loadFonts(theme) {
    // Optional: only when the app self-hosts font CSS (one file per family,
    // e.g. fonts/space-grotesk.css). Loads fonts for the active theme only.
    if (!config.fontsHref || !theme.fonts) return;
    var base = config.fontsHref.replace(/\/?$/, '/');
    theme.fonts.forEach(function (family) {
      var file = family.toLowerCase().replace(/[^a-z0-9]+/g, '-') + '.css';
      if (loadedFonts[file]) return;
      loadedFonts[file] = true;
      var link = doc.createElement('link');
      link.rel = 'stylesheet';
      link.href = base + file;
      (doc.head || root).appendChild(link);
    });
  }

  var current = null;
  var before = null;    // while preview() shows another theme: the one to go back to
  var follow = false;   // light or dark as the system is

  // The theme for the system's light or dark.
  function followed() {
    var slug = autoDefault();
    if (auto) config['default'] = slug;
    return slug;
  }
  // What a stored value stands for.
  function read(value) {
    var two = /^auto(?::(.*),(.*))?$/.exec(value || '');
    follow = value === null ? auto : !!two;
    if (follow) pair = { dark: two && two[1], light: two && two[2] };
    return follow ? followed() : resolve(value);
  }

  function paint(slug) {
    var theme = find(slug) || find(BASE);
    if (theme.slug === BASE) root.removeAttribute('data-palette');
    else root.setAttribute('data-palette', theme.slug);
    root.setAttribute('data-theme', DATA_THEME[theme.ground] || 'dark');
    root.setAttribute('data-contrast-profile', theme.contrastProfile || 'standard');
    if (config.mirrorAttr) root.setAttribute(config.mirrorAttr, theme.slug);
    var themeColor = meta('theme-color', true);
    if (themeColor) themeColor.setAttribute('content', theme.themeColor);
    var scheme = meta('color-scheme', false);
    // "only light": a light theme is already light, so a browser's forced dark mode
    // (Android Chrome's auto-dark) must leave it alone.
    if (scheme) scheme.setAttribute('content', theme.colorScheme === 'light' ? 'only light' : theme.colorScheme);
    loadFonts(theme);
    current = theme.slug;
    return theme;
  }

  var listeners = [];
  // Every mounted picker's sync function. A picker shows "Match system" or a
  // slug, which can change while the painted slug does not (set() of the
  // current theme, reset(), another tab), so pickers resync on every change
  // of choice, not only on announce().
  var pickerSyncs = [];
  // onChoice() listeners: told of every change of choice, also one that repaints nothing.
  var choiceListeners = [];
  function syncPickers() {
    for (var i = 0; i < pickerSyncs.length; i++) {
      try { pickerSyncs[i](); } catch (e) { /* a removed picker */ }
    }
    choiceListeners.slice().forEach(function (fn) {
      try { fn(chosen()); } catch (e) { if (global.console) global.console.error(e); }
    });
  }

  function announce(theme, previous, printing) {
    var detail = { slug: theme.slug, theme: copy(theme), previous: previous, print: !!printing, preview: before !== null };
    listeners.slice().forEach(function (fn) {
      try { fn(detail); } catch (e) { if (global.console) global.console.error(e); }
    });
    try {
      doc.dispatchEvent(new global.CustomEvent(EVENT, { detail: detail }));
    } catch (e) { /* very old engines: listeners above still ran */ }
  }

  /* ---- public operations ---- */

  // A choice was made: paint it, and tell everyone when that changes the page.
  function show(slug) {
    var previous = current;
    before = null;
    var theme = paint(slug);
    syncPickers();
    if (previous !== theme.slug) announce(theme, previous);
    return theme.slug;
  }

  // 'auto' follows the system, whatever the app's own default is; `two` names the theme for
  // each ground: { dark: 'forest', light: 'paper' }, or one of them; null is the app's own again.
  function set(slug, two) {
    if (slug === 'auto') {
      var dark = (two && 'dark' in two ? two.dark : pair.dark) || '', light = (two && 'light' in two ? two.light : pair.light) || '';
      var value = dark || light ? 'auto:' + dark + ',' + light : 'auto';
      storeSet(config.storageKey, value);
      return show(read(value));
    }
    slug = resolve(slug);
    follow = false;
    storeSet(config.storageKey, slug);
    return show(slug);
  }

  // Forget the user's choice and go back to the default (with
  // data-default="auto", the theme that matches the OS preference).
  function reset() {
    storeRemove(config.storageKey);
    return show(read(null));
  }

  // Show a theme without choosing it; without a slug, go back to the chosen one.
  function preview(slug) {
    if (slug && !allowed(slug)) return current;
    var previous = current, home = before === null ? current : before;
    before = slug && slug !== home ? home : null;
    var theme = paint(slug || home);
    if (previous !== theme.slug) announce(theme, previous);
    return theme.slug;
  }

  // The two themes between which 'auto' goes.
  function system() { return { dark: forGround(false), light: forGround(true) }; }

  // What was chosen: a slug, or 'auto' while the page follows the system.
  function chosen() {
    return follow ? 'auto' : before === null ? current : before;
  }

  function list() {
    var slugs = enabled.slice();
    if (slugs.indexOf(config['default']) < 0) slugs.unshift(config['default']);
    return slugs.map(function (slug) { return copy(find(slug)); });
  }

  function partner(slug) {
    var theme = find(slug || current);
    if (!theme) return null;
    var light = theme.ground === 'light';
    for (var i = 0; i < enabled.length; i++) {
      var other = find(enabled[i]);
      if (other.slug !== theme.slug && other.family === theme.family &&
          (other.ground === 'light') !== light) {
        return other.slug;
      }
    }
    return null;
  }

  function toggleFamily() {
    if (!config.families) return null;
    var other = partner(current);
    return other ? set(other) : null;
  }

  function onChange(fn) {
    listeners.push(fn);
    return function () {
      var i = listeners.indexOf(fn);
      if (i >= 0) listeners.splice(i, 1);
    };
  }

  // Unlike onChange, also called when the choice changes and the painted theme does not:
  // from 'auto' to the very theme the system was showing, or back.
  function onChoice(fn) {
    choiceListeners.push(fn);
    return function () {
      var i = choiceListeners.indexOf(fn);
      if (i >= 0) choiceListeners.splice(i, 1);
    };
  }

  function tokenName(name) {
    return name.indexOf('--') === 0 ? name : '--' + name;
  }
  // For canvas and chart code, which cannot use var(): read computed tokens.
  // Gradient-valued tokens (e.g. --scrim-media) come back as gradient text.
  function token(name, el) {
    return global.getComputedStyle(el || root).getPropertyValue(tokenName(name)).trim();
  }
  function tokens(names, el) {
    var style = global.getComputedStyle(el || root);
    var out = {};
    names.forEach(function (name) {
      out[name] = style.getPropertyValue(tokenName(name)).trim();
    });
    return out;
  }

  // Colour tokens as rgb()/rgba() strings: a token may be a var() alias or a
  // color-mix(), which canvas and chart libraries cannot read. A hidden probe
  // element lets the browser compute the final colour.
  var probe = null;
  function color(name) {
    if (!probe) {
      probe = doc.createElement('span');
      probe.setAttribute('aria-hidden', 'true');
      probe.style.display = 'none';
    }
    if (!probe.parentNode || !root.contains(probe)) (doc.body || root).appendChild(probe);
    probe.style.color = '';
    probe.style.color = 'var(' + tokenName(name) + ')';
    var value = global.getComputedStyle(probe).color;
    // A mixed colour computes to color(srgb r g b [/ a]); make it rgb()/rgba().
    var m = /^color\(srgb\s+([-\d.e]+)\s+([-\d.e]+)\s+([-\d.e]+)(?:\s*\/\s*([-\d.e]+))?\)$/.exec(value);
    if (!m) return /^rgba?\(/.test(value) || !value ? value : viaCanvas(value);
    var c = [m[1], m[2], m[3]].map(function (v) {
      return Math.round(Math.min(1, Math.max(0, parseFloat(v))) * 255);
    });
    var a = m[4] === undefined ? 1 : parseFloat(m[4]);
    return a < 1 ? 'rgba(' + c.join(', ') + ', ' + a + ')' : 'rgb(' + c.join(', ') + ')';
  }
  // Any other syntax the browser computes (oklch(), lab(), color(display-p3 ...)):
  // paint one pixel and read it back as sRGB.
  var pixel = null;
  // Not a colour the browser knows: give it back unchanged rather than a silent black.
  // (Canvas readback can be noised by anti-fingerprinting modes; the value is then a few
  // units off.)
  function viaCanvas(value) {
    if (global.CSS && global.CSS.supports && !global.CSS.supports('color', value)) return value;
    try {
      if (!pixel) {
        var canvas = doc.createElement('canvas');
        canvas.width = canvas.height = 1;
        pixel = canvas.getContext('2d', { willReadFrequently: true });
      }
      pixel.clearRect(0, 0, 1, 1);
      pixel.fillStyle = '#000';
      pixel.fillStyle = value;
      pixel.fillRect(0, 0, 1, 1);
      var d = pixel.getImageData(0, 0, 1, 1).data;
      var a = Math.round(d[3] / 255 * 1000) / 1000;
      return a < 1 ? 'rgba(' + d[0] + ', ' + d[1] + ', ' + d[2] + ', ' + a + ')' : 'rgb(' + d[0] + ', ' + d[1] + ', ' + d[2] + ')';
    } catch (e) { return value; }
  }
  function colors(names) {
    var out = {};
    names.forEach(function (name) { out[name] = color(name); });
    return out;
  }

  // The picker's own words, in English until setLabels() (ui-components.js calls it with its
  // string table, so they follow the page's language) or mountPicker()'s options say otherwise.
  var LABELS = { label: 'Theme', systemLabel: 'Match system', coreLabel: 'Core', optInLabel: 'Opt-in' };
  var mounted = [];
  function setLabels(words) {
    var changed = false;
    for (var k in LABELS) {
      if (words && typeof words[k] === 'string' && words[k] && words[k] !== LABELS[k]) { LABELS[k] = words[k]; changed = true; }
    }
    if (!changed) return;
    // Only the words that are still as this file wrote them: an app may have changed the rest.
    mounted = mounted.filter(function (select) { return select.isConnected; });
    mounted.forEach(relabel);
  }
  function relabel(select) {
    select.__uiWords.forEach(function (w) {
      var now = w.attr ? w.node.getAttribute(w.attr) : w.node.textContent;
      if (now === w.last) write(w);
    });
  }
  // A picker taken off the page and put back was not told of a language change in between.
  function returned(select) {
    if (mounted.indexOf(select) < 0) mounted.push(select);
    relabel(select);
  }
  function write(w) {
    w.last = LABELS[w.key];
    if (w.key === 'label') w.node.__uiThemeNamed = w.last;
    if (w.attr) w.node.setAttribute(w.attr, w.last); else w.node.textContent = w.last;
  }
  // Puts a word on a node: the picker's own option, or the shared one, which setLabels() can change.
  function word(select, node, attr, key, own) {
    var w = { node: node, attr: attr, key: key };
    if (!own) { select.__uiWords.push(w); write(w); }
    else if (attr) node.setAttribute(attr, own);
    else node.textContent = own;
  }

  // Fills a <select> (or appends one to a container) with the enabled themes
  // and keeps it in step with every theme change, including other tabs.
  function mountPicker(target, options) {
    var opts = options || {};
    var host = typeof target === 'string' ? doc.querySelector(target) : target;
    if (!host) return null;
    var select = host.tagName === 'SELECT' ? host : host.appendChild(doc.createElement('select'));
    var named = select.getAttribute('aria-label');
    var labelled = (named && named !== select.__uiThemeNamed) || select.getAttribute('aria-labelledby') ||
      (select.labels && select.labels.length);
    select.__uiWords = [];
    if (!labelled) {
      word(select, select, 'aria-label', 'label', opts.label);
      select.__uiThemeNamed = select.getAttribute('aria-label');
    }

    while (select.firstChild) select.removeChild(select.firstChild);
    if (auto) {
      var system = doc.createElement('option');
      system.value = '';
      word(select, system, null, 'systemLabel', opts.systemLabel);
      select.appendChild(system);
    }
    var themes = list();
    var grouped = themes.some(function (t) { return t.set !== 'core'; });
    var groups = {};
    themes.forEach(function (t) {
      var parent = select;
      if (grouped) {
        var set = t.set === 'core' || (opts.optInLabel && opts.optInLabel === opts.coreLabel) ? 'coreLabel' : 'optInLabel';
        if (!groups[set]) {
          groups[set] = doc.createElement('optgroup');
          word(select, groups[set], 'label', set, opts[set]);
          select.appendChild(groups[set]);
        }
        parent = groups[set];
      }
      var option = doc.createElement('option');
      option.value = t.slug;
      option.textContent = t.name;
      parent.appendChild(option);
    });
    function sync() {
      select.value = auto && follow ? '' : before === null ? current : before;
    }
    sync();

    if (!select.__uiThemeMounted) {
      select.__uiThemeMounted = true;
      mounted.push(select);
      select.addEventListener('change', function () {
        if (select.value === '') reset(); else set(select.value);
      });
      pickerSyncs.push(sync);
    }
    return select;
  }

  function mountToggle(el) {
    if (el.__uiThemeMounted) return;
    el.__uiThemeMounted = true;
    el.addEventListener('click', function () { toggleFamily(); });
  }

  function mountIn(node) {
    if (node.nodeType !== 1) return;
    if (node.hasAttribute('data-ui-theme-picker')) { if (node.__uiThemeMounted) returned(node); else mountPicker(node); }
    if (node.hasAttribute('data-ui-theme-toggle')) mountToggle(node);
    var pickers = node.querySelectorAll('[data-ui-theme-picker]');
    for (var i = 0; i < pickers.length; i++) {
      if (pickers[i].__uiThemeMounted) returned(pickers[i]); else mountPicker(pickers[i]);
    }
    var toggles = node.querySelectorAll('[data-ui-theme-toggle]');
    for (var j = 0; j < toggles.length; j++) mountToggle(toggles[j]);
  }

  // Mount what is in the page now, then anything a framework renders later.
  function autoMount() {
    mountIn(doc.documentElement);
    if (!global.MutationObserver) return;
    new global.MutationObserver(function (records) {
      for (var i = 0; i < records.length; i++) {
        var added = records[i].addedNodes;
        for (var j = 0; j < added.length; j++) mountIn(added[j]);
      }
    }).observe(doc.documentElement, { childList: true, subtree: true });
  }

  /* ---- printing ----
     Paper is light, so a dark theme prints in a light one: the family's
     light partner, else the first light theme the app offers, else Daylight
     (every theme is in ui-theme.css). The saved choice is never touched. */
  function printSlug() {
    var want = config.printTheme;
    if (want === 'none') return null;
    if (want !== 'auto') return find(want) ? want : null;
    var theme = find(current);
    if (!theme || theme.ground === 'light') return null;
    var other = partner(current);
    if (other) return other;
    for (var i = 0; i < enabled.length; i++) {
      if (find(enabled[i]).ground === 'light') return enabled[i];
    }
    return find('daylight') ? 'daylight' : null;
  }

  var screenSlug = null;
  global.addEventListener('beforeprint', function () {
    var slug = printSlug();
    if (!slug || slug === current) return;
    screenSlug = current;
    // Announced (detail.print is true) so charts redraw for paper; nothing is
    // stored and pickers keep showing the screen choice.
    announce(paint(slug), screenSlug, true);
  });
  global.addEventListener('afterprint', function () {
    if (screenSlug === null) return;
    var back = screenSlug;
    var printed = current;
    screenSlug = null;
    announce(paint(back), printed, true);
  });

  /* ---- reading comfort ----
     What a person needs from every app, whatever its theme: an attribute on <html> for each,
     which the stylesheets know (theme-base.css, "Reading comfort"). 'auto' is no attribute
     of ours: as the app and the system have it. Kept under one key, as JSON. */
  var COMFORT = {
    text: ['data-text-size', 'small', 'large', 'larger', 'largest'],
    density: ['data-density', 'compact', 'comfortable', 'spacious'],
    lines: ['data-line-spacing', 'tight', 'wide', 'wider'],
    font: ['data-font', 'easy', 'system', 'serif', 'dyslexic'],
    motion: ['data-motion', 'reduce', 'full'],
    contrast: ['data-contrast', 'more', 'standard'],
    transparency: ['data-transparency', 'reduce']
  };
  var worn = {};      // the values in use, without the 'auto' ones
  var authored = {};  // what the page itself had in the attributes we changed

  function readComfort() {
    var kept = null;
    try { kept = JSON.parse(storeGet(config.comfortKey)); } catch (e) { /* not ours */ }
    if (kept && typeof kept === 'object') return kept;
    var old = {};
    for (var name in raw.comfortFrom) old[name] = storeGet(raw.comfortFrom[name]);
    return old;
  }

  function wear(values) {
    for (var name in COMFORT) {
      var attr = COMFORT[name][0], value = values[name];
      if (COMFORT[name].indexOf(value) > 0) {
        if (!(name in worn)) authored[name] = root.getAttribute(attr);
        worn[name] = value;
        root.setAttribute(attr, value);
      } else if (name in worn) {
        delete worn[name];
        if (authored[name] === null) root.removeAttribute(attr); else root.setAttribute(attr, authored[name]);
      }
    }
    // The distances follow a person's density; an app's own data-density sets the controls alone.
    if (worn.density) root.setAttribute('data-spacing', worn.density); else root.removeAttribute('data-spacing');
  }

  function comfortNow() {
    var out = {};
    for (var name in COMFORT) out[name] = worn[name] || 'auto';
    return out;
  }
  function tellComfort() {
    doc.dispatchEvent(new global.CustomEvent('ui-comfort-change', { detail: comfortNow() }));
  }

  // comfort() reads, comfort({ text: 'large' }) changes what it names, comfort(null) forgets all.
  function comfort(changes) {
    if (changes === undefined) return comfortNow();
    var next = {}, name;
    if (changes) {
      for (name in worn) next[name] = worn[name];
      for (name in changes) next[name] = changes[name];
    }
    wear(next);
    storeSet(config.comfortKey, JSON.stringify(worn));
    tellComfort();
    return comfortNow();
  }

  /* ---- from page to page ----
     Only where ui-pages.css has switched it on (the part `pages`): the new page learns, before it
     is drawn, which way it comes in, and which of its elements the last page's grows into. */
  var other = null;     // the address at the other end
  // [data-ui-shared]: on a page, the element itself; in a list, the one that links to the other end.
  function share(on) {
    [].forEach.call(doc.querySelectorAll('[data-ui-shared]'), function (el) {
      var link = el.closest('a[href]') || el.querySelector('a[href]');
      if (link && link.href !== other) return;
      var key = el.getAttribute('data-ui-shared') || 'item';
      el.style.viewTransitionName = on ? 'ui-shared-' + key : '';
      el.style.viewTransitionClass = on ? 'ui-shared' + (key === 'picture' ? ' ui-shared-picture' : '') : '';
    });
  }
  function cross(moving, way) {
    moving.ready.catch(function () { /* skipped: the page is there at once */ });
    var asked = root.getAttribute('data-motion');
    if (asked === 'reduce' || (asked !== 'full' && global.matchMedia('(prefers-reduced-motion: reduce)').matches)) { moving.skipTransition(); return; }
    share(true);
    root.setAttribute('data-ui-going', way);
    root.toggleAttribute('data-ui-within', !!doc.querySelector('[data-ui-view=""]:not(a)'));
    moving.finished.then(function () {
      share(false);
      root.removeAttribute('data-ui-going');
      root.removeAttribute('data-ui-within');
    });
  }
  global.addEventListener('pageswap', function (e) {
    if (!e.viewTransition) return;
    e.viewTransition.ready.catch(function () { /* skipped */ });
    other = e.activation && e.activation.entry ? e.activation.entry.url : null;
    share(true);
    e.viewTransition.finished.then(function () { share(false); });
  });
  global.addEventListener('pagereveal', function (e) {
    if (!e.viewTransition) return;
    var act = global.navigation && global.navigation.activation, from = act && act.from, way = 'fade';
    other = from ? from.url : null;
    if (from && act.navigationType === 'push') way = 'forward';
    if (from && act.navigationType === 'traverse') way = act.entry.index < from.index ? 'back' : 'forward';
    try {
      way = global.sessionStorage.getItem('ui-going') || way;      // the link said so (ui-pages.js)
      global.sessionStorage.removeItem('ui-going');
    } catch (err) { /* blocked */ }
    cross(e.viewTransition, way);
  });

  /* ---- boot ---- */

  wearOwn(readOwn());
  paint(read(stored()));
  wear(readComfort());

  global.addEventListener('storage', function (e) {
    // key null: another document called localStorage.clear().
    if (e.key === config.ownKey || e.key === null) dressOwn(readOwn());
    if (e.key === config.storageKey || e.key === null) show(read(e.key === null ? null : e.newValue));
    if (e.key === config.comfortKey || e.key === null) { wear(readComfort()); tellComfort(); }
  });

  // Follow the system while the user has not chosen a theme.
  if (schemeQuery) {
    var onScheme = function () {
      if (follow) show(followed());
      else if (auto) followed();
    };
    if (schemeQuery.addEventListener) schemeQuery.addEventListener('change', onScheme);
    else if (schemeQuery.addListener) schemeQuery.addListener(onScheme);
  }

  if (doc.readyState === 'loading') doc.addEventListener('DOMContentLoaded', autoMount);
  else autoMount();

  /* ---- API ----
     UITheme.current()              -> active slug
     UITheme.theme([slug])          -> metadata copy (active theme by default),
                                       incl. contrastProfile: 'standard' | 'high' | 'night'
     UITheme.list()                 -> enabled themes, picker order
     UITheme.set(slug)              -> apply + persist; unknown/disabled -> default;
                                       'auto' follows the system's light or dark,
                                       set('auto', {dark, light}) with these two
     UITheme.chosen()               -> what was chosen: a slug, or 'auto'
     UITheme.onChoice(fn)           -> fn(chosen) after every choice, also one that changes
                                       no colour ('auto' to the theme already showing); returns off()
     UITheme.system()               -> {dark, light}: the themes 'auto' goes between
     UITheme.preview([slug])        -> show a theme without choosing it; without a slug, back
     UITheme.reset()                -> forget the choice; back to the default
                                       (with data-default="auto": the OS preference)
     UITheme.partner([slug])        -> the other ground in the same family, or null
     UITheme.toggleFamily()         -> dark <-> light within the family (manifest families: true)
     UITheme.onChange(fn)           -> fn({slug, theme, previous, print, preview}); returns an unsubscribe
                                       (print is true for the swap around printing, preview
                                       while preview() shows a theme that is not chosen)
     UITheme.own([record])          -> the theme the person made (part `colour`); null forgets it
     UITheme.comfort([changes])     -> {text, density, lines, font, motion, contrast, transparency},
                                       'auto' or a value; changes are applied and kept; null
                                       forgets them. 'ui-comfort-change' tells the document
     UITheme.token(name[, el])      -> computed token value, e.g. token('--canvas-mask')
     UITheme.tokens(names[, el])    -> {name: value}
     UITheme.color(name)            -> the token as an rgb()/rgba() string (for canvas)
     UITheme.colors(names)          -> {name: rgb()} for several tokens
     UITheme.mountPicker(target[, {label, coreLabel, optInLabel, systemLabel}]) -> the <select>
     UITheme.setLabels({label, systemLabel, coreLabel, optInLabel}) -> the words of every
                                       mounted picker that did not get its own
     document 'ui-theme-change' event carries the same detail as onChange. */
  global.UITheme = {
    version: /*@version*/'2.6.3',
    config: config,
    current: function () { return current; },
    theme: function (slug) { var t = find(slug || current); return t ? copy(t) : null; },
    list: list,
    set: set,
    reset: reset,
    chosen: chosen,
    system: system,
    preview: preview,
    own: own,
    comfort: comfort,
    partner: partner,
    toggleFamily: toggleFamily,
    onChange: onChange,
    onChoice: onChoice,
    token: token,
    tokens: tokens,
    color: color,
    colors: colors,
    mountPicker: mountPicker,
    setLabels: setLabels
  };
})(window);
