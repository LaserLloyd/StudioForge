/* GENERATED part ui-chat.js: ThemeForge 2.6.0, drop-in bundle (ui-theme/).
   https://github.com/LaserLloyd/ThemeForge . Do not edit this copy: update the whole
   folder (python ui-theme/update.py) and keep app styles in the app.
   body sha256: 4bc63cbaf86ac664 */
/* ui-chat.js: a conversation with a model: replies that grow while they are written, following the
   end, thinking to fold away, tools to allow, versions of a reply (optional part of ThemeForge; needs
   ui-components.js and ui-waits.js).
   Directions: docs/parts/chat.md

     const chat = UIComponents.chat(host, { onRegenerate: again, onEdit: resend });
     chat.add({ role: 'user', text });
     const reply = chat.add({ role: 'assistant' });
     reply.append(piece); reply.done({ tokens: 812, seconds: 19 });
*/
(function (global) {
  'use strict';
  const UI = global.UIComponents;
  if (!UI || !UI.node) { global.console.error('ui-chat.js needs ui-components.js of the same release before it'); return; }
  if (UI.chat) return;
  const doc = global.document;
  const { node, t } = UI;

  /* ---- Markdown, as elements ---------------------------------------------------------------------
     Text from a model is not trusted: it only ever becomes text and the elements made here. HTML in it
     shows as it was typed, an address must be http, https or mailto, and a picture is a link unless the
     app asks for pictures, because loading one tells its server that this was read. */

  const address = (url) => { const u = String(url).trim(); return /^(https?:\/\/|mailto:)/i.test(u) && UI.safeUrl(u) ? u : ''; };
  const link = (url, kids) => { const u = address(url); return u ? node('a', { href: u, target: '_blank', rel: 'noopener noreferrer nofollow' }, ...kids) : kids; };

  /* The words of one line or paragraph. `open` closes what has no end yet, so half a reply never shows its marks. */
  function words(text, o, depth = 0) {
    if (depth > 16) return [text];
    const out = [], inner = (s, more) => words(s, more ? Object.assign({}, o, more) : o, depth + 1), none = {}; let plain = '', i = 0, pairs = null;
    // Where each [ ends, found once: a wall of them must not be walked again for every one.
    const ends = (at) => { if (!pairs) { pairs = new Map(); const open = []; for (let n = 0; n < text.length; n++) { const c = text[n]; if (c === '\\') n++; else if (c === '[') open.push(n); else if (c === ']' && open.length) pairs.set(open.pop(), n); } } return pairs.get(at); };
    const flush = () => { if (plain) { out.push(plain); plain = ''; } };
    const push = (...n) => { flush(); out.push(...n.flat()); };
    while (i < text.length) {
      const ch = text[i], rest = text.slice(i);
      let m;
      if (ch === '\\' && i + 1 < text.length && /[!-/:-@[-`{-~]/.test(text[i + 1])) { plain += text[i + 1]; i += 2; continue; }
      if (ch === '`') {
        const ticks = rest.match(/^`+/)[0], end = text.indexOf(ticks, i + ticks.length);
        if (end > 0 || o.open) { const code = text.slice(i + ticks.length, end > 0 ? end : undefined).replace(/^ (.+) $/s, '$1'); if (code) push(node('code', { text: code })); i = end > 0 ? end + ticks.length : text.length; continue; }
      }
      if ((ch === '!' && text[i + 1] === '[') || ch === '[') {
        const pic = ch === '!', s = i + (pic ? 2 : 1), close = ends(s - 1), wide = close === undefined, e = wide ? text.length : close + 1;
        const label = text.slice(s, wide ? undefined : close), after = text.slice(e);
        m = after.match(/^\(\s*<?((?:[^\s()<>]|\([^\s()]*\))*)>?(?:\s+(?:"[^"]*"|'[^']*'))?\s*\)/);
        if (m) { const kids = pic && !label ? [m[1]] : inner(label, { label: true }); push(pic && o.images && address(m[1]) ? node('img', { src: address(m[1]), alt: label, loading: 'lazy', referrerpolicy: 'no-referrer' }) : o.label ? kids : link(m[1], kids)); i = e + m[0].length; continue; }
        if (o.open && (wide || (/^\([^)]*$/.test(after)))) { push(inner(label)); i = text.length; continue; }
      }
      m = rest.match(/^(\*\*\*|\*\*|\*|___|__|_|~~)(?=\S)/);
      if (m && !(ch === '_' && /[\p{L}\p{N}]/u.test(text[i - 1] || ''))) {
        // It ends at the last marks of a run that is long enough, so **a *b*** closes both.
        const mark = m[1], size = mark.length; let end = -1;
        for (let at = i + size, tries = 0; !none[mark];) {
          at = text.indexOf(ch, at); if (at < 0 || tries > 99) { none[mark] = true; break; }      // none from here is none further on
          let to = at; while (text[to] === ch) to++;
          const run = to - at, fits = size === 1 ? run === 1 || run === 3 : run >= size;
          if (fits && at > i + size && !/\s/.test(text[at - 1]) && text[at - 1] !== '\\' && !(ch === '_' && /[\p{L}\p{N}]/u.test(text[to] || '')) && ++tries && !inCode(text, i, at)) { end = to - size; break; }
          at = to;
        }
        if (end > 0 || (o.open && mark.length > 1)) {
          const kids = inner(text.slice(i + mark.length, end > 0 ? end : undefined));
          push(mark === '~~' ? node('del', null, ...kids) : mark.length === 3 ? node('strong', null, node('em', null, ...kids)) : node(mark.length === 2 ? 'strong' : 'em', null, ...kids));
          i = end > 0 ? end + mark.length : text.length; continue;
        }
      }
      if (ch === '*' && o.open && /^\*{1,3}$/.test(rest)) break;                                  // a mark that has only begun
      if (!o.label && (ch === 'h' || ch === '<') && !/[\p{L}\p{N}]/u.test(text[i - 1] || '') && (m = rest.match(/^<?(https?:\/\/[^\s<>]+)>?/i))) {
        let u = m[1], n = m[0].length; const tail = u.match(/[.,;:!?'")\]]+$/);
        if (tail && !(tail[0].startsWith(')') && u.includes('('))) { u = u.slice(0, -tail[0].length); n -= tail[0].length; }
        push(link(u, [u])); i += n; continue;
      }
      if (ch === '\n') { if (/ {2,}$/.test(plain) || o.breaks) { plain = plain.replace(/ +$/, ''); push(node('br')); } else plain += '\n'; i++; continue; }
      plain += ch; i++;
    }
    flush();
    return out;
  }
  const inCode = (text, from, at) => ((text.slice(from, at).match(/`/g) || []).length % 2) === 1;

  const FENCE = /^( {0,3})(`{3,}|~{3,})\s*([^\s`]*)[^`]*$/, ITEM = /^(\s*)([-*+]|\d{1,9}[.)])(\s+|$)(.*)$/, RULE = /^ {0,3}([-*_])(\s*\1){2,}\s*$/, HEAD = /^ {0,3}(#{1,6})\s+(.*)$/;
  const title = (s) => { s = s.trimEnd(); let i = s.length; while (s[i - 1] === '#') i--; return i && !/\s/.test(s[i - 1]) ? s : s.slice(0, i).trimEnd(); };
  const cells = (line) => { const s = line.trim().replace(/^\|/, '').replace(/\|$/, ''), out = ['']; for (let i = 0; i < s.length; i++) { if (s[i] === '\\' && s[i + 1] === '|') { out[out.length - 1] += '|'; i++; } else if (s[i] === '|') out.push(''); else out[out.length - 1] += s[i]; } return out.map((c) => c.trim()); };
  const isTable = (a, b) => a !== undefined && b !== undefined && a.includes('|') && b.includes('-') && b.length < 5000 && /^[\s|:-]+$/.test(b) && cells(b).every((c) => /^:?-+:?$/.test(c.trim())) && cells(a).length === cells(b).length;

  /* Only a list that starts at 1 may break into a paragraph: "The year was\n1984. It ..." is no list. */
  const starts = (line) => { const k = line.match(ITEM); return !!k && !!k[4] && !/^(?!1[.)])\d/.test(k[2]); };

  /* blocks(text): the text in pieces that are drawn on their own, so a growing reply redraws only its last one. */
  function blocks(text) {
    const lines = String(text).replace(/\r\n?/g, '\n').split('\n'), out = []; let i = 0;
    const add = (kind, from, extra) => out.push(Object.assign({ kind, raw: lines.slice(from, i).join('\n') }, extra));
    while (i < lines.length) {
      const line = lines[i], from = i; let m;
      if (!line.trim()) { i++; continue; }
      if ((m = line.match(FENCE))) {
        i++; const end = new RegExp('^ {0,3}' + m[2][0] + '{' + m[2].length + ',}\\s*$'); let closed = false;
        while (i < lines.length) { if (end.test(lines[i])) { closed = true; i++; break; } i++; }
        const pad = new RegExp('^ {0,' + m[1].length + '}'); add('code', from, { lang: m[3], closed, body: lines.slice(from + 1, closed ? i - 1 : i).map((l) => l.replace(pad, '')).join('\n') }); continue;
      }
      if ((m = line.match(HEAD))) { i++; add('head', from, { level: m[1].length, body: title(m[2]) }); continue; }
      if (RULE.test(line)) { i++; add('rule', from); continue; }
      if (/^ {0,3}>/.test(line)) { while (i < lines.length && lines[i].trim() && (/^ {0,3}>/.test(lines[i]) || !(FENCE.test(lines[i]) || HEAD.test(lines[i]) || ITEM.test(lines[i])))) i++; add('quote', from, { body: lines.slice(from, i).map((l) => l.replace(/^ {0,3}> ?/, '')).join('\n') }); continue; }
      if ((m = line.match(ITEM)) && m[1].length < 4) {
        const ordered = /\d/.test(m[2]), items = []; let base = m[1].length, loose = false;
        while (i < lines.length) {
          const k = lines[i].match(ITEM);
          if (k && k[1].length <= base + 1 && /\d/.test(k[2]) === ordered && !RULE.test(lines[i])) { base = k[1].length; const pad = base + k[2].length + Math.min(k[3].length || 1, 4); items.push({ pad, n: parseInt(k[2], 10), lines: [k[4]] }); i++; continue; }
          if (k && k[1].length <= base + 1) break;
          const it = items[items.length - 1], indent = lines[i].match(/^\s*/)[0].length;
          if (!lines[i].trim()) { let j = i; while (j < lines.length && !lines[j].trim()) j++; const next = lines[j], q = next && next.match(ITEM); if (next && (next.match(/^\s*/)[0].length >= Math.min(it.pad, base + 2) || (q && q[1].length <= base + 1 && /\d/.test(q[2]) === ordered))) { if (!(q && q[1].length > base + 1)) loose = true; it.lines.push(''); i = j; continue; } break; }
          if (indent <= base && (FENCE.test(lines[i]) || HEAD.test(lines[i]) || RULE.test(lines[i]) || /^ {0,3}>/.test(lines[i]))) break;
          it.lines.push(lines[i].slice(Math.min(indent, it.pad))); i++;
        }
        add('list', from, { ordered, start: items[0].n, loose, items: items.map((q) => q.lines.join('\n')) }); continue;
      }
      if (isTable(line, lines[i + 1])) { i += 2; while (i < lines.length && lines[i].trim() && lines[i].includes('|')) i++; add('table', from, { rows: lines.slice(from, i) }); continue; }
      i++;
      while (i < lines.length && lines[i].trim() && !FENCE.test(lines[i]) && !HEAD.test(lines[i]) && !RULE.test(lines[i]) && !/^ {0,3}>/.test(lines[i]) && !starts(lines[i]) && !isTable(lines[i], lines[i + 1])) i++;
      add('text', from, { body: lines.slice(from, i).map((l) => l.replace(/^ {1,3}/, '')).join('\n') });
    }
    return out;
  }

  function drawBlock(b, o, depth = 0) {
    if (b.kind === 'rule') return node('hr');
    if (b.kind === 'head') return node('h' + b.level, null, ...words(b.body, o));
    if (b.kind === 'quote') return node('blockquote', null, ...drawAll(b.body, o, depth + 1));
    if (b.kind === 'code') {
      const code = node('code', { class: b.lang ? 'language-' + b.lang.replace(/[^\w+#.-]/g, '') : null, text: b.body });
      const copy = node('button', { class: 'ui-codeblock__button', type: 'button' });
      const fig = node('figure', { class: 'ui-codeblock' }, node('figcaption', { class: 'ui-codeblock__bar' }, node('span', { text: b.lang || '' }), copy), node('pre', null, code));
      if (o.highlight && (b.closed || !o.open)) { try { o.highlight(code, b.lang); } catch (e) { global.console.error('chat: highlight', e); } }
      return fig;
    }
    if (b.kind === 'list') {
      return node(b.ordered ? 'ol' : 'ul', { start: b.ordered && b.start !== 1 ? String(b.start) : null }, ...b.items.map((q) => {
        const task = q.match(/^\[([ xX])\]\s+/), body = task ? q.slice(task[0].length) : q;
        const kids = depth > 12 ? [body] : drawAll(body, o, depth + 1);
        const flat = !b.loose && kids[0] && kids[0].tagName === 'P' ? [...kids[0].childNodes, ...kids.slice(1)] : kids;
        return node('li', { class: task ? 'ui-chat__task' : null }, task && node('input', { type: 'checkbox', disabled: true, checked: task[1] !== ' ' }), ...flat);
      }));
    }
    if (b.kind === 'table') {
      const side = cells(b.rows[1]).slice(0, 200).map((c) => (/^:-+:$/.test(c) ? 'center' : /-:$/.test(c) ? 'end' : null)), row = (line, tag) => { const had = cells(line); return node('tr', null, ...side.map((s, i) => { const c = node(tag, null, ...words(had[i] || '', o)); if (s) c.style.textAlign = s; return c; })); };
      return node('div', { class: 'ui-table-wrap' }, node('table', { class: 'ui-table' }, node('thead', null, row(b.rows[0], 'th')), node('tbody', null, ...b.rows.slice(2).map((r) => row(r, 'td')))));
    }
    return node('p', null, ...words(b.body, o));
  }
  const drawAll = (text, o, depth) => (depth > 12 ? [node('p', { text })] : blocks(text).map((b) => drawBlock(b, o, depth)));

  /* markdown(el, options): el.set(text, open) draws it; called again with more text it only touches what changed. */
  function markdown(el, options = {}) {
    let had = [];
    el.classList.add('ui-markdown');
    return {
      el,
      set(text, open = false) {
        const now = blocks(text), o = Object.assign({}, options, { open: false });
        let same = 0; while (same < had.length && same < now.length && had[same].raw === now[same].raw && had[same].kind === now[same].kind && !had[same].wasOpen) same++;
        now.slice(0, same).forEach((b, i) => { b.el = had[i].el; });
        now.slice(same).forEach((b, i) => { const last = open && same + i === now.length - 1; b.wasOpen = last; try { b.el = drawBlock(b, last ? Object.assign({}, options, { open: true }) : o); } catch (e) { global.console.error('chat: markdown', e); b.el = node('p', { text: b.raw }); } });
        had.slice(same).forEach((b) => b.el.remove());
        now.slice(same).forEach((b) => { el.append(b.el); UI.init(b.el); });
        had = now; return el;
      }
    };
  }

  /* ---- Staying at the end ------------------------------------------------------------------------- */

  /* followEnd(scroller, { jump }): keeps the newest in view until the person scrolls up, and again once they
     are back. Growing content, a picture that loads and a keyboard that opens are all noticed by themselves. */
  function followEnd(scroller, options = {}) {
    let on = true, last = scroller.scrollTop, fresh = 0, mine = false, jumped = null;
    /* Where the last jump to the end started. WebKit can put a box that has only just begun to scroll back there. It does so in the
       first drawings after the jump, however long those take, and nobody has touched the box since: that tells it from the reader. */
    let look = 0; const settled = () => { look = 0; if (jumped && --jumped.left > 0) look = global.requestAnimationFrame(settled); else jumped = null; }, touched = () => { jumped = null; };
    const near = () => scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < (options.near || 48);
    const count = node('span', { class: 'ui-count ui-count--accent', hidden: true });
    const jump = options.jump === false ? null : node('button', { class: 'ui-jump ui-chat__jump', type: 'button', hidden: true, on: { click: () => me.toEnd(true) } }, UI.icon('arrow-down'), count);
    if (jump) scroller.after(jump);
    const show = () => { if (!jump) return; jump.hidden = on || near(); count.hidden = !fresh; count.textContent = fresh ? UI.formatNumber(fresh) : ''; jump.setAttribute('aria-label', fresh ? t('chatNew', scroller, { count: fresh }) : t('logEnd', scroller)); };
    const stick = () => { if (on) { const from = scroller.scrollTop; mine = true; scroller.scrollTop = scroller.scrollHeight; last = scroller.scrollTop; if (last - from > 2) { jumped = { from, left: 6 }; if (!look) look = global.requestAnimationFrame(settled); } } show(); };
    const moved = () => { const top = scroller.scrollTop; if (mine && Math.abs(top - last) < 2) { mine = false; return; } mine = false; if (on && jumped && Math.abs(top - jumped.from) < 1) { jumped = null; stick(); return; } const left = scroller.scrollHeight - top - scroller.clientHeight; if (top < last - 1 && left > 2) on = false; else if (left <= 2 || (top > last && near())) { on = true; fresh = 0; } last = top; show(); if (options.onFollow) options.onFollow(on); };
    // A wheel or a finger that goes up lets go at once, even while words pour in.
    // Not when it is a box inside the thread that scrolls.
    const within = (e) => { for (let n = e.target; n && n !== scroller; n = n.parentElement) if (n.scrollTop > 0) return true; return false; };
    const up = (e) => { if (e.deltaY < 0 && !within(e) && scroller.scrollHeight > scroller.clientHeight) { on = false; show(); } };
    let y = 0; const down = (e) => { y = e.touches[0].clientY; }, drag = (e) => { if (e.touches[0].clientY > y + 6 && !within(e) && scroller.scrollHeight > scroller.clientHeight) { on = false; show(); } };
    const grown = global.ResizeObserver ? new global.ResizeObserver(stick) : null;
    const watch = () => { if (grown) { grown.disconnect(); grown.observe(scroller); [...scroller.children].slice(-3).forEach((c) => grown.observe(c)); } };
    const kids = new global.MutationObserver(() => { watch(); stick(); }); kids.observe(scroller, { childList: true }); watch();
    scroller.addEventListener('scroll', moved, { passive: true }); ['wheel', 'pointerdown', 'touchstart', 'keydown'].forEach((type) => scroller.addEventListener(type, touched, { passive: true })); scroller.addEventListener('wheel', up, { passive: true }); scroller.addEventListener('touchstart', down, { passive: true }); scroller.addEventListener('touchmove', drag, { passive: true }); doc.addEventListener('ui-strings', show);
    const me = {
      get following() { return on; },
      toEnd(smooth) { on = true; fresh = 0; if (smooth && scroller.scrollTo && doc.documentElement.dataset.motion !== 'reduce' && scroller.scrollHeight - scroller.scrollTop < 4000 && !(global.matchMedia && global.matchMedia('(prefers-reduced-motion: reduce)').matches)) { scroller.scrollTo({ top: scroller.scrollHeight, behavior: 'smooth' }); show(); } else stick(); },
      /* grew(new messages): for an app that wants the number on the button. */
      grew(n = 0) { if (!on) fresh += n; stick(); },
      destroy() { global.cancelAnimationFrame(look); ['wheel', 'pointerdown', 'touchstart', 'keydown'].forEach((type) => scroller.removeEventListener(type, touched)); if (grown) grown.disconnect(); kids.disconnect(); if (jump) jump.remove(); scroller.removeEventListener('scroll', moved); scroller.removeEventListener('wheel', up); scroller.removeEventListener('touchstart', down); scroller.removeEventListener('touchmove', drag); doc.removeEventListener('ui-strings', show); }
    };
    return me;
  }

  /* draft(field, key): what was typed and not sent is there again after a reload. clear() once it is sent. */
  function draft(field, key) {
    const box = UI.keep('ui-draft-' + key); let timer = 0;
    const save = () => { global.clearTimeout(timer); if (field.value.trim()) box.set({ text: field.value, at: Date.now() }); else box.clear(); };
    const later = () => { global.clearTimeout(timer); timer = global.setTimeout(save, 300); };
    const had = box.get();
    if (had && typeof had.text === 'string' && !field.value) { field.value = had.text; field.dispatchEvent(new global.Event('input', { bubbles: true })); }
    field.addEventListener('input', later); global.addEventListener('pagehide', save);
    return { save, get kept() { return !!box.get(); }, clear() { global.clearTimeout(timer); box.clear(); }, destroy() { save(); field.removeEventListener('input', later); global.removeEventListener('pagehide', save); } };
  }

  /* ---- The conversation --------------------------------------------------------------------------- */

  const iconButton = (name, act) => node('button', { class: 'ui-btn ui-btn--ghost ui-btn--icon ui-btn--sm', type: 'button', on: { click: act } }, UI.icon(name));
  const seconds = (s) => (s < 60 ? t('chatSeconds', null, { n: UI.formatNumber(s, { maximumFractionDigits: s < 10 ? 1 : 0 }) }) : Math.floor(s / 60) + ':' + String(Math.floor(s % 60)).padStart(2, '0'));
  const name = (b, w, host) => { const s = t(w, host); b.setAttribute('aria-label', s); b.title = s; };

  /* chat(host, options): see docs/parts/chat.md. */
  function chat(host, options = {}) {
    const o = Object.assign({ markdown: true }, options), all = [], relabel = new Set(); let count = 0;
    const thread = node('div', { class: 'ui-thread ui-chat__thread', role: 'log', tabindex: '0' });
    host.classList.add('ui-chat'); host.append(thread);
    const end = followEnd(thread, { onFollow: o.onFollow });
    const draw = (el, mine) => { if (typeof o.markdown === 'function') return { set: (text, open) => o.markdown(el, text, open) }; if (o.markdown) return (UI.markdown.ready && UI.markdown.ready() ? UI.markdown : markdown)(el, Object.assign({ highlight: o.highlight, images: o.images, breaks: mine || o.breaks }, o.text, mine ? { thinking: 'text' } : null)); el.classList.add('ui-chat__plain'); return { set: (text) => { el.textContent = text; } }; };
    const forget = (m) => { const i = all.indexOf(m); if (i >= 0) all.splice(i, 1); }, fresh = () => { do count++; while (all.some((m) => m.id === 'm' + count)); return 'm' + count; };

    function add(from = {}) {
      const id = from.id === undefined ? fresh() : String(from.id), role = from.role === 'user' || from.role === 'note' ? from.role : 'assistant', mine = role === 'user';
      if (role === 'note') { const el = node('p', { class: 'ui-notice', text: from.text || '' }); thread.append(el); const n = { id, role, el, get text() { return el.textContent; }, set text(v) { el.textContent = v; }, remove() { el.remove(); forget(n); } }; all.push(n); end.grew(1); return n; }
      const versions = from.versions && from.versions.length ? from.versions.map((v) => Object.assign({ text: '', steps: [] }, typeof v === 'string' ? { text: v } : v)) : [{ text: from.text || '', thought: from.thought || '', meta: from.meta, steps: [] }];
      if (from.meta && !versions[versions.length - 1].meta) versions[versions.length - 1].meta = from.meta;
      let at = versions.length - 1, open = false, waiting = null, frame = 0, thinkBegan = 0;
      const bubble = node('div', { class: 'ui-bubble ui-bubble--' + (mine ? 'user' : 'prose') }), body = node('div', { class: 'ui-chat__body', dir: 'auto' }), extras = node('div', { class: 'ui-chat__extras' }), meta = node('div', { class: 'ui-chat__meta' }), foot = node('div', { class: 'ui-chat__foot' }), slot = node('div');
      const el = node('article', { class: 'ui-chat__message', 'data-ui-role': role, 'data-id': id }, extras, bubble, slot, foot);
      bubble.append(body);
      const writer = draw(body, mine), v = () => versions[at], own = !mine && !!writer.think;                 // the markdown part shows the thinking itself
      const now = () => { frame = 0; if (thought) thought.writer.set(v().thought || '', thought.el.hasAttribute('data-ui-live')); if (own) writer.set(v().text, open, { thinking: v().thought, stats: { seconds: v().thoughtFor, tokens: v().thoughtTokens }, ended: v().ended }); else writer.set(v().text, open); bubble.hidden = !v().text && !(own && v().thought) && !editing; };
      const soon = () => { if (!frame) frame = global.requestAnimationFrame(now); };
      let thought = null, editing = null, editButton = null, steps = new Map();

      function think(piece, over) {
        if (own) { if (piece) { if (!thinkBegan) thinkBegan = Date.now(); v().thought = (v().thought || '') + piece; } if (over && thinkBegan && !v().thoughtFor) v().thoughtFor = (Date.now() - thinkBegan) / 1000; soon(); return; }
        if (!thought) { thinkBegan = piece ? Date.now() : 0; const sum = node('summary'), text = node('div', { class: 'ui-chat__thought', dir: 'auto' }); thought = { el: node('details', { class: 'ui-details ui-chat__think' }, sum, text), sum, writer: draw(text), text }; extras.prepend(thought.el); }
        if (piece) v().thought = (v().thought || '') + piece;
        if (over && thinkBegan && !v().thoughtFor) v().thoughtFor = (Date.now() - thinkBegan) / 1000;
        thought.el.toggleAttribute('data-ui-live', !over); soon();
        const took = v().thoughtFor; thought.sum.textContent = !over ? t('waitThinking', el) : took ? t('chatThought', el, { time: seconds(took) }) : t('chatThoughts', el);
      }
      function paint() {
        [...extras.children].forEach((c) => c.remove()); thought = null; steps = new Map(); thinkBegan = 0;
        if (v().thought) think('', true);
        (v().steps || []).slice().forEach((s) => step(s)); sources(v().sources); foots(); now();
      }
      function foots() {
        foot.replaceChildren();
        foot.hidden = open; if (open) return;
        const m = v().meta || {}, bits = [m.time, m.model, m.tokens && m.seconds ? t('chatSpeed', el, { n: UI.formatNumber(m.tokens / m.seconds, { maximumFractionDigits: 1 }) }) : m.tokens ? t('chatTokens', el, { n: UI.formatNumber(m.tokens) }) : '', m.note].filter(Boolean);
        meta.replaceChildren(node('span', { text: bits.join(' \u00b7 ') }));
        if (m.context && m.context[1] > 0) { const part = m.context[0] / m.context[1]; meta.append(node('span', { class: 'ui-chat__room', 'data-ui-full': part > .85 }, node('progress', { class: 'ui-progress', max: '1', value: String(Math.min(1, part)), 'aria-hidden': 'true' }), node('span', { text: t('chatRoom', el, { used: UI.formatNumber(m.context[0]), total: UI.formatNumber(m.context[1]) }) }))); }
        if (versions.length > 1) { const back = iconButton('chevron-left', () => me.version(at - 1)), on = iconButton('chevron-right', () => me.version(at + 1)); name(back, 'chatPrevious', el); name(on, 'chatNext', el); back.disabled = !at; on.disabled = at === versions.length - 1; foot.append(node('span', { class: 'ui-chat__versions' }, back, node('span', { text: t('chatVersion', el, { n: UI.formatNumber(at + 1), total: UI.formatNumber(versions.length) }) }), on)); }
        if (v().text) { const c = iconButton('copy', () => UI.copy(v().text).then((ok) => { UI.announce(t(ok ? 'copied' : 'copyFailed', el)); c.replaceChildren(UI.icon(ok ? 'check' : 'x')); global.setTimeout(() => c.replaceChildren(UI.icon('copy')), 1500); })); name(c, 'copy', el); foot.append(c); }
        if (!mine && o.onRegenerate) { const r = iconButton('refresh-cw', () => o.onRegenerate(me)); name(r, 'chatAgain', el); foot.append(r); }
        if (mine && o.onEdit) { editButton = iconButton('pencil', edit); name(editButton, 'chatEdit', el); foot.append(editButton); }
        if (bits.length || m.context) foot.append(meta);
      }
      function edit() {
        if (editing) return;
        const box = node('textarea', { class: 'ui-textarea ui-textarea--auto', rows: '1' }); box.value = v().text; name(box, 'chatEdit', el); box.removeAttribute('title');
        const shut = () => { editing.remove(); editing = null; body.hidden = false; foot.hidden = false; editButton.focus(); };
        const go = () => { const text = box.value.trim(); if (!text) return; const was = v().text; shut(); if (text !== was && o.onEdit(me, text) !== false) { me.text = text; editButton.focus(); } };
        editing = node('div', { class: 'ui-chat__edit', on: { keydown: (e) => { if (e.isComposing) return; if (e.key === 'Escape') { e.stopPropagation(); shut(); } else if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) go(); } } }, box, node('span', { class: 'ui-chat__acts' }, node('button', { class: 'ui-btn ui-btn--ghost ui-btn--sm', type: 'button', text: t('cancel', el), on: { click: shut } }), node('button', { class: 'ui-btn ui-btn--primary ui-btn--sm', type: 'button', text: t('chatSend', el), on: { click: go } })));
        body.hidden = true; foot.hidden = true; bubble.append(editing); UI.autosize(box); box.focus(); box.setSelectionRange(box.value.length, box.value.length);
      }
      /* step({ id, label, detail, state }): something the model does. State ask puts Allow and Deny beside it. */
      function step(s) {
        const key = String(s.id), old = steps.get(key), it = old || { el: node('div', { class: 'ui-chat__step' }) }; it.s = Object.assign({}, it.s, s);
        const st = it.s.state || 'running', mark = st === 'running' ? node('span', { class: 'ui-spinner ui-chat__spin', 'aria-hidden': 'true' }) : UI.icon(st === 'done' ? 'check' : st === 'failed' || st === 'denied' ? 'x' : 'shield');
        const head = [mark, node('span', { class: 'ui-chat__label', text: it.s.label || key }), node('span', { class: 'ui-chat__state', text: t({ running: 'chatRunning', done: 'chatDone', failed: 'chatFailed', denied: 'chatDenied', ask: 'chatAsks' }[st] || 'chatRunning', el) })];
        const wasOpen = it.el.querySelector('details[open]');
        it.el.dataset.uiState = st;
        it.el.replaceChildren(...(it.s.detail ? [node('details', { open: !!wasOpen || st === 'ask' }, node('summary', null, ...head), node('pre', { class: 'ui-chat__detail', text: typeof it.s.detail === 'string' ? it.s.detail : JSON.stringify(it.s.detail, null, 2) }))] : [node('div', { class: 'ui-chat__line' }, ...head)]));
        if (st === 'ask') { const say = (yes) => { step({ id: key, state: yes ? 'running' : 'denied' }); if (o.onAllow) o.onAllow(me, key, yes); (it.el.querySelector('summary') || thread).focus({ preventScroll: true }); }; it.el.append(node('span', { class: 'ui-chat__acts' }, node('button', { class: 'ui-btn ui-btn--sm', type: 'button', text: t('chatDeny', el), on: { click: () => say(false) } }), node('button', { class: 'ui-btn ui-btn--primary ui-btn--sm', type: 'button', text: t('chatAllow', el), on: { click: () => say(true) } }))); }
        if (!old) { steps.set(key, it); extras.append(it.el); }
        const kept = v().steps = v().steps || [], n = kept.findIndex((q) => String(q.id) === key); if (n < 0) kept.push(it.s); else kept[n] = it.s;
      }
      function sources(list) { const old = el.querySelector('.ui-chat__sources'); if (old) old.remove(); if (!list || !list.length) return; bubble.after(node('ol', { class: 'ui-chat__sources', 'aria-label': t('chatSources', el) }, ...list.map((s) => node('li', null, link(s.url, [s.title || s.url]))))); }
      /* Besides the one line without a name (waiting), a line for each id, for calls that run at once. */
      const named = new Map(), lines = () => [...named.values()].concat(waiting || []);
      const stopWait = () => { if (waiting) { waiting.destroy(); waiting = null; } };
      const stopLines = () => { stopWait(); named.forEach((w) => w.destroy()); };
      /* One line goes and the others go on: its room closes slowly, so that what is below does not jump. */
      function fold(w) {
        const room = node('div', { 'aria-hidden': 'true' }), high = w.el.getBoundingClientRect().height; w.el.before(room); w.destroy();
        if (!room.animate || doc.documentElement.dataset.motion === 'reduce' || (global.matchMedia && global.matchMedia('(prefers-reduced-motion: reduce)').matches)) room.remove();
        else room.animate([{ height: high + 'px' }, { height: '0px' }], { duration: 180, easing: 'ease-out' }).onfinish = () => room.remove();
      }
      function line({ id, ...q }) {
        const key = String(id), w = named.get(key);
        if (q.state === 'done') { if (w) fold(w); return; }
        begin(); if (w) { w.set(q); return; }
        const made = UI.wait(slot, q); named.set(key, made); made.on('end', () => named.delete(key));
      }

      const me = {
        id, role, el,
        get text() { return v().text; }, set text(value) { v().text = String(value); if (open) soon(); else { now(); foots(); } },
        get versions() { return versions.map((x) => x.text); }, get open() { return open; },
        /* The waiting line without a name, else the newest named one, or null: for something that follows it, such as a character. */
        get waiting() { return waiting && waiting.el.parentNode ? waiting : [...named.values()].pop() || null; },
        /* wait(state or options): what it is doing before the first word. With an id, a line of its own until state 'done'. */
        wait(w) { const q = typeof w === 'string' ? { state: w } : w || { state: 'thinking' }; if (q.id !== undefined && q.id !== null) { line(q); return me; } begin(); if (waiting && waiting.el.parentNode) waiting.set(q); else waiting = UI.wait(slot, q); return me; },
        append(piece) { begin(); stopWait(); if (own ? v().thought && !v().thoughtFor : thought && thought.el.hasAttribute('data-ui-live')) think('', true); v().text += piece; soon(); return me; },
        think(piece) { begin(); stopWait(); think(piece, false); return me; },
        step(s) { lines().forEach((w) => w.beat()); step(s); return me; },
        sources(list) { v().sources = list; sources(list); return me; },
        done(m) { delete v().ended; if (m) v().meta = Object.assign({}, v().meta, m); finish(); return me; },
        fail(message, retry) { lines().forEach((w) => w.fail(message)); v().ended = 'failed'; finish(); clearError(); el.dataset.uiState = 'failed'; el.append(node('div', { class: 'ui-callout ui-callout--danger ui-chat__error', role: 'alert' }, node('span', { text: message || t('waitFailed', el) }), retry && node('button', { class: 'ui-btn ui-btn--sm', type: 'button', text: t('viewerRetry', el), on: { click: () => { clearError(); retry(me); } } }))); return me; },
        /* again(): a new, empty version of this reply to write into; the older ones stay to look at. */
        again() { clearError(); versions.push({ text: '', steps: [] }); at = versions.length - 1; paint(); begin(); return me; },
        version(n) { if (n === undefined) return at; if (open || !versions[n]) return me; at = n; paint(); if (o.onVersion) o.onVersion(me, n); const b = foot.querySelector('.ui-chat__versions button:not(:disabled)'); if (b) b.focus(); return me; },
        edit, remove() { stopLines(); global.cancelAnimationFrame(frame); relabel.delete(reword); el.remove(); forget(me); if (open) { open = false; if (o.onBusy) o.onBusy(false, me); } }
      };
      const reword = () => { if (!open && !editing) paint(); };
      const clearError = () => { delete el.dataset.uiState; const e = el.querySelector('.ui-chat__error'); if (e) e.remove(); };
      // While a reply grows it is busy, so a screen reader hears it once, whole.
      function begin() { if (open) return; clearError(); open = true; el.setAttribute('aria-busy', 'true'); foots(); if (o.onBusy) o.onBusy(true, me); }
      function finish() { stopLines(); const was = open; open = false; if (thought || (own && v().thought)) think('', true); global.cancelAnimationFrame(frame); now(); el.removeAttribute('aria-busy'); foots(); if (was && o.onBusy) o.onBusy(false, me); }
      relabel.add(reword);
      all.push(me); paint(); thread.append(el); end.grew(1); if (mine) end.toEnd();
      return me;
    }
    const words_ = () => { thread.setAttribute('aria-label', o.label || t('chatLabel', host)); relabel.forEach((f) => f()); };
    doc.addEventListener('ui-strings', words_); words_();
    return {
      el: thread, add, end, get messages() { return all.slice(); }, get: (id) => all.find((m) => m.id === String(id)) || null,
      /* cut(message): takes away everything after it, before a changed question is sent again. */
      cut(message) { const i = all.indexOf(message); if (i >= 0) all.slice(i + 1).forEach((m) => m.remove()); },
      clear() { all.slice().forEach((m) => m.remove()); relabel.clear(); },
      destroy() { doc.removeEventListener('ui-strings', words_); all.slice().forEach((m) => m.remove()); end.destroy(); thread.remove(); host.classList.remove('ui-chat'); }
    };
  }

  UI.chat = chat;
  UI.followEnd = followEnd;
  if (!UI.markdown) UI.markdown = markdown;                          // the part markdown brings a fuller one, before or after this file
  UI.draft = draft;
  UI.chat.sums = { blocks, address };
  UI.part('chat', /*@version*/'2.6.0', true);
})(window);
