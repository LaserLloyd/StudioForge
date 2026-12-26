/* GENERATED part ui-waits.js: ThemeForge 2.4.2, drop-in bundle (ui-theme/).
   https://github.com/LaserLloyd/ThemeForge . Do not edit this copy: update the whole
   folder (python ui-theme/update.py) and keep app styles in the app.
   body sha256: 89d5f1adab6a954f */
/* ui-waits.js: what to show while something takes time: one call that is told the state and draws it,
   says how long it has been, and offers a way out when it stalls (optional part of ThemeForge; needs
   ui-components.js).
   Directions: docs/parts/waits.md

     const wait = UIComponents.wait(host, { state: 'thinking', onCancel: stop });
     wait.set({ state: 'drafting' });  wait.beat();      // it is alive: a word came in
     wait.done(answer);                                  // the answer takes its place
*/
(function (global) {
  'use strict';
  const UI = global.UIComponents;
  if (!UI || !UI.node) { global.console.error('ui-waits.js needs ui-components.js of the same release before it'); return; }
  if (UI.wait) return;
  const doc = global.document;
  const { node, t } = UI;

  /* Each state: its words and how many little pieces its picture is made of. The motion is in ui-waits.css. */
  const STATES = {
    working: ['waitWorking', 3], thinking: ['waitThinking', 3], drafting: ['waitDrafting', 3], searching: ['waitSearching', 4], reading: ['waitReading', 4],
    loading: ['waitLoading', 4], model: ['waitModel', 4], queued: ['waitQueued', 4], picture: ['waitPicture', 9], tool: ['waitTool', 4],
    connecting: ['waitConnecting', 3], saving: ['waitSaving', 3], listening: ['waitListening', 5], speaking: ['waitSpeaking', 5]
  };

  const clock = (ms) => { const s = Math.floor(ms / 1000), m = Math.floor(s / 60), two = (n) => String(n).padStart(2, '0'); return m >= 60 ? Math.floor(m / 60) + ':' + two(m % 60) + ':' + two(s % 60) : m + ':' + two(s % 60); };
  const still = () => doc.documentElement.dataset.motion === 'reduce' || (!!global.matchMedia && global.matchMedia('(prefers-reduced-motion: reduce)').matches);

  /* What is due at a moment, apart from the page: nothing, the picture, the time as well, or stalled. */
  function phase(waited, quiet, o) {
    if (waited < o.after) return 'quiet';
    if (o.stall && quiet >= o.stall) return 'stalled';
    return waited >= o.long ? 'long' : 'short';
  }

  /* waitMark(state): only the little moving picture, for a place that has its own words. */
  function waitMark(state = 'working') {
    const mark = node('span', { class: 'ui-wait__mark', 'aria-hidden': 'true' });
    const paint = (s) => { const kind = STATES[s] ? s : 'working'; if (mark.dataset.uiMark === kind) return; mark.dataset.uiMark = kind; mark.replaceChildren(...Array.from({ length: STATES[kind][1] }, () => node('i'))); };
    paint(state);
    return Object.assign(mark, { uiState: paint });
  }

  /* wait(host, options): see docs/parts/waits.md. */
  function wait(host, options = {}) {
    const o = Object.assign({ state: 'working', after: 1000, long: 10000, stall: 60000, size: 'row' }, options);
    // since: when the server began, so that a reload goes on counting instead of starting again.
    const from = Math.min(Date.now(), Number(new Date(o.since === undefined || o.since === null ? Date.now() : o.since)) || Date.now());
    let began = from, beat = Date.now(), timer = 0, told = '', shown = '', over = false, was = '';
    const hears = { state: [], end: [] }, emit = (type, detail) => hears[type].slice().forEach((fn) => { try { fn(detail); } catch (e) { global.console.error(e); } });
    const mark = waitMark(o.state);
    const text = node('span', { class: 'ui-wait__text', role: 'status' }), detail = node('span', { class: 'ui-wait__detail' }), time = node('span', { class: 'ui-wait__time', 'aria-hidden': 'true' });
    const bar = node('progress', { class: 'ui-progress ui-wait__bar', max: '1' });
    const again = node('button', { class: 'ui-btn ui-btn--sm', type: 'button', on: { click: () => { const r = o.onRetry; me.set({ state: o.state, value: null }); began = beat = Date.now(); tick(); r(); } } });
    const stop = node('button', { class: 'ui-btn ui-btn--ghost ui-btn--sm', type: 'button', on: { click: () => { const f = o.onCancel; end(); f(); } } });
    const acts = node('span', { class: 'ui-wait__acts' }, again, stop);
    const box = node('div', { class: 'ui-wait ui-wait--' + (o.size === 'block' ? 'block' : o.size === 'inline' ? 'inline' : 'row') }, mark, node('span', { class: 'ui-wait__words' }, text, detail), time, bar, acts);
    if (o.ratio) box.style.setProperty('aspect-ratio', String(o.ratio));
    host.append(box); host.setAttribute('aria-busy', 'true');

    const word = () => (o.label !== undefined && o.label !== '' ? o.label : o.state === 'queued' && o.position > 0 ? t('waitPlace', box, { n: UI.formatNumber(o.position) }) : t((STATES[o.state] || STATES.working)[0], box));
    const known = () => typeof o.value === 'number' && isFinite(o.value);
    function paint() {
      const now = Date.now(), p = o.failed ? 'failed' : phase(now - began, now - beat, o);
      if (p !== shown) { shown = p; box.dataset.uiPhase = p; }
      mark.uiState(o.state);
      const say = p === 'failed' ? o.failed : p === 'stalled' ? t('waitSlow', box) : p === 'quiet' ? '' : word();
      if (say !== told) { told = say; text.textContent = say; }
      const more = p === 'failed' ? '' : p === 'stalled' ? word() : [o.detail, o.usual && p === 'long' && t('waitUsual', box, { time: clock(o.usual) })].filter(Boolean).join(' \u00b7 ');
      if (detail.textContent !== more) detail.textContent = more;
      const late = (p === 'long' || p === 'stalled') && !known() ? clock(now - began) : known() && p !== 'quiet' && p !== 'failed' ? UI.formatNumber(o.value, { style: 'percent', maximumFractionDigits: 0 }) : '';
      if (time.textContent !== late) time.textContent = late;
      bar.hidden = !known() || p === 'quiet' || p === 'failed';
      if (known()) bar.value = Math.min(1, Math.max(0, o.value));
      const stuck = p === 'stalled' || p === 'failed';
      again.hidden = !(stuck && o.onRetry); stop.hidden = !(o.onCancel && (stuck || p === 'long' || o.cancel)); acts.hidden = again.hidden && stop.hidden;
      const is = o.state + ' ' + p; if (is !== was) { was = is; emit('state', { state: o.state, phase: p }); }         // last: a listener may change the wait
    }
    const words = () => { again.textContent = t('viewerRetry', box); stop.textContent = t('cancel', box); bar.setAttribute('aria-label', word()); told = null; paint(); };
    /* The next look is when something changes: the end of the quiet second, then every second. */
    function tick() { global.clearTimeout(timer); if (over) return; paint(); if (over || o.failed) return; global.clearTimeout(timer); const waited = Date.now() - began; timer = global.setTimeout(tick, waited < o.after ? o.after - waited + 5 : 1000 - (waited % 1000) + 5); }
    function end() { if (over) return; over = true; global.clearTimeout(timer); doc.removeEventListener('ui-strings', words); box.remove(); if (![...host.children].some((c) => c.classList.contains('ui-wait'))) host.removeAttribute('aria-busy'); emit('end', {}); }

    const me = {
      el: box,
      get state() { return o.state; }, get waited() { return Date.now() - began; }, get phase() { return shown; },
      /* set({ state, label, detail, value, position }): what changed; it also counts as a sign of life. */
      set(next) { if (over) return me; const s = next.state, was = o.state; if (s && s !== was) o.label = o.detail = undefined; Object.assign(o, next); if (s && !STATES[s]) o.state = 'working'; if (s && next.value === undefined) o.value = null; o.failed = ''; beat = Date.now(); if (o.state !== was) { delete box.dataset.uiHeard; box.style.removeProperty('--ui-wait-level'); } bar.setAttribute('aria-label', word()); tick(); return me; },
      beat() { beat = Date.now(); if (shown === 'stalled') tick(); return me; },
      /* level(0 to 1): the sound while listening or speaking. */
      level(v) { box.dataset.uiHeard = ''; box.style.setProperty('--ui-wait-level', String(Math.min(1, Math.max(0, +v || 0)))); return me; },
      fail(message) { if (over) return me; o.failed = message || t('waitFailed', box); tick(); return me; },
      /* done(content): what came takes the place of the waiting, and the page around it slides instead of jumping. */
      done(content) {
        if (over) return null;
        if (!content) { end(); return null; }
        const from = box.getBoundingClientRect().height, list = Array.isArray(content) ? content : [content];
        if (list.length !== 1 || !(list[0] instanceof global.Element)) { box.before(...list); end(); return content; }
        const el = list[0]; box.before(el); end();
        const to = el.getBoundingClientRect().height;
        if (el.animate && !still() && shown !== 'quiet' && Math.abs(to - from) > 4) el.animate([{ height: from + 'px', overflow: 'clip', opacity: .4 }, { height: to + 'px', overflow: 'clip', opacity: 1 }], { duration: 180, easing: 'ease-out' });
        return content;
      },
      /* on('state' | 'end', fn): told of each change of state or phase, and once that it is over, at once when it is already. Returns what stops it. */
      on(type, fn) { if (over && type === 'end') fn({}); if (over || !hears[type]) return () => {}; hears[type].push(fn); return () => { const i = hears[type].indexOf(fn); if (i >= 0) hears[type].splice(i, 1); }; },
      destroy: end
    };
    if (!STATES[o.state]) o.state = 'working';
    doc.addEventListener('ui-strings', words); words(); tick();
    return me;
  }

  /* waiting(host, promise or function, options): the whole of it for one request. The wait shows when it
     takes long, goes when it is over, and says so when it failed. Resolves with what came. */
  async function waiting(host, work, options = {}) {
    const run = typeof work === 'function', stopped = () => { const e = new Error('stopped'); e.name = 'AbortError'; return e; };
    for (;;) {
      const stopper = new global.AbortController(); let choose = null; const choice = new Promise((r) => { choose = r; });   // 'again' or 'stop'
      const w = wait(host, Object.assign({}, options, run ? { onRetry: () => choose('again'), onCancel: () => { choose('stop'); if (options.onCancel) options.onCancel(); } } : {}));
      const tried = (async () => (run ? work({ wait: w, signal: stopper.signal }) : work))().then((value) => ({ value }), (error) => ({ error }));
      let end = await Promise.race([tried, choice]);
      if (end.error && run) { w.fail(options.failed); const more = await choice; if (more === 'stop') { w.destroy(); throw end.error; } end = more; }
      w.destroy();
      if (typeof end === 'string') { stopper.abort(); if (end === 'stop') throw stopped(); continue; }
      if (end.error) throw end.error;
      return end.value;
    }
  }

  UI.wait = wait;
  UI.waiting = waiting;
  UI.waitMark = waitMark;
  UI.wait.states = Object.keys(STATES);
  UI.wait.sums = { phase, clock };
  UI.part('waits', /*@version*/'2.4.2', true);
})(window);
