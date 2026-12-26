/* GENERATED part ui-live.js: ThemeForge 2.4.2, drop-in bundle (ui-theme/).
   https://github.com/LaserLloyd/ThemeForge . Do not edit this copy: update the whole
   folder (python ui-theme/update.py) and keep app styles in the app.
   body sha256: 05b14d24394fe2e9 */
/* ui-live.js: what is going on now: a log that follows, jobs with progress, and what to do when
   the connection drops (optional part of ThemeForge; needs ui-components.js).
   Directions: docs/parts/live.md

     const log = UIComponents.logView(host, { max: 5000 }); log.add('Loaded', 'info');
     const jobs = UIComponents.jobs(host); jobs.set('dl-1', { label: 'Model', value: 0.4 });
     const link = UIComponents.connection({ connect: open });
*/
(function (global) {
  'use strict';
  const UI = global.UIComponents;
  if (!UI || !UI.node) { global.console.error('ui-live.js needs ui-components.js of the same release before it'); return; }
  if (UI.logView) return;
  const doc = global.document;
  const { node, t } = UI;

  /* ---- Log ------------------------------------------------------------------- */

  const LEVELS = ['debug', 'info', 'warning', 'error'];
  const levelOf = (text) => (/\b(error|critical|fatal|exception|traceback)\b/i.test(text) ? 'error' : /\bwarn(ing)?\b/i.test(text) ? 'warning' : /\b(debug|trace)\b/i.test(text) ? 'debug' : 'info');

  /* logView(host, { max, label, wrap, levels }): add(text, level) or add([{ text, level }]).
     Follows the end until someone scrolls up; the button brings the end back. */
  function logView(host, options = {}) {
    const o = Object.assign({ max: 2000, wrap: true, levels: true }, options);
    let lines = [], waiting = [], frame = 0, follow = true, least = 0, query = '', fresh = 0;
    const find = node('input', { class: 'ui-input ui-log__find', type: 'search' });
    const level = node('select', { class: 'ui-select ui-log__level' });
    const copy = node('button', { class: 'ui-btn ui-btn--ghost ui-btn--sm', type: 'button', on: { click: () => UI.copy(me.text()) } });
    const wipe = node('button', { class: 'ui-btn ui-btn--ghost ui-btn--sm', type: 'button', on: { click: () => me.clear() } });
    const end = node('button', { class: 'ui-btn ui-btn--primary ui-btn--sm ui-log__end', type: 'button', hidden: true, on: { click: () => { follow = true; bottom(); } } });
    // role=log speaks what is new; thousands of lines at once would never end, so it is off while it runs fast.
    const view = node('div', { class: 'ui-log__view', role: 'log', tabindex: '0' });
    host.classList.add('ui-log');
    host.toggleAttribute('data-ui-wrap', o.wrap);
    host.replaceChildren(node('div', { class: 'ui-log__bar' }, find, o.levels && level, copy, wipe), view, end);
    const words = () => {
      find.placeholder = t('logFind', host); find.setAttribute('aria-label', t('logFind', host)); level.setAttribute('aria-label', t('logLevel', host));
      const at = level.value || '0';
      level.replaceChildren(...['logAll', 'logInfo', 'logWarnings', 'logErrors'].map((w, i) => node('option', { value: String(i), text: t(w, host) }))); level.value = at;
      copy.textContent = t('copy', host); wipe.textContent = t('clear', host); view.setAttribute('aria-label', o.label || t('logLabel', host)); more();
    };
    const more = () => { end.textContent = fresh ? t('logNew', host, { count: fresh }) : t('logEnd', host); };
    const shows = (l) => LEVELS.indexOf(l.level) >= least && (!query || l.text.toLowerCase().includes(query));
    const bottom = () => { view.scrollTop = view.scrollHeight; fresh = 0; end.hidden = true; more(); };
    function flush() {
      frame = 0;
      const got = waiting; waiting = [];
      if (got.length > o.max) got.splice(0, got.length - o.max);
      view.setAttribute('aria-live', got.length > 5 ? 'off' : 'polite');
      const bits = doc.createDocumentFragment();
      got.forEach((l) => { l.el = node('div', { class: 'ui-log__line', 'data-level': l.level, text: l.text }); l.el.hidden = !shows(l); bits.append(l.el); });
      const before = view.scrollHeight;
      lines = lines.concat(got);
      view.append(bits);
      if (lines.length > o.max) lines.splice(0, lines.length - o.max).forEach((l) => l.el.remove());
      if (follow) bottom();
      else {
        fresh += got.filter(shows).length; end.hidden = false; more();
        // What was dropped at the top must not move what is being read.
        if (lines.length === o.max && view.scrollHeight < before) view.scrollTop -= before - view.scrollHeight;
      }
    }
    const redo = () => { lines.forEach((l) => { l.el.hidden = !shows(l); }); if (follow) bottom(); };
    view.addEventListener('scroll', () => { follow = view.scrollHeight - view.scrollTop - view.clientHeight < 24; if (follow) { fresh = 0; end.hidden = true; } else if (view.scrollHeight > view.clientHeight) { end.hidden = false; more(); } }, { passive: true });
    find.addEventListener('input', () => { query = find.value.trim().toLowerCase(); redo(); });
    level.addEventListener('change', () => { least = +level.value; redo(); });
    const me = {
      add(text, lvl) {
        (Array.isArray(text) ? text : [{ text, level: lvl }]).forEach((l) => String(l.text === undefined ? l : l.text).replace(/\u001b\[[0-9;]*[A-Za-z]/g, '').split(/\r?\n/).forEach((line, i, list) => { if (line || i < list.length - 1 || list.length === 1) waiting.push({ text: line, level: LEVELS.includes(l.level) ? l.level : levelOf(line) }); }));
        if (!frame) frame = global.requestAnimationFrame(flush);
      },
      clear() { lines = []; waiting = []; view.replaceChildren(); follow = true; bottom(); },
      text: () => lines.concat(waiting).filter(shows).map((l) => l.text).join('\n'),
      get following() { return follow; }, flush,
      destroy() { global.cancelAnimationFrame(frame); doc.removeEventListener('ui-strings', words); host.replaceChildren(); host.classList.remove('ui-log'); }
    };
    doc.addEventListener('ui-strings', words);
    words();
    return me;
  }

  /* ---- Jobs --------------------------------------------------------------------- */

  // What each state says; running says how far it is. A state that is not listed here is 'unknown':
  // never say "Done" about a job nobody knows about.
  const JOB_WORDS = { done: 'jobDone', failed: 'jobFailed', cancelled: 'jobCancelled', paused: 'jobPaused', unknown: 'jobUnknown' };
  const FINISHED = ['done', 'failed', 'cancelled'];

  /* jobs(host, { onCancel, onRetry, actions, onAction }): set(id, { label, value: 0..1 or null,
     detail, state }) with state 'running', 'paused', 'done', 'failed', 'cancelled' or 'unknown'.
     actions: [{ id, label, icon, danger }] or (id, job) => that list: the app's own buttons in a row. */
  function jobs(host, options = {}) {
    const all = new Map();
    host.classList.add('ui-jobs');
    function set(id, change) {
      let j = all.get(id);
      if (!j) {
        const key = 'ui-job-' + Math.random().toString(36).slice(2, 8);
        j = { data: { label: String(id), value: null, detail: '', state: 'running' }, shown: 'running', drawn: '' };
        j.label = node('span', { class: 'ui-progress-row__label', id: key }); j.value = node('span', { class: 'ui-progress-row__value' });
        j.bar = node('progress', { class: 'ui-progress', max: 1, 'aria-labelledby': key }); j.detail = node('p', { class: 'ui-progress-row__detail' });
        j.act = node('button', { class: 'ui-btn ui-btn--ghost ui-btn--sm ui-progress-row__cancel', type: 'button', on: { click: () => {
          const s = j.shown;
          if (s === 'running' || (s === 'paused' && options.onCancel)) { if (options.onCancel) options.onCancel(id); } else if (s === 'failed' && options.onRetry) options.onRetry(id); else remove(id);
        } } });
        j.more = node('div', { class: 'ui-progress-row__actions', hidden: true });
        j.el = node('div', { class: 'ui-progress-row' }, node('div', { class: 'ui-progress-row__body' }, node('div', { class: 'ui-progress-row__head' }, j.label, j.value), j.bar, j.detail), j.more, j.act);
        all.set(id, j); host.append(j.el);
      }
      const was = j.shown;
      const d = Object.assign(j.data, change), run = d.state === 'running';
      const state = run || JOB_WORDS[d.state] ? d.state : 'unknown';
      j.shown = state;
      j.label.textContent = d.label;
      const known = typeof d.value === 'number' && Number.isFinite(d.value);
      if (known) j.bar.value = Math.max(0, Math.min(1, d.value)); else j.bar.removeAttribute('value');
      // A paused bar stays where it is; without a value it would run to and fro, so it goes.
      j.bar.hidden = !(run || (state === 'paused' && known));
      j.value.textContent = !run ? t(JOB_WORDS[state], host) : known ? Math.floor(d.value * 100) + '%' : '';
      j.detail.textContent = d.detail || ''; j.detail.hidden = !d.detail;
      j.el.setAttribute('aria-busy', String(run));
      if (run) j.el.removeAttribute('data-state'); else j.el.setAttribute('data-state', d.state);                 // the app's own word stays for its CSS
      const cancels = run || (state === 'paused' && !!options.onCancel);
      const act = cancels ? 'cancel' : state === 'failed' && options.onRetry ? 'viewerRetry' : 'dismiss';
      j.act.textContent = t(act, host); j.act.setAttribute('aria-label', t(act, host) + ': ' + d.label);
      // A paused job is unfinished: it is not put away from under the person.
      j.act.hidden = (run && !options.onCancel) || (state === 'paused' && !options.onCancel);
      draw(id, j);
      if (was !== state && !run) UI.announce(d.label + ': ' + j.value.textContent, host);
    }
    // The app's buttons are made again only when the list changes: progress must not move the focus.
    function draw(id, j) {
      let list = options.actions;
      if (typeof list === 'function') { try { list = list(id, Object.assign({}, j.data)); } catch (e) { global.console.error(e); list = []; } }
      list = (Array.isArray(list) ? list : []).filter((a) => a && a.id && a.label);
      const next = JSON.stringify([j.data.label, list.map((a) => [a.id, a.label, a.icon, !!a.danger])]);
      if (next === j.drawn) return;
      j.drawn = next;
      const had = [...j.more.children].indexOf(doc.activeElement), focused = had >= 0 ? doc.activeElement.getAttribute('data-action') : null;
      j.more.replaceChildren(...list.map((a) => node('button', { class: 'ui-btn ui-btn--ghost ui-btn--sm' + (a.danger ? ' ui-btn--danger' : ''), type: 'button', 'data-action': a.id, 'aria-label': a.label + ': ' + j.data.label,
        on: { click: () => { if (options.onAction) options.onAction(a.id, id, Object.assign({}, j.data)); } } }, a.icon && UI.icon(a.icon), a.label)));
      j.more.hidden = !list.length;
      if (focused !== null) {
        // Resume where Pause was: never on to Cancel while the app has a button there.
        const now = [...j.more.children], again = now.find((b) => b.getAttribute('data-action') === focused) || now[Math.min(had, now.length - 1)] || (j.act.hidden ? null : j.act);
        if (again) again.focus();
      }
    }
    function remove(id) { const j = all.get(id); if (j) { j.el.remove(); all.delete(id); } }
    return { set, remove, get: (id) => { const j = all.get(id); return j ? Object.assign({}, j.data) : null; }, get running() { return [...all.values()].filter((j) => j.shown === 'running').length; }, clear: () => [...all].forEach(([id, j]) => { if (FINISHED.includes(j.shown)) remove(id); }) };
  }

  /* ---- Connection ------------------------------------------------------------------ */

  // How long to wait before try n (from 0): 1, 2, 4 … 30 s, give or take a fifth, so that every
  // open page does not come back in the same instant.
  const pause = (n, luck = Math.random()) => Math.round(Math.min(30000, 1000 * Math.pow(2, n)) * (0.8 + luck * 0.4));

  // retry(fn, { tries, signal, when }): runs fn again after a pause until it works.
  async function retry(fn, options = {}) {
    const tries = options.tries || 5;
    for (let n = 0; ; n++) {
      try { return await fn(n); } catch (e) {
        if (n + 1 >= tries || (options.signal && options.signal.aborted) || (options.when && !options.when(e))) throw e;
        await new Promise((ok, no) => {
          const stop = () => { global.clearTimeout(timer); no(options.signal.reason || e); };
          const timer = global.setTimeout(() => { if (options.signal) options.signal.removeEventListener('abort', stop); ok(); }, options.pause ? options.pause(n) : pause(n));
          if (options.signal) options.signal.addEventListener('abort', stop, { once: true });
        });
      }
    }
  }

  /* connection({ connect, banner, after, onState }): connect() is asked to come back after lost(),
     again and again with longer pauses, at once when the network or the page returns. Tell it with
     up() and lost(). A short gap says nothing; after `after` ms a banner shows. */
  function connection(options = {}) {
    const o = Object.assign({ after: 1500 }, options);
    let state = 'up', n = 0, timer = 0, slow = 0, bar = null, asking = false;
    const text = node('span', { class: 'ui-banner__text' });
    const now = node('button', { class: 'ui-btn ui-btn--sm', type: 'button', on: { click: () => go() } });
    const show = () => {
      if (state === 'up' || o.banner === false) return;
      text.textContent = t(global.navigator.onLine === false ? 'linkOffline' : 'linkLost'); now.textContent = t('linkNow');
      if (!bar) { bar = node('div', { class: 'ui-banner ui-banner--warning ui-link', role: 'status' }, UI.icon('cloud-off'), text, o.connect && now); (o.host || doc.body).prepend(bar); }
    };
    const tell = () => { if (o.onState) o.onState(state); };
    function plan() { global.clearTimeout(timer); if (o.connect) timer = global.setTimeout(go, pause(n++)); }
    async function go() {
      if (state === 'up' || asking || !o.connect) return;
      global.clearTimeout(timer); asking = true; now.setAttribute('aria-busy', 'true');
      let good = false;
      try { good = (await o.connect()) === true; } catch (e) { /* not yet */ }
      asking = false; now.removeAttribute('aria-busy');
      if (state === 'up') return;
      if (good) up(); else plan();
    }
    function up() {
      const was = state;
      state = 'up'; n = 0; global.clearTimeout(timer); global.clearTimeout(slow);
      if (bar) { bar.remove(); bar = null; UI.announce(t('linkBack')); }
      if (was !== 'up') tell();
    }
    function lost() { if (state === 'lost') return; state = 'lost'; tell(); slow = global.setTimeout(show, o.after); plan(); }
    const back = () => { if (state === 'lost') { n = 0; go(); } };
    const seen = () => { if (doc.visibilityState === 'visible') back(); };
    global.addEventListener('online', back); global.addEventListener('offline', lost); doc.addEventListener('visibilitychange', seen);
    return { up, lost, now: go, get state() { return state; }, destroy() { up(); global.removeEventListener('online', back); global.removeEventListener('offline', lost); doc.removeEventListener('visibilitychange', seen); } };
  }

  UI.logView = logView;
  UI.jobs = jobs;
  UI.retry = retry;
  UI.connection = connection;
  UI.connection.sums = { pause, levelOf };
  UI.part('live', /*@version*/'2.4.2', true);
})(window);
