/* GENERATED part ui-lock.js: ThemeForge 2.6.2, drop-in bundle (ui-theme/).
   https://github.com/LaserLloyd/ThemeForge . Do not edit this copy: update the whole
   folder (python ui-theme/update.py) and keep app styles in the app.
   body sha256: f1eb0298d84efd0c */
/* ui-lock.js: the PIN or password page that covers the app, and locking after a while
   (optional part of ThemeForge; needs ui-components.js). Directions: docs/parts/lock.md

     UIComponents.lock({ kind: 'pin', length: 6, title: 'Notes', verify: UIComponents.lock.server('/api/unlock') });
     UIComponents.autoLock({ minutes: 10, onLock: () => location.reload() });

   This page only asks. The app's server has to keep the data back until the PIN is right: whoever
   opens the browser's tools can take any cover off a page. docs/parts/lock.md says what it does. */
(function (global) {
  'use strict';
  const UI = global.UIComponents;
  if (!UI || !UI.node) { global.console.error('ui-lock.js needs ui-components.js of the same release before it'); return; }
  if (UI.lock) return;
  const doc = global.document;
  const { node, t } = UI;
  let up = null;                     // the lock that covers the page now

  /* lock({ kind, length, title, hint, icon, user, userField, userOptional, people, save, openLabel, remember, verify, onUnlock, cancel, onCancel, mount })
     verify(secret, { remember, user }) → { ok, retryAfter, message } or a promise of it; throw when the
     server cannot be reached. Returns { node, unlock(), closed: promise }. */
  function lock(options) {
    if (up && !options.mount) return up;
    const o = Object.assign({ kind: 'pin', length: 0, icon: 'lock', save: true }, options);
    if (typeof o.verify !== 'function') throw new Error('UIComponents.lock: verify is needed; UIComponents.lock.server(url) makes one');
    const pin = o.kind === 'pin', cover = !o.mount;
    let asked = null, pressed = false, busy = false, open = true, wait = 0, timer = 0, done = null;
    const closed = new Promise((ok) => { done = ok; });
    const id = 'ui-lock-' + Math.random().toString(36).slice(2, 8);

    // The visible name field, where the app asks who it is; `user` is what it starts with.
    const who = o.userField ? node('input', { class: 'ui-input ui-lock__user', id: id + '-u', type: 'text', name: 'username', autocomplete: 'username', value: o.user || '', dir: 'auto', 'aria-describedby': id + '-m', autocapitalize: 'off', spellcheck: 'false', enterkeyhint: 'next' }) : null;
    const whoWords = who && (typeof o.userField === 'string' ? o.userField : t('lockUser'));
    // With userOptional an empty name is an answer too: it is sent as '', and verify decides.
    const named = () => !who || !!o.userOptional || !!who.value.trim();
    const given = () => !who || !!who.value.trim();
    // Or faces to choose from. A person can have a PIN of another length, or none (`free`).
    const people = !who && o.people && o.people.length ? o.people : null;
    let person = people && (people.find((p) => p.id === o.user) || people[0]);
    const lengthOf = () => (person && person.length !== undefined ? person.length : o.length) || 0;
    if (person) o.length = lengthOf();
    // Where the name may stay empty the focus starts on the secret: digits typed at once must not show in the name.
    const first = () => (person && person.free ? go : named() ? field : who);
    // save: false asks password managers to leave the secret alone. Browsers offer to save any
    // password field whatever it says, so where CSS can mask a text field, it is one. The mask is set
    // here, on the field itself: it must hold even without the part's stylesheet.
    const masked = !o.save && !!(global.CSS && global.CSS.supports('-webkit-text-security', 'disc'));
    const field = node('input', Object.assign({
      class: 'ui-input ui-lock__field', id: id + '-f', type: masked ? 'text' : 'password', name: !o.save ? 'code' : pin ? 'pin' : 'password',
      autocomplete: o.save ? 'current-password' : 'off', inputmode: pin ? (global.matchMedia && global.matchMedia('(pointer: coarse)').matches ? 'none' : 'numeric') : null,
      maxlength: pin ? String(o.length || 32) : null, 'aria-describedby': id + '-m', autocapitalize: 'off', spellcheck: 'false', enterkeyhint: 'go'
    }, o.save ? null : { autocorrect: 'off', 'data-1p-ignore': '', 'data-lpignore': 'true', 'data-bwignore': '', 'data-protonpass-ignore': '', 'data-form-type': 'other' }));
    // A password field cannot be copied from; a masked text field could, in some browsers in plain digits.
    if (masked) { field.style.setProperty('-webkit-text-security', 'disc'); ['copy', 'cut', 'dragstart'].forEach((type) => field.addEventListener(type, (e) => e.preventDefault())); }
    const row = () => (pin && o.length ? node('div', { class: 'ui-lock__dots', 'aria-hidden': 'true' }, Array.from({ length: o.length }, () => node('i'))) : null);
    let dots = row();
    const resize = (n) => {
      o.length = n; field.maxLength = n || 32;
      if (dots) dots.remove();
      dots = row(); if (dots) field.after(dots);
    };
    const note = node('p', { class: 'ui-lock__note', id: id + '-m', role: 'alert' });
    const go = node('button', { class: 'ui-btn ui-btn--primary ui-lock__go', type: 'submit' }, o.openLabel || t('lockOpen'));
    const label = node('label', { class: 'ui-lock__label', for: id + '-f', text: o.hint || t(pin ? 'lockPin' : 'lockPassword') });
    const stay = o.remember ? node('input', { type: 'checkbox', class: 'ui-checkbox', name: 'remember' }) : null;
    const press = (k) => {
      if (busy || wait) return;
      if (k === 'del') field.value = field.value.slice(0, -1);
      else if (field.value.length < (o.length || 32)) field.value += k;
      changed();
    };
    const keys = pin ? node('div', { class: 'ui-lock__keys', role: 'group', 'aria-label': t('lockKeys'), dir: 'ltr' },
      ['1', '2', '3', '4', '5', '6', '7', '8', '9', '', '0', 'del'].map((k) => (k === '' ? node('span') : node('button', { class: 'ui-lock__key', type: 'button', 'aria-label': k === 'del' ? t('lockDelete') : null, on: { click: () => press(k) } }, k === 'del' ? UI.icon('arrow-left') : k)))) : null;
    const name = () => (person ? person.name : o.user || o.title || 'app');
    const account = !who && o.save && node('input', { type: 'text', name: 'username', autocomplete: 'username', value: name(), class: 'ui-visually-hidden', tabindex: -1, 'aria-hidden': 'true', readonly: true });
    const faces = people && node('div', { class: 'ui-lock__people', role: 'radiogroup', 'aria-labelledby': id + '-t' }, people.map((p) => node('label', { class: 'ui-lock__person' },
      node('input', { type: 'radio', class: 'ui-visually-hidden', name: id + '-p', value: p.id, checked: p === person, on: { change: () => choose(p), click: (e) => { if (e.detail) first().focus(); } } }),
      p.picture ? node('img', { class: 'ui-avatar ui-avatar--lg', src: p.picture, alt: '' }) : node('span', { class: 'ui-avatar ui-avatar--lg', 'aria-hidden': 'true' }, p.icon ? UI.icon(p.icon) : [...p.name][0]),
      node('span', { class: 'ui-lock__name', dir: 'auto', text: p.name }))));
    const quit = o.cancel ? node('button', { class: 'ui-btn ui-btn--ghost ui-lock__quit', type: 'button', on: { click: () => leave() } }, typeof o.cancel === 'string' ? o.cancel : t('cancel')) : null;
    const form = node('form', { class: 'ui-lock__form', novalidate: true, on: { submit: (e) => { e.preventDefault(); send(); } } },
      o.icon && !people && node('span', { class: 'ui-lock__icon' }, UI.icon(o.icon)),
      node('h1', { class: 'ui-lock__title', id: id + '-t', text: o.title || t('lockTitle') }),
      // For password managers, which want to know whose secret it is.
      account, faces,
      who && node('label', { class: 'ui-lock__label', for: id + '-u', text: whoWords }), who,
      label, node('div', { class: 'ui-lock__entry' }, field, dots), note, keys,
      stay && node('label', { class: 'ui-lock__stay' }, stay, node('span', { text: typeof o.remember === 'string' ? o.remember : t('lockRemember') })), go, quit);
    const root = cover
      ? node('dialog', { class: 'ui-lock', 'aria-labelledby': id + '-t', closedby: o.cancel ? 'closerequest' : 'none' }, form)
      : node('div', { class: 'ui-lock ui-lock--page', role: 'main', 'aria-labelledby': id + '-t' }, form);

    function choose(p) {
      person = p; field.value = ''; if (!wait) say('');
      if (account) account.value = p.name;
      resize(lengthOf()); free();
    }
    function free() { form.toggleAttribute('data-ui-free', !!(person && person.free)); }
    function changed() {
      if (pin) { const clean = field.value.replace(/[０-９]/g, (c) => String.fromCharCode(c.charCodeAt(0) - 0xfee0)).replace(/\D/g, ''); if (clean !== field.value) field.value = clean; }
      if (dots) [...dots.children].forEach((d, i) => d.toggleAttribute('data-ui-on', i < field.value.length));
      if (field.value && !wait) say('');
      complete();
    }
    // A PIN of a known length sends itself, once it is known whose it is; without a name it waits for the button.
    const complete = () => { if (pin && o.length && field.value.length === o.length && given()) send(); };
    const say = (words, at = field) => { note.textContent = words; [field, who].forEach((i) => { if (i) i.setAttribute('aria-invalid', words && i === at ? 'true' : 'false'); }); };
    const setBusy = (now) => { busy = now; go.setAttribute('aria-busy', String(now)); form.toggleAttribute('data-ui-busy', now); };
    function hold(seconds) {
      wait = Math.ceil(seconds);
      const until = Date.now() + wait * 1000;
      const tick = () => {
        wait = Math.max(0, Math.ceil((until - Date.now()) / 1000));
        go.disabled = field.disabled = wait > 0;
        // Spoken once, not each second; what is read on the screen counts down.
        note.setAttribute('aria-live', 'off');
        say(wait ? t('lockWait', null, { time: Math.floor(wait / 60) + ':' + String(wait % 60).padStart(2, '0') }) : '');
        if (wait) timer = global.setTimeout(tick, 1000); else { note.removeAttribute('aria-live'); if (open && (!who || doc.activeElement !== who)) field.focus(); }
      };
      UI.announce(t('lockWait', null, { time: wait + ' s' }), form);
      tick();
    }
    async function send() {
      if (busy || wait || !open) return;
      const secret = field.value;
      // Enter in the name field with nothing to send yet goes on to the secret.
      if (who && doc.activeElement === who && named() && !secret) { field.focus(); return; }
      if (!named()) { say(whoWords, who); who.focus(); return; }
      if (!secret && !(person && person.free)) { say(t(pin ? 'lockPin' : 'lockPassword')); field.focus(); return; }
      setBusy(true); asked = who ? who.value.trim() : '';
      let got;
      try { got = await o.verify(secret, Object.assign({ remember: !!(stay && stay.checked) }, who && { user: who.value.trim() }, person && { user: person.id })); }
      catch (e) { global.console.error('UIComponents.lock: verify failed', e); got = { ok: false, message: t('lockOffline'), keep: true }; }
      setBusy(false);
      if (!open) return;
      if (got === true || (got && got.ok)) { field.value = ''; finish(got); return; }
      const told = got || {};
      if (!told.keep) field.value = '';
      if (pin && told.length !== undefined && told.length !== o.length) {             // the PIN is another one by now
        resize(told.length); if (person) person = Object.assign({}, person, { length: told.length });
      }
      if (dots) [...dots.children].forEach((d, i) => d.toggleAttribute('data-ui-on', i < field.value.length));
      if (told.retryAfter > 0) { hold(told.retryAfter); return; }
      say(told.message || t(pin ? 'lockWrongPin' : 'lockWrong'));
      if (UI.reducedMotion ? !UI.reducedMotion() : true) { form.removeAttribute('data-ui-shake'); void form.offsetWidth; form.setAttribute('data-ui-shake', ''); }
      field.focus();
    }
    function leave() { if (busy) return; field.value = ''; finish({ ok: false, cancelled: true }); }
    function finish(result) {
      if (!open) return;
      open = false;
      global.clearTimeout(timer);
      if (cover) {
        up = null;
        doc.documentElement.removeAttribute('data-ui-locked');
        root.removeEventListener('close', again);
        if (root.open) root.close();
        root.remove();
      }
      if (result && result.cancelled) { if (o.onCancel) o.onCancel(); } else if (o.onUnlock) o.onUnlock(result);
      done(result);
    }
    // Nothing but the right secret (or `cancel`, where the app offers it) closes it: not Escape, not the phone's Back, not other code.
    const again = () => { if (open && root.isConnected) { root.showModal(); first().focus(); } };
    const me = { node: root, closed, unlock: () => finish({ ok: true }), get locked() { return open; } };
    field.addEventListener('input', changed);
    // Leaving the name (not the window) and not each letter: the first one is not the name. Enter and the button send by themselves, and only once.
    if (who) {
      who.addEventListener('input', () => { if (!wait) say(''); });
      // Not on the way to the button, to "remember" or to the keys either: what is chosen or put right there belongs to what is sent.
      // A finger moves the focus only after it is lifted, so the press counts until its click.
      const own = (n) => !!n && [go, keys, stay && stay.parentElement].some((x) => x && x.contains(n));
      form.addEventListener('pointerdown', (e) => { pressed = own(e.target); });
      form.addEventListener('click', () => { pressed = false; });
      who.addEventListener('focus', () => { pressed = false; });
      who.addEventListener('focusout', (e) => { if (!pressed && !own(e.relatedTarget) && doc.activeElement !== who && who.value.trim() !== asked) complete(); });
    }
    if (pin) form.addEventListener('keydown', (e) => { if (e.target !== field && e.target !== who && /^\d$/.test(e.key) && !e.ctrlKey && !e.metaKey && !e.altKey) { e.preventDefault(); press(e.key); field.focus(); } });
    free(); first().setAttribute('autofocus', '');
    if (cover) {
      up = me;
      // What lies over the page goes first, so nothing of it shows through or takes the focus.
      if (UI.layers) UI.layers.closeAll();
      if (UI.windows && UI.windows.closeAll) UI.windows.closeAll();
      doc.documentElement.setAttribute('data-ui-locked', '');
      root.addEventListener('cancel', (e) => { e.preventDefault(); if (o.cancel) leave(); });
      root.addEventListener('close', again);
      doc.body.append(root);
      root.showModal();
      first().focus();
    } else o.mount.replaceChildren(root);
    return me;
  }

  // The usual answers of a server, in the shape verify gives back: 200 opens, 401 and 403 are a wrong
  // secret, 429 with Retry-After (seconds) means wait.
  lock.server = function server(url, options = {}) {
    return async (secret, extra) => {
      const answer = await global.fetch(url, {
        method: 'POST', credentials: 'same-origin', headers: Object.assign({ 'Content-Type': 'application/json' }, options.headers),
        body: JSON.stringify({ [options.field || 'pin']: secret, [options.userField || 'user']: extra.user, remember: extra.remember })
      });
      let body = {};
      try { body = await answer.json(); } catch (e) { /* no words from the server */ }
      if (answer.ok && body.ok !== false) return Object.assign({ ok: true }, body);
      const after = +answer.headers.get('Retry-After') || +body.retry_after || 0;
      if (answer.status === 429) return { ok: false, retryAfter: after || 5 };
      if (answer.status === 401 || answer.status === 403 || answer.ok) return { ok: false, retryAfter: after, message: typeof body.message === 'string' ? body.message : '', length: Number.isInteger(body.length) ? body.length : undefined };
      throw new Error('the server answered ' + answer.status);
    };
  };

  /* ---- Locking after a while --------------------------------------------------
     autoLock({ minutes, onLock, busy }): onLock runs when nobody did anything in any tab of the app
     for that long, and also right away when a computer wakes after it. It runs once; start() counts
     again, after the person is back. Returns { start, stop, now, touch }. */
  function autoLock(options) {
    const KEY = 'ui-active' + (options.name ? ':' + options.name : '');
    const limit = Math.max(0.05, options.minutes) * 60000;
    let last = Date.now(), wrote = 0, over = false, timer = 0;
    const read = () => { try { return +global.localStorage.getItem(KEY) || 0; } catch (e) { return 0; } };
    const touch = () => {
      if (over) return;
      // Coming back after the time ran out is not activity: look first.
      if (Date.now() - Math.max(last, read()) >= limit) { look(); return; }
      last = Date.now();
      if (last - wrote > 5000) { wrote = last; try { global.localStorage.setItem(KEY, String(last)); } catch (e) { /* this tab only */ } }
    };
    function look() {
      global.clearTimeout(timer);
      if (over) return;
      const idle = Date.now() - Math.max(last, read());
      if (idle >= limit) {
        if (options.busy && options.busy()) { last = Date.now(); timer = global.setTimeout(look, 30000); return; }
        over = true; stop(); options.onLock(); return;
      }
      timer = global.setTimeout(look, Math.min(limit - idle + 50, 30000));
    }
    const seen = () => { if (doc.visibilityState === 'visible') look(); };
    const acts = ['pointerdown', 'keydown', 'wheel', 'touchstart', 'pointermove'];
    const stop = () => { global.clearTimeout(timer); acts.forEach((a) => global.removeEventListener(a, touch, true)); doc.removeEventListener('visibilitychange', seen); };
    const start = () => {
      stop();
      over = false; last = wrote = Date.now();
      acts.forEach((a) => global.addEventListener(a, touch, { capture: true, passive: true }));
      doc.addEventListener('visibilitychange', seen);
      try { global.localStorage.setItem(KEY, String(last)); } catch (e) { /* this tab only */ }
      look();
    };
    start();
    return { start, stop, touch, now: () => { if (!over) { over = true; stop(); options.onLock(); } } };
  }

  UI.lock = lock;
  UI.autoLock = autoLock;
  UI.part('lock', /*@version*/'2.6.2', true);
})(window);
