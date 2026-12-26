/* GENERATED part ui-forms.js: ThemeForge 2.4.2, drop-in bundle (ui-theme/).
   https://github.com/LaserLloyd/ThemeForge . Do not edit this copy: update the whole
   folder (python ui-theme/update.py) and keep app styles in the app.
   body sha256: 308b6630171f2f31 */
/* ui-forms.js: a field for a secret, and a form in steps (optional part of ThemeForge; needs
   ui-components.js). Directions: docs/parts/forms.md

     <input class="ui-input" type="password" data-ui-secret name="api_key">
     UIComponents.steps(form, { onFinish: create });      // <fieldset data-step="Account"> … </fieldset>
*/
(function (global) {
  'use strict';
  const UI = global.UIComponents;
  if (!UI || !UI.node) { global.console.error('ui-forms.js needs ui-components.js of the same release before it'); return; }
  if (UI.secret) return;
  const doc = global.document;
  const { node, t } = UI;
  const secrets = new WeakMap(), forms = new WeakMap();

  // secret(input, { copy, hideAfter }): a button to look at it and one to copy it. It hides again
  // by itself, when the page is left, and before the form goes out.
  function secret(input, options = {}) {
    if (secrets.has(input)) return secrets.get(input);
    const copyable = options.copy === undefined ? input.dataset.copy !== undefined : options.copy;
    const after = options.hideAfter || 20;
    let timer = 0;
    const eye = node('button', { class: 'ui-btn ui-btn--ghost ui-btn--icon ui-secret__eye', type: 'button', 'aria-pressed': 'false' });
    const copy = copyable ? node('button', { class: 'ui-btn ui-btn--ghost ui-btn--icon', type: 'button', on: { click: () => UI.copy(input.value) } }, UI.icon('copy')) : null;
    const wrap = node('span', { class: 'ui-secret' });
    input.before(wrap); wrap.append(input, eye); if (copy) wrap.append(copy);
    input.setAttribute('autocapitalize', 'off'); input.setAttribute('spellcheck', 'false');
    if (!input.hasAttribute('autocomplete')) input.setAttribute('autocomplete', 'off');
    function show(on) {
      global.clearTimeout(timer);
      input.type = on ? 'text' : 'password';
      eye.setAttribute('aria-pressed', String(on));
      eye.replaceChildren(UI.icon(on ? 'eye-off' : 'eye'));
      if (on) timer = global.setTimeout(() => show(false), after * 1000);
    }
    const words = () => { eye.setAttribute('aria-label', t('secretShow', wrap)); if (copy) copy.setAttribute('aria-label', t('copy', wrap)); };
    const hide = () => show(false), away = () => { if (doc.visibilityState === 'hidden') hide(); };
    eye.addEventListener('click', () => show(input.type === 'password'));
    if (input.form) input.form.addEventListener('submit', hide, true);
    doc.addEventListener('visibilitychange', away); doc.addEventListener('ui-strings', words);
    words(); show(false);
    const me = { show, hide, destroy() { hide(); doc.removeEventListener('visibilitychange', away); doc.removeEventListener('ui-strings', words); if (input.form) input.form.removeEventListener('submit', hide, true); wrap.replaceWith(input); secrets.delete(input); } };
    secrets.set(input, me);
    return me;
  }

  /* steps(form, { onStep, onFinish, check, finish, jump }): each [data-step="Name"] inside is one step. Next
     checks the fields of the step, Back never loses what was typed, Enter goes on. jump: the list's
     steps are buttons; 'all' opens those not seen yet too. */
  function steps(form, options = {}) {
    if (forms.has(form)) return forms.get(form);
    const all = [...form.querySelectorAll('[data-step]')];
    let at = 0, busy = false;
    const seen = new WeakSet();          // shown once: a jump may go there
    const list = node('ol', { class: 'ui-steps__list' });
    const back = node('button', { class: 'ui-btn', type: 'button', on: { click: () => go(at - 1) } });
    const next = node('button', { class: 'ui-btn ui-btn--primary', type: 'submit' });
    form.classList.add('ui-steps');
    form.noValidate = true;
    form.prepend(list);
    const foot = node('div', { class: 'ui-steps__foot' }, back, next);
    form.append(foot);
    const usable = () => all.filter((s) => !options.skip || !options.skip(s.dataset.key || s.dataset.step));
    function draw(focus) {
      const now = usable();
      at = Math.max(0, Math.min(at, now.length - 1));
      all.forEach((s) => { s.hidden = s !== now[at]; });
      if (now[at]) seen.add(now[at]);
      list.replaceChildren(...now.map((s, i) => {
        const bits = [node('span', { class: 'ui-steps__mark', 'aria-hidden': 'true' }, i < at ? UI.icon('check') : String(i + 1)), node('span', { class: 'ui-steps__name', text: s.dataset.step }), i < at && node('span', { class: 'ui-visually-hidden', text: t('jobDone', form) })];
        return node('li', { class: 'ui-steps__item', 'aria-current': i === at && !options.jump ? 'step' : null, 'data-state': i < at ? 'done' : i === at ? 'now' : 'next' },
          // The name is given to the button too: a narrow screen hides it.
          options.jump ? node('button', { class: 'ui-steps__jump', type: 'button', disabled: i > at && options.jump !== 'all' && !seen.has(s), 'aria-current': i === at ? 'step' : null, 'aria-label': s.dataset.step + (i < at ? ', ' + t('jobDone', form) : ''), on: { click: () => jump(s) } }, bits.filter(Boolean)) : bits);
      }));
      back.textContent = t('back', form); back.hidden = at === 0;
      next.textContent = at === now.length - 1 ? options.finish || t('stepsFinish', form) : t('stepsNext', form);
      if (!focus) return;
      const first = now[at].querySelector('input:not([type=hidden]), select, textarea, button') || now[at];
      if (first === now[at]) now[at].tabIndex = -1;
      first.focus();
      UI.announce(t('stepsAt', form, { n: at + 1, total: now.length, name: now[at].dataset.step }), form);
    }
    function sound(step) {
      const bad = [...step.querySelectorAll('input, select, textarea')].find((f) => f.willValidate && !f.checkValidity());
      if (bad) { if (UI.validate) UI.validate(form); if (bad.reportValidity && !bad.getAttribute('aria-invalid')) bad.reportValidity(); bad.focus(); return false; }
      return true;
    }
    async function go(n) {
      if (busy || n < 0) return;
      const now = usable();
      if (n > at) {
        if (!sound(now[at])) return;
        busy = true; next.setAttribute('aria-busy', 'true');
        let ok = true;
        try { if (options.check) ok = (await options.check(now[at].dataset.key || now[at].dataset.step, form)) !== false; if (ok && n >= usable().length) { if (options.onFinish) await options.onFinish(new FormData(form), form); return; } }
        catch (e) { global.console.error('UIComponents.steps', e); UI.toast(e.message || String(e), { kind: 'danger' }); ok = false; }
        finally { busy = false; next.removeAttribute('aria-busy'); }
        if (!ok) return;
      }
      at = n; draw(true);
      if (options.onStep) options.onStep(at);
    }
    // Back is free. Forward passes every step between, in order, each shown while it is checked,
    // and stays at the first that does not pass.
    async function jump(step) {
      let n = usable().indexOf(step);
      if (busy || n < 0 || n === at) return;
      if (n < at) return go(n);
      busy = true; next.setAttribute('aria-busy', 'true');
      const from = at; let stopped = null;
      try {
        for (let now = usable(); at < now.indexOf(step); now = usable()) {
          const s = now[at];
          if (![...s.querySelectorAll('input, select, textarea')].every((f) => !f.willValidate || f.checkValidity()) ||
              (options.check && (await options.check(s.dataset.key || s.dataset.step, form)) === false)) { stopped = s; break; }
          at++; draw(false);
        }
      } catch (e) { global.console.error('UIComponents.steps', e); UI.toast(e.message || String(e), { kind: 'danger' }); }
      finally { busy = false; next.removeAttribute('aria-busy'); }
      draw(true);
      if (stopped) sound(stopped);
      if (at !== from && options.onStep) options.onStep(at);
    }
    const send = (e) => { e.preventDefault(); e.stopImmediatePropagation(); go(at + 1); }, speak = () => { if (form.isConnected) draw(false); };
    form.addEventListener('submit', send, true);
    doc.addEventListener('ui-strings', speak);
    const me = { go, next: () => go(at + 1), back: () => go(at - 1), get step() { return at; }, get total() { return usable().length; }, update: () => draw(false),
      destroy() { form.removeEventListener('submit', send, true); doc.removeEventListener('ui-strings', speak); list.remove(); foot.remove(); all.forEach((s) => { s.hidden = false; }); form.classList.remove('ui-steps'); forms.delete(form); } };
    forms.set(form, me);
    draw(false);
    return me;
  }

  UI.secret = secret;
  UI.steps = steps;
  UI.wire('input[data-ui-secret]', (el) => secret(el));
  UI.part('forms', /*@version*/'2.4.2', true);
})(window);
