"""CSS and browser-side helpers for the Chat tab's conversation window.

Kept out of ``tabs/chat.py`` so the tab reads as the flow it is. Colours come
only from the theme bundle's tokens (``--surface-*``, ``--text-*``,
``--accent``), so every theme -- light, dark, OLED black -- paints
the conversation without a rule here knowing which one is active.

The text of a message, its code blocks and the thinking are ThemeForge's (``static/sf-kit.js``).
The script is page-global and idempotent (``window.sfChat``): copying with a word about it,
"Copy formatted" (``text/html`` + ``text/plain``, also over the plain HTTP this panel is routinely
opened with), the tab's height, and pictures picked with the paperclip.
"""

from __future__ import annotations

CHAT_CSS = """
/* The tab fills the viewport below the tab strip (the script sets --sfc-h),
   and the conversation window takes whatever that leaves. min-height, not
   height: an open Details or Request settings grows the page instead of
   crushing the window below its floor. */
.sfc-root { min-height: var(--sfc-h, calc(100dvh - 9rem)); flex-wrap: nowrap; }
.sfc-root > .sfc-none { flex: none; }
.sfc-wrap { position: relative; width: 100%; flex: 1 1 auto; min-height: 16rem; }
.sfc-window {
  position: absolute;
  inset: 0;
  overflow-y: auto;
  overscroll-behavior: contain;
  display: flex;
  flex-direction: column;
  gap: .75rem;
  padding: .75rem;
  border-radius: var(--radius-container);
  background: var(--surface-2);
  border: 1px solid var(--border);
}
.sfc-msg {
  width: 100%;
  padding: .45rem .75rem .6rem;
  border-radius: var(--radius-md);
  flex: 0 0 auto;
}
.sfc-user {
  background: var(--surface-3);
  border: 1px solid var(--border-subtle);
}
.sfc-assistant {
  border-left: 3px solid var(--accent);
  border-radius: 0 var(--radius-md) var(--radius-md) 0;
}
.sfc-assistant.sfc-failed { border-left-color: var(--danger); }

.sfc-head {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: .15rem .5rem;
  min-height: 1.9rem;
  font-size: var(--fs-xs);
  color: var(--text-tertiary);
}
.sfc-who {
  font-weight: var(--fw-semibold);
  color: var(--text-secondary);
  overflow-wrap: anywhere;
}
.sfc-assistant .sfc-who { font-family: var(--font-mono); }
.sfc-actions {
  margin-left: auto;
  display: flex;
  gap: 1px;
  opacity: 0;
  transition: opacity var(--dur-fast) var(--ease-standard);
}
.sfc-msg:hover .sfc-actions,
.sfc-msg:focus-within .sfc-actions { opacity: 1; }
@media (hover: none) { .sfc-actions { opacity: 1; } }

.sfc-error { color: var(--danger-text); white-space: pre-wrap; font-size: var(--fs-sm); }

.sfc-ctx { font: var(--fs-xs)/1.3 var(--font-mono); white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; min-width: 0; }
.sfc-ctx-unknown, .sfc-ctx-ok { color: var(--text-tertiary); }
.sfc-ctx-warn { color: var(--warning-text); }
.sfc-ctx-full { color: var(--danger-text); font-weight: var(--fw-semibold); }

.sfc-settings .q-expansion-item__content { padding-top: .25rem; }
.sfc-sampler-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(9.5rem, 1fr));
  gap: .5rem;
  align-items: start;
}
.sfc-composer textarea { max-height: 16rem; max-height: 12lh; }  /* Quasar autogrow honours it */
.sfc-editor textarea { max-height: 24rem; }
@media (max-width: 760px) {
  /* The icon and its name stay. Clipped, not display: none: Quasar's own .block wins that. */
  .sfc-tools .q-btn .block {
    position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%);
  }
  .sfc-tools .q-btn .on-left { margin: 0; }
  .sfc-tools { gap: .15rem; }
  .sfc-compose { flex-wrap: nowrap; }
}
"""

CHAT_JS = r"""
(function () {
  if (window.sfChat) return;

  function toast(ok) {
    try {
      Quasar.Notify.create({
        message: ok ? 'Copied' : 'Copy failed (the browser blocked the clipboard)',
        type: ok ? 'positive' : 'negative', timeout: ok ? 1200 : 3000, position: 'bottom',
      });
    } catch (_) { /* no Quasar: nothing to say it with */ }
  }

  async function copyText(text) {
    toast(await UIComponents.copy(text));
  }

  // execCommand('copy') works without a secure context; a one-shot copy
  // listener decides what lands on the clipboard, HTML included.
  function copyViaEvent(html, plain) {
    let set = false;
    const onCopy = (event) => {
      event.clipboardData.setData('text/html', html);
      event.clipboardData.setData('text/plain', plain);
      event.preventDefault();
      set = true;
    };
    document.addEventListener('copy', onCopy, true);
    const ok = document.execCommand('copy');
    document.removeEventListener('copy', onCopy, true);
    return ok && set;
  }

  // The answer as it is shown, for a word processor or a mail: no thinking, no buttons.
  async function copyHtml(id) {
    const said = document.getElementById(id).sfText, plain = said.plain(), html = said.rich();
    let ok = false;
    if (window.isSecureContext && navigator.clipboard && window.ClipboardItem) {
      try {
        await navigator.clipboard.write([new ClipboardItem({
          'text/html': new Blob([html], { type: 'text/html' }),
          'text/plain': new Blob([plain], { type: 'text/plain' }),
        })]);
        ok = true;
      } catch (_) { ok = false; }
    }
    toast(ok || copyViaEvent(html, plain));
  }

  // ThemeForge follows the end (sf-kit.js); after sending, the reader goes there too.
  function bottom() {
    document.querySelectorAll('.sfc-window').forEach((win) => win.sfEnd && win.sfEnd.toEnd());
  }

  // Size the tab's column to the viewport below where it starts, so the model
  // line, the conversation window and the composer fit without a page scroll
  // and the window (flex: 1) takes the rest. Re-run when the tab is shown and
  // on resize (the fixed header wraps on a phone, moving where the tab starts).
  function fit() {
    document.querySelectorAll('.sfc-root').forEach((root) => {
      if (!root.offsetParent) return;  // tab not shown
      let pad = parseFloat(getComputedStyle(root).marginBottom) || 0;
      for (let el = root.parentElement; el && el !== document.body; el = el.parentElement) {
        const cs = getComputedStyle(el);
        pad += (parseFloat(cs.paddingBottom) || 0) + (parseFloat(cs.borderBottomWidth) || 0);
      }
      const top = root.getBoundingClientRect().top + window.scrollY;
      const height = Math.floor(window.innerHeight - top - pad);
      root.style.setProperty('--sfc-h', Math.max(0, height) + 'px');
    });
  }

  const observer = new MutationObserver((mutations) => {
    const shown = mutations.some((m) => Array.from(m.addedNodes).some((added) =>
      added.nodeType === 1 && (added.matches('.sfc-root') || added.querySelector('.sfc-root'))));
    if (shown) { fit(); setTimeout(fit, 350); }  // tab panels animate in
  });

  // Files picked with the paperclip travel exactly like a pasted image.
  document.addEventListener('change', (event) => {
    const input = event.target;
    if (!input || !input.classList || !input.classList.contains('sfc-file')) return;
    for (const file of Array.from(input.files || [])) {
      if (!(file.type || '').startsWith('image/')) continue;
      const reader = new FileReader();
      reader.onload = () => emitEvent('sf_paste_image', { data: reader.result, name: file.name });
      reader.readAsDataURL(file);
    }
    input.value = '';
  });

  function start() {
    observer.observe(document.body, { childList: true, subtree: true });
    fit();
    setTimeout(fit, 300);  // after web fonts settle the header's height
  }
  if (document.body) start(); else document.addEventListener('DOMContentLoaded', start);
  window.addEventListener('resize', fit);
  window.addEventListener('load', fit);

  // A picture that is pasted anywhere on the page goes to the message being written.
  document.addEventListener('paste', (event) => {
    for (const item of (event.clipboardData || {}).items || []) {
      const picture = item.kind === 'file' && (item.type || '').startsWith('image/');
      const file = picture && item.getAsFile();
      if (!file) continue;
      const reader = new FileReader();
      reader.onload = () => emitEvent('sf_paste_image',
        { data: reader.result, name: file.name || 'pasted-image' });
      reader.readAsDataURL(file);
    }
  });

  window.sfChat = { copyText, copyHtml, bottom, fit };
})();
"""
