/* What the panel asks of ThemeForge's parts. NiceGUI draws the page from Python, so each part gets
   an empty element from tabs/kit.py and is filled here. Loaded after the theme's scripts. */
(function (global) {
  'use strict';
  var UI = global.UIComponents, doc = global.document;
  if (!UI || global.sfKit) return;

  // Elements arrive over the websocket at any time.
  function wire(root) {
    if (!root.querySelectorAll) return;
    var each = function (selector, fn) {
      if (root.matches(selector)) fn(root);
      root.querySelectorAll(selector).forEach(fn);
    };
    each('[data-sf-mark]:empty', function (el) { el.append(UI.waitMark(el.dataset.sfMark)); });
    each('.sf-steps:not(:has(> .ui-steps__list))', steps);
    each('input[data-ui-secret]', function (el) { UI.secret(el); });
    each('.sfc-window, .sfc-think-body', function (el) {
      if (!el.sfEnd) el.sfEnd = UI.followEnd(el, { jump: el.classList.contains('sfc-window') });
    });
  }
  // The set-up page. Each step has a button for what it does; Enter in a field must not walk past it.
  function steps(form) {
    var made = UI.steps(form, { onFinish: function () { global.location.assign('/'); } });
    form.addEventListener('keydown', function (e) { if (e.key === 'Enter' && e.target.matches('input')) e.preventDefault(); });
    form.querySelector('.ui-steps__list').addEventListener('click', function (e) {
      var item = e.target.closest('li');
      if (item) made.go(Array.prototype.indexOf.call(item.parentElement.children, item));
    });
  }

  function start() {
    new MutationObserver(function (changes) {
      changes.forEach(function (c) { c.addedNodes.forEach(function (n) { if (n.nodeType === 1) wire(n); }); });
    }).observe(doc.body, { childList: true, subtree: true });
    wire(doc.body);
  }
  if (doc.body) start(); else doc.addEventListener('DOMContentLoaded', start);

  var at = function (id) { return doc.getElementById(id); };
  var ICONS = { pause: 'pause', resume: 'play', cancel: 'x' };

  global.sfKit = {
    log: function (id, lines, fresh) {
      var host = at(id);
      if (!host) return;
      var log = host.sfLog || (host.sfLog = UI.logView(host, { max: 2000, levels: false }));
      if (fresh) log.clear();
      if (lines.length) log.add(lines);
    },

    /* rows: [{ id, label, value, detail, state, actions: [[name, words]] }]. The buttons are the
       panel's own: the kit has one per row, a download has two. */
    jobs: function (id, rows) {
      var host = at(id);
      if (!host) return;
      var jobs = host.sfJobs || (host.sfJobs = { view: UI.jobs(host), rows: new Map() });
      var listed = new Set(rows.map(function (r) { return r.id; }));
      jobs.rows.forEach(function (row, key) { if (!listed.has(key)) { jobs.view.remove(key); jobs.rows.delete(key); } });
      rows.forEach(function (r) {
        jobs.view.set(r.id, { label: r.label, value: r.value, detail: r.detail, state: r.state });
        var row = jobs.rows.get(r.id);
        if (!row) {
          row = { acts: UI.node('span', { class: 'sf-job__acts' }), told: '' };
          host.lastElementChild.append(row.acts);
          jobs.rows.set(r.id, row);
        }
        var told = JSON.stringify(r.actions);
        if (told === row.told) return;
        row.told = told;
        row.acts.replaceChildren.apply(row.acts, r.actions.map(function (a) {
          return UI.node('button', {
            class: 'ui-btn ui-btn--ghost ui-btn--icon ui-btn--sm', type: 'button', title: a[1], 'aria-label': a[1] + ': ' + r.label,
            on: { click: function () { host.dispatchEvent(new CustomEvent('sfjob', { detail: { action: a[0], id: r.id } })); } }
          }, UI.icon(ICONS[a[0]]));
        }));
      });
    },

    // options: what to show; null: it is over.
    wait: function (id, options) {
      var host = at(id);
      if (!host) return;
      if (!options) { if (host.sfWait) host.sfWait.destroy(); host.sfWait = null; } else if (host.sfWait) host.sfWait.set(options);
      else host.sfWait = UI.wait(host, options);
    }
  };
})(window);
