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
    each('.sfc-window', function (el) { if (!el.sfEnd) el.sfEnd = UI.followEnd(el, { jump: true }); });
  }
  // The set-up page. Each step has a button for what it does; Enter in a field must not walk past it.
  function steps(form) {
    UI.steps(form, { jump: 'all', onFinish: function () { global.location.assign('/'); } });
    form.addEventListener('keydown', function (e) { if (e.key === 'Enter' && e.target.matches('input')) e.preventDefault(); });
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

    // rows: [{ id, label, value, detail, state, actions: [[name, words]] }]
    jobs: function (id, rows) {
      var host = at(id);
      if (!host) return;
      var jobs = host.sfJobs;
      if (!jobs) {
        jobs = host.sfJobs = { acts: new Map() };
        jobs.view = UI.jobs(host, {
          actions: function (key) { return jobs.acts.get(key) || []; },
          onAction: function (action, key) { host.dispatchEvent(new CustomEvent('sfjob', { detail: { action: action, id: key } })); }
        });
      }
      var listed = new Set(rows.map(function (r) { return r.id; }));
      Array.from(jobs.acts.keys()).forEach(function (key) { if (!listed.has(key)) { jobs.view.remove(key); jobs.acts.delete(key); } });
      rows.forEach(function (r) {
        jobs.acts.set(r.id, r.actions.map(function (a) { return { id: a[0], label: a[1], icon: ICONS[a[0]] }; }));
        jobs.view.set(r.id, { label: r.label, value: r.value, detail: r.detail, state: r.state });
      });
    },

    // The words of a chat message. look: { mode, thinking }; said: { text, thinking, open, ended, stats }.
    text: function (id, look, said) {
      var host = at(id);
      if (!host) return;
      if (!host.sfText) host.sfText = UI.markdown(host, Object.assign({ breaks: true }, look));
      host.sfText.set(said.text, said.open, said);
    },
    textMore: function (id, thinking, text) {
      var host = at(id);
      if (!host) return;
      if (thinking) host.sfText.think(thinking);
      if (text) host.sfText.push(text);
    },
    // how: done, stop or fail
    textEnd: function (id, how, stats) {
      var host = at(id);
      if (host) host.sfText[how](stats);
    },
    // Another look for every message. In what a person wrote there is no thinking to look for.
    textLook: function (look) {
      doc.querySelectorAll('.sf-text').forEach(function (host) {
        if (host.sfText) host.sfText.options(host.matches('.sf-text--person') ? { mode: look.mode } : look);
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
