/* The panel's own script: the Settings tab, and Back and Forward between the tabs.
   ThemeForge's UIComponents.settingsPage does the section list, the search and the phone
   layout; this file starts it on a page that NiceGUI builds
   after load, keeps the address bar in step with the section shown, tells the server which
   section was opened (it builds the live parts then), asks before unsaved changes are lost,
   and filters the "All settings" list.

   SFSettings.start(rootId, elementId|null)   run the page; open a setting or a section
   SFSettings.show(elementId, field)          open where that element is; field: focus its control
   SFSettings.list()                          on a phone: back to the section list
   SFSettings.built()                         a section just got its live parts: keep our place
   SFSettings.unsaved(bool)                   changes are waiting in the save bar
   SFSettings.filterAll()                     apply the filter to a redrawn list */
(function (global) {
  'use strict';
  var doc = global.document;
  var page = null;
  var root = null;
  var waiting = false;   // unsaved changes
  var quiet = true;      // while true, showing a section writes no address
  var wanted = null;     // what was asked for last, to keep in view while the page fills

  function slugOf(paneId) { return String(paneId).replace(/^settings-/, ''); }
  function url(paneId) { return '/?section=Settings&page=' + encodeURIComponent(slugOf(paneId)); }
  function narrow() {
    var side = root && root.querySelector('.ui-settings-page__side');
    return !!side && global.getComputedStyle(side).position === 'static';
  }
  function opened() { return !!root && root.hasAttribute('data-open'); }

  function onShow(paneId) {
    if (!quiet) {
      global.history.pushState({ sfSettings: paneId, open: true }, '', url(paneId));
    }
    if (global.emitEvent) global.emitEvent('sf_settings_shown', paneId);
  }

  function start(id, target) {
    root = doc.getElementById(id);
    if (!root || !global.UIComponents) return;
    quiet = true;
    page = global.UIComponents.settingsPage(root, { hash: false, onShow: onShow });
    if (target) show(target, false, true);
    var state = { sfSettings: page.current(), open: opened() };
    try { global.history.replaceState(state, '', global.location.href); } catch (e) { /* sandboxed */ }
    quiet = false;
    // The Back button of a phone: the list is a step of its own.
    root.addEventListener('click', function (event) {
      if (event.target.closest('.ui-settings-pane__back')) {
        global.history.replaceState({ sfSettings: page.current(), open: false }, '', url(page.current()));
      } else if (event.target.closest('.ui-nav__item') && narrow() && global.history.state &&
                 global.history.state.open === false) {
        // The section that was already the current one: onShow has nothing to say.
        global.history.pushState({ sfSettings: page.current(), open: true }, '', url(page.current()));
      }
    });
  }

  function control(node) {
    return node.querySelector('.ui-setting__control :is(input, select, textarea):not([hidden]):not([disabled])');
  }

  function show(id, field, silent) {
    if (!page) return;
    var before = quiet;
    if (silent) quiet = true;
    page.show(id);
    quiet = before;
    wanted = { id: id, field: !!field, until: Date.now() + 4000 };
    settle();
    // Tables above it are still filling: look again, until somebody scrolls or types.
    [300, 900, 1800, 3000].forEach(function (ms) { global.setTimeout(settle, ms); });
  }
  ['wheel', 'touchstart', 'pointerdown', 'keydown'].forEach(function (name) {
    global.addEventListener(name, function () { wanted = null; }, { capture: true, passive: true });
  });

  function settle() {
    if (!wanted || Date.now() > wanted.until) { wanted = null; return; }
    var node = doc.getElementById(wanted.id);
    if (!node || node.classList.contains('ui-settings-pane')) return;
    var goal = wanted.field ? control(node) : null;
    if (goal && doc.activeElement !== goal) goal.focus({ preventScroll: true });
    node.scrollIntoView({ block: node.offsetHeight > global.innerHeight * 0.6 ? 'start' : 'center' });
  }

  function list() {
    if (!page || !narrow() || !opened()) return;
    root.querySelector('.ui-settings-pane[data-current] .ui-settings-pane__back').click();
  }

  function built() {
    global.requestAnimationFrame(function () {
      global.setTimeout(settle, 60);
    });
  }

  global.addEventListener('popstate', function (event) {
    var state = event.state;
    // The server shows the tab the address names; the section is moved to right here.
    if (global.emitEvent) global.emitEvent('sf_history', global.location.search);
    if (!page || !state || !state.sfSettings) return;
    quiet = true;
    if (state.open || !narrow()) page.show(state.sfSettings, { focus: false });
    else root.removeAttribute('data-open');
    quiet = false;
  });

  // Links and buttons that lead to a control: <a data-sf-show="set-server-port">.
  doc.addEventListener('click', function (event) {
    if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    var link = event.target.closest && event.target.closest('[data-sf-show]');
    if (!link || !page || !root.contains(link)) return;
    event.preventDefault();
    show(link.getAttribute('data-sf-show'));
  });

  global.addEventListener('beforeunload', function (event) {
    if (!waiting) return;
    event.preventDefault();
    event.returnValue = '';
  });

  function filterAll() {
    var box = root && root.querySelector('.sf-all');
    if (!box) return;
    var input = box.querySelector('[data-sf-all-filter]');
    var only = box.querySelector('[data-sf-all-changed]').checked;
    var words = input.value.toLowerCase().split(/\s+/).filter(Boolean);
    var items = box.querySelectorAll('.sf-all__item');
    var shown = 0;
    Array.prototype.forEach.call(items, function (item) {
      var text = item.getAttribute('data-words');
      var hit = (!only || item.hasAttribute('data-changed')) &&
        words.every(function (word) { return text.indexOf(word) >= 0; });
      item.hidden = !hit;
      if (hit) shown += 1;
    });
    box.querySelector('[data-sf-all-count]').textContent =
      shown === items.length ? items.length + ' settings' : shown + ' of ' + items.length + ' settings';
    box.querySelector('.sf-all__list').hidden = !shown;
  }
  doc.addEventListener('input', function (event) {
    if (event.target.matches && event.target.matches('[data-sf-all-filter], [data-sf-all-changed]')) filterAll();
  });

  global.SFSettings = {
    start: start,
    show: function (id, field) { show(id, field, false); },
    list: list,
    built: built,
    unsaved: function (on) { waiting = !!on; },
    filterAll: filterAll
  };
})(window);
