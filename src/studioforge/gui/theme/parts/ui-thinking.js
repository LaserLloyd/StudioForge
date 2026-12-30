/* GENERATED part ui-thinking.js: ThemeForge 2.6.0, drop-in bundle (ui-theme/).
   https://github.com/LaserLloyd/ThemeForge . Do not edit this copy: update the whole
   folder (python ui-theme/update.py) and keep app styles in the app.
   body sha256: 7ef5c115b30f4099 */
/* ui-thinking.js: tells a model's reasoning from its answer, and the box the reasoning is shown in
   (optional part of ThemeForge; needs ui-components.js).
   Directions: docs/parts/thinking.md

     UIComponents.splitThinking('<think>Let me see.</think>Four.')
       // [{ kind: 'thinking', text: 'Let me see.', closed: true }, { kind: 'text', text: 'Four.', closed: true }]
     const box = UIComponents.thinkingBox(); host.append(box.el);
     box.set({ text, state: 'live' }); box.set({ text, state: 'done', tokens: 812 });
*/
(function (global) {
  'use strict';
  const UI = global.UIComponents;
  if (!UI || !UI.node) { global.console.error('ui-thinking.js needs ui-components.js of the same release before it'); return; }
  if (UI.splitThinking) return;
  const { node, t } = UI;

  /* ---- The marks models use ------------------------------------------------------------------------
     Data, not code: an app adds its own with { markers: [...] }.
       kind    'thinking', 'tool', 'answer', or 'drop' for a mark that only has to go
       tag     a tag name: <name …> begins, </name> ends
       open, close   the marks as they are written; with pattern: true they are regular expressions
       end     ends it too, but says nothing when nothing was begun
       first   counts only as the first thing in a reply, and only if `answer` follows later
       claims  what stood before this mark, without any mark of its own, was thinking
     Case never matters. */
  const START = '(?:<\\|start\\|>\\s*(?:assistant)?\\s*)?<\\|channel\\|>\\s*', BODY = '(?:[^<\\n]{0,80}(?:<\\|constrain\\|>\\s*\\w*\\s*)?<\\|message\\|>)';
  const INNER = '(?:analysis|thinking|thought|reasoning|reflection|plan)\\b';
  const heading = (words) => '^[ \\t]*(?:(?:#{1,6}[ \\t]*)?(?:\\*\\*|__)?(?:' + words + ')(?:\\*\\*|__)?[ \\t]*[:：](?:\\*\\*|__)?|(?:#{1,6}[ \\t]*|\\*\\*)(?:' + words + ')(?:\\*\\*)?[ \\t]*$)';
  const ANSWER = heading('(?:my |the )?(?:final )?(?:answer|response|reply)|here is my response|最终答案|回答');
  const MARKERS = [
    { kind: 'thinking', tag: '(?:[\\w-]+[:_])?think(?:ing)?' },
    { kind: 'thinking', tag: 'thoughts?' },
    { kind: 'thinking', tag: 'reasoning' },
    { kind: 'thinking', tag: 'reflection' },
    { kind: 'thinking', tag: 'scratchpad' },
    { kind: 'thinking', tag: 'plan' },
    { kind: 'thinking', tag: 'antthinking' },
    { kind: 'thinking', open: '[THINK]', close: '[/THINK]' },
    { kind: 'thinking', open: '◁think▷', close: '◁/think▷' },
    { kind: 'thinking', pattern: true, open: '<\\|think(?:ing)?(?:_start)?\\|>', close: '<\\|(?:/think(?:ing)?|think(?:ing)?_end)\\|>' },
    { kind: 'thinking', open: '<|begin_of_thought|>', close: '<|end_of_thought|>' },
    { kind: 'thinking', open: '<|START_THINKING|>', close: '<|END_THINKING|>' },
    { kind: 'thinking', pattern: true, open: '<\\|channel>\\s*' + INNER, close: '<channel\\|>' },
    { kind: 'thinking', first: true, pattern: true, open: heading('thinking(?: process)?|reasoning|(?:my )?thought process|thoughts|here is my thought process|思考过程|思考'), answer: ANSWER },
    // The same as the channels below after a server took the marks out and left the names.
    { kind: 'thinking', first: true, pattern: true, open: 'analysis(?=[\\p{Lu}\\p{Lo}])', answer: 'assistant(?:commentary|final)' },
    { kind: 'tool', pattern: true, open: '<\\|start\\|>\\s*assistant\\s+to=[^<\\n]{1,80}<\\|channel\\|>' + BODY },
    { kind: 'tool', pattern: true, open: START + '\\w+\\s+to=' + BODY },
    { kind: 'thinking', pattern: true, open: START + INNER + BODY + '?' },
    { kind: 'answer', pattern: true, claims: true, open: START + 'final' + BODY + '?' },
    { kind: 'answer', pattern: true, open: START + 'commentary' + BODY + '?' },
    { kind: 'drop', pattern: true, open: '<\\|start\\|>\\s*assistant', end: '<\\|(?:end|return|call)\\|>' },
    { kind: 'answer', claims: true, open: '<|begin_of_solution|>', end: '<|end_of_solution|>' },
    { kind: 'answer', claims: true, open: '<|START_RESPONSE|>', end: '<|END_RESPONSE|>' },
    { kind: 'answer', claims: true, open: '[BEGIN FINAL RESPONSE]', end: '[END FINAL RESPONSE]' },
    { kind: 'answer', wrapper: true, tag: 'answer' },
    { kind: 'answer', wrapper: true, tag: 'final_answer' },
    { kind: 'tool', tag: '(?:[\\w-]+:)?(?:tool|function)_(?:calls?|use)' },
    { kind: 'tool', result: true, tag: '(?:[\\w-]+:)?(?:tool|function)_(?:response|result|output)s?' },
    { kind: 'tool', pattern: true, open: '<function=[^<>\\s]{1,80}>', close: '</function>' },
    { kind: 'drop', open: '<|message|>' },
    { kind: 'drop', pattern: true, open: '<\\|im_start\\|>(?:assistant|model)?\\n?|<start_of_turn>(?:model)?\\n?|<\\|turn>(?:model)?\\n?' },
    { kind: 'drop', pattern: true, open: '<\\|start_header_id\\|>(?:assistant)?<\\|end_header_id\\|>\\s*' },
    { kind: 'drop', pattern: true, open: '<\\|(?:im_end|im_sep|eot_id|eom_id|end_of_text|begin_of_text|endoftext|end_of_turn|endofprompt|assistant|eos|bos|pad)\\|>' },
    { kind: 'drop', pattern: true, open: '<(?:end_of_turn|end_of_utterance|eos|bos|pad|turn\\|)>|<[|｜](?:end|begin)▁of▁sentence[|｜]>|<[|｜](?:User|Assistant)[|｜]>|\\[/?INST\\]' },
    { kind: 'drop', strike: true, open: '</s>' }
  ];

  const literal = (s) => s.replace(/[.*+?^${}()|[\]\\/]/g, '\\$&');
  const uncaught = (s) => s.replace(/(\\.|\[(?:\\.|[^\]\\])*\])|\((?:\?<(?![=!])[^>]*>|(?!\?))/g, (m, kept) => kept || '(?:');

  /* compile(list): one regular expression for all marks, what each of its groups means, and how the marks begin. A mark that cannot be
     read is left out and reported. */
  function compile(list, onProblem) {
    const signs = [], starts = [];
    list.forEach((m) => {
      const own = [], add = (type, source) => { if (source) own.push({ type, marker: m, source: uncaught(m.pattern || m.tag ? source : literal(source)) }); };
      if (m.tag) { add('open', '<\\s*(?:' + m.tag + ')(?:\\s+[\\w:-]+\\s*=\\s*(?:"[^"<>]*"|\'[^\'<>]*\'|[^\\s<>"\']+))*\\s*>'); add('close', '<\\s*/\\s*(?:' + m.tag + ')\\s*>'); } else { add('open', m.open); add('close', m.close); }
      add('end', m.end); add('answer', m.answer);
      try {
        if (!own.length || !['thinking', 'tool', 'answer', 'drop'].includes(m.kind)) throw new Error('a mark needs a kind and what it opens with');
        own.forEach((s) => { if (new RegExp(s.source, 'imu').test('')) throw new Error('it matches nothing at all'); });
      } catch (e) { if (onProblem) onProblem({ marker: m, message: e.message }); return; }
      signs.push(...own);
      if (!m.pattern && !m.tag) [m.open, m.close, m.end].forEach((s) => { if (s) starts.push(s.toLowerCase()); });
    });
    return { signs, starts, find: new RegExp('(^[ \\t>]*(?:`{3,}[^`\\n]*|~{3,}[^\\n]*)$)|(`+)|' + signs.map((s) => '(' + s.source + ')').join('|'), 'gimu') };
  }
  const BUILT_IN = compile(MARKERS), compiled = new WeakMap();
  function marksOf({ markers, onProblem }) {
    if (!markers || !markers.length) return BUILT_IN;
    if (!compiled.has(markers)) compiled.set(markers, compile([...markers, ...MARKERS], onProblem));
    return compiled.get(markers);
  }

  /* While more is coming, a mark may be there by half. Where to stop reading, so that half a mark is never shown. */
  const HALF = /(?:<\|(?:start|channel)\|>[^<\n]{0,80}(?:<\|?\w*\|?)?|<\s*\/?\s*[\w:-]{0,24}|<[|｜]\/?[\w▁]{0,24}[|｜]?|<\w{0,12}\|?)$/u;
  function whole(text, starts) {
    const tail = text.slice(-120), half = tail.match(HALF);
    if (half) return text.slice(0, text.length - half[0].length);
    for (let n = Math.min(40, text.length); n > 0; n--) { const end = text.slice(-n).toLowerCase(); if (starts.some((s) => s.length > n && s.startsWith(end))) return text.slice(0, -n); }
    return text;
  }

  /* Somebody writes ABOUT the mark: it stands in quotes, or between words of one sentence. */
  function mentioned(text, from, to) {
    const before = text.slice(Math.max(0, from - 2), from), after = text.slice(to, to + 12);
    return (/["'“‘「(]$/.test(before) && /^["'”’」)]/.test(after)) || (/[\p{L}\p{N},][ \t]$/u.test(before) && /^[ \t]+[\p{L}\p{N}]/u.test(after));
  }
  /* In a code block, a mark on a line of its own ends the thinking, unless the block is finished later and the same mark comes again after it. */
  const sampled = (text, to, mark, fence) => { const shut = text.slice(to).search(new RegExp('^[ \\t>]*' + fence[0] + '{' + fence.length + ',}[ \\t]*$', 'm')); return shut >= 0 && text.toLowerCase().indexOf(mark.toLowerCase(), to + shut) > 0; };
  const lineStart = (text, at) => /(?:^|\n)[ \t]*$/.test(text.slice(Math.max(0, at - 40), at));

  /* splitThinking(text, { open, markers }): the reply in pieces, in order: { kind: 'thinking' | 'text' | 'tool', text, closed, name }.
     `open` while more is coming. It is a plain function of the text so far, so it does not matter how the text was cut in transit.
     Nothing is lost: what is not clearly a mark is text. docs/parts/thinking.md says what happens in each doubtful case. */
  function splitThinking(source, options = {}) {
    const set = marksOf(options);
    const text = options.open ? whole(String(source), set.starts) : String(source);
    const out = [], first = text.search(/\S/), struck = text.search(/<s>/i), find = new RegExp(set.find), noTicks = new Map();
    let now = { kind: 'text', text: '' }, at = 0, fence = '', m; const lastEnd = [...text.matchAll(/<\s*\/\s*(?:[\w-]+[:_])?think(?:ing)?\s*>/gi)].reduce((n, e) => e.index, -1);
    const begin = (next) => { now.closed = true; if (now.text.trim()) out.push(now); now = Object.assign({ text: '' }, next); fence = ''; };
    const thought = () => out.some((p) => p.kind === 'thinking');
    // An end without a beginning: the template ate the beginning, or thinking was nested. What stands before it was thinking.
    const claim = () => {
      const last = out[out.length - 1];
      if (last && last.kind === 'thinking') last.text = (last.text.trimEnd() + '\n\n' + now.text.trimStart()).trim(); else if (now.text.trim()) out.push({ kind: 'thinking', text: now.text, closed: true });
      now = { kind: 'text', text: '' }; fence = '';
    };

    while ((m = find.exec(text))) {
      const from = m.index, to = from + m[0].length;
      if (m[1] !== undefined) {                                                       // a code fence begins or ends
        const run = m[1].match(/`+|~+/)[0];
        if (!fence) fence = run; else if (run[0] === fence[0] && run.length >= fence.length && /^[ \t>]*[`~]+[ \t]*$/.test(m[1])) fence = '';
        continue;
      }
      if (m[2] !== undefined) {                                                       // code in a line: skipped, when it ends in that line
        if (fence || from < (noTicks.get(m[2].length) || 0)) continue;
        const line = text.indexOf('\n', to), stop = line < 0 ? text.length : line, rest = text.slice(to, stop), end = rest.search(new RegExp('(?<!`)' + m[2] + '(?!`)'));
        if (end < 0) noTicks.set(m[2].length, stop); else if (now.kind !== 'thinking' || !/<\s*\/|\|>|\[\//.test(rest.slice(0, end)) || /^\s*[<[][^<>\]]*[>\]]\s*$/.test(rest.slice(0, end))) find.lastIndex = to + end + m[2].length;
        continue;
      }
      const sign = set.signs[m.findIndex((g, i) => i > 2 && g !== undefined) - 3], { marker, type } = sign;
      const thinking = now.kind === 'thinking', ends = type === 'close' || type === 'end' || type === 'answer';
      const skip = from === options.leave || (type === 'open' && from >= options.leaveMid && !lineStart(text, from))
        || (fence && !(thinking && (type === 'close' ? lineStart(text, from) && !sampled(text, to, m[0], fence) : ends || marker.kind === 'answer')))
        || (type === 'answer' && now.marker !== marker)
        || (type === 'open' && marker.first && (from !== first || thinking))
        || (now.kind === 'tool' && !(marker.kind === 'tool' && ends) && !(now.back && type === 'close' && marker.kind === 'thinking') && type !== 'end' && marker.kind !== 'answer' && marker.kind !== 'drop')
        || (marker.kind === 'tool' && ends && now.kind !== 'tool')
        || (marker.wrapper && !(type === 'open' ? from === first || (thinking ? to > lastEnd : thought()) : now.wrapper))
        || (marker.strike && struck >= 0 && struck < from)
        || (!thinking && mentioned(text, from, to));
      if (skip) continue;
      now.text += text.slice(at, from); at = to;

      if (type === 'answer') begin({ kind: 'text', sure: true });
      else if (type === 'open' && marker.kind === 'thinking') { if (!thinking) begin({ kind: 'thinking', marker, from }); }
      else if (type === 'open' && marker.kind === 'tool') begin({ kind: 'tool', from, name: toolName(m[0]), result: !!marker.result, back: thinking ? now : null });
      else if (type === 'open' && marker.kind === 'answer') { if (marker.claims && now.kind === 'text' && !now.sure && !thought()) claim(); begin({ kind: 'text', sure: true, wrapper: marker.wrapper }); }
      else if (ends && (thinking || now.kind === 'tool')) { const back = now.back; begin(back && marker.kind === 'tool' ? { kind: 'thinking', marker: back.marker, from: back.from } : { kind: 'text' }); }
      else if (type === 'close' && marker.kind === 'thinking' && !now.sure) { const last = !text.slice(to).trim(); if (!(last && (thought() || !options.open))) claim(); }
    }
    now.text += text.slice(at);

    if (now.kind === 'thinking' && !options.open) {
      // It never ended. A heading without its answer, or a mark in the middle of a line, was no thinking after all.
      if (now.marker.first || !(lineStart(text, now.from) || out.length === 0)) return splitThinking(source, Object.assign({}, options, now.marker.first ? { leave: now.from } : { leaveMid: now.from }));
      const answer = new RegExp(ANSWER, 'imu').exec(now.text);
      if (answer && now.text.slice(answer.index + answer[0].length).trim()) { const rest = now.text.slice(answer.index + answer[0].length); now.text = now.text.slice(0, answer.index); begin({ kind: 'text', text: rest }); }
    }
    if (now.text.trim() || (now.kind === 'thinking' && options.open) || now.kind === 'tool') out.push(now);
    return out.filter((p) => p.kind !== 'thinking' || p.text.trim() || !p.closed).map((p, i) => {
      const piece = { kind: p.kind, text: p.kind === 'text' ? p.text.replace(i ? /^\s*\n|^[ \t]+(?=\S)/ : /^\s*\n/, '') : p.text.trim(), closed: !!p.closed || (p.kind === 'text' && !options.open) };
      if (p.kind === 'tool') { piece.name = p.name || toolName(p.text); piece.result = p.result; }
      return piece;
    });
  }

  /* The name of the tool, from the mark or from what is sent to it. */
  function toolName(s) {
    const m = s.match(/\bto=(?:functions\.)?([\w.-]+)/) || s.match(/<function=([^<>\s]+)>/) || s.match(/"(?:name|tool|function)"\s*:\s*"([^"]{1,80})"/) || s.match(/<invoke\s+name="([^"]{1,80})"/) || s.match(/\bname="([^"]{1,80})"/);
    return m ? m[1] : '';
  }

  /* ---- The box -------------------------------------------------------------------------------------- */

  const words = (text) => { if (!global.Intl || !global.Intl.Segmenter) return (text.match(/[\p{L}\p{N}]+/gu) || []).length; let n = 0; for (const s of new global.Intl.Segmenter(undefined, { granularity: 'word' }).segment(text)) if (s.isWordLike) n++; return n; };
  const span = (s) => (s < 60 ? t('chatSeconds', null, { n: UI.formatNumber(s, { maximumFractionDigits: s < 10 ? 1 : 0 }) }) : Math.floor(s / 60) + ':' + String(Math.floor(s % 60)).padStart(2, '0'));

  /* thinkingBox({ open, write, whole }): el, and set({ text, state, seconds, tokens, words, only }).
       state   'live' while it thinks, then 'done', 'stopped' (it was cut off) or 'failed'
       only    there is no answer after it: the box opens by itself, so the reply is not empty
       write   (element, text, live) => {} draws the text; without it the text is shown as it is
     The time is measured from the first 'live' to the end of it unless you give `seconds`. The text is drawn only while the box is open,
     or always with `whole`. */
  function thinkingBox(options = {}) {
    const label = node('span', { class: 'ui-think__label' }), stat = node('span', { class: 'ui-think__stat' });
    const head = node('summary', { class: 'ui-think__head' }, node('span', { class: 'ui-think__mark', 'aria-hidden': 'true' }, UI.icon('brain')), label, stat);
    const body = node('div', { class: 'ui-think__text', dir: 'auto', tabindex: '0' }), copy = node('button', { class: 'ui-btn ui-btn--ghost ui-btn--icon ui-btn--sm ui-think__copy', type: 'button', 'aria-label': t('copy'), title: t('copy'), on: { click: () => UI.copy(now.text).then((ok) => { UI.announce(t(ok ? 'copied' : 'copyFailed', el)); copy.replaceChildren(UI.icon(ok ? 'check' : 'x')); global.setTimeout(() => copy.replaceChildren(UI.icon('copy')), 1500); }) } }, UI.icon('copy'));
    const el = node('details', { class: 'ui-think' }, head, node('div', { class: 'ui-think__in' }, body, copy));
    let now = { text: '', state: 'live' }, began = 0, took, timer = 0, touched = false, drawn = null;
    const put = (n, s) => { if (n.textContent !== s) n.textContent = s; };
    const draw = () => {
      if (!(el.open || options.whole) || drawn === now.text + now.state) return;
      const end = body.scrollHeight - body.scrollTop - body.clientHeight < 24; drawn = now.text + now.state;
      if (options.write) options.write(body, now.text, now.state === 'live'); else body.textContent = now.text;
      if (end && now.state === 'live') body.scrollTop = body.scrollHeight;
    };
    function say() {
      const live = now.state === 'live', time = live ? (began ? (Date.now() - began) / 1000 : 0) : now.seconds !== undefined ? now.seconds : took;
      const size = live ? '' : now.tokens ? t('chatTokens', el, { n: UI.formatNumber(now.tokens) }) : now.text ? t('thinkWords', el, { n: UI.formatNumber(now.words || words(now.text)) }) : '';
      const key = { live: 'waitThinking', stopped: 'thinkStopped', failed: 'thinkFailed' }[now.state];
      put(label, key ? t(key, el) : time >= .5 ? t('chatThought', el, { time: span(time) }) : t('chatThoughts', el));
      put(stat, live ? (time >= 3 ? span(Math.floor(time)) : '') : [key && time >= .5 ? span(time) : '', size].filter(Boolean).join(' · '));
    }
    const tick = () => { if (el.isConnected && now.state === 'live') say(); else if (now.state !== 'live') { global.clearInterval(timer); timer = 0; } };
    head.addEventListener('click', (e) => { if (el.hasAttribute('data-ui-empty')) e.preventDefault(); else touched = true; });
    el.addEventListener('toggle', draw);
    return {
      el,
      set(next) {
        if (next.state === 'live' && now.state !== 'live' && !String(next.text).startsWith(now.text)) { began = 0; took = undefined; }     // another reply in the same box
        now = Object.assign({ state: 'done' }, next);
        if (now.state === 'live') { if (!began) began = Date.now(); if (!timer) timer = global.setInterval(tick, 1000); } else { if (began && took === undefined) took = (Date.now() - began) / 1000; global.clearInterval(timer); timer = 0; }
        if (el.dataset.uiState !== now.state) el.dataset.uiState = now.state;
        el.toggleAttribute('data-ui-empty', !now.text); head.tabIndex = now.text ? 0 : -1;
        // Nothing came and nothing can be said about it: no box.
        el.hidden = now.state === 'done' && !now.text && !now.seconds && !now.tokens;
        if (!touched) el.open = !!now.text && !!(options.open || (now.only && now.state !== 'live'));
        say(); draw();
      },
      say() { say(); drawn = null; draw(); }, destroy() { global.clearInterval(timer); el.remove(); }
    };
  }

  UI.splitThinking = splitThinking;
  UI.splitThinking.markers = MARKERS;
  UI.thinkingBox = thinkingBox;
  UI.part('thinking', /*@version*/'2.6.0', true);
})(window);
