/* GENERATED part ui-markdown.js: ThemeForge 2.6.3, drop-in bundle (ui-theme/).
   https://github.com/LaserLloyd/ThemeForge . Do not edit this copy: update the whole
   folder (python ui-theme/update.py) and keep app styles in the app.
   body sha256: d74dd4d4e057bff9 */
/* ui-markdown.js: the text of a message, from a model or a person: Markdown, role play, or your own rules
   (optional part of ThemeForge; needs ui-components.js and ui-thinking.js, and two libraries before it:
   vendor/marked/marked.umd.js and vendor/dompurify/purify.min.js. vendor/highlight/highlight.min.js colours code).
   Directions: docs/parts/markdown.md

     const text = UIComponents.markdown(element, { mode: 'roleplay' });
     text.push(piece);  text.done();            // as it comes in
     text.set(whole);                           // or all at once

   How a text goes through, one function each:
     split     what is reasoning, what is a tool, what is the answer          ui-thinking.js
     repair    small faults that would spoil the rest of the text
     read      Markdown to blocks of HTML                                     marked
     clean     only the elements we make are left                             DOMPurify
     dress     code gets its bar, tables sort, pictures open, links say where they go
     mark      the rules of the mode: speech, actions, names ...
     patch     only what is different is changed on the page
   The text so far goes through as a whole every time, so how it was cut in transit cannot matter. */
(function (global) {
  'use strict';
  const UI = global.UIComponents;
  if (!UI || !UI.splitThinking) { global.console.error('ui-markdown.js needs ui-components.js and ui-thinking.js of the same release before it'); return; }
  if (UI.markdown && UI.markdown.modes) return;
  const doc = global.document, { node, t } = UI;

  /* ==== The modes: lists of rules, as data ===========================================================
     A rule says what it finds, where, and how that looks.
       finds   open + close   one mark or several of each; the pairs belong together by their place in the list
               pattern        a regular expression (flags: 'i' to ignore case)
               tag            an element Markdown made: em, strong, code; `mark`: '*' or '_' for em
       where   block    the whole line must fit          across   may run over several paragraphs
               loose    without an end it goes to the end of the line      solid   no blanks inside
               edges    'any': may stand inside a word, 'begin': may only begin inside one   inside, outside   only within, or never within, text of that style
               phrase   not one single word within a sentence              match   a pattern the text must fit as well
       looks   style    one of STYLES     color   a token ("--cat-3") or a colour     class   a class of your own
               hide     the marks themselves are not shown    alone   no later rule looks inside
               voice    it is the name of who speaks in this line     label   a small word in front of it
               curly    straight quote marks are shown curly
     `on: false` keeps a rule in the list without using it. The first rule in the list wins. */
  const QUOTES = { open: ['"', '“', '„', '«', '»', '「', '『', '＂', '〝'], close: ['"”', '”"', '“”"', '»', '«', '」', '』', '＂', '〞〟'] };
  const LABELS = 'Notes?|PS|P\\.S|Suddenly|Then|Later|Meanwhile|Finally|Next|First|Second|Third|Example|Warning|Tip|Hint|Important|Summary|Results?|Answer|Question|Update|Edit|Reminder|Rules?|Goals?|Options?|Status|Inventory|Chapter|Part|However|Remember';
  const NAME = "(?!(?:" + LABELS + ")\\b)\\p{Lu}[\\p{L}\\p{M}\\p{N}'’._-]*(?: \\p{Lu}[\\p{L}\\p{M}\\p{N}'’._-]*){0,2}|[\\p{Lo}ー]{1,8}(?<![说道问答說問答])";
  const MODES = {
    standard: {
      name: 'standard',
      rules: [
        { name: 'mark', open: '==', close: '==', hide: true, style: 'mark' },
        { name: 'sub', open: '~', close: '~', edges: 'any', solid: true, match: '^~[-+−]?[\\p{L}\\p{N}.,()]+~$', hide: true, style: 'sub' },
        { name: 'sup', open: '^', close: '^', edges: 'begin', solid: true, match: '^\\^[-+−]?[\\p{L}\\p{N}.,()]+\\^$', hide: true, style: 'sup' },
        { name: 'speech', on: false, ...QUOTES, style: 'speech' },
        { name: 'aside', on: false, pattern: '\\((?=[^()\\n]*\\p{L})[^()\\s][^()\\n]*\\s[^()\\n]*\\)', style: 'aside' }
      ]
    },
    roleplay: {
      name: 'roleplay', breaks: true, sloppy: true,
      rules: [
        { name: 'scene', block: true, pattern: '(?:[*~=_•·◇◆☆★❖⁂◦○●✦✧#+–—-]\\s*){3,}|⁂|❖|o0o', flags: 'i', style: 'scene', alone: true },
        { name: 'ooc', open: '((', close: '))', across: true, loose: true, hide: true, label: 'OOC', style: 'ooc', alone: true },
        { name: 'ooc-word', pattern: '[(\\[{]\\s*OOC\\b[^()\\[\\]{}]*[)\\]}]|^\\s*OOC\\s*[:：].*|^\\s*//\\s.*', flags: 'i', style: 'ooc', alone: true },
        { name: 'system', block: true, pattern: '\\[[^\\[\\]]+\\]|(?:system|narrator|narration|scene|setting|location|time)\\s*[:：].*', flags: 'i', style: 'system', alone: true },
        { name: 'name', pattern: '^\\s*(?:' + NAME + ')(?:\\s*\\([^()]*\\))?\\s*[:：](?=\\s|$|["“„«「『*])', style: 'name', voice: true, alone: true },
        { name: 'speech', ...QUOTES, loose: true, curly: true, style: 'speech' },
        { name: 'thought-brackets', pattern: '(?<=^|\\s)\\((?=[^()\\n]*\\p{L})[^()\\s][^()\\n]*\\s[^()\\n]*\\)', outside: 'speech', style: 'thought' },
        { name: 'thought', tag: 'em', mark: '_', outside: 'speech', phrase: true, style: 'thought' },
        { name: 'thought-code', tag: 'code', match: '^[^{}();=<>/\\\\]*\\p{L}\\s+\\p{L}[^{}();=<>/\\\\]*$', style: 'thought' },
        { name: 'action', tag: 'em', mark: '*', outside: 'speech', phrase: true, style: 'action' },
        { name: 'shout', pattern: '(?<![\\p{L}\\p{N}])\\p{Lu}{2,}(?:[\\s,\'’-]+\\p{Lu}+)+(?![\\p{Ll}])[!?]*|(?<![\\p{L}\\p{N}])\\p{Lu}{3,}(?![\\p{L}\\p{N}])[!?]*!|(?<=^[^\\p{L}]*|["“])\\p{Lu}{3,}(?=[^\\p{L}\\p{N}"”]*["”])', inside: 'speech', style: 'shout' },
        { name: 'whisper', open: '~', close: '~', hide: true, style: 'whisper' }
      ]
    }
  };
  /* How a style is drawn: an element, or a span with the class ui-md-<style>. */
  const STYLES = { mark: 'mark', sub: 'sub', sup: 'sup', speech: '', action: '', thought: '', whisper: '', shout: '', critical: '', ooc: '', name: '', system: '', scene: '', aside: '', accent: '', quiet: '', bold: '', italic: '' };

  const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k), list = (v) => (Array.isArray(v) ? v : v === undefined ? [] : [v]);
  const isColor = (c) => /^--[\w-]+$/.test(c) || !/url|[;{}]/i.test(c) && !!(global.CSS && global.CSS.supports && global.CSS.supports('color', c)), asColor = (c) => (c.startsWith('--') ? 'var(' + c + ')' : c);

  /* modeOf(mode): a name, a list of rules, or { extends, rules, breaks ... } as one full mode. A rule with a known name changes that
     rule; a new one goes before the others. */
  function modeOf(mode, seen = []) {
    if (Array.isArray(mode)) mode = { extends: 'standard', rules: mode };
    if (typeof mode === 'string' || !mode) { const found = has(MODES, mode || 'standard') ? MODES[mode || 'standard'] : null; if (!found) throw new Error('there is no mode "' + mode + '"'); return found.extends && !seen.includes(mode) ? modeOf(found, [...seen, mode]) : found; }
    const base = mode.extends === null ? { rules: [] } : modeOf(mode.extends || (mode.name === 'standard' || mode.name === 'roleplay' ? null : 'standard'), seen);
    const own = list(mode.rules), known = new Set(base.rules.map((r) => r.name)), change = (r) => own.filter((q) => q && q.name === r.name).reduce((a, b) => Object.assign({}, a, b), r);
    return Object.assign({}, base, mode, { look: mode.look || base.look || base.name, rules: [...own.filter((r) => !r || !known.has(r.name)), ...base.rules.map(change)] });
  }

  /* readRule(rule): the rule with its expression made; throws when it makes no sense. */
  function readRule(rule) {
    if (!rule || typeof rule !== 'object') throw new Error('a rule is an object');
    const r = Object.assign({}, rule);
    if (r.style && !has(STYLES, r.style)) throw new Error('there is no style "' + r.style + '". There are: ' + Object.keys(STYLES).join(', '));
    if (r.color && !isColor(String(r.color))) throw new Error('"' + r.color + '" is no colour and no token');
    if (!r.style && !r.color && !r.class) throw new Error('it does not say how it looks: style, color or class');
    if (r.class && !/^[\w -]+$/.test(r.class)) throw new Error('"' + r.class + '" is no class name');
    ['find', 'pairs'].forEach((k) => delete r[k]); ['color', 'class', 'label'].forEach((k) => { if (r[k] !== undefined && typeof r[k] !== 'string') throw new Error(k + ' is a word'); });
    if (r.match) r.match = new RegExp(r.match, 'u' + (/i/.test(r.flags || '') ? 'i' : ''));
    if (r.tag) { if (!/^(?:em|strong|code|del|a)$/.test(r.tag)) throw new Error('tag can be em, strong, code, del or a'); return r; }
    if (r.pattern) { r.find = new RegExp(r.block ? '^\\s*(?:' + r.pattern + ')\\s*$' : r.pattern, 'gu' + (/i/.test(r.flags || '') ? 'i' : '')); if (new RegExp(r.find.source, r.find.flags).test('')) throw new Error('its pattern also fits where there is nothing'); return r; }
    const open = list(r.open), close = list(r.close);
    if (!open.length || open.length !== close.length || ![...open, ...close].every((s) => typeof s === 'string' && s)) throw new Error('it does not say what it finds: open and close (as many of each), pattern or tag');
    // Several closing marks for one opening mark are written in one string ("”\"" closes “), when all of them are one character.
    r.pairs = open.map((o, i) => { const ends = o.length === 1 ? [...close[i]] : [close[i]]; return { open: o, ends, same: ends.includes(o) }; });
    return r;
  }

  const readModes = new Map();
  function readMode(mode, onProblem) {
    let key = '', full; const problems = [];
    try { key = JSON.stringify(mode || 'standard'); if (readModes.has(key)) return readModes.get(key); full = modeOf(mode); } catch (e) { problems.push({ rule: null, name: '', message: e.message }); full = MODES.standard; }
    const rules = [];
    full.rules.forEach((rule) => { if (rule && rule.on === false) return; try { rules.push(readRule(rule)); } catch (e) { problems.push({ rule, name: String((rule && rule.name) || ''), message: e.message }); } });
    const made = Object.assign({}, full, { rules, problems });
    if (!problems.length) readModes.set(key, made); else if (onProblem) problems.forEach(onProblem);
    return made;
  }

  /* ==== repair ======================================================================================== */

  const FENCE = /^([ \t>]*)(`{3,}|~{3,})([^\n]*)$/;
  /* Calls fix(piece) on what stands outside code blocks. */
  function outsideCode(text, fix) {
    if (!text.includes('```') && !text.includes('~~~')) return fix(text);
    const out = []; let part = [], fence = '';
    const flush = () => { if (part.length) { const s = part.join('\n'); out.push(fence ? s : fix(s)); part = []; } };
    text.split('\n').forEach((line) => {
      const m = line.match(FENCE);
      if (!fence && m && !(m[2][0] === '`' && m[3].includes('`'))) { flush(); fence = m[2]; part.push(line); } else if (fence && m && m[2][0] === fence[0] && m[2].length >= fence.length && !m[3].trim()) { part.push(line); flush(); fence = ''; } else part.push(line);
    });
    flush(); return out.join('\n');
  }

  /* A block of Markdown that shows code blocks of its own, all with three marks: the outer one gets one mark more. */
  function nestedFences(text) {
    if (!/^ {0,3}```(?:markdown|md)\s*$/im.test(text)) return text;
    const lines = text.split('\n');
    for (let i = 0; i < lines.length; i++) {
      if (!/^ {0,3}```(?:markdown|md)\s*$/i.test(lines[i])) continue;
      let depth = 1, end = i + 1, inner = false;
      for (; end < lines.length && depth; end++) { if (/^ {0,3}```\s*$/.test(lines[end])) depth--; else if (/^ {0,3}```[\w+#.-]+\s*$/.test(lines[end])) { depth++; inner = true; } }
      if (inner && !depth) { lines[i] = lines[i].replace('```', '````'); lines[end - 1] = lines[end - 1].replace('```', '````'); }
      i = end - 1;
    }
    return lines.join('\n');
  }

  /* A line of dashes under a text is a scene break in a story, not a heading. */
  const sceneLines = (s) => s.split('\n').map((l, i, all) => (/^[ \t]*(?:-{3,}|={3,}|_{3,}|\*{3,})[ \t]*$/.test(l) ? (i && all[i - 1].trim() ? '\n' : '') + (l.includes('=') ? '* * *' : l) : l)).join('\n');
  /* smiles.* "Hi" : a star that ends what never began. It began with the line. */
  function lostStars(s) {
    let open = false;                                                   // an action that goes on from the line before
    return !s.includes('*') ? s : s.split('\n').map((l) => {
      const i = l.indexOf('*'), next = l[i + 1], odd = l.split('*').length % 2 === 0; if (!l.trim()) open = false;
      const lost = !open && odd && i > 0 && /[^\s\d]/.test(l[i - 1]) && (next === undefined || /\s/.test(next)) && !/^\s*(?:[-+]|\d+[.)])\s/.test(l);
      if (odd && !lost && !/^\s*\*\s/.test(l)) open = !open;
      return lost ? '*' + l : l;
    }).join('\n');
  }
  /* * smiles * */
  function looseStar(l) { if (!/^\*[ \t]/.test(l)) return l; const e = l.indexOf('*', 1), said = l.slice(1, e).trim(); return e > 0 && said && l[e + 1] !== '*' ? '*' + said + '*' + l.slice(e + 1) : l; }
  /* A line of tildes alone is a scene break in a story, unless it ends or stands in a code block. */
  function tildeLines(s) {
    if (!s.includes('~~~')) return s;
    let fence = '';
    return s.split('\n').map((l) => { const m = l.match(FENCE); if (!m) return l; if (!fence) { if (m[2][0] === '~' && !m[3].trim()) return '\n* * *\n'; if (!(m[2][0] === '`' && m[3].includes('`'))) fence = m[2]; } else if (m[2][0] === fence[0] && m[2].length >= fence.length && !m[3].trim()) fence = ''; return l; }).join('\n');
  }
  /* f***ing and "F*** you": stars that stand for letters. */
  const hiddenWord = (l) => {
    if (!l.includes('***') || l.includes('`')) return l;
    const plain = (m) => '\\*'.repeat(m.length); l = l.replace(/(?<=\p{L})\*{3,}(?=\p{L})/gu, plain);
    return /(?:^|[^\p{L}*\\])\*{3}[^\s*]/u.test(l) ? l : l.replace(/(?<=\p{L})\*{3,}/gu, plain);
  };
  /* A row with more cells than the table has columns: a | in code is no border, and what is over belongs to the last cell. */
  function tableRows(s) {
    if (!/^[ \t]*\|?[ \t]*:?-+:?[ \t]*(?:\||$)/m.test(s) || !s.includes('|')) return s;
    const cells = (l) => l.trim().replace(/^\|/, '').replace(/(?<!\\)\|$/, '').split(/(?<!\\)\|/).length; let n = 0;
    return s.split('\n').map((l, i, all) => {
      if (/^[\s|:-]+$/.test(l) && l.includes('-') && i && all[i - 1].includes('|') && cells(l) === cells(all[i - 1])) { n = cells(l); return l; }
      if (!l.trim() || !l.includes('|')) n = 0;
      if (!n || cells(l) <= n) return l;
      l = l.replace(/(`+)(?:(?!\1).)+?\1/g, (code) => code.replace(/(?<!\\)\|/g, '\\|')); let over = cells(l) - n;
      if (over <= 0) return l;
      const end = /(?<!\\)\|\s*$/.test(l) ? l.trimEnd().length - 1 : l.length; let at = 0, seen = /^\s*\|/.test(l) ? -1 : 0;
      return l.replace(/(?<!\\)\|/g, (bar, where) => { at = where; return at < end && ++seen >= n ? '\\|' : bar; });
    }).join('\n');
  }

  const REPAIRS = [
    { fix: (s) => s.replace(/\r\n?/g, '\n').replace(/\ufeff/g, '').replace(/\u0000/g, '\ufffd') },
    { fix: nestedFences },
    { outside: true, fix: (s) => s.replace(/^( {0,3}#{2,6})(?=[^\s#])/gm, '$1 ') },                                                   // ##Heading
    { outside: true, fix: (s) => s.replace(/^((?:[ \t]*>){24})[ \t>]*>/gm, '$1') },                                                       // hundreds of quote marks
    { sloppy: true, fix: tildeLines },
    { sloppy: true, outside: true, fix: sceneLines },
    { sloppy: true, outside: true, fix: (s) => s.replace(/^[ \t\u3000]+(?=[^\s\d*+-])/gm, '') },                                           // paragraphs that begin with blanks
    { outside: true, fix: (s) => (s.includes('***') ? s.split('\n').map(hiddenWord).join('\n') : s) },
    { outside: true, fix: tableRows },
    { sloppy: true, outside: true, fix: (s) => (s.includes('*') ? s.split('\n').map(looseStar).join('\n') : s) },
    { sloppy: true, outside: true, fix: (s) => lostStars(s) }
  ];
  const repair = (text, mode) => REPAIRS.reduce((s, r) => (r.sloppy && !mode.sloppy ? s : r.outside ? outsideCode(s, r.fix) : r.fix(s)), String(text));

  /* While more is coming: what has begun in the last paragraph and has no end yet gets one, so that no half marks are shown. */
  function finish(text) {
    let fence = '', last = 0, at = 0;
    text.split('\n').forEach((line) => { const m = line.match(FENCE); if (m && !fence && !(m[2][0] === '`' && m[3].includes('`'))) fence = m[2]; else if (m && fence && m[2][0] === fence[0] && m[2].length >= fence.length && !m[3].trim()) { fence = ''; last = at + line.length + 1; } else if (!fence && !line.trim()) last = at + line.length + 1; at += line.length + 1; });
    if (fence) return text.replace(/\n[ \t]*[`~]{1,2}$/, '');
    let head = text.slice(0, last), s = text.slice(last);
    if (/(?:^|\n)[ \t]*\$\$(?![\s\S]*\$\$)|\\[(\[](?![\s\S]*\\[)\]])/.test(s)) return text;                                                                // half a formula: its signs are not Markdown
    const row = s.match(/(?:^|\n)([ \t]*\|[^\n]*)(?:\n[ \t|:-]*)?$/);                                                                      // the first row of a table
    if (row && !/\n[ \t]*\|?[ \t]*:?-+[ \t:|-]*\n/.test(s)) { const names = row[1].trim().replace(/\|$/, '').split(/(?<!\\)\|/).length - 1; return head + s.slice(0, row.index) + '\n' + row[1].trim().replace(/([^|])$/, '$1|') + '\n|' + '---|'.repeat(names); }
    // Only the last line can have something half written at its end.
    const cut = s.lastIndexOf('\n') + 1; let line = s.slice(cut);
    const tag = line.lastIndexOf('<'); if (tag >= 0 && /^<\/?[a-z][^<>]*$/i.test(line.slice(tag))) line = line.slice(0, tag);
    if (/^[ \t]*(?:`{1,3}|~{1,3}|#{1,6}|>|[-*+]|\d+[.)])?[ \t]*$/.test(line)) line = '';
    const to = line.lastIndexOf(']('), from = to < 0 || line.includes(')', to) ? line.lastIndexOf('[') : line.lastIndexOf('[', to), shut = line.indexOf(']', from);
    if (from >= 0 && line[from - 1] !== '\\' && (shut < 0 || shut === to) && !/^\[(?:\^|[ xX]?$)/.test(line.slice(from))) line = line[from - 1] === '!' ? line.slice(0, from - 1) : line.slice(0, from) + line.slice(from + 1, shut < 0 ? undefined : shut);
    s = s.slice(0, cut) + line;
    const open = []; let code = '';
    for (const m of s.matchAll(/\\.|`+|\*{1,3}|~~|==/g)) {
      const k = m[0], before = s[m.index - 1] || ' ', after = s[m.index + k.length] || '';
      if (k[0] === '\\') continue;
      if (k[0] === '`') { if (!code) code = k; else if (code === k) code = ''; continue; }
      if (code) continue;
      if (open.length && open[open.length - 1] === k && /\S/.test(before)) open.pop(); else if (after && /\S/.test(after) && !/[\p{L}\p{N}]/u.test(before)) { if (!open.includes(k)) open.push(k); } else if (!after) s = s.slice(0, m.index);
    }
    return head + s.trimEnd() + (code && !s.endsWith(code) ? code : '') + open.reverse().join('');
  }

  /* ==== read ========================================================================================== */

  const escape = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  /* HTML a text may use for its form. Everything else is shown as it was written. No attribute gets through. */
  const TAGS = 'b i u s em strong del ins sub sup kbd mark small q abbr ruby rt rp wbr br hr p div center details summary blockquote ul ol li dl dt dd table thead tbody tr th td h1 h2 h3 h4 h5 h6'.split(' ');
  const BLOCK_HTML = /^ {0,3}<(?:\/?(?:details|summary|table|div|p|center|h[1-6]|ul|ol|dl|blockquote|hr)[\s/>]|!--)/i;
  const attribute = (s, name) => { const m = s.match(new RegExp('\\s' + name + '\\s*=\\s*(?:"([^"]*)"|\'([^\']*)\'|([^\\s"\'>]+))', 'i')); return m ? unescape(m[1] || m[2] || m[3]) : ''; };
  function formOnly(html) {
    let out = '', at = 0;
    for (const m of html.matchAll(/<!--[\s\S]*?-->|<(\/?)([a-z][a-z0-9]*)((?:\s(?:"[^"]*"|'[^']*'|[^'"<>])*)?\/?)>/gi)) {
      out += html.slice(at, m.index).replace(/</g, '&lt;').replace(/>/g, '&gt;'); at = m.index + m[0].length;
      const tag = (m[2] || '').toLowerCase();
      if (!tag) continue;
      if (tag === 'a') out += m[1] ? '</a>' : '<a data-md-href="' + fact(attribute(m[3], 'href')) + '">';
      else if (tag === 'img' && attribute(m[3], 'src')) out += '<span data-md-img="' + fact(attribute(m[3], 'src')) + '" data-md-alt="' + fact(attribute(m[3], 'alt')) + '"></span>';
      else out += TAGS.includes(tag) ? '<' + m[1] + tag + (tag === 'details' && /\sopen\b/i.test(m[3]) ? ' open' : '') + '>' : escape(m[0]);
    }
    return out + html.slice(at).replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  /* What dress() has to know travels in data-md-*, written so that DOMPurify has no reason to take it away. */
  const fact = (s) => encodeURIComponent(String(s).replace(/[\ud800-\udbff](?![\udc00-\udfff])|(?<![\ud800-\udbff])[\udc00-\udfff]/g, '\ufffd')), told = (el, name) => decodeURIComponent(el.dataset[name] || '');
  const NAMED = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ' };
  const unescape = (s) => String(s || '').replace(/&(?:#(\d{1,7})|#x([\da-f]{1,6})|(amp|lt|gt|quot|apos|nbsp));/gi, (m, d, x, n) => { const c = d ? Number(d) : parseInt(x, 16); return n ? NAMED[n.toLowerCase()] : c > 0 && c < 0x110000 ? String.fromCodePoint(c) : m; });

  const MATHS = /\\[a-zA-Z]+|[\^_]|[=<>≠≈]/;
  let now = null;                                                     // the options, footnotes and mode of the text that is being read

  /* Two readers of marked: one for each kind of mode. What they make carries its facts in data-md-* for dress(). */
  const readers = new Map();
  function readerOf(mode, o) {
    const key = [!!mode.sloppy, !!(o.breaks === undefined ? mode.breaks : o.breaks)].join();
    if (readers.has(key)) return readers.get(key);
    const lib = global.marked, usual = lib.Tokenizer.prototype, wide = /[\p{Lo}\u3000-\u303f\uff00-\uffef]/u;
    const em = (self, raw, body, strong) => ({ type: strong ? 'strong' : 'em', raw, text: body, tokens: self.lexer.inlineTokens(body) });
    const tokenizer = {
      emStrong(src, masked, prev = '') {
        const token = usual.emStrong.call(this, src, masked, prev);
        if (token || src[0] !== '*') return token;
        // **重要：**内容 has no blank after its end, as Markdown wants; without blanks between words there is none to write.
        let m = src.match(/^(\*{1,3})(?=\S)([^*\n]*[^\s*])\1(?!\*)/);
        if (m && (wide.test(prev) || wide.test(src[m[0].length] || ''))) return em(this, m[0], m[2], m[1].length > 1);
        if (!mode.sloppy || /[\p{L}\p{N}]/u.test(prev)) return undefined;
        m = src.match(/^\*{1,3}([^\s*][^*\n]*)/) || src.match(/^\*[ \t]+([^*\n]*[^\s*])(?=[ \t]*\*(?!\*))/);
        if (!m || !/[\p{L}\p{N}]/u.test(m[1])) return undefined;
        const body = m[1].trimEnd(), end = src.slice(m[0].length).match(/^[ \t]*\*{1,3}/), ends = end && (m[1] === body || /^\*[ \t]/.test(src)), raw = ends ? m[0] + end[0] : m[0].slice(0, m[0].length - (m[1].length - body.length));
        return em(this, raw, body, /^\*\*/.test(src) && ends && end[0].trim().length > 1);
      },
      del(src, masked, prev) { return src.startsWith('~~') ? usual.del.call(this, src, masked, prev) : undefined; },
      url(src) { const cut = src.search(/[\s，。、；：！？）】」』》]/); return usual.url.call(this, cut > 0 ? src.slice(0, cut) : src); },
      html(src) { return BLOCK_HTML.test(src) ? usual.html.call(this, src) : undefined; }
    };
    if (mode.sloppy) { tokenizer.lheading = () => undefined; tokenizer.code = () => undefined; }
    const renderer = {
      html: (k) => (now.options.html === false ? escape(k.text) : formOnly(k.text)),
      code: (k) => '<pre data-md-code="' + fact(unescape(k.lang).trim()) + '"><code>' + escape(k.text) + '</code></pre>\n',
      em(k) { return '<em data-md-mark="' + (k.raw[0] === '_' ? '_' : '*') + '">' + this.parser.parseInline(k.tokens) + '</em>'; },
      link(k) { now.used.add(k.href); return '<a data-md-href="' + fact(unescape(k.href)) + '"' + (k.title ? ' data-md-title="' + fact(unescape(k.title)) + '"' : '') + '>' + this.parser.parseInline(k.tokens) + '</a>'; },
      image(k) { now.used.add(k.href); return '<span data-md-img="' + fact(unescape(k.href)) + '" data-md-alt="' + fact(unescape(k.text)) + '"' + (k.title ? ' data-md-title="' + fact(unescape(k.title)) + '"' : '') + '></span>'; },
      blockquote(k) {
        const m = k.tokens[0] && k.tokens[0].type === 'paragraph' && k.text.match(/^\s*\[!(note|tip|important|warning|caution|info|danger)\][+-]?[ \t]*([^\n]*)(?:\n([\s\S]*))?$/i);
        return m ? '<blockquote data-md-note="' + m[1].toLowerCase() + '" data-md-title="' + fact(m[2]) + '">' + this.parser.parse(reader.lexer(m[3] || '')) + '</blockquote>' : '<blockquote>' + this.parser.parse(k.tokens) + '</blockquote>';
      }
    };
    const maths = (k) => '<span data-md-math="' + fact(k.text) + '" data-md-raw="' + fact(k.raw.trim()) + '"' + (k.block ? ' data-md-block' : '') + (k.half ? ' data-md-half' : '') + '></span>';
    const extensions = [
      { name: 'mathsBlock', level: 'block', start: (s) => { const m = now.hasMaths && s.match(/\n {0,3}(?:\$\$|\\\[)/); return m ? m.index : undefined; }, renderer: maths,
        tokenizer(s) { const m = s.match(/^ {0,3}(?:\$\$([\s\S]{1,5000}?)\$\$|\\\[([\s\S]{1,5000}?)\\\])[ \t]*(?:\n|$)/), h = !m && now.open && mathsOf(now.options) && s.match(/^ {0,3}(?:\$\$|\\\[)(?![\s\S]*(?:\$\$|\\\]))[\s\S]*$/); if (h) return { type: 'mathsBlock', raw: h[0], text: h[0], block: true, half: true }; return m ? { type: 'mathsBlock', raw: m[0], text: (m[1] || m[2]).trim(), block: true } : undefined; } },
      { name: 'maths', level: 'inline', start: (s) => { const n = s.search(/\$|\\[([]/); return n < 0 ? undefined : n; }, renderer: maths,
        tokenizer(s) {
          const m = s.match(/^(?:\$\$([^$]{1,2000})\$\$|\\\(([\s\S]{1,2000}?)\\\)|\\\[([\s\S]{1,2000}?)\\\])/) || s.match(/^\$((?=\S)[^$\n]{0,300}[^\s$])\$(?!\d)/), h = !m && now.open && mathsOf(now.options) && s.match(/^\\[(\[](?![\s\S]*\\[)\]])[\s\S]*$/);
          if (h) return { type: 'maths', raw: h[0], text: h[0], half: true };
          return m && (m[2] || m[3] || MATHS.test(m[1])) ? { type: 'maths', raw: m[0], text: (m[1] || m[2] || m[3]).trim() } : undefined;                  // $5 and $10 are money
        } },
      { name: 'footnote', level: 'block', start: (s) => { const m = now.hasNotes && s.match(/\n {0,3}\[\^[^\]\s]+\]:/); return m ? m.index : undefined; }, renderer: () => '',
        tokenizer(s) { const m = s.match(/^ {0,3}\[\^([^\]\s]{1,64})\]:[ \t]*([^\n]*(?:\n(?:[ \t]*\n)*(?: {2,}|\t)[^\n]+)*)(?:\n|$)/); return m ? { type: 'footnote', raw: m[0], id: m[1], text: m[2] } : undefined; } },
      { name: 'footnoteMark', level: 'inline', start: (s) => { const n = s.indexOf('[^'); return n < 0 ? undefined : n; }, tokenizer(s) { const m = s.match(/^\[\^([^\]\s]{1,64})\]/); return m ? { type: 'footnoteMark', raw: m[0], id: m[1] } : undefined; },
        renderer(k) { const notes = now.notes; if (!notes.has(k.id)) return now.open ? '<sup>' + escape(k.id) + '</sup>' : escape(k.raw);      // its note may still come
          const n = notes.get(k.id); if (!n.place) n.place = ++now.count; return '<sup data-md-foot="' + n.place + '" data-md-title="' + fact(n.text.slice(0, 300)) + '"></sup>'; } },
      { name: 'embed', level: 'inline', start: (s) => { const all = now.embeds.map((e) => s.search(e.pattern)).filter((n) => n >= 0); return all.length ? Math.min(...all) : undefined; },
        tokenizer(s) { for (const [i, e] of now.embeds.entries()) { const m = s.match(e.pattern); if (m && m.index === 0 && m[0]) return { type: 'embed', raw: m[0], at: i }; } return undefined; },
        renderer: (k) => '<span data-md-embed="' + k.at + '" data-md-raw="' + fact(k.raw) + '"></span>' }
    ];
    const reader = new lib.Marked({ gfm: true, breaks: key.endsWith('true') }, { tokenizer, renderer, extensions });
    readers.set(key, reader); return reader;
  }

  /* read(text): the HTML of each block, not yet clean. */
  function read(text, mode, o, open) {
    const reader = readerOf(mode, o); now = { options: o, open, used: new Set(), notes: new Map(), count: 0, embeds: list(o.embeds), hasMaths: /\$\$|\\\[/.test(text), hasNotes: text.includes('[^') };
    const tokens = reader.lexer(text), out = [], notes = now.notes; let group = null, depth = 0;
    reader.walkTokens(tokens, (k) => { if (k.type !== 'footnote') return; const was = notes.get(k.id); if (was) was.text += '\n\n' + k.text; else notes.set(k.id, { text: k.text }); });
    tokens.forEach((k) => {
      if (k.type === 'space') return;
      if (k.type === 'def') { if (group === null) out.push({ def: k }); return; }
      // <details> and <table> with empty lines inside come as several blocks: they are one.
      if (k.type === 'html') depth = Math.max(0, depth + (k.text.match(/<(?:details|table)[\s>]/gi) || []).length - (k.text.match(/<\/(?:details|table)\s*>/gi) || []).length);
      const html = reader.parser([k]), code = k.type === 'code' && !group;
      if (group !== null) group += html; else if (depth) group = html; else if (html.trim()) out.push({ html, code });
      if (group !== null && !depth) { out.push({ html: group }); group = null; }
    });
    if (group !== null) out.push({ html: group });
    // [Answer]: 42 looks like the address of a link. When no link has it, it was something to read.
    const blocks = out.filter((b) => !b.def || !now.used.has(b.def.href)).map((b) => (b.def ? { html: '<p>' + escape(b.def.raw.trim()).replace(/\n/g, '<br>') + '</p>' } : b));
    if (notes.size) {
      const all = [...notes.values()], items = []; let next = now.count; all.forEach((n) => { if (!n.place) n.place = ++next; });
      all.sort((a, b) => a.place - b.place).forEach((n) => items.push('<li>' + reader.parser(reader.lexer(n.text.replace(/\n[ \t]+/g, '\n'))) + '</li>'));
      blocks.push({ html: '<div data-md-notes><hr><ol>' + items.join('') + '</ol></div>' });
    }
    return blocks;
  }

  /* ==== clean ========================================================================================= */

  const RULES = { ALLOWED_TAGS: [...TAGS, 'a', 'span', 'pre', 'code', 'input'], ALLOWED_ATTR: ['title', 'start', 'type', 'checked', 'disabled', 'align', 'open'], ALLOW_ARIA_ATTR: false, RETURN_DOM_FRAGMENT: true };
  /* The cleaned HTML as elements. They hold no address and load nothing: dress() decides about both. */
  const clean = (html) => global.DOMPurify.sanitize(html, RULES);
  const cleanColours = (html) => global.DOMPurify.sanitize(html, { ALLOWED_TAGS: ['span'], ALLOWED_ATTR: ['class'], ALLOW_DATA_ATTR: false, ALLOW_ARIA_ATTR: false, RETURN_DOM_FRAGMENT: true });
  const cleanMaths = (html) => global.DOMPurify.sanitize(html, { USE_PROFILES: { mathMl: true, html: true }, FORBID_TAGS: ['img', 'video', 'audio', 'form', 'input', 'button', 'style'], RETURN_DOM_FRAGMENT: true });

  /* ==== dress ========================================================================================= */

  const NOTES = { note: ['info', 'info'], info: ['info', 'info'], tip: ['success', 'sparkles'], important: ['info', 'circle-check'], warning: ['warning', 'triangle-alert'], caution: ['danger', 'shield-alert'], danger: ['danger', 'shield-alert'] };
  const VIDEO = /\.(?:mp4|webm|mov|m4v|ogv|mkv)(?:[?#]|$)/i, SOUND = /\.(?:mp3|wav|ogg|oga|opus|m4a|flac|aac)(?:[?#]|$)/i, PROSE = /^(?:|text|txt|plain|plaintext|markdown|md)$/i, LONG = 40;
  const button = (act, word, icon, more) => node('button', Object.assign({ class: 'ui-codeblock__button', type: 'button', 'data-md-do': act, 'data-ui-copy': 'off', 'aria-label': t(word), title: t(word) }, more), UI.icon(icon));

  /* Where a link may go. The app's `link` is asked first: another address, false for none, or nothing to leave it. */
  function address(href, o, media) {
    let url = String(href || '').trim();
    if (o.link && !media) { const said = o.link(url); if (said === false) return ''; if (typeof said === 'string') return UI.safeUrl(said) ? said : ''; }
    if (media && /^data:(?:image|video|audio)\//i.test(url)) return url;
    if (media && typeof o.media === 'function') { url = o.media(url); if (!url) return ''; return UI.safeUrl(url) || /^data:image\/svg/i.test(url) ? url : ''; }
    return (media ? /^(?:https?:\/\/|blob:)/i : /^(?:https?:\/\/|mailto:|tel:)/i).test(url) && UI.safeUrl(url) ? url : '';
  }
  const hostOf = (url) => { try { return new global.URL(url).hostname.replace(/^www\./, ''); } catch (e) { return ''; } };

  function dressLink(a, o) {
    const from = told(a, 'mdHref'), url = address(from, o), said = a.textContent.trim(); a.removeAttribute('data-md-href'); if (a.dataset.mdTitle) { a.title = told(a, 'mdTitle'); a.removeAttribute('data-md-title'); }
    if (!url) { a.replaceWith(node('span', { class: 'ui-md-nolink', title: from || null }, ...a.childNodes)); return; }
    a.setAttribute('href', url); a.target = '_blank'; a.rel = 'noopener noreferrer nofollow';
    if (!a.title && said !== url) a.title = url;
    // The words name one place and the address is another: say so.
    const named = said.match(/^(?:https?:\/\/)?(?:www\.)?([\p{L}\p{N}-]+(?:\.[\p{L}\p{N}-]+)*\.[\p{L}]{2,})(?:[/:?#]\S*)?$/u), real = hostOf(url);
    if (named && real && named[1].toLowerCase() !== real) a.append(node('span', { class: 'ui-md-host', text: ' (' + real + ')' }));
  }

  function dressMedia(el, o) {
    const from = told(el, 'mdImg'), alt = told(el, 'mdAlt'), title = told(el, 'mdTitle') || null, url = address(from, o, true), words = alt || from.replace(/^data:.*$/i, t('viewerPicture'));
    const show = url && (/^(?:data|blob):/i.test(url) || (typeof o.images === 'function' ? o.images(url) : o.images));
    if (!url) { el.replaceWith(node('span', { class: 'ui-md-nolink', title: from.slice(0, 300), text: words })); return; }
    const kind = SOUND.test(url) || /^data:audio/i.test(url) ? 'audio' : VIDEO.test(url) || /^data:video/i.test(url) ? 'video' : 'img';
    if (!show && o.link && o.link(url) === false) { el.replaceWith(node('span', { class: 'ui-md-nolink', title: url, text: words })); return; }
    if (!show) { el.replaceWith(node('a', { class: 'ui-md-link', href: url, target: '_blank', rel: 'noopener noreferrer nofollow', title: url }, UI.icon('image'), ' ' + words)); return; }
    if (kind === 'audio') { const a = node('audio', { controls: true, preload: 'none', title: alt || null }); a.setAttribute('src', url); el.replaceWith(a); return; }
    const item = node(kind, kind === 'img' ? { alt, loading: 'lazy', decoding: 'async', referrerpolicy: 'no-referrer', title } : { preload: 'metadata', muted: true, playsinline: true, 'aria-label': alt || null }); item.setAttribute('src', url);
    const a = node('a', { class: 'ui-md-media', target: '_blank', rel: 'noopener noreferrer', 'data-ui-view': o.album || 'ui-md', 'aria-label': alt || t(kind === 'img' ? 'viewerPicture' : 'viewerPlay') }, item, kind === 'video' && node('span', { class: 'ui-md-play', 'aria-hidden': 'true' }, UI.icon('play'))); a.setAttribute('href', url);
    el.replaceWith(a);
  }

  const coloured = new Map();
  function colour(code, lang, o, open) {
    if (o.highlight) { if (open) return; try { o.highlight(code, lang); } catch (e) { global.console.error('markdown: highlight', e); } return; }
    const lib = global.hljs; if (!lib || o.highlight === false || !lang || !lib.getLanguage(lang)) return;
    const text = code.textContent, key = lang + '\n' + text; let html = coloured.get(key);
    if (html === undefined) { try { html = lib.highlight(text, { language: lang, ignoreIllegals: true }).value; } catch (e) { html = ''; } if (!open) { if (coloured.size > 60) coloured.delete(coloured.keys().next().value); coloured.set(key, html); } }
    if (html) code.replaceChildren(cleanColours(html));
  }

  function dressCode(pre, o, open) {
    const line = told(pre, 'mdCode'), lang = line.split(/[\s{:,]/)[0].replace(/[^\p{L}\p{N}_+#.-]/gu, ''), code = pre.querySelector('code'), lines = code.textContent.split('\n').length, art = /[\u2500-\u259f\u2800-\u28ff]/.test(code.textContent), wrap = PROSE.test(lang) && !art;
    // A block the app draws itself, such as ```chart.
    if (!open && o.fences && has(o.fences, lang)) { let made = null; try { made = o.fences[lang](code.textContent); } catch (e) { global.console.error('markdown: fence ' + lang, e); } if (made && made.nodeType === 1) { made.setAttribute('data-md-made', ''); pre.replaceWith(made); return; } }
    if (!open && mathsOf(o) && /^(?:math|latex|tex|asciimath)$/i.test(lang)) { const m = node('div', { 'data-md-math': fact(code.textContent.trim()), 'data-md-raw': fact(code.textContent.trim()), 'data-md-block': true }); pre.replaceWith(m); dressMaths(m, o); return; }
    pre.removeAttribute('data-md-code'); pre.dir = 'ltr'; if (art) pre.dataset.mdArt = ''; if (lang) code.className = 'language-' + lang;
    colour(code, lang.toLowerCase(), o, open);
    const copy = node('button', { class: 'ui-codeblock__button', type: 'button' }), fig = node('figure', { class: 'ui-codeblock', 'data-md-wrap': wrap }, node('figcaption', { class: 'ui-codeblock__bar' }, node('span', { class: /^\S*$/.test(line) ? null : 'ui-md-said', text: line }), node('span', { class: 'ui-md-acts' }, button('wrap', 'mdWrap', 'columns', { 'aria-pressed': String(wrap) }), copy)));
    pre.replaceWith(fig); fig.append(pre);
    if (lines > LONG && !open) { fig.dataset.mdFold = 'shut'; fig.append(node('button', { class: 'ui-md-more', type: 'button', 'data-md-do': 'fold', 'aria-expanded': 'false', text: t('mdAllLines', null, { n: UI.formatNumber(lines) }) })); }
  }

  function dressTable(table) {
    const box = node('div', { class: 'ui-table-wrap', dir: 'auto' }); table.replaceWith(box); box.append(table); table.className = 'ui-table';
    table.querySelectorAll('[align]').forEach((c) => { c.dataset.mdSide = { center: 'center', right: 'end' }[c.getAttribute('align')] || 'start'; c.removeAttribute('align'); });
    const body = table.tBodies[0];
    if (table.tHead && table.tHead.rows[0].cells.length > 1) [...table.tHead.rows[0].cells].forEach((th) => th.append(node('span', { class: 'ui-md-grip', 'aria-hidden': 'true' })));
    if (body && body.rows.length > 1 && table.tHead) [...table.tHead.rows[0].cells].forEach((th) => { if (!th.textContent.trim() || th.querySelector('a, button')) return; const b = node('button', { class: 'ui-table__sort', type: 'button', 'data-md-do': 'sort' }, ...[...th.childNodes].filter((n) => n.nodeType !== 1 || !n.matches('.ui-md-grip')), UI.icon('arrow-up-down', { className: 'ui-table__sort-icon' })); th.prepend(b); });
  }

  function dressNote(q) {
    const kind = q.dataset.mdNote, [look, icon] = NOTES[kind];
    q.replaceWith(node('div', { class: 'ui-callout ui-callout--' + look, role: 'note' }, UI.icon(icon), node('div', null, node('strong', { class: 'ui-callout__title', text: told(q, 'mdTitle') || t('md' + kind[0].toUpperCase() + kind.slice(1)) }), ...q.childNodes)));
  }

  /* Who draws formulas: the app's own function, else the part maths when it is there; maths: false for neither. */
  const mathsOf = (o) => o.maths || (o.maths !== false && UI.maths ? UI.maths.element : null);
  function dressMaths(el, o) {
    const tex = told(el, 'mdMath'), block = el.hasAttribute('data-md-block'), raw = told(el, 'mdRaw'), draws = mathsOf(o); let made = null;
    // Not all of it is there yet: as it is written, in its place, until it can be drawn.
    if (el.hasAttribute('data-md-half')) { el.replaceWith(node(block ? 'div' : 'span', { class: 'ui-md-maths', 'data-md-half': true }, node('code', { dir: 'ltr', text: raw }))); return; }
    if (draws) { try { made = draws === o.maths ? draws(tex, block) : draws(tex, block, { raw, meanwhile: signs(tex, raw), undrawn: o.undrawn }); } catch (e) { global.console.error('markdown: maths', e); } if (typeof made === 'string') made = cleanMaths(made); }
    if (!made) made = signs(tex, raw);
    el.replaceWith(node(block ? 'div' : 'span', { class: 'ui-md-maths', title: made.nodeType && made.matches && made.matches('.ui-maths') ? null : raw }, made));
  }
  function signs(tex, raw) { const s = symbols(tex); return /\\[a-z]/i.test(s) ? node('code', { text: raw }) : s.split(/([\u0002\u0003][^\u0004]*\u0004)/).map((x) => (x[0] === '\u0002' ? node('sup', { text: x.slice(1, -1) }) : x[0] === '\u0003' ? node('sub', { text: x.slice(1, -1) }) : x)); }

  function dressEmbed(el, o) {
    const e = list(o.embeds)[Number(el.dataset.mdEmbed)], raw = told(el, 'mdRaw'); let made = null;
    try { made = e.render(raw.match(e.pattern)); } catch (err) { global.console.error('markdown: embed', err); }
    if (made && made.nodeType === 1) made.setAttribute('data-md-made', '');
    el.replaceWith(made === null || made === undefined ? raw : made);
  }

  /* dress(blocks): everything a reader can use. `open`: this block is still growing. */
  function dress(root, o, open) {
    const each = (sel, f) => root.querySelectorAll(sel).forEach((el) => { if (!el.closest('[data-md-made]')) f(el, o, open); });               // what the app made stays as it is
    each('[data-md-embed]', dressEmbed); each('[data-md-math]', dressMaths); each('[data-md-img]', dressMedia); each('a[data-md-href]', dressLink); each('a:not([href])', (a) => a.replaceWith(...a.childNodes));
    each('[data-md-note]', dressNote); each('pre[data-md-code]', dressCode); each('table', dressTable);
    root.querySelectorAll('code').forEach((c) => { const url = c.textContent; if (/^https?:\/\/\S+$/.test(url) && !c.closest('pre, a')) { const a = node('a', { 'data-md-href': fact(url) }); c.replaceWith(a); a.append(c); dressLink(a, o); } });
    each('input', (i) => { i.className = 'ui-checkbox ui-md-check'; i.disabled = false; i.tabIndex = -1; i.setAttribute('aria-disabled', 'true'); i.setAttribute('aria-label', t(i.checked ? 'mdDone' : 'mdNotDone')); const li = i.closest('li'); if (li) li.classList.add('ui-md-task'); });
    each('[data-md-foot]', (s) => { const n = s.dataset.mdFoot, title = told(s, 'mdTitle').replace(/[*_`]+|\]\([^)]*\)|\[/g, ''); s.removeAttribute('data-md-foot'); s.removeAttribute('data-md-title'); s.append(node('button', { class: 'ui-md-foot', type: 'button', 'data-md-do': 'foot', 'data-md-to': n, 'aria-label': t('mdFoot', null, { n }), title, text: n })); });
    each('[data-md-notes]', (s) => { s.removeAttribute('data-md-notes'); s.className = 'ui-md-feet'; s.querySelectorAll(':scope > ol > li').forEach((li, i) => { li.tabIndex = -1; (li.lastElementChild || li).append(' ', node('button', { class: 'ui-md-foot', type: 'button', 'data-md-do': 'back', 'data-md-to': i + 1, 'aria-label': t('mdBack') }, UI.icon('undo-2'))); }); });
    // Each paragraph runs in the direction of its own words.
    each('p, li, h1, h2, h3, h4, h5, h6, blockquote, td, th, summary, .ui-callout, .ui-md-feet', (el) => { if (!el.dir) el.dir = 'auto'; });
    return root;
  }

  /* Formulas without a formula engine: what has a sign of its own is shown with it. */
  const SIGNS = Object.fromEntries(('alpha α beta β gamma γ delta δ epsilon ε varepsilon ε zeta ζ eta η theta θ vartheta ϑ iota ι kappa κ lambda λ mu μ nu ν xi ξ pi π rho ρ sigma σ tau τ upsilon υ phi φ varphi φ chi χ psi ψ omega ω ' +
    'Gamma Γ Delta Δ Theta Θ Lambda Λ Xi Ξ Pi Π Sigma Σ Upsilon Υ Phi Φ Psi Ψ Omega Ω times × div ÷ pm ± mp ∓ cdot · ast ∗ star ⋆ circ ∘ approx ≈ sim ∼ simeq ≃ cong ≅ equiv ≡ propto ∝ neq ≠ ne ≠ leq ≤ le ≤ geq ≥ ge ≥ ll ≪ gg ≫ ' +
    'infty ∞ partial ∂ nabla ∇ sum ∑ prod ∏ int ∫ sqrt √ angle ∠ perp ⊥ parallel ∥ degree ° rightarrow → to → longrightarrow ⟶ leftarrow ← gets ← leftrightarrow ↔ Rightarrow ⇒ implies ⇒ Leftarrow ⇐ Leftrightarrow ⇔ iff ⇔ uparrow ↑ downarrow ↓ mapsto ↦ ' +
    'in ∈ notin ∉ ni ∋ subset ⊂ subseteq ⊆ supset ⊃ supseteq ⊇ cup ∪ cap ∩ emptyset ∅ varnothing ∅ forall ∀ exists ∃ nexists ∄ neg ¬ land ∧ lor ∨ wedge ∧ vee ∨ therefore ∴ because ∵ ldots … dots … cdots ⋯ hbar ℏ ell ℓ Re ℜ Im ℑ').split(' ').reduce((a, s, i, all) => (i % 2 ? a : [...a, [s, all[i + 1]]]), []));   // forgeui: allow-icons
  const row = (from, to) => Object.fromEntries([...from].map((c, i) => [c, [...to][i]]));
  const HIGH = row('0123456789+-=()ni', '⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ'), LOW = row('0123456789+-=()aeoxhklmnpst', '₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜ');
  function symbols(tex) {
    const atom = (s) => (/^[\w.]+$/.test(s.trim()) ? s.trim() : '(' + s.trim() + ')'), script = (table, sign) => (m, group, one) => { const s = [...(group === undefined ? one : group)]; return s.every((c) => has(table, c)) ? s.map((c) => table[c]).join('') : (sign === '^' ? '\u0002' : '\u0003') + s.join('') + '\u0004'; };
    return tex.replace(/\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}/g, (m, a, b) => atom(a) + '/' + atom(b)).replace(/\\(?:text|mathrm|mathbf|mathit|mathbb|operatorname)\s*\{([^{}]*)\}/g, '$1').replace(/\\(?:left|right|displaystyle)(?![a-zA-Z])/g, '')
      .replace(/\\(?:quad|qquad|[,;:! ])/g, ' ').replace(/\\([a-zA-Z]+)/g, (m, w) => (has(SIGNS, w) ? SIGNS[w] : m)).replace(/\\([%&_$#])/g, '$1').replace(/\^(?:\{([^{}]*)\}|([^\s\\{}]))/g, script(HIGH, '^')).replace(/_(?:\{([^{}]*)\}|([^\s\\{}]))/g, script(LOW, '_'))
      .replace(/\\([{}])|[{}]/g, '$1').replace(/[ \t]{2,}/g, ' ').trim();
  }

  /* ==== mark: the rules of the mode, on the finished elements ========================================= */

  const APART = 'p, li, td, th, blockquote, div, summary, details, figure, ul, ol, dl, dt, dd, table, thead, tbody, tr, h1, h2, h3, h4, h5, h6, hr';
  const SHUT = 'code, pre, kbd, button, svg, audio, video, .ui-md-media, .ui-md-maths, .ui-md-host, [data-md-made], .ui-codeblock';

  /* The lines of a block, each with its text and the text nodes that make it. What a rule must not look into counts as one sign. */
  function linesOf(root, wanted) {
    const lines = []; let line = null;
    const start = (block) => { if (!line || line.text || line.block !== block) { line = { block, text: '', parts: [], made: [] }; lines.push(line); } };
    (function walk(el, block) {
      el.childNodes.forEach((n) => {
        if (n.nodeType === 3) { line.parts.push({ node: n, from: line.text.length }); line.text += n.data; return; }
        if (n.nodeType !== 1) return;
        if (n.matches('br')) { start(block); return; }
        const apart = n.matches(APART), from = line.text.length, began = line;
        if (n.matches(SHUT)) line.text += '\ufffc'; else if (apart) { start(n); walk(n, n); start(block); } else walk(n, block);
        if (!apart && wanted && n.matches(wanted)) line.made.push({ el: n, from: began === line ? from : 0, to: line.text.length });
      });
    })((start(root), root), root);
    return lines.filter((l) => l.text.trim());
  }

  const LETTER = /[\p{Ll}\p{Lu}\p{Lt}\p{N}]/u;
  /* Where the pairs of a rule are in a line: [from, to, marks at the start, marks at the end]. `carried` is a pair that began before this
     line. `left` is the pair that is still open at its end, `ended` says whether the carried one found its end here. */
  function pairsIn(s, r, carried) {
    const out = [], free = r.edges === 'any'; let i = 0, open = carried ? { from: 0, pair: carried, size: 0, depth: 1 } : null, ended = false;
    const inches = (at) => s[at] === '"' && /\d['’′]\d{1,2}$/.test(s.slice(Math.max(0, at - 5), at));                           // 6'2" is a height
    const begins = (p, at) => { const next = s[at + p.open.length]; return next !== undefined && !inches(at) && (!p.same || (/\S/.test(next) && (free || r.edges === 'begin' || !LETTER.test(s[at - 1] || '')))); };
    const ends = (e, p, at) => !inches(at) && (p.same ? /\S/.test(s[at - 1] || ' ') && (free || !LETTER.test(s[at + e.length] || '')) : e === p.ends[0] || s.lastIndexOf(p.ends[0]) < at);   // “a "b" c” ends at ”
    const shut = (to, size) => { const body = s.slice(open.from + open.size, to - size); if (body.trim() && !(r.solid && /\s/.test(body))) out.push([open.from, to, open.size, size]); if (carried && !open.size && size) ended = true; open = null; };
    while (i < s.length) {
      if (open) {
        const p = open.pair, e = p.ends.find((q) => s.startsWith(q, i));
        if (e && i > open.from && ends(e, p, i)) { i += e.length; if (!--open.depth) shut(i, e.length); continue; }
        if (!(s.startsWith(p.open, i) && begins(p, i) && i > open.from)) { i++; continue; }
        // It begins once more. Brackets go deeper; a quote was simply never closed.
        if (!p.same && !(r.loose && p.open.length === 1)) { open.depth++; i += p.open.length; continue; }
        if (r.loose) shut(i, 0); else open = null;
      }
      const pair = r.pairs.find((p) => s.startsWith(p.open, i) && begins(p, i));
      if (pair) { open = { from: i, pair, size: pair.open.length, depth: 1 }; i += pair.open.length; } else i++;
    }
    const left = open && open.pair;
    if (open && (r.loose || !open.size)) shut(s.length, 0);
    return { found: out, left, ended };
  }

  function find(line, r, ctx) {
    if (r.pairs) {
      // Speech may go on in the next line of its paragraph, when it does end there.
      const before = r.across ? ctx.carry && ctx.carry.r === r && ctx.carry.pair : r.loose && ctx.speech.get(r); let got = before ? pairsIn(line.text, r, before) : null;
      if (!got || (!r.across && !got.ended)) got = pairsIn(line.text, r);
      if (r.across) { ctx.carry = got.left ? { r, pair: got.left } : null; if (got.left && !r.loose && ctx.goes) got.found.push([line.text.lastIndexOf(got.left.open), line.text.length, got.left.open.length, 0]); } else ctx.speech.set(r, got.left);
      return got.found;
    }
    if (r.tag) return line.made.filter((m) => m.el.matches(r.tag) && (!r.mark || m.el.dataset.mdMark === r.mark)).map((m) => [m.from, m.to, 0, 0, m.el]);
    const out = [], began = Date.now();
    for (const m of line.text.matchAll(r.find)) {
      if (m[0]) out.push([m.index, m.index + m[0].length, 0, 0]);
      if (Date.now() - began > 200) { ctx.off.add(r); ctx.problem({ rule: r, name: r.name || '', message: 'its pattern takes too long; the rule is off now' }); break; }
    }
    return out;
  }

  /* Puts text from..to of a line into an element of its own, piece by piece where other elements are in between. */
  function wrap(line, from, to, make) {
    for (let i = 0; i < line.parts.length; i++) {
      const p = line.parts[i], end = p.from + p.node.length;
      if (end <= from || p.from >= to || !p.node.length) continue;
      if (p.from < from) { line.parts.splice(i + 1, 0, { node: p.node.splitText(from - p.from), from }); continue; }
      if (end > to) line.parts.splice(i + 1, 0, { node: p.node.splitText(to - p.from), from: to });
      const el = make(); p.node.replaceWith(el); el.append(p.node);
    }
  }
  function look(el, r, voice, o) {
    if (r.style && !STYLES[r.style]) el.classList.add('ui-md-' + r.style);
    if (r.class) el.classList.add(...r.class.trim().split(/\s+/));
    if (r.color) { el.classList.add('ui-md-own'); el.style.setProperty('--ui-md-color', asColor(r.color)); }
    const c = voice && o.voices && has(o.voices, voice) && String(o.voices[voice]);
    if (voice && (r.style === 'speech' || r.voice)) { el.dataset.uiVoice = voice; if (c && isColor(c)) el.style.setProperty('--ui-voice', asColor(c)); }
    return el;
  }

  const lettersOf = (s) => s.replace(/[^\p{L}\p{N}]/gu, '');
  /* mark(root): applies the rules. `carry` is a rule that began in the block before; what is still open at the end is returned. */
  function mark(root, mode, o, carry, problem, off, goes) {
    const rules = mode.rules.filter((r) => !off.has(r)), ctx = { carry, problem, off, goes, speech: new Map() }, wanted = [...new Set(rules.map((r) => r.tag).filter(Boolean))].join(', ');
    let voice = '', block = null;
    if (rules.length) linesOf(root, wanted).forEach((line) => {
      const got = [], shut = [], inside = (x, style) => got.some((g) => g.r.style === style && g.at[0] <= x[0] && g.at[1] >= x[1]), own = line.block;
      if (own !== block) { block = own; voice = ''; ctx.speech.clear(); }
      rules.forEach((r) => find(line, r, ctx).forEach((x) => {
        const s = line.text.slice(x[0], x[1]);
        if (shut.some((q) => q[0] <= x[0] && q[1] >= x[1]) || (r.inside && !inside(x, r.inside)) || (r.outside && inside(x, r.outside))) return;
        if (r.match && !r.match.test(x[4] ? x[4].textContent : s)) return;
        if (r.phrase && !/\s/.test(s.trim()) && /[\p{L}\p{N},;]\s*$/u.test(line.text.slice(0, x[0])) && /^\s*[\p{L}\p{N},;.!?]/u.test(line.text.slice(x[1]))) return;
        if (r.voice) voice = s.replace(/\([^()]*\)|[:：]/g, '').trim();
        got.push({ r, at: x, voice }); if (r.alone) shut.push(x);
      }));
      // The long ones first, so that a short one lies inside it and its look wins.
      got.sort((a, b) => (b.at[1] - b.at[0]) - (a.at[1] - a.at[0])).forEach(({ r, at, voice: v }) => {
        if (at[4]) look(at[4], r, v, o); else if (r.block && own !== root && line.text.trim() === own.textContent.trim()) look(own, r, v, o); else { let label = at[2] ? r.label : ''; wrap(line, at[0], at[1], () => { const el = look(doc.createElement(STYLES[r.style] || 'span'), r, v, o); if (label) el.dataset.mdLabel = label; label = ''; return el; }); }
        // A whole paragraph of one kind has a look of its own.
        if (own.localName === 'p' && lettersOf(at[4] ? at[4].textContent : line.text.slice(at[0], at[1])) === lettersOf(own.textContent)) own.dataset.mdWhole = r.style || '';
      });
      // The marks that are not to be seen, or not as they were typed, from the end to the start so that the places before them stay right.
      const cuts = got.filter((g) => g.r.hide || g.r.curly).flatMap(({ r, at }) => [[at[0], at[0] + at[2], '“'], [at[1] - at[3], at[1], '”']].map(([a, b, mark]) => [a, b, r.hide ? '' : line.text.slice(a, b) === '"' ? mark : line.text.slice(a, b)])).sort((a, b) => b[0] - a[0]);
      line.parts.forEach((p, i) => { p.size = (i + 1 < line.parts.length ? Math.min(line.parts[i + 1].from, p.from + p.node.length) : p.from + p.node.length) - p.from; });
      let k = line.parts.length - 1;
      cuts.forEach(([from, to, put]) => {
        while (k > 0 && line.parts[k].from >= to) k--;
        for (let q = k; q >= 0 && line.parts[q].from + line.parts[q].size > from; q--) { const p = line.parts[q], a = Math.max(0, from - p.from), b = Math.min(p.size, to - p.from); if (b > a) p.node.replaceData(a, b - a, put); }
      });
    });
    return ctx.carry;
  }

  /* ==== patch ========================================================================================= */

  /* What the reader has done to a block (opened, wrapped, unfolded) stays when it grows. */
  const THEIRS = ['data-md-fold', 'data-md-wrap', 'aria-pressed', 'aria-expanded'], touched = new WeakSet();
  const theirs = (el, name) => (name === 'open' && el.localName === 'details') || (THEIRS.includes(name) && touched.has(el));
  function patch(old, fresh) {                                         // gives back the one that is on the page afterwards
    if (old.nodeType === 3 && fresh.nodeType === 3) { if (old.data !== fresh.data) { if (fresh.data.startsWith(old.data)) old.appendData(fresh.data.slice(old.data.length)); else old.data = fresh.data; } return old; }
    if (old.nodeType !== 1 || old.nodeName !== fresh.nodeName || fresh.hasAttribute('data-md-made')) { if (old.isEqualNode(fresh)) return old; old.replaceWith(fresh); return fresh; }
    [...old.attributes].forEach((a) => { if (!fresh.hasAttribute(a.name) && !theirs(old, a.name)) old.removeAttribute(a.name); });
    [...fresh.attributes].forEach((a) => { if (old.getAttribute(a.name) !== a.value && !theirs(old, a.name)) { if (a.name === 'style') old.style.cssText = a.value; else old.setAttribute(a.name, a.value); } });          // a strict page refuses a style as an attribute
    const a = [...old.childNodes], b = [...fresh.childNodes];
    b.forEach((n, i) => { if (a[i]) patch(a[i], n); else old.append(n); });
    a.slice(b.length).forEach((n) => n.remove());
    return old;
  }

  /* ==== One piece of answer =========================================================================== */

  /* writer(el): draw(text, open) puts a text into el. Blocks whose HTML did not change are not touched. */
  function writer(el, get) {
    let had = []; const off = new Set();                             // rules that took too long in this text
    const plain = (text) => { had = []; el.replaceChildren(node('p', { class: 'ui-md-plain', dir: 'auto', text })); };
    return {
      el,
      forget() { had = []; el.replaceChildren(); },
      draw(text, open) {
        const { mode, o, problem } = get();
        el.classList.add('ui-markdown'); el.classList.toggle('ui-md', true); el.dataset.uiMode = mode.look || mode.name;
        if (!markdown.ready()) { global.console.error('ui-markdown.js: load marked and DOMPurify before it (vendor/marked, vendor/dompurify); the text is shown without its form'); plain(text); return; }
        let blocks;
        try { let s = repair(text, mode); if (open) s = finish(s); blocks = read(s, mode, o, open); } catch (e) { global.console.error('markdown: this text could not be read; it is shown as it is', e); plain(text); return; }
        let carry = null;
        const next = blocks.map((b, i) => {
          const growing = open && i === blocks.length - 1, key = b.html + (growing && b.code ? '\n+' : '') + (carry ? '\n' + carry.pair.open : ''), old = had[i];
          const build = (goes) => {
            const one = { key, els: [], goes, growing };
            try { const part = dress(clean(b.html), o, growing); one.left = mark(part, mode, o, carry, problem, off, goes); UI.init(part); one.els = [...part.childNodes].filter((n) => n.nodeType === 1 || n.data.trim()); } catch (e) { global.console.error('markdown: a block', e); one.els = [node('p', { class: 'ui-md-plain', text: clean(b.html).textContent.trim() })]; }
            return one;
          };
          let made = old && old.key === key ? old : null;
          if (!made) made = build(false);
          // A rule that runs over paragraphs goes on only when its end does come.
          const left = made.left, goes = !!left && blocks.slice(i + 1).some((later) => left.pair.ends.some((e) => later.html.includes(e)));
          if (goes !== made.goes) made = build(goes);
          carry = goes ? left : null;
          return made;
        });
        let before = null;
        next.forEach((b, i) => {
          const old = had[i] && had[i] !== b ? had[i].els : [];
          b.els = b.els.map((n, k) => { const live = old[k] ? patch(old[k], n) : n; if (live.parentNode !== el) { if (before) before.after(live); else el.prepend(live); } before = live; return live; });
          old.slice(b.els.length).forEach((n) => n.remove());
          // Code that was watched as it came in stays in sight; only stored code starts folded.
          if (had[i] && had[i].growing && b.els[0] && b.els[0].dataset.mdFold === 'shut') DO.fold(b.els[0].querySelector('.ui-md-more'), true);
        });
        had.slice(next.length).forEach((b) => b.els.forEach((n) => n.remove()));
        had = next;
        el.toggleAttribute('data-ui-spoken', !!el.querySelector('.ui-md-speech'));
      }
    };
  }

  /* ==== The whole message ============================================================================= */

  const quoted = (s) => s.trim().split('\n').map((l) => ('> ' + l).trimEnd()).join('\n');
  const plainOf = (root) => { let out = ''; (function walk(n) { n.childNodes.forEach((c) => { if (c.nodeType === 3) { if (!/^\s*\n\s*$/.test(c.data) || c.parentElement.closest('pre')) out += c.data; return; } if (c.nodeType !== 1 || c.matches('button:not(.ui-table__sort), svg, .ui-think, .ui-md-tool, .ui-md-host, .ui-codeblock__bar')) return; if (c.matches('br')) { out += '\n'; return; } if (c.matches('.ui-maths')) { out += UI.maths.source(c); return; } if (c.matches('li') && !c.matches('.ui-md-task')) out += '- '; walk(c); if (c.matches('td, th')) out += '\t'; else if (c.matches(APART) && !/\n$/.test(out)) out += '\n'; if (c.matches('p, pre, table, h1, h2, h3, h4, h5, h6') && !c.closest('li, td, th')) out += '\n'; }); })(root); return out.replace(/\t\n/g, '\n').replace(/\n{3,}/g, '\n\n').trim(); };

  /* markdown(el, options): a message in el. docs/parts/markdown.md lists the options and what comes back. */
  function markdown(el, options = {}) {
    let o = Object.assign({}, options), mode, parts = [], open = false, ended = 'done', stats = [], shown = [], frame = 0, cost = 0, last = 0, source = null, marks = null;
    const problem = (p) => { if (o.onProblem) o.onProblem(p); el.dispatchEvent(new global.CustomEvent('ui-markdown-problem', { bubbles: true, detail: p })); };
    const pick = () => { mode = readMode(o.mode, problem); }, state = () => ({ mode, o, problem });
    const thinks = { mode: readMode('standard'), o: Object.assign({}, options, { images: false, embeds: [] }), problem };
    el.classList.add('ui-message-text'); pick();

    /* The pieces of the message: what the app says is thinking, and what the marks in the text say. */
    function pieces() {
      const out = parts.flatMap((p, i) => { const more = open && i === parts.length - 1; return p.kind === 'text' ? splitThinking(p.text, more) : [Object.assign({}, p, { closed: p.kind === 'tool' ? p.closed : i < parts.length - 1 || (!open && ended === 'done') })]; });
      // Some servers send the thinking both in its own field and inside the text.
      return out.filter((p, i) => !(p.kind === 'thinking' && i && out[i - 1].kind === 'thinking' && out[i - 1].text.trim() === p.text.trim()));
    }
    const splitThinking = (text, more) => (o.thinking === 'text' ? [{ kind: 'text', text, closed: !more }] : UI.splitThinking(text, { open: more, markers: o.markers, onProblem: problem }));

    function make(kind) {
      if (kind === 'text') { const w = writer(node('div'), state); return { kind, el: w.el, set: (p, more) => w.draw(p.text, more), forget: w.forget }; }
      if (kind === 'tool') { const w = toolBlock(); return { kind, el: w.el, set: w.set, forget() {} }; }
      const pens = new WeakMap(), box = UI.thinkingBox({ open: o.thinking === 'open', whole: o.whole, write: (body, text, live) => { if (!pens.has(body)) { const w = writer(node('div'), () => thinks); body.append(w.el); pens.set(body, w); } pens.get(body).draw(text, live); } });
      return { kind, el: box.el, set: box.set, forget: box.say, end: box.destroy };
    }

    function draw() {
      frame = 0; const began = global.performance.now(); let list = pieces(), nth = 0;
      if (o.thinking === 'hidden') list = list.filter((p) => p.kind !== 'thinking');
      const answered = list.some((p) => p.kind === 'text' && p.text.trim());
      list.forEach((p, i) => {
        const more = open && i === list.length - 1; let s = shown[i];
        if (!s || s.kind !== p.kind) { const fresh = make(p.kind); if (s) { s.el.replaceWith(fresh.el); if (s.end) s.end(); } else if (i) shown[i - 1].el.after(fresh.el); else el.prepend(fresh.el); shown[i] = s = fresh; }
        if (p.kind === 'text') s.set(p, more);
        else if (p.kind === 'tool') s.set(p, !p.closed && open);
        else s.set(Object.assign({ text: p.text, state: !p.closed && open ? 'live' : !p.closed && ended !== 'done' ? ended : 'done', only: !answered && !open }, stats[nth++]));
      });
      shown.splice(list.length).forEach((s) => { if (s.end) s.end(); s.el.remove(); });
      el.toggleAttribute('aria-busy', false); if (open) el.setAttribute('aria-busy', 'true');
      if (source) source.textContent = me.text;
      if (marks) me.find(marks);
      cost = global.performance.now() - began; last = global.performance.now();
    }
    /* A long text takes longer to draw: then it is drawn less often, so that the page always has most of the time for itself. */
    const soon = () => { if (frame) return; frame = 1; const wait = Math.max(0, last + cost * 3 - global.performance.now()); if (wait > 16) global.setTimeout(() => { if (frame) draw(); }, wait); else global.requestAnimationFrame(() => { if (frame) draw(); }); };
    const add = (kind, piece) => { const p = parts[parts.length - 1]; open = true; if (p && p.kind === kind) p.text += piece; else parts.push({ kind, text: String(piece) }); soon(); return me; };

    const me = {
      el,
      get text() { return parts.filter((p) => p.kind === 'text').map((p) => p.text).join(''); }, get open() { return open; }, get mode() { return mode.name; }, get problems() { return mode.problems.slice(); },
      /* set(text, open, { thinking, stats }): the whole text so far. `thinking`: what came in a field of its own. */
      set(text, more = false, extra = {}) {
        parts = extra.thinking ? [{ kind: 'thinking', text: String(extra.thinking) }] : []; if (text || !extra.thinking) parts.push({ kind: 'text', text: String(text === undefined || text === null ? '' : text) });
        stats = extra.stats ? [].concat(extra.stats) : []; open = !!more; if (!more) ended = extra.ended || 'done'; frame = 0; draw(); return el;
      },
      push: (piece) => add('text', piece), think: (piece) => add('thinking', piece),
      /* tool({ id, name, text, result, state }): a tool in its place in the reply; the same id changes it. */
      tool(x) { const old = parts.find((p) => p.kind === 'tool' && p.id !== undefined && p.id === x.id), p = Object.assign(old || { kind: 'tool', text: '' }, x, { kind: 'tool' }); p.closed = p.state !== undefined && p.state !== 'running'; if (!old) parts.push(p); soon(); return me; },
      /* done(stats): it is complete. stop() and fail(): it ended before that. stats: { seconds, tokens, words } of the thinking, or a list. */
      done(s) { if (s) stats = [].concat(s); ended = 'done'; open = false; frame = 0; draw(); return me; },
      stop() { ended = 'stopped'; open = false; frame = 0; draw(); return me; }, fail() { ended = 'failed'; open = false; frame = 0; draw(); return me; },
      options(more) { Object.assign(o, more); thinks.o = Object.assign({}, o, { images: false, embeds: [] }); pick(); shown.forEach((s) => s.forget()); if ('thinking' in more) shown.splice(0).forEach((s) => { if (s.end) s.end(); s.el.remove(); }); draw(); return me; },
      redraw() { return me.options({}); },
      plain: () => plainOf(el),
      /* answer: the Markdown of the answer alone, without thinking, tools and stray marks. */
      get answer() { return o.thinking === 'text' ? me.text : pieces().filter((p) => p.kind === 'text').map((p) => p.text.trim()).join('\n\n'); },
      copy: (as = 'markdown') => UI.copy(as === 'plain' ? me.plain() : me.answer),
      /* rich(): the answer as HTML for a word processor or a mail: no box, no bars, no buttons, but the words on them. */
      rich() {
        const c = el.cloneNode(true); c.querySelectorAll('.ui-think, .ui-md-tool, .ui-codeblock__bar, .ui-md-grip, .ui-md-more, .ui-md-source, .ui-md-quote, .ui-md-feet .ui-md-foot, svg').forEach((n) => n.remove());
        c.querySelectorAll('.ui-table__sort, .ui-md-foot').forEach((b) => b.replaceWith(...b.childNodes));
        c.querySelectorAll('[data-md-side]').forEach((n) => { n.setAttribute('align', { center: 'center', end: 'right' }[n.dataset.mdSide] || 'left'); n.removeAttribute('data-md-side'); });       // no stylesheet goes along
        return c.innerHTML;
      },
      /* source(true): the text as it came in, in place of its form. */
      source(on = !source) { if (on && !source) { source = node('pre', { class: 'ui-md-source', dir: 'auto', tabindex: '0', text: me.text }); el.append(source); } else if (!on && source) { source.remove(); source = null; } el.toggleAttribute('data-ui-source', !!source); return me; },
      /* quote(): what is selected in this message, or all of it, as a Markdown quote for the composer. */
      quote() { const sel = global.getSelection(); if (!sel || sel.isCollapsed || !el.contains(sel.anchorNode) || !el.contains(sel.focusNode)) return quoted(me.plain()); const part = sel.getRangeAt(0).cloneContents(); return quoted(part.querySelector('.ui-maths') ? plainOf(part) : sel.toString()); },
      /* find(words): marks them in the message and says how many there are; '' takes the marks away. */
      find(what) { marks = what || null; return findIn(el, marks); },
      destroy() { frame = 0; findIn(el, null); shown.forEach((s) => { if (s.end) s.end(); s.el.remove(); }); shown = []; if (source) source.remove(); el.classList.remove('ui-message-text'); }
    };
    if (o.onQuote) quoteButton(el, () => o.onQuote(me.quote()));
    if (o.fold) foldable(el, o.fold);
    return me;
  }

  function toolBlock() {
    const mark = node('span', { class: 'ui-md-tool__mark', 'aria-hidden': 'true' }), name = node('span', { class: 'ui-md-tool__name' }), said = node('span', { class: 'ui-md-tool__state' }), text = node('pre', { class: 'ui-md-tool__text', dir: 'auto', tabindex: '0' });
    const el = node('details', { class: 'ui-md-tool' }, node('summary', null, mark, name, said), text); let was = '';
    return { el, set(p, live) {
      const state = p.state || (live ? 'running' : p.closed ? 'done' : 'stopped'); let body = p.text; try { body = JSON.stringify(JSON.parse(p.text), null, 2); } catch (e) { /* no JSON, or not all of it yet */ }
      const word = p.name || t(p.result ? 'mdToolResult' : 'mdTool', el); if (name.textContent !== word) name.textContent = word; if (text.textContent !== body) text.textContent = body;
      if (state !== was) { was = state; el.dataset.uiState = state; mark.replaceChildren(state === 'running' ? node('span', { class: 'ui-spinner' }) : UI.icon(state === 'failed' ? 'x' : p.result ? 'reply' : 'wrench')); said.textContent = state === 'done' ? '' : t({ running: 'chatRunning', failed: 'chatFailed', stopped: 'thinkCut' }[state] || 'chatRunning', el); }
    } };
  }

  /* The found words are painted by the browser (CSS highlights); the text itself is not touched. */
  const found = new Map();
  function findIn(el, what) {
    if (!global.Highlight) return 0;
    found.delete(el);
    if (what) {
      const need = what.toLocaleLowerCase(), ranges = [], walk = doc.createTreeWalker(el, 4), parts = []; let text = '';
      while (walk.nextNode()) { const n = walk.currentNode; if (n.parentElement.closest('button, .ui-md-source')) continue; parts.push({ n, from: text.length }); text += n.data.toLocaleLowerCase().length === n.length ? n.data.toLocaleLowerCase() : n.data; }
      const place = (at, end) => { let a = 0, b = parts.length - 1; while (a < b) { const m = (a + b + 1) >> 1; if (parts[m].from < at || (!end && parts[m].from === at)) a = m; else b = m - 1; } return [parts[a].n, at - parts[a].from]; };
      for (let i = text.indexOf(need); i >= 0; i = text.indexOf(need, i + need.length)) { const r = new global.Range(); r.setStart(...place(i)); r.setEnd(...place(i + need.length, true)); ranges.push(r); }
      if (ranges.length) found.set(el, ranges);
    }
    const all = [...found.values()].flat();
    if (all.length) global.CSS.highlights.set('ui-find', new global.Highlight(...all)); else global.CSS.highlights.delete('ui-find');
    return (found.get(el) || []).length;
  }

  /* A button beside what is selected: quote it in the answer. */
  function quoteButton(el, act) {
    let b = null; const away = () => { if (b) { b.remove(); b = null; } };
    const look = () => global.setTimeout(() => {
      const sel = global.getSelection(); if (!el.isConnected || !sel || sel.isCollapsed || !sel.toString().trim() || !el.contains(sel.anchorNode) || !el.contains(sel.focusNode)) { away(); return; }
      if (!b) { b = node('button', { class: 'ui-btn ui-btn--sm ui-md-quote', type: 'button', on: { pointerdown: (e) => e.preventDefault(), click: () => { act(); away(); } } }, UI.icon('reply'), t('mdQuote', el)); el.append(b); }
      const all = sel.getRangeAt(0).getClientRects(), end = all[all.length - 1], box = el.getBoundingClientRect(); if (!end) return;
      b.style.insetBlockStart = end.bottom - box.top + 6 + 'px'; b.style.left = Math.max(0, Math.min(end.right - box.left - 40, box.width - b.offsetWidth)) + 'px';
    });
    el.addEventListener('pointerup', look); el.addEventListener('keyup', look); doc.addEventListener('selectionchange', () => { const sel = global.getSelection(); if (b && (!sel || sel.isCollapsed)) away(); });
  }

  /* fold: a message higher than so many pixels starts closed, with a button that opens it. One that is growing stays open. */
  function foldable(el, high) {
    const b = node('button', { class: 'ui-md-more ui-md-more--all', type: 'button', hidden: true, 'data-md-do': 'unfold' }); let was = null; el.style.setProperty('--ui-md-fold', high + 'px'); el.after(b);
    const look = () => { if (el.getAttribute('aria-busy') === 'true') { was = 'open'; return; } const tall = el.scrollHeight > high * 1.3; b.hidden = !tall; if (tall && was === null) { was = 'shut'; el.dataset.mdFold = 'shut'; } b.textContent = t(el.dataset.mdFold === 'shut' ? 'mdMore' : 'mdLess', el); b.setAttribute('aria-expanded', String(el.dataset.mdFold !== 'shut')); };
    b.addEventListener('click', () => { if (el.dataset.mdFold === 'shut') delete el.dataset.mdFold; else el.dataset.mdFold = 'shut'; look(); }); new global.ResizeObserver(look).observe(el);
  }

  /* ==== The buttons in a text: one listener for all, so HTML that was made elsewhere works too ======== */

  const valueOf = (s) => { const x = s.trim(), m = x.match(/^[-+−]?\s*[$€£¥]?\s*([\d.,\s]*\d)\s*(?:%|[\p{L}/°µ²³]{0,12})$/u); if (!x) return null; if (!m) return x; const n = Number(m[1].replace(/[,\s](?=\d{3}(?:\D|$))/g, '').replace(',', '.')); return Number.isFinite(n) ? (/^[-−]/.test(x) ? -n : n) : x; };
  function sortBy(th) {
    const table = th.closest('table'), body = table.tBodies[0], col = th.cellIndex, was = th.getAttribute('aria-sort'), way = was === 'ascending' ? 'descending' : was === 'descending' ? '' : 'ascending', rows = [...body.rows];
    rows.forEach((r, i) => { if (!r.dataset.mdRow) r.dataset.mdRow = i; });
    const val = (r) => valueOf((r.cells[col] || {}).textContent || ''), by = (a, b) => (typeof a === typeof b ? (typeof a === 'number' ? a - b : a.localeCompare(b, undefined, { numeric: true, sensitivity: 'base' })) : typeof a === 'number' ? -1 : 1);
    const keyed = rows.map((r) => ({ r, v: val(r), n: Number(r.dataset.mdRow) }));
    keyed.sort((a, b) => (!way ? a.n - b.n : a.v === null || b.v === null ? (a.v === null) - (b.v === null) || a.n - b.n : (way === 'ascending' ? 1 : -1) * by(a.v, b.v) || a.n - b.n)).forEach((k) => body.append(k.r));
    [...table.tHead.rows[0].cells].forEach((h) => { h.removeAttribute('aria-sort'); const i = h.querySelector('.ui-table__sort-icon'); if (i) i.replaceWith(UI.icon(h === th && way ? (way === 'ascending' ? 'arrow-up' : 'arrow-down') : 'arrow-up-down', { className: 'ui-table__sort-icon' })); });
    if (way) { th.setAttribute('aria-sort', way); UI.announce(t(way === 'ascending' ? 'sortedUp' : 'sortedDown', table, { name: th.textContent.trim() }), table); }
  }
  const DO = {
    wrap(b) { const fig = b.closest('.ui-codeblock'), on = fig.toggleAttribute('data-md-wrap'); b.setAttribute('aria-pressed', String(on)); },
    fold(b, still) { const fig = b.closest('.ui-codeblock'), shut = fig.dataset.mdFold !== 'shut'; fig.dataset.mdFold = shut ? 'shut' : 'open'; b.setAttribute('aria-expanded', String(!shut)); b.textContent = shut ? t('mdAllLines', b, { n: UI.formatNumber(fig.querySelector('pre').textContent.split('\n').length) }) : t('mdLess', b); if (shut && !still) fig.scrollIntoView({ block: 'nearest' }); },
    sort(b) { sortBy(b.closest('th')); },
    foot(b) { const li = b.closest('.ui-markdown').querySelector('.ui-md-feet > ol > li:nth-child(' + b.dataset.mdTo + ')'); if (li) { li.scrollIntoView({ block: 'nearest' }); li.focus({ preventScroll: true }); } },
    back(b) { const up = b.closest('.ui-markdown').querySelector('sup > .ui-md-foot[data-md-to="' + b.dataset.mdTo + '"]'); if (up) { up.scrollIntoView({ block: 'nearest' }); up.focus({ preventScroll: true }); } }
  };
  doc.addEventListener('click', (e) => { const b = e.target.closest && e.target.closest('[data-md-do]'); if (b && has(DO, b.dataset.mdDo)) { touched.add(b).add(b.closest('.ui-codeblock') || b); DO[b.dataset.mdDo](b); } });

  /* The edge of a heading in a table is dragged: that column gets wider or narrower, the others stay. */
  doc.addEventListener('pointerdown', (e) => {
    const grip = e.target.closest && e.target.closest('.ui-md-grip'); if (!grip || e.button) return;
    e.preventDefault(); const th = grip.parentElement, table = th.closest('table'), cells = [...th.parentElement.cells], from = e.clientX, way = global.getComputedStyle(table).direction === 'rtl' ? -1 : 1;
    if (table.style.tableLayout !== 'fixed') { const wide = cells.map((c) => c.offsetWidth); cells.forEach((c, i) => { c.style.width = wide[i] + 'px'; }); table.style.width = wide.reduce((a, b) => a + b, 0) + 'px'; table.style.tableLayout = 'fixed'; }
    const was = th.offsetWidth, all = table.offsetWidth; grip.setPointerCapture(e.pointerId);
    grip.onpointermove = (m) => { const w = Math.max(40, was + (m.clientX - from) * way); th.style.width = w + 'px'; table.style.width = all - was + w + 'px'; };
    grip.onpointerup = grip.onpointercancel = () => { grip.onpointermove = null; };
  });

  /* html(text, options): the whole message as clean HTML, for an app that puts it in place itself: the box around the thinking, tools and
     the answer, as markdown() draws them. Formulas of the part maths come as they were written, and init() draws them where they stand: what
     lays them out would not survive as text under a strict content policy. The buttons in it work. options.stats says what the thinking took. */
  function html(text, options = {}) {
    const el = node('div'), m = markdown(el, Object.assign({}, options, { onQuote: null, fold: 0, whole: true, undrawn: true })); m.set(text, false, { stats: options.stats });
    el.querySelectorAll('.ui-think__copy').forEach((n) => n.remove()); el.querySelectorAll('.ui-maths[data-ui-state="kept"]').forEach((n) => { n.dataset.uiState = 'waiting'; }); return el.innerHTML;
  }

  /* ready(): are both libraries there? The part chat keeps to its own, smaller Markdown until they are. */
  markdown.ready = () => !!(global.marked && global.DOMPurify);
  markdown.modes = MODES;
  markdown.styles = Object.keys(STYLES);
  markdown.html = html;
  /* check(mode): what is wrong with it: [{ rule, name, message }]; an empty list is good. */
  markdown.check = (mode) => readMode(mode).problems;
  markdown.sums = { repair, finish, symbols, pairsIn, readRule, plainOf, valueOf };
  UI.markdown = markdown;
  UI.part('markdown', /*@version*/'2.6.3', true);
})(window);
