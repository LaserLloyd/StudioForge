# markdown

The text of a message, from a model or a person: Markdown, role play, or rules of your own, drawn steadily while it arrives. Files: `ui-markdown.js`, `ui-markdown.css`. Needs: core, [thinking](thinking.md).

**Two libraries load before it,** and a third if you like. They have licenses of their own, so they are not in `ui-theme/`: `marked` (MIT) reads the Markdown, `dompurify` (Apache-2.0) cleans it, `highlight` (BSD-3-Clause) colours code and may come later or never. `forgeui refresh` puts them into `ui-theme/vendor/`; without it copy the folders from `vendor/` of the ThemeForge repository, each with its `LICENSE`.

```html
<script src="/static/ui-theme/vendor/marked/marked.umd.js" defer></script>
<script src="/static/ui-theme/vendor/dompurify/purify.min.js" defer></script>
<script src="/static/ui-theme/vendor/highlight/highlight.min.js" defer></script>
<script src="/static/ui-theme/parts/ui-thinking.js" defer></script>
<script src="/static/ui-theme/parts/ui-markdown.js" defer></script>
```

```js
const text = UIComponents.markdown(element, { mode: 'roleplay' });
text.think(piece);                       // reasoning that comes in a field of its own
text.push(piece);                        // the answer; reasoning marked inside it is found
text.done({ seconds: 12, tokens: 812 }); // both optional: what the thinking took
text.set(whole);                         // a stored message, all at once
```

With the part and its libraries loaded, [chat](chat.md) uses it for its replies; give it these options as `text: { ... }`.

| Option | Meaning |
|---|---|
| `mode` | `'standard'`, `'roleplay'`, or your own: [markdown.rules.md](markdown.rules.md) |
| `thinking` | `'closed'` (default), `'open'`, `'hidden'`, or `'text'`: look for no reasoning, as for what a person wrote |
| `markers` | more marks for reasoning, see [thinking](thinking.md) |
| `images` | `true`, or `(url) => boolean`. Without it a picture is a link, because loading one tells its server that it was read. They open in the [viewer](viewer.md) when that part is loaded |
| `link(url)`, `media(url)` | another address for it; from `link`, `false` for none. For local files or your own host |
| `voices` | role play: `{ Mira: '--cat-3', Bo: '--cat-5' }`, the colour of each one's speech: a token or a colour |
| `breaks` | a single line break stays one (role play: always) |
| `html: false` | HTML for form (`<b>`, `<details>`, `<sub>`, `<br>` …) shows as it was typed, like all other HTML does |
| `highlight(code, language)` | colours a code element your way; `false` for none |
| `maths(tex, block)` | gives back an element, or HTML, which is cleaned: `temml.renderToString(tex, { displayMode: block })`. Without it what has a sign of its own is shown with it (α², a ≤ b) |
| `embeds` | `[{ pattern: /\[\[doc:(\w+)\]\]/, render: (match) => element }]`: your own things inside a text |
| `fences` | `{ chart: (text) => element }`: code blocks of that language, drawn by your app once they are whole |
| `fold` | a stored message higher than so many pixels starts closed, with a button |
| `onQuote(markdown)` | shows a Quote button beside what is selected |
| `album` | the pictures of messages with the same name are one row in the viewer |
| `onProblem({ rule, name, message })` | a rule or a mark that cannot be used. Also as the event `ui-markdown-problem` |

| What comes back | |
|---|---|
| `set(text, open, { thinking, stats })` | the whole text so far; `open` while more is coming |
| `push` `think` `tool({ id, name, text, state })` `done(stats)` `stop()` `fail()` | piece by piece; `tool` again with the same `id` changes it |
| `options({ mode })` | changes any option; `redraw()` after a library came late |
| `text`, `answer`, `plain()`, `rich()` | what came, the answer alone, its words, its HTML for another program |
| `copy('markdown')`, `copy('plain')`, `source(on)` | the answer to the clipboard; its source shown |
| `quote()` | what is selected, or all, as a Markdown quote for the composer |
| `find('word')` | marks it in the message and gives the number; `''` takes the marks away |

`UIComponents.markdown.html(text, options)` gives the same, box and all, as clean HTML to put in place yourself (then `UIComponents.init(div)`).

**Built in, do not write again:** headings, tasks, quotes, note boxes (`> [!WARNING] Title`), footnotes, tables that sort (numbers with their units) and have columns to pull wider, code with copy, wrap and colours, long code folded, links that show their real host when their words name another, each paragraph in the direction of its own language, tools and their results. A long reply is drawn less often, never cut.

**Safe by itself.** Nothing in a text can run: HTML is taken apart, only elements without attributes are left and comments go, addresses other than http, https, mailto and tel are dropped, and DOMPurify goes over all of it. `link`, `media`, `embeds` and `maths` give back what your app vouches for.

**Repairs:** code and tables that have not ended, `##Heading`, Markdown shown inside Markdown, bold next to Chinese or Japanese words.
