# markdown: modes and your own rules

A mode is a list of rules in plain JSON, so an app can store one, and let people edit it. `standard` and `roleplay` are written the same way: `UIComponents.markdown.modes`.

```js
const mode = {
  name: 'my-table', extends: 'roleplay',
  rules: [
    { name: 'plan', open: '{{', close: '}}', style: 'accent', hide: true },   // {{words}} in the accent colour, without the marks
    { name: 'dice', pattern: '\\b\\d*d\\d+(?:[+-]\\d+)?\\b', flags: 'i', color: '--cat-4' },   // 2d6+1
    { name: 'whisper', on: false },                                          // one rule of role play switched off
    { name: 'shout', style: 'critical' }                                     // another one with another look
  ]
};
UIComponents.markdown(element, { mode });
UIComponents.markdown.check(mode);     // [] or [{ rule, name, message }]
```

A rule with a known name changes that rule. New ones come before the others, and what comes first wins. `extends: null` starts with none; a list alone extends `standard`.

| Finds | |
|---|---|
| `open`, `close` | a mark at the start and at the end, or a list of each. Several ends for one start: `open: '“'`, `close: '”"'` |
| `pattern`, `flags: 'i'` | a regular expression |
| `tag`, `mark` | what Markdown made: `em` (with `mark` `*` or `_`), `strong`, `code`, `del`, `a` |

| Where | |
|---|---|
| `block: true` | the whole line must fit the `pattern` |
| `across: true` | may run over paragraphs, when its end does come |
| `loose: true` | without an end it goes to the end of the line: a reply cut short |
| `solid: true` | no blanks inside |
| `edges` | `'any'`: may stand inside a word, like H~2~O; `'begin'`: may only begin in one, like x^2^; otherwise at the edges of words |
| `inside`, `outside` | only within, or never within, text with that style |
| `phrase: true` | not one single word within a sentence: that is stress, not an action |
| `match` | a pattern the text must fit as well |

| Looks | |
|---|---|
| `style` | `speech` `action` `thought` `whisper` `shout` `critical` `ooc` `name` `system` `scene` `aside` `mark` `sub` `sup` `accent` `quiet` `bold` `italic` |
| `color` | a token such as `--cat-3`, or a colour |
| `class` | a class of your own |
| `hide: true` | the marks are not shown |
| `label` | a small word in front, `[OOC]` |
| `curly: true` | straight quote marks are shown curly |
| `alone: true` | later rules do not look inside |
| `voice: true` | it is the name of who speaks in this line; `voices` gives them colours |

`on: false` keeps a rule without using it. `standard` has two like that: `speech` (words in quotes) and `aside` (words in brackets). For a mode: `breaks: true` keeps single line breaks, `sloppy: true` mends loose stars.

**A rule that makes no sense is left out,** the rest goes on, and `onProblem` and the event `ui-markdown-problem` say what is wrong. A pattern that is slow is left out of that text the same way; one that a single word can keep busy for minutes, such as `(a+)+b`, cannot be stopped by a page, so try new patterns on a long text. Rules never look into code, and can only give words a look: no rule can make a text unsafe.

## Role play

| Written | Shown as |
|---|---|
| `"Hello."` “ ” „ “ « » 「 」 『 』 | speech, in the colour of who speaks. A quote never closed runs to the end of the line |
| `*waves*`, `* waves *`, `*waves`, `waves.*`, `**waves*` | an action. `*one*` word within a sentence, or inside speech, is stress |
| `_I should go_`, `` `I should go` ``, `(I should go)` | a thought; one word in brackets is none |
| `Mira: …`, `**Mira:** …`, `Mira (quietly): …` | a name, and the voice for the rest of that line |
| `((back soon))` with a small [OOC] before it, `(OOC: …)`, `OOC: …`, `// …` | out of character |
| `[Scene: …]`, `System: …`, `Narrator: …` | a line of the system |
| `~softly~` | a whisper; "Hello~" stays as it is |
| `"GET DOWN!"` | a shout, inside speech only |
| `***`, `---`, `~~~`, `◇ ◇ ◇` | a scene break |

A paragraph that is all action, or all shouting, has a thin line beside it.

Once somebody speaks in quotes, the words around it are telling and step back. In a reply without quotes the plain words are the speech, so they do not.
