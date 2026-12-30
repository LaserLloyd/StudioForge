# thinking

A model's reasoning, told apart from its answer, and the box it is shown in. Files: `ui-thinking.js`, `ui-thinking.css`. Needs: core. The part [markdown](markdown.md) uses it by itself; load it alone when your app draws the answer some other way.

```js
UIComponents.splitThinking(text)                      // [{ kind: 'thinking', text, closed }, { kind: 'text', text, closed }]
UIComponents.splitThinking(soFar, { open: true });    // while more is coming: half a mark is not shown

const box = UIComponents.thinkingBox();
message.prepend(box.el);
box.set({ text, state: 'live' });                     // again with every piece
box.set({ text, state: 'done', seconds: 12, tokens: 812 });
```

**The box** is closed to begin with. While the model thinks, its mark breathes and the time runs; opened, the text scrolls along. When it is done it becomes one quiet line, "Thought for 12 s · Tokens: 812", and opens again at any time. Several phases in one reply get a box each.

| `state` | What people see |
|---|---|
| `live` | the mark is alive, "Thinking", the seconds after the third |
| `done` | "Thought for 12 s", or "Thoughts" when nobody knows how long, and the tokens, or the words counted |
| `stopped`, `failed` | "Thinking was interrupted", "Thinking failed", with what there was |
| no text | nothing to open; when it is done and there is no `seconds` or `tokens` either, no box at all |

`only: true` says there is no answer: the box opens by itself, so the reply is not empty. `thinkingBox({ open: true })` starts open; `write(element, text, live)` draws the text your way. Also `say()` after a change of language, `destroy()`.

**Marks it knows:** `<think>`, `<thinking>`, `<thought>`, `<reasoning>`, `<reflection>`, `<plan>`, `<scratchpad>` in any case and with a maker's prefix; `[THINK]`; `◁think▷`; `<|begin_of_thought|>`; `<|START_THINKING|>`; channels (`<|channel|>analysis … <|channel|>final`), whole or damaged; headings ("Thinking:" and later "Answer:"); tools (`<tool_call>`, `<function=…>`, channels with `to=`), as `{ kind: 'tool', name, text }`; and tokens that leaked (`<|im_end|>`, `<|eot_id|>`, `</s>` …), which go. They are data: `UIComponents.splitThinking.markers`. Yours come first:

```js
{ markers: [{ kind: 'thinking', open: '<<plan>>', close: '<</plan>>' }, { kind: 'drop', open: '[[END]]' }] }
```

`kind` is `thinking`, `tool`, `answer` or `drop`; `tag: 'plan'` stands for `<plan>` and `</plan>`; with `pattern: true` they are regular expressions. A mark that cannot be read is left out and told to `onProblem`.

**In doubt it shows the text.** What happens:

| The text | What becomes of it |
|---|---|
| an end without a beginning (the template ate it) | what stands before it was thinking |
| the same, at the very end of a finished reply | it stays the answer; only the mark goes |
| begun, never ended | thinking, up to a heading such as "Final answer:" if there is one |
| begun in the middle of a sentence, never ended | text, with the mark |
| nested, or begun twice | one box |
| "Thinking:" with no "Answer:" in the finished reply | text |
| a mark in code, in quotes, or between the words of a sentence | text: somebody writes about it |
| an end on its own line in a code block that never closes | the end |

A reply is read as a whole each time, so it does not matter where it was cut on its way.
