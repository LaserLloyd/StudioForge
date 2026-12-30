# chat

A conversation with a model. Files: `ui-chat.js`, `ui-chat.css`. Needs: core, `waits`.

```js
const chat = UIComponents.chat(document.querySelector('#chat'), {   // give #chat a height
  onRegenerate: (reply) => { reply.again(); stream(reply); },
  onEdit: (question, text) => { chat.cut(question); send(text); },
  onAllow: (reply, step, yes) => post('/tool', { step, yes }),
  onBusy: (busy) => { stopButton.hidden = !busy; }
});
chat.add({ role: 'user', text });
const reply = chat.add({ role: 'assistant' }).wait('thinking');
reply.wait({ id: 'web', state: 'searching' }).wait({ id: 'db', state: 'reading' });  // calls at once: a line each
reply.wait({ id: 'web', state: 'done' });                          // ends that one only
reply.think('The user wants ...');                                  // folds away when the answer starts
reply.step({ id: 't1', label: 'Read notes.txt', detail: args, state: 'ask' });   // running, done, failed, denied
reply.append(piece);                                                // Markdown, as it comes in
reply.sources([{ title: 'Manual', url }]);
reply.done({ model: 'Small 9', tokens: 812, seconds: 19, context: [6200, 32768] });

const kept = UIComponents.draft(textarea, 'room-7');                // typed, not sent, there after a reload
send.onclick = () => { ask(textarea.value); textarea.value = ''; kept.clear(); };
```

| | |
|---|---|
| `chat(host, options)` | also `label`, `markdown`: false for plain text, or your own `(element, text, open) => {}`; `highlight(code, language)`; `images: true` to load pictures; `breaks: true` keeps single line breaks |
| the chat | `add(message)`, `messages`, `get(id)`, `cut(message)` removes what follows, `clear()`, `end.toEnd()`, `destroy()` |
| `add({ id, role, text, versions, meta })` | `role` `user` `assistant` `note`. Versions: a list of texts, the last one shows |
| a message | `append` `think` `step` `sources` `wait(state)` `done(meta)` `fail(message, retry)` `again()` `version(n)` `edit()` `remove()`, `text`, `versions`, `open`, `waiting`: the [wait](waits.md) without an `id`, else the newest with one, or null, for a [character](stage.md) to `follow` |
| `wait({ id, state, ... })` | a line of its own, started or changed by `id`; `state: 'done'` ends it. The first words end only the line without an `id`; `done()`, `fail()` and `remove()` end all |
| `followEnd(scroller)` | the following alone, for a thread you draw yourself: `toEnd()`, `grew(count)`, `following`, `destroy()`. A box the browser puts back right after a jump to the end (WebKit can) is not taken for the reader going up |
| `markdown(element, options)` | the text alone: `set(text, open)`; `open` while more is coming |
| the part [markdown](markdown.md) | loaded beside this one, it draws the replies: role play, sorting tables, a box for the thinking. Its options: `text: { mode: 'roleplay' }` |

**Built in, do not write again:** following the end until someone scrolls up, and a button back with the number of new messages; half a code block, table or bold word drawn well while it grows; redrawing only the last piece; versions of an answer; copy, answer again, edit; tokens per second and how full the context is; a reply read out once, when it is whole.

**Safe by itself:** HTML from the model shows as text, links open only as http, https or mailto, a picture is a link unless you set `images`, because loading one tells its server it was read. With your own `markdown` function this is your job. A fuller card for it, with the command or the change: [approvals](approvals.md). A step in state `ask` is only a question: the server must hold the tool until your `onAllow` call arrives.

The box to write in is the part [composer](composer.md): `onBusy: (busy) => { composer.busy = busy; }`. By hand it is the core's `.ui-composer`.
