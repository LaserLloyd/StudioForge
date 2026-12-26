# live

What is going on now: a log that follows, jobs with progress, and what to show when the connection drops. Files: `ui-live.js`, `ui-live.css`. Needs: core.

```js
const log = UIComponents.logView(document.querySelector('#log'), { max: 5000 });
log.add('Loaded in 2.1 s');                        // the level is read from the words
log.add([{ text: 'Out of memory', level: 'error' }]);

const jobs = UIComponents.jobs(document.querySelector('#jobs'), { onCancel: stop, onRetry: again });
jobs.set('dl-1', { label: 'Big model', value: 0.42, detail: '3.1 of 7.4 GB' });
jobs.set('dl-1', { state: 'done' });

const link = UIComponents.connection({ connect: async () => { await open(); return true; } });
socket.onclose = link.lost; socket.onopen = link.up;

const data = await UIComponents.retry(() => load('/api/models'), { tries: 4 });
```

| | |
|---|---|
| `logView(host, { max, wrap, levels, label })` | `add(text, level)`, `clear()`, `text()` what the filter shows, `following`, `flush()`, `destroy()`. Levels: `debug` `info` `warning` `error` |
| `jobs(host, { onCancel, onRetry })` | `set(id, { label, value, detail, state })`: `value` 0 to 1, or null when unknown; `state` `running` `done` `failed` `cancelled`. Also `get(id)`, `remove(id)`, `clear()` the finished ones, `running` |
| `connection({ connect, after, banner, host, onState })` | `lost()`, `up()`, `now()`, `state`, `destroy()`. `connect` returns true when the connection stands. The banner shows after `after` ms (1500) |
| `retry(fn, { tries, when, signal })` | runs `fn` again after 1, 2, 4 ... 30 s; `when(error)` false gives up at once |

**Built in, do not write again:** following until someone scrolls up and a button back to the end, 5,000 lines without a slow page, colour codes of a terminal taken out, copying, filtering, spoken news without a flood, a wait that differs from page to page so a server is not hit by all at once, trying at once when the network or the page comes back.

**Do not** retry a request that changes something unless the server can tell a repeat.
