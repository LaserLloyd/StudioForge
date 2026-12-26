# waits

What to show while something takes time. Files: `ui-waits.js`, `ui-waits.css`. Needs: core.

```js
const wait = UIComponents.wait(host, { state: 'model', usual: 14000, onCancel: stop, onRetry: again });
wait.set({ state: 'thinking' });
wait.set({ state: 'drafting' });   wait.beat();   // beat: a sign of life, such as each piece that comes in
wait.done(answerElement);                          // takes its place without a jump

const list = await UIComponents.waiting(host, ({ signal }) => fetch(url, { signal }).then((r) => r.json()), { state: 'loading' });
button.prepend(UIComponents.waitMark('saving'));   // only the moving picture, beside words of your own
```

States: `working` `thinking` `drafting` `searching` `reading` `loading` `model` `queued` `picture` `tool` `connecting` `saving` `listening` `speaking`. Each has its own picture and words in eight languages.

| When | What people see |
|---|---|
| the first second (`after`) | nothing, its place is kept: a short wait should not flash |
| up to 10 s (`long`) | the picture and what is going on |
| later | also the time so far, `usual` when you know it, and Cancel with `onCancel` |
| no `set` or `beat` for 60 s (`stall`, 0 for never) | "This is taking longer than it should", with Retry and Cancel |

| | |
|---|---|
| `wait(host, options)` | also `label`, `detail` (own words), `value` (0 to 1, only when it is known), `position` in a queue, `size` `row` `inline` `block`, `ratio` such as `'1 / 1'` to keep the room of a picture that is coming, `cancel: true` to show Cancel from the start |
| what it returns | `set(changes)`, `beat()`, `level(0 to 1)` the sound for `listening` and `speaking`, `fail(message)`, `done(content)`, `destroy()`, `state`, `waited`, `phase` |
| `waiting(host, fn or promise, options)` | the whole of it: resolves with the result. A function that failed or stalled can be run again with Retry; Cancel aborts `signal` and rejects with an `AbortError` |

`wait.on('state', ({ state, phase }) => {})` is told of each change of either, `wait.on('end', fn)` once when it is over
(done, destroyed or cancelled), at once if it is already. Both return a function that stops it. A [character](stage.md) follows a wait with
`bot.follow(wait)`.

**Built in, do not write again:** colours of the theme, a still picture when the person asked for less motion, words spoken once and not every second, one timer that sleeps between changes.

**Do not** make up a percentage: leave `value` out and the time counts instead. Do not show a wait for something under a second.

`since` (a date, or ms) is when the work really began: after a reload the clock goes on from there. Send the server's own start time.
