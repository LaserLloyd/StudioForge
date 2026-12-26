# lock

A page that asks for a PIN or a password, over the app or as a page of its own, and locking after a time of quiet. Files: `ui-lock.js`, `ui-lock.css`. Needs: core.

**This page locks nothing by itself.** It is the front of a lock. Anyone can take a script off a page. The server has to refuse every request without a session, and check the secret itself.

```js
const verify = UIComponents.lock.server('/api/unlock');     // POST { pin, remember }

if (!session.open) UIComponents.lock({ length: 6, title: 'My app', verify, remember: true, onUnlock: start });

const idle = UIComponents.autoLock({ minutes: 15, busy: () => recording, onLock: () => {
  UIComponents.lock({ length: 6, verify, onUnlock: () => idle.start() });       // cover the page first, then
  fetch('/api/lock', { method: 'POST' }).catch(() => {});                       // the server forgets the session
} });
```

| Option | Meaning | Default |
|---|---|---|
| `kind` | `pin` with a number pad, or `password` | `pin` |
| `length` | digits; the last one sends it. Left out, the person presses Unlock | none |
| `verify(secret, { remember })` | your check: true, or `{ ok, message, retryAfter, length }`; `length` when the PIN has a new one | required |
| `title` `hint` `icon` `user` | words, an icon name, the name password managers save it under | "Locked" |
| `remember` | shows "Remember this device" (true, or your own words) | off |
| `mount` | an element to fill, for a sign-in page of its own | over the page |
| `onUnlock(result)` | after the right secret | |

`lock()` returns `{ node, closed, unlock(), locked }`; `closed` is a promise. `autoLock()` locks once and returns `{ start(), stop(), touch(), now() }`; `start()` counts again after the person is back. It keeps several tabs of one app in step.

**What the server must do**

1. Keep only a slow, salted hash (scrypt, Argon2 or PBKDF2), never the PIN.
2. Count wrong tries for the whole app, not only per address, and answer 429 with `Retry-After` in seconds: a 4-digit PIN has 10,000 possibilities.
3. On success set a random session cookie: `HttpOnly; SameSite=Strict; Path=/`, and `Secure` over HTTPS. Keep only its hash.
4. Check that cookie on **every** route: pages, API, files, WebSockets. Answer 401 without it.
5. On `/api/lock` delete the session on the server, not only the cookie.

`lock.server(url, { field, headers })` understands 200, 401, 403 and 429. `python -m forgeui new` writes a server that does all five (`pinlock.py`, standard library only); copy it or read it.

**Built in, do not write again:** a number pad and the keyboard, full-width digits, dots, the countdown after too many tries, no closing with Escape or Back, closing what was open above the page, focus, password managers, words for a server that does not answer.

**Do not** keep the PIN in the page, in storage or in an address, load private data before the page is unlocked, or call this encryption: files on the disk stay as readable as they were.
