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
| `verify(secret, { remember, user })` | your check: true, or `{ ok, message, retryAfter, length }`; `length` when the PIN has a new one | required |
| `title` `hint` `icon` `user` | words, an icon name, the name password managers save it under | "Locked" |
| `userField` | a field for the user name (true, or your own label): `user` is what it starts with, the focus goes to it while empty, nothing is sent without a name, and `verify` gets `user` | off |
| `userOptional` | the name may stay empty, for an app where a key alone signs in: `verify` gets `user: ''` and decides. The focus starts on the secret, and a PIN of a known `length` without a name waits for Enter or the button | off |
| `people` | faces to choose from instead of a name to type: `{ id, name, picture, icon, length, free }`. `verify` gets the chosen `id` as `user`; `user` is who is chosen first; `length` is for a PIN of another length; `free: true` is a person without one, who only presses the button (`verify` gets `''`) | none |
| `openLabel` | your words on the button that sends (not `open`, which would read as a switch) | "Unlock" |
| `save` | false: ask password managers not to save the secret (below) | true |
| `remember` | shows "Remember this device" (true, or your own words) | off |
| `mount` | an element to fill, for a sign-in page of its own | over the page |
| `onUnlock(result)` | after the right secret | |
| `cancel` | a button that closes the page again, and Escape does too (true, or your own words): for asking the PIN before one action, not over a locked app | off |
| `onCancel()` | after that; `closed` gives `{ ok: false, cancelled: true }` | |

`lock()` returns `{ node, closed, unlock(), locked }`; `closed` is a promise. `autoLock()` locks once and returns `{ start(), stop(), touch(), now() }`; `start()` counts again after the person is back. It keeps several tabs of one app in step.

**What the server must do**

1. Keep only a slow, salted hash (scrypt, Argon2 or PBKDF2), never the PIN.
2. Count wrong tries for the whole app, not only per address, and answer 429 with `Retry-After` in seconds: a 4-digit PIN has 10,000 possibilities.
3. On success set a random session cookie: `HttpOnly; SameSite=Strict; Path=/`, and `Secure` over HTTPS. Keep only its hash.
4. Check that cookie on **every** route: pages, API, files, WebSockets. Answer 401 without it.
5. On `/api/lock` delete the session on the server, not only the cookie.

`lock.server(url, { field, userField, headers })` posts `{ pin, user, remember }` (`field` and `userField` rename the first two; `user` only with a user field) and understands 200, 401, 403 and 429. `python -m forgeui new` writes a server that does all five (`pinlock.py`, standard library only); copy it or read it.

**A PIN that is not to be saved: `save: false`.** It is a request, not a guarantee: browsers and password managers decide for themselves, and change. The field asks for no autofill (`autocomplete="off"`), carries the marks that 1Password, LastPass, Bitwarden, Proton Pass and Dashlane read as "leave this alone", and the hidden user-name field is left out. Browsers offer to save any password field, so where CSS can mask a text field (`-webkit-text-security`) it is a text field drawn as dots; elsewhere it stays a password field, and the browser may still offer. It is always masked on screen. The price of the text field: a screen reader may speak the digits as they are typed, and the system keyboard does not treat it as a secret.

**Built in, do not write again:** a number pad and the keyboard, full-width digits, dots, the countdown after too many tries, no closing with Escape or Back, closing what was open above the page, focus, password managers, words for a server that does not answer.

**Do not** keep the PIN in the page, in storage or in an address, load private data before the page is unlocked, or call this encryption: files on the disk stay as readable as they were.
