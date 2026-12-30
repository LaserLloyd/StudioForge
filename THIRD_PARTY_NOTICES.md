# Third-party notices

StudioForge itself is MIT-0 (see [`LICENSE`](LICENSE)). This file lists what comes
with it, or is installed beside it, under other terms.

## Fonts embedded in the diagrams

`docs/images/architecture.svg` and `docs/images/how-it-works.svg` embed these fonts.
Both are under the SIL Open Font License 1.1; the full text is in
[`docs/images/FONTS-OFL.txt`](docs/images/FONTS-OFL.txt).

| Font | Copyright |
| --- | --- |
| Inter | Copyright (c) 2016 The Inter Project Authors (https://github.com/rsms/inter) |
| Space Grotesk | Copyright 2020 The Space Grotesk Project Authors (https://github.com/floriankarsten/space-grotesk) |

## Scripts copied into the panel

These are in `src/studioforge/gui/theme/vendor/`, unmodified, each folder with its licence text. They draw the messages in Test chat.

| Library | Licence | Used for |
| --- | --- | --- |
| `marked` | MIT | reads Markdown |
| `DOMPurify` | MPL-2.0 OR Apache-2.0, used here under Apache-2.0 | cleans the result |
| `highlight.js` | BSD-3-Clause | colours code |

## Python packages under copyleft licences

pip installs these unmodified from their own distributions; none of their source is
copied into this repository. Each package carries its licence in its own metadata.

| Package | Licence | Used for |
| --- | --- | --- |
| `pystray` | LGPL-3.0 | the Windows tray icon |
| `certifi` | MPL-2.0 | the certificate bundle |
| `orjson` | MPL-2.0 AND (Apache-2.0 OR MIT) | the control panel's JSON |
| `tqdm` | MPL-2.0 AND MIT | progress bars in the model downloader |
| `bidict` | MPL-2.0 | the control panel's live connection |
| `pathspec` | MPL-2.0 | development only: a dependency of the type checker |
