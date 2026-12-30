#!/usr/bin/env python3
"""Is this repository's copy of ThemeForge whole, unedited and up to date with its lock?

    python scripts/themeforge/check.py             exit 1 and say what to do when it is not
    python scripts/themeforge/check.py --release   also refuse a copy taken from an unreleased build
    python scripts/themeforge/check.py --overlays  copy the app's own extra_files into place again

Reads only this repository: no network, standard library, Python 3.9 or newer. A test can
import it: `assert check.problems(root) == []`. Written by `python -m forgeui refresh`; change
it in ThemeForge, not here.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

LOCK, MANIFEST, HAND_LIMIT = "forgeui.lock.json", "forgeui.json", 3072
MARKED = re.compile(r"<!-- themeforge:start[^\n]*-->\n.*?<!-- themeforge:end -->", re.S)


def digest(data: bytes) -> str:
    # Line ends may differ in a text; a file with a zero byte (a model, a picture) is compared as it is.
    return hashlib.sha256(data if b"\0" in data else data.replace(b"\r\n", b"\n")).hexdigest()


def find_root(start: Path) -> Path:
    for folder in [start, *start.parents]:
        if (folder / LOCK).is_file():
            return folder
    raise SystemExit(f"no {LOCK} in {start} or above it")


def section(text: str) -> str:
    """The generated part of a page, between its two markers; empty when they are gone."""
    found = MARKED.search(text.replace("\r\n", "\n"))
    return found.group(0) if found else ""


def problems(root: Path, release: bool = False) -> list:
    root = Path(root)
    lock = json.loads((root / LOCK).read_text(encoding="utf-8"))
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    refresh = "run python -m forgeui refresh from a ThemeForge checkout"
    found = []
    for rel, expected in lock["files"].items():
        path = root / rel
        if not path.is_file():
            found.append(f"{rel} is missing: git checkout it, or {refresh}")
        elif digest(path.read_bytes()) != expected:
            found.append(f"{rel} was edited here: put it back with git, and make the change in ThemeForge "
                         "(for every app) or in this app's own style file or script")
    dest = manifest.get("dest")
    extra = manifest.get("extra_files") or {}
    for target, source in extra.items():
        have, want = root / dest / target, root / source
        if not have.is_file() or digest(have.read_bytes()) != digest(want.read_bytes()):
            found.append(f"{dest}/{target} differs from {source}: python scripts/themeforge/check.py --overlays")
    if dest and (root / dest).is_dir():
        known = {root / rel for rel in lock["files"]} | {root / dest / rel for rel in extra}
        for path in sorted((root / dest).rglob("*")):
            if path.is_file() and path not in known and "__pycache__" not in path.parts:
                found.append(f"{path.relative_to(root).as_posix()} is not a ThemeForge file: keep the app's own "
                             "files outside that folder, or list it under extra_files")
    for rel in manifest.get("copies") or []:
        copy = root / rel
        if not copy.is_file() or copy.read_bytes().replace(b"\r\n", b"\n") != (root / MANIFEST).read_bytes().replace(b"\r\n", b"\n"):
            found.append(f"{rel} is missing or differs from {MANIFEST}: copy {MANIFEST} over it")
    for rel, expected in lock.get("sections", {}).items():
        path = root / rel
        have = section(path.read_text(encoding="utf-8")) if path.is_file() else ""
        if digest(have.encode("utf-8")) != expected:
            found.append(f"{rel}: the part between the themeforge markers was changed or removed; {refresh}")
    if manifest.get("parts") is not None and set(manifest["parts"]) - set(lock.get("parts", [])):
        found.append(f"{MANIFEST} asks for parts the copy does not have: {refresh}")
    if release and lock.get("kind") != "release":
        found.append(f"the copy comes from an unreleased ThemeForge ({lock.get('commit', '?')}): release ThemeForge "
                     f"first, then {refresh}")
    return found


def notes(root: Path) -> list:
    page = Path(root) / "docs" / "UI.md"
    if not page.is_file():
        return []
    hand = len(MARKED.sub("", page.read_text(encoding="utf-8")).encode("utf-8"))
    return [f"docs/UI.md: the part written by hand is {hand} bytes; keep it under {HAND_LIMIT}"] if hand > HAND_LIMIT else []


def main(argv: list) -> int:
    root = find_root(Path(__file__).resolve().parent)
    if "--overlays" in argv:
        manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
        for target, source in (manifest.get("extra_files") or {}).items():
            path = root / manifest["dest"] / target
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((root / source).read_bytes().replace(b"\r\n", b"\n"))
    found = problems(root, release="--release" in argv)
    for line in notes(root):
        print("note: " + line)
    for line in found:
        print("PROBLEM " + line)
    lock = json.loads((root / LOCK).read_text(encoding="utf-8"))
    print(f"ThemeForge {lock['version']} ({lock['kind']}, {lock['commit']}): " + ("ok" if not found else f"{len(found)} problem(s)"))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
