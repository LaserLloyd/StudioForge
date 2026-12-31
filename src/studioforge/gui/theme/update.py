#!/usr/bin/env python3
"""Install or update a ui-theme/ folder from the theme repository.

    python ui-theme/update.py                    update this folder to the latest release
    python ui-theme/update.py --check            report only; exit 1 if an update exists or the
                                                 copy is incomplete or was changed
    python ui-theme/update.py --verify           no network: is this copy whole and unaltered?
    python ui-theme/update.py --ref v2.0.0       pin a release tag (or a branch or commit)
    python update.py --dest static/ui-theme      first install: create the folder there

It is a command-line tool; nothing loads it in a page. Python 3.9 or newer,
standard library only. What it does:

  1. Learns the latest version from the repository's main branch (one small
     file) and downloads that release tag's archive from GitHub (if the tag is
     not published yet it says so and stops). --ref picks something else.
  2. Takes only the archive's ui-theme/ folder and checks every file against
     that folder's files.json (complete and unaltered download).
  3. Writes only the files the bundle owns: new and changed files are
     replaced, files an older bundle had and the new one dropped are removed,
     and anything else in the folder (an app's own file) is left alone.

It refuses to overwrite a bundle file that was edited by hand (one that matches
neither the installed nor the new release) unless you pass --force: the bundle
is replaced whole on every update, so keep app styles in the app. A run that
stops half way (a file held open) is safe to repeat: it resumes. A copy with a
file missing is never reported as up to date, and running the script again
completes it.

The latest release can be older than the copy (a copy taken from a checkout or from a
release that is not published yet). The script then says so and changes nothing: going
back to an older release is done only with --ref or --source.

A new major version may remove what an app uses, so moving to one is a decision:
when the folder holds an older major and neither --ref nor --source names the
target, nothing is written; it says to read CHANGELOG.md and rerun with --ref
v<new> (exit 1; --check reports the same). Minor and patch releases just update.

files.json proves the download is complete and unaltered; trust in where it
came from rests on HTTPS to github.com and on pinning a release tag. Hashes
are taken over LF line endings, so a checkout that turned the files into CRLF
still counts as unedited.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
import os
import re
import ssl
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path, PurePosixPath

REPO = "LaserLloyd/CoreForge"
BUNDLE = "ui-theme"
MANIFEST = "files.json"
VERSION = "VERSION"
TIMEOUT = 60
#: Far above the size of the repository (a few MB): a wrong or hostile answer stops here.
MAX_BYTES = 64 * 1024 * 1024
NAME = "CoreForge"
#: Names this bundle shipped under before; a folder whose VERSION carries one is
#: still recognised as this bundle (it was released as ThemeForge up to 2.6.3, and first as unifyingTheme).
LEGACY_NAMES = ("ThemeForge", "unifyingTheme", "ui-theme")


class UpdateError(Exception):
    pass


def digest(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def bundle_hash(files: dict) -> str:
    """The short hash the build stamps into VERSION, computed again from the contents."""
    total = hashlib.sha256()
    for rel in sorted(files):
        if rel not in (MANIFEST, VERSION):
            total.update(rel.encode("utf-8") + b"\0" + files[rel].replace(b"\r\n", b"\n") + b"\0")
    return total.hexdigest()[:12]


def stamp_problems(files: dict, manifest: dict) -> list:
    """files.json, VERSION and the contents must agree (a mix of two versions does not)."""
    words = files.get(VERSION, b"").decode("utf-8", "replace").split()
    version, stamp = str(manifest.get("version", "")), str(manifest.get("hash", ""))
    if len(words) != 3 or words[1:] != [version, stamp]:
        return [f"{VERSION} says {' '.join(words) or 'nothing'}, {MANIFEST} says {version} {stamp}"]
    if "subset" not in manifest and bundle_hash(files) != stamp:  # a chosen part cannot be hashed whole
        return [f"the contents do not hash to the stamp {stamp}"]
    return []


# ---------------------------------------------------------------- network


def fetch(url: str) -> bytes:
    if not url.startswith("https://"):
        raise UpdateError(f"refusing a non-HTTPS URL: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "ui-theme-update"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            data = response.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise UpdateError(f"{url}: the answer is larger than {MAX_BYTES // 2**20} MB; not a release of this bundle")
        return data
    except urllib.error.HTTPError as exc:
        raise UpdateError(f"{url}: HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        reason = exc.reason
        if isinstance(reason, ssl.SSLCertVerificationError) or "CERTIFICATE_VERIFY_FAILED" in str(reason):
            raise UpdateError(
                f"{url}: this Python cannot verify HTTPS certificates. On macOS with a python.org "
                "build, run 'Install Certificates.command' from its Applications folder. Or download "
                f"https://github.com/{REPO} as a zip and pass --source <the zip's ui-theme folder>."
            ) from exc
        raise UpdateError(f"{url}: {reason}") from exc
    except (http.client.HTTPException, TimeoutError) as exc:
        raise UpdateError(f"{url}: the download was cut short ({exc or type(exc).__name__}); run it again") from exc


def raw_url(repo: str, ref: str, path: str) -> str:
    return f"https://raw.githubusercontent.com/{repo}/{ref}/{path}"


def remote_version(repo: str, ref: str) -> str:
    return remote_stamp(repo, ref)[0]


def remote_stamp(repo: str, ref: str) -> tuple:
    """(version, short hash) of the bundle at ref, from its VERSION file."""
    text = fetch(raw_url(repo, ref, f"{BUNDLE}/VERSION")).decode("utf-8").split()
    if len(text) < 2 or text[0] != NAME:
        raise UpdateError(f"{repo}@{ref} has no {BUNDLE}/VERSION in the expected format")
    return text[1], text[2] if len(text) > 2 else ""


def remote_manifest(repo: str, ref: str):
    """files.json at ref, or None when it cannot be had (a release not tagged yet)."""
    try:
        data = json.loads(fetch(raw_url(repo, ref, f"{BUNDLE}/{MANIFEST}")).decode("utf-8"))
    except (UpdateError, ValueError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("files"), dict) else None


def resolve_ref(repo: str, ref: str) -> str:
    """'latest' -> the release tag named in main's VERSION (v<version>)."""
    if ref != "latest":
        return ref
    return "v" + remote_version(repo, "main")


def download_bundle(repo: str, ref: str, latest: bool) -> tuple[dict, str]:
    try:
        data = fetch(f"https://codeload.github.com/{repo}/tar.gz/{ref}")
    except UpdateError as exc:
        if "HTTP 404" in str(exc) and latest:
            raise UpdateError(f"release {ref} is not tagged on GitHub yet; pass --ref main to install "
                              "the development tree, or --ref <an older tag>") from exc
        raise
    return bundle_from_archive(data), ref


# ---------------------------------------------------------------- reading bundles


def bundle_from_archive(data: bytes) -> dict:
    """Every regular file under <top>/ui-theme/ in a repository tar.gz, keyed by
    its path inside ui-theme/. Nothing is extracted to disk: members are read
    into memory, and links, devices and paths that would escape are refused."""
    out: dict = {}
    total = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member in tar:
            total += member.size  # every member is unpacked to reach the next
            if total > MAX_BYTES:
                raise UpdateError(f"the archive unpacks to more than {MAX_BYTES // 2**20} MB; refusing it")
            parts = PurePosixPath(member.name).parts
            if len(parts) < 3 or parts[1] != BUNDLE:
                continue
            rel = PurePosixPath(*parts[2:])
            if rel.is_absolute() or ".." in rel.parts or "\\" in member.name:
                raise UpdateError(f"unsafe path in archive: {member.name}")
            if member.isdir():
                continue
            if not member.isfile():
                raise UpdateError(f"unexpected link or device in archive: {member.name}")
            handle = tar.extractfile(member)
            out[rel.as_posix()] = handle.read() if handle else b""
    if not out:
        raise UpdateError(f"the archive has no {BUNDLE}/ folder")
    return out


def bundle_from_folder(folder: Path) -> dict:
    if not folder.is_dir():
        raise UpdateError(f"{folder} is not a folder")
    return {p.relative_to(folder).as_posix(): p.read_bytes()
            for p in sorted(folder.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts}


def verify(files: dict) -> dict:
    if MANIFEST not in files:
        raise UpdateError(f"the new bundle has no {MANIFEST}")
    manifest = json.loads(files[MANIFEST].decode("utf-8"))
    listed = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(listed, dict) or not listed:
        raise UpdateError(f"the new bundle's {MANIFEST} has no files table")
    if "subset" in manifest:
        raise UpdateError("the source is an app's copy with chosen files only; use a release or a checkout")
    problems = [f"missing {rel}" for rel in listed if rel not in files]
    problems += [f"corrupt {rel}" for rel, h in listed.items() if rel in files and digest(files[rel]) != h]
    problems += [f"unlisted {rel}" for rel in files if rel not in listed and rel != MANIFEST]
    if not problems:
        problems = stamp_problems(files, manifest)
    if problems:
        raise UpdateError("the new bundle failed verification: " + "; ".join(problems))
    for rel in listed:
        if PurePosixPath(rel).is_absolute() or ".." in PurePosixPath(rel).parts:
            raise UpdateError(f"unsafe path in {MANIFEST}: {rel}")
    return manifest


def read_manifest(folder: Path):
    path = folder / MANIFEST
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:  # cut short: the same as none, and a rerun writes it again
        return None
    if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
        return None
    for rel in data["files"]:
        # The installed files.json decides what is removed: an entry such as ../../x
        # (a tampered copy in a repository) must not reach outside the folder.
        inside(folder, rel, path)
    return data


def inside(folder: Path, rel: str, what) -> Path:
    """folder / rel, refused unless it stays inside folder (also after links are followed)."""
    p = PurePosixPath(rel.replace("\\", "/"))
    target = folder / rel
    if not rel or p.is_absolute() or ".." in p.parts or re.match(r"^[A-Za-z]:", rel):
        raise UpdateError(f"unsafe path in {what}: {rel} (outside {folder}); refusing to touch it")
    base, here = folder.resolve(), folder
    for part in p.parts:  # a folder or file of the copy that is a link leading out of it
        here = here / part
        try:
            here.resolve().relative_to(base)
        except ValueError:
            raise UpdateError(f"{here} is a link that leaves the folder; refusing to write through it") from None
    return target


def damage(folder: Path, manifest, reference=None) -> list:
    """What is wrong with the copy, without a new bundle to compare it with: files missing or
    changed against its own files.json, a stamp that does not fit the contents, and (given
    `reference`, the published files.json of the same version) against the release itself."""
    if manifest is None:
        return [f"missing or unreadable {MANIFEST}"] if folder.is_dir() and any(folder.iterdir()) else []
    files, problems = {}, []
    table = dict(manifest["files"])
    if reference and reference.get("hash") == manifest.get("hash"):
        wanted = {k: v for k, v in reference["files"].items() if k in table or "subset" not in manifest}
        if wanted != table:
            problems.append(f"changed {MANIFEST} (not the published one)")
        table.update(wanted)
    for rel, expected in sorted(table.items()):
        path = inside(folder, rel, MANIFEST)
        if not path.is_file():
            problems.append(f"missing {rel}")
            continue
        files[rel] = path.read_bytes()
        if digest(files[rel]) != expected:
            problems.append(f"changed {rel}")
    return problems or stamp_problems(files, manifest)


def installed_version(folder: Path, manifest) -> str:
    """The version of the bundle in folder, from its files.json or else its VERSION ('' if unknown)."""
    if manifest and manifest.get("version"):
        return str(manifest["version"])
    try:
        text = (folder / "VERSION").read_text(encoding="utf-8", errors="replace").split()
    except OSError:
        return ""
    return text[1] if len(text) > 1 and text[0] in (NAME, *LEGACY_NAMES) else ""


def is_major_jump(old: str, new: str) -> bool:
    """True when both are x.y.z versions and new has the higher major (a date stamp has no major)."""
    a, b = (re.match(r"(\d+)\.\d", v or "") for v in (old, new))
    return bool(a and b and int(a.group(1)) < int(b.group(1)))


def is_newer(a: str, b: str) -> bool:
    """True when both are x.y.z versions and a is the higher one."""
    x, y = (re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", v or "") for v in (a, b))
    return bool(x and y and tuple(map(int, x.groups())) > tuple(map(int, y.groups())))


def ahead_message(old: str, latest: str) -> str:
    return (f"this copy is {old}, newer than the latest published release ({latest}): nothing to update. "
            f"To go back to {latest} on purpose, pass --ref v{latest}")


def major_message(repo: str, old: str, new: str) -> str:
    return (f"{old} -> {new} is a major release: read CHANGELOG.md "
            f"(https://github.com/{repo}/blob/main/CHANGELOG.md), then rerun with --ref v{new}")


def repair_hint(manifest) -> str:
    if manifest and "subset" in manifest:
        return "run python -m forgeui vendor to complete it (this copy holds chosen files only)"
    return "run update.py again to complete it (--force replaces changed files)"


def describe(manifest) -> str:
    if not manifest:
        return "(nothing installed)"
    return f"{manifest.get('name', NAME)} {manifest.get('version', '?')} {manifest.get('hash', '')}".strip()


# ---------------------------------------------------------------- the target folder


TEMP_NAME = re.compile(r"^\.(.+)\.tf-[A-Za-z0-9_]{8}$")


def leftover_temp(rel: str, owned: set) -> bool:
    """A temporary file write_file() left behind when a run was killed."""
    path = PurePosixPath(rel)
    m = TEMP_NAME.match(path.name)
    return bool(m) and (path.parent / m.group(1)).as_posix() in owned


def local_state(folder: Path, new_files: dict):
    """(installed manifest, edited bundle files, files the bundle does not own).

    A bundle file counts as edited only if it matches neither the installed
    manifest nor the new bundle, so a run that stopped half way (a file held
    open on Windows) resumes cleanly. A missing bundle file is simply written
    again. A file the installed manifest does not list, at a path the new bundle
    adds, is the app's own and counts as edited too. With no readable files.json the
    bundle owns exactly the paths the new bundle ships: every CoreForge x.y.z had that
    table, so its loss hides edits and each file that differs counts as edited; a copy
    from before it (a date stamp or an older name in VERSION) has none to lose. A non-empty
    folder without a VERSION that names the bundle is refused."""
    if not folder.exists():
        return None, [], []
    have = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts)
    manifest = read_manifest(folder)
    if manifest is None:
        version_file = folder / "VERSION"
        names = tuple(n + " " for n in (NAME, *LEGACY_NAMES))
        is_bundle = version_file.is_file() and \
            version_file.read_text(encoding="utf-8", errors="replace").startswith(names)
        # A first run that stopped before VERSION left nothing but files of this bundle.
        begun = all(leftover_temp(rel, set(new_files)) or (rel in new_files and
                    digest((folder / rel).read_bytes()) == digest(new_files[rel])) for rel in have)
        if have and not is_bundle and not begun:
            raise UpdateError(f"{folder} is not empty and is not a ui-theme folder (no VERSION/files.json); "
                              "pick an empty or new folder")
        owned = set(new_files)
        edited = []
        if version_file.is_file() and re.match("(?:CoreForge|ThemeForge)" + r" \d+\.\d+\.\d+ ", version_file.read_text(encoding="utf-8", errors="replace")):
            edited = [rel for rel, data in sorted(new_files.items()) if rel not in (MANIFEST, VERSION)
                      and (folder / rel).is_file() and digest((folder / rel).read_bytes()) != digest(data)]
        return None, edited, [rel for rel in have if rel not in owned and rel != MANIFEST
                          and not leftover_temp(rel, owned)]
    owned = set(manifest["files"]) | set(new_files)
    edited = []
    new = json.loads(new_files[MANIFEST].decode("utf-8"))
    if all(manifest.get(k) == new.get(k) for k in ("version", "hash")):
        # The copy says it is this very build: whatever differs was changed here, even if its
        # files.json was changed to match.
        edited = [rel for rel, data in sorted(new_files.items()) if rel != MANIFEST and (folder / rel).is_file()
                  and digest((folder / rel).read_bytes()) != digest(data)]
    if "subset" in manifest:  # chosen files only: what its table does not list is the app's
        new_files = {rel: data for rel, data in new_files.items() if rel in manifest["files"] or rel == MANIFEST}
        edited = [rel for rel in edited if rel in new_files]
    edited += [rel for rel, data in sorted(new_files.items())
               if rel not in manifest["files"] and rel != MANIFEST and rel not in edited and (folder / rel).is_file()
               and digest((folder / rel).read_bytes()) != digest(data)]
    for rel, expected in manifest["files"].items():
        path = folder / rel
        if not path.is_file():
            continue
        actual = digest(path.read_bytes())
        if actual != expected and rel not in edited and (rel not in new_files or actual != digest(new_files[rel])):
            edited.append(rel)
    foreign = [rel for rel in have if rel not in owned and rel != MANIFEST and not leftover_temp(rel, owned)]
    return manifest, edited, foreign


def write_file(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:  # keep the file's mode; mkstemp's 0600 would hide a served copy from the web server
        mode = path.stat().st_mode & 0o777
    except OSError:
        umask = os.umask(0)
        os.umask(umask)
        mode = 0o666 & ~umask
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.tf-", dir=path.parent)
    try:
        os.chmod(tmp, mode)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data.replace(b"\r\n", b"\n"))
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.2 * (attempt + 1))
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def apply(folder: Path, files: dict, old_manifest, new_manifest) -> list:
    """Write every changed bundle file (files.json last), remove files the old
    bundle owned and the new one does not. Returns the changed paths."""
    old = old_manifest["files"] if old_manifest else {}
    owned = set(old) | set(new_manifest["files"])
    # Every target is checked before anything is touched: a subfolder that is a link to
    # somewhere else is refused, not written through, and the copy is left as it was.
    targets = {rel: inside(folder, rel, "the new bundle") for rel in [*new_manifest["files"], MANIFEST]}
    for path in folder.rglob(".*") if folder.exists() else []:
        rel = path.relative_to(folder).as_posix()
        if path.is_file() and leftover_temp(rel, owned):
            path.unlink()
    changed = []
    for rel in sorted(new_manifest["files"]):
        target = targets[rel]
        if old.get(rel) == new_manifest["files"][rel] and target.is_file() \
                and digest(target.read_bytes()) == new_manifest["files"][rel]:
            continue
        write_file(target, files[rel])
        changed.append(rel)
    for rel in sorted(old):
        if rel not in new_manifest["files"] and (folder / rel).is_file():
            (folder / rel).unlink()
            changed.append(f"{rel} (removed)")
    write_file(targets[MANIFEST], files[MANIFEST])
    return changed


# ---------------------------------------------------------------- main


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ref", default="latest",
                        help="release tag, branch or commit (default: latest, the newest release tag; "
                             "a newer major version is installed only when named here)")
    parser.add_argument("--repo", default=REPO, help=f"the GitHub repository as user/name (default: {REPO})")
    parser.add_argument("--dest", help="the ui-theme folder to install into or update "
                                       "(default: the folder this script is in)")
    parser.add_argument("--source", help="a local repository .tar.gz, or a ui-theme folder, instead of GitHub")
    parser.add_argument("--check", action="store_true", help="report only; exit 1 when an update is available")
    parser.add_argument("--verify", action="store_true",
                        help="no network: check this copy against its own files.json; exit 1 when a file is "
                             "missing or changed")
    parser.add_argument("--force", action="store_true",
                        help="overwrite hand-edited bundle files, and reinstall the same version")
    args = parser.parse_args(argv)

    script = globals().get("__file__")
    if not args.dest and not script:
        print("error: pass --dest <folder> (the bootstrap one-liner has no folder of its own)", file=sys.stderr)
        return 2
    target = Path(args.dest).resolve() if args.dest else Path(script).resolve().parent
    locked = next((p for p in target.parents if (p / "forgeui.lock.json").is_file()), None)
    if locked and not (args.check or args.verify):
        print(f"error: {locked.name} has a forgeui.lock.json, so its copy is updated by "
              "python -m forgeui refresh <repository> from a CoreForge checkout; this script would leave the "
              "lock and the directions behind", file=sys.stderr)
        return 2
    try:
        if args.verify:
            installed = read_manifest(target)
            problems = damage(target, installed)
            if installed is None and not problems:
                problems = ["nothing is installed here"]
            print(f"{target}\n  installed: {describe(installed)}")
            for line in problems:
                print(f"  DAMAGED {line}")
            print("  whole and unaltered" if not problems else
                  f"  {len(problems)} problem(s): {repair_hint(installed)}")
            return 1 if problems else 0

        if args.check and not args.source:
            installed = read_manifest(target)
            if args.ref == "latest":
                version, _ = remote_stamp(args.repo, "main")
                ref = "v" + version
            else:
                ref = args.ref
                version, _ = remote_stamp(args.repo, ref)
            print(f"{target}\n  installed: {describe(installed)}\n  available: {NAME} {version} ({args.repo}@{ref})")
            current = installed.get("version") if installed else None
            reference = remote_manifest(args.repo, ref) if current == version else None
            stamp = reference.get("hash") if reference else None
            if current == version and not stamp:  # the release's own files, never main's: that may be ahead
                try:
                    stamp = remote_stamp(args.repo, ref)[1]
                except UpdateError:
                    pass
            problems = damage(target, installed, reference)
            for line in problems:
                print(f"  DAMAGED {line}")
            old = installed_version(target, installed)
            if args.ref == "latest" and is_newer(old, version):
                print("  " + ahead_message(old, version))
                if problems:
                    print(f"  the copy is not whole, and {version} cannot repair it: copy {old} again from "
                          "where it came from (--source, or --ref with its branch or commit)")
                return 1 if problems else 0
            if problems:
                print("  the copy is not whole: " + repair_hint(installed))
            elif current == version and not stamp:
                print(f"  the right version; {ref} could not be read, so the builds were not compared")
                return 0
            elif current == version and stamp != installed.get("hash"):
                print(f"  the same version number, but another build ({ref} is {stamp}): "
                      "run update.py to install that one")
                return 1
            print("  update available" if current != version else "  up to date" if not problems else
                  "  the right version, but damaged")
            if current != version and args.ref == "latest" and is_major_jump(old, version):
                print("  " + major_message(args.repo, old, version))
            return 0 if current == version and not problems else 1

        if args.source:
            source = Path(args.source)
            files = bundle_from_folder(source) if source.is_dir() else bundle_from_archive(source.read_bytes())
            origin = str(source)
        else:
            ref = resolve_ref(args.repo, args.ref)
            if args.ref == "latest":  # a new major version is installed only when --ref (or --source) says so
                old = installed_version(target, read_manifest(target))
                if is_newer(old, ref[1:]):  # --force does not mean "go back" either
                    print(f"{target}\n  {ahead_message(old, ref[1:])}")
                    whole = not damage(target, read_manifest(target))
                    if not whole:
                        print(f"error: the copy is not whole (--verify lists what), and {ref[1:]} cannot repair it: "
                              f"copy {old} again from where it came from (--source, or --ref with its branch or commit)",
                              file=sys.stderr)
                    return 0 if whole else 1
                if is_major_jump(old, ref[1:]):
                    print(major_message(args.repo, old, ref[1:]), file=sys.stderr)
                    return 1
            files, used = download_bundle(args.repo, ref, latest=args.ref == "latest")
            origin = f"{args.repo}@{used}"
        new = verify(files)
        current, edited, foreign = local_state(target, files)
    except (UpdateError, OSError, ValueError, tarfile.TarError, zlib.error, EOFError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"{target}")
    print(f"  installed: {describe(current)}")
    print(f"  available: {describe(new)}  ({origin})")
    if foreign:
        print("  not part of the bundle (left alone): " + ", ".join(foreign))
    if edited:
        print("  edited by hand: " + ", ".join(edited))
    subset = current is not None and "subset" in current  # vendored with chosen adapters only (forgeui.json)
    owned = current["files"] if subset else new["files"]
    missing = [rel for rel in owned if not (target / rel).is_file()] if current else []
    if missing:
        print("  missing: " + ", ".join(missing))
    # The stamp alone proves nothing: a copy that stopped half way can carry the new files.json.
    same = current is not None and current.get("hash") == new.get("hash") and not missing \
        and (subset or current.get("files") == new.get("files"))
    if args.check:
        if edited:
            print("  the copy was edited by hand: updating needs --force (move the edits into the app first)")
            return 1
        print("  up to date" if same else "  the copy is incomplete: run update.py again" if missing
              else "  update available")
        return 0 if same else 1
    if same and not edited and not args.force:
        print("  already up to date")
        return 0
    if subset:
        print("error: this copy holds chosen files only, by the app's forgeui.json; update.py knows only the "
              "whole bundle. Update it with: python -m forgeui vendor", file=sys.stderr)
        return 1
    if edited and not args.force:
        print("error: refusing to overwrite the files above. The bundle is replaced whole on every "
              "update: move your changes into your app's own CSS, then rerun (or pass --force).",
              file=sys.stderr)
        return 1
    try:
        changed = apply(target, files, current, new)
    except UpdateError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: could not write {target}: {exc}. Close anything holding the files and rerun: "
              "the update resumes where it stopped.", file=sys.stderr)
        return 2
    print(f"  updated -> {describe(new)}")
    if changed:
        print("  changed: " + ", ".join(changed))
    print("  Pages pick it up on the next load if the folder is served with Cache-Control: no-cache "
          "(or ?v= from each file's content). See README.md in the folder.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
