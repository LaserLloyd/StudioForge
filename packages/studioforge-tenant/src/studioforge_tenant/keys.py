# SPDX-License-Identifier: MIT-0
"""Where a tenant's StudioForge key lives, and how to change it.

One documented place per program: a **secrets file** in that program's own data
folder (``NAME=value`` lines), or an **environment variable**, which wins when
both are set. Never a function argument taken from a command line, never a URL.

:class:`KeySource` reads the key when it is needed and notices a changed file by
itself, so a program picks up a new key without a restart. It never prints the
value: :meth:`KeySource.status` gives the last four characters and nothing more.

``python -m studioforge_tenant keys list|set|test|remove --file <secrets file>``
does the same from a shell; ``set`` reads the value from a prompt or stdin.
"""

from __future__ import annotations

import contextlib
import os
import stat
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: The variable, and the name of the line in the secrets file.
KEY_NAME = "STUDIOFORGE_API_KEY"


@dataclass(frozen=True)
class KeyProblem:
    """The server did not accept the caller. Never retry this in a loop.

    ``kind``: ``missing`` (no key was sent and one is needed), ``rejected`` (unknown,
    revoked or expired) or ``too_weak`` (the key is good, its scope is not enough).
    ``message`` is one plain sentence a program can show as it is; ``where`` says
    where this program keeps the key.
    """

    kind: str
    message: str
    where: str
    status: int = 401
    code: str = ""

    def __bool__(self) -> bool:
        return False


def _parse(text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        found[name.strip().removeprefix("export ").strip()] = value
    return found


def check_value(value: str) -> str:
    """``value`` without surrounding blanks; ``ValueError`` when it cannot be a key."""
    value = value.strip()
    if not value:
        raise ValueError("the key is empty")
    if not value.isascii() or not value.isprintable() or any(c.isspace() for c in value):
        raise ValueError("a key is one line of printable characters without spaces")
    return value


def _owner_only(path: Path) -> bool:
    """Make ``path`` readable by its owner alone. ``False`` when that did not work."""
    if os.name != "nt":
        path.chmod(stat.S_IRUSR | stat.S_IWUSR)
        return True
    user = os.environ.get("USERNAME", "")
    domain = os.environ.get("USERDOMAIN", "")
    if not user:
        return False
    account = f"{domain}\\{user}" if domain else user
    try:
        done = subprocess.run(  # noqa: S603 - fixed program, no shell, no secret in the arguments
            ["icacls", str(path), "/inheritance:r", "/grant:r", f"{account}:F"],  # noqa: S607
            capture_output=True,
            timeout=10,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0


class KeySource:
    """The key of one program for one StudioForge.

    ``file`` is that program's secrets file (it need not exist yet); ``name`` the line in
    it; ``env`` the environment variable that wins over the file.
    """

    def __init__(
        self,
        file: str | Path | None = None,
        *,
        name: str = KEY_NAME,
        env: str | None = KEY_NAME,
    ) -> None:
        self.file = Path(file) if file is not None else None
        self.name = name
        self.env = env
        self._lock = threading.Lock()
        self._stamp: tuple[int, int] | None = None
        self._value: str | None = None

    def __repr__(self) -> str:
        return f"KeySource(file={str(self.file) if self.file else None!r}, name={self.name!r})"

    @property
    def where(self) -> str:
        """Where to set the key, for people."""
        parts = []
        if self.file is not None:
            parts.append(f"the line {self.name}=... in {self.file}")
        if self.env:
            parts.append(f"the environment variable {self.env}")
        return " or ".join(parts) or "nowhere: this program was given no place for a key"

    def _from_file(self) -> str | None:
        if self.file is None:
            return None
        with self._lock:
            try:
                info = self.file.stat()
                stamp = (info.st_mtime_ns, info.st_size)
                if stamp != self._stamp:
                    text = self.file.read_text(encoding="utf-8-sig")
                    self._value = _parse(text).get(self.name) or None
                    self._stamp = stamp
            except (OSError, UnicodeDecodeError):
                # Missing or unreadable is "not set": the feature is off, nothing crashes.
                self._value, self._stamp = None, None
            return self._value

    def read(self) -> str | None:
        """The key, or ``None``. Reads the file again only when it changed.

        Something that cannot be a key (blanks, characters no header can carry) is ``None`` too:
        :meth:`status` says so, and no call fails on it.
        """
        value = ((os.environ.get(self.env) or "") if self.env else "").strip() or self._from_file()
        try:
            return check_value(value) if value else None
        except ValueError:
            return None

    def status(self) -> dict[str, Any]:
        """For a Keys page: is it set, where from, the last four characters. Never the value."""
        in_env = bool(self.env and (os.environ.get(self.env) or "").strip())
        value = self.read()
        warning = None
        if value is None and (in_env or self._from_file()):
            warning = "What is set there cannot be a key: it has blanks or unusual characters."
        elif in_env and self._from_file():
            warning = f"The environment variable {self.env} is set and wins over the file."
        elif not in_env and value and self.file is not None and os.name != "nt":
            with contextlib.suppress(OSError):
                if self.file.stat().st_mode & 0o077:
                    warning = f"Other users can read {self.file}. Fix with: chmod 600 {self.file}"
        return {
            "name": self.name,
            "set": value is not None,
            "source": ("environment" if in_env else "file") if value else None,
            "last4": value[-4:] if value and len(value) >= 16 else None,
            "file": str(self.file) if self.file is not None else None,
            "where": self.where,
            "warning": warning,
        }

    def store(self, value: str) -> bool:
        """Write the key into the secrets file, keeping its other lines.

        ``False``: stored, but the file could not be made private to its owner.
        """
        return self._write(check_value(value))

    def remove(self) -> None:
        """Take the key out of the secrets file (an environment variable stays)."""
        if self.file is not None and self.file.exists():
            self._write(None)

    def _write(self, value: str | None) -> bool:
        if self.file is None:
            raise ValueError("this program was given no secrets file")
        lines = self.file.read_text(encoding="utf-8-sig").splitlines() if self.file.exists() else []
        kept = [line for line in lines if self.name not in _parse(line)]
        if value is not None:
            kept.append(f"{self.name}={value}")
        self.file.parent.mkdir(parents=True, exist_ok=True)
        handle, temp = tempfile.mkstemp(dir=self.file.parent, prefix=".keys-")
        path = Path(temp)
        try:
            with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as out:
                # Private before the secret is in it, not after.
                private = _owner_only(path)
                out.write("".join(f"{line}\n" for line in kept))
            path.replace(self.file)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        with self._lock:
            self._stamp = None
        return private


def main(argv: list[str] | None = None) -> int:
    """``python -m studioforge_tenant keys ...``"""
    import argparse
    import getpass

    parser = argparse.ArgumentParser(
        prog="python -m studioforge_tenant keys",
        description="Find, set, test or remove the StudioForge key of one program.",
    )
    parser.add_argument("action", choices=["list", "set", "test", "remove"])
    parser.add_argument("--file", required=True, help="the program's secrets file")
    parser.add_argument("--name", default=KEY_NAME, help=f"the line in it (default {KEY_NAME})")
    parser.add_argument("--url", default="http://127.0.0.1:1234", help="StudioForge, for test")
    parser.add_argument("--tenant", default="key-test", help="the program's tenant name, for test")
    args = parser.parse_args(argv)
    env = args.name if args.name == KEY_NAME else None
    source = KeySource(args.file, name=args.name, env=env)
    if args.action == "set":
        prompt = f"New value for {args.name} (not shown): "
        value = getpass.getpass(prompt) if sys.stdin.isatty() else sys.stdin.readline()
        try:
            private = source.store(value)
        except ValueError as exc:
            print(f"Not stored: {exc}.")
            return 1
        print(f"Stored in {source.file}.")
        if not private:
            print("Warning: could not make the file private to you; check its permissions.")
        return 0
    if args.action == "remove":
        source.remove()
        print(f"Removed from {source.file}.")
        return 0
    if args.action == "test":
        from studioforge_tenant.broker import BrokerSession

        with BrokerSession(args.url, args.tenant, key=source) as session:
            answer = session.whoami()
        print(answer.message)
        return 0 if answer else 1
    row = source.status()
    print(f"{row['name']}: " + (f"set, ends in {row['last4']}" if row["set"] else "not set"))
    print(f"Set it in {row['where']}.")
    if row["warning"]:
        print(f"Warning: {row['warning']}")
    return 0
