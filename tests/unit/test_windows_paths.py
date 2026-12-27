"""Folder names people really have, and what they used to break."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from studioforge import cli_commands
from studioforge.db import readonly_uri

NAMES = ["C# apps", "100% mine", "a%41b", "what's new", "\u65e5\u672c \u00fc", "a&b;c"]


def database(folder: Path) -> Path:
    folder.mkdir(parents=True)
    path = folder / "registry.sqlite3"
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE kept (x)")
    connection.execute("INSERT INTO kept VALUES (42)")
    connection.commit()
    connection.close()
    return path


@pytest.mark.parametrize("name", NAMES)
def test_the_copy_before_a_migration_holds_the_database(tmp_path: Path, name: str) -> None:
    """Below ``C# apps`` it was a copy of an empty file made on the spot."""
    path = database(tmp_path / name)
    copy = cli_commands._backup_database(path, 1)  # noqa: SLF001
    connection = sqlite3.connect(copy)
    try:
        assert connection.execute("SELECT x FROM kept").fetchall() == [(42,)]
    finally:
        connection.close()
    assert [p.name for p in tmp_path.iterdir()] == [name], "a stray file was created"


def test_a_missing_database_is_not_created_by_reading_it(tmp_path: Path) -> None:
    missing = tmp_path / "C# apps" / "registry.sqlite3"
    missing.parent.mkdir()
    with pytest.raises(sqlite3.OperationalError):
        sqlite3.connect(readonly_uri(missing), uri=True).execute("SELECT 1 FROM sqlite_master")
    assert not missing.exists()


def test_a_network_path_keeps_its_host_out_of_the_address() -> None:
    text = readonly_uri(Path("//server/share/data/registry.sqlite3"))
    assert text.startswith("file:////") and text.endswith("/registry.sqlite3?mode=ro")


@pytest.mark.parametrize("module", ["studioforge.__main__", "studioforge_companion.cli"])
def test_a_name_outside_the_code_page_can_be_redirected(module: str) -> None:
    """``studioforge scan > models.txt`` with one Japanese model name was a traceback."""
    # The companion is a package of its own, which an install of this one does not bring.
    companion = Path(__file__).resolve().parents[2] / "packages/studioforge-companion/src"
    path = os.pathsep.join(filter(None, [str(companion), os.environ.get("PYTHONPATH")]))
    code = f"import sys, {module} as cli\ncli.app = lambda: print('\\u65e5\\u672c')\ncli.main()\n"
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0", "PYTHONPATH": path},
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    assert done.stdout.strip() == rb"\u65e5\u672c"
