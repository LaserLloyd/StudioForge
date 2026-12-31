"""The copy of ThemeForge (gui/theme/) is whole, unedited and what forgeui.json asks for.

ThemeForge's refresh command writes the copy, ``forgeui.lock.json`` and
``scripts/themeforge/check.py`` (docs/UI.md). The check needs only this repository, so it runs
here as it does in CI. The other tests are about StudioForge's side: its overlay and its themes.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "forgeui.json"


def _manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _dest() -> Path:
    return ROOT / _manifest()["dest"]


def test_the_copy_is_whole_and_unedited() -> None:
    where = ROOT / "scripts" / "themeforge" / "check.py"
    spec = importlib.util.spec_from_file_location("themeforge_check", where)
    assert spec and spec.loader
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    assert check.problems(ROOT) == []


def test_vendored_copy_is_the_version_the_manifest_accepts() -> None:
    stamp = (_dest() / "VERSION").read_text(encoding="utf-8").split()
    assert stamp[0] in {"CoreForge", "ThemeForge", "ForgeUI"}, stamp
    want = _manifest()["version"]
    assert stamp[1] == want or stamp[1].startswith(want + "."), (stamp, want)
    assert re.fullmatch(r"\d+\.\d+\.\d+", stamp[1]), stamp


def test_overlays_are_app_owned_files_not_appended_into_the_bundle() -> None:
    listed = json.loads((_dest() / "files.json").read_text(encoding="utf-8"))["files"]
    extra = _manifest()["extra_files"]
    assert extra, "StudioForge keeps its sf-* helpers in an overlay"
    assert not set(extra) & set(listed), "an overlay needs its own name"


def test_settings_name_themes_the_bundle_has() -> None:
    settings = _manifest()["settings"]
    registry = json.loads((_dest() / "themes.json").read_text(encoding="utf-8"))["themes"]
    known = {t["slug"]: t for t in registry}
    assert set(settings["themes"]) <= set(known)
    assert settings["default"] == "auto" or settings["default"] in settings["themes"]
    # ForgeUI 1.2's accessibility themes are offered; opt-in themes only if listed on purpose.
    assert {"slate", "high-contrast", "high-contrast-light"} <= set(settings["themes"])
    extra_opt_in = {s for s in settings["themes"] if known[s].get("set") == "opt-in"}
    assert extra_opt_in <= {"night-red"}, extra_opt_in


def test_app_theme_settings_have_one_source() -> None:
    from studioforge.gui.app import THEME_SETTINGS

    settings = _manifest()["settings"]
    assert list(THEME_SETTINGS["themes"]) == settings["themes"]
    assert THEME_SETTINGS["default"] == settings["default"]
    assert THEME_SETTINGS["storage_key"] == settings["storage_key"]


def test_wheel_ships_the_manifest_the_gui_reads_at_runtime() -> None:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"forgeui.json" = "studioforge/gui/forgeui.json"' in pyproject
