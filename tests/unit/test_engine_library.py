"""Several engines side by side, and which one each model uses (D98).

What must hold:

* nothing moves a model that loads on the default engine -- not a new install, not
  a custom build, not the table of known requirements;
* the order is pin, rule, default, and only then an automatic choice, which is made
  only when the default build certainly lacks the architecture;
* a custom build gets a folder of its own, is proven before it is moved into place,
  never becomes the default, and leaves nothing behind when it fails;
* a build something depends on cannot be removed or pruned;
* the program a caller may add depends on where the caller is.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from studioforge.config import Config
from studioforge.core import engine as engine_mod
from studioforge.core.engine import (
    BIN_NAME,
    EngineChecksumError,
    EngineError,
    EngineManager,
    child_environment,
    parse_engine_features,
)
from studioforge.core.engine_library import (
    ABOUT_FILE,
    About,
    EngineExistsError,
    EngineIncompatibleError,
    EngineInUseError,
    EngineLibrary,
    EngineNotFoundError,
    engine_id,
)
from studioforge.core.supervisor import Supervisor
from studioforge.errors import BadRequestError, UnsupportedArchitectureError
from studioforge.testing import stub_llama_server
from studioforge.types import InstanceInfo, ModelRecord
from tests.unit.test_arch_preflight import (
    K2,
    OK,
    StubSupervisor,
    k2,
    make_manager,
    make_record,
    qwen,
    resident,
)
from tests.unit.test_arch_probe import library_bytes, make_engine
from tests.unit.test_auth_scopes import LAN, LOOPBACK, bearer, make_app

VERSION = "version: 1.2.0 (build 13581, commit abc)"
HELP = stub_llama_server.help_text()


@pytest.fixture(autouse=True)
def _fresh_table_cache() -> Any:
    engine_mod._ARCH_TABLE_CACHE.clear()
    yield
    engine_mod._ARCH_TABLE_CACHE.clear()


def fake_program(
    monkeypatch: pytest.MonkeyPatch,
    manager: EngineManager,
    *,
    version: str = VERSION,
    help_: str = HELP,
) -> list[Path]:
    """Answer ``--version`` / ``--help`` / ``--list-devices`` without running anything."""
    ran: list[Path] = []

    async def capture(binary: Path, args: Any) -> tuple[int, str]:
        ran.append(binary)
        if "--version" in args:
            return (0, version) if version else (1, "cannot find ggml-base.dll")
        if "--help" in args:
            return 0, help_
        return 0, "Available devices:\n  CUDA0: Fake (1 MiB)\n"

    monkeypatch.setattr(manager, "_capture", capture)
    return ran


def library(tmp_path: Path, *, default: str = "b100") -> EngineLibrary:
    """b100 (the default) knows qwen35; nothing else is installed."""
    config = Config(data_dir=tmp_path / "data")
    config.engine.pinned_tag = default
    config.ensure_dirs()
    make_engine(config.engines_dir, default, "qwen35")
    manager = EngineManager(config)
    manager.set_active(default)
    return EngineLibrary(manager)


def install(lib: EngineLibrary, tag: str, *names: str) -> None:
    make_engine(lib.engines.engines_dir, tag, *names)
    lib.forget()


def build_folder(root: Path, *names: str) -> Path:
    """A build somebody made: ``llama-server``, its library, and a subfolder."""
    make_engine(root, "mybuild", *names)
    folder = root / "mybuild"
    (folder / "extra").mkdir()
    (folder / "extra" / "notes.txt").write_text("hi", encoding="utf-8")
    return folder


# ---------------------------------------------------------------------------
# The choice
# ---------------------------------------------------------------------------


def test_a_model_the_default_can_load_never_moves(tmp_path: Path) -> None:
    lib = library(tmp_path)
    install(lib, "b200", "qwen35", "k2-horizon")
    install(lib, "fork-1", "qwen35")
    choice = lib.choose(qwen())
    assert (choice.tag, choice.resolved, choice.source) == (None, "b100", "default")


def test_a_model_the_default_lacks_uses_an_installed_build_that_has_it(tmp_path: Path) -> None:
    lib = library(tmp_path)
    install(lib, "b200", "qwen35")
    install(lib, "k2-fork-1", "k2-horizon")
    choice = lib.choose(k2())
    assert (choice.tag, choice.source) == ("k2-fork-1", "automatic")
    assert "b100" in choice.reason and "k2-horizon" in choice.reason


def test_an_official_build_wins_over_a_fork_and_the_newest_wins(tmp_path: Path) -> None:
    lib = library(tmp_path)
    for tag in ("k2-fork-1", "b200", "b300"):
        install(lib, tag, "k2-horizon")
    assert lib.choose(k2()).tag == "b300"


def test_auto_select_off_leaves_the_model_on_the_default(tmp_path: Path) -> None:
    lib = library(tmp_path)
    install(lib, "b200", "k2-horizon")
    lib.config.engine.auto_select = False
    assert lib.choose(k2()).source == "default"
    hint = lib.suggestion(k2())
    assert hint is not None and (hint["action"], hint["engine_tag"]) == ("pin", "b200")


def test_a_build_that_failed_its_check_is_not_chosen(tmp_path: Path) -> None:
    lib = library(tmp_path)
    install(lib, "b200", "k2-horizon")
    About(health={"state": "failed", "summary": "broken"}).write(lib.engines.engine_dir("b200"))
    lib.forget()
    assert lib.choose(k2()).source == "default"


def test_an_unreadable_default_moves_nobody(tmp_path: Path) -> None:
    """ "Cannot tell" is not "cannot load"."""
    lib = library(tmp_path)
    make_engine(lib.engines.engines_dir, "b100", canaries=False)
    install(lib, "b200", "k2-horizon")
    assert lib.choose(k2()).source == "default"


def test_a_pin_wins_over_a_rule_and_a_rule_over_the_default(tmp_path: Path) -> None:
    lib = library(tmp_path)
    install(lib, "b200", "qwen35")
    install(lib, "b300", "qwen35")
    rule = lib.add_rule("b200", architecture="qwen35")
    assert lib.choose(qwen()).rule_id == rule.id
    pinned = qwen()
    pinned.settings.engine_tag = "b300"
    assert (lib.choose(pinned).tag, lib.choose(pinned).source) == ("b300", "pin")


def test_rules_match_names_survive_a_restart_and_ignore_a_missing_build(tmp_path: Path) -> None:
    lib = library(tmp_path)
    install(lib, "b200", "qwen35")
    rule = lib.add_rule("b200", model="PUB/qwen*")
    again = EngineLibrary(EngineManager(lib.config))
    assert again.choose(qwen()).tag == "b200"
    engine_mod.shutil.rmtree(lib.engines.engine_dir("b200"))
    assert again.choose(qwen()).source == "default"
    assert again.rule_row(rule)["engine_installed"] is False
    again.remove_rule(rule.id)
    assert lib.rules() == []


def test_a_rule_that_would_catch_everything_or_nothing_is_refused(tmp_path: Path) -> None:
    lib = library(tmp_path)
    install(lib, "b200", "qwen35")
    for bad in ({}, {"model": "*"}, {"model": "**"}):
        with pytest.raises(BadRequestError):
            lib.add_rule("b200", **bad)
    with pytest.raises(EngineNotFoundError):
        lib.add_rule("b999", architecture="qwen35")
    lib.add_rule("b200", architecture="qwen35")
    with pytest.raises(EngineExistsError):
        lib.add_rule("b200", architecture="QWEN35")


def test_a_damaged_rules_file_means_the_default(tmp_path: Path) -> None:
    lib = library(tmp_path)
    install(lib, "b200", "qwen35")
    (lib.engines.engines_dir / "rules.json").write_text("{not json", encoding="utf-8")
    assert lib.rules() == []
    assert lib.choose(qwen()).source == "default"
    with pytest.raises(EngineError, match="nothing was changed"):
        lib.add_rule("b200", architecture="qwen35")


def test_known_requirements_only_suggest(tmp_path: Path) -> None:
    lib = library(tmp_path)
    lib._requirements = [{"architecture": "k2-horizon", "min_build": 400}]
    assert lib.choose(k2()).source == "default"
    hint = lib.suggestion(k2())
    assert hint is not None and (hint["action"], hint["engine_tag"]) == ("install", "b400")
    assert lib.suggestion(qwen()) is None


# ---------------------------------------------------------------------------
# Loading with the choice
# ---------------------------------------------------------------------------


class RecordingSupervisor(StubSupervisor):
    def __init__(self, lib: EngineLibrary) -> None:
        super().__init__()
        self.lib = lib
        self.asked: list[str | None] = []

    def architecture_table(self, tag: str | None) -> Any:
        return self.lib.engines.architecture_table(tag)

    def resolved_engine_tag(self, tag: str | None) -> str | None:
        return tag or "b100"

    def active_engine_tag(self) -> str | None:
        return "b100"

    async def start(self, record: ModelRecord, plan: Any, **kwargs: Any) -> InstanceInfo:
        self.asked.append(kwargs["engine_tag"])
        info = await super().start(record, plan, **kwargs)
        info.resolved_engine_tag = kwargs["engine_tag"] or "b100"
        return info


async def test_each_model_is_launched_on_its_own_build(tmp_path: Path) -> None:
    lib = library(tmp_path)
    install(lib, "k2-fork-1", "k2-horizon")
    sup = RecordingSupervisor(lib)
    manager, _, _ = make_manager([k2(), qwen()], sup)
    manager.engine_library = lib
    special = await manager.load(K2)
    plain = await manager.load(OK)
    assert sup.asked == ["k2-fork-1", None]
    assert (special.engine_source, plain.engine_source) == ("automatic", "default")
    assert manager.arch_verdict(k2()).supported is True


async def test_a_refusal_names_the_build_to_pin(tmp_path: Path) -> None:
    lib = library(tmp_path)
    install(lib, "b200", "k2-horizon")
    lib.config.engine.auto_select = False
    sup = RecordingSupervisor(lib)
    manager, _, _ = make_manager([k2()], sup)
    manager.engine_library = lib
    with pytest.raises(UnsupportedArchitectureError) as caught:
        await manager.load(K2)
    assert "b200 includes 'k2-horizon'" in caught.value.message
    assert caught.value.details["suggestion"]["action"] == "pin"
    assert sup.asked == []


async def test_reload_after_an_activation_leaves_a_pinned_model_alone(tmp_path: Path) -> None:
    lib = library(tmp_path)
    install(lib, "b200", "qwen35")
    pinned = qwen()
    pinned.settings.engine_tag = "b200"
    sup = RecordingSupervisor(lib)
    manager, _, _ = make_manager([pinned], sup)
    manager.engine_library = lib
    child = resident(OK)
    child.resolved_engine_tag = "b200"
    sup.instances[OK] = child
    report = await manager.reload_resident(only_stale_engine=True, source="test")
    assert report["restarted"] == [] and "b200" in report["skipped"][0]["reason"]


async def test_an_activation_brings_the_new_builds_options(tmp_path: Path) -> None:
    """The first load's answer for "the active engine" used to outlive the engine."""
    active = "b100"
    reads: list[str] = []

    def features(tag: str | None) -> Any:
        reads.append(active)
        return parse_engine_features(HELP, active)

    sup = Supervisor(
        Config(data_dir=tmp_path),
        resolve_binary=lambda tag: tmp_path / (tag or active) / BIN_NAME,
        engine_features=features,
    )
    assert (await sup.features_for(None)).tag == "b100"
    active = "b200"
    assert (await sup.features_for(None)).tag == "b200"
    await sup.features_for(None)
    assert reads == ["b100", "b200"]


def test_an_engine_gets_no_credentials_from_our_environment() -> None:
    env, stripped = child_environment(
        {"PATH": "x", "GITHUB_TOKEN": "a", "HF_TOKEN": "b", "MY_API_KEY": "c", "SF_DATA_DIR": "d"}
    )
    assert env == {"PATH": "x", "SF_DATA_DIR": "d"} and stripped == []


# ---------------------------------------------------------------------------
# Custom builds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "version", "expected"),
    [("K2 Fork", "1.0", "k2-fork-1.0"), ("my/../x", "2", "my-..-x-2"), ("é", "b1x", "b1x")],
)
def test_ids_are_one_safe_folder_name(name: str, version: str, expected: str) -> None:
    assert engine_id(name, version) == expected


@pytest.mark.parametrize(
    ("name", "version"),
    [
        ("b123", ""),
        ("B123", "local"),
        ("..", "/"),
        ("rules", ""),
        ("src", "x"),
        ("rules.json", "!"),
        ("n" * 60, "1.2.3"),
    ],
)
def test_ids_that_mean_something_else_are_refused(name: str, version: str) -> None:
    with pytest.raises(BadRequestError):
        engine_id(name, version)


@pytest.mark.parametrize("point_at", ["folder", "program"])
async def test_a_local_build_is_copied_checked_and_not_made_the_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, point_at: str
) -> None:
    lib = library(tmp_path)
    fake_program(monkeypatch, lib.engines)
    folder = build_folder(tmp_path / "src", "k2-horizon")
    path = folder if point_at == "folder" else folder / BIN_NAME
    row = await lib.add("local", name="K2 fork", version="1", path=str(path), notes="for K2")
    assert row["tag"] == "k2-fork-1" and row["source"] == "local" and row["custom"] is True
    assert row["is_default"] is False and lib.engines.active().tag == "b100"  # type: ignore[union-attr]
    assert row["health"]["state"] == "ok"
    assert row["binary_sha256"] == hashlib.sha256(b"stub").hexdigest()
    assert "extra/notes.txt" in row["files"]
    assert str(tmp_path) not in json.dumps(row), "a full local path reached the API"
    assert folder.exists() and (folder / BIN_NAME).exists(), "the original was moved"
    assert lib.choose(k2()).tag == "k2-fork-1" and lib.choose(qwen()).source == "default"


async def test_the_same_id_is_never_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = library(tmp_path)
    fake_program(monkeypatch, lib.engines)
    folder = build_folder(tmp_path / "src")
    await lib.add("local", name="f", version="1", path=str(folder))
    with pytest.raises(EngineExistsError):
        await lib.add("local", name="f", version="1", path=str(folder))


@pytest.mark.parametrize(
    ("version", "help_", "words"),
    [("", HELP, "missing library"), (VERSION, "usage: --model --host", "newer llama.cpp")],
)
async def test_a_build_that_cannot_work_here_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str, help_: str, words: str
) -> None:
    lib = library(tmp_path)
    fake_program(monkeypatch, lib.engines, version=version, help_=help_)
    with pytest.raises(EngineIncompatibleError, match=words):
        await lib.add("local", name="f", version="1", path=str(build_folder(tmp_path / "src")))
    left = {p.name for p in lib.engines.engines_dir.iterdir()}
    assert left == {"b100", "active.json"}
    assert lib.engines.install_progress["error"]  # type: ignore[index]


async def test_only_a_llama_server_is_ever_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = library(tmp_path)
    ran = fake_program(monkeypatch, lib.engines)
    other = tmp_path / "calc.exe"
    other.write_bytes(b"MZ")
    empty = tmp_path / "empty"
    empty.mkdir()
    for path in (str(other), str(empty)):
        with pytest.raises(EngineIncompatibleError):
            await lib.add("local", name="f", version="1", path=path)
    with pytest.raises(EngineNotFoundError):
        await lib.add("local", name="f", version="1", path=str(tmp_path / "nope"))
    for path in ("relative/path", "\\\\server\\share\\x", ""):
        with pytest.raises(BadRequestError):
            await lib.add("local", name="f", version="1", path=path)
    assert ran == []


def archive_bytes(tmp_path: Path, *names: str) -> bytes:
    target = tmp_path / "build.zip"
    with zipfile.ZipFile(target, "w") as handle:
        handle.writestr(BIN_NAME, b"stub")
        handle.writestr("llama.dll", library_bytes(*names))
        handle.writestr("../escape.txt", b"out")
    return target.read_bytes()


def serve(lib: EngineLibrary, answers: dict[str, httpx.Response]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return answers.get(str(request.url), httpx.Response(404))

    lib.engines._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    lib.url_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_a_url_needs_https_and_the_right_checksum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = library(tmp_path)
    fake_program(monkeypatch, lib.engines)
    blob = archive_bytes(tmp_path, "k2-horizon")
    url = "https://example.test/k2.zip"
    serve(lib, {url: httpx.Response(200, content=blob)})
    good = hashlib.sha256(blob).hexdigest()
    for bad_url, digest in (("http://example.test/k2.zip", good), (url, None), (url, "abc")):
        with pytest.raises(BadRequestError):
            await lib.add("url", name="f", version="1", url=bad_url, sha256=digest)
    with pytest.raises(EngineChecksumError):
        await lib.add("url", name="f", version="1", url=url, sha256="0" * 64)
    assert not lib.engines.engine_dir("f-1").exists()
    row = await lib.add("url", name="f", version="1", url=url, sha256=good.upper())
    assert row["verified"] is True and row["origin"] == "example.test/k2.zip"
    assert not (lib.engines.engines_dir / "escape.txt").exists()
    assert not any(lib.config.downloads_dir.glob("*k2.zip*")), "the archive was left behind"


async def test_a_fork_release_is_checked_against_github_and_can_be_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = library(tmp_path)
    fake_program(monkeypatch, lib.engines)
    blob = archive_bytes(tmp_path, "k2-horizon")
    api = "https://api.github.com/repos/someone/llama.cpp/releases/tags/v1"
    asset = {
        "name": "win-build.zip",
        "browser_download_url": "https://example.test/win-build.zip",
        "size": len(blob),
        "digest": "sha256:" + hashlib.sha256(blob).hexdigest(),
    }
    serve(
        lib,
        {
            api: httpx.Response(200, json={"assets": [asset]}),
            asset["browser_download_url"]: httpx.Response(200, content=blob),  # type: ignore[dict-item]
        },
    )
    with pytest.raises(EngineNotFoundError, match=r"win-build\.zip"):
        await lib.add("github", name="k2", repo="someone/llama.cpp", release="v1")
    row = await lib.add(
        "github", name="k2", repo="someone/llama.cpp", release="v1", asset="win-build.zip"
    )
    assert (row["tag"], row["source"], row["verified"]) == ("k2-v1", "fork", True)
    with pytest.raises(BadRequestError):
        await lib.add("github", name="k3", repo="https://github.com/x/y", release="v1")


# ---------------------------------------------------------------------------
# Health, removal, rollback
# ---------------------------------------------------------------------------


async def test_a_changed_file_fails_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = library(tmp_path)
    fake_program(monkeypatch, lib.engines)
    await lib.add(
        "local", name="f", version="1", path=str(build_folder(tmp_path / "s", "k2-horizon"))
    )
    (lib.engines.engine_dir("f-1") / "llama.dll").write_bytes(library_bytes("k2-horizon", "x"))
    health = await lib.check("f-1")
    assert health["state"] == "failed" and "llama.dll" in health["summary"]
    assert lib.choose(k2()).source == "default", "a damaged build was still chosen"


async def test_an_older_install_can_be_checked_without_a_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = library(tmp_path)
    fake_program(monkeypatch, lib.engines)
    assert not (lib.engines.engine_dir("b100") / ABOUT_FILE).exists()
    health = await lib.check("b100")
    assert health["state"] == "ok"
    row = lib.row(lib.engines.get("b100"))  # type: ignore[arg-type]
    assert row["source"] == "official" and row["health"]["state"] == "ok"


def test_a_build_in_use_is_not_removed_or_pruned(tmp_path: Path) -> None:
    lib = library(tmp_path)
    for tag in ("b200", "b300", "b400", "b500"):
        install(lib, tag, "qwen35")
    pinned = qwen()
    pinned.settings.engine_tag = "b200"
    lib.models = lambda: [pinned]
    lib.engines.tag_in_use = lambda tag: ["x/y"] if tag == "b300" else []
    rule = lib.add_rule("b400", architecture="gemma4")
    for tag, words in (("b100", "default"), ("b200", OK), ("b300", "x/y"), ("b400", rule.id)):
        with pytest.raises(EngineInUseError, match=words):
            lib.remove(tag)
    from studioforge.core.engine_library import protected_tags

    lib.engines.protected = lambda: protected_tags(
        lib, [info.tag for info in lib.engines.installed()]
    )
    assert lib.engines.prune(keep=0) == ["b500"]
    assert {i.tag for i in lib.engines.installed()} == {"b100", "b200", "b300", "b400"}


def test_pruning_says_first_and_keeps_what_is_needed(tmp_path: Path) -> None:
    lib = library(tmp_path)
    for tag in ("b200", "b300", "b400", "b500", "b600"):
        install(lib, tag, "qwen35")
    install(lib, "fork-1", "qwen35")
    About(source="fork", name="fork").write(lib.engines.engine_dir("fork-1"))
    lib.engines.set_active("b200")
    pinned = qwen()
    pinned.settings.engine_tag = "b300"
    lib.models = lambda: [pinned]
    plan = lib.prune(1)
    assert [row["tag"] for row in plan["removed"]] == ["b500", "b400"]
    assert len(lib.engines.installed()) == 7, "a dry run removed something"
    assert lib.prune(1, dry_run=False)["freed_bytes"] > 0
    left = {info.tag for info in lib.engines.installed()}
    assert left == {"b100", "b200", "b300", "b600", "fork-1"}
    with pytest.raises(BadRequestError):
        lib.prune(0)


def test_an_unused_build_is_removed(tmp_path: Path) -> None:
    lib = library(tmp_path)
    install(lib, "b200", "k2-horizon")
    assert lib.choose(k2()).tag == "b200"
    assert lib.remove("b200")["freed_bytes"] > 0
    assert not lib.engines.engine_dir("b200").exists()
    assert lib.choose(k2()).source == "default"
    with pytest.raises(EngineNotFoundError):
        lib.remove("b200")


def test_the_previous_default_is_remembered(tmp_path: Path) -> None:
    lib = library(tmp_path)
    install(lib, "b200", "qwen35")
    assert lib.previous_default() is None
    lib.engines.set_active("b200")
    lib.engines.set_active("b200")
    assert lib.previous_default() == "b100"
    lib.engines.set_active("b100")
    assert lib.previous_default() == "b200"


def test_a_custom_build_is_never_the_fallback_default(tmp_path: Path) -> None:
    lib = library(tmp_path)
    install(lib, "zz-fork-1", "qwen35")
    (lib.engines.engines_dir / "active.json").unlink()
    lib.config.engine.pinned_tag = "b999"
    assert lib.engines.active().tag == "b100"  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# What the review of 2026-12-23 found, one test each
# ---------------------------------------------------------------------------

windows_only = pytest.mark.skipif(
    engine_mod.os.name != "nt", reason="the file system tells B100 from b100"
)


@windows_only
@pytest.mark.parametrize("spelling", ["B100", "b100.", "b100 "])
def test_another_spelling_does_not_get_past_the_guards(tmp_path: Path, spelling: str) -> None:
    """``DELETE /api/engines/B100`` deleted the default engine b100."""
    lib = library(tmp_path)
    install(lib, "b200", "qwen35")
    with pytest.raises((EngineInUseError, EngineNotFoundError)):
        lib.remove(spelling)
    assert lib.engines.engine_dir("b100").is_dir()


@windows_only
def test_a_build_a_model_runs_on_or_pins_stays_whatever_the_spelling(tmp_path: Path) -> None:
    lib = library(tmp_path)
    for tag in ("b200", "b300", "b400", "b500"):
        install(lib, tag, "qwen35")
    judge = qwen()
    judge.settings.engine_tag = "B200"  # saved with another spelling, long ago
    busy = make_record("x/loading", "qwen35")
    busy.settings.engine_tag = "b400"
    lib.models = lambda: [judge, busy]
    lib.loading = lambda: {"x/loading"}
    lib.engines.tag_in_use = lambda tag: ["x/running"] if tag == "b300" else []
    lib.add_rule("B500", architecture="gemma4")
    assert lib.rules()[0].engine_tag == "b500", "the rule kept a spelling of its own"
    for spelling, who in (("B200", OK), ("b200", OK), ("B300", "x/running"), ("B400", "x/loading")):
        with pytest.raises(EngineInUseError, match=who):
            lib.remove(spelling)
    with pytest.raises(EngineInUseError, match="rule"):
        lib.remove("B500")
    assert lib.choose(judge).tag == "b200"


@windows_only
def test_a_pin_with_a_trailing_dot_protects_the_build_it_runs(tmp_path: Path) -> None:
    lib = library(tmp_path)
    install(lib, "b200", "qwen35")
    judge = qwen()
    judge.settings.engine_tag = "b200."
    lib.models = lambda: [judge]
    assert lib.engines.server_binary("b200.") == lib.engines.server_binary("b200")
    assert lib.choose(judge).tag == "b200"
    with pytest.raises(EngineInUseError, match=OK):
        lib.remove("b200")


def test_a_rules_file_locked_right_after_an_edit_or_at_the_first_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = library(tmp_path)
    install(lib, "b200", "qwen35")
    lib.add_rule("b200", architecture="qwen35")
    real = Path.read_text

    def locked(self: Path, *args: Any, **kwargs: Any) -> str:
        if self.name == "rules.json":
            raise PermissionError(13, "used by another process")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", locked)
    assert lib.choose(qwen()).source == "rule"
    fresh = EngineLibrary(EngineManager(lib.config))
    with pytest.raises(EngineInUseError, match="could not be read"):
        fresh.remove("b200")
    assert fresh.prune(1)["removed"] == []
    monkeypatch.setattr(Path, "read_text", real)
    assert fresh.choose(qwen()).source == "rule"


def test_a_build_made_the_default_during_its_removal_is_put_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = library(tmp_path)
    install(lib, "b200", "qwen35")
    rename = Path.rename

    def racing(self: Path, target: Any) -> Path:
        if self.name == "b200":
            lib.engines.set_active("b200")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", racing)
    with pytest.raises(EngineInUseError, match="default"):
        lib.remove("b200")
    assert lib.engines.active().tag == "b200"  # type: ignore[union-attr]


@windows_only
async def test_the_default_is_saved_as_the_folder_is_spelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, token = app_with_engines(tmp_path)
    fake_program(monkeypatch, app.state.engine_manager)
    client = TestClient(app, client=LAN, headers=bearer(token))
    for route in ("/api/engine/activate", "/api/engines/B200/default"):
        assert client.post(route, json={"tag": "B200"}).json()["tag"] == "b200"
    assert app.state.config.engine.pinned_tag == "b200"
    assert client.get("/api/engine").json()["drift"] is None
    assert client.delete("/api/engines/B200").status_code == 409
    assert [e["is_default"] for e in client.get("/api/engines").json()["engines"]].count(True) == 1


def test_a_rules_file_that_cannot_be_read_for_a_moment_loses_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A backup tool held the file; the rules were gone until it changed again."""
    lib = library(tmp_path)
    install(lib, "b200", "qwen35")
    lib.add_rule("b200", architecture="qwen35")
    path = lib.engines.engines_dir / "rules.json"
    assert len(lib.rules()) == 1
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    real = Path.read_text

    def locked(self: Path, *args: Any, **kwargs: Any) -> str:
        if self.name == "rules.json":
            raise PermissionError(13, "used by another process")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", locked)
    assert lib.choose(qwen()).source == "rule"
    with pytest.raises(EngineInUseError):
        lib.remove("b200")
    with pytest.raises(EngineError, match="nothing was changed"):
        lib.add_rule("b200", architecture="gemma4")
    monkeypatch.setattr(Path, "read_text", real)
    lib.add_rule("b200", architecture="gemma4")
    assert len(lib.rules()) == 2


def test_a_byte_order_mark_or_one_bad_row_costs_no_other_rule(tmp_path: Path) -> None:
    lib = library(tmp_path)
    install(lib, "b200", "qwen35")
    rows = [
        {"id": "bad", "architecture": "x"},
        "nonsense",
        {"id": "good", "engine_tag": "b200", "architecture": "qwen35"},
    ]
    (lib.engines.engines_dir / "rules.json").write_text(
        json.dumps({"rules": rows}), encoding="utf-8-sig"
    )
    assert [rule.id for rule in lib.rules()] == ["good"]


def test_a_listing_reads_the_engine_files_once_however_many_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = library(tmp_path)
    install(lib, "b200", "k2-horizon")
    lib.add_rule("b200", model="nobody/*")
    pinned = make_record("x/pinned", "qwen35")
    pinned.settings.engine_tag = "b200"
    models = [make_record(f"x/{n}", "qwen35") for n in range(200)] + [pinned, k2()]
    lib.choose(k2())  # the tables are read ahead in the server
    calls: list[str] = []
    for name in ("active", "get", "architecture_table", "installed"):
        real = getattr(lib.engines, name)

        def counted(*args: Any, _real: Any = real, _name: str = name, **kwargs: Any) -> Any:
            calls.append(_name)
            return _real(*args, **kwargs)

        monkeypatch.setattr(lib.engines, name, counted)
    memo: dict[Any, Any] = {}
    choices = [lib.choose(record, memo=memo) for record in models]
    assert [c.source for c in choices[-2:]] == ["pin", "automatic"]
    assert len(calls) <= 8, calls


async def test_a_url_download_carries_no_github_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "not-a-real-one")
    lib = library(tmp_path)
    fake_program(monkeypatch, lib.engines)
    seen: list[httpx.Headers] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers)
        return httpx.Response(500)

    plain = httpx.AsyncClient

    def client(**kwargs: Any) -> httpx.AsyncClient:
        return plain(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr("studioforge.core.engine_library.httpx.AsyncClient", client)
    url = "https://example.test/a.zip?sig=secret"
    with pytest.raises(EngineError) as caught:
        await lib.add("url", name="f", version="1", url=url, sha256="0" * 64)
    assert seen and "authorization" not in seen[0]
    shown = caught.value.message + str(lib.engines.install_progress)
    assert "example.test/a.zip" in shown and "secret" not in shown


async def test_a_check_does_not_bring_a_removed_build_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = library(tmp_path)
    install(lib, "b200", "qwen35")

    async def capture(binary: Path, args: Any) -> tuple[int, str]:
        if lib.engines.engine_dir("b200").exists():
            lib.remove("b200")
        return 0, VERSION

    monkeypatch.setattr(lib.engines, "_capture", capture)
    with pytest.raises(EngineNotFoundError, match="while it was being checked"):
        await lib.check("b200")
    About(name="late").read(tmp_path)  # a record that is not there is an empty one
    with pytest.raises(OSError):
        About(name="late").write(lib.engines.engine_dir("b200"))
    assert not lib.engines.engine_dir("b200").exists()


async def test_read_only_files_are_no_obstacle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = library(tmp_path)
    fake_program(monkeypatch, lib.engines, version="")
    folder = build_folder(tmp_path / "s", "k2-horizon")
    (folder / "llama.dll").chmod(0o444)
    with pytest.raises(EngineIncompatibleError):
        await lib.add("local", name="f", version="1", path=str(folder))
    fake_program(monkeypatch, lib.engines)
    await lib.add("local", name="f", version="1", path=str(folder))
    lib.remove("f-1")
    assert {p.name for p in lib.engines.engines_dir.iterdir()} == {"b100", "active.json"}


def test_a_choice_whose_folder_was_deleted_by_hand_is_made_again(tmp_path: Path) -> None:
    lib = library(tmp_path)
    install(lib, "b200", "k2-horizon")
    install(lib, "b300", "k2-horizon")
    assert lib.choose(k2()).tag == "b300"
    engine_mod.shutil.rmtree(lib.engines.engine_dir("b300"))
    assert lib.choose(k2()).tag == "b200"


def test_the_only_build_a_model_can_use_is_not_removed(tmp_path: Path) -> None:
    lib = library(tmp_path)
    install(lib, "b200", "k2-horizon")
    lib.models = lambda: [k2(), qwen()]
    assert lib.users("b200")["automatic"] == [K2]
    with pytest.raises(EngineInUseError, match="only engine here that can load"):
        lib.remove("b200")
    install(lib, "b300", "k2-horizon")
    assert lib.choose(k2()).tag == "b300"
    lib.remove("b300")  # b200 takes over
    assert lib.choose(k2()).tag == "b200"


@pytest.mark.parametrize("why", ["no-gpu", "other-backend", "failed-load"])
def test_an_unsuitable_build_is_not_chosen(tmp_path: Path, why: str) -> None:
    lib = library(tmp_path)
    install(lib, "b200", "k2-horizon")
    folder = lib.engines.engine_dir("b200")
    health: dict[str, Any] = {"state": "ok", "summary": "fine", "checks": []}
    if why == "no-gpu":
        health |= {"state": "warning", "checks": [{"check": "devices", "state": "warning"}]}
    elif why == "other-backend":
        (lib.engines.engine_dir("b100") / "ggml-cuda.dll").write_bytes(b"x")
    else:
        (folder / "engine.json").write_text('{"smoke_result": "failed"}', encoding="utf-8")
    About(health=health).write(folder)
    lib.forget()
    assert lib.choose(k2()).source == "default"


async def test_a_planted_library_fails_the_check_and_a_folder_is_never_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = library(tmp_path)
    fake_program(monkeypatch, lib.engines)
    folder = build_folder(tmp_path / "s", "k2-horizon")
    digest = hashlib.sha256(b"stub").hexdigest()
    row = await lib.add("local", name="f", version="1", path=str(folder), sha256=digest)
    assert row["verified"] is False
    (lib.engines.engine_dir("f-1") / "version.dll").write_bytes(b"MZ")
    assert "version.dll" in (await lib.check("f-1"))["summary"]


def test_a_rule_to_a_build_that_cannot_load_the_model_says_so(tmp_path: Path) -> None:
    lib = library(tmp_path)
    install(lib, "b200", "gemma4")
    rule = lib.add_rule("b200", model="pub/*")
    assert lib.rule_effect(rule, [qwen(), k2()]) == ([OK], [OK])
    hint = lib.suggestion(qwen())
    assert hint is not None and rule.id in hint["text"] and hint["action"] == "unpin"


# ---------------------------------------------------------------------------
# Over HTTP
# ---------------------------------------------------------------------------


def app_with_engines(tmp_path: Path, **engine: Any) -> tuple[Any, str]:
    app = make_app(tmp_path, engine={"pinned_tag": "b100", **engine})
    for tag, names in (("b100", ("qwen35",)), ("b200", ("qwen35", "k2-horizon"))):
        make_engine(app.state.config.engines_dir, tag, *names)
    app.state.engine_manager.set_active("b100")
    return app, app.state.accounts.create_key("admin", "admin")[1]


def test_who_may_add_a_custom_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app, token = app_with_engines(tmp_path)
    fake_program(monkeypatch, app.state.engine_manager)
    body = {"source": "local", "name": "f", "version": "1"}
    body["path"] = str(build_folder(tmp_path / "s"))
    lan = TestClient(app, client=LAN)
    here = TestClient(app, client=LOOPBACK)
    refused = lan.post("/api/engines/add", json=body, headers=bearer(token))
    assert refused.status_code == 403
    assert refused.json()["error"]["code"] == "engine_source_not_allowed"
    weaker = app.state.accounts.create_key("user", "inference")[1]
    assert here.post("/api/engines/add", json=body, headers=bearer(weaker)).status_code == 403
    assert here.post("/api/engines/add", json=body, headers=bearer(token)).status_code == 200
    # The policy itself cannot be loosened from the network.
    loosen = lan.patch(
        "/api/config", json={"engine.custom_engines": "admin"}, headers=bearer(token)
    )
    assert loosen.status_code >= 400
    assert app.state.config.engine.custom_engines == "local"
    app.state.config.engine.custom_engines = "off"
    assert here.post("/api/engines/add", json=body, headers=bearer(token)).status_code == 403


def test_the_pin_of_a_model_that_is_not_listed_still_counts_and_can_be_cleared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A script moves model files between drives: for a while a pinned model is gone."""
    app, token = app_with_engines(tmp_path)
    fake_program(monkeypatch, app.state.engine_manager)
    app.state.db.save_model_settings("x/judge", {"engine_tag": "B200", "ctx_size": 4096})
    client = TestClient(app, client=LAN, headers=bearer(token))
    if engine_mod.os.name == "nt":  # elsewhere B200 is another folder, and b200 would go
        refused = client.delete("/api/engines/b200")
        assert refused.status_code == 409 and "x/judge" in refused.json()["error"]["message"]
    app.state.db.save_model_settings("x/judge", {"engine_tag": "b200", "ctx_size": 4096})
    refused = client.delete("/api/engines/b200")
    assert refused.status_code == 409 and "not listed right now" in refused.text
    assert client.put("/api/models/x/judge/engine", json={"engine_tag": "b200"}).status_code == 404
    cleared = client.put("/api/models/x/judge/engine", json={"engine_tag": None})
    assert cleared.json() == {"model_id": "x/judge", "pinned": None, "listed": False}
    assert app.state.db.get_model_settings("x/judge")["ctx_size"] == 4096
    assert client.put("/api/models/x/none/engine", json={"engine_tag": None}).status_code == 404
    assert client.delete("/api/engines/b200").status_code == 200


def test_default_rollback_and_the_older_routes_agree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, token = app_with_engines(tmp_path)
    fake_program(monkeypatch, app.state.engine_manager)
    client = TestClient(app, client=LAN, headers=bearer(token))
    assert client.post("/api/engines/rollback").status_code == 409
    old = client.post("/api/engine/activate", json={"tag": "b200"}).json()
    assert old["tag"] == "b200" and old["previous"] == "b100"
    body = client.get("/api/engines").json()
    assert (body["default"], body["previous_default"]) == ("b200", "b100")
    assert client.post("/api/engines/rollback").json()["tag"] == "b100"
    status = client.get("/api/engine").json()
    assert status["active"]["tag"] == status["pinned_tag"] == "b100" and status["drift"] is None
    assert client.post("/api/engines/b200/default").json()["tag"] == "b200"
    assert client.post("/api/engines/nope/default").status_code == 404
    assert client.delete("/api/engines/b200").json()["error"]["code"] == "engine_in_use"
    assert client.get("/api/engines/..%2f..%2fetc").status_code == 404


def test_pinning_one_model_over_http(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app, token = app_with_engines(tmp_path)
    fake_program(monkeypatch, app.state.engine_manager)
    record = make_record("pub/K2", "k2-horizon")
    saved: list[Any] = []

    def save(model_id: str, settings: Any) -> ModelRecord:
        saved.append(settings)
        record.settings = settings
        return record

    registry = app.state.registry
    monkeypatch.setattr(registry, "resolve", lambda name: record if name == record.id else None)
    monkeypatch.setattr(registry, "get", lambda name: record if name == record.id else None)
    monkeypatch.setattr(registry, "all", lambda: [record])
    monkeypatch.setattr(registry, "save_settings", save)
    client = TestClient(app, client=LAN, headers=bearer(token))
    shown = client.get("/api/models/pub/K2/engine").json()
    assert shown["choice"] | {"reason": ""} == {
        "engine_tag": "b200",
        "source": "automatic",
        "reason": "",
        "rule_id": None,
    }
    assert {e["tag"]: e["includes_architecture"] for e in shown["engines"]} == {
        "b100": False,
        "b200": True,
    }
    assert client.put("/api/models/pub/K2/engine", json={"engine_tag": "b9"}).status_code == 404
    pinned = client.put("/api/models/pub/K2/engine", json={"engine_tag": "b200"}).json()
    assert pinned["choice"]["source"] == "pin" and saved[-1].engine_tag == "b200"
    assert client.delete("/api/engines/b200").status_code == 409
    cleared = client.put("/api/models/pub/K2/engine", json={"engine_tag": None}).json()
    assert "error" not in cleared, cleared
    assert cleared["pinned"] is None
    rule = client.post(
        "/api/engines/rules", json={"engine_tag": "b200", "architecture": "k2-horizon"}
    ).json()
    assert rule["affects"] == ["pub/K2"]
    assert client.delete(f"/api/engines/rules/{rule['id']}").status_code == 200
