"""``sfctl engine``: every command against the real management API, in process (D98).

The engines are folders with a fake ``llama-server`` and a library whose strings
name the architectures it "knows", so choosing, pinning, rules and removal run the
server's own code. Nothing here starts a program, a server or a download.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from studioforge.api.app import build_state, create_app
from studioforge.config import Config
from tests.unit.test_arch_probe import make_engine
from tests.unit.test_gguf import llm_kv, write_gguf

COMPANION_SRC = Path(__file__).resolve().parents[2] / "packages/studioforge-companion/src"
if str(COMPANION_SRC) not in sys.path:
    sys.path.insert(0, str(COMPANION_SRC))

from studioforge_companion import cli  # noqa: E402
from studioforge_companion.client import StudioForgeClient  # noqa: E402
from studioforge_companion.config import ServerProfile  # noqa: E402

OLD, NEW, FORK = "b11000", "b12000", "acme-fork-v2"
MODEL = "pub/Tiny-GGUF/Tiny-Q8_0"

Run = Callable[..., Any]


@pytest.fixture()
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    from studioforge.core.gpu import reset_probe

    for key in list(os.environ):
        if key.startswith("SF_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SF_GPU_PROBE", "null")
    reset_probe()
    config = Config(
        data_dir=tmp_path / "data",
        models={"dir": tmp_path / "models"},
        engine={"pinned_tag": OLD},
        gui={"enabled": False},
        watchdog={"enabled": False},
        logging={"level": "ERROR"},
    )
    config.source_path = tmp_path / "config.yaml"
    config.ensure_dirs()
    folder = tmp_path / "models" / "pub" / "Tiny-GGUF"
    folder.mkdir(parents=True)
    kv = llm_kv("k2-horizon")  # not one every build knows
    write_gguf(folder / "Tiny-Q8_0.gguf", kv, [("blk.0.attn_q.weight", (64, 64), 8)])
    built = build_state(config)
    built.registry.scan()
    arch = built.registry.get(MODEL).architecture
    for age, (tag, names) in enumerate(((OLD, ()), (NEW, (arch,)), (FORK, (arch,)))):
        directory = make_engine(config.engines_dir, tag, *names).parent
        (directory / "engine.json").write_text(
            json.dumps({"tag": tag, "variant": "cuda-13.3", "installed_at": 1000 + age}), "utf-8"
        )
    (config.engines_dir / FORK / "about.json").write_text(
        json.dumps(
            {"name": "Acme fork", "version": "v2", "source": "fork", "origin": "acme/llama.cpp"}
        ),
        "utf-8",
    )
    built.engine_manager.set_active(OLD)
    built.arch = arch
    yield built
    built.db.close()
    reset_probe()


@pytest.fixture()
def sfctl(state: Any, monkeypatch: pytest.MonkeyPatch) -> Run:
    app = create_app(state.config, state=state, start_background=False)
    monkeypatch.setattr(cli, "_ENGINE_POLL_S", 0.01)
    monkeypatch.setenv("COLUMNS", "100")

    def call(*args: str, peer: str = "127.0.0.1") -> Any:
        async def go(work: Any) -> Any:
            async with StudioForgeClient(ServerProfile(name="t", url="http://127.0.0.1")) as client:
                client.http._transport = httpx.ASGITransport(app=app, client=(peer, 5000))
                return await work(client)

        monkeypatch.setattr(cli, "with_client", lambda work: cli.run(go(work)))
        cli.STATE.json_out = False
        return CliRunner().invoke(cli.app, ["--no-color", "engine", *args])

    return call


def as_json(result: Any) -> Any:
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def test_list_marks_the_default_and_fits_a_hundred_columns(sfctl: Run) -> None:
    sfctl("pin", MODEL, NEW)
    result = sfctl("list")
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert max(len(line) for line in lines) <= 100
    default = next(line for line in lines if OLD in line)
    assert default.lstrip().startswith("*") and "official" in default and "the default" in default
    fork = next(line for line in lines if FORK in line)
    assert "Acme fork" in fork and "fork" in fork and "v2" in fork and "cuda" in fork
    assert "1 pinned" in next(line for line in lines if NEW in line)
    assert {row["tag"] for row in as_json(sfctl("list", "--json"))["engines"]} == {OLD, NEW, FORK}


def test_show_and_edit(sfctl: Run) -> None:
    shown = sfctl("show", FORK).stdout
    assert "acme/llama.cpp" in shown and "health: unknown" in shown
    assert sfctl("edit", FORK).exit_code == 2, "nothing to change is a usage error"
    edited = as_json(sfctl("edit", FORK, "--name", "Acme", "--notes", "for odd models", "--json"))
    assert edited["name"] == "Acme" and edited["notes"] == "for odd models"
    missing = sfctl("show", "nope")
    assert missing.exit_code == 1 and "nope" in missing.output


def test_default_and_rollback(sfctl: Run, state: Any) -> None:
    changed = sfctl("default", NEW)
    assert changed.exit_code == 0, changed.output
    assert f"default engine: {NEW} (was {OLD})" in changed.stdout and "reloaded" in changed.stdout
    assert state.engine_manager.active().tag == NEW
    assert "sfctl engine rollback" in sfctl("list").stdout
    assert f"default engine: {OLD}" in sfctl("rollback").stdout
    assert state.engine_manager.active().tag == OLD


def test_for_says_which_engine_why_and_what_could_load_it(sfctl: Run, state: Any) -> None:
    state.config.engine.auto_select = False
    text = sfctl("for", MODEL).stdout
    assert f"uses {OLD}: it uses the default engine" in text
    assert "this engine cannot load it." in text and f"Includes {state.arch}" in text
    rows = as_json(sfctl("for", MODEL, "--json"))
    assert {e["tag"]: e["includes_architecture"] for e in rows["engines"]} == {
        OLD: False,
        NEW: True,
        FORK: True,
    }


def test_pin_and_unpin(sfctl: Run, state: Any) -> None:
    assert "this model is pinned to it" in sfctl("pin", MODEL, FORK).stdout
    assert state.registry.get(MODEL).settings.engine_tag == FORK
    refused = sfctl("remove", FORK, "--yes")
    assert refused.exit_code == 1 and f"pinned by {MODEL}" in " ".join(refused.output.split())
    assert sfctl("pin", MODEL, "nope").exit_code == 1
    assert as_json(sfctl("unpin", MODEL, "--json"))["pinned"] is None


def test_rules(sfctl: Run) -> None:
    assert "no rules" in sfctl("rules", "list").stdout
    assert sfctl("rules", "add", NEW).exit_code == 2
    added = sfctl("rules", "add", NEW, "--model", "pub/Tiny-*", "--note", "new format")
    assert added.exit_code == 0 and "1 model(s) match now" in added.stdout and MODEL in added.stdout
    listed = sfctl("rules", "list").stdout
    assert "pub/Tiny-*" in listed and NEW in listed and "new format" in listed
    (rule,) = as_json(sfctl("rules", "list", "--json"))["rules"]
    assert "your rule for" in sfctl("for", MODEL).stdout
    assert sfctl("rules", "remove", rule["id"]).exit_code == 0
    assert "no rules" in sfctl("rules", "list").stdout


def test_remove_asks_and_a_failed_check_exits_1(sfctl: Run, state: Any) -> None:
    asked = sfctl("remove", FORK)
    assert asked.exit_code == cli.EXIT_CONFIRM and state.engine_manager.get(FORK) is not None

    async def cannot_run(_binary: Path, _args: list[str], **_kwargs: Any) -> tuple[int, str]:
        return 1, ""

    state.engine_manager._capture = cannot_run
    failed = sfctl("check", FORK)
    assert failed.exit_code == 1 and "health: failed" in failed.stdout
    assert f"{FORK}: failed:" in sfctl("list").stdout, "the reason stands under the table"
    assert "freed" in sfctl("remove", FORK, "--yes").stdout
    assert state.engine_manager.get(FORK) is None


def test_a_rule_to_an_engine_that_cannot_load_the_model_warns(sfctl: Run) -> None:
    added = sfctl("rules", "add", OLD, "--model", "pub/*")
    assert added.exit_code == 0
    text = " ".join(added.output.split())
    assert "does not include the architecture" in text and "sfctl engine rules remove" in text
    fine = sfctl("rules", "add", NEW, "--model", "pub/Tiny-*")
    assert "does not include" not in fine.output


def test_models_that_chose_an_engine_by_themselves_are_shown(
    sfctl: Run, state: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = state.engine_library.users

    def users(tag: str, **kwargs: Any) -> dict[str, list[str]]:
        found = real(tag, **kwargs)
        return {**found, "automatic": [MODEL]} if tag == NEW else found

    monkeypatch.setattr(state.engine_library, "users", users)
    assert "1 automatic" in sfctl("list").stdout
    shown = sfctl("show", NEW).stdout
    assert "chosen automatically by" in shown and MODEL in shown


def test_remove_names_the_files_that_stayed(sfctl: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    from studioforge.core import engine_library

    monkeypatch.setattr(engine_library, "_delete_tree", lambda directory: False)
    done = sfctl("remove", FORK, "--yes")
    assert done.exit_code == 0 and f"_{FORK}.removed-" in "".join(done.output.split())
    assert "delete that folder later" in " ".join(done.output.split())


def test_prune_shows_asks_and_removes(sfctl: Run, state: Any) -> None:
    for number in range(6):
        make_engine(state.config.engines_dir, f"b10{number:03d}")
    asked = sfctl("prune", "--keep", "2")
    assert asked.exit_code == cli.EXIT_CONFIRM and "b11000  stays: the default" in asked.stdout
    assert "6 engine(s) to remove" in asked.stdout and len(state.engine_manager.installed()) == 9
    assert as_json(sfctl("prune", "--dry-run", "--json"))["dry_run"] is True
    assert len(state.engine_manager.installed()) == 9
    done = as_json(sfctl("prune", "--keep", "2", "--yes", "--json"))
    assert len(done["removed"]) == 6 and done["dry_run"] is False
    assert "nothing to remove" in sfctl("prune", "--keep", "2").stdout
    assert {OLD, NEW, FORK} <= {info.tag for info in state.engine_manager.installed()}


@pytest.mark.parametrize(
    "args",
    [
        (),
        ("--github", "acme/llama.cpp"),
        ("--url", "https://example.com/a.zip"),
        ("--url", "https://example.com/a.zip", "--sha256", "0" * 64, "--path", "/x"),
        ("--path", "/x", "--release", "v1"),
    ],
)
def test_add_refuses_a_half_given_source_before_asking_the_server(sfctl: Run, args: Any) -> None:
    assert sfctl("add", *args).exit_code == 2


def test_add_sends_the_source_and_shows_progress_and_the_result(
    sfctl: Run, state: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[dict[str, Any]] = []
    state.engine_manager.install_progress = {"tag": "old", "updated_at": 1.0, "done": True}

    async def add(**kwargs: Any) -> dict[str, Any]:
        sent.append(kwargs)
        for fraction in (0.2, 0.9):
            state.engine_manager._note_progress(FORK, "download", fraction)
            await asyncio.sleep(0.05)
        return state.engine_library.row(state.engine_manager.get(FORK), detail=True)

    monkeypatch.setattr(state.engine_library, "add", add)
    done = sfctl("add", "--github", "acme/llama.cpp", "--release", "v2", "--asset", "win.zip")
    assert done.exit_code == 0, done.output
    assert f"added {FORK}" in done.stdout and f"sfctl engine pin <model> {FORK}" in done.stdout
    assert sent[0]["source"] == "github" and sent[0]["repo"] == "acme/llama.cpp"
    assert sent[0]["name"] == "acme" and sent[0]["asset"] == "win.zip"

    as_json(sfctl("add", "--path", "/builds/mine/llama-server", "--json"))
    assert sent[1]["source"] == "local" and sent[1]["name"] == "mine"


def test_add_from_another_machine_is_refused_in_the_servers_words(
    sfctl: Run, state: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    state.config.engine.custom_engines = "off"
    refused = sfctl("add", "--path", "/x", "--name", "x")
    assert refused.exit_code == 1 and "engine.custom_engines: off" in refused.output
    assert "--api-key" not in refused.output, "a key would not help"


def test_install_reports_a_failure_as_the_server_words_it(
    sfctl: Run, state: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studioforge.core.engine import EngineError

    async def install(tag: str, **_kwargs: Any) -> Any:
        if tag == NEW:
            return state.engine_manager.get(NEW)
        raise EngineError(f"release {tag} has no asset for this system")

    monkeypatch.setattr(state.engine_manager, "install", install)
    failed = sfctl("install", "b1")
    assert failed.exit_code == 1 and "release b1 has no asset for this system" in failed.output
    done = sfctl("install", NEW)
    assert f"sfctl engine pin <model> {NEW}" in done.stdout
    assert state.engine_manager.active().tag == OLD, "installing changes no default"
    assert "default engine" in sfctl("install", NEW, "--default").stdout
    assert state.engine_manager.active().tag == NEW


def test_releases_marks_what_is_installed(
    sfctl: Run, state: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def releases(_limit: int) -> list[str]:
        return ["b13000", NEW]

    monkeypatch.setattr(state.engine_manager, "list_releases", releases)
    text = sfctl("releases").stdout
    assert f"{NEW}  installed" in text and "b13000  installed" not in text


def test_a_running_model_is_told_to_reload() -> None:
    from rich.console import Console

    console = Console(record=True, width=200, file=io.StringIO())
    before, cli.STATE.console = cli.STATE.console, console
    try:
        cli._print_model_engine(
            {
                "model_id": MODEL,
                "choice": {"engine_tag": NEW, "reason": "this model is pinned to it"},
                "running": OLD,
                "reload_needed": True,
            }
        )
    finally:
        cli.STATE.console = before
    text = console.export_text()
    assert f"running on {OLD} now" in text and f"sfctl models load {MODEL} --force" in text


def test_an_install_may_take_longer_than_the_profile_allows() -> None:
    seen: list[Any] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.extensions["timeout"]["read"])
        return httpx.Response(200, json={})

    async def go() -> None:
        profile = ServerProfile(name="t", url="http://127.0.0.1", timeout_s=5)
        async with StudioForgeClient(profile) as client:
            client.http._transport = httpx.MockTransport(handler)
            await client.engine_install("b1")
            await client.engines()

    started = time.monotonic()
    asyncio.run(go())
    assert seen == [3600.0, 5.0] and time.monotonic() - started < 5
