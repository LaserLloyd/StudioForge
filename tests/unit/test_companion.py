"""Tests for the ``studioforge-companion`` package (``sfctl``).

The companion is a **separate distribution** (``packages/studioforge-companion``)
that deliberately does not depend on ``studioforge``, so it is not installed
into this repo's venv and is not on ``sys.path`` by default. Rather than add it
to the root ``pyproject.toml`` -- which would couple the server's dependency set
to the client's and defeat the split -- its ``src`` directory is prepended here.

Most of the suite runs against a **real server**: the actual FastAPI app from
``studioforge.api.app.create_app`` under uvicorn in a background thread, with a
real API key, mirroring ``tests/contract/conftest.py``. A stub would not prove
the thing that matters -- that the client parses the server's real error
envelope, real auth rejection and real payload shapes.

The MCP proxy is tested against two **real MCP servers** started in-process
(``mcp.server.mcpserver.MCPServer`` over streamable HTTP), because the whole
point of the proxy is transport behaviour: what happens to the merged tool list
when one upstream is down.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import typer

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPANION_SRC = REPO_ROOT / "packages" / "studioforge-companion" / "src"
if str(COMPANION_SRC) not in sys.path:
    sys.path.insert(0, str(COMPANION_SRC))

from studioforge_companion import cli as cli_module  # noqa: E402
from studioforge_companion.client import (  # noqa: E402
    ApiError,
    AuthFailed,
    ServerUnreachable,
    StudioForgeClient,
)
from studioforge_companion.config import (  # noqa: E402
    CompanionConfig,
    CompanionConfigError,
    ServerProfile,
    config_path,
    load_companion_config,
    normalize_url,
    redact,
    save_companion_config,
    set_value,
)
from studioforge_companion.mcp_proxy import (  # noqa: E402
    RECOVERY_PREFIX,
    McpProxy,
    Upstream,
    expose_name,
)
from typer.testing import CliRunner  # noqa: E402

API_KEY = "sf-companion-test-key-9f3a"
TINY_MODEL_ID = "tiny-test-model"

on_posix = pytest.mark.skipif(os.name == "nt", reason="POSIX file modes only")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


def test_config_round_trip_multiple_servers(tmp_path: Path) -> None:
    path = tmp_path / "companion.toml"
    cfg = CompanionConfig(
        default="rig",
        servers={
            "rig": ServerProfile(
                name="rig",
                url="http://100.64.0.3:1234",
                api_key="sf-secret-key-value",
                watchdog_url="http://100.64.0.3:9999",
                timeout_s=42.0,
            ),
            "laptop": ServerProfile(name="laptop", url="http://192.168.1.50:1234"),
        },
    )
    saved = save_companion_config(cfg, path)
    assert saved == path

    loaded = load_companion_config(path)
    assert loaded.default == "rig"
    assert set(loaded.servers) == {"rig", "laptop"}
    rig = loaded.servers["rig"]
    assert rig.name == "rig"
    assert rig.url == "http://100.64.0.3:1234"
    assert rig.api_key == "sf-secret-key-value"
    assert rig.watchdog_url == "http://100.64.0.3:9999"
    assert rig.timeout_s == 42.0
    assert loaded.servers["laptop"].api_key is None


def test_load_missing_file_is_empty(tmp_path: Path) -> None:
    cfg = load_companion_config(tmp_path / "nope.toml")
    assert cfg.servers == {}
    assert cfg.default is None


def test_profile_resolution_default_and_single(tmp_path: Path) -> None:
    cfg = CompanionConfig(
        default="rig",
        servers={
            "rig": ServerProfile(name="rig", url="http://a:1234"),
            "laptop": ServerProfile(name="laptop", url="http://b:1234"),
        },
    )
    assert cfg.profile().name == "rig"
    assert cfg.profile("laptop").name == "laptop"

    single = CompanionConfig(servers={"only": ServerProfile(name="only", url="http://c:1234")})
    assert single.profile().name == "only"


def test_profile_unknown_name_lists_known_names() -> None:
    cfg = CompanionConfig(
        servers={
            "rig": ServerProfile(name="rig", url="http://a:1234"),
            "laptop": ServerProfile(name="laptop", url="http://b:1234"),
        }
    )
    with pytest.raises(CompanionConfigError) as info:
        cfg.profile("desktop")
    message = str(info.value)
    assert "desktop" in message
    assert "rig" in message and "laptop" in message
    assert info.value.exit_code == 2


def test_profile_no_servers_is_actionable() -> None:
    with pytest.raises(CompanionConfigError) as info:
        CompanionConfig().profile()
    assert "sfctl servers add" in str(info.value)


def test_profile_ambiguous_without_default() -> None:
    cfg = CompanionConfig(
        servers={
            "a": ServerProfile(name="a", url="http://a:1234"),
            "b": ServerProfile(name="b", url="http://b:1234"),
        }
    )
    with pytest.raises(CompanionConfigError) as info:
        cfg.profile()
    assert "servers use" in str(info.value)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("host:1234", "http://host:1234"),
        ("http://host:1234/", "http://host:1234"),
        ("https://host/", "https://host"),
        ("  100.64.0.3:1234  ", "http://100.64.0.3:1234"),
        ("http://host:1234", "http://host:1234"),
    ],
)
def test_url_normalization(raw: str, expected: str) -> None:
    assert normalize_url(raw) == expected


@pytest.mark.parametrize("raw", ["http://host:1234/api", "host:1234/v1", "ftp://host", ""])
def test_url_normalization_rejects(raw: str) -> None:
    with pytest.raises(CompanionConfigError):
        normalize_url(raw)


def test_watchdog_url_derivation() -> None:
    profile = ServerProfile(name="rig", url="http://100.64.0.3:1234")
    assert profile.effective_watchdog_url == "http://100.64.0.3:1235"
    assert profile.watchdog_mcp_url == "http://100.64.0.3:1235/mcp"
    assert profile.mcp_url == "http://100.64.0.3:1234/mcp"
    assert profile.api_base == "http://100.64.0.3:1234/api"
    assert profile.openai_base == "http://100.64.0.3:1234/v1"

    explicit = ServerProfile(
        name="rig", url="http://100.64.0.3:1234", watchdog_url="http://other:4321"
    )
    assert explicit.effective_watchdog_url == "http://other:4321"

    # watchdog.port is its own setting (default 1235), not server.port + 1: a
    # gateway moved off 1234 still has its watchdog on 1235.
    moved = ServerProfile(name="rig", url="http://100.64.0.3:2234")
    assert moved.effective_watchdog_url == "http://100.64.0.3:1235"

    no_port = ServerProfile(name="rig", url="https://rig.example.com")
    assert no_port.effective_watchdog_url == "https://rig.example.com:1235"


def test_the_watchdog_port_the_server_reports_is_preferred(tmp_path: Path) -> None:
    profile = ServerProfile(name="rig", url="http://100.64.0.3:2234")
    reported = profile.with_reported_watchdog_port(4321)
    assert reported.effective_watchdog_url == "http://100.64.0.3:4321"
    assert reported.watchdog_mcp_url == "http://100.64.0.3:4321/mcp"
    assert profile.effective_watchdog_url == "http://100.64.0.3:1235"  # a copy, not a mutation

    # Nonsense from the server changes nothing.
    for bad in (None, 0, 70000, True, "4321"):
        assert profile.with_reported_watchdog_port(bad).effective_watchdog_url.endswith(":1235")

    # An explicit watchdog_url always wins.
    explicit = ServerProfile(
        name="rig", url="http://100.64.0.3:1234", watchdog_url="http://other:9999"
    )
    assert explicit.with_reported_watchdog_port(4321).effective_watchdog_url == "http://other:9999"

    # Session-only: the reported port is never written to the config file.
    path = tmp_path / "companion.toml"
    save_companion_config(CompanionConfig(servers={"rig": reported}), path)
    assert "4321" not in path.read_text(encoding="utf-8")
    assert load_companion_config(path).profile("rig").effective_watchdog_url.endswith(":1235")


@on_posix
def test_saved_config_is_0600(tmp_path: Path) -> None:
    path = tmp_path / "companion.toml"
    save_companion_config(
        CompanionConfig(servers={"rig": ServerProfile(name="rig", url="http://a:1234")}), path
    )
    assert (path.stat().st_mode & 0o777) == 0o600


def test_redact_never_returns_the_key() -> None:
    key = "sf-super-secret-key-1234567890"
    masked = redact(key)
    assert masked is not None
    assert masked != key
    assert key not in masked
    assert len(masked) < len(key)
    assert redact("short") == "***"
    assert redact(None) is None
    assert redact("") is None
    # Not a character of it, and the server's own form, so the two sides can be compared.
    from studioforge.config import redact as server_redact

    assert masked == server_redact(key)
    assert key[:4] not in masked


def test_the_api_key_can_come_from_stdin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SF_COMPANION_CONFIG", str(tmp_path / "companion.toml"))
    key = "sf-i-synthetic-key-0123456789"
    add = ["servers", "add", "rig", "http://127.0.0.1:1234", "--api-key-stdin"]
    result = CliRunner().invoke(cli_module.app, add, input=key + "\n")
    assert result.exit_code == 0, result.output
    assert key not in result.output
    assert load_companion_config().profile("rig").api_key == key
    assert CliRunner().invoke(cli_module.app, add, input="\n").exit_code == 2
    assert CliRunner().invoke(cli_module.app, [*add, "--api-key", key], input=key).exit_code == 2


async def test_a_key_about_to_lapse_is_reported_once_on_stderr(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def reply(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={}, headers={"X-SF-Key-Notice": "this key expires in 5 days"}
        )

    client = StudioForgeClient(ServerProfile(name="rig", url="http://127.0.0.1:1234"))
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
    async with client.http:
        await client.request("GET", "status")
        await client.request("GET", "status")
    captured = capsys.readouterr()
    assert captured.err.count("this key expires in 5 days") == 1 and captured.out == ""


def test_set_value_dotted(tmp_path: Path) -> None:
    path = tmp_path / "companion.toml"
    set_value("servers.rig.url", "rig.local:1234", path=path)
    set_value("servers.rig.api_key", "sf-abc-123456", path=path)
    set_value("servers.rig.timeout_s", "12.5", path=path)
    set_value("server.watchdog_url", "rig.local:9999", path=path)

    cfg = load_companion_config(path)
    assert cfg.default == "rig"
    rig = cfg.servers["rig"]
    assert rig.url == "http://rig.local:1234"
    assert rig.api_key == "sf-abc-123456"
    assert rig.timeout_s == 12.5
    assert rig.watchdog_url == "http://rig.local:9999"

    set_value("default", "rig", path=path)
    assert load_companion_config(path).default == "rig"

    with pytest.raises(CompanionConfigError):
        set_value("default", "ghost", path=path)
    with pytest.raises(CompanionConfigError):
        set_value("servers.rig.nonsense", "x", path=path)
    with pytest.raises(CompanionConfigError):
        set_value("servers.rig.timeout_s", "not-a-number", path=path)


def test_config_path_is_platform_appropriate() -> None:
    path = config_path()
    assert path.name == "companion.toml"
    assert "studioforge" in str(path).lower()


def test_bad_toml_is_a_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "companion.toml"
    path.write_text("this is not = = toml", encoding="utf-8")
    with pytest.raises(CompanionConfigError) as info:
        load_companion_config(path)
    assert "not valid TOML" in str(info.value)


# ---------------------------------------------------------------------------
# live server fixture
# ---------------------------------------------------------------------------


def _write_tiny_model(models_dir: Path) -> None:
    """Put one real (if minimal) GGUF in the library.

    Built with the repo's own synthetic GGUF writer so the registry's real
    parser accepts it -- ``models info`` and ``models plan`` need an actual
    registry entry to be meaningful.
    """
    from tests.unit.test_gguf import llm_kv, write_gguf

    target = models_dir / "testpub" / f"{TINY_MODEL_ID}-GGUF"
    target.mkdir(parents=True, exist_ok=True)
    write_gguf(
        target / f"{TINY_MODEL_ID}-Q8_0.gguf",
        llm_kv(),
        [("blk.0.attn_q.weight", (128, 128), 8)],
    )


class ServerHandle:
    def __init__(self, base_url: str, api_key: str) -> None:
        self.base_url = base_url
        self.api_key = api_key

    def profile(self, *, api_key: str | None = None, timeout_s: float = 60.0) -> ServerProfile:
        return ServerProfile(
            name="live",
            url=self.base_url,
            api_key=self.api_key if api_key is None else api_key,
            timeout_s=timeout_s,
        )


@pytest.fixture(scope="module")
def live_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ServerHandle]:
    """The real app under uvicorn in a thread, with an API key set."""
    import uvicorn

    from studioforge.api.app import create_app
    from studioforge.config import Config

    root = tmp_path_factory.mktemp("companion-live")
    models_dir = root / "models"
    models_dir.mkdir()
    _write_tiny_model(models_dir)

    port = free_port()
    config = Config(
        data_dir=root / "data",
        server={
            "host": "127.0.0.1",
            "port": port,
            "api_key": API_KEY,
            "request_timeout_s": 60.0,
            "drain_timeout_s": 2.0,
        },
        gui={"enabled": False, "port": free_port()},
        watchdog={"enabled": False, "port": free_port()},
        models={
            "dir": models_dir,
            "default_ctx": 2048,
            "default_ttl_s": 300,
            "auto_load_pinned": False,
        },
        logging={"level": "WARNING"},
    )
    # start_background=False: no engine install, no supervisor loop. Everything
    # this suite asserts is read-only management surface.
    app = create_app(config, start_background=False)
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False)
    )
    thread = threading.Thread(target=server.run, name="companion-test-server", daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 60
    while time.time() < deadline:
        try:
            if httpx.get(f"{base_url}/health", timeout=2.0).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        if not thread.is_alive():
            raise RuntimeError("test server thread died during startup")
        time.sleep(0.2)
    else:
        raise RuntimeError(f"test server never became healthy at {base_url}")

    try:
        yield ServerHandle(base_url, API_KEY)
    finally:
        server.should_exit = True
        thread.join(timeout=30)


@pytest.fixture
def live_model(live_server: ServerHandle) -> str:
    """Id of the synthetic model, as the registry chose to name it."""

    async def go() -> str:
        async with StudioForgeClient(live_server.profile()) as client:
            payload = await client.models()
        for record in payload["models"]:
            if TINY_MODEL_ID in str(record["id"]):
                return str(record["id"])
        raise AssertionError(f"synthetic model missing: {payload}")

    return asyncio.run(go())


# ---------------------------------------------------------------------------
# client against the live server
# ---------------------------------------------------------------------------


async def test_client_health_and_status(live_server: ServerHandle) -> None:
    async with StudioForgeClient(live_server.profile()) as client:
        health = await client.health()
        assert health["status"] == "ok"

        status = await client.status()
        assert "gpus" in status
        assert "version" in status
        assert isinstance(status.get("loaded"), list)

        version = await client.version()
        assert version["version"]


async def test_client_models_and_gpus(live_server: ServerHandle, live_model: str) -> None:
    async with StudioForgeClient(live_server.profile()) as client:
        models = await client.models()
        assert models["count"] >= 1
        assert any(TINY_MODEL_ID in str(m["id"]) for m in models["models"])

        gpus = await client.gpus()
        assert "gpus" in gpus and "backend" in gpus

        settings = await client.settings(live_model)
        assert isinstance(settings, dict)

        introspected = await client.introspect(live_model)
        assert introspected["loaded"] is False


async def test_client_get_config_redacts_secrets(live_server: ServerHandle) -> None:
    async with StudioForgeClient(live_server.profile()) as client:
        payload = await client.get_config()
    rendered = json.dumps(payload)
    assert API_KEY not in rendered
    assert payload["config"]["server"]["api_key"]
    assert "config_path" in payload


async def test_client_plan(live_server: ServerHandle, live_model: str) -> None:
    async with StudioForgeClient(live_server.profile()) as client:
        plan = await client.plan(live_model, ctx_size=2048)
    assert plan["model_id"] == live_model
    assert "fits" in plan


async def test_wrong_key_raises_auth_failed(live_server: ServerHandle) -> None:
    async with StudioForgeClient(live_server.profile(api_key="sf-wrong-key")) as client:
        with pytest.raises(AuthFailed) as info:
            await client.status()
    assert info.value.exit_code == 5
    assert "key" in str(info.value).lower()


async def test_unreachable_port_raises_server_unreachable() -> None:
    profile = ServerProfile(name="dead", url=f"http://127.0.0.1:{free_port()}", timeout_s=5.0)
    async with StudioForgeClient(profile) as client:
        with pytest.raises(ServerUnreachable) as info:
            await client.status()
    message = str(info.value)
    assert info.value.exit_code == 4
    assert profile.url in message
    assert "sfctl recover" in message
    assert "Traceback" not in message


async def test_unknown_model_error_envelope(live_server: ServerHandle) -> None:
    async with StudioForgeClient(live_server.profile()) as client:
        with pytest.raises(ApiError) as info:
            await client.settings("no-such-model-anywhere")
    error = info.value
    assert error.exit_code == 1
    assert "does not exist" in error.message
    assert error.status_code == 404
    assert error.code == "model_not_found"


async def test_vram_rejection_preserves_suggestions(live_server: ServerHandle) -> None:
    """A rejection's ``suggestions`` must survive parsing.

    A "won't fit in VRAM" refusal is only actionable if the advice attached to
    the server's ``studioforge`` diagnostics block reaches the caller, so this
    asserts on the parsing rather than on any particular hardware verdict: the
    planner's own rejection payload is fed through a stub route that shapes it
    exactly as :class:`studioforge.errors.InsufficientVramError` does.
    """
    from studioforge.errors import InsufficientVramError

    suggestions = [
        "reduce ctx to 8192 (fits with 1.2 GiB spare)",
        "use --kv-type q8_0 to halve the KV cache",
    ]
    payload = InsufficientVramError(
        "model 'huge' needs 96.0 GiB but only 48.0 GiB is free across 2 GPUs",
        details={
            "required_bytes": 103079215104,
            "available_bytes": 51539607552,
            "suggestions": suggestions,
        },
    ).to_payload()

    transport = httpx.MockTransport(lambda request: httpx.Response(507, json=payload))
    profile = ServerProfile(name="stub", url="http://stub:1234")
    async with StudioForgeClient(profile) as client:
        client.http._transport = transport  # noqa: SLF001 - inject the shaped response
        with pytest.raises(ApiError) as info:
            await client.load("huge", ctx_size=999999)

    error = info.value
    assert error.code == "insufficient_vram"
    assert error.status_code == 507
    assert error.suggestions == suggestions
    assert error.details["required_bytes"] == 103079215104


async def test_plan_rejection_from_live_server_carries_advice(
    live_server: ServerHandle, live_model: str
) -> None:
    """An absurd ctx either fits (tiny model) or is refused with advice."""
    async with StudioForgeClient(live_server.profile()) as client:
        try:
            plan = await client.plan(live_model, ctx_size=100_000_000)
        except ApiError as exc:
            assert exc.suggestions or exc.message
            return
    if not plan.get("fits"):
        assert plan.get("suggestions") is not None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

runner = CliRunner()


def _all_output(result: Any) -> str:
    """stdout plus stderr, whichever click version is in play."""
    text = result.output or ""
    try:
        if result.stderr:
            text += result.stderr
    except (ValueError, AttributeError):
        pass
    return text


def _invoke(server: ServerHandle, *args: str, env: dict[str, str] | None = None) -> Any:
    base = ["--url", server.base_url, "--api-key", server.api_key, "--no-color"]
    return runner.invoke(cli_module.app, [*base, *args], env=env, catch_exceptions=False)


@pytest.mark.parametrize(
    ("flags", "expected_tool", "expected_args"),
    [
        (["--restart"], "restart_server", {"confirm": True}),
        (["--nuke"], "nuke_all_models", {"confirm": True}),
        (["--kill", "qwen"], "kill_model", {"model_name": "qwen"}),
        ([], "health", {}),
        # The READ side. `recover` reached 4 of the watchdog's 10 tools -- a
        # health check and three ways to kill things -- so when the main
        # server was wedged (the situation the watchdog exists for) the CLI
        # offered no way to LOOK at the box before choosing which.
        (["--gpus"], "gpu_status", {}),
        (["--logs", "50"], "tail_logs", {"n": 50}),
        (["--logs", "50", "--log-model", "qwen"], "tail_logs", {"n": 50, "model_id": "qwen"}),
        (["--config"], "get_config", {}),
    ],
)
def test_recover_sends_arguments_the_watchdog_actually_accepts(
    monkeypatch: Any, flags: list[str], expected_tool: str, expected_args: dict[str, Any]
) -> None:
    """sfctl recover must send confirm=True and the tool's real parameter names.

    It used to send ``{}`` for restart/nuke -- the watchdog answered with its
    confirmation refusal, which printed as success and exited 0, so the
    recovery command recovered nothing. And ``--kill`` sent ``model_id`` where
    the tool's parameter is ``model_name``, failing schema validation. All
    three destructive paths were non-functional.
    """
    from studioforge_companion import mcp_proxy as proxy_module

    calls: list[tuple[str, dict[str, Any]]] = []

    class _Result:
        is_error = False
        structured_content: dict[str, Any] = {"ok": True}

    async def fake_call(profile: Any, tool: str, arguments: dict[str, Any]) -> Any:
        calls.append((tool, dict(arguments)))
        return _Result()

    monkeypatch.setattr(proxy_module, "call_watchdog_tool", fake_call)
    monkeypatch.setattr(proxy_module, "result_text", lambda result: "ok")

    result = runner.invoke(
        cli_module.app,
        ["--url", "http://127.0.0.1:1", "--no-color", "recover", *flags, "--yes"],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, _all_output(result)
    assert calls == [(expected_tool, expected_args)]


@pytest.mark.parametrize(
    "command",
    [
        ["status"],
        ["models", "list"],
        ["config", "get"],
        ["openclaw-setup"],
        ["leases", "list"],
    ],
)
def test_cli_commands_render(live_server: ServerHandle, command: list[str]) -> None:
    result = _invoke(live_server, *command)
    assert result.exit_code == 0, _all_output(result)
    assert result.output.strip()
    assert API_KEY not in _all_output(result)


@pytest.mark.parametrize(
    "command",
    [
        ["status"],
        ["models", "list"],
        ["config", "get"],
        ["openclaw-setup"],
        ["leases", "list"],
    ],
)
def test_cli_commands_json(live_server: ServerHandle, command: list[str]) -> None:
    result = _invoke(live_server, *command, "--json")
    assert result.exit_code == 0, _all_output(result)
    parsed = json.loads(result.output)
    assert parsed is not None
    assert API_KEY not in _all_output(result)


def test_cli_models_info_and_plan(live_server: ServerHandle, live_model: str) -> None:
    for command in (["models", "info", live_model], ["models", "plan", live_model]):
        plain = _invoke(live_server, *command)
        assert plain.exit_code == 0, _all_output(plain)
        assert API_KEY not in _all_output(plain)

        as_json = _invoke(live_server, *command, "--json")
        assert as_json.exit_code == 0, _all_output(as_json)
        parsed = json.loads(as_json.output)
        assert isinstance(parsed, dict)
        assert API_KEY not in _all_output(as_json)


def test_cli_config_get_single_key(live_server: ServerHandle) -> None:
    result = _invoke(live_server, "config", "get", "models.default_ctx")
    assert result.exit_code == 0, _all_output(result)
    assert "2048" in result.output


def test_cli_config_get_secret_is_redacted(live_server: ServerHandle) -> None:
    result = _invoke(live_server, "config", "get", "server.api_key")
    assert result.exit_code == 0, _all_output(result)
    assert API_KEY not in _all_output(result)
    assert result.output.strip()


def test_cli_openclaw_setup_hides_key_by_default(live_server: ServerHandle) -> None:
    redacted = _invoke(live_server, "openclaw-setup", "--json")
    assert API_KEY not in redacted.output
    revealed = _invoke(live_server, "openclaw-setup", "--reveal-key", "--json")
    assert API_KEY in revealed.output  # opt-in only


def test_openclaw_setup_next_steps_open_with_the_gate(live_server: ServerHandle) -> None:
    """`next_steps` is read by the agent, not only by the operator -- the
    docstring on the route says so -- and it opened with "Start with
    list_models", the pre-D52 loop where every session loads something. The
    first line has to be the question that can end the sequence without a load,
    and the list has to name the two refusals an agent meets in the wild."""
    payload = json.loads(_invoke(live_server, "openclaw-setup", "--json").output)
    steps = payload["next_steps"]
    assert "check_loaded_model" in steps[0]
    assert "FIRST" in steps[0]
    joined = " ".join(steps)
    assert "X-SF-Client" in joined
    assert "priority" in joined
    assert "gpu_leased" in joined and "stand down" in joined
    assert "context_exceeded" in joined
    # Whatever else moves, the tool count stays a fact rather than a guess.
    assert "37 management tools" in joined


def test_redactor_masks_an_mcp_pin() -> None:
    """The PIN is a credential, and it is NOT called `api_key`.

    `GET /api/openclaw-setup` returns the MCP pairing PIN as `mcp_pin`, a name
    that matched none of the redactor's hints -- so the default output carried
    it in clear while the human-mode path printed "(API key redacted...)".

    Asserted against the redactor directly, not through the live server: the
    server only fills `mcp_pin` in when `server.api_key` is set, so an
    end-to-end check passes vacuously on a fixture with auth off and proves
    nothing. (Written after exactly that mistake.)
    """
    masked = cli_module._redact_tree({"mcp_pin": "12345678", "nested": {"pin": "87654321"}})
    assert masked["mcp_pin"] != "12345678", "the MCP pin was rendered unredacted"
    assert masked["nested"]["pin"] != "87654321"
    # The sentinel for "auth is disabled" must survive: redacting it once
    # produced the nonsense value `not-...ed` in the printed snippets.
    assert cli_module._redact_tree({"api_key": "not-required"})["api_key"] == "not-required"


def test_cli_help_documents_exit_codes() -> None:
    result = runner.invoke(cli_module.app, ["--help"], catch_exceptions=False)
    assert result.exit_code == 0
    assert "Exit codes" in result.output
    for fragment in ("unreachable", "auth failed", "confirmation required"):
        assert fragment in result.output


# -- exit codes -------------------------------------------------------------


def test_exit_code_4_unreachable() -> None:
    dead = f"http://127.0.0.1:{free_port()}"
    result = runner.invoke(
        cli_module.app, ["--url", dead, "--no-color", "status"], catch_exceptions=False
    )
    assert result.exit_code == 4
    assert "Traceback" not in _all_output(result)


def test_exit_code_5_bad_key(live_server: ServerHandle) -> None:
    result = runner.invoke(
        cli_module.app,
        ["--url", live_server.base_url, "--api-key", "sf-nope", "--no-color", "status"],
        catch_exceptions=False,
    )
    assert result.exit_code == 5


def test_exit_code_1_unknown_model(live_server: ServerHandle) -> None:
    result = _invoke(live_server, "models", "info", "definitely-not-a-model")
    assert result.exit_code == 1


def test_exit_code_2_missing_argument(live_server: ServerHandle) -> None:
    result = runner.invoke(cli_module.app, ["models", "info"], catch_exceptions=False)
    assert result.exit_code == 2


def test_exit_code_2_unknown_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "companion.toml"
    save_companion_config(
        CompanionConfig(servers={"rig": ServerProfile(name="rig", url="http://a:1234")}), config
    )
    monkeypatch.setenv("SF_COMPANION_CONFIG", str(config))
    result = runner.invoke(
        cli_module.app, ["-s", "ghost", "--no-color", "status"], catch_exceptions=False
    )
    assert result.exit_code == 2
    assert "rig" in _all_output(result)


def test_delete_without_yes_in_non_tty_exits_3(live_server: ServerHandle, live_model: str) -> None:
    """No prompt, no hang, nothing deleted -- scripts depend on all three."""
    result = _invoke(live_server, "models", "delete", live_model)
    assert result.exit_code == 3
    assert "--yes" in _all_output(result)

    async def still_there() -> bool:
        async with StudioForgeClient(live_server.profile()) as client:
            payload = await client.models()
        return any(str(m["id"]) == live_model for m in payload["models"])

    assert asyncio.run(still_there())


# ---------------------------------------------------------------------------
# rendering helpers
# ---------------------------------------------------------------------------


def test_release_tags_accepts_both_shapes() -> None:
    """``engine/releases`` yields bare tags, ``update/releases`` yields objects."""
    assert cli_module._release_tags({"releases": ["b10427", "b10426"]}) == ["b10427", "b10426"]
    assert cli_module._release_tags({"releases": [{"tag": "v0.2.0"}, {"version": "0.1.0"}]}) == [
        "v0.2.0",
        "0.1.0",
    ]
    assert cli_module._release_tags({"error": "github unreachable"}) == []
    assert cli_module._release_tags(None) == []


def test_new_lines_uses_overlap_not_reprint() -> None:
    """``logs --follow`` polls a tail, so overlap is how it avoids duplicates."""
    previous = ["a", "b", "c"]
    assert cli_module._new_lines(previous, ["b", "c", "d"]) == ["d"]
    assert cli_module._new_lines(previous, ["a", "b", "c"]) == []
    assert cli_module._new_lines([], ["a"]) == ["a"]
    assert cli_module._new_lines(previous, ["x", "y"]) == ["x", "y"]


def test_group_status_prefers_the_unfinished_state() -> None:
    assert cli_module._group_status({"completed", "running"}) == "running"
    assert cli_module._group_status({"completed", "failed"}) == "failed"
    assert cli_module._group_status({"completed"}) == "completed"


def test_coerce_like_uses_the_current_value_as_the_type_hint() -> None:
    assert cli_module._coerce_like(8192, "4096") == 4096
    assert cli_module._coerce_like(True, "no") is False
    assert cli_module._coerce_like(0.5, "0.25") == 0.25
    assert cli_module._coerce_like([], '["a"]') == ["a"]
    assert cli_module._coerce_like(None, "text") == "text"
    assert cli_module._coerce_like("f16", "q8_0") == "q8_0"
    with pytest.raises(CompanionConfigError):
        cli_module._coerce_like(8192, "not-a-number")


def test_null_clears_a_field_that_already_holds_a_value() -> None:
    """`--set ctx_size=null` is the documented way out of a `--persist` freeze.

    The clearing branch used to sit inside "the current value is None", so it
    only worked on a field that was already empty -- which is never the case
    when there is something to clear. An int field answered "expected an
    integer, got 'null'", and the escape hatch did not exist.
    """
    assert cli_module._coerce_like(16384, "null") is None
    assert cli_module._coerce_like(16384, "none") is None
    assert cli_module._coerce_like("q8_0", "null") is None
    assert cli_module._coerce_like("q8_0", "NULL") is None
    assert cli_module._coerce_like(True, "null") is None
    assert cli_module._coerce_like(0.5, "None") is None
    assert cli_module._coerce_like([1], "null") is None
    assert cli_module._coerce_like(None, "null") is None


def test_clearing_does_not_swallow_ordinary_values() -> None:
    """The hoisted null test must not shadow the type branches beneath it."""
    assert cli_module._coerce_like(16384, "8192") == 8192
    assert cli_module._coerce_like("f16", "q8_0") == "q8_0"
    assert cli_module._coerce_like(True, "off") is False
    assert cli_module._coerce_like(0.5, "0.75") == 0.75
    assert cli_module._coerce_like({}, '{"a": 1}') == {"a": 1}
    # An empty value keeps the pre-existing contract: empty string on a string
    # field, cleared only where the field was already empty.
    assert cli_module._coerce_like("f16", "") == ""
    assert cli_module._coerce_like(None, "") is None


def test_flatten_lists_an_empty_dict_as_its_own_key() -> None:
    """An empty dict is a leaf, not an absence.

    `models.ttl_by_priority` and `planner.reserved_mb` both default to `{}`;
    recursing into them emitted no rows, so `sfctl config get` listed neither
    and the keys were undiscoverable from the CLI.
    """
    flat = dict(cli_module._flatten({"models": {"ttl_by_priority": {}, "default_ctx": 8192}}))
    assert flat["models.ttl_by_priority"] == {}
    assert flat["models.default_ctx"] == 8192
    # The root has no key to print, so an empty config stays an empty listing.
    assert cli_module._flatten({}) == []


def test_config_get_listing_carries_the_empty_dict_keys(monkeypatch: Any) -> None:
    payload = {
        "config": {
            "models": {"ttl_by_priority": {}, "default_ctx": 8192},
            "planner": {"reserved_mb": {}},
        },
        "config_path": "config.yaml",
    }
    monkeypatch.setattr(cli_module, "with_client", lambda work: payload)
    result = runner.invoke(
        cli_module.app,
        ["--url", "http://rig:1234", "--no-color", "config", "get"],
        # Wide enough that Rich has no reason to fold a key across two lines.
        env={"COLUMNS": "200"},
        catch_exceptions=False,
    )
    assert result.exit_code == 0, _all_output(result)
    rendered = _all_output(result)
    assert "models.ttl_by_priority" in rendered
    assert "planner.reserved_mb" in rendered


def test_redact_tree_masks_secret_looking_keys() -> None:
    payload = {
        "server": {"api_key": "sf-secret-value-1234", "port": 1234},
        "hf": {"token": "hf_secret_value_1234"},
        "models": {"dir": "/models"},
    }
    masked = cli_module._redact_tree(payload)
    rendered = json.dumps(masked)
    assert "sf-secret-value-1234" not in rendered
    assert "hf_secret_value_1234" not in rendered
    assert masked["server"]["port"] == 1234
    assert masked["models"]["dir"] == "/models"


# ---------------------------------------------------------------------------
# MCP proxy
# ---------------------------------------------------------------------------


class McpUpstream:
    """A real MCP server over streamable HTTP, in a background thread."""

    def __init__(self, name: str, tools: dict[str, str], instructions: str | None = None) -> None:
        from mcp.server.mcpserver import MCPServer

        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        server: Any = MCPServer(name, instructions=instructions)
        for tool_name, description in tools.items():
            self._register(server, tool_name, description)
        self._server = server
        self._uvicorn: Any = None
        self._thread: threading.Thread | None = None

    @staticmethod
    def _register(server: Any, tool_name: str, description: str) -> None:
        async def handler(argument: str = "") -> str:
            return f"{tool_name} ran with {argument!r}"

        handler.__name__ = tool_name
        server.tool(name=tool_name, description=description)(handler)

    def start(self) -> None:
        import uvicorn

        app = self._server.streamable_http_app()
        self._uvicorn = uvicorn.Server(
            uvicorn.Config(
                app, host="127.0.0.1", port=self.port, log_level="error", access_log=False
            )
        )
        self._thread = threading.Thread(target=self._uvicorn.run, daemon=True)
        self._thread.start()
        deadline = time.time() + 30
        while time.time() < deadline:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.settimeout(0.5)
                if probe.connect_ex(("127.0.0.1", self.port)) == 0:
                    return
            time.sleep(0.1)
        raise RuntimeError(f"fake MCP upstream never came up on {self.port}")

    def stop(self) -> None:
        if self._uvicorn is not None:
            self._uvicorn.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=20)


MANAGEMENT_TOOLS = {
    "list_models": "List models (management).",
    "get_config": "Read server config (management).",
}
#: Stands in for the real server's INSTRUCTIONS, which the proxy forwards.
MANAGEMENT_INSTRUCTIONS = "QUICK RECIPES from the fake management server."
WATCHDOG_TOOLS = {
    "get_config": "Read watchdog config.",
    "health": "Watchdog health diagnosis.",
    "restart_server": "Restart the wedged main server.",
}


@pytest.fixture(scope="module")
def fake_management() -> Iterator[McpUpstream]:
    upstream = McpUpstream("fake-management", MANAGEMENT_TOOLS, MANAGEMENT_INSTRUCTIONS)
    upstream.start()
    try:
        yield upstream
    finally:
        upstream.stop()


@pytest.fixture(scope="module")
def fake_watchdog() -> Iterator[McpUpstream]:
    upstream = McpUpstream("fake-watchdog", WATCHDOG_TOOLS)
    upstream.start()
    try:
        yield upstream
    finally:
        upstream.stop()


def _proxy(management_url: str, watchdog_url: str) -> McpProxy:
    proxy = McpProxy(ServerProfile(name="fake", url="http://127.0.0.1:1"))
    proxy.management = Upstream(label="management", url=management_url, is_watchdog=False)
    proxy.watchdog = Upstream(label="recovery", url=watchdog_url, is_watchdog=True)
    return proxy


def test_expose_name_rule() -> None:
    assert expose_name("list_models", is_watchdog=False) == "list_models"
    assert expose_name("get_config", is_watchdog=False) == "get_config"
    # Colliding watchdog names are prefixed; watchdog-only names are not.
    assert expose_name("get_config", is_watchdog=True) == f"{RECOVERY_PREFIX}get_config"
    assert expose_name("health", is_watchdog=True) == f"{RECOVERY_PREFIX}health"
    assert expose_name("restart_server", is_watchdog=True) == "restart_server"
    assert expose_name("nuke_all_models", is_watchdog=True) == "nuke_all_models"
    assert expose_name("gpu_status", is_watchdog=True) == "gpu_status"


async def test_proxy_merges_both_upstreams(
    fake_management: McpUpstream, fake_watchdog: McpUpstream
) -> None:
    proxy = _proxy(fake_management.url, fake_watchdog.url)
    table = await proxy.build_table()

    # Management keeps bare names.
    assert "list_models" in table
    assert "get_config" in table
    assert table["get_config"].upstream is proxy.management

    # Watchdog collisions are prefixed, watchdog-only names are not.
    assert f"{RECOVERY_PREFIX}get_config" in table
    assert f"{RECOVERY_PREFIX}health" in table
    assert "restart_server" in table
    assert table["restart_server"].upstream is proxy.watchdog
    assert table[f"{RECOVERY_PREFIX}get_config"].remote_name == "get_config"

    # Descriptions survive, and the renamed ones explain themselves.
    assert "management" in (table["list_models"].tool.description or "")
    assert RECOVERY_PREFIX in (table[f"{RECOVERY_PREFIX}get_config"].tool.description or "")


async def test_proxy_forwards_calls(
    fake_management: McpUpstream, fake_watchdog: McpUpstream
) -> None:
    import mcp.types as types

    proxy = _proxy(fake_management.url, fake_watchdog.url)

    managed = await proxy.on_call_tool(
        None, types.CallToolRequestParams(name="list_models", arguments={"argument": "mgmt"})
    )
    assert managed.is_error is not True
    assert "list_models ran with 'mgmt'" in _result_text(managed)

    recovered = await proxy.on_call_tool(
        None,
        types.CallToolRequestParams(
            name=f"{RECOVERY_PREFIX}get_config", arguments={"argument": "wd"}
        ),
    )
    assert recovered.is_error is not True
    # Forwarded under its REMOTE name, not the prefixed one.
    assert "get_config ran with 'wd'" in _result_text(recovered)


async def test_watchdog_tools_survive_management_being_down(fake_watchdog: McpUpstream) -> None:
    """The whole reason the control plane is split in two."""
    import mcp.types as types

    dead = f"http://127.0.0.1:{free_port()}/mcp"
    proxy = _proxy(dead, fake_watchdog.url)

    table = await proxy.build_table()
    assert "restart_server" in table
    assert f"{RECOVERY_PREFIX}health" in table

    called = await proxy.on_call_tool(
        None, types.CallToolRequestParams(name="restart_server", arguments={"argument": "go"})
    )
    assert called.is_error is not True
    assert "restart_server ran with 'go'" in _result_text(called)

    # Management tools are still advertised so the agent knows they exist...
    assert "list_models" in table
    assert "not answering" in (table["list_models"].tool.description or "")

    # ...and invoking one yields an error RESULT (not a raised protocol error)
    # that names the recovery path.
    failed = await proxy.on_call_tool(
        None, types.CallToolRequestParams(name="list_models", arguments={})
    )
    assert failed.is_error is True
    text = _result_text(failed)
    assert "restart_server" in text
    assert "not answering" in text


async def test_proxy_survives_watchdog_being_down(fake_management: McpUpstream) -> None:
    import mcp.types as types

    dead = f"http://127.0.0.1:{free_port()}/mcp"
    proxy = _proxy(fake_management.url, dead)

    table = await proxy.build_table()
    assert "list_models" in table
    assert not any(name.startswith(RECOVERY_PREFIX) for name in table)

    unknown = await proxy.on_call_tool(
        None, types.CallToolRequestParams(name="restart_server", arguments={})
    )
    assert unknown.is_error is True
    assert "unknown tool" in _result_text(unknown)


async def test_proxy_list_tools_handler(
    fake_management: McpUpstream, fake_watchdog: McpUpstream
) -> None:
    proxy = _proxy(fake_management.url, fake_watchdog.url)
    result = await proxy.on_list_tools(None, None)
    names = {tool.name for tool in result.tools}
    assert {"list_models", "get_config", "restart_server"} <= names
    assert f"{RECOVERY_PREFIX}health" in names
    for tool in result.tools:
        assert tool.input_schema is not None


async def test_proxy_served_over_the_real_protocol(
    fake_management: McpUpstream, fake_watchdog: McpUpstream
) -> None:
    """Drive the built server through an actual MCP session, not the handlers.

    ``sfctl mcp`` serves this same ``Server`` over stdio; connecting a real
    client to it in-process exercises the protocol layer (schemas, result
    encoding, instructions) that direct handler calls skip.
    """
    from mcp import Client

    proxy = _proxy(fake_management.url, fake_watchdog.url)
    async with Client(proxy.build_server()) as client:
        listed = await client.list_tools()
        names = {tool.name for tool in listed.tools}
        assert {"list_models", "get_config", "restart_server"} <= names
        assert f"{RECOVERY_PREFIX}get_config" in names

        called = await client.call_tool("restart_server", {"argument": "now"})
        assert called.is_error is not True
        assert "restart_server ran with 'now'" in _result_text(called)

        instructions = client.instructions or ""
        assert RECOVERY_PREFIX in instructions


class _CannedManagement(Upstream):
    """A management upstream whose ``connection_info`` answer is canned (no network)."""

    def __init__(self, answer: Any) -> None:
        super().__init__(label="management", url="http://127.0.0.1:1/mcp")
        self.answer = answer
        self.asked: list[str] = []

    async def call(self, name: str, arguments: dict[str, Any] | None) -> Any:
        import mcp.types as types

        self.asked.append(name)
        if isinstance(self.answer, Exception):
            raise self.answer
        if isinstance(self.answer, types.CallToolResult):
            return self.answer
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(self.answer))]
        )


async def test_proxy_adopts_the_watchdog_port_the_server_reports() -> None:
    import mcp.types as types

    proxy = McpProxy(ServerProfile(name="rig", url="http://100.64.0.3:2234"))
    assert proxy.watchdog.url == "http://100.64.0.3:1235/mcp"  # the default, not 2235
    proxy.management = _CannedManagement({"ok": True, "watchdog_port": 4321})
    assert await proxy.adopt_reported_watchdog_port() == 4321
    assert proxy.watchdog.url == "http://100.64.0.3:4321/mcp"
    assert proxy.profile.effective_watchdog_url == "http://100.64.0.3:4321"
    assert "http://100.64.0.3:4321" in proxy.instructions()

    # Structured content is read too, bare or wrapped in "result".
    wrapped = McpProxy(ServerProfile(name="rig", url="http://100.64.0.3:1234"))
    wrapped.management = _CannedManagement(
        types.CallToolResult(content=[], structured_content={"result": {"watchdog_port": 5555}})
    )
    assert await wrapped.adopt_reported_watchdog_port() == 5555


@pytest.mark.parametrize(
    "answer",
    [
        RuntimeError("server down"),
        {"ok": True},  # an older server: no watchdog_port
        {"ok": True, "watchdog_port": "1236"},
        {"ok": True, "watchdog_port": 0},
    ],
)
async def test_proxy_keeps_the_default_watchdog_port_when_the_server_cannot_say(
    answer: Any,
) -> None:
    proxy = McpProxy(ServerProfile(name="rig", url="http://100.64.0.3:1234"))
    proxy.management = _CannedManagement(answer)
    assert await proxy.adopt_reported_watchdog_port() is None
    assert proxy.watchdog.url == "http://100.64.0.3:1235/mcp"


async def test_an_explicit_watchdog_url_is_never_second_guessed() -> None:
    proxy = McpProxy(
        ServerProfile(name="rig", url="http://100.64.0.3:1234", watchdog_url="http://wd:9999")
    )
    canned = _CannedManagement({"ok": True, "watchdog_port": 4321})
    proxy.management = canned
    assert await proxy.adopt_reported_watchdog_port() is None
    assert canned.asked == []  # not even asked
    assert proxy.watchdog.url == "http://wd:9999/mcp"


def test_describe_exception_unwraps_and_trims() -> None:
    """Transport failures arrive wrapped in task groups and can be enormous."""
    from studioforge_companion.mcp_proxy import MAX_ERROR_CHARS, describe_exception

    inner = ConnectionRefusedError("All connection attempts failed")
    grouped = ExceptionGroup("unhandled errors in a TaskGroup", [inner])
    described = describe_exception(grouped)
    assert "TaskGroup" not in described
    assert "All connection attempts failed" in described

    huge = describe_exception(RuntimeError("x" * 5000))
    assert len(huge) <= MAX_ERROR_CHARS
    assert huge.endswith("...")

    assert describe_exception(ValueError()) == "ValueError"


def test_proxy_instructions_document_the_mapping() -> None:
    proxy = McpProxy(ServerProfile(name="rig", url="http://rig:1234"))
    text = proxy.instructions()
    assert "recovery_" in text
    assert "restart_server" in text
    assert "WHEN" in text.upper()
    assert "http://rig:1235" in text


def test_proxy_instructions_teach_the_gate_before_a_load() -> None:
    """Post-review (D52): this stdio proxy is the path OpenClaw actually reads
    (`sfctl mcp`), and it builds its OWN instructions string rather than
    forwarding the management server's -- so the gate has to be taught here too,
    ahead of the "start by listing models" material, or the feature's whole
    value ("ask first") never reaches the one agent it was built for."""
    proxy = McpProxy(ServerProfile(name="rig", url="http://rig:1234"))
    text = proxy.instructions()
    assert 'check_loaded_model(min_params="20b", vision=true)' in text
    assert "BEFORE YOU CHOOSE OR LOAD ANYTHING" in text
    assert text.index("check_loaded_model") < text.index("START WITH `list_models`")


def test_proxy_instructions_branch_on_the_code() -> None:
    """The proxy's text is the one an OpenClaw agent actually reads, and until
    now it taught nothing about being refused: no `gpu_leased`, no lease kind,
    no `context_exceeded`, no identity. An agent that treats a lease refusal
    like a VRAM shortfall either gives up on a wait or polls through somebody
    else's benchmark."""
    proxy = McpProxy(ServerProfile(name="rig", url="http://rig:1234"))
    text = proxy.instructions()
    for needle in (
        "gpu_leased",
        "context_exceeded",
        "priority_hold",
        "insufficient_vram",
        "X-SF-Client",
    ):
        assert needle in text, needle
    # The kinds are the whole point of branching on the lease, not on the code.
    assert "stand down" in text
    assert "retry_after_s" in text
    # Refusals are taught before the catalog: an agent that stops reading after
    # the gate still knows what to do with a 507.
    assert text.index("BRANCH ON error.code") < text.index("START WITH `list_models`")


def test_proxy_forwards_the_servers_own_instructions() -> None:
    """`sfctl mcp` built its own 2.6k-char string and forwarded none of the
    server's 9.9k one, so every recipe, the loading ladder and the lease
    paragraph in `management.INSTRUCTIONS` were invisible on the exact path
    OpenClaw connects by. Forwarded behind a divider, never merged."""
    from studioforge_companion.mcp_proxy import UPSTREAM_DIVIDER

    proxy = McpProxy(ServerProfile(name="rig", url="http://rig:1234"))
    own = proxy.instructions()
    assert UPSTREAM_DIVIDER not in own

    merged = proxy.instructions("UPSTREAM SAYS: load_recommended is the one you want.")
    assert UPSTREAM_DIVIDER in merged
    assert "UPSTREAM SAYS" in merged
    assert merged.startswith(own)
    # Every pin the proxy owns survives the merge.
    for needle in ("BEFORE YOU CHOOSE OR LOAD ANYTHING", "restart_server", RECOVERY_PREFIX):
        assert needle in merged, needle

    # An upstream that answered with nothing is not a divider with a blank
    # section under it.
    assert proxy.instructions(None) == own
    assert proxy.instructions("   ") == own


async def test_upstream_instructions_are_fetched_and_a_down_server_is_silent(
    fake_management: McpUpstream,
) -> None:
    """Best-effort: guidance must never fail the handshake it rides on."""
    from studioforge_companion.mcp_proxy import UPSTREAM_DIVIDER

    proxy = _proxy(fake_management.url, "http://127.0.0.1:1/mcp")
    text = await proxy.management.instructions()
    assert text is not None
    assert MANAGEMENT_INSTRUCTIONS in text
    served = proxy.build_server(text)
    assert served.instructions is not None
    assert UPSTREAM_DIVIDER in served.instructions
    assert MANAGEMENT_INSTRUCTIONS in served.instructions

    dead = Upstream(label="management", url="http://127.0.0.1:1/mcp", is_watchdog=False)
    assert await dead.instructions() is None
    assert UPSTREAM_DIVIDER not in proxy.build_server(None).instructions  # type: ignore[operator]


async def test_the_instructions_fetch_is_bounded_when_the_server_black_holes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refused connection fails fast; a host that swallows packets does not,
    and this fetch runs before the agent has a tool list. The bound is the
    proxy's own, not the transport's 30 s connect timeout."""
    import time as time_mod
    from contextlib import asynccontextmanager

    import anyio
    from studioforge_companion import mcp_proxy as proxy_mod

    @asynccontextmanager
    async def hang(self: Any) -> Any:
        await anyio.sleep(30)
        yield None  # pragma: no cover - the bound fires first

    monkeypatch.setattr(proxy_mod, "INSTRUCTIONS_FETCH_TIMEOUT_S", 0.3)
    monkeypatch.setattr(Upstream, "_session", hang)
    upstream = Upstream(label="management", url="http://127.0.0.1:1/mcp", is_watchdog=False)
    started = time_mod.monotonic()
    assert await upstream.instructions() is None
    assert time_mod.monotonic() - started < 2.0, "the fetch outlived its bound"
    # A failure is remembered for the failure TTL, so the next handshake does
    # not pay the bound a second time.
    started = time_mod.monotonic()
    assert await upstream.instructions() is None
    assert time_mod.monotonic() - started < 0.1


def test_the_forwarded_instructions_are_bounded_in_size() -> None:
    """The server's text is ~12k characters (measured 2026-09-04: 12,099) and
    is forwarded whole; a server answering with far more is cut at a line
    boundary under the cap, with a marker, and the proxy's own text is never
    the part that goes."""
    from studioforge_companion.mcp_proxy import (
        UPSTREAM_INSTRUCTIONS_MAX_CHARS,
        UPSTREAM_TRUNCATED_MARK,
        bound_upstream_instructions,
    )

    from studioforge.mcp.management import INSTRUCTIONS

    assert len(INSTRUCTIONS) < UPSTREAM_INSTRUCTIONS_MAX_CHARS, (
        f"the real INSTRUCTIONS ({len(INSTRUCTIONS)} chars) no longer fit under the cap; "
        f"raise UPSTREAM_INSTRUCTIONS_MAX_CHARS deliberately or trim the server's text"
    )
    assert bound_upstream_instructions(INSTRUCTIONS) == INSTRUCTIONS.strip()
    assert bound_upstream_instructions(None) == "" and bound_upstream_instructions("  ") == ""

    flood = "\n".join(f"line {n}: " + "x" * 90 for n in range(2000))
    assert len(flood) > UPSTREAM_INSTRUCTIONS_MAX_CHARS
    cut = bound_upstream_instructions(flood)
    assert len(cut) <= UPSTREAM_INSTRUCTIONS_MAX_CHARS
    assert cut.endswith(UPSTREAM_TRUNCATED_MARK)
    body = cut[: -len(UPSTREAM_TRUNCATED_MARK)].rstrip()
    assert body.endswith("x" * 90), "cut at a line boundary, never mid-line"

    proxy = McpProxy(ServerProfile(name="rig", url="http://rig:1234"))
    own = proxy.instructions()
    merged = proxy.instructions(flood)
    assert merged.startswith(own) and merged.endswith(UPSTREAM_TRUNCATED_MARK)
    assert len(merged) <= len(own) + UPSTREAM_INSTRUCTIONS_MAX_CHARS + 64


def _result_text(result: Any) -> str:
    from studioforge_companion.mcp_proxy import result_text

    return result_text(result)


# ---------------------------------------------------------------------------
# openclaw-setup without auth: the "not-required" sentinel is not a secret
# ---------------------------------------------------------------------------
#
# The server sends the literal string "not-required" when no API key is
# configured. Redacting it produced "OPENAI_API_KEY=not-...ed" and, worse, a
# copy-pasteable "sfctl config-local set server.api_key=not-...ed" that would
# store garbage as a key.


def test_management_fallback_tools_contains_the_huggingface_pair() -> None:
    """Both halves of the download flow must stay visible while the server is down.

    An agent that cannot see ``repo_details`` does not know the capability
    exists, and would download a quant on a guess instead of asking.
    """
    from studioforge_companion.mcp_proxy import MANAGEMENT_FALLBACK_TOOLS

    tool_names = {name for name, _ in MANAGEMENT_FALLBACK_TOOLS}
    assert "search_models" in tool_names
    assert "repo_details" in tool_names


def test_proxy_instructions_name_the_download_flow_and_the_vram_story() -> None:
    proxy = McpProxy(ServerProfile(name="rig", url="http://rig:1234"))
    text = proxy.instructions()
    assert "repo_details" in text
    assert "download_model" in text
    assert "reclaim_orphan_engines" in text
    assert "vram_orphan_count" in text


def test_watchdog_unprefixed_contains_reclaim_orphan_engines() -> None:
    """The unprefixed watchdog tool set includes reclaim_orphan_engines."""
    from studioforge_companion.mcp_proxy import WATCHDOG_UNPREFIXED

    assert "reclaim_orphan_engines" in WATCHDOG_UNPREFIXED


def test_redact_tree_keeps_the_no_key_sentinel_readable() -> None:
    tree = {
        "inference": {"OPENAI_API_KEY": "not-required"},
        "companion_config": {"server.api_key": "not-required"},
    }
    out = cli_module._redact_tree(tree)
    assert out["inference"]["OPENAI_API_KEY"] == "not-required"
    assert out["companion_config"]["server.api_key"] == "not-required"


def test_redact_tree_still_redacts_a_real_key() -> None:
    out = cli_module._redact_tree({"server.api_key": "sf-really-secret-value"})
    assert "sf-really-secret-value" not in json.dumps(out)


def test_openclaw_setup_without_auth_renders_honestly(monkeypatch: Any) -> None:
    payload = {
        "inference": {
            "OPENAI_BASE_URL": "http://rig:1234/v1",
            "OPENAI_API_KEY": "not-required",
        },
        "mcp": {
            "openclaw_cli": "openclaw mcp add studioforge --command sfctl --arg mcp",
            "openclaw_config": {
                "mcp": {"servers": {"studioforge": {"command": "sfctl", "args": ["mcp"]}}}
            },
            "generic_config": {
                "mcpServers": {"studioforge": {"command": "sfctl", "args": ["mcp"]}}
            },
        },
        "companion_config": {
            "server.url": "http://rig:1234",
            "server.api_key": "not-required",
        },
    }
    monkeypatch.setattr(cli_module, "with_client", lambda work: payload)
    result = runner.invoke(
        cli_module.app,
        ["--url", "http://rig:1234", "--no-color", "openclaw-setup"],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    assert "not-required" in result.output
    assert "not-...ed" not in result.output, "the sentinel must never be redacted"
    # No suggestion to store the sentinel as a key, and no misleading
    # "redacted" note when there was never a key to redact.
    assert "server.api_key=" not in result.output
    assert "--reveal-key" not in result.output
    assert "server.url=http://rig:1234" in result.output


def test_recover_explains_a_credential_refusal_instead_of_cannot_reach(monkeypatch: Any) -> None:
    """The watchdog guards the recovery tools with the PIN/API key; a 401 must
    say so and give the pairing recipe, not 'cannot reach the watchdog'."""
    from studioforge_companion import mcp_proxy as proxy_module

    async def refuse(profile: Any, tool: str, arguments: dict[str, Any]) -> Any:
        raise RuntimeError("HTTPStatusError: Client error '401 Unauthorized' for url ...")

    monkeypatch.setattr(proxy_module, "call_watchdog_tool", refuse)
    result = runner.invoke(
        cli_module.app,
        ["--url", "http://127.0.0.1:1", "--no-color", "recover"],
        catch_exceptions=False,
    )
    out = _all_output(result)
    assert result.exit_code != 0
    assert "needs a credential" in out
    assert "sfctl servers add" in out and "--api-key <PIN>" in out
    assert "Setup" in out
    assert "cannot reach" not in out


def test_recover_probes_the_watchdog_when_the_mcp_error_hides_the_status(monkeypatch: Any) -> None:
    """The MCP client says only 'Server returned an error response' for a 401;
    recover must probe the watchdog itself and still name the credential fix."""
    from studioforge_companion import mcp_proxy as proxy_module

    async def opaque(profile: Any, tool: str, arguments: dict[str, Any]) -> Any:
        raise RuntimeError("MCPError: Server returned an error response")

    async def probe(profile: Any, **kwargs: Any) -> str:
        return "unauthorized"

    monkeypatch.setattr(proxy_module, "call_watchdog_tool", opaque)
    monkeypatch.setattr(proxy_module, "probe_watchdog_auth", probe)
    result = runner.invoke(
        cli_module.app,
        ["--url", "http://127.0.0.1:1", "--no-color", "recover"],
        catch_exceptions=False,
    )
    out = _all_output(result)
    assert result.exit_code != 0
    assert "needs a credential" in out and "--api-key <PIN>" in out


def test_recover_still_says_unreachable_when_the_watchdog_is_down(monkeypatch: Any) -> None:
    from studioforge_companion import mcp_proxy as proxy_module

    async def opaque(profile: Any, tool: str, arguments: dict[str, Any]) -> Any:
        raise RuntimeError("ConnectError: All connection attempts failed")

    async def probe(profile: Any, **kwargs: Any) -> str:
        return "unreachable"

    monkeypatch.setattr(proxy_module, "call_watchdog_tool", opaque)
    monkeypatch.setattr(proxy_module, "probe_watchdog_auth", probe)
    result = runner.invoke(
        cli_module.app,
        ["--url", "http://127.0.0.1:1", "--no-color", "recover"],
        catch_exceptions=False,
    )
    out = _all_output(result)
    assert "cannot reach the StudioForge watchdog" in out
    assert "needs a credential" not in out


# ---------------------------------------------------------------------------
# GPU leases: the read side is what a co-tenant needs
# ---------------------------------------------------------------------------


def test_status_renders_a_standing_lease(monkeypatch: Any, live_server: ServerHandle) -> None:
    """`/api/status` has carried the lease book since D43 and `sfctl status`
    threw it away, so nothing in the CLI could tell you the rig was LEASED --
    and a harness holding all four cards makes every load fail with a refusal
    that reads like a broken rig.

    Injected at the client, because a real lease needs a real CUDA device and
    CI has none. What is under test is the rendering, not the server.
    """
    real_status = cli_module.StudioForgeClient.status

    async def status_with_a_lease(self: Any) -> Any:
        payload = await real_status(self)
        payload["leases"] = [
            {
                "id": "lease-abc",
                "devices": [0, 1],
                "holder": "crucibleforge",
                "model_ids": [],
                "reason": "benchmark run",
                "idle_s": 12,
                "expires_at": time.time() + 600,
            }
        ]
        return payload

    monkeypatch.setattr(cli_module.StudioForgeClient, "status", status_with_a_lease)
    result = _invoke(live_server, "status")
    assert result.exit_code == 0, _all_output(result)
    output = _all_output(result)
    assert "lease-abc" in output
    assert "crucibleforge" in output
    # An EMPTY model list is the STRONGEST claim -- nobody may plan onto those
    # cards -- so it must never render as "-", which reads like no restriction.
    assert "nothing may load" in output


def test_status_and_leases_list_show_lease_instances(
    monkeypatch: Any, live_server: ServerHandle
) -> None:
    """D91: which copy of a model runs on which cards, and whose, from `sfctl status`."""
    copy = {
        "id": "pub/x:2",
        "model": "pub/x:2",
        "base_model_id": "pub/x",
        "lease_id": "lease-b",
        "holder": "bench-b",
        "devices": [0, 1],
        "ctx_per_slot": 16384,
        "parallel": 4,
        "state": "loaded",
    }
    lease = {
        "id": "lease-b",
        "devices": [0, 1],
        "holder": "bench-b",
        "model_ids": ["pub/x:2"],
        "instances": [copy],
        "idle_s": 3,
        "expires_at": time.time() + 600,
    }
    real_status = cli_module.StudioForgeClient.status

    async def status_with_instances(self: Any) -> Any:
        payload = await real_status(self)
        payload["leases"] = [lease]
        return payload

    async def leases_with_instances(self: Any) -> Any:
        return {"leases": [lease], "count": 1}

    monkeypatch.setattr(cli_module.StudioForgeClient, "status", status_with_instances)
    monkeypatch.setattr(cli_module.StudioForgeClient, "leases", leases_with_instances)
    output = _all_output(_invoke(live_server, "status"))
    assert "Lease instances" in output and "pub/x:2" in output and "bench-b" in output
    assert "16384" in output
    listed = _all_output(_invoke(live_server, "leases", "list"))
    assert "pub/x:2 [0,1] loaded" in listed


def test_an_unreadable_lease_table_is_shown_and_can_be_declared_empty(
    monkeypatch: Any, live_server: ServerHandle
) -> None:
    async def leases(self: Any) -> Any:
        return {"leases": [], "count": 0, "lease_table": "unreadable"}

    real = cli_module.StudioForgeClient.status

    async def status(self: Any) -> Any:
        return {**await real(self), "lease_table": "unreadable"}

    sent: list[Any] = []

    async def declare(self: Any) -> Any:
        sent.append(True)
        return {"lease_table": "declared_empty", "standing": 1}

    monkeypatch.setattr(cli_module.StudioForgeClient, "leases", leases)
    monkeypatch.setattr(cli_module.StudioForgeClient, "status", status)
    for command in (["status"], ["leases", "list"]):
        assert "LEASE TABLE CANNOT BE READ" in _all_output(_invoke(live_server, *command))
    refused = _invoke(live_server, "leases", "declare-empty", "--yes")
    assert refused.exit_code != 0, "this server's table can be read"
    monkeypatch.setattr(cli_module.StudioForgeClient, "declare_leases_empty", declare)
    assert _invoke(live_server, "leases", "declare-empty").exit_code != 0 and not sent, "it asks"
    done = _all_output(_invoke(live_server, "leases", "declare-empty", "--yes"))
    assert "1 known lease(s) stand" in done


def test_leases_add_sends_instances(monkeypatch: Any, live_server: ServerHandle) -> None:
    """`sfctl leases add --instance` (D91): a plain id or a JSON object per copy."""
    seen: dict[str, Any] = {}

    async def create_lease(self: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return {
            "id": "lease-1",
            "devices": kwargs["devices"],
            "holder": kwargs["holder"],
            "instances": [
                {"id": "pub/x:2", "model": "pub/x:2", "devices": [2, 3], "state": "loaded"}
            ],
        }

    monkeypatch.setattr(cli_module.StudioForgeClient, "create_lease", create_lease)
    result = _invoke(
        live_server,
        "leases",
        "add",
        "--devices",
        "2,3",
        "--instance",
        "pub/x",
        "--instance",
        '{"model": "pub/x", "tag": "b", "launch": {"ctx_size": 8192}}',
    )
    assert result.exit_code == 0, _all_output(result)
    assert seen["instances"] == [
        {"model": "pub/x"},
        {"model": "pub/x", "tag": "b", "launch": {"ctx_size": 8192}},
    ]
    assert "instance pub/x:2 on GPU 2,3: loaded" in _all_output(result)
    bad = _invoke(live_server, "leases", "add", "--devices", "0", "--instance", "{nope")
    assert bad.exit_code != 0


def test_the_lease_plane_is_reachable_from_the_cli(live_server: ServerHandle) -> None:
    """`/api/leases` has been live with no CLI in front of it: create, list,
    touch and release all had to go through `sfctl mcp`."""
    from studioforge_companion import cli as cli_mod

    for name in ("list", "add", "release", "touch"):
        assert name in {c.name for c in cli_mod.leases_app.registered_commands}, name

    created = _invoke(
        live_server, "leases", "add", "--devices", "0", "--holder", "pytest", "--json"
    )
    if created.exit_code != 0:
        # CI has no NVIDIA driver, so the probe reports zero cards and the
        # server refuses device 0. That refusal still proves the request
        # reached `/api/leases` with the right body -- which is the wiring
        # under test -- so assert on it rather than skipping silently.
        refusal = json.loads(created.output)
        assert "CUDA device" in str(refusal.get("error", "")), refusal
        pytest.skip("no CUDA devices on this machine; lease round-trip needs one")
    lease_id = json.loads(created.output)["id"]
    try:
        listed = json.loads(_invoke(live_server, "leases", "list", "--json").output)
        assert any(entry["id"] == lease_id for entry in listed["leases"])
        # And status sees it, which is the whole point.
        status = json.loads(_invoke(live_server, "status", "--json").output)
        assert any(entry["id"] == lease_id for entry in status["leases"])
        touched = _invoke(live_server, "leases", "touch", lease_id, "--json")
        assert touched.exit_code == 0, _all_output(touched)
    finally:
        released = _invoke(live_server, "leases", "release", lease_id, "--json")
        assert released.exit_code == 0, _all_output(released)
    after = json.loads(_invoke(live_server, "leases", "list", "--json").output)
    assert not any(entry["id"] == lease_id for entry in after["leases"])


def test_the_headline_read_commands_exist(live_server: ServerHandle) -> None:
    """0.2.0's own features were reachable only through `sfctl mcp`."""
    from studioforge_companion import cli as cli_mod

    top = {c.name or c.callback.__name__.replace("_", "-") for c in cli_mod.app.registered_commands}
    assert "search" in top
    model_commands = {
        c.name or c.callback.__name__.replace("_", "-")
        for c in cli_mod.models_app.registered_commands
    }
    assert {"options", "repo", "load-recommended"} <= model_commands


# ---------------------------------------------------------------------------
# Minor contract fixes
# ---------------------------------------------------------------------------


def test_declining_a_prompt_is_a_different_exit_code_from_needing_one(monkeypatch: Any) -> None:
    """Both used to be 3, so a wrapper could not tell "pass --yes" (retryable)
    from "a human said no" (must not be retried)."""
    from studioforge_companion.client import EXIT_CONFIRM, EXIT_DECLINED

    assert EXIT_CONFIRM != EXIT_DECLINED

    monkeypatch.setattr(cli_module.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(cli_module.typer, "confirm", lambda *a, **k: False)
    with pytest.raises(typer.Exit) as declined:
        cli_module._confirm("do the thing?", yes=False)
    assert declined.value.exit_code == EXIT_DECLINED

    monkeypatch.setattr(cli_module.sys.stdin, "isatty", lambda: False, raising=False)
    with pytest.raises(typer.Exit) as needed:
        cli_module._confirm("do the thing?", yes=False)
    assert needed.value.exit_code == EXIT_CONFIRM


async def test_a_download_that_vanishes_is_not_reported_as_finished() -> None:
    """The follower returned its STARTING payload when the group stopped being
    listed, so a never-observed download printed the same success line as a
    verified one -- carrying status="queued"."""

    class _Client:
        async def downloads(self) -> dict[str, Any]:
            return {"downloads": []}

    result = await cli_module._follow_download(
        _Client(),  # type: ignore[arg-type]
        "group-1",
        {"repo_id": "someone/model-GGUF", "quant": "Q4_K_M", "status": "queued"},
    )
    assert result["vanished"] is True
    assert result["status"] != "queued"


def test_an_id_column_is_not_squeezed_to_nothing() -> None:
    """Model ids are `publisher/repo/file-stem`. Rich divides a narrow terminal
    proportionally, so the id folded to a few characters a line while
    single-digit numeric columns kept their width."""
    table = cli_module._table("Model", "State", "Ctx", "Port", "PID")
    by_header = {str(column.header): column for column in table.columns}
    assert by_header["Model"].min_width == cli_module._ID_COLUMN_MIN_WIDTH
    assert by_header["Ctx"].min_width is None


# ---------------------------------------------------------------------------
# D48: load tiers reach the CLI
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1, "1"),
        (2, "2"),
        (3, "3"),
        (None, ""),
        # A server that predates D48 omits the key entirely; so does a row the
        # server declined to tier. Neither is "no tier", so neither may borrow
        # the "-" that the other columns use for "not applicable".
        ("2", ""),
        ({}, ""),
        # `bool` subclasses `int`, so a naive isinstance check renders a JSON
        # `true` (a shape no server sends, but one a proxy could) as the tier
        # "True" in a column of digits.
        (True, ""),
        (False, ""),
    ],
)
def test_fmt_priority_is_a_bare_digit_or_nothing(value: Any, expected: str) -> None:
    assert cli_module.fmt_priority(value) == expected


def test_status_loaded_table_carries_the_tier(monkeypatch: Any, live_server: ServerHandle) -> None:
    """`sfctl status` is where an operator asks "why is my load being held?",
    and until D48 the tier that answers it was in `/api/status` but not in the
    table -- so a tier-1 resident and a background one looked identical.

    Injected at the client because a real loaded instance needs a real GPU.
    The two rows differ ONLY in `priority`, and every other cell is chosen to
    contain no digit `2`, so the assertion below pins the Prio cell alone.
    """
    real_status = cli_module.StudioForgeClient.status

    def _row(model_id: str, **extra: Any) -> dict[str, Any]:
        return {
            "model_id": model_id,
            "state": "ready",
            "plan": {"ctx_size": 4096},
            "port": 9001,
            "pid": 9004,
            "active_requests": 0,
            **extra,
        }

    async def status_with_two_instances(self: Any) -> Any:
        payload = await real_status(self)
        payload["loaded"] = [_row("tiered/alpha", priority=2), _row("legacy/alpha")]
        return payload

    monkeypatch.setattr(cli_module.StudioForgeClient, "status", status_with_two_instances)
    result = _invoke(live_server, "status", env={"COLUMNS": "200"})
    assert result.exit_code == 0, _all_output(result)
    output = _all_output(result)

    # The column exists, and sits between PID and the TTL countdown: they are
    # one policy (`models.ttl_by_priority` looks the countdown up by tier).
    assert "Prio" in output
    assert output.index("PID") < output.index("Prio") < output.index("TTL left")

    tiered = next(line for line in output.splitlines() if "tiered/alpha" in line)
    legacy = next(line for line in output.splitlines() if "legacy/alpha" in line)
    assert "2" in tiered
    assert "2" not in legacy


STUB_PROFILE = ServerProfile(name="stub", url="http://stub:1234")


def _recording_transport(seen: list[Any]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"plan": {"model_id": "m", "fits": True}})

    return httpx.MockTransport(handler)


async def test_load_recommended_omits_the_new_keys_when_the_flags_are_unset() -> None:
    """A pre-D48 server must see the request it saw before, byte for byte.

    `max_slots` and `persist` are additive, and FastAPI would reject an unknown
    field, so "unset" has to mean absent rather than `null`/`false`.
    """
    seen: list[Any] = []

    async with StudioForgeClient(STUB_PROFILE) as client:
        client.http._transport = _recording_transport(seen)  # noqa: SLF001 - shape the wire
        await client.load_recommended("m", ctx_size=8192)
        # An explicit false is still "no opinion" -- it must not appear either.
        await client.load_recommended("m", ctx_size=8192, max_slots=None, persist=False)

    assert seen == [{"ctx_size": 8192}, {"ctx_size": 8192}]


async def test_load_recommended_sends_the_new_keys_when_asked() -> None:
    seen: list[Any] = []

    async with StudioForgeClient(STUB_PROFILE) as client:
        client.http._transport = _recording_transport(seen)  # noqa: SLF001 - shape the wire
        await client.load_recommended(
            "m",
            ctx_size=8192,
            prefer_mode="dual_5090",
            kv_min="q8_0",
            max_slots=2,
            persist=True,
            priority=1,
        )

    assert seen == [
        {
            "ctx_size": 8192,
            "prefer_mode": "dual_5090",
            "kv_min": "q8_0",
            "max_slots": 2,
            "persist": True,
            "priority": 1,
        }
    ]


def _load_recommended_kwargs(monkeypatch: Any, *flags: str) -> dict[str, Any]:
    """Run `sfctl models load-recommended` against a recording client."""
    captured: dict[str, Any] = {}

    class _Recorder:
        async def load_recommended(self, model: str, **kwargs: Any) -> Any:
            captured["model"] = model
            captured.update(kwargs)
            return {"plan": {"model_id": model, "fits": True, "ctx_size": 8192}}

        async def settings(self, model: str) -> Any:
            # `--persist` reads the profile back; agreeing here keeps this test
            # about the flags rather than about the verification warning.
            return {"ctx_size": 8192}

    monkeypatch.setattr(cli_module, "with_client", lambda work: asyncio.run(work(_Recorder())))
    result = runner.invoke(
        cli_module.app,
        [
            "--url",
            "http://rig:1234",
            "--no-color",
            "models",
            "load-recommended",
            "big/model",
            "--ctx",
            "8192",
            *flags,
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, _all_output(result)
    return captured


def test_load_recommended_flags_reach_the_client(monkeypatch: Any) -> None:
    captured = _load_recommended_kwargs(monkeypatch, "--max-slots", "4", "--persist")
    assert captured["model"] == "big/model"
    assert captured["ctx_size"] == 8192
    assert captured["max_slots"] == 4
    assert captured["persist"] is True


def test_load_recommended_defaults_are_the_no_opinion_values(monkeypatch: Any) -> None:
    captured = _load_recommended_kwargs(monkeypatch)
    assert captured["max_slots"] is None
    assert captured["persist"] is False


#: What the server reports as having actually launched. `ctx_per_slot` is the
#: per-slot number; `ctx_size` on a plan can be the total across slots, which
#: is exactly the unit trap the readback has to avoid.
_LAUNCHED_PLAN = {
    "model_id": "big/model",
    "fits": True,
    "ctx_size": 16384,
    "ctx_per_slot": 8192,
    "parallel": 2,
    "kv_cache_type": "q8_0",
    "kv_cache_type_v": "q8_0",
}

_PERSISTED_SETTINGS = {
    "ctx_size": 8192,
    "parallel": 2,
    "kv_cache_type": "q8_0",
    "kv_cache_type_v": "q8_0",
}


def _run_persist(monkeypatch: Any, settings: Any, *flags: str) -> Any:
    """`load-recommended --persist` against a server whose settings are `settings`.

    `settings=None` stands for a settings read that failed outright.
    """

    class _Recorder:
        async def load_recommended(self, model: str, **kwargs: Any) -> Any:
            return {"plan": dict(_LAUNCHED_PLAN)}

        async def settings(self, model: str) -> Any:
            if settings is None:
                raise ApiError("boom", status_code=500)
            return dict(settings)

    monkeypatch.setattr(cli_module, "with_client", lambda work: asyncio.run(work(_Recorder())))
    return runner.invoke(
        cli_module.app,
        [
            "--url",
            "http://rig:1234",
            "--no-color",
            "models",
            "load-recommended",
            "big/model",
            "--ctx",
            "8192",
            "--persist",
            *flags,
        ],
        catch_exceptions=False,
    )


def test_persist_says_nothing_when_the_server_really_wrote_the_profile(monkeypatch: Any) -> None:
    result = _run_persist(monkeypatch, _PERSISTED_SETTINGS)
    assert result.exit_code == 0, _all_output(result)
    assert "did not persist" not in _all_output(result)


def test_persist_warns_when_an_old_server_silently_dropped_it(monkeypatch: Any) -> None:
    """A pre-D48 server answers 200 and ignores the unknown `persist` field.

    FastAPI drops an extra body key rather than rejecting it, so the load
    succeeds and the operator's explicit write intent evaporates with no
    signal at all. The settings row is therefore read back, not assumed.
    """
    result = _run_persist(monkeypatch, {"ctx_size": None, "parallel": None})
    assert result.exit_code == 0, _all_output(result)
    output = _all_output(result)
    assert "did not persist" in output
    assert "sfctl models settings big/model" in output


def test_persist_warning_names_the_field_that_disagrees(monkeypatch: Any) -> None:
    """The NEW server's best-effort skip surfaces here too, so say what differs."""
    result = _run_persist(monkeypatch, {**_PERSISTED_SETTINGS, "parallel": 4})
    assert result.exit_code == 0, _all_output(result)
    output = _all_output(result)
    assert "did not persist" in output
    assert "parallel" in output


def test_persist_compares_ctx_per_slot_not_the_plans_total(monkeypatch: Any) -> None:
    """`settings.ctx_size` is PER SLOT; a plan's `ctx_size` may be the total.

    Comparing the two name-to-name would warn on every correctly persisted
    multi-slot model, which is worse than not warning at all.
    """
    result = _run_persist(monkeypatch, _PERSISTED_SETTINGS)
    assert "did not persist" not in _all_output(result)
    # ...and the total really is the wrong number to have compared against.
    assert _LAUNCHED_PLAN["ctx_size"] != _PERSISTED_SETTINGS["ctx_size"]


def test_persist_warns_when_the_settings_cannot_be_read_back(monkeypatch: Any) -> None:
    """Verification must never turn a successful load into a failed command."""
    result = _run_persist(monkeypatch, None)
    assert result.exit_code == 0, _all_output(result)
    assert "could not be read back" in _all_output(result)


def test_persist_warning_does_not_pollute_the_json_payload(monkeypatch: Any) -> None:
    """The note is human-only, so it goes to stderr like every other one here.

    `--json` promises a parseable stdout; a caller piping into `jq` must not
    have to strip prose off the front of the payload.
    """
    result = _run_persist(monkeypatch, {"ctx_size": None}, "--json")
    assert result.exit_code == 0, _all_output(result)
    assert json.loads(result.stdout) == {"plan": _LAUNCHED_PLAN}
    assert "did not persist" not in result.stdout
    assert "did not persist" in result.stderr


def test_no_readback_at_all_without_persist(monkeypatch: Any) -> None:
    """Without `--persist` there is no write intent, so nothing is verified."""
    asked: list[str] = []

    class _Recorder:
        async def load_recommended(self, model: str, **kwargs: Any) -> Any:
            return {"plan": dict(_LAUNCHED_PLAN)}

        async def settings(self, model: str) -> Any:
            asked.append(model)
            return {}

    monkeypatch.setattr(cli_module, "with_client", lambda work: asyncio.run(work(_Recorder())))
    result = runner.invoke(
        cli_module.app,
        ["--url", "http://rig:1234", "--no-color", "models", "load-recommended", "m", "--ctx", "8"],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, _all_output(result)
    assert asked == []
    assert "did not persist" not in _all_output(result)


async def test_load_recommended_sends_the_slot_shape_only_when_asked() -> None:
    """D72: `min_slots` and `kv_unified` follow the same rule as the D48 keys --
    absent unless set -- so an older server sees the request it always saw.
    An explicit `kv_unified: false` is an opinion ("partitioned") and is sent."""
    seen: list[Any] = []

    async with StudioForgeClient(STUB_PROFILE) as client:
        client.http._transport = _recording_transport(seen)  # noqa: SLF001 - shape the wire
        await client.load_recommended("m", ctx_size=8192, min_slots=None, kv_unified=None)
        await client.load_recommended("m", ctx_size=8192, min_slots=2, kv_unified=True)
        await client.load_recommended("m", ctx_size=8192, kv_unified=False)

    assert seen == [
        {"ctx_size": 8192},
        {"ctx_size": 8192, "min_slots": 2, "kv_unified": True},
        {"ctx_size": 8192, "kv_unified": False},
    ]


def test_the_slot_shape_flags_reach_the_client(monkeypatch: Any) -> None:
    captured = _load_recommended_kwargs(monkeypatch, "--min-slots", "2", "--kv-unified")
    assert captured["min_slots"] == 2
    assert captured["kv_unified"] is True
    assert _load_recommended_kwargs(monkeypatch, "--kv-partitioned")["kv_unified"] is False
    unset = _load_recommended_kwargs(monkeypatch)
    assert unset["min_slots"] is None
    assert unset["kv_unified"] is None, "no flag is no opinion, not 'partitioned'"


def _run_shape(monkeypatch: Any, launched: dict[str, Any], *flags: str) -> Any:
    """`load-recommended` against a server that launched ``launched``."""

    class _Recorder:
        async def load_recommended(self, model: str, **kwargs: Any) -> Any:
            return {"plan": dict(launched)}

    monkeypatch.setattr(cli_module, "with_client", lambda work: asyncio.run(work(_Recorder())))
    return runner.invoke(
        cli_module.app,
        [
            "--url",
            "http://rig:1234",
            "--no-color",
            "models",
            "load-recommended",
            "big/model",
            "--ctx",
            "8192",
            *flags,
        ],
        catch_exceptions=False,
    )


def test_a_slot_shape_an_old_server_dropped_is_a_warning_not_a_failure(monkeypatch: Any) -> None:
    """A pre-D72 server ignores both body fields and loads its usual one slot."""
    one_slot = {"ctx_size": 8192, "ctx_per_slot": 8192, "parallel": 1}
    result = _run_shape(monkeypatch, one_slot, "--min-slots", "2", "--kv-unified")
    assert result.exit_code == 0, _all_output(result)
    assert "did not load in the slot shape asked for" in result.stderr
    assert "--kv-unified asked for one shared pool" in result.stderr
    assert "--min-slots asked for at least 2 slots; it has 1" in result.stderr
    assert "slot shape" not in result.stdout


def test_the_slot_shape_that_launched_says_nothing(monkeypatch: Any) -> None:
    pool = {"ctx_size": 8192, "ctx_per_slot": 8192, "parallel": 2, "kv_unified": True}
    result = _run_shape(monkeypatch, pool, "--min-slots", "2", "--kv-unified")
    assert result.exit_code == 0, _all_output(result)
    assert "slot shape" not in _all_output(result)


def _busy_response(payload: Any, *, headers: dict[str, str] | None = None) -> httpx.Response:
    request = httpx.Request("POST", "http://rig:1234/api/models/beta/load")
    return httpx.Response(503, json=payload, headers=headers, request=request)


def test_priority_hold_names_the_holder_and_its_tier() -> None:
    """D46's refusal prose explains the POLICY at length; the operator staring
    at a failed command needs the two facts -- who has the cards, and for how
    long -- so the message is replaced rather than appended to."""
    error = StudioForgeClient._error_from(  # noqa: SLF001 - the parser is the unit
        _busy_response(
            {
                "error": {
                    "message": (
                        "a priority 1 model ('qwen-chat') is loading; requests and loads "
                        "for lower-priority models are held off until it is serving so it "
                        "gets the cards and the bandwidth. Retry shortly."
                    ),
                    "type": "server_error",
                    "code": "priority_hold",
                    "param": None,
                    "studioforge": {
                        "busy": {"loading": "qwen-chat"},
                        "retry_after_s": 10,
                        "priority_hold": {"model_id": "qwen-chat", "priority": 1},
                    },
                }
            }
        )
    )
    assert isinstance(error, ApiError)
    assert error.code == "priority_hold"
    assert error.status_code == 503
    assert error.message == (
        "held off while tier-1 'qwen-chat' loads (the server asked for 10s before retrying)"
    )
    assert "lower-priority models are held off" not in error.message
    assert any("qwen-chat" in s and "sfctl status" in s for s in error.suggestions)
    assert any("wait 10s" in s for s in error.suggestions)


def test_priority_hold_is_recognised_from_the_details_block_alone() -> None:
    """The code is the primary signal, but the holder block is what carries the
    facts -- a 503 that only has the block must still be rewritten."""
    error = StudioForgeClient._error_from(  # noqa: SLF001
        _busy_response(
            {
                "error": {
                    "message": "a priority 2 model ('agent-model') is loading; retry shortly.",
                    "type": "server_error",
                    "code": "model_busy",
                    "studioforge": {"priority_hold": {"model_id": "agent-model", "priority": 2}},
                }
            }
        )
    )
    assert isinstance(error, ApiError)
    assert error.message == "held off while tier-2 'agent-model' loads"


def test_priority_hold_without_a_holder_block_still_reads_as_a_hold() -> None:
    """An older/leaner server may send the code with no diagnostics at all."""
    error = StudioForgeClient._error_from(  # noqa: SLF001
        _busy_response(
            {"error": {"message": "held", "type": "server_error", "code": "priority_hold"}}
        )
    )
    assert isinstance(error, ApiError)
    assert error.message == "held off while 'another model' loads"
    assert "tier-" not in error.message


def test_priority_hold_never_renders_a_boolean_tier() -> None:
    """`bool` is an `int`, so an unsanitised `true` would print "tier-True"."""
    error = StudioForgeClient._error_from(  # noqa: SLF001
        _busy_response(
            {
                "error": {
                    "message": "held",
                    "code": "priority_hold",
                    "studioforge": {"priority_hold": {"model_id": "x", "priority": True}},
                }
            }
        )
    )
    assert isinstance(error, ApiError)
    assert error.message == "held off while 'x' loads"
    assert "True" not in error.message


def test_a_plain_model_busy_503_is_unchanged_by_the_hold_branch() -> None:
    """The hold rewrite sits on the SHARED 503 path, so the ordinary
    "a request is in flight" refusal is the regression to watch: its message,
    suggestions and code must come through exactly as they did before D48."""
    error = StudioForgeClient._error_from(  # noqa: SLF001
        _busy_response(
            {
                "error": {
                    "message": "model 'beta' is busy serving another request",
                    "type": "server_error",
                    "code": "model_busy",
                    "param": None,
                    "studioforge": {
                        "busy": {"active_requests": 1},
                        "retry_after_s": 10,
                        "suggestions": ["try again once the current request drains"],
                    },
                }
            }
        )
    )
    assert isinstance(error, ApiError)
    assert error.code == "model_busy"
    assert error.status_code == 503
    assert error.message == (
        "model 'beta' is busy serving another request (the server asked for 10s before retrying)"
    )
    assert "held off" not in error.message
    assert error.suggestions == [
        "try again once the current request drains",
        "wait 10s and run the same command again",
    ]


def test_a_benchmark_busy_503_is_also_untouched() -> None:
    """The other per-raise code override on the same class (`benchmark_busy`)
    shares the path; only `priority_hold` may claim the rewrite."""
    error = StudioForgeClient._error_from(  # noqa: SLF001
        _busy_response(
            {
                "error": {
                    "message": "a parallel benchmark is running on 'gamma'",
                    "code": "benchmark_busy",
                    "studioforge": {"retry_after_s": 30},
                }
            },
            headers={"Retry-After": "30"},
        )
    )
    assert isinstance(error, ApiError)
    assert error.code == "benchmark_busy"
    assert error.message.startswith("a parallel benchmark is running on 'gamma'")
    assert "held off" not in error.message


# ---------------------------------------------------------------------------
# Version skew: say so once, on stderr, and never fail because of it (D53)
# ---------------------------------------------------------------------------


def test_version_tuple_reads_both_spellings_of_one_release() -> None:
    """The display date and its PEP 440 twin must compare equal.

    `1.26-08-31` is what `/health` reports; `1.26.8.31` is what the wheel
    metadata has to say, because PEP 440 cannot spell a hyphenated date. A
    parser that saw those as different versions would warn on every single
    invocation against a perfectly matched pair.
    """
    assert cli_module._version_tuple("1.26-08-31") == (1, 26, 8, 31)
    assert cli_module._version_tuple("1.26.8.31") == (1, 26, 8, 31)
    assert cli_module._version_tuple("1.26-08-28") < cli_module._version_tuple("1.26-08-31")
    # Junk is silence, not a crash and not a warning.
    assert cli_module._version_tuple("v1.26-08-31") is None
    assert cli_module._version_tuple("dev") is None


def test_a_stale_sfctl_warns_once_without_changing_the_exit_code(
    live_server: ServerHandle, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Aug-26 doc's own item recurred at a three-day skew, so any
    inequality warns -- worded as information, never fatal."""
    monkeypatch.setattr(cli_module, "__version__", "1.26-08-01")
    monkeypatch.setattr(cli_module, "_SKEW_WARNED", False)

    result = _invoke(live_server, "status")

    assert result.exit_code == 0, _all_output(result)
    text = _all_output(result)
    assert "warning: sfctl 1.26-08-01 is behind the server" in text
    assert "uv tool install --reinstall" in text

    # Once per process: sfctl runs in loops in scripts, and a warning that is
    # noise is a warning nobody reads.
    again = _invoke(live_server, "status")
    assert "warning: sfctl" not in _all_output(again)


def test_a_matched_pair_says_nothing(
    live_server: ServerHandle, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studioforge import __version__ as server_version

    monkeypatch.setattr(cli_module, "__version__", server_version)
    monkeypatch.setattr(cli_module, "_SKEW_WARNED", False)

    result = _invoke(live_server, "status")
    assert result.exit_code == 0, _all_output(result)
    assert "warning: sfctl" not in _all_output(result)


def test_json_output_stays_quiet_and_still_parses(
    live_server: ServerHandle, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--json`` is a contract: a caller asking for machine output asked for
    quiet, and a stray line is the difference between a script working and not."""
    monkeypatch.setattr(cli_module, "__version__", "1.26-08-01")
    monkeypatch.setattr(cli_module, "_SKEW_WARNED", False)

    result = _invoke(live_server, "status", "--json")

    assert result.exit_code == 0, _all_output(result)
    assert "warning: sfctl" not in _all_output(result)
    assert json.loads(result.output) is not None


def test_an_unusable_health_answer_never_changes_a_command(
    live_server: ServerHandle, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A version check must never be why a working command looks broken."""
    monkeypatch.setattr(cli_module, "_SKEW_WARNED", False)
    cli_module._warn_on_skew(None)
    cli_module._warn_on_skew("not-a-version")
    assert cli_module._SKEW_WARNED is False, "silence is not the once-per-process shot"

    async def boom(self: Any) -> Any:
        raise RuntimeError("no /health here")

    monkeypatch.setattr(cli_module.StudioForgeClient, "health", boom)
    result = _invoke(live_server, "status")
    assert result.exit_code == 0, _all_output(result)


# ---------------------------------------------------------------------------
# Downloads driven remotely: exact selectors, --wait, the queue, leftovers, delete
# ---------------------------------------------------------------------------


def _sfctl(monkeypatch: Any, client: Any, *args: str) -> Any:
    monkeypatch.setattr(cli_module, "with_client", lambda work: asyncio.run(work(client)))
    monkeypatch.setattr(cli_module, "_WAIT_POLL_S", 0.0)
    return runner.invoke(
        cli_module.app, ["--url", "http://rig:1234", "--no-color", *args], catch_exceptions=False
    )


async def test_start_download_sends_the_selectors_only_when_set() -> None:
    seen: list[Any] = []

    async with StudioForgeClient(STUB_PROFILE) as client:
        client.http._transport = _recording_transport(seen)  # noqa: SLF001 - shape the wire
        await client.start_download("a/b", quant="Q4_K_M")
        await client.start_download("a/b", file="Q8_0/b-Q8_0.gguf")
        await client.start_download("a/b", group_id="a-b-q8_0")

    assert "file" not in seen[0] and "group_id" not in seen[0]
    assert seen[1]["file"] == "Q8_0/b-Q8_0.gguf" and "group_id" not in seen[1]
    assert seen[2]["group_id"] == "a-b-q8_0" and "file" not in seen[2]
    assert all("revision" not in body and body["include_mmproj"] is True for body in seen)


async def test_start_download_sends_a_revision_when_one_is_given() -> None:
    """D93: --revision pins the commit; the projector flag is always explicit."""
    seen: list[Any] = []
    sha = "0123456789abcdef0123456789abcdef01234567"

    async with StudioForgeClient(STUB_PROFILE) as client:
        client.http._transport = _recording_transport(seen)  # noqa: SLF001 - shape the wire
        await client.start_download("a/b", revision=sha, include_mmproj=False)

    assert seen[0]["revision"] == sha and seen[0]["include_mmproj"] is False


class _DownloadRecorder:
    """The client calls ``sfctl download`` and ``sfctl downloads`` make."""

    def __init__(self, polls: list[list[dict[str, Any]]]) -> None:
        self.polls = polls
        self.started: dict[str, Any] = {}
        self.calls: list[tuple[str, Any]] = []

    async def start_download(self, repo_id: str, **kwargs: Any) -> Any:
        self.started = {"repo_id": repo_id, **kwargs}
        return {
            "group_id": "g1",
            "repo_id": repo_id,
            "quant": "Q8_0",
            "model_id": f"{repo_id}/M-Q8_0",
            "dest_files": ["M-Q8_0.gguf"],
            "downloads": [],
        }

    async def downloads(self) -> Any:
        rows = self.polls.pop(0) if len(self.polls) > 1 else self.polls[0]
        return {"downloads": rows, "active": [r for r in rows if r["status"] == "running"]}

    async def pause_download(self, group_id: str) -> Any:
        self.calls.append(("pause", group_id))
        return {"group_id": group_id, "status": "paused"}

    async def cancel_download(self, group_id: str, *, delete_partial: bool = True) -> Any:
        self.calls.append(("cancel", (group_id, delete_partial)))
        return {"group_id": group_id, "canceled": True}

    async def download_leftovers(self) -> Any:
        return {"leftovers": [{"path": "/m/a.gguf.part"}], "count": 1, "total_bytes": 3}

    async def delete_download_leftovers(self, *, confirm: bool) -> Any:
        self.calls.append(("leftovers-delete", confirm))
        return {"removed": [{"path": "/m/a.gguf.part", "size_bytes": 3}], "failed": []}


def _row(status: str, verified: str | None = None) -> dict[str, Any]:
    return {
        "group_id": "g1",
        "id": "g1:M",
        "filename": "Q8_0/M-Q8_0.gguf",
        "status": status,
        "verified": verified,
        "percent": 100.0 if status == "completed" else 10.0,
    }


def test_download_wait_json_blocks_until_terminal_and_prints_the_final_state(
    monkeypatch: Any,
) -> None:
    client = _DownloadRecorder([[_row("running")], [_row("completed", "sha256")]])
    result = _sfctl(
        monkeypatch, client, "download", "a/b", "--file", "Q8_0/M-Q8_0.gguf", "--wait", "--json"
    )
    assert result.exit_code == 0, _all_output(result)
    doc = json.loads(result.stdout)
    assert doc["status"] == "completed" and doc["model_id"] == "a/b/M-Q8_0"
    assert doc["downloads"][0]["verified"] == "sha256"
    assert client.started["file"] == "Q8_0/M-Q8_0.gguf" and client.started["quant"] is None


@pytest.mark.parametrize("status", ["failed", "canceled", "paused"])
def test_download_wait_exits_non_zero_unless_it_completed(monkeypatch: Any, status: str) -> None:
    client = _DownloadRecorder([[_row(status)]])
    result = _sfctl(monkeypatch, client, "download", "a/b", "--group-id", "g1", "--wait", "--json")
    assert result.exit_code == cli_module.EXIT_DOWNLOAD_INCOMPLETE == 7
    assert json.loads(result.stdout)["status"] == status


def test_download_wait_timeout_has_its_own_exit_code(monkeypatch: Any) -> None:
    client = _DownloadRecorder([[_row("running")]])
    result = _sfctl(monkeypatch, client, "download", "a/b", "--wait", "--json", "--timeout", "0")
    assert result.exit_code == cli_module.EXIT_WAIT_TIMEOUT == 8
    doc = json.loads(result.stdout)
    assert doc["wait"] == "timeout" and doc["status"] == "running"
    usage = _sfctl(monkeypatch, client, "download", "a/b", "--timeout", "5")
    assert usage.exit_code == cli_module.EXIT_USAGE


class _FlakyRecorder(_DownloadRecorder):
    """Polls that fail ``failures`` times in a row before answering."""

    def __init__(self, failures: int, error: Exception) -> None:
        super().__init__([[_row("completed", "sha256")]])
        self.failures = failures
        self.error = error
        self.polls_seen = 0

    async def downloads(self) -> Any:
        self.polls_seen += 1
        if self.failures > 0:
            self.failures -= 1
            raise self.error
        return await super().downloads()


def _unreachable() -> Exception:
    from studioforge_companion.client import ServerUnreachable

    return ServerUnreachable("connection refused")


def test_download_wait_rides_out_transient_poll_errors(monkeypatch: Any) -> None:
    busy = ApiError("busy", code="server_busy", status_code=503)
    for error in (_unreachable(), busy):
        client = _FlakyRecorder(cli_module._WAIT_RETRIES, error)
        result = _sfctl(monkeypatch, client, "download", "a/b", "--wait", "--json")
        assert result.exit_code == 0, _all_output(result)
        assert json.loads(result.stdout)["status"] == "completed"


def test_download_wait_gives_up_after_the_retries_with_its_own_exit_code(
    monkeypatch: Any,
) -> None:
    client = _FlakyRecorder(cli_module._WAIT_RETRIES + 1, _unreachable())
    result = _sfctl(monkeypatch, client, "download", "a/b", "--wait", "--json")
    assert result.exit_code == cli_module.EXIT_WAIT_LOST == 9
    doc = json.loads(result.stdout)
    assert doc["wait"] == "lost" and "connection refused" in doc["error"]
    assert client.polls_seen == cli_module._WAIT_RETRIES + 1


def test_download_wait_does_not_retry_a_real_refusal(monkeypatch: Any) -> None:
    client = _FlakyRecorder(1, ApiError("nope", code="invalid_request", status_code=400))
    # Raised as the API error it is (sfctl's error handler maps that to exit 1).
    with pytest.raises(ApiError):
        _sfctl(monkeypatch, client, "download", "a/b", "--wait", "--json")
    assert client.polls_seen == 1


def test_download_wait_exit_codes_are_in_the_help() -> None:
    top = runner.invoke(cli_module.app, ["--help"], catch_exceptions=False).output
    for code in ("7", "8", "9"):
        assert f"  {code}  download --wait" in top
    sub = runner.invoke(cli_module.app, ["download", "--help"], catch_exceptions=False).output
    assert "--timeout" in sub and "Exit 7" in sub


def test_download_without_wait_returns_at_once_and_exclusive_flags_are_refused(
    monkeypatch: Any,
) -> None:
    client = _DownloadRecorder([[_row("running")]])
    result = _sfctl(monkeypatch, client, "download", "a/b", "--quant", "Q8_0", "--json")
    assert result.exit_code == 0 and json.loads(result.stdout)["group_id"] == "g1"
    clash = _sfctl(monkeypatch, client, "download", "a/b", "--quant", "Q8_0", "--file", "x.gguf")
    assert clash.exit_code == cli_module.EXIT_USAGE


def test_downloads_subcommands_reach_the_client(monkeypatch: Any) -> None:
    client = _DownloadRecorder([[_row("running")]])
    listed = _sfctl(monkeypatch, client, "downloads", "list", "--json")
    assert listed.exit_code == 0 and json.loads(listed.stdout)["downloads"][0]["group_id"] == "g1"
    assert _sfctl(monkeypatch, client, "downloads", "pause", "g1").exit_code == 0
    cancel = _sfctl(monkeypatch, client, "downloads", "cancel", "g1", "--yes", "--json")
    assert cancel.exit_code == 0
    assert client.calls == [("pause", "g1"), ("cancel", ("g1", True))]

    leftovers = _sfctl(monkeypatch, client, "downloads", "leftovers", "--json")
    assert json.loads(leftovers.stdout)["count"] == 1
    assert ("leftovers-delete", True) not in client.calls
    deleted = _sfctl(monkeypatch, client, "downloads", "leftovers", "--delete", "--yes", "--json")
    assert deleted.exit_code == 0 and ("leftovers-delete", True) in client.calls


def test_models_delete_exits_non_zero_when_a_file_was_not_removed(monkeypatch: Any) -> None:
    class _Client:
        async def delete_model(self, model: str, **kwargs: Any) -> Any:
            return {
                "model_id": model,
                "removed": ["/m/a.gguf.part"],
                "failed": [{"path": "/m/a.gguf", "reason": "PermissionError: in use"}],
            }

    result = _sfctl(
        monkeypatch, _Client(), "models", "delete", "a/b/c", "--files", "--yes", "--json"
    )
    assert result.exit_code == 1
    doc = json.loads(result.stdout)
    assert doc["removed"] == ["/m/a.gguf.part"] and doc["model_id"] == "a/b/c"

    human = _sfctl(monkeypatch, _Client(), "models", "delete", "a/b/c", "--files", "--yes")
    assert human.exit_code == 1
    assert "NOT removed /m/a.gguf" in _all_output(human)


def test_usage_prints_a_table_with_totals_and_passes_the_filters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}
    row = {
        "key_id": "key:ab12",
        "key_name": "laptop",
        "model": "",
        "requests": 1200,
        "errors": 2,
        "prompt_tokens": 90211,
        "completion_tokens": 18444,
        "unknown_usage_requests": 1,
    }
    payload = {"group_by": ["key", "model"], "rows": [row], "totals": row, "truncated": False}

    class _Usage:
        async def request(self, method: str, path: str, **kwargs: Any) -> Any:
            seen.update(method=method, path=path, **kwargs)
            return payload

    monkeypatch.setattr(cli_module, "with_client", lambda work: asyncio.run(work(_Usage())))
    result = runner.invoke(cli_module.app, ["usage", "--from", "2026-12-01", "--key", "laptop"])
    assert result.exit_code == 0, result.output
    assert seen["path"] == "usage" and seen["params"]["from"] == "2026-12-01"
    assert seen["params"]["key"] == "laptop" and seen["params"]["group_by"] == "key,model"
    for text in ("laptop", "(none)", "90,211", "18,444", "total"):
        assert text in result.output, result.output
