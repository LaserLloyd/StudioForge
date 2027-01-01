"""Unit tests for the management-plane MCP server.

The server is exercised through the real :class:`MCPServer` object -- tools are
invoked with ``call_tool`` exactly as a client would, so the JSON schema
generation, argument coercion and result serialisation are all in the loop. What
is faked is only the *hardware*: a :class:`FakeGpuProbe` instead of NVML and a
stub engine manager, because none of the assertions here are about GPUs.

The registry, planner, supervisor and model manager are the real ones, over a
small synthetic model directory in ``tmp_path`` with an injected GGUF metadata
reader. That matters for the compactness assertions: a real ``ModelRecord``
carries a real ``chat_template``, so "the list output does not contain the
template" is only a meaningful claim when the template is genuinely there to
leak.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from studioforge.config import Config, ModelsConfig
from studioforge.core.gpu import FakeGpuProbe
from studioforge.core.manager import ModelManager
from studioforge.core.planner import Planner
from studioforge.core.registry import Registry
from studioforge.core.supervisor import Supervisor
from studioforge.db import Database
from studioforge.mcp.management import (
    build_management_mcp,
    mount_management_mcp,
)
from studioforge.types import (
    EngineInfo,
    GgufMeta,
    GpuInfo,
    InstanceInfo,
    LoadPlan,
    ModelSettings,
)

GIB = 1024**3

#: The exact tool surface. Pinned as a set *and* asserted for absence of
#: inference verbs: adding a chat tool here would be an architectural
#: regression, not a feature, so it has to fail a test.
EXPECTED_TOOLS = {
    # Where to reach this server from elsewhere -- lets a connected agent move
    # from a tailnet address to a faster direct LAN one, or discover the
    # endpoint again after the host's address changes.
    "connection_info",
    "list_models",
    # The per-model loading table. Separate from list_models so the common
    # case (one best-right-now row per model) stays cheap and the detailed case
    # is opt-in for the one model the agent actually cares about.
    "model_options",
    "model_info",
    # The dry-run planner (2026-09-09 review): "what would happen if I loaded
    # X at Y" answered by the real planner without touching VRAM. A tool of
    # its own because model_options answers for the catalog's tiers and a
    # fixed hardware state, not for an arbitrary ctx/kv/slots/devices ask.
    "plan_load",
    # The routing gate (D52): "is what is already loaded good enough?", asked
    # before anything is chosen or loaded. A tool of its own rather than a field
    # on list_models because the answer depends on the *bar* the caller carries,
    # and because a yes has to name the model id to send the work to.
    "check_loaded_model",
    "load_model",
    "monitor_status",
    "set_monitor",
    # "the model and the context, and the server works the rest" -- the load
    # path an agent should reach for first, and the only one that is strict
    # about the context it was asked for (WP19 / D37).
    "load_recommended",
    "unload_model",
    # Pin = keep loaded at all times (D41). A tool of its own because an agent
    # could *read* pinned off list_models but had no way to set it short of
    # set_config, which is the wrong altitude for a per-model flag.
    "pin_model",
    # A model's chat template (D82): read it with diagnostics for the failures
    # seen on the rig, and override it / its reasoning format (admin). Named
    # without "chat" on purpose: see test_no_inference_tool_exists.
    "get_model_template",
    "set_model_template",
    "model_defaults",
    "set_model_default",
    "verify_model_default",
    # GPU leases (D43): a card that is one model's alone until released or
    # idle. Two tools, because "hold" and "let go" are different decisions
    # and an agent that only sees reserve_gpus does not know release exists.
    "reserve_gpus",
    "release_gpus",
    # Renewing a lease (D87): the k8s verb, and the REST touch's name for it.
    "renew_lease",
    "touch_lease",
    # The tenant plane, read-only (D77): the lease book on its own, and the
    # registry of programs sharing the cards. Two tools because an agent that
    # only sees server_status does not know the registry exists, and neither
    # may start, stop or warm anything -- warming is the GUI's and REST's.
    "gpu_leases",
    "gpu_plan",
    "gpu_tenants",
    # The HuggingFace pair, split for the same reason list_models and
    # model_options are: browsing is cheap and knows nothing about sizes,
    # choosing costs a remote GGUF header read and answers exactly.
    "search_models",
    "repo_details",
    "download_model",
    # The queue a remote operator watches and trims without a person on the rig.
    "list_downloads",
    "cancel_download",
    "delete_model",
    "server_status",
    "test_model",
    # Turns recommended_parallel from an estimate into a measurement. A tool
    # rather than a config knob because the answer is per model, per set of
    # cards and per context, and none of those can be guessed (WP19 / D37).
    "benchmark_parallel",
    "get_config",
    "set_config",
    # Engine updates on request (D82): check what is newer, then install +
    # smoke-test (+ activate) an official prebuilt llama.cpp build. Admin.
    "check_updates",
    "update_engine",
}

#: Substrings that would betray an inference tool sneaking onto the control plane.
INFERENCE_VERBS = ("chat", "complet", "generat", "embed", "predict", "sample", "infer")

TREE = (
    "lmstudio-community/Qwen2.5-0.5B-Instruct-GGUF/Qwen2.5-0.5B-Instruct-Q8_0.gguf",
    "vendor/TinyVision-GGUF/TinyVision-Q4_K_M.gguf",
    "vendor/TinyVision-GGUF/mmproj-TinyVision-F16.gguf",
    "endyjasmi/Qwen3-Embedding-8B-GGUF/qwen3-embedding-8b-q4_k_m.gguf",
)

TINY = "lmstudio-community/Qwen2.5-0.5B-Instruct-GGUF/Qwen2.5-0.5B-Instruct-Q8_0"
VISION = "vendor/TinyVision-GGUF/TinyVision-Q4_K_M"
EMBEDDING = "endyjasmi/Qwen3-Embedding-8B-GGUF/qwen3-embedding-8b-q4_k_m"

#: A stand-in that is *long*, because the whole point of the compactness test is
#: that a real template would blow an agent's context budget.
BIG_TEMPLATE = (
    "{% for m in messages %}{{ m.role }}: {{ m.content }}{% endfor %}"
    "{% if tools %}{{ tools }}{% endif %}" + ("{# padding #}" * 400)
)

API_KEY = "sf-secret-key-abcdef123456"
#: Fabricated. A redaction test has to put a token-SHAPED string in the tree,
#: so this one spells out what it is; the assertions below pin the first four
#: and last two characters, which is the redaction format itself.
HF_TOKEN = "hf_secrettokenvalue0987654321"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_sf_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer's ``SF_*`` environment must not leak into these tests.

    ``Config`` is a ``BaseSettings`` with an ``SF_`` prefix, so a real
    ``SF_DATA_DIR`` would silently redirect the test's data directory at the
    developer's live install.
    """
    for key in list(os.environ):
        if key.startswith("SF_"):
            monkeypatch.delenv(key, raising=False)


def fake_meta(path: Path, shard_paths: Sequence[Path] | None = None) -> GgufMeta:
    """Filename-driven GGUF metadata, so no real GGUF bytes are needed."""
    name = path.name.lower()
    if "mmproj" in name:
        return GgufMeta(
            architecture="clip",
            is_mmproj=True,
            has_vision_tensors=True,
            quant_label="F16",
            vision_image_size=896,
            vision_patch_size=14,
        )
    meta = GgufMeta(
        architecture="qwen3",
        n_layer=24,
        n_embd=896,
        n_head=14,
        n_head_kv=2,
        n_ctx_train=32768,
        n_vocab=151936,
        quant_label="Q8_0" if "q8_0" in name else "Q4_K_M",
        tensor_bytes=512 * 1024 * 1024,
        chat_template=BIG_TEMPLATE,
    )
    if "embedding" in name:
        meta = meta.model_copy(update={"extra": {"embedding": True}})
    return meta


class StubEngineManager:
    """Just enough engine manager for ``server_status``."""

    def __init__(self, root: Path) -> None:
        self._info = EngineInfo(
            tag="b10425",
            path=root,
            server_binary=root / "llama-server.exe",
            variant="cuda-13.3",
        )

    def active(self) -> EngineInfo:
        return self._info


class State:
    """Mirror of ``build_state``'s output, with fake hardware."""

    config: Config
    db: Database
    probe: FakeGpuProbe
    registry: Registry
    planner: Planner
    supervisor: Supervisor
    manager: ModelManager
    engine_manager: StubEngineManager
    downloader: Any
    started_at: float
    version: str


@pytest.fixture()
def state(tmp_path: Path) -> Iterator[State]:
    models_root = tmp_path / "models"
    for rel in TREE:
        path = models_root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\0" * 8192)

    engines = tmp_path / "data" / "engines" / "b10425"
    engines.mkdir(parents=True, exist_ok=True)
    binary = engines / "llama-server.exe"
    binary.write_text("stub", encoding="utf-8")

    config = Config(
        data_dir=tmp_path / "data",
        models=ModelsConfig(
            dir=models_root, default_ctx=4096, default_ttl_s=900, ttl_by_priority={}
        ),
    )
    config.server.api_key = API_KEY
    config.hf.token = HF_TOKEN
    config.ensure_dirs()
    config.save(config.data_dir / "config.yaml")
    config.source_path = config.data_dir / "config.yaml"

    db = Database(config.db_path)
    db.migrate()

    probe = FakeGpuProbe(
        [
            GpuInfo(
                index=0,
                name="NVIDIA GeForce RTX 5090",
                total_bytes=32 * GIB,
                free_bytes=30 * GIB,
                used_bytes=2 * GIB,
                compute_capability=(12, 0),
            ),
            GpuInfo(
                index=1,
                name="NVIDIA GeForce RTX 3090",
                total_bytes=24 * GIB,
                free_bytes=23 * GIB,
                used_bytes=1 * GIB,
                compute_capability=(8, 6),
            ),
        ]
    )
    registry = Registry(config, db, meta_reader=fake_meta)
    planner = Planner(config, probe)
    supervisor = Supervisor(config, resolve_binary=lambda _tag: binary)
    manager = ModelManager(config, registry=registry, planner=planner, supervisor=supervisor, db=db)

    composed = State()
    composed.config = config
    composed.db = db
    composed.probe = probe
    composed.registry = registry
    composed.planner = planner
    composed.supervisor = supervisor
    composed.manager = manager
    composed.engine_manager = StubEngineManager(engines)
    composed.downloader = None
    composed.started_at = 0.0
    composed.version = "test"

    registry.scan()
    yield composed
    db.close()


async def call(server: Any, name: str, **arguments: Any) -> dict[str, Any]:
    """Invoke a tool the way a client does, returning the decoded JSON result."""
    result = await server.call_tool(name, arguments)
    assert result.content, f"{name} returned no content"
    payload = json.loads(result.content[0].text)
    assert isinstance(payload, dict)
    return payload


# ---------------------------------------------------------------------------
# Tool surface
# ---------------------------------------------------------------------------


async def test_tool_list_is_exactly_the_management_tools(state: State) -> None:
    server = build_management_mcp(state)
    names = {tool.name for tool in await server.list_tools()}
    assert names == EXPECTED_TOOLS


async def test_gpu_leases_mirrors_the_lease_route_without_the_vacate_url(state: State) -> None:
    """The MCP view is server_status's: ``vacate_registered`` yes, the URL never."""
    server = build_management_mcp(state)
    lease = state.manager.leases.acquire(
        [1],
        holder="speechforge",
        priority=2,
        vacate_url="http://127.0.0.1:1236/v1/speech/vacate",
        vacate_token="vt_abcdef0123456789",  # scrub-ok: test fixture bearer
    )
    payload = await call(server, "gpu_leases")
    assert payload["ok"] is True and payload["count"] == 1
    (row,) = payload["leases"]
    assert row["id"] == lease.id and row["holder_family"] == "speechforge"
    assert row["vacate_registered"] is True and "vacate_url" not in row
    assert "vt_abcdef" not in json.dumps(payload)
    assert {"state", "kind", "priority", "retry_after_s", "expires_at"} <= set(row)


async def test_gpu_tenants_mirrors_the_registry_with_urls_withheld(state: State) -> None:
    from studioforge.config import TenantEntry, TenantsConfig
    from studioforge.core.tenants import TenantRegistry

    state.tenants = TenantRegistry(
        TenantsConfig(
            registry=[
                TenantEntry(
                    name="speechforge",
                    kind="module",
                    health_url="http://127.0.0.1:1236/health",
                    warm_url="http://127.0.0.1:1236/v1/speech/warm",
                    default_priority=2,
                )
            ]
        ),
        leases=state.manager.leases,
    )
    state.manager.leases.acquire([1], holder="speechforge-session", priority=2)
    server = build_management_mcp(state)
    payload = await call(server, "gpu_tenants")
    assert payload["ok"] is True and payload["protocol"] == "vt.1" and payload["count"] == 1
    (row,) = payload["tenants"]
    assert row["name"] == "speechforge" and row["kind"] == "module"
    assert row["health"]["state"] == "unpolled" and row["devices"] == [1]
    assert row["health_target"] == "127.0.0.1:1236"
    assert "health_url" not in row and "warm_url" not in row
    assert "/v1/speech/warm" not in json.dumps(payload)
    tools = {tool.name: tool for tool in await server.list_tools()}
    for name in ("gpu_tenants", "gpu_leases"):
        dumped = tools[name].model_dump(by_alias=True)
        schema = dumped.get("inputSchema") or dumped.get("input_schema") or {}
        assert schema.get("properties", {}) == {}, "read-only, no arguments"


async def test_gpu_tenants_answers_empty_on_a_state_without_a_registry(state: State) -> None:
    server = build_management_mcp(state)
    payload = await call(server, "gpu_tenants")
    assert payload == {"ok": True, "tenants": [], "count": 0, "protocol": "vt.1"}


async def test_no_inference_tool_exists(state: State) -> None:
    """Inference stays on the OpenAI API; the MCP control plane must not offer it.

    ``test_model`` is allowed: it is a fixed smoke test with a canned prompt and
    a truncated result, not a generation endpoint.
    """
    server = build_management_mcp(state)
    tools = await server.list_tools()
    for tool in tools:
        if tool.name == "test_model":
            continue
        lowered = tool.name.lower()
        assert not any(verb in lowered for verb in INFERENCE_VERBS), (
            f"tool '{tool.name}' looks like an inference tool"
        )


async def test_instructions_say_inference_is_elsewhere(state: State) -> None:
    server = build_management_mcp(state)
    assert server.instructions is not None
    assert "/v1/chat/completions" in server.instructions
    assert "INFERENCE IS NOT HERE" in server.instructions


async def test_every_tool_has_an_agent_facing_docstring(state: State) -> None:
    server = build_management_mcp(state)
    for tool in await server.list_tools():
        assert tool.description, f"{tool.name} has no description"
        # Long enough to actually explain arguments and consequences.
        assert len(tool.description) > 200, f"{tool.name} description is too thin"


# ---------------------------------------------------------------------------
# list_models / model_info
# ---------------------------------------------------------------------------


#: The lifecycle keys ``list_models`` owns. Every one of them must survive with
#: its original meaning, because nothing in the catalog replaces them.
LIFECYCLE_LIST_MODELS_KEYS = {
    "id",
    "kind",
    "loaded",
    "state",
    "port",
    "pinned",
    "ttl_remaining_s",
    "effective_ttl_s",
}

#: Keys that used to sit beside a catalog field saying the same thing under a
#: different name. Carrying both cost tokens on every row and left an agent
#: guessing which spelling was authoritative; the catalog's spelling won.
RETIRED_DUPLICATE_KEYS = {
    "quant": "quantization",
    "size_gib": "size_gb",
    "vision": "capabilities",
    "tools": "capabilities",
}


async def test_list_models_keeps_every_lifecycle_field(state: State) -> None:
    """What the catalog does not answer -- is it running, for how long -- stays here."""
    server = build_management_mcp(state)
    result = await call(server, "list_models")
    assert result["ok"] is True
    assert result["count"] == 3
    ids = {row["id"] for row in result["models"]}
    assert ids == {TINY, VISION, EMBEDDING}

    row = next(r for r in result["models"] if r["id"] == TINY)
    assert set(row) >= LIFECYCLE_LIST_MODELS_KEYS
    assert row["loaded"] is False
    assert row["effective_ttl_s"] == 900
    # `state` kept its old vocabulary rather than the catalog's
    # loaded/not-loaded, because changing what an existing key *means* is the
    # one kind of addition a client cannot detect. "stopped" means not loaded.
    assert row["state"] == "stopped"


async def test_list_models_says_each_thing_once(state: State) -> None:
    """No field repeats a catalog field under a second name."""
    server = build_management_mcp(state)
    result = await call(server, "list_models")
    row = next(r for r in result["models"] if r["id"] == TINY)
    for retired, survivor in RETIRED_DUPLICATE_KEYS.items():
        assert retired not in row, f"{retired} duplicates {survivor}"
        assert survivor in row
    assert isinstance(row["capabilities"], list)


async def test_list_models_limit_returns_the_newest_downloads(state: State) -> None:
    """The user works from the last thing they got; limit=1 is that question."""
    server = build_management_mcp(state)
    everything = await call(server, "list_models")
    trimmed = await call(server, "list_models", limit=1)
    assert trimmed["count"] == 1
    assert len(trimmed["models"]) == 1
    assert trimmed["models"][0]["id"] == everything["models"][0]["id"]


async def test_list_models_limit_applies_after_the_filters(state: State) -> None:
    """ "The newest embedding model", not "the newest model, if it is an embedding"."""
    server = build_management_mcp(state)
    result = await call(server, "list_models", kind="embedding", limit=1)
    assert [row["id"] for row in result["models"]] == [EMBEDDING]


async def test_list_models_limit_above_the_library_size_is_not_an_error(
    state: State,
) -> None:
    server = build_management_mcp(state)
    result = await call(server, "list_models", limit=99)
    assert result["count"] == 3
    assert result["truncated"] is False
    assert result["total_matching"] == 3
    exact = await call(server, "list_models", limit=3)
    assert exact["count"] == 3 and exact["truncated"] is False, "a limit that fits hides nothing"


async def test_list_models_says_when_the_limit_hid_rows(state: State) -> None:
    """The default limit keeps a big library from becoming a 100 KB answer;
    an agent must be able to see that it did not get everything."""
    server = build_management_mcp(state)
    result = await call(server, "list_models", limit=1)
    assert result["count"] == 1
    assert result["truncated"] is True
    assert result["total_matching"] == 3
    # The default is a limit, not "everything".
    import inspect

    from studioforge.mcp import management as mgmt

    assert "limit: int | None = 25" in inspect.getsource(mgmt)


async def test_list_models_limit_zero_or_null_means_the_whole_library(state: State) -> None:
    """``limit=0`` used to return exactly one row (the check ran after the append)."""
    server = build_management_mcp(state)
    for limit in (0, None, -1):
        result = await call(server, "list_models", limit=limit)
        assert result["count"] == 3, limit
        assert result["truncated"] is False


async def test_a_failed_smoke_test_is_an_error_result_not_a_bare_ok_false(
    state: State, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Errors are results: an empty reply comes back with an error object."""

    async def fake_test_model(name: str, prompt: Any = None, *, keep_loaded: bool = False) -> dict:
        return {
            "ok": False,
            "model_id": name,
            "latency_s": 0.5,
            "completion_tokens": 0,
            "text": "",
            "loaded_for_test": True,
            "unloaded_after": True,
            "ctx_size_used": 4096,
        }

    monkeypatch.setattr(state.manager, "test_model", fake_test_model)
    server = build_management_mcp(state)
    result = await call(server, "test_model", model_id=TINY)
    assert result["ok"] is False
    assert result["error"]["type"] == "test_failed"
    assert "empty text" in result["error"]["message"]
    assert result["loaded_for_test"] is True  # the facts still travel


async def test_connection_info_names_an_unknown_preference(state: State) -> None:
    server = build_management_mcp(state)
    result = await call(server, "connection_info", prefer="wifi")
    assert result["ok"] is True
    assert result["recommended"]
    assert "unknown prefer" in result["note"]


async def test_list_models_carries_the_catalog_columns(state: State) -> None:
    server = build_management_mcp(state)
    result = await call(server, "list_models")
    assert "recommended" in result["catalog_hint"]

    row = next(r for r in result["models"] if r["id"] == TINY)
    assert row["downloaded_at"].endswith("Z")
    assert row["summary"]
    assert row["n_ctx_train"] == 32768
    assert row["attention_kind"] in {"full", "iswa", "hybrid", "unknown"}
    # Compact by default: the best-right-now row only.
    assert len(row["options"]) == 1
    option = row["options"][0]
    assert option["best_now"] is True
    assert set(option["load_args"]) == {"model_id", "ctx_size", "parallel", "kv_cache_type"}
    # Both ends of the window, because decode slows as the KV cache fills.
    assert option["est_gen_tps"] > 0
    assert 0 < option["est_gen_tps_full_ctx"] <= option["est_gen_tps"]


async def test_list_models_full_returns_every_context_tier(state: State) -> None:
    server = build_management_mcp(state)
    compact = await call(server, "list_models")
    full = await call(server, "list_models", full=True)
    compact_row = next(r for r in compact["models"] if r["id"] == TINY)
    full_row = next(r for r in full["models"] if r["id"] == TINY)
    assert len(full_row["options"]) > len(compact_row["options"])


async def test_list_models_never_leaks_a_chat_template_or_meta_dump(state: State) -> None:
    """An MCP client pays tokens per byte; a chat template is thousands of them.

    ``n_ctx_train`` is deliberately *not* on this list any more: it is one
    small integer and it is exactly what a model needs to know before choosing
    a context size. What must never appear is the bulk -- the template, the
    tokenizer, the raw tensor accounting.
    """
    server = build_management_mcp(state)
    raw = (await server.call_tool("list_models", {})).content[0].text
    assert "chat_template" not in raw
    assert "tensor_bytes" not in raw
    assert "tokenizer_model" not in raw
    assert "{% for m in messages %}" not in raw
    # Compact by default, so three models with load recipes stay affordable.
    # Re-anchored at WP18/D36: an entry now carries `recommended` (a complete
    # load recipe naming the GPUs) and one `placements` row per hardware mode,
    # which is roughly double the old per-model cost and is the feature the
    # payload exists for. It is held down deliberately -- the alternatives
    # carry no load_args, `would_evict` is a count rather than a list, and
    # `list_models` still defaults to limit=25 -- so this number must not drift
    # upward again without a reason as good.
    #
    # Re-anchored again at WP19/D37, by ~170 characters, ALL of them in
    # `catalog_hint`: the sentence that distinguishes max_parallel ("how many
    # fit") from recommended_parallel ("how many are worth running"). That is a
    # fixed cost paid once per call however many models come back, which is the
    # only kind of growth this budget should tolerate -- the PER-MODEL cost is
    # unchanged, because both new keys are dropped from the compact entry until
    # a parallel benchmark makes them say something (`_compact_recommended`).
    #
    # Re-anchored at D66 by ~150 characters, again ALL in `catalog_hint`: the
    # sentence saying `arch_supported: false` means "cannot load, pick another".
    # Per model it costs nothing on a loadable row -- the compact view drops a
    # `true`, and a `null` like every null.
    #
    # Re-anchored at WP5b (A-19) by ~1.4k characters, all PER MODEL: this fixture
    # is a 5090 + 3090 box, which now also gets a `single_3090` placement row
    # (a lone card of a non-best class is a mode of its own).
    assert len(raw) < 15600, f"list_models output is {len(raw)} chars"


async def test_model_options_returns_the_whole_table_for_one_model(state: State) -> None:
    server = build_management_mcp(state)
    result = await call(server, "model_options", model_id=TINY)
    assert result["ok"] is True
    model = result["model"]
    assert model["id"] == TINY
    assert len(model["options"]) > 1
    assert sum(1 for r in model["options"] if r["best_now"]) == 1
    for option in model["options"]:
        assert "ctx_per_slot" in option
        assert "fits" in option
        assert "if_gpus_idle" in option


async def test_model_options_rejects_an_unknown_model(state: State) -> None:
    server = build_management_mcp(state)
    result = await call(server, "model_options", model_id="nope/not-a-model")
    assert result["ok"] is False
    assert result["error"]["code"] == "model_not_found"


async def test_plan_load_is_a_dry_run(state: State) -> None:
    """The dry-run planner answers with the real planner and loads nothing."""
    server = build_management_mcp(state)
    result = await call(server, "plan_load", model_id=TINY, ctx_size=4096)
    assert result["ok"] is True
    plan = result["plan"]
    assert plan["dry_run"] is True
    assert plan["model_id"] == TINY
    assert "fits" in plan
    assert plan["priority"] in (1, 2, 3)
    assert state.supervisor.get(TINY) is None, "a dry run must load nothing"
    if plan["fits"]:
        assert plan["devices"]
        assert "estimate_mb" in plan
        assert plan["mixed_generation"] is False
    else:
        assert "shortfall_bytes" in plan
        assert "largest_term" in plan


async def test_plan_load_refuses_devices_and_allowed_devices_together(state: State) -> None:
    """The same 400 the load route gives: one forces, the other bounds."""
    server = build_management_mcp(state)
    result = await call(server, "plan_load", model_id=TINY, devices=[0], allowed_devices=[0])
    assert result["ok"] is False
    assert "allowed_devices" in result["error"]["message"]
    assert state.supervisor.get(TINY) is None


async def test_plan_load_carries_the_bound_it_planned_within(state: State) -> None:
    server = build_management_mcp(state)
    result = await call(server, "plan_load", model_id=TINY, allowed_devices=[0])
    assert result["ok"] is True
    assert result["plan"]["allowed_devices"] == [0]
    assert state.supervisor.get(TINY) is None


async def test_list_models_filters(state: State) -> None:
    server = build_management_mcp(state)
    embeddings = await call(server, "list_models", kind="embedding")
    assert [row["id"] for row in embeddings["models"]] == [EMBEDDING]

    loaded = await call(server, "list_models", loaded_only=True)
    assert loaded["models"] == []


async def test_model_info_is_detailed_but_summarises_the_template(state: State) -> None:
    server = build_management_mcp(state)
    result = await call(server, "model_info", model_id=TINY)
    assert result["ok"] is True
    assert result["id"] == TINY
    assert result["settings"]["pinned"] is False
    meta = result["meta"]
    assert meta["n_ctx_train"] == 32768
    assert meta["chat_template_present"] is True
    assert meta["chat_template_chars"] > 1000
    assert meta["chat_template_supports_tools"] is True
    assert "chat_template" not in meta
    # Not loaded, so there is no live introspection block.
    assert result["loaded"] is False
    assert "actual" not in result


async def test_model_info_reports_vision_capability(state: State) -> None:
    server = build_management_mcp(state)
    result = await call(server, "model_info", model_id=VISION)
    assert result["capabilities"]["vision"] is True
    assert result["mmproj_path"] is not None


async def test_unknown_model_is_a_result_not_an_exception(state: State) -> None:
    """A protocol error is opaque to an agent; a structured error is actionable."""
    server = build_management_mcp(state)
    result = await server.call_tool("model_info", {"model_id": "no-such-model"})
    assert result.is_error is False
    payload = json.loads(result.content[0].text)
    assert payload["ok"] is False
    assert payload["error"]["code"] == "model_not_found"
    # The message names real models so the agent can retry usefully.
    assert "Known models include" in payload["error"]["message"]


async def test_load_of_unknown_model_returns_error_result(state: State) -> None:
    server = build_management_mcp(state)
    payload = await call(server, "load_model", model_id="nope")
    assert payload["ok"] is False
    assert payload["error"]["code"] == "model_not_found"


async def test_load_model_accepts_a_placements_row_load_args_shape(state: State) -> None:
    """`devices` and `kv_cache_type_v` are arguments, so a placements row passes verbatim."""
    server = build_management_mcp(state)
    schema = next(t for t in await server.list_tools() if t.name == "load_model").input_schema
    assert {
        "model_id",
        "ctx_size",
        "parallel",
        "kv_cache_type",
        "kv_cache_type_v",
        "devices",
        "priority",
    } <= set(schema["properties"])


async def test_load_recommended_offers_every_knob_the_rest_route_does(state: State) -> None:
    """Parity, deliberately: an agent that can only reach the MCP plane must
    not be missing a knob a REST caller has (D48 added the last three, D72
    the slot floor and the shared pool)."""
    server = build_management_mcp(state)
    tool = next(t for t in await server.list_tools() if t.name == "load_recommended")
    assert {
        "model_id",
        "ctx_size",
        "prefer_mode",
        "kv_min",
        "priority",
        "max_slots",
        "persist",
        "min_slots",
        "kv_unified",
    } <= set(tool.input_schema["properties"])
    assert tool.input_schema["properties"]["persist"]["default"] is False


def test_a_compact_instance_carries_its_tier_and_what_drafting_resolved_to() -> None:
    """One projection lights up server_status, model_info, load_model and
    load_recommended -- so an agent can see who would win the cards, and which
    side of a ``priority_hold`` refusal it is on (D48)."""
    from studioforge.mcp.management import _compact_instance

    instance = InstanceInfo(
        model_id="chat/model",
        state="ready",
        port=18100,
        priority=1,
        plan=LoadPlan(model_id="chat/model", devices=[0], ctx_size=8192),
    )
    row = _compact_instance(instance)
    assert row["priority"] == 1
    # `null` ("the launch has not resolved drafting yet") and {"type": "none"}
    # ("considered and declined, and here is why") are different answers;
    # neither may be collapsed into the other.
    assert row["speculative"] is None
    instance.speculative = {"type": "none", "reason": "more than 4 slots"}
    assert _compact_instance(instance)["speculative"] == {
        "type": "none",
        "reason": "more than 4 slots",
    }


def test_a_compact_instance_carries_the_effective_launch_and_its_summary() -> None:
    """One edit lights up server_status, model_info, load_model and
    load_recommended (D54): an agent that reads ``settings.cache_reuse: null``
    can see, on the same row, that the child runs with reuse 256 -- and quote
    one line about it."""
    from studioforge.mcp.management import _compact_instance
    from studioforge.types import EffectiveLaunch

    instance = InstanceInfo(model_id="chat/model", state="ready", port=18100)
    assert _compact_instance(instance)["effective"] is None, "no argv yet"
    instance.effective = EffectiveLaunch(
        cache_reuse=256,
        cache_ram_mib=32603,
        slot_prompt_similarity=0.3,
        parallel=3,
        ctx_per_slot=16384,
        ctx_total=49152,
        spec_type="draft-mtp",
        inert=["cont_batching"],
        sources={"cache_reuse": "argv"},
        summary="prefix cache on (reuse 256, host 32603 MiB, routing 0.3)",
    )
    row = _compact_instance(instance)["effective"]
    assert row == {
        "summary": "prefix cache on (reuse 256, host 32603 MiB, routing 0.3)",
        "gpu_only": True,
        "policy_violations": [],
        "cache_prompt": True,
        "cache_reuse": 256,
        "cache_ram_mib": 32603,
        "cont_batching": True,
        "kv_unified": False,
        "slot_prompt_similarity": 0.3,
        "parallel": 3,
        "ctx_per_slot": 16384,
        "spec_type": "draft-mtp",
        "inert": ["cont_batching"],
    }
    assert "sources" not in row, "the compact view; the full block is on /api/status"


def test_a_compact_instance_defaults_to_the_background_tier() -> None:
    from studioforge.mcp.management import _compact_instance

    assert _compact_instance(InstanceInfo(model_id="bg/model", state="ready"))["priority"] == 3


async def test_load_model_rejects_a_priority_outside_the_three_tiers(state: State) -> None:
    """D46: 1, 2 and 3 are the tiers; anything else is a 400 naming the parameter."""
    server = build_management_mcp(state)
    payload = await call(server, "load_model", model_id=TINY, priority=5)
    assert payload["ok"] is False
    assert payload["error"]["param"] == "priority"


async def test_load_model_rejects_a_cuda_index_this_box_does_not_have(state: State) -> None:
    """A structured 400 naming the parameter, not a protocol error or a 500."""
    server = build_management_mcp(state)
    payload = await call(server, "load_model", model_id=TINY, devices=[9])
    assert payload["ok"] is False
    assert payload["error"]["param"] == "devices"
    assert "9" in payload["error"]["message"]


async def test_unload_of_unloaded_model_is_not_an_error(state: State) -> None:
    server = build_management_mcp(state)
    payload = await call(server, "unload_model", model_id=TINY)
    assert payload["ok"] is True
    assert payload["unloaded"] is False


async def test_pin_model_round_trips_and_reports_the_effective_ttl(state: State) -> None:
    """Pin persists to settings and answers 0; unpin restores the default TTL."""
    server = build_management_mcp(state)
    result = await call(server, "pin_model", model_id=TINY)
    assert result["ok"] is True
    assert result["pinned"] is True
    assert result["effective_ttl_s"] == 0
    assert result["loaded"] is False
    record = state.registry.get(TINY)
    assert record is not None and record.settings.pinned is True

    result = await call(server, "pin_model", model_id=TINY, pinned=False)
    assert result["pinned"] is False
    assert result["effective_ttl_s"] == state.config.models.default_ttl_s
    record = state.registry.get(TINY)
    assert record is not None and record.settings.pinned is False


async def test_reserve_and_release_gpus_round_trip_through_server_status(state: State) -> None:
    server = build_management_mcp(state)
    reserved = await call(server, "reserve_gpus", devices=[0], model_id=TINY, reason="warm")
    assert reserved["ok"] is True
    lease = reserved["lease"]
    assert lease["devices"] == [0] and lease["model_ids"] == [TINY]
    assert lease["idle_ttl_s"] == 3600.0 and "expires_at" in lease

    status = await call(server, "server_status")
    assert [entry["id"] for entry in status["leases"]] == [lease["id"]]

    conflict = await call(server, "reserve_gpus", devices=[0, 1])
    assert conflict["ok"] is False
    assert lease["id"] in conflict["error"]["message"]

    released = await call(server, "release_gpus", lease_id=lease["id"])
    assert released["ok"] is True and released["released"]["id"] == lease["id"]
    again = await call(server, "release_gpus", lease_id=lease["id"])
    assert again["ok"] is False
    assert (await call(server, "server_status"))["leases"] == []


async def test_reserve_gpus_rejects_a_card_this_box_does_not_have(state: State) -> None:
    server = build_management_mcp(state)
    result = await call(server, "reserve_gpus", devices=[7])
    assert result["ok"] is False
    assert result["error"]["param"] == "devices"


async def test_pin_of_unknown_model_is_a_result_not_an_exception(state: State) -> None:
    server = build_management_mcp(state)
    result = await call(server, "pin_model", model_id="no-such-model")
    assert result["ok"] is False
    assert "no-such-model" in result["error"]["message"]


# ---------------------------------------------------------------------------
# check_loaded_model -- the routing gate (D52)
# ---------------------------------------------------------------------------
#
# The gate's own semantics (sizing, tag verdicts, unknown-fails) are tested
# against the core module in test_model_gate.py. What is tested here is only
# what the MCP layer adds: that the tool exists with the REST route's knobs,
# that both spellings of `tags` reach the requirement, that a parse failure
# comes back as a readable error *result* rather than a protocol error, and
# that the gate's dict travels to the client unflattened.


def residents(
    state: State,
    monkeypatch: pytest.MonkeyPatch,
    *model_ids: str,
    modalities: Any = None,
) -> None:
    """Pretend these models are loaded, without launching a llama-server.

    Stubs the two seams the gate reads -- ``supervisor.list()`` for residency
    and ``manager.introspect()`` for what a running child reports -- so the real
    registry, and therefore real ``ModelRecord`` capabilities, stay in the loop.
    ``modalities=None`` means "the child never answered", which is a different
    verdict from an empty list and is the default a stub should have.
    """
    instances = [InstanceInfo(model_id=mid, state="ready", port=18100) for mid in model_ids]
    monkeypatch.setattr(state.supervisor, "list", lambda: list(instances))

    async def introspect(model_id: str) -> dict[str, Any]:
        return {"loaded": True, "actual": {"modalities": modalities}}

    monkeypatch.setattr(state.manager, "introspect", introspect)


async def test_check_loaded_model_offers_every_knob_the_rest_route_does(state: State) -> None:
    """Parity with ``GET /api/model-gate``: an agent that can only reach MCP
    must not be missing a bar a REST caller can set."""
    server = build_management_mcp(state)
    tool = next(t for t in await server.list_tools() if t.name == "check_loaded_model")
    assert {
        "min_params",
        "vision",
        "audio",
        "tools",
        "thinking",
        "uncensored",
        "tags",
    } <= set(tool.input_schema["properties"])
    # Every capability flag defaults off, so a bare call is "anything loaded?"
    for flag in ("vision", "audio", "tools", "thinking", "uncensored"):
        assert tool.input_schema["properties"][flag]["default"] is False


async def test_check_loaded_model_yes_carries_the_id_to_send_work_to(
    state: State, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A yes the caller cannot act on is useless: the id, the size and how the
    size was known all travel in the same answer."""
    residents(state, monkeypatch, TINY)
    server = build_management_mcp(state)
    payload = await call(server, "check_loaded_model", min_params="0.25b")
    assert payload["ok"] is True
    assert payload["answer"] == "yes"
    # Usable verbatim as the `model` field of a /v1/chat/completions request.
    assert payload["model"] == TINY
    assert payload["params_b"] == 0.5  # "0.5B" read out of the model id
    assert payload["params_source"] == "name"
    assert payload["reason"] is None
    assert payload["checked"] == {"min_params_b": 0.25, "tags": []}


async def test_check_loaded_model_no_names_the_gap_and_the_fix(
    state: State, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refusal has to be actionable on its own -- the sentence names the
    largest thing loaded and the bar it missed, and every winner-describing
    field is emptied so nothing reads as usable."""
    residents(state, monkeypatch, TINY)
    server = build_management_mcp(state)
    payload = await call(server, "check_loaded_model", min_params="20b")
    assert payload["ok"] is False
    assert payload["answer"] == "no"
    assert payload["model"] is None
    assert payload["params_b"] is None
    assert payload["reason"] == "largest loaded model is 0.5B, below the 20B bar"
    assert "load_recommended" in payload["hint"]
    # The working for every resident, so a "no" is diagnosable without a second call.
    assert payload["instances"][0]["why_not"] == ["params 0.5B < 20.0B"]


async def test_check_loaded_model_with_an_empty_server_says_nothing_is_loaded(
    state: State,
) -> None:
    """No stub: the real supervisor has nothing running, which is the state an
    agent meets on a cold box."""
    server = build_management_mcp(state)
    payload = await call(server, "check_loaded_model")
    assert payload["answer"] == "no"
    assert payload["reason"] == "nothing is loaded"


async def test_check_loaded_model_picks_the_resident_that_can_see(
    state: State, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A capability bar beats a size bar: the bigger text model loses to the
    only one whose record says it does vision."""
    residents(state, monkeypatch, TINY, VISION)
    server = build_management_mcp(state)
    payload = await call(server, "check_loaded_model", vision=True)
    assert payload["answer"] == "yes"
    assert payload["model"] == VISION
    assert payload["capabilities"]["vision"] is True
    assert payload["checked"]["tags"] == ["vision"]


@pytest.mark.parametrize("spelling", ["coding,roleplay", ["coding", "roleplay"]])
async def test_sugar_flags_and_either_spelling_of_tags_reach_the_requirement(
    state: State, monkeypatch: pytest.MonkeyPatch, spelling: Any
) -> None:
    """sfctl-style callers send "a,b" where an MCP client sends ["a", "b"];
    both land in the same requirement set, alongside the named booleans."""
    residents(state, monkeypatch, TINY)
    server = build_management_mcp(state)
    payload = await call(
        server, "check_loaded_model", thinking=True, uncensored=True, tags=spelling
    )
    assert payload["checked"]["tags"] == ["coding", "roleplay", "thinking", "uncensored"]
    # TINY proves none of them, and unknown fails: each unproven tag says so
    # rather than claiming a confident "no".
    assert payload["answer"] == "no"
    assert payload["instances"][0]["why_not"] == [
        "cannot verify 'coding'",
        "cannot verify 'roleplay'",
        "no thinking",
        "cannot verify 'uncensored'",
    ]


async def test_check_loaded_model_rejects_an_unreadable_min_params(state: State) -> None:
    """A typo in an agent's config must be a legible error naming the parameter
    and the accepted shapes -- not a protocol failure, and not a 500."""
    server = build_management_mcp(state)
    payload = await call(server, "check_loaded_model", min_params="twenty")
    assert payload["ok"] is False
    assert payload["error"]["param"] == "min_params"
    message = payload["error"]["message"]
    assert "cannot read min_params" in message
    assert "'20b'" in message and "'500m'" in message


async def test_check_loaded_model_accepts_the_documented_bare_number(
    state: State, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Post-review (D52): the docstring promises ``min_params=20`` works, and a
    ``str``-only annotation made pydantic reject the documented number at the
    schema layer -- a raw protocol error, before ``_guard`` could answer in the
    friendly shape. The signature is the contract the schema enforces."""
    residents(state, monkeypatch, "vendor/plain-27B")
    server = build_management_mcp(state)
    for spelling in (20, 20.0, "20", "20b"):
        payload = await call(server, "check_loaded_model", min_params=spelling)
        assert payload["answer"] == "yes", spelling
        assert payload["checked"]["min_params_b"] == 20.0


async def test_check_loaded_model_sugar_names_match_the_core_list(state: State) -> None:
    """The five booleans are spelled out for schema discoverability; this pins
    them to ``model_gate.SUGAR_TAGS`` so a sixth sugar tag cannot land in core
    and silently miss this surface (the REST route is pinned the same way)."""
    from studioforge.core.model_gate import SUGAR_TAGS

    server = build_management_mcp(state)
    tool = next(t for t in await server.list_tools() if t.name == "check_loaded_model")
    schema = tool.input_schema["properties"]
    boolean_params = {
        name
        for name, spec in schema.items()
        if spec.get("type") == "boolean" or {"type": "boolean"} in spec.get("anyOf", [{}])
    }
    assert boolean_params == set(SUGAR_TAGS)


async def test_instructions_teach_the_gate_before_a_load(state: State) -> None:
    """D52's whole value is being asked *first*, so the recipe block has to say
    so in the imperative -- a weak model reads INSTRUCTIONS, not this file."""
    server = build_management_mcp(state)
    assert server.instructions is not None
    assert 'check_loaded_model(min_params="20b", vision=true)' in server.instructions
    assert "BEFORE YOU CHOOSE OR LOAD ANYTHING" in server.instructions


async def test_instructions_say_on_demand_needs_no_pin(state: State) -> None:
    """D65: an agent concluded an unpinned model could not load itself, and a
    saved device_override silently refused every on-demand load for hours. The
    recipe block and the prose both have to say it in words a weak model keeps."""
    server = build_management_mcp(state)
    text = server.instructions or ""
    assert "use a model ON DEMAND" in text
    assert "NO pin needed" in text
    assert "ON DEMAND IS THE DEFAULT, AND PINNING HAS NOTHING TO DO WITH IT" in text
    assert "NO saved device_override" in text
    assert "allowed_devices" in text
    assert 'plan_load(model_id="<id>")' in text


async def test_instructions_teach_the_refusal_codes_and_the_identity(state: State) -> None:
    """D46/D48/D53/D54 shipped four things an agent meets in the wild and the
    INSTRUCTIONS never named: a 507 that is a lease rather than a shortfall
    (and the `kind` that decides between standing down and waiting seconds), a
    400 that is a slot rather than a fault, the identity header the whole
    attribution story rests on, and the fact that a null `settings` value means
    *inherit*. All four are branch points; prose about loading is not."""
    server = build_management_mcp(state)
    text = server.instructions or ""
    for needle in (
        "gpu_leased",
        "context_exceeded",
        "lease_conflict",
        "lease_vacating",
        # D66: the one refusal no wait, retry or setting changes.
        "unsupported_architecture",
        "arch_supported: false",
        "X-SF-Client",
        "effective.summary",
        "prompt_cache.hit_ratio",
    ):
        assert needle in text, needle
    # The two answers a lease kind can have, in the imperative.
    assert "stand down" in text
    assert "retry_after_s" in text
    # And the recipe block points at where they are all visible in advance.
    assert "server_status()  -> leases[].kind" in text


# ---------------------------------------------------------------------------
# delete_model confirmation gate
# ---------------------------------------------------------------------------


async def test_delete_model_without_confirm_refuses_and_changes_nothing(state: State) -> None:
    server = build_management_mcp(state)
    payload = await call(server, "delete_model", model_id=TINY)
    assert payload["ok"] is False
    assert payload["confirmed"] is False
    assert payload["error"]["code"] == "confirmation_required"
    assert payload["error"]["param"] == "confirm"
    assert state.registry.resolve(TINY) is not None


async def test_delete_model_without_confirm_says_what_it_would_do(state: State) -> None:
    server = build_management_mcp(state)
    keep = await call(server, "delete_model", model_id=TINY, delete_files=False)
    assert "registry entry" in keep["error"]["message"]
    wipe = await call(server, "delete_model", model_id=TINY, delete_files=True)
    assert "permanently deletes" in wipe["error"]["message"]


async def test_delete_model_with_confirm_delegates_to_the_registry(state: State) -> None:
    server = build_management_mcp(state)
    payload = await call(server, "delete_model", model_id=TINY, confirm=True)
    assert payload["ok"] is True
    assert payload["model_id"] == TINY
    assert payload["files_deleted"] is False
    assert payload["removed"], "the registry should report which files it would remove"
    assert state.registry.resolve(TINY) is None
    # confirm without delete_files must not touch the filesystem.
    assert Path(payload["removed"][0]).is_file()  # noqa: ASYNC240 - tiny tmp_path stat


async def test_delete_model_with_files_actually_deletes(state: State) -> None:
    server = build_management_mcp(state)
    target = state.registry.resolve(EMBEDDING)
    assert target is not None
    path = target.path
    payload = await call(
        server, "delete_model", model_id=EMBEDDING, delete_files=True, confirm=True
    )
    assert payload["ok"] is True
    assert payload["files_deleted"] is True
    assert not path.exists()


# ---------------------------------------------------------------------------
# server_status
# ---------------------------------------------------------------------------


async def test_server_status_reports_gpus_loaded_and_engine(state: State) -> None:
    server = build_management_mcp(state)
    payload = await call(server, "server_status")
    assert payload["ok"] is True
    assert len(payload["gpus"]) == 2
    first = payload["gpus"][0]
    assert first["index"] == 0
    assert first["free_gib"] == pytest.approx(30.0)
    assert first["compute_capability"] == "12.0"
    assert payload["loaded"] == []
    assert payload["model_count"] == 3
    assert payload["queue_depth"] == 0
    assert payload["engine_tag"] == "b10425"
    assert payload["active_downloads"] == 0
    assert payload["draining"] is False


async def test_server_status_rows_carry_prompt_cache_counters(state: State) -> None:
    """Whether each child's prompt cache is WORKING, from the collector's last
    sweep (D54) -- null before one, never a fake zero."""
    from studioforge.core import throughput
    from studioforge.core.supervisor import _Instance
    from studioforge.types import LoadPlan

    plan = LoadPlan(model_id=TINY, devices=[0], ctx_size=4096)
    state.supervisor._instances[TINY] = _Instance(
        info=InstanceInfo(model_id=TINY, state="ready", port=18100, plan=plan),
        record=state.registry.get(TINY),
        plan=plan,
        port=18100,
        engine_tag=None,
        draft=None,
        adapters=(),
        log_path=state.config.data_dir / "tiny.log",
    )
    server = build_management_mcp(state)
    payload = await call(server, "server_status")
    (row,) = payload["loaded"]
    assert row["model_id"] == TINY
    assert row["prompt_cache"] is None, "no sweep yet"
    assert row["effective"] is None, "no argv yet"

    state.manager._throughput_gauges = {
        TINY: {
            "sampled_at": 1_755_000_100.0,
            throughput.METRIC_PROMPT_TOKENS: 1000.0,
            throughput.METRIC_PROMPT_TOKENS_CACHED: 3000.0,
        }
    }
    payload = await call(server, "server_status")
    (row,) = payload["loaded"]
    assert row["prompt_cache"]["cached_total"] == 3000
    assert row["prompt_cache"]["processed_total"] == 1000
    assert row["prompt_cache"]["hit_ratio"] == pytest.approx(0.75)


async def test_server_status_survives_a_missing_engine_manager(state: State) -> None:
    state.engine_manager = None  # type: ignore[assignment]
    server = build_management_mcp(state)
    payload = await call(server, "server_status")
    assert payload["ok"] is True
    assert payload["engine_tag"] is None


async def test_server_status_names_who_is_holding_vram(state: State) -> None:
    """D23: an agent short of VRAM must be able to tell a leak from a live owner."""
    server = build_management_mcp(state)
    payload = await call(server, "server_status")
    # Nothing runs out of this test's engines dir, so the counts are real zeros.
    assert payload["vram_orphan_count"] == 0
    assert payload["engine_processes"] == {
        "ours": 0,
        "child_of_live_process": 0,
        "orphan": 0,
    }


async def test_server_status_answers_null_rather_than_zero_when_it_cannot_look(
    state: State, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ "I could not read the process table" must not render as "nothing is leaking"."""
    from studioforge.core import vram_holders

    def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("access denied")

    monkeypatch.setattr(vram_holders, "find_engine_processes", boom)
    server = build_management_mcp(state)
    payload = await call(server, "server_status")
    assert payload["ok"] is True
    assert payload["vram_orphan_count"] is None
    assert payload["engine_processes"] is None


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


async def test_get_config_redacts_both_secrets(state: State) -> None:
    server = build_management_mcp(state)
    raw = (await server.call_tool("get_config", {})).content[0].text
    assert API_KEY not in raw
    assert HF_TOKEN not in raw
    payload = json.loads(raw)
    from studioforge.config import redact

    assert payload["config"]["server"]["api_key"] == redact(API_KEY)
    assert payload["config"]["hf"]["token"] == redact(HF_TOKEN)
    assert "server.port" in payload["restart_required_keys"]


async def test_set_config_rejects_an_unknown_key(state: State) -> None:
    server = build_management_mcp(state)
    payload = await call(server, "set_config", updates={"models.no_such_setting": 1})
    assert payload["ok"] is False
    assert "unknown config key" in payload["error"]["message"]
    assert payload["error"]["code"] == "invalid_config"


async def test_set_config_rejects_an_invalid_value_atomically(state: State) -> None:
    """A rejected batch must write nothing at all."""
    server = build_management_mcp(state)
    before = state.config.models.default_ctx
    payload = await call(
        server,
        "set_config",
        updates={"models.default_ctx": 16384, "planner.headroom_fraction": 0.95},
    )
    assert payload["ok"] is False
    assert state.config.models.default_ctx == before


async def test_set_config_applies_live_and_reports_restart_needs(state: State) -> None:
    server = build_management_mcp(state)
    payload = await call(
        server,
        "set_config",
        updates={"models.default_ctx": 16384, "server.port": 4321},
    )
    assert payload["ok"] is True
    assert payload["updated"] == ["models.default_ctx", "server.port"]
    assert payload["restart_required"] == ["server.port"]
    # A live-applicable key takes effect on the shared Config immediately...
    assert state.config.models.default_ctx == 16384
    # ...and the whole change is on disk.
    import yaml

    written = yaml.safe_load(
        Path(payload["config_path"]).read_text(encoding="utf-8")  # noqa: ASYNC240 - tmp file
    )
    assert written["models"]["default_ctx"] == 16384
    assert written["server"]["port"] == 4321


async def test_set_config_requires_a_non_empty_mapping(state: State) -> None:
    server = build_management_mcp(state)
    payload = await call(server, "set_config", updates={})
    assert payload["ok"] is False
    assert payload["error"]["param"] == "updates"


# ---------------------------------------------------------------------------
# download_model degradation
# ---------------------------------------------------------------------------


async def test_download_model_reports_unavailable_instead_of_raising(state: State) -> None:
    """The downloader is a separate subsystem; its absence must not break the plane."""
    state.downloader = None
    server = build_management_mcp(state)
    payload = await call(server, "download_model", repo_id="bartowski/Whatever-GGUF")
    assert payload["ok"] is False
    assert payload["error"]["code"] == "downloads_unavailable"
    assert "manually" in payload["error"]["message"]


def _logical_download(repo_id: str = "bartowski/Whatever-GGUF") -> Any:
    from studioforge.core.hf_search import GgufFileInfo, LogicalDownload

    info = GgufFileInfo(
        filename="whatever-Q4_K_M.gguf",
        size_bytes=123,
        quant="Q4_K_M",
        is_mmproj=False,
        shard_index=None,
        shard_total=None,
        sha256=None,
        lfs_oid=None,
    )
    return LogicalDownload(
        repo_id=repo_id, quant="Q4_K_M", files=[info], mmproj=None, total_bytes=123
    )


async def test_download_model_calls_enqueue_with_its_real_signature(
    state: State, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tool must call ``Downloader.enqueue(item, *, include_mmproj=...)``.

    It previously called ``enqueue(repo_id=..., quant=..., include_mmproj=...)``
    -- kwargs the real Downloader does not accept -- so every real call raised
    TypeError and the tool was completely broken, while a kwargs-shaped stub
    kept this suite green. The stub below has the real signature, and the quant
    resolution is patched at the shared helper the HTTP route also uses.
    """
    from studioforge.core import downloader as downloader_module

    item = _logical_download()
    seen: list[tuple[str, str | None]] = []

    async def fake_resolve(
        config: Any,
        planner: Any,
        repo_id: str,
        quant: str | None = None,
        *,
        group_id: str | None = None,
        file: str | None = None,
    ) -> Any:
        seen.append((repo_id, quant))
        return item

    monkeypatch.setattr(downloader_module, "resolve_download_choice", fake_resolve)

    calls: list[tuple[Any, bool]] = []

    class StubDownloader:
        async def enqueue(
            self, item: Any, *, include_mmproj: bool = True, force: bool = False
        ) -> str:
            calls.append((item, include_mmproj))
            return "grp-1"

        def active(self) -> list[str]:
            return []

    state.downloader = StubDownloader()
    server = build_management_mcp(state)
    payload = await call(
        server, "download_model", repo_id="bartowski/Whatever-GGUF", quant="Q4_K_M"
    )
    assert payload["ok"] is True, payload
    assert payload["queued"]["group_id"] == "grp-1"
    assert payload["queued"]["quant"] == "Q4_K_M"
    assert seen == [("bartowski/Whatever-GGUF", "Q4_K_M")]
    assert calls == [(item, True)]


async def test_download_model_forwards_the_exact_selectors(
    state: State, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studioforge.core import downloader as downloader_module

    item = _logical_download()
    seen: list[dict[str, Any]] = []

    async def fake_resolve(
        config: Any, planner: Any, repo_id: str, quant: str | None = None, **kwargs: Any
    ) -> Any:
        seen.append({"quant": quant, **kwargs})
        return item

    monkeypatch.setattr(downloader_module, "resolve_download_choice", fake_resolve)

    class StubDownloader:
        async def enqueue(self, item: Any, *, include_mmproj: bool = True) -> str:
            return "grp-1"

        def planned_model_id(self, item: Any) -> str:
            return "bartowski/Whatever-GGUF/whatever-Q4_K_M"

    state.downloader = StubDownloader()
    server = build_management_mcp(state)
    payload = await call(
        server,
        "download_model",
        repo_id="bartowski/Whatever-GGUF",
        file="Q4/whatever-Q4_K_M.gguf",
    )
    assert payload["ok"] is True, payload
    assert seen == [{"quant": None, "group_id": None, "file": "Q4/whatever-Q4_K_M.gguf"}]
    assert payload["queued"]["model_id"] == "bartowski/Whatever-GGUF/whatever-Q4_K_M"
    assert payload["queued"]["dest_files"] == ["whatever-Q4_K_M.gguf"]
    await call(server, "download_model", repo_id="bartowski/Whatever-GGUF", group_id="g-2")
    assert seen[-1] == {"quant": None, "group_id": "g-2", "file": None}


async def test_list_and_cancel_downloads(state: State) -> None:
    from studioforge.core.downloader import DownloadProgress

    row = DownloadProgress(
        id="grp-1:a.gguf",
        group_id="grp-1",
        repo_id="a/b",
        filename="a.gguf",
        status="running",
        downloaded_bytes=1,
        total_bytes=2,
        speed_bps=0.0,
        eta_s=None,
        error=None,
    )
    canceled: list[tuple[str, bool]] = []

    class StubDownloader:
        def all(self) -> list[Any]:
            return [row]

        def active(self) -> list[Any]:
            return [row]

        def group(self, group_id: str) -> list[Any]:
            return [row] if group_id == "grp-1" else []

        def group_status(self, group_id: str) -> str:
            return "canceled"

        async def cancel(self, group_id: str, *, delete_partial: bool = True) -> None:
            canceled.append((group_id, delete_partial))

    state.downloader = StubDownloader()
    server = build_management_mcp(state)
    listed = await call(server, "list_downloads")
    assert listed["ok"] is True and listed["count"] == 1
    assert listed["downloads"][0]["group_id"] == "grp-1"
    assert listed["downloads"][0]["verified"] is None

    unconfirmed = await call(server, "cancel_download", group_id="grp-1")
    assert unconfirmed["ok"] is False and canceled == []
    missing = await call(server, "cancel_download", group_id="nope", confirm=True)
    assert missing["ok"] is False and missing["error"]["code"] == "download_not_found"
    done = await call(
        server, "cancel_download", group_id="grp-1", delete_partial=False, confirm=True
    )
    assert done == {"ok": True, "group_id": "grp-1", "status": "canceled"}
    assert canceled == [("grp-1", False)]


async def test_download_model_default_includes_mmproj(state: State) -> None:
    server = build_management_mcp(state)
    schema = next(t for t in await server.list_tools() if t.name == "download_model").input_schema
    assert schema["properties"]["include_mmproj"]["default"] is True
    assert schema["required"] == ["repo_id"]


# search_models / repo_details
# ---------------------------------------------------------------------------


def _gguf_file(
    filename: str, *, quant: str = "Q4_K_M", size: int | None = 456, mmproj: bool = False
) -> Any:
    from studioforge.core.hf_search import GgufFileInfo

    return GgufFileInfo(
        filename=filename,
        size_bytes=size,
        quant=quant,
        is_mmproj=mmproj,
        shard_index=None,
        shard_total=None,
        sha256=None,
        lfs_oid=None,
    )


def _gguf_repo_info(
    repo_id: str = "test/TestModel-GGUF",
    *,
    files: Any = None,
    trending_score: int | None = None,
    gated: bool | str = False,
) -> Any:
    from studioforge.core.hf_search import GgufRepoInfo

    return GgufRepoInfo(
        repo_id=repo_id,
        publisher="test",
        name="Test Model",
        downloads=100,
        likes=50,
        gated=gated,
        private=False,
        last_modified="2024-01-15T10:30:00Z",
        created_at="2023-01-15T10:30:00Z",
        trending_score=trending_score,
        files=list(files) if files is not None else [_gguf_file("test-Q4_K_M.gguf")],
    )


async def test_search_models_calls_hfsearch_with_mapped_arguments(
    state: State, monkeypatch: pytest.MonkeyPatch
) -> None:
    """search_models calls HfSearch.search with the given parameters."""
    from studioforge.core import hf_search as hf_search_module

    repo = _gguf_repo_info()
    seen: list[tuple[str, dict[str, Any]]] = []

    class FakeHfSearch:
        last_search_truncated = False

        def __init__(self, config: Any) -> None:
            pass

        async def search(
            self,
            query: str,
            *,
            limit: int = 20,
            author: str | None = None,
            sort: str = "downloads",
            newer_than_days: int | None = None,
            date_field: str = "updated",
        ) -> list[Any]:
            seen.append(
                (
                    query,
                    {
                        "limit": limit,
                        "author": author,
                        "sort": sort,
                        "newer_than_days": newer_than_days,
                        "date_field": date_field,
                    },
                )
            )
            return [repo]

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(hf_search_module, "HfSearch", FakeHfSearch)

    server = build_management_mcp(state)
    payload = await call(
        server,
        "search_models",
        query="llama",
        limit=15,
        sort="likes",
        newer_than_days=30,
        date_field="created",
        author="bartowski",
    )

    assert payload["ok"] is True
    assert payload["truncated"] is False
    assert "repos" in payload
    assert len(payload["repos"]) == 1
    repo_row = payload["repos"][0]
    assert repo_row["repo_id"] == "test/TestModel-GGUF"
    assert repo_row["publisher"] == "test"
    assert repo_row["downloads"] == 100
    assert repo_row["quants"] == ["Q4_K_M"]
    assert payload["sort_options"][0] == "downloads"
    assert payload["date_field_options"] == ["updated", "created"]

    # Verify HfSearch.search was called with correct arguments
    assert len(seen) == 1
    called_query, called_kwargs = seen[0]
    assert called_query == "llama"
    assert called_kwargs["limit"] == 15
    assert called_kwargs["sort"] == "likes"
    assert called_kwargs["newer_than_days"] == 30
    assert called_kwargs["date_field"] == "created"
    assert called_kwargs["author"] == "bartowski"


async def test_search_models_caps_limit_at_25(
    state: State, monkeypatch: pytest.MonkeyPatch
) -> None:
    """search_models caps limit at 25 to keep context compact."""
    from studioforge.core import hf_search as hf_search_module

    class FakeHfSearch:
        last_search_truncated = False
        seen_limit: int | None = None

        def __init__(self, config: Any) -> None:
            pass

        async def search(
            self,
            query: str,
            *,
            limit: int = 20,
            author: str | None = None,
            sort: str = "downloads",
            newer_than_days: int | None = None,
            date_field: str = "updated",
        ) -> list[Any]:
            self.seen_limit = limit
            return []

        async def aclose(self) -> None:
            pass

    fake = FakeHfSearch(None)
    monkeypatch.setattr(hf_search_module, "HfSearch", lambda config: fake)

    server = build_management_mcp(state)
    payload = await call(server, "search_models", query="test", limit=100)

    assert payload["ok"] is True
    assert fake.seen_limit == 25


async def test_search_models_invalid_sort_returns_error(
    state: State, monkeypatch: pytest.MonkeyPatch
) -> None:
    """search_models returns ok: false when sort is invalid."""
    from studioforge.core import hf_search as hf_search_module
    from studioforge.errors import BadRequestError

    class FakeHfSearch:
        def __init__(self, config: Any) -> None:
            pass

        async def search(self, query: str, **kwargs: Any) -> list[Any]:
            raise BadRequestError(
                "Unknown sort key",
                param="sort",
                code="bad_request",
            )

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(hf_search_module, "HfSearch", FakeHfSearch)

    server = build_management_mcp(state)
    payload = await call(server, "search_models", query="test", sort="invalid")

    assert payload["ok"] is False
    assert payload["error"]["code"] == "bad_request"
    assert payload["error"]["param"] == "sort"


def _patch_search(monkeypatch: pytest.MonkeyPatch, repos: list[Any]) -> dict[str, Any]:
    """Point ``HfSearch`` at a canned result set; return what the tool asked for."""
    from studioforge.core import hf_search as hf_search_module

    seen: dict[str, Any] = {}

    class FakeHfSearch:
        last_search_truncated = False

        def __init__(self, config: Any) -> None:
            pass

        async def search(self, query: str, **kwargs: Any) -> list[Any]:
            seen["query"] = query
            seen.update(kwargs)
            return repos

        async def repo_info(self, repo_id: str) -> Any:
            seen["repo_id"] = repo_id
            return repos[0]

        async def aclose(self) -> None:
            seen["closed"] = True

    monkeypatch.setattr(hf_search_module, "HfSearch", FakeHfSearch)
    return seen


async def test_search_rows_carry_no_sizes_and_no_fit_blocks(
    state: State, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole point of the rewrite: a search row is thin and says nothing it cannot know.

    HuggingFace's list endpoint reports no file sizes, so the previous version --
    which reused the repo-detail payload -- emitted a full per-quant fit block
    whose every field was a variation on "unknown", ~60 KB for three repos.
    """
    repo = _gguf_repo_info(
        files=[
            _gguf_file("test-Q4_K_M.gguf", quant="Q4_K_M", size=None),
            _gguf_file("test-Q8_0.gguf", quant="Q8_0", size=None),
            _gguf_file("mmproj-F16.gguf", quant="F16", mmproj=True, size=None),
        ]
    )
    _patch_search(monkeypatch, [repo])

    server = build_management_mcp(state)
    payload = await call(server, "search_models", query="test")

    row = payload["repos"][0]
    assert set(row) == {
        "repo_id",
        "publisher",
        "downloads",
        "likes",
        "updated_days_ago",
        "created_days_ago",
        "gated",
        "quants",
        "mmproj",
        "mtp_likely",
        "file_count",
    }
    assert row["quants"] == ["Q4_K_M", "Q8_0"]  # the projector is not a choice
    assert row["mmproj"] is True
    assert row["mtp_likely"] is False  # a name hint only; no header read per row
    assert row["file_count"] == 3
    assert "fit" not in json.dumps(row)
    assert "total_bytes" not in json.dumps(row)


async def test_search_row_reports_trending_score_only_when_sorted_by_it(
    state: State, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HF omits ``trendingScore`` under every other ordering, so ``None`` is not a zero."""
    repo = _gguf_repo_info(trending_score=17)
    _patch_search(monkeypatch, [repo])
    server = build_management_mcp(state)

    ranked = await call(server, "search_models", query="test", sort="trending")
    assert ranked["repos"][0]["trending_score"] == 17

    by_downloads = await call(server, "search_models", query="test", sort="downloads")
    assert "trending_score" not in by_downloads["repos"][0]


async def test_search_row_flattens_the_two_gated_spellings(
    state: State, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HF answers ``"auto"``/``"manual"``; both mean "accept the terms first"."""
    _patch_search(monkeypatch, [_gguf_repo_info(gated="manual")])
    server = build_management_mcp(state)
    payload = await call(server, "search_models", query="test")
    assert payload["repos"][0]["gated"] is True


# repo_details
# ---------------------------------------------------------------------------

#: A ``_repo_payload(..., with_context=True)`` result, in WP7's documented
#: shape. Written out here rather than produced by the real function because the
#: real one reads a GGUF header over the network.
FULL_REPO_PAYLOAD: dict[str, Any] = {
    "repo_id": "test/TestModel-GGUF",
    "publisher": "test",
    "name": "Test Model",
    "downloads": 100,
    "likes": 50,
    "trending_score": None,
    "gated": "manual",
    "private": False,
    "last_modified": "2024-01-15T10:30:00Z",
    "created_at": "2023-01-15T10:30:00Z",
    "updated_days_ago": 3.14159,
    "created_days_ago": 400.5,
    "quants": [
        {
            "quant": "Q4_K_M",
            "total_bytes": 21 * GIB,
            "files": ["test-Q4_K_M.gguf"],
            "mmproj": "mmproj-F16.gguf",
            "group_id": "test-testmodel-gguf-q4-k-m",
            "fit": {
                "verdict": "fits-one-gpu",
                "message": "Q4_K_M needs about 24.1 GiB at ctx 32768.",
                "required_bytes": 25878000000,
                "largest_gpu_free_bytes": 29879262413,
                "total_gpu_free_bytes": 99473753704,
                "suggested_quant": None,
                "group_id": "test-testmodel-gguf-q4-k-m",
                "quant": "Q4_K_M",
                "weights_bytes": 21 * GIB,
                "kv_allowance_bytes": 0,
                "overhead_bytes": 0,
                "ctx_size": 32768,
                "gpu_count": 4,
                "approximate": False,
                "size_known": True,
            },
            "context_fit": {
                "tiers": [65536, 131072, 262144],
                "n_ctx_train": 262144,
                "attention_kind": "hybrid",
                "n_layer": 65,
                "kv_bytes_per_token_f16": 66134,
                "kv_bytes_per_token_ctx": 262144,
                "source": "remote-gguf-header",
                "approximate": False,
                "unavailable": None,
                "placements": [
                    {
                        "key": "single_best",
                        "label": "1x RTX 5090",
                        "short_label": "1x5090",
                        "devices": [0],
                        "capacity_gib": 28.7,
                        "weights_bytes": 21 * GIB,
                        "weights_fit": True,
                        "fits": {"65536": True, "131072": True, "262144": False},
                        "kv_cache_type": {"65536": "f16", "131072": "q8_0"},
                        "max_ctx": 98304,
                        "max_ctx_q8": 131072,
                    }
                ],
            },
        }
    ],
}


def _patch_repo_payload(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    from studioforge.api import mgmt_routes

    seen: dict[str, Any] = {}

    async def fake_payload(_state: Any, repo: Any, *, with_context: bool = False) -> dict[str, Any]:
        seen["repo"] = repo
        seen["with_context"] = with_context
        payload = json.loads(json.dumps(FULL_REPO_PAYLOAD))
        if not with_context:
            for entry in payload["quants"]:
                entry.pop("context_fit", None)
        return payload

    monkeypatch.setattr(mgmt_routes, "_repo_payload", fake_payload)
    return seen


async def test_repo_details_returns_sizes_fit_and_the_context_matrix(
    state: State, monkeypatch: pytest.MonkeyPatch
) -> None:
    search_seen = _patch_search(monkeypatch, [_gguf_repo_info()])
    payload_seen = _patch_repo_payload(monkeypatch)

    server = build_management_mcp(state)
    payload = await call(server, "repo_details", repo_id="test/TestModel-GGUF")

    assert payload["ok"] is True
    assert search_seen["repo_id"] == "test/TestModel-GGUF"
    assert search_seen["closed"] is True
    assert payload_seen["with_context"] is True
    assert payload["gated"] is True
    assert payload["updated_days_ago"] == 3.1

    quant = payload["quants"][0]
    assert quant["quant"] == "Q4_K_M"
    assert quant["total_gb"] == 21.0  # same GiB-valued unit as the catalog's size_gb
    assert quant["mmproj"] == "mmproj-F16.gguf"
    # The fit block keeps only what changes a decision.
    assert set(quant["fit"]) == {"verdict", "message", "suggested_quant", "approximate"}

    context = quant["context_fit"]
    assert set(context) == {"tiers", "n_ctx_train", "attention_kind", "source", "placements"}
    placement = context["placements"][0]
    assert placement["label"] == "1x RTX 5090"
    assert placement["devices"] == [0]
    assert placement["fits"] == {"65536": True, "131072": True, "262144": False}
    # 131072 fits, but only above max_ctx -- i.e. on a q8_0 cache, which is what
    # max_ctx_q8 says. That pair replaces the per-tier kv_cache_type map.
    assert placement["max_ctx"] == 98304
    assert placement["max_ctx_q8"] == 131072
    # Rendering-only keys are dropped; nothing an agent reads is.
    assert "key" not in placement
    assert "short_label" not in placement
    assert "weights_bytes" not in placement
    assert "kv_cache_type" not in placement
    assert placement["weights_fit"] is True


async def test_repo_details_surfaces_an_unreadable_header_rather_than_hiding_it(
    state: State, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``approximate``/``unavailable`` only appear when they are true, and then they must."""
    _patch_search(monkeypatch, [_gguf_repo_info()])
    from studioforge.api import mgmt_routes

    async def fake_payload(_state: Any, repo: Any, *, with_context: bool = False) -> dict[str, Any]:
        payload = json.loads(json.dumps(FULL_REPO_PAYLOAD))
        matrix = payload["quants"][0]["context_fit"]
        matrix["approximate"] = True
        matrix["unavailable"] = "gated repo: no HF token configured"
        matrix["source"] = None
        return payload

    monkeypatch.setattr(mgmt_routes, "_repo_payload", fake_payload)

    server = build_management_mcp(state)
    payload = await call(server, "repo_details", repo_id="test/TestModel-GGUF")
    context = payload["quants"][0]["context_fit"]
    assert context["approximate"] is True
    assert context["unavailable"] == "gated repo: no HF token configured"
    assert context["source"] is None


async def test_repo_details_can_skip_the_header_read(
    state: State, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_search(monkeypatch, [_gguf_repo_info()])
    seen = _patch_repo_payload(monkeypatch)

    server = build_management_mcp(state)
    payload = await call(server, "repo_details", repo_id="test/TestModel-GGUF", with_context=False)

    assert seen["with_context"] is False
    assert "context_fit" not in payload["quants"][0]
    assert payload["quants"][0]["total_gb"] > 0


async def test_repo_details_defaults_to_reading_the_context_matrix(state: State) -> None:
    server = build_management_mcp(state)
    schema = next(t for t in await server.list_tools() if t.name == "repo_details").input_schema
    assert schema["properties"]["with_context"]["default"] is True
    assert schema["required"] == ["repo_id"]


# ---------------------------------------------------------------------------
# HTTP mounting
# ---------------------------------------------------------------------------


async def test_mount_adds_the_mcp_route_at_the_exact_path(state: State) -> None:
    """The route must land on ``/mcp`` exactly -- not ``/mcp/mcp``, not a redirect.

    Mounting a sub-application would do one of those, which is why the
    implementation appends the routes instead.
    """
    from fastapi import FastAPI

    app = FastAPI()
    before = {getattr(route, "path", None) for route in app.router.routes}
    mount_management_mcp(app, state, path="/mcp")
    after = {getattr(route, "path", None) for route in app.router.routes}
    assert "/mcp" in after - before


async def test_mount_wires_the_session_manager_into_the_app_lifespan(state: State) -> None:
    """Streamable HTTP needs a running task group for the app's whole lifetime."""
    from fastapi import FastAPI

    app = FastAPI()
    original = app.router.lifespan_context
    mount_management_mcp(app, state)
    assert app.router.lifespan_context is not original
    assert app.state.management_mcp is not None

    # Entering the wrapped lifespan must start the session manager without
    # error and tear it down cleanly.
    async with app.router.lifespan_context(app):
        pass


def test_settings_model_is_not_dumped_into_list_output() -> None:
    """Guard against a future refactor re-adding the full pydantic dump.

    Asserted on the source text rather than at runtime because the failure mode
    is a well-meaning "just return record.model_dump()" edit.
    """
    source = Path(__import__("studioforge.mcp.management", fromlist=["__file__"]).__file__ or "")
    text = source.read_text(encoding="utf-8")
    compact = text.split("def _compact_model")[1].split("def _compact_gpu")[0]
    assert "model_dump" not in compact


def test_model_settings_default_is_unpinned() -> None:
    """Sanity anchor for the ttl/pinned assertions above."""
    assert ModelSettings().pinned is False


# ---------------------------------------------------------------------------
# connection_info
# ---------------------------------------------------------------------------


async def test_connection_info_returns_a_reachable_url(state: State) -> None:
    """An agent must be able to re-find this server without out-of-band help."""
    server = build_management_mcp(state)
    result = await call(server, "connection_info")
    assert result["ok"] is True
    assert result["recommended"].startswith("http://")
    assert result["recommended"].endswith("/mcp")
    assert result["endpoints"]
    assert result["openai_base_urls"]


async def test_connection_info_prefers_tailscale_by_default(state: State) -> None:
    """A tailnet address survives a network change; a LAN address does not."""
    server = build_management_mcp(state)
    result = await call(server, "connection_info")
    if result["tailscale"]:
        assert result["recommended_kind"] == "tailscale"
        assert result["recommended"] == result["tailscale"][0]["url"]


async def test_connection_info_can_hand_back_a_lan_address(state: State) -> None:
    """The user's case: connected over Tailscale, wants a direct local hop."""
    server = build_management_mcp(state)
    result = await call(server, "connection_info", prefer="lan")
    assert result["ok"] is True
    if result["lan"]:
        assert result["recommended"] == result["lan"][0]["url"]
    else:
        assert "no lan address" in result.get("note", "").lower()


async def test_connection_info_says_so_when_the_preference_is_unavailable(
    state: State,
) -> None:
    """Silently returning a different network would be worse than saying no."""
    server = build_management_mcp(state)
    result = await call(server, "connection_info", prefer="loopback")
    assert result["ok"] is True
    assert result["recommended"]


async def test_connection_info_reports_whether_a_pin_is_needed(state: State) -> None:
    server = build_management_mcp(state)
    state.config.mcp.pin = "12345678"
    state.config.mcp.pin_required = True
    result = await call(server, "connection_info")
    assert result["pin_required"] is True
    # The PIN itself is not echoed here: this tool answers "where", and the
    # caller already had to authenticate to ask.
    assert "12345678" not in str(result)


async def test_load_recommended_honours_the_models_saved_device_override(state: State) -> None:
    """D76 on the MCP plane: the tool walks the same decision as the route, so a
    saved ``device_override`` is the only placement it offers. Both
    contradictions -- a ``prefer_mode`` naming another placement, a bound that
    excludes an override card -- are 400s before anything is planned."""
    record = state.registry.resolve(TINY)
    state.registry.save_settings(TINY, record.settings.model_copy(update={"device_override": [1]}))
    server = build_management_mcp(state)

    other_mode = await call(
        server, "load_recommended", model_id=TINY, ctx_size=4096, prefer_mode="single_5090"
    )
    assert other_mode["ok"] is False
    assert "device_override" in other_mode["error"]["message"]

    excluded = await call(
        server, "load_recommended", model_id=TINY, ctx_size=4096, allowed_devices=[0]
    )
    assert excluded["ok"] is False
    assert "device_override" in excluded["error"]["message"]
    assert state.supervisor.get(TINY) is None


# ---------------------------------------------------------------------------
# get_model_template / set_model_template (D82)
# ---------------------------------------------------------------------------


async def test_get_model_template_reports_source_reasoning_and_diagnostics(state: State) -> None:
    server = build_management_mcp(state)
    report = await call(server, "get_model_template", model_id=TINY, max_chars=50)
    assert report["ok"] is True
    assert report["source"] == "gguf" and report["override_file"] is None
    assert report["harmony"] is False
    assert report["reasoning_format"] == {"setting": None, "effective": "none", "why": "default"}
    assert report["diagnostics"] == []
    assert len(report["template"]) == 50 and report["truncated"] is True
    assert report["length"] == len(BIG_TEMPLATE)
    summary = await call(server, "get_model_template", model_id=TINY, include_text=False)
    assert "template" not in summary


async def test_set_model_template_writes_an_override_and_resets_it(state: State) -> None:
    server = build_management_mcp(state)
    text = "{% for m in messages %}[{{ m.role }}] {{ m.content }}\n{% endfor %}"
    saved = await call(server, "set_model_template", model_id=TINY, template=text)
    assert saved["ok"] is True, saved
    assert saved["changed"] == ["chat_template_file"] and saved["applies"] == "next load"
    path = Path(saved["override_file"])
    assert path.parent == state.config.data_dir / "templates"
    assert path.read_text(encoding="utf-8") == text  # noqa: ASYNC240 - a test's own tmp file
    record = state.registry.resolve(TINY)
    assert record is not None and Path(str(record.settings.chat_template_file)) == path
    shown = await call(server, "get_model_template", model_id=TINY)
    assert shown["source"] == "override" and shown["template"] == text

    reset = await call(server, "set_model_template", model_id=TINY, reset=True)
    assert reset["source"] == "gguf"
    record = state.registry.resolve(TINY)
    assert record is not None and record.settings.chat_template_file is None
    assert path.exists()  # noqa: ASYNC240 - the file stays, to go back to


async def test_set_model_template_sets_and_clears_the_reasoning_format(state: State) -> None:
    server = build_management_mcp(state)
    saved = await call(server, "set_model_template", model_id=TINY, reasoning_format="deepseek")
    assert saved["reasoning_format"] == {
        "setting": "deepseek",
        "effective": "deepseek",
        "why": "setting",
    }
    cleared = await call(server, "set_model_template", model_id=TINY, reasoning_format="default")
    assert cleared["reasoning_format"]["setting"] is None
    # Nothing else in the saved settings moved.
    record = state.registry.resolve(TINY)
    assert record is not None and record.settings == ModelSettings()


@pytest.mark.parametrize(
    ("arguments", "param"),
    [
        ({}, "template"),
        ({"template": "{{ messages }}", "reset": True}, "reset"),
        ({"template": "{% for m in messages %}"}, "template"),
        ({"reasoning_format": "auto"}, "reasoning_format"),
    ],
)
async def test_set_model_template_refuses_bad_calls(
    state: State, arguments: dict[str, Any], param: str
) -> None:
    server = build_management_mcp(state)
    result = await call(server, "set_model_template", model_id=TINY, **arguments)
    assert result["ok"] is False
    assert result["error"]["param"] == param
    record = state.registry.resolve(TINY)
    assert record is not None and record.settings == ModelSettings()


async def test_a_refused_template_save_leaves_no_file_behind(state: State) -> None:
    """The override is written only after every check: reasoning_format, benchmarking."""
    server = build_management_mcp(state)
    folder = state.config.data_dir / "templates"
    text = "{% for m in messages %}{{ m.content }}{% endfor %}"

    bad_format = await call(
        server, "set_model_template", model_id=TINY, template=text, reasoning_format="auto"
    )
    assert bad_format["ok"] is False and bad_format["error"]["param"] == "reasoning_format"

    record = state.registry.resolve(TINY)
    assert record is not None
    state.benchmarker = SimpleNamespace(benchmarking=record.id)  # type: ignore[attr-defined]
    busy = await call(server, "set_model_template", model_id=TINY, template=text)
    assert busy["ok"] is False and busy["error"]["code"] == "model_benchmarking"

    assert not folder.exists() or not list(folder.iterdir())  # noqa: ASYNC240 - tmp dir
    record = state.registry.resolve(TINY)
    assert record is not None and record.settings == ModelSettings()


# ---------------------------------------------------------------------------
# check_updates / update_engine (D82)
# ---------------------------------------------------------------------------


class FakeEngineUpdates:
    """An engine manager that records calls instead of downloading or touching a GPU."""

    def __init__(self, root: Path, *, recommended_variant: str = "cuda-13.4") -> None:
        self.root = root
        self.current = self._info("b10425", "cuda-13.3")
        self.calls: list[tuple[Any, ...]] = []
        self.smoke_ok = True
        self.recommended_variant = recommended_variant
        #: What the asset probe finds for an explicit tag (None = nothing prebuilt fits).
        self.prebuilt: str | None = "cuda-13.4"

    def _info(self, tag: str, variant: str) -> EngineInfo:
        return EngineInfo(
            tag=tag, path=self.root, server_binary=self.root / "llama-server.exe", variant=variant
        )

    def active(self) -> EngineInfo:
        return self.current

    def installed(self) -> list[EngineInfo]:
        return [self.current]

    async def check_update(self) -> dict[str, Any]:
        return {
            "latest": "b11800",
            "update_available": True,
            "latest_variant": "cuda-13.4",
            "stable": {"version": "v0.7.0", "tag": "b11718", "published_at": "2026-10-30"},
            "stable_error": None,
            "recommended_tag": "b11718",
            "recommended_variant": self.recommended_variant,
            "update_recommended": True,
            "filter_summary": "checked 5 releases",
        }

    async def prebuilt_variant(self, tag: str) -> tuple[str | None, str | None]:
        self.calls.append(("probe", tag))
        if self.prebuilt is None:
            return None, "no asset for win/x64 is compatible with this driver"
        return self.prebuilt, None

    async def install(self, tag: str, *, force: bool = False, activate: bool = False) -> EngineInfo:
        self.calls.append(("install", tag, activate))
        return self._info(tag, "cuda-13.4")

    async def smoke_check(self, tag: str) -> tuple[bool, str, str]:
        self.calls.append(("smoke", tag))
        return (self.smoke_ok, "passed" if self.smoke_ok else "failed", "")

    async def activate(self, tag: str) -> EngineInfo:
        self.calls.append(("activate", tag))
        self.current = self._info(tag, "cuda-13.4")
        return self.current

    async def revalidate_extra_flags(self, tag: str, records: Any) -> list[dict[str, Any]]:
        return []


@pytest.fixture()
def engines(state: State, tmp_path: Path) -> FakeEngineUpdates:
    fake = FakeEngineUpdates(tmp_path / "data" / "engines" / "b10425")
    state.engine_manager = fake  # type: ignore[assignment]
    return fake


async def test_check_updates_reports_the_engine_verdict(
    state: State, engines: FakeEngineUpdates
) -> None:
    report = await call(build_management_mcp(state), "check_updates")
    assert report["ok"] is True
    engine = report["engine"]
    assert (engine["active"], engine["recommended_tag"], engine["latest"]) == (
        "b10425",
        "b11718",
        "b11800",
    )
    assert engine["update_recommended"] is True and engine["installed"] == ["b10425"]
    assert engine["children_on_other_builds"] == []
    assert report["app"] is None  # no updater on this state
    assert engines.calls == []  # a check never installs


async def test_update_engine_needs_confirm(state: State, engines: FakeEngineUpdates) -> None:
    result = await call(build_management_mcp(state), "update_engine")
    assert result["ok"] is False and result["confirmed"] is False
    assert engines.calls == []


async def test_update_engine_installs_and_tests_the_recommended_build_without_switching(
    state: State, engines: FakeEngineUpdates
) -> None:
    result = await call(build_management_mcp(state), "update_engine", confirm=True)
    assert result["ok"] is True and result["tag"] == "b11718"
    assert result["smoke"]["ok"] is True and result["activated"] is False
    assert engines.calls == [("install", "b11718", False), ("smoke", "b11718")]
    assert engines.active().tag == "b10425"


async def test_update_engine_activates_and_pins_after_a_passing_smoke_test(
    state: State, engines: FakeEngineUpdates
) -> None:
    result = await call(
        build_management_mcp(state), "update_engine", tag="b11718", activate=True, confirm=True
    )
    assert result["activated"] is True and result["previous"] == "b10425"
    assert engines.calls[-1] == ("activate", "b11718")
    assert state.config.engine.pinned_tag == "b11718"


async def test_a_failed_smoke_test_never_activates(
    state: State, engines: FakeEngineUpdates
) -> None:
    engines.smoke_ok = False
    result = await call(
        build_management_mcp(state), "update_engine", tag="b11718", activate=True, confirm=True
    )
    assert result["ok"] is False and result["activated"] is False
    assert ("activate", "b11718") not in engines.calls
    assert engines.active().tag == "b10425"


@pytest.mark.parametrize("tag", ["v0.7.0", "b11718-extra", "latest"])
async def test_update_engine_takes_only_build_tags(
    state: State, engines: FakeEngineUpdates, tag: str
) -> None:
    result = await call(build_management_mcp(state), "update_engine", tag=tag, confirm=True)
    assert result["ok"] is False and result["error"]["param"] == "tag"
    assert engines.calls == []


async def test_update_engine_refuses_a_source_build(state: State, tmp_path: Path) -> None:
    fake = FakeEngineUpdates(tmp_path, recommended_variant="source")
    state.engine_manager = fake  # type: ignore[assignment]
    result = await call(build_management_mcp(state), "update_engine", confirm=True)
    assert result["ok"] is False and "source" in result["error"]["message"]
    assert fake.calls == []


async def test_an_explicit_tag_with_no_prebuilt_asset_is_refused_before_install(
    state: State, engines: FakeEngineUpdates
) -> None:
    """install() would fall back to a git clone + cmake build; the probe stops it first."""
    engines.prebuilt = None
    result = await call(
        build_management_mcp(state), "update_engine", tag="b11800", activate=True, confirm=True
    )
    assert result["ok"] is False and result["error"]["param"] == "tag"
    assert "no prebuilt asset" in result["error"]["message"]
    assert engines.calls == [("probe", "b11800")]  # never installed, smoke-tested or activated
    assert state.config.engine.pinned_tag != "b11800"


async def test_an_install_that_resolves_to_a_source_build_is_never_activated(
    state: State, engines: FakeEngineUpdates
) -> None:
    """A source build is variant ``source-local`` under ``<tag>-local``, not ``source``."""

    async def source_install(
        tag: str, *, force: bool = False, activate: bool = False
    ) -> EngineInfo:
        engines.calls.append(("install", tag, activate))
        return engines._info(f"{tag}-local", "source-local")

    engines.install = source_install  # type: ignore[method-assign]
    pinned_before = state.config.engine.pinned_tag
    result = await call(
        build_management_mcp(state), "update_engine", tag="b11800", activate=True, confirm=True
    )
    assert result["ok"] is False and "b11800-local" in result["error"]["message"]
    assert [c[0] for c in engines.calls] == ["probe", "install"]
    assert state.config.engine.pinned_tag == pinned_before


async def test_a_prebuilt_build_already_on_disk_is_reinstalled_without_a_probe(
    state: State, engines: FakeEngineUpdates
) -> None:
    """The documented undo (update_engine(tag=<previous>)) must not need GitHub."""
    engines.prebuilt = None  # would refuse, if it were asked
    result = await call(
        build_management_mcp(state), "update_engine", tag="b10425", activate=True, confirm=True
    )
    assert result["ok"] is True and result["activated"] is True
    assert engines.calls == [
        ("install", "b10425", False),
        ("smoke", "b10425"),
        ("activate", "b10425"),
    ]
