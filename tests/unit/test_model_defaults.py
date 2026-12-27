"""Curated model defaults (D115): who gets one, who can change one, what counts as verified."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from studioforge.config import Config
from studioforge.core import model_defaults as md
from studioforge.core.planner import Planner
from studioforge.core.registry import Registry
from studioforge.db import Database
from studioforge.errors import BadRequestError
from studioforge.types import GgufMeta, GpuInfo, LoadPlan, ModelSettings

QWEN = "ista/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS"
TINY = "acme/Tiny-GGUF/Tiny-Q4_K_M"
RIG = [(0, "RTX 5090"), (1, "RTX 5090"), (2, "RTX 3090"), (3, "RTX 3090")]
GIB = 1024**3
CARD = "https://example.com/acme/Tiny"


def read_meta(path: Path, shard_paths: Any = None) -> GgufMeta:
    return GgufMeta(
        architecture="llama",
        n_layer=2,
        n_embd=64,
        n_head=4,
        n_head_kv=4,
        n_ctx_train=32768,
        tensor_bytes=8,
        extra={"sampling": {"temperature": 0.6, "top_p": 0.95}},
    )


@pytest.fixture()
def state(tmp_path: Path) -> Iterator[Any]:
    for model_id in (QWEN, TINY):
        path = tmp_path / "models" / f"{model_id}.gguf"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"GGUF" + b"\0" * 64)
    config = Config(data_dir=tmp_path / "data", models={"dir": tmp_path / "models"})
    db = Database(tmp_path / "r.sqlite3")
    db.migrate()
    registry = Registry(config, db, meta_reader=read_meta)
    registry.read_cards = lambda: RIG
    registry.scan()
    manager = SimpleNamespace(plan_preview=lambda model_id, **kw: {"fits": True, "asked": kw})
    yield SimpleNamespace(config=config, db=db, registry=registry, manager=manager)
    db.close()


def settings(state: Any, model_id: str) -> ModelSettings:
    found = state.registry.get(model_id)
    assert found is not None, state.registry.known_ids()
    return found.settings  # type: ignore[no-any-return]


def test_qwen_starts_with_the_makers_samplers_and_its_whole_context(state: Any) -> None:
    got = settings(state, QWEN)
    assert (got.ctx_size, got.parallel, got.ubatch_size) == (262144, 1, 512)
    assert (got.kv_cache_type, got.kv_cache_type_v) == ("f16", "f16")
    assert (got.temperature, got.top_p, got.top_k, got.min_p, got.repeat_penalty) == (
        1.0,
        0.95,
        20,
        0.0,
        1.0,
    )
    assert state.db.get_model_settings(QWEN) is None, "a default is not copied into the settings"
    assert got.allowed_devices is None, "its cards are a wish, not a limit"
    record = state.registry.get(QWEN)
    assert state.registry.preferred_placement(record) == {"allowed_devices": [0, 1]}
    assert settings(state, TINY) == ModelSettings()


def test_a_default_for_cards_this_machine_lacks_does_not_apply(state: Any) -> None:
    state.registry.read_cards = lambda: [(0, "RTX 5090")]
    state.registry.scan()
    assert settings(state, QWEN) == ModelSettings()
    assert not md.check(state, QWEN)["defaults"][0]["cards_here"]


def test_every_shipped_default_is_valid_and_says_where_it_comes_from() -> None:
    assert md.shipped_defaults()
    for entry in md.shipped_defaults():
        assert entry.settings and entry.shipped and entry.source.startswith("https://")


def test_saved_settings_win_also_after_a_scan(state: Any) -> None:
    state.registry.save_settings(QWEN, ModelSettings(ctx_size=8192))
    state.registry.scan()
    assert settings(state, QWEN).ctx_size == 8192
    assert settings(state, QWEN).temperature is None


async def test_an_added_default_reaches_the_model_and_is_followed_when_corrected(
    state: Any,
) -> None:
    first = await md.save_default(state, TINY, {"ctx_size": 16384, "temperature": 0.6}, CARD)
    assert first["models"] == [{"id": TINY, "in_use": True, "verified": False}]
    assert settings(state, TINY).ctx_size == 16384
    await md.save_default(state, TINY.upper(), {"ctx_size": 32768}, CARD)
    assert settings(state, TINY).ctx_size == 32768 and settings(state, TINY).temperature is None
    state.registry.scan()
    assert settings(state, TINY).ctx_size == 32768
    await md.delete_default(state, TINY)
    assert settings(state, TINY) == ModelSettings()


async def test_an_exact_id_wins_over_a_pattern_and_an_added_one_over_a_shipped_one(
    state: Any,
) -> None:
    await md.save_default(state, "acme/*", {"ctx_size": 1024}, CARD)
    await md.save_default(state, "acme/Tiny*", {"ctx_size": 2048}, CARD)
    assert settings(state, TINY).ctx_size == 2048
    await md.save_default(state, TINY, {"ctx_size": 4096}, CARD)
    assert settings(state, TINY).ctx_size == 4096
    shipped = next(e.match for e in md.shipped_defaults() if e.fits(QWEN))
    await md.save_default(state, shipped, {}, "", cards="2x RTX 5090")
    assert settings(state, QWEN) == ModelSettings(), "an empty default turns the shipped one off"
    await md.delete_default(state, shipped, "2x RTX 5090")
    assert settings(state, QWEN).ctx_size == 262144
    with pytest.raises(BadRequestError, match="ships with StudioForge"):
        await md.delete_default(state, shipped, "2x RTX 5090")


def test_a_bracket_in_a_model_id_is_only_a_bracket() -> None:
    assert md.ModelDefault("a/x[1]*", {}).fits("A/X[1]-Q4")
    assert not md.ModelDefault("a/x[1]*", {}).fits("a/x1-Q4")


@pytest.mark.parametrize(
    ("match", "values", "source", "param"),
    [
        (TINY, {"ctx_sise": 1}, CARD, "ctx_sise"),
        (TINY, {"pinned": True}, CARD, "pinned"),
        (TINY, {"ctx_size": "many"}, CARD, "settings"),
        (TINY, {"ctx_size": 4096}, " ", "source"),
        ("*", {"ctx_size": 4096}, CARD, "match"),
    ],
)
async def test_a_wrong_default_is_refused_by_name(
    state: Any, match: str, values: dict[str, Any], source: str, param: str
) -> None:
    with pytest.raises(BadRequestError) as caught:
        await md.save_default(state, match, values, source)
    assert caught.value.param == param
    assert state.db.list_model_defaults() == []


async def test_using_the_default_gives_up_only_what_it_names(state: Any) -> None:
    state.registry.save_settings(QWEN, ModelSettings(ctx_size=8192, ttl_s=60, pinned=True))
    assert md.check(state, QWEN)["defaults"][0]["differences"]["ctx_size"] == {
        "default": 262144,
        "current": 8192,
    }
    done = await md.use_default(state, QWEN)
    assert (
        done["defaults"][0]["in_use"]
        and settings(state, QWEN).pinned
        and settings(state, QWEN).ttl_s == 60
    )
    assert settings(state, QWEN).allowed_devices == [0, 1], "a choice somebody made is binding"
    state.registry.save_settings(QWEN, ModelSettings(ctx_size=8192))
    await md.use_default(state, QWEN)
    assert state.db.get_model_settings(QWEN) is None, "nothing of its own left: it follows again"


def test_verified_means_measured_here_with_these_settings(state: Any) -> None:
    config = {
        "size_bytes": state.registry.get(QWEN).size_bytes,
        "ctx_per_slot": 262144,
        "parallel": 1,
        "kv_cache_type": "q8_0",
        "kv_cache_type_v": "f16",
        "ubatch": 512,
        "gpus": ["RTX 5090", "RTX 5090"],
    }
    result = {"mode": "all", "applicable": True, "generation_tps": 100.0, "config": config}
    state.db.save_benchmark(QWEN, {"results": [result]})
    assert md.check(state, QWEN)["defaults"][0]["verified"] is False, (
        "another cache type is another setup"
    )
    config["kv_cache_type"] = "f16"
    state.db.save_benchmark(QWEN, {"results": [result]})
    found = md.check(state, QWEN)["defaults"][0]
    assert found["verified"] and found["tested"][0]["tg_tps"] == 100.0
    assert found["plan"]["asked"]["ctx_size"] == 262144
    listed = next(d["models"] for d in md.listing(state)["defaults"] if d["models"])
    assert listed == [{"id": QWEN, "in_use": True, "verified": True}]


def test_the_check_shows_what_the_file_says_its_maker_recommends(state: Any) -> None:
    none_yet = md.check(state, TINY)
    assert none_yet["defaults"] == []
    says = {"temperature": 0.6, "top_p": 0.95, "ctx_size": 32768}
    assert none_yet["maker"] == says
    assert md.check(state, QWEN)["defaults"][0]["maker_differences"]["temperature"] == {
        "maker": 0.6,
        "default": 1.0,
    }


def test_a_row_that_cannot_be_read_costs_only_itself(state: Any) -> None:
    state.db.save_model_default(TINY, "", False, {"ctx_size": 4096}, CARD, "")
    state.db.execute_write(
        "INSERT INTO model_defaults (match, cards, settings_json, source, note, updated_at) "
        "VALUES ('x/y', '', '{', '', '', 0)"
    )
    state.registry.defaults_changed()
    assert settings(state, TINY).ctx_size == 4096


def test_the_shipped_file_is_in_the_package() -> None:
    path = Path(md.__file__).parents[1] / "data" / "model_defaults.json"
    assert json.loads(path.read_text(encoding="utf-8"))["defaults"]


async def test_one_model_can_have_a_default_for_each_set_of_cards(state: Any) -> None:
    big, small = {"ctx_size": 262144, "ttl_s": 5}, {"ctx_size": 65536}
    await md.save_default(state, TINY, big, CARD, cards="2X rtx 5090", preferred=True)
    await md.save_default(state, TINY, small, CARD, cards="RTX 3090")
    got = settings(state, TINY)
    assert got.ctx_size == 262144, "the preferred one, not the newest"
    await md.use_default(state, TINY, "1x RTX 3090")
    got = settings(state, TINY)
    assert (got.ctx_size, got.allowed_devices, got.prefer_single_gpu) == (65536, [2, 3], True)
    assert got.ttl_s is None, "nothing of the other default stays behind"
    in_use = {d["cards"]: d["in_use"] for d in md.check(state, TINY)["defaults"]}
    assert in_use == {"2x rtx 5090": False, "1x RTX 3090": True}
    await md.use_default(state, TINY)
    assert state.db.get_model_settings(TINY) is None and settings(state, TINY).ctx_size == 262144


async def test_only_one_default_of_a_model_is_the_preferred_one(state: Any) -> None:
    for cards in ("2x RTX 5090", "2x RTX 3090"):
        await md.save_default(state, TINY, {"ctx_size": 4096}, CARD, cards=cards, preferred=True)
    wish = state.registry.preferred_placement(state.registry.get(TINY))
    assert wish == {"allowed_devices": [2, 3]}
    assert sum(d["preferred"] for d in md.check(state, TINY)["defaults"]) == 1


@pytest.mark.parametrize("cards", ["2 cards", "0x RTX 5090", "5090"])
def test_unreadable_cards_are_refused(cards: str) -> None:
    with pytest.raises(BadRequestError):
        md.parse_cards(cards)


async def test_a_load_goes_to_the_cards_of_the_default_only_while_it_can(state: Any) -> None:
    await md.save_default(state, TINY, {"ctx_size": 2048, "parallel": 1}, CARD, cards="1x RTX 3090")
    free = {0: 30, 1: 30, 2: 20, 3: 20}

    def gpus() -> list[GpuInfo]:
        return [
            GpuInfo(index=i, name=name, total_bytes=32 * GIB, free_bytes=free[i] * GIB)
            for i, name in RIG
        ]

    planner = Planner(state.config, SimpleNamespace(list_gpus=gpus))  # type: ignore[arg-type]
    planner.card_wish = state.registry.preferred_placement
    record = state.registry.get(TINY)
    first = planner.plan_load(record)
    assert isinstance(first, LoadPlan), first
    assert set(first.devices) <= {2, 3}
    named = record.model_copy(
        update={"settings": record.settings.model_copy(update={"allowed_devices": [0]})}
    )
    assert planner.plan_load(named).devices == [0], "cards the load names win"
    free.update({2: 0, 3: 0})
    assert set(planner.plan_load(record).devices) <= {0, 1}, "it still loads when they are full"


def test_saved_settings_end_the_wish(state: Any) -> None:
    state.registry.save_settings(QWEN, ModelSettings(ctx_size=8192))
    assert state.registry.preferred_placement(state.registry.get(QWEN)) == {}
    assert md.check(state, QWEN)["defaults"][0]["in_use"] is False


def test_a_recommended_load_is_not_bound_to_the_shape_of_a_default(state: Any) -> None:
    free = state.registry.without_default_shape(state.registry.get(QWEN)).settings
    assert (free.kv_cache_type, free.kv_cache_type_v, free.parallel) == (None, None, None)
    assert free.temperature == 1.0
    state.registry.save_settings(QWEN, ModelSettings(kv_cache_type="f16", parallel=1))
    saved = state.registry.without_default_shape(state.registry.get(QWEN)).settings
    assert (saved.kv_cache_type, saved.parallel) == ("f16", 1), "what somebody saved binds"


async def test_the_count_of_cards_can_be_left_out(state: Any) -> None:
    await md.save_default(state, TINY, {"ctx_size": 2048}, CARD, cards="RTX 3090")
    assert (await md.delete_default(state, TINY, "rtx 3090"))["cards"] == "1x rtx 3090"
