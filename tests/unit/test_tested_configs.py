"""The list of tested configurations (D114): derived from benchmarks and the library."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from studioforge.api import mgmt_routes
from studioforge.core.benchmark import Benchmarker, launched_config
from studioforge.core.gguf import GGML_TYPE_SIZES
from studioforge.core.tested import tested_configs as derive
from studioforge.db import Database
from studioforge.gui.tabs import tested as panel
from studioforge.types import GB, EffectiveLaunch, InstanceInfo, LoadPlan
from tests.unit.test_benchmark import (
    FakeEngine,
    StubManager,
    StubProbe,
    engine,  # noqa: F401 - a fixture
    make_record,
    reference_rig,
)


def config(**over: Any) -> dict[str, Any]:
    return {
        "gpus": ["RTX 5090", "RTX 5090"],
        "devices": [0, 1],
        "split_mode": "layer",
        "ubatch": 512,
        "ctx_per_slot": 262144,
        "parallel": 1,
        "kv_cache_type": "f16",
        "kv_cache_type_v": "f16",
        "engine_tag": "b13649",
        "size_bytes": 100,
        "cpu_bytes": 40,
        **over,
    }


def run(
    run_id: int, *results: dict[str, Any], model: str = "a/m", ctx: int = 262144
) -> dict[str, Any]:
    return {
        "id": run_id,
        "ts": float(run_id),
        "model_id": model,
        "report": {"ctx_size": ctx, "results": list(results)},
    }


def result(cfg: dict[str, Any] | None, **over: Any) -> dict[str, Any]:
    return {
        "mode": "rtx-5090-x2",
        "label": "2x RTX 5090",
        "devices": [0, 1],
        "applicable": True,
        "prompt_tokens": 512,
        "prompt_tps": 900.0,
        "generated_tokens": 128,
        "generation_tps": 60.0,
        "vram_used_bytes": 52 * GB,
        "ttft_s": 0.6,
        "config": cfg,
        **over,
    }


def model(model_id: str = "a/m", size: int = 100) -> Any:
    return SimpleNamespace(id=model_id, size_bytes=size)


def test_the_newest_result_of_a_configuration_wins_whatever_the_engine() -> None:
    rows = [
        run(2, result(config(engine_tag="b2"), generation_tps=61.0)),
        run(1, result(config(engine_tag="b1"), generation_tps=50.0)),
    ]
    found = derive(rows, [model()])
    assert [(e["tg_tps"], e["engine_tag"]) for e in found] == [(61.0, "b2")]


@pytest.mark.parametrize(
    "other",
    [
        {"ctx_per_slot": 131072},
        {"kv_cache_type": "q8_0"},
        {"parallel": 4},
        {"gpus": ["RTX 3090", "RTX 3090"]},
        {"split_mode": "tensor"},
    ],
)
def test_another_setup_is_another_entry(other: dict[str, Any]) -> None:
    rows = [run(2, result(config(**other))), run(1, result(config()))]
    assert len(derive(rows, [model()])) == 2


def test_a_short_and_a_long_prompt_are_two_entries_and_the_same_one_twice_is_one() -> None:
    rows = [
        run(3, result(config(), prompt_tokens=100_000)),
        run(2, result(config(), prompt_tokens=520)),
        run(1, result(config(), prompt_tokens=512)),
    ]
    assert [e["pp_tokens"] for e in derive(rows, [model()])] == [100_000, 520]


def test_a_removed_model_leaves_the_list_and_comes_back_with_its_file() -> None:
    rows = [run(1, result(config()))]
    assert derive(rows, []) == []
    assert derive(rows, [model(size=101)]) == []  # another file under the same name
    assert len(derive(rows, [model()])) == 1


def test_what_did_not_run_is_not_tested() -> None:
    rows = [
        run(
            1,
            result(None, applicable=False),
            result(config(), error="out of memory"),
            result(config(), generation_tps=None),
        )
    ]
    assert derive(rows, [model()]) == []


def test_a_report_from_before_d114_says_only_what_it_knows() -> None:
    old = [
        run(1, result(None), result(None, mode="rtx-3090-x2", label="2x RTX 3090"), ctx=4096),
    ]
    found = derive(old, [model()])
    assert [e["placement"] for e in found] == ["2x RTX 5090", "2x RTX 3090"]
    assert found[0]["ctx_per_slot"] == 4096 and found[0]["parallel"] is None
    assert panel.setup_text(found[0]) == ("4k context", "other settings not recorded")
    assert panel.cards_text(found[0]) == "2x RTX 5090"


def test_the_words_of_an_entry() -> None:
    entry = derive([run(1, result(config(rope_scaling="yarn")))], [model()])[0]
    assert panel.setup_text(entry) == (
        "256k context, 1 slot",
        "f16 cache, ubatch 512, yarn scaling",
    )
    assert panel.cards_text(entry) == "2x RTX 5090"
    assert panel.speed_text(1234.5, 512) == ("1,234 t/s", "over 512 tokens")
    assert panel.speed_text(None, None) == ("—", "")


def test_the_launched_configuration_comes_from_the_launch() -> None:
    instance = InstanceInfo(
        model_id="m",
        state="ready",
        resolved_engine_tag="b13649",
        plan=LoadPlan(
            model_id="m", devices=[0, 1], ctx_size=8192, parallel=3, kv_cache_type="q8_0"
        ),
        effective=EffectiveLaunch(ubatch_size=1024, flash_attn="on"),
    )
    got = launched_config(make_record(), instance, reference_rig())
    assert got["gpus"] == ["RTX 5090", "RTX 5090"]
    assert (got["parallel"], got["ctx_per_slot"], got["ubatch"]) == (3, 8192, 1024)
    assert (got["kv_cache_type"], got["kv_cache_type_v"]) == ("q8_0", "f16")
    assert got["engine_tag"] == "b13649"


async def test_a_benchmark_run_ends_up_in_the_list(engine: FakeEngine) -> None:  # noqa: F811
    record = make_record()
    manager: Any = StubManager(record, StubProbe(reference_rig()))
    report = await Benchmarker(manager).run(record, modes=["rtx-5090-x2"], ctx_size=8192)
    saved = {"id": 1, "ts": 1.0, "model_id": record.id, "report": report.to_dict()}
    (entry,) = derive([saved], [record])
    assert entry["tg_tps"] and entry["size_bytes"] == record.size_bytes


def test_the_two_bit_formats_have_their_real_size() -> None:
    bits = {kind: 8 * size / block for kind, (block, size) in GGML_TYPE_SIZES.items()}
    assert (bits[41], bits[42], bits[143], bits[40]) == (1.125, 2.25, 1.75, 4.5)


def test_the_route_reads_the_saved_runs(tmp_path: Path) -> None:
    record = make_record().model_copy(update={"size_bytes": 100})
    db = Database(tmp_path / "t.sqlite3")
    db.migrate()
    try:
        db.save_benchmark(record.id, run(1, result(config()))["report"])
        db.save_benchmark("gone/model", run(2, result(config()))["report"])
        registry = SimpleNamespace(
            all=lambda: [record],
            resolve=lambda m: record if m == record.id else None,
            known_ids=lambda: [record.id],
        )
        app = FastAPI()
        app.include_router(mgmt_routes.router, prefix="/api")
        app.state.db, app.state.registry = db, registry
        client = TestClient(app, raise_server_exceptions=False)
        body = client.get("/api/tested-configs").json()
        assert body["count"] == 1
        assert body["configs"][0]["model_id"] == record.id
        assert client.get("/api/tested-configs", params={"model": record.id}).json() == body
        assert client.get("/api/tested-configs", params={"model": "nope"}).status_code != 200
    finally:
        db.close()
