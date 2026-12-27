"""Tested configurations: what was measured here, for the models that are here (D114).

A second model list. The library says which files exist; this says which launch of one has
really run on this machine, what it took and how fast it was. It is *derived*, never stored:
every finished benchmark is already saved with its report, so an entry appears when a run
ends and is gone when its model is. Nothing has to be cleaned up, and a model that comes
back with the same file has its results again.

The figures are those of ``llama-bench``: ``pp`` is prompt processing and ``tg`` text
generation, both in tokens per second and named with the number of tokens they were measured
over, because both fall as a prompt grows.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

__all__ = ["tested_configs"]

#: What makes two measurements the same configuration. The engine build is not in it: a
#: newer build replaces the older result, and the entry says which one it was.
_IDENTITY = (
    "gpus",
    "split_mode",
    "ubatch",
    "ctx_per_slot",
    "parallel",
    "kv_unified",
    "kv_cache_type",
    "kv_cache_type_v",
    "spec_type",
    "rope_scaling",
    "rope_freq_scale",
)


def _entry(row: Mapping[str, Any], result: Mapping[str, Any]) -> dict[str, Any]:
    report = row.get("report") or {}
    config = result.get("config") or {}
    out = {key: config.get(key) for key in _IDENTITY}
    out.update(
        model_id=row["model_id"],
        benchmark_id=row.get("id"),
        tested_at=row.get("ts"),
        # Reports from before D114 have no config: say what they do say, and nothing else.
        config_recorded=bool(config),
        quant=config.get("quant"),
        engine_tag=config.get("engine_tag"),
        size_bytes=config.get("size_bytes"),
        flash_attn=config.get("flash_attn"),
        mode=result.get("mode"),
        placement=result.get("label") or result.get("mode"),
        devices=config.get("devices") or result.get("devices") or [],
        vram_bytes=result.get("vram_used_bytes"),
        vram_by_device=result.get("vram_by_device"),
        ram_bytes=config.get("cpu_bytes"),
        load_time_s=result.get("load_time_s"),
        ttft_s=result.get("ttft_s"),
        pp_tokens=result.get("prompt_tokens"),
        pp_tps=result.get("prompt_tps"),
        tg_tokens=result.get("generated_tokens"),
        tg_tps=result.get("generation_tps"),
    )
    if not config:
        out["ctx_per_slot"] = report.get("ctx_size")
        out["split_mode"] = result.get("split_mode")
        out["ubatch"] = result.get("ubatch")
    return out


def _key(entry: Mapping[str, Any]) -> tuple[Any, ...]:
    # A short and a long prompt are two figures of one configuration, and both are worth
    # having; two prompts of about the same length are one measurement taken twice.
    tokens = entry.get("pp_tokens") or 0
    length = round(math.log2(tokens)) if tokens > 0 else None
    config = tuple(str(entry.get(key)) for key in _IDENTITY)
    placement = None if entry["config_recorded"] else entry.get("mode")
    return (entry["model_id"], placement, *config, length)


def tested_configs(
    benchmarks: Iterable[Mapping[str, Any]], records: Iterable[Any]
) -> list[dict[str, Any]]:
    """The newest result of every configuration that ran, for models in the library.

    ``benchmarks`` are ``Database.list_benchmarks`` rows, newest first; ``records`` the
    library. A mode that was skipped, failed or measured no speed is not a tested
    configuration. A result for a file of another size is dropped: the file was replaced
    under the same name, so the figures are not this model's.
    """
    sizes = {record.id: record.size_bytes for record in records}
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for row in benchmarks:
        model_id = row.get("model_id")
        if model_id not in sizes:
            continue
        for result in (row.get("report") or {}).get("results") or ():
            if not result.get("applicable", True) or result.get("error"):
                continue
            if result.get("generation_tps") is None:
                continue
            entry = _entry(row, result)
            if entry["size_bytes"] is not None and entry["size_bytes"] != sizes[model_id]:
                continue
            key = _key(entry)
            if key in seen:
                continue
            seen.add(key)
            out.append(entry)
    return out
