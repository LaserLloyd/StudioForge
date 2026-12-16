"""qwen4exp KV and indexer compute (D96), pinned to llama-fit-params measurements.

Swift-Qwen4-35B-A3B Q8_0, llama.cpp b13342, two cards, q8_0 KV, ub 1024. fit-params
per-device context/compute MiB summed over both cards:

* 1048576 total x 8 slots: context 14109, compute 11774
* 524288 total x 8 slots: context 7309, compute 6210
"""

from __future__ import annotations

from types import SimpleNamespace

from studioforge.core.planner import (
    indexer_compute_bytes,
    kv_alloc_bytes,
    kv_layers,
    recurrent_state_bytes_per_slot,
)

MIB = 1024**2


def _qwen4exp() -> SimpleNamespace:
    recurrent = [(il + 1) % 4 != 0 for il in range(40)] + [False]  # layer 40 = MTP, attends
    return SimpleNamespace(
        n_layer=41,
        n_head=16,
        n_head_kv=2,
        head_dim_k=256,
        head_dim_v=256,
        n_embd=2048,
        extra={
            "full_attention_interval": 4,
            "nextn_predict_layers": 1,
            "recurrent_layers": recurrent,
            "indexer_key_length": 128,
            "indexer_head_count": 4,
            "ssm_conv_kernel": 4,
            "ssm_inner_size": 4096,
            "ssm_state_size": 128,
            "ssm_group_count": 16,
        },
    )


def test_the_mask_counts_the_mtp_layer_and_the_indexer_key() -> None:
    layers = kv_layers(_qwen4exp())
    full = [layer for layer in layers if layer.kind == "full"]
    assert len(full) == 11  # the interval rule alone finds 10
    assert layers[40].kind == "full"
    assert all(layer.extra_k == 128 for layer in full)
    # 30 recurrent mixers; the MTP layer is not one of them.
    meta = _qwen4exp()
    no_mask = SimpleNamespace(**{**vars(meta), "extra": {**meta.extra}})
    del no_mask.extra["recurrent_layers"]
    assert recurrent_state_bytes_per_slot(meta) > 0
    assert recurrent_state_bytes_per_slot(meta) == recurrent_state_bytes_per_slot(no_mask)


def test_kv_matches_fit_params_within_3_percent() -> None:
    for total, measured_mib in ((1048576, 14109), (524288, 7309)):
        got = kv_alloc_bytes(_qwen4exp(), ctx_total=total, kv_k="q8_0", kv_v="q8_0", parallel=8)
        assert abs(got / MIB - measured_mib) / measured_mib < 0.03, (total, got / MIB)


def test_indexer_compute_grows_with_total_context() -> None:
    meta = _qwen4exp()
    eight = indexer_compute_bytes(meta, ctx_total=1048576, ubatch=1024, parallel=8)
    one = indexer_compute_bytes(meta, ctx_total=1048576, ubatch=1024, parallel=1)
    assert one < eight
    # Two cards plus the ~0.4 GiB/card floor land within 6% of the measured 11774 MiB.
    assert abs((2 * eight + 800 * MIB) / MIB - 11774) / 11774 < 0.06
    plain = SimpleNamespace(**{**vars(meta), "extra": {}})
    assert indexer_compute_bytes(plain, ctx_total=1048576, ubatch=1024, parallel=8) == 0
