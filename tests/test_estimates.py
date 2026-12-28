from dataclasses import replace
from types import SimpleNamespace

import pytest

from deepinfer_capacity_planner.domain import GIB, PlanInput
from deepinfer_capacity_planner.estimates import activation, activation_reference, capacity, weights


@pytest.fixture
def inputs():
    return PlanInput(ep=2, dp=2, cp=1, context_length=256, hbm_gib=10, max_num_seqs=16)


@pytest.fixture
def model():
    return SimpleNamespace(
        dtype="bfloat16",
        fp8=True,
        mxfp4=True,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        head_dim=32,
        o_groups=1,
        q_lora_rank=32,
        o_lora_rank=32,
        qk_rope_head_dim=16,
        vocab_size=64,
        n_routed_experts=4,
        n_shared_experts=1,
        moe_intermediate_size=32,
        hc_mult=2,
        hc_shifted=True,
        compress_ratios=(0, 2),
        kv_source_layer_ids=(1,),
        index_source_layer_ids=(1,),
        index_k_source_layer_ids=(1,),
        index_topk=2,
        index_n_heads=2,
        index_head_dim=32,
        engram_layer_ids=(0,),
        engram_max_ngram_size=2,
        engram_n_heads=2,
        engram_head_dim=16,
        vision_hidden_size=16,
        vision_downsample_ratio=2,
        sliding_window=128,
    )


@pytest.fixture
def exact():
    return SimpleNamespace(
        effective_num_extra_experts=0,
        effective_dflash_extra_experts=100,
        kv_block_bytes=GIB,
        state_cache_bytes=GIB,
    )


@pytest.mark.parametrize(
    ("dtype", "fp8", "mxfp4", "expected"),
    [
        ("bfloat16", True, True, (816_029_938, 849_000_845)),
        ("float16", False, False, (816_073_125, 849_045_777)),
        ("bfloat16", True, False, (816_035_652, 849_006_791)),
    ],
)
def test_weight_tensor_inventory(model, inputs, exact, dtype, fp8, mxfp4, expected):
    model = SimpleNamespace(**(vars(model) | {"dtype": dtype, "fp8": fp8, "mxfp4": mxfp4}))
    assert weights(model, inputs, exact) == expected


def test_only_ep_changes_backbone_weight_sharding(model, inputs, exact):
    assert weights(model, replace(inputs, dp=4, cp=2), exact) == weights(model, inputs, exact)
    assert weights(model, replace(inputs, ep=4, dp=4), exact)[1] < weights(model, inputs, exact)[1]
    assert (
        weights(model, inputs, exact)[1]
        < weights(model, inputs, SimpleNamespace(effective_num_extra_experts=2))[1]
    )


def test_activation_token_and_runtime_components(model, inputs, exact):
    assert activation_reference(model, inputs) == 2_420_590_592
    assert activation(model, inputs, exact) == (1_815_442_944, 3_509_856_359)
    assert activation_reference(model, replace(inputs, cp=2, dp=1)) > 0
    assert activation_reference(model, replace(inputs, context_length=262_144)) > 0


def test_capacity_inverts_peak_bounds_and_rounds_down_even(inputs, exact):
    result = capacity(inputs, exact, (GIB, GIB), (GIB, 2 * GIB))
    assert result == ((4, 4), (2, 2), ())


def test_possible_oom_only_zeroes_pessimistic_endpoint(inputs, exact):
    blocks, concurrency, warnings = capacity(inputs, exact, (GIB, 6 * GIB), (0, 2 * GIB))
    assert blocks == (0, 6)
    assert concurrency == (0, 3)
    assert warnings[0].code == "oom_possible"
    assert "1.00 GiB" in warnings[0].message


def test_certain_oom_at_zero_available(inputs, exact):
    blocks, concurrency, warnings = capacity(inputs, exact, (6 * GIB, 7 * GIB), (GIB, GIB))
    assert blocks == (0, 0)
    assert concurrency == (0, 0)
    assert warnings[0].code == "oom_certain"
    assert "0.00 GiB" in warnings[0].message


def test_concurrency_uses_full_context_under_mirror_cp_and_caps_seqs(inputs, exact):
    config = replace(inputs, context_length=257, cp=2, dp=1, hbm_gib=27, max_num_seqs=6)
    blocks, concurrency, _ = capacity(config, exact, (GIB, GIB), (0, 4 * GIB))
    assert blocks == (16, 20)
    assert concurrency == (5, 6)


def test_no_index_or_engram_bytes_for_uncompressed_model(model, inputs, exact):
    model = SimpleNamespace(
        **(
            vars(model)
            | {
                "fp8": False,
                "mxfp4": False,
                "hc_shifted": False,
                "compress_ratios": (0, 0),
                "engram_layer_ids": (),
                "n_shared_experts": 0,
            }
        )
    )

    # No compressor, indexer or Engram projection, plus the nonshifted mHC head.
    assert weights(model, inputs, exact) == (816_044_751, 849_016_257)
    # Attention, rather than indexer scratch, supplies the forward peak.
    assert activation_reference(model, inputs) == 2_419_247_104
