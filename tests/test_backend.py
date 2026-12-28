import json
from dataclasses import replace
from pathlib import Path

import pytest

from deepinfer_capacity_planner.backend import PortedBackend
from deepinfer_capacity_planner.domain import InputError, PlanInput

FIXTURE = Path(__file__).parent / "fixtures" / "v41"
INPUTS = PlanInput(ep=64, dp=64, cp=1, context_length=131072, hbm_gib=192, num_extra_experts=1)


def model_variant(path, **text_updates):
    config = json.loads((FIXTURE / "config.json").read_text(encoding="utf-8"))
    config["text_config"].update(text_updates)
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return config


# Values were captured by executing the pinned CacheEngine arithmetic on the synthetic HF config.
def test_backbone_matches_pinned_layout():
    backend = PortedBackend.load(FIXTURE)
    result = backend.exact(INPUTS)
    assert result.kv_block_bytes == 77184
    assert result.state_slot_bytes == 349536
    assert result.num_state_slots == 308
    assert result.state_cache_bytes == 107657088
    assert result.effective_num_extra_experts == 64
    assert result.effective_dflash_extra_experts == 32
    assert {w.code for w in result.warnings} == {"dflash_excluded", "yoco_excluded"}


@pytest.mark.parametrize(
    ("fp4", "block_size", "expected"),
    [
        (True, 64, 39168),
        (True, 1, 1152),
        (False, 128, 126720),
        (False, 64, 63360),
        (False, 1, 4224),
    ],
)
def test_alternative_cache_format_and_block_size(tmp_path, fp4, block_size, expected):
    model_variant(tmp_path, use_fp4_sparse_kv=fp4)
    backend = PortedBackend.load(tmp_path)
    assert backend.exact(replace(INPUTS, block_size=block_size)).kv_block_bytes == expected


def test_compressed_block_must_have_a_nonzero_layout(tmp_path):
    model_variant(tmp_path, compress_ratios=[0, 2, 2, 2, 2, 1])
    backend = PortedBackend.load(tmp_path)
    assert {w.code for w in backend.exact(INPUTS).warnings} == {"dflash_excluded"}
    with pytest.raises(InputError, match="block_size"):
        backend.exact(replace(INPUTS, block_size=1))


def test_hypothetical_unquantized_model_without_dflash(tmp_path):
    config = model_variant(tmp_path, compress_ratios=[0, 2, 2, 1, 1], num_nextn_predict_layers=0)
    del config["quantization_config"]
    config["dtype"] = "float16"
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    backend = PortedBackend.load(tmp_path)
    assert backend.model.dtype == "float16"
    assert backend.model.fp8 is False
    assert backend.model.mxfp4 is False
    assert backend.exact(INPUTS).effective_dflash_extra_experts is None


def test_layout_caches_are_independent_and_ignore_external_env(monkeypatch):
    for name in (
        "DEEPINFER_NUM_STATE_SLOTS_RATIO",
        "DEEPINFER_USE_NEXTN_DECODE",
        "DEEPINFER_MAX_BACKTRACKING_TOKENS",
        "DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS",
        "DEEPINFER_PREFILL_STORE_EXTRA_STATE",
        "DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE",
    ):
        monkeypatch.setenv(name, "999")
    backend = PortedBackend.load(FIXTURE)
    first = backend.exact(INPUTS)
    other = backend.exact(replace(INPUTS, state_slots_ratio=0.5, block_size=64))
    assert first.num_state_slots == 308
    assert other.num_state_slots == 129
    assert other.state_slot_bytes == first.state_slot_bytes
    assert backend.exact(INPUTS) == first
    assert backend._kv_block.cache_info().hits == backend._state.cache_info().hits == 1


@pytest.mark.parametrize(
    ("updates", "diagnostic"),
    [
        ({"head_dim": 256}, "head_dim"),
        ({"index_head_dim": True}, "index_head_dim"),
        ({"compress_ratios": [0, 2, 2, 1, 1]}, "compress_ratios"),
        ({"compress_ratios": [0, 4, 4, 1, 1, 0]}, "compress_ratios"),
        ({"compress_ratios": [0, 2, 2, 2, 2, 0]}, "compress_ratios"),
        ({"kv_source_layer_ids": [99]}, "kv_source_layer_ids"),
        ({"index_k_source_layer_ids": [1]}, "sharing"),
        ({"use_fp4_sparse_kv": "false"}, "use_fp4_sparse_kv"),
        ({"num_experts_per_tok": 257}, "num_experts_per_tok"),
    ],
)
def test_invalid_model_config_reports_field(tmp_path, updates, diagnostic):
    model_variant(tmp_path, **updates)
    with pytest.raises(InputError, match=diagnostic):
        PortedBackend.load(tmp_path)


def test_non_v41_and_malformed_json_are_rejected(tmp_path):
    config = model_variant(tmp_path)
    path = tmp_path / "config.json"
    config["architectures"] = ["LlamaForCausalLM"]
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(InputError, match="DeepseekV41ForCausalLM"):
        PortedBackend.load(tmp_path)
    path.write_text("{", encoding="utf-8")
    with pytest.raises(InputError, match="config.json"):
        PortedBackend.load(tmp_path)
