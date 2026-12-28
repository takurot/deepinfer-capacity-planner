"""Offline projection of DeepInfer 5537415's V4.1 configuration and cache arithmetic."""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .domain import InputError, PlanInput, WarningItem

ARCHITECTURE = "DeepseekV41ForCausalLM"
CACHE_ALIGNMENT = 128
LAYER_ALIGNMENT = 32
MAIN_FP4_BYTES = 512 // 2 + 512 // 16
SWA_FP8_BYTES = 512 + 512 // 32


@dataclass(frozen=True)
class Model:
    architecture: str
    model_id: str
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    vocab_size: int
    head_dim: int
    qk_rope_head_dim: int
    q_lora_rank: int
    o_lora_rank: int
    o_groups: int
    hc_mult: int
    hc_shifted: bool
    sliding_window: int
    index_topk: int
    index_head_dim: int
    index_n_heads: int
    num_experts_per_tok: int
    n_routed_experts: int
    n_shared_experts: int
    moe_intermediate_size: int
    tie_word_embeddings: bool
    dtype: str
    fp8: bool
    mxfp4: bool
    use_fp4_sparse_kv: bool
    compress_ratios: tuple[int, ...]
    kv_source_layer_ids: tuple[int, ...]
    index_source_layer_ids: tuple[int, ...]
    index_k_source_layer_ids: tuple[int, ...]
    num_nextn_predict_layers: int
    dflash_routed_experts: int | None
    n_prefill_layer: int
    engram_layer_ids: tuple[int, ...]
    engram_vocab_size: int
    engram_max_ngram_size: int
    engram_n_heads: int
    engram_head_dim: int
    vision_hidden_size: int
    vision_downsample_ratio: int


@dataclass(frozen=True)
class Exact:
    kv_block_bytes: int
    state_slot_bytes: int
    num_state_slots: int
    state_cache_bytes: int
    effective_num_extra_experts: int
    effective_dflash_extra_experts: int | None
    warnings: tuple[WarningItem, ...]


def _object(value: object, field: str) -> dict:
    if not isinstance(value, dict):
        raise InputError(f"{field} must be a JSON object")
    return value


def _integer(data: Mapping, field: str, minimum: int = 1, default: int | None = None) -> int:
    value = data.get(field, default)
    if type(value) is not int or value < minimum:
        raise InputError(f"{field} must be an integer >= {minimum}")
    return value


def _boolean(data: Mapping, field: str, default: bool | None = None) -> bool:
    value = data.get(field, default)
    if type(value) is not bool:
        raise InputError(f"{field} must be a boolean")
    return value


def _layer_ids(
    value: object, field: str, layers: int, *, allow_empty: bool = False
) -> tuple[int, ...]:
    if (
        not isinstance(value, list)
        or (not value and not allow_empty)
        or any(type(layer) is not int or not 0 <= layer < layers for layer in value)
    ):
        raise InputError(f"{field} must list layer indices between 0 and {layers - 1}")
    return tuple(sorted(set(value)))


def _layer_map(sources: tuple[int, ...], ratios: tuple[int, ...]) -> tuple[int, ...]:
    mapped = tuple(
        i if i < sources[0] else sources[bisect_right(sources, i) - 1] for i in range(len(ratios))
    )
    if any(ratios[i] != ratios[source] for i, source in enumerate(mapped)):
        raise InputError("sharing maps cannot join layers with different compression ratios")
    return mapped


def _sharing(text: dict, ratios: tuple[int, ...], boundary: int) -> tuple[tuple[int, ...], ...]:
    count = len(ratios)
    kv = _layer_ids(text.get("kv_source_layer_ids"), "kv_source_layer_ids", count)
    index = _layer_ids(text.get("index_source_layer_ids"), "index_source_layer_ids", count)
    index_k = _layer_ids(
        text.get("index_k_source_layer_ids", list(kv)), "index_k_source_layer_ids", count
    )
    kv_map, index_k_map, index_map = (
        _layer_map(sources, ratios) for sources in (kv, index_k, index)
    )
    if (
        any(kv_map[source] != kv_map[layer] for layer, source in enumerate(index_k_map))
        or any(index_k_map[source] != index_k_map[layer] for layer, source in enumerate(index_map))
        or (boundary < count and kv_map[boundary] != boundary)
    ):
        raise InputError(
            "sharing maps must satisfy index-topk ⊆ index-K ⊆ KV and split KV at the YoCo boundary"
        )
    return kv, index, index_k


def _ratios(text: dict, layers: int, nextn: int) -> tuple[tuple[int, ...], int]:
    raw = text.get("compress_ratios")
    if (
        not isinstance(raw, list)
        or len(raw) != layers + nextn
        or any(type(ratio) is not int or ratio not in (0, 1, 2) for ratio in raw)
        or 1 not in raw
        or not any(raw[:layers])
    ):
        raise InputError("compress_ratios must contain one C0/C1/C2 value per layer and include C1")
    return tuple(raw[:layers]), min(raw.index(1), layers)


def _dtype(hf: dict) -> tuple[str, bool]:
    dtype = hf.get("dtype")
    if dtype not in ("bfloat16", "float16", "float32"):
        raise InputError("dtype must be bfloat16, float16 or float32")
    if "quantization_config" not in hf:
        return dtype, False
    quant = _object(hf["quantization_config"], "quantization_config")
    expected = {
        "quant_method": "fp8",
        "expert_dtype": "fp4",
        "activation_scheme": "dynamic",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
    }
    for key, value in expected.items():
        if quant.get(key) != value:
            raise InputError(f"quantization_config.{key} must be {value!r}")
    return dtype, True


def _validate_geometry(text: dict) -> None:
    required = {
        "hidden_act": "silu",
        "attention_bias": False,
        "attention_dropout": 0,
        "num_key_value_heads": 1,
    }
    for key, value in required.items():
        if text.get(key) != value:
            raise InputError(f"{key} must be {value!r}")
    if text.get("head_dim") != 512 or not 0 < _integer(text, "qk_rope_head_dim") < 512:
        raise InputError("head_dim must be 512 and qk_rope_head_dim must be between 1 and 511")
    if _integer(text, "num_attention_heads") % _integer(text, "o_groups") != 0:
        raise InputError("num_attention_heads must be divisible by o_groups")
    if _integer(text, "num_experts_per_tok") > _integer(text, "n_routed_experts"):
        raise InputError("num_experts_per_tok cannot exceed n_routed_experts")


def _load_model(hf: dict, name: str) -> Model:
    if hf.get("architectures") != [ARCHITECTURE] or hf.get("model_type") != "deepseek_v41":
        raise InputError(f"config.json must describe {ARCHITECTURE} with model_type deepseek_v41")
    text = _object(hf.get("text_config"), "text_config")
    vision = _object(hf.get("vision_config"), "vision_config")
    _validate_geometry(text)
    dtype, quantized = _dtype(hf)
    layers = _integer(text, "num_hidden_layers")
    nextn = _integer(text, "num_nextn_predict_layers", 0, 0)
    ratios, boundary = _ratios(text, layers, nextn)
    kv, index, index_k = _sharing(text, ratios, boundary)
    engram_ids = _layer_ids(
        text.get("engram_layer_ids", []), "engram_layer_ids", layers, allow_empty=True
    )

    return Model(
        architecture=ARCHITECTURE,
        model_id=name,
        hidden_size=_integer(text, "hidden_size"),
        num_hidden_layers=layers,
        num_attention_heads=_integer(text, "num_attention_heads"),
        vocab_size=_integer(text, "vocab_size"),
        head_dim=_integer(text, "head_dim"),
        qk_rope_head_dim=_integer(text, "qk_rope_head_dim"),
        q_lora_rank=_integer(text, "q_lora_rank"),
        o_lora_rank=_integer(text, "o_lora_rank"),
        o_groups=_integer(text, "o_groups"),
        hc_mult=_integer(text, "hc_mult"),
        hc_shifted=_boolean(text, "hc_shifted", True),
        sliding_window=_integer(text, "sliding_window", 0),
        index_topk=_integer(text, "index_topk", 0),
        index_head_dim=_integer(text, "index_head_dim"),
        index_n_heads=_integer(text, "index_n_heads"),
        num_experts_per_tok=_integer(text, "num_experts_per_tok"),
        n_routed_experts=_integer(text, "n_routed_experts"),
        n_shared_experts=_integer(text, "n_shared_experts", 0),
        moe_intermediate_size=_integer(text, "moe_intermediate_size"),
        tie_word_embeddings=_boolean(text, "tie_word_embeddings"),
        dtype=dtype,
        fp8=quantized,
        mxfp4=quantized,
        use_fp4_sparse_kv=_boolean(text, "use_fp4_sparse_kv", True),
        compress_ratios=ratios,
        kv_source_layer_ids=kv,
        index_source_layer_ids=index,
        index_k_source_layer_ids=index_k,
        num_nextn_predict_layers=nextn,
        dflash_routed_experts=_integer(text, "dspark_n_routed_experts") if nextn else None,
        n_prefill_layer=boundary,
        engram_layer_ids=engram_ids,
        engram_vocab_size=_integer(text, "engram_vocab_size") if engram_ids else 0,
        engram_max_ngram_size=_integer(text, "engram_max_ngram_size", 2) if engram_ids else 0,
        engram_n_heads=_integer(text, "engram_n_heads") if engram_ids else 0,
        engram_head_dim=_integer(text, "engram_head_dim") if engram_ids else 0,
        vision_hidden_size=_integer(vision, "hidden_size"),
        vision_downsample_ratio=_integer(vision, "downsample_ratio"),
    )


def _align(size: int, alignment: int) -> int:
    return (size + alignment - 1) // alignment * alignment


def _owner_ids(sources: tuple[int, ...]) -> frozenset[int]:
    return frozenset(range(sources[0])).union(sources)


def _redundant_experts(routed: int, extra: int, ep: int) -> int:
    return extra + (-(routed + extra) % ep)


class PortedBackend:
    """Cache calculations use only this model and explicit, invocation-local inputs."""

    def __init__(self, model: Model) -> None:
        self.model = model
        self._kv_block = lru_cache(maxsize=256)(self._compute_kv_block)
        self._state = lru_cache(maxsize=256)(self._compute_state)
        self._main_owners = _owner_ids(model.kv_source_layer_ids)
        self._index_owners = _owner_ids(model.index_k_source_layer_ids)

    @classmethod
    def load(cls, model_path: Path) -> PortedBackend:
        config_path = model_path / "config.json"
        try:
            hf = json.loads(config_path.read_text(encoding="utf-8"))
            model = _load_model(_object(hf, "config.json"), model_path.absolute().name)
        except InputError as exc:
            raise InputError(f"{config_path}: {exc}") from exc
        except (OSError, ValueError, RecursionError) as exc:
            raise InputError(f"cannot load {config_path}: {exc}") from exc
        return cls(model)

    def _compute_kv_block(self, block_size: int) -> int:
        main_bytes = MAIN_FP4_BYTES if self.model.use_fp4_sparse_kv else SWA_FP8_BYTES
        index_dim = self.model.index_head_dim
        index_bytes = index_dim // 2 + index_dim // 32
        total = 0
        for layer, ratio in enumerate(self.model.compress_ratios):
            if ratio:
                tokens = block_size // ratio
                if layer in self._main_owners:
                    total += _align(tokens * main_bytes, LAYER_ALIGNMENT)
                if self.model.index_topk and layer in self._index_owners:
                    total += _align(tokens * index_bytes, LAYER_ALIGNMENT)
        return _align(total, math.lcm(CACHE_ALIGNMENT, main_bytes))

    def _compute_state(self, max_num_seqs: int, ratio: float) -> tuple[int, int]:
        # For the backbone-only estimate, speculative decoding and extra persisted
        # rings are disabled. The runtime still reserves one rollback token.
        window = self.model.sliding_window
        swa = _align((window + 1) * SWA_FP8_BYTES, LAYER_ALIGNMENT) if window else 0
        state = sum(
            compress_ratio * 2 * self.model.head_dim * 4
            for layer, compress_ratio in enumerate(self.model.compress_ratios)
            if compress_ratio > 1 and layer in self._main_owners
        )
        # The HF indexer reuses the main compressor (use_kproj=True).
        size = _align(
            self.model.num_hidden_layers * swa + state, math.lcm(LAYER_ALIGNMENT, SWA_FP8_BYTES)
        )
        try:
            slots = int(max_num_seqs * ratio) + 1
        except OverflowError as exc:
            raise InputError(
                "max_num_seqs * state_slots_ratio exceeds DeepInfer's numeric range"
            ) from exc
        return slots, size

    def exact(self, inputs: PlanInput) -> Exact:
        block = self._kv_block(inputs.block_size)
        if not block:
            raise InputError("block_size yields no KV bytes for this model's compression ratios")
        slots, slot_bytes = self._state(inputs.max_num_seqs, inputs.state_slots_ratio)
        dflash = self.model.dflash_routed_experts
        warnings = (
            (WarningItem("dflash_excluded", "DFlash memory is excluded from this estimate."),)
            if dflash is not None
            else ()
        ) + (
            (
                WarningItem(
                    "yoco_excluded", "YoCo-specific memory changes are excluded from this estimate."
                ),
            )
            if self.model.n_prefill_layer < self.model.num_hidden_layers
            else ()
        )
        return Exact(
            kv_block_bytes=block,
            state_slot_bytes=slot_bytes,
            num_state_slots=slots,
            state_cache_bytes=slots * slot_bytes,
            effective_num_extra_experts=_redundant_experts(
                self.model.n_routed_experts, inputs.num_extra_experts, inputs.ep
            ),
            effective_dflash_extra_experts=_redundant_experts(
                dflash, inputs.num_extra_experts, inputs.ep
            )
            if dflash is not None
            else None,
            warnings=warnings,
        )
