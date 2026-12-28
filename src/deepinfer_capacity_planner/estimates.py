from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING

from .domain import GIB, PlanInput, WarningItem

if TYPE_CHECKING:
    from .backend import Exact, Model


def _ceil_div(numerator: int, denominator: int) -> int:
    return -(-numerator // denominator)


def _linear_bytes(rows: int, cols: int, width: int, fp8: bool, scale_rows: int = 32) -> int:
    if fp8:
        return rows * cols + _ceil_div(rows, scale_rows) * _ceil_div(cols, 32)
    return rows * cols * width


def _expert_bytes(rows: int, cols: int, model: Model, width: int) -> int:
    if model.mxfp4:
        return rows * (_ceil_div(cols, 2) + _ceil_div(cols, 32))
    return _linear_bytes(rows, cols, width, model.fp8)


def _vision_bytes(model: Model, width: int) -> int:
    # V4.1 ViT dimensions are fixed in vision_encoder/vit.py.
    dim, depth, patch, intermediate, heads = 1024, 32, 14, 2816, 16
    patch_embedding = dim * (3 * patch**2 + 1)
    layer = 4 * dim**2 + 6 * dim + 3 * dim * intermediate
    rope_bytes = (4096 * (dim // heads // 2) + dim // heads // 4) * 4
    projector_input = model.vision_hidden_size * model.vision_downsample_ratio**2
    projector = (projector_input + model.hidden_size + 2) * model.hidden_size
    return (patch_embedding + depth * layer + dim + projector) * width + rope_bytes


def _attention_bytes(model: Model, width: int) -> int:
    h, q, d = model.hidden_size, model.q_lora_rank, model.head_dim
    heads = model.num_attention_heads
    o = model.o_groups * model.o_lora_rank
    group_dim = heads // model.o_groups * d

    common = (
        _linear_bytes(q, h, width, model.fp8)
        + _linear_bytes(heads * d, q, width, model.fp8)
        + _linear_bytes(d, h, width, model.fp8)
        + _linear_bytes(h, o, width, model.fp8)
        + (q + d) * width
        + heads * 4
    ) * model.num_hidden_layers

    compressed = {index for index, ratio in enumerate(model.compress_ratios) if ratio}
    sparse = compressed if model.index_topk else set()
    fused = model.num_hidden_layers - len(compressed - sparse) if heads in (64, 128) else 0
    # The fused NVIDIA path expands Wv scale rows to one scale per output row.
    wv = fused * _linear_bytes(o, group_dim, width, model.fp8, scale_rows=1) + (
        model.num_hidden_layers - fused
    ) * _linear_bytes(o, group_dim, width, model.fp8)
    compressor = sum(
        (model.compress_ratios[index] * d * h + d) * width
        for index in compressed.intersection(model.kv_source_layer_ids)
    )
    index_module = len(sparse.intersection(model.index_source_layer_ids)) * (
        _linear_bytes(model.index_n_heads * model.index_head_dim, q, width, model.fp8)
        + model.index_n_heads * h * width
    )
    index_k = len(sparse.intersection(model.index_k_source_layer_ids)) * (
        model.index_head_dim * (d + 1) * width
    )
    return common + wv + compressor + index_module + index_k


def _mlp_bytes(model: Model, inputs: PlanInput, exact: Exact, width: int) -> int:
    h, i = model.hidden_size, model.moe_intermediate_size
    physical_experts = model.n_routed_experts + exact.effective_num_extra_experts
    experts = (physical_experts // inputs.ep) * (
        _expert_bytes(2 * i, h, model, width) + _expert_bytes(h, i, model, width)
    )
    shared_dim = i * model.n_shared_experts
    shared = _linear_bytes(2 * shared_dim, h, width, model.fp8) + _linear_bytes(
        h, shared_dim, width, model.fp8
    )
    gate = model.n_routed_experts * (h * width + 8)
    return (experts + shared + gate) * model.num_hidden_layers


def weights(model: Model, inputs: PlanInput, exact: Exact) -> tuple[int, int]:
    """Estimate resident backbone weight storage using the pinned tensor inventory."""
    width = 4 if model.dtype == "float32" else 2
    h, m = model.hidden_size, model.hc_mult
    hc_channels = m * (m + 2)
    layer_norms = 2 * h * width + 2 * (hc_channels * (1 + m * h) + 3) * 4
    hc_head = 0 if model.hc_shifted else (m + m * m * h + 1) * 4
    # Two independent backbone vocabulary matrices, final norm and image special tokens.
    embedding_and_head = (2 * model.vocab_size + 1 + 6) * h * width
    engram = 0
    if model.engram_layer_ids:
        engram_dim = (
            (model.engram_max_ngram_size - 1) * model.engram_n_heads * model.engram_head_dim
        )
        engram = len(model.engram_layer_ids) * (
            _linear_bytes(h * (m + 1), engram_dim, width, model.fp8) + 2 * m * h * width
        )
    resident = (
        embedding_and_head
        + _vision_bytes(model, width)
        + _attention_bytes(model, width)
        + layer_norms * model.num_hidden_layers
        + hc_head
        + _mlp_bytes(model, inputs, exact, width)
        + engram
    )
    return resident * 99 // 100, _ceil_div(resident * 103, 100)


def activation_reference(model: Model, inputs: PlanInput) -> int:
    """Return the structural byte estimate used to scale a measured baseline."""
    length, seqs, cp = inputs.context_length, inputs.max_num_seqs, inputs.cp
    # The 6 token/sequence floor proxies DeepInfer's profiling batch budget.
    tokens = _ceil_div(max(min(length, 32768), 4096, seqs * 6), cp)
    runtime = (6 + 3 * (inputs.ep > 1) + (cp > 1)) * GIB // 4
    rope = 2 * (length + 16) * model.qk_rope_head_dim * 4
    gathered_kv = (length + seqs * model.sliding_window + tokens) * model.head_dim * 2

    h, m = model.hidden_size, model.hc_mult
    trunk_per_token = 2 * m * h + (m * m + 2 * m) * 4 + 11 * h
    if cp > 1:
        trunk_per_token += 6400 * cp
    attention = tokens * model.num_attention_heads * model.head_dim * 3
    index = 0
    if model.index_topk and any(model.compress_ratios):
        row_bytes = 2 * length
        rows = min(tokens, 8192, max(8, (10 * GIB // row_bytes) // 8 * 8))
        index = rows * row_bytes + tokens * model.index_topk * 4

    return runtime + rope + gathered_kv + tokens * trunk_per_token + max(attention, index)


def activation(model: Model, inputs: PlanInput, _exact: Exact) -> tuple[int, int]:
    reference = activation_reference(model, inputs)
    return reference * 3 // 4, _ceil_div(reference * 29, 20)


def _blocks_per_sequence(inputs: PlanInput) -> int:
    # Mirror-CP replicates the block table. Compressed KV shares the logical
    # blocks and SWA occupies the separately reserved per-sequence state.
    return _ceil_div(inputs.context_length, inputs.block_size)


def capacity(
    inputs: PlanInput,
    exact: Exact,
    weights_band: tuple[int, int],
    activation_band: tuple[int, int],
) -> tuple[tuple[int, int], tuple[int, int], tuple[WarningItem, ...]]:
    budget = int(inputs.hbm_bytes * Fraction(str(inputs.gpu_memory_utilization)))
    headroom = budget - 2 * exact.state_cache_bytes
    available = (
        headroom - weights_band[1] - activation_band[1],
        headroom - weights_band[0] - activation_band[0],
    )

    warnings: tuple[WarningItem, ...] = ()
    if available[0] <= 0:
        certain = available[1] <= 0
        bound = available[1] if certain else available[0]
        hundredths = (-bound * 100 + GIB // 2) // GIB
        deficit = f"{hundredths // 100}.{hundredths % 100:02d} GiB"
        warning = WarningItem(
            "oom_certain" if certain else "oom_possible",
            f"KV cache budget is exhausted in the {'best' if certain else 'worst'} case "
            f"(shortfall: {deficit}).",
        )
        warnings = (warning,)

    block_pair = (
        max(0, available[0] // (2 * exact.kv_block_bytes) * 2),
        max(0, available[1] // (2 * exact.kv_block_bytes) * 2),
    )
    per_seq = _blocks_per_sequence(inputs)
    sequence_pair = (
        min(inputs.max_num_seqs, block_pair[0] // per_seq),
        min(inputs.max_num_seqs, block_pair[1] // per_seq),
    )
    return block_pair, sequence_pair, warnings
