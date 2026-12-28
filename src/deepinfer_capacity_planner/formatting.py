import json
from collections.abc import Sequence
from dataclasses import asdict
from fractions import Fraction

from .domain import CompareResult, MetricValue, SingleResult

LABELS = {
    "effective_num_extra_experts": "num_extra_experts (backbone)",
    "effective_dflash_extra_experts": "num_extra_experts (DFlash)",
    "kv_block_bytes": "KV cache block",
    "state_slot_bytes": "state cache per slot",
    "num_state_slots": "state slots",
    "state_cache_bytes": "state cache total",
    "weights_bytes_per_rank": "weights/rank",
    "activation_bytes_per_rank": "activation+graph+workspace",
    "usable_kv_blocks": "usable KV blocks",
    "concurrent_sequences_per_rank": "concurrent sequences/DP rank",
}


def _human(value: int, unit: str) -> str:
    if unit != "bytes":
        return f"{value:,}"
    for power, symbol in ((30, "GiB"), (20, "MiB"), (10, "KiB")):
        if value >= 2**power:
            hundredths = round(Fraction(value * 100, 2**power))
            return f"{hundredths // 100:,}.{hundredths % 100:02d} {symbol}"
    return f"{value:,} B"


def _value(key: str, metric: MetricValue, result: SingleResult) -> str:
    if key in ("effective_num_extra_experts", "effective_dflash_extra_experts"):
        requested = result.inputs["num_extra_experts"]
        return f"{requested:,} -> {metric.value:,}"
    if metric.kind == "approx":
        return f"{_human(metric.low, metric.unit)} - {_human(metric.high, metric.unit)}"
    return _human(metric.low, metric.unit)


def _label(key: str, result: SingleResult) -> str:
    label = LABELS[key]
    if key == "kv_block_bytes":
        label += f" (block_size={result.inputs['block_size']})"
    if key == "concurrent_sequences_per_rank":
        label += f" @{result.inputs['context_length']} tokens"
    return label


def _escape(text: str) -> str:
    # Render table content as literal text, including configuration names.
    entities = str.maketrans({character: f"&#{ord(character)};" for character in r"&<>|\`[]!*_~"})
    return text.translate(entities)


def _grid(headers: tuple[str, ...], rows: Sequence[tuple[str, ...]], markdown: bool) -> str:
    if markdown:

        def line(columns: tuple[str, ...]) -> str:
            return "| " + " | ".join(_escape(column) for column in columns) + " |"

        separator = "| " + " | ".join("---" for _ in headers) + " |"
        return "\n".join((line(headers), separator, *(line(row) for row in rows)))
    widths = tuple(max(map(len, column)) for column in zip(headers, *rows))
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip()
        for row in (headers, *rows)
    )


def _payload(result: SingleResult) -> dict:
    return {
        "inputs": dict(result.inputs),
        "metrics": {key: asdict(metric) for key, metric in result.metrics.items()},
        "warnings": [asdict(warning) for warning in result.warnings],
    }


def render(result: SingleResult | CompareResult, output_format: str) -> str:
    if output_format == "json":
        if isinstance(result, SingleResult):
            payload = {"mode": "single", **_payload(result)}
        else:
            payload = {
                "mode": "compare",
                "warnings": [
                    {"name": name, **asdict(warning)}
                    for name, single in result.results
                    for warning in single.warnings
                ],
                "results": [{"name": name, **_payload(single)} for name, single in result.results],
            }
        return json.dumps({"schema_version": "0.1", **payload}, ensure_ascii=False, allow_nan=False)
    if isinstance(result, SingleResult):
        if output_format == "markdown":
            rows = [
                (_label(key, result), metric.kind, _value(key, metric, result), metric.source)
                for key, metric in result.metrics.items()
            ]
            return _grid(("項目", "精度", "値", "根拠"), rows, markdown=True)
        return "\n".join(
            f"[{metric.kind}] {_label(key, result)}: {_value(key, metric, result)}"
            for key, metric in result.metrics.items()
        )

    compare_rows: list[tuple[str, ...]] = []
    for key, label in LABELS.items():
        first_metric = next((r.metrics[key] for _, r in result.results if key in r.metrics), None)
        if first_metric is None:
            continue
        values = tuple(
            _value(key, single.metrics[key], single) if key in single.metrics else "—"
            for _, single in result.results
        )
        compare_rows.append((f"[{first_metric.kind}] {label}", *values))
        if key == "kv_block_bytes":
            compare_rows.append(
                ("block_size (tokens)", *(str(r.inputs["block_size"]) for _, r in result.results))
            )
        if key == "concurrent_sequences_per_rank":
            compare_rows.append(
                (
                    "context_length (tokens)",
                    *(str(r.inputs["context_length"]) for _, r in result.results),
                )
            )
    headers = ("項目", *(name for name, _ in result.results))
    return _grid(headers, compare_rows, markdown=output_format == "markdown")


def render_warnings(result: SingleResult | CompareResult) -> str:
    if isinstance(result, SingleResult):
        return "\n".join(f"WARNING: {warning.message}" for warning in result.warnings)
    return "\n".join(
        f"WARNING: [{name}] {warning.message}"
        for name, single in result.results
        for warning in single.warnings
    )
