import argparse
import sys
from dataclasses import asdict
from pathlib import Path

from .backend import Exact, PortedBackend
from .calibration import Calibration, load_calibration
from .domain import (
    CompareResult,
    InputError,
    MetricValue,
    PlanInput,
    SingleResult,
    WarningCode,
    WarningItem,
)
from .estimates import activation, activation_reference, capacity, weights
from .formatting import render, render_warnings
from .inputs import INT_MINIMA, REAL_OPTIONS, compare_plans, parse_plan, validate_values


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Estimate DeepInfer GPU capacity using a local DeepSeek-V4.1 config.json.",
        allow_abbrev=False,
    )
    parser.add_argument("--model", type=Path, required=True, help="local model directory")
    for name in INT_MINIMA:
        parser.add_argument(f"--{name.replace('_', '-')}", type=int)
    for name in REAL_OPTIONS:
        parser.add_argument(f"--{name.replace('_', '-')}", type=float)
    parser.add_argument(
        "--calibration", type=Path, help="YAML file containing baseline measurements"
    )
    parser.add_argument("--compare", type=Path, help="YAML file listing configurations to compare")
    parser.add_argument("--format", choices=("table", "json", "markdown"), default="table")
    return parser


def _calculate(
    backend: PortedBackend,
    inputs: PlanInput,
    exact: Exact,
    calibration: Calibration | None,
) -> SingleResult:
    model = backend.model
    weight_band = weights(model, inputs, exact)
    act_warnings: tuple[WarningItem, ...]
    if calibration is None:
        act_band = activation(model, inputs, exact)
        source = "provisional_v0.1"
        act_warnings = (
            WarningItem(
                WarningCode.UNCALIBRATED,
                "approx values are not measured. Calibrate with --calibration from a real run.",
            ),
        )
    else:
        source = "calibration"
        act_band, act_warnings = calibration.for_plan(
            model.model_id,
            inputs,
            activation_reference(model, inputs),
        )

    blocks, concurrency, capacity_warnings = capacity(inputs, exact, weight_band, act_band)
    metrics = {
        "effective_num_extra_experts": MetricValue.exact(
            exact.effective_num_extra_experts, "count", "resolve_num_extra_experts"
        ),
        "kv_block_bytes": MetricValue.exact(
            exact.kv_block_bytes, "bytes", "CacheEngine.get_cache_block_size"
        ),
        "state_slot_bytes": MetricValue.exact(
            exact.state_slot_bytes, "bytes", "CacheEngine.get_state_shape"
        ),
        "num_state_slots": MetricValue.exact(exact.num_state_slots, "count", "get_num_state_slots"),
        "state_cache_bytes": MetricValue.exact(
            exact.state_cache_bytes, "bytes", "CacheEngine.get_state_shape"
        ),
        "weights_bytes_per_rank": MetricValue.approx(weight_band, "bytes", "Appendix A"),
        "activation_bytes_per_rank": MetricValue.approx(act_band, "bytes", source),
        "usable_kv_blocks": MetricValue.approx(blocks, "blocks", "profile_num_available_blocks"),
        "concurrent_sequences_per_rank": MetricValue.approx(concurrency, "sequences", "FR-7"),
    }
    if exact.effective_dflash_extra_experts is not None:
        metrics = {
            **metrics,
            "effective_dflash_extra_experts": MetricValue.exact(
                exact.effective_dflash_extra_experts, "count", "resolve_num_extra_experts"
            ),
        }
    return SingleResult(
        {"model": model.model_id, "backend": "ported", **asdict(inputs)},
        metrics,
        (*exact.warnings, *act_warnings, *capacity_warnings),
    )


def run(args: argparse.Namespace) -> SingleResult | CompareResult:
    values = validate_values(
        {
            key: value
            for key, value in vars(args).items()
            if key in (*INT_MINIMA, *REAL_OPTIONS) and value is not None
        }
    )
    plans = compare_plans(args.compare, values) if args.compare else (("", parse_plan(values)),)
    backend = PortedBackend.load(args.model)
    resolved = []
    for name, plan in plans:
        try:
            exact = backend.exact(plan)
        except InputError as error:
            if not args.compare:
                raise
            raise InputError(f"{name}: {error}") from error
        resolved.append((name, plan, exact))

    calibration = load_calibration(args.calibration, backend) if args.calibration else None
    results = tuple(
        (name, _calculate(backend, plan, exact, calibration)) for name, plan, exact in resolved
    )
    return CompareResult(results) if args.compare else results[0][1]


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exit:
        return exit.code if isinstance(exit.code, int) else int(exit.code is not None)

    try:
        result = run(args)
        output = render(result, args.format)
        warnings = render_warnings(result)
    except InputError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    except Exception as error:
        print(f"ERROR: planner failed ({type(error).__name__})", file=sys.stderr)
        return 1

    if warnings:
        print(warnings, file=sys.stderr)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
