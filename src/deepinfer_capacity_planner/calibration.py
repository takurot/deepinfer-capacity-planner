import math
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from .backend import PortedBackend
from .domain import GIB, InputError, PlanInput, WarningCode, WarningItem
from .estimates import activation_reference, capacity, weights
from .inputs import PLAN_KEYS, integer, mapping, parse_plan, positive_number, read_yaml, text_value

BASELINE_REQUIRED = ("model", "ep", "context_length", "max_num_seqs", "hbm_gib")


@dataclass(frozen=True)
class Calibration:
    model_id: str
    baseline: PlanInput
    activation_per_reference_byte: Fraction
    warnings: tuple[WarningItem, ...]

    def for_plan(
        self,
        model_id: str,
        inputs: PlanInput,
        reference: int,
    ) -> tuple[tuple[int, int], tuple[WarningItem, ...]]:
        fields = tuple(
            name
            for name in (
                "ep",
                "dp",
                "cp",
                "hbm_gib",
                "block_size",
                "num_extra_experts",
                "gpu_memory_utilization",
                "state_slots_ratio",
            )
            if getattr(self.baseline, name) != getattr(inputs, name)
        )
        doubled = tuple(
            name
            for name in ("max_num_seqs", "context_length")
            if max(getattr(self.baseline, name), getattr(inputs, name))
            >= 2 * min(getattr(self.baseline, name), getattr(inputs, name))
        )
        mismatches = (*(("model",) if self.model_id != model_id else ()), *fields, *doubled)
        if not mismatches:
            return _band(self.activation_per_reference_byte * reference), self.warnings
        warning = WarningItem(
            WarningCode.CALIBRATION_EXTRAPOLATION,
            f"calibration baseline differs in {', '.join(mismatches)}; estimated range may extrapolate",
        )
        return _band(self.activation_per_reference_byte * reference), (*self.warnings, warning)


def _band(center: Fraction) -> tuple[int, int]:
    return math.floor(center * Fraction(9, 10)), math.ceil(center * Fraction(11, 10))


def load_calibration(path: Path, backend: PortedBackend) -> Calibration:
    root = mapping(read_yaml(path), "calibration", frozenset({"measured", "baseline"}))
    measured = mapping(
        root.get("measured"), "measured", frozenset({"peak_allocated_memory_gib", "num_gpu_blocks"})
    )
    baseline = mapping(root.get("baseline"), "baseline", PLAN_KEYS | {"model"})
    for field in BASELINE_REQUIRED:
        if field not in baseline:
            raise InputError(f"calibration baseline.{field} is required")
    model_id = text_value(baseline["model"], "baseline.model")
    plan = parse_plan({key: value for key, value in baseline.items() if key != "model"})
    peak = positive_number(
        measured.get("peak_allocated_memory_gib"), "measured.peak_allocated_memory_gib"
    )
    observed = (
        integer(measured["num_gpu_blocks"], "measured.num_gpu_blocks", 0)
        if "num_gpu_blocks" in measured
        else None
    )

    exact = backend.exact(plan)
    weight_band = weights(backend.model, plan, exact)
    center = Fraction(Decimal(str(peak))) * GIB - Fraction(sum(weight_band), 2)
    if center <= 0:
        raise InputError(
            "calibration activation is <= 0; measured peak must exceed estimated baseline weights"
        )

    warnings: tuple[WarningItem, ...] = ()
    if observed is not None:
        (low, high), _, _ = capacity(plan, exact, weight_band, _band(center))
        if not low <= observed <= high:
            warnings = (
                WarningItem(
                    WarningCode.CALIBRATION_BLOCK_MISMATCH,
                    f"calibration baseline measured {observed:,} KV blocks, outside estimated {low:,} - {high:,}",
                ),
            )
    return Calibration(model_id, plan, center / activation_reference(backend.model, plan), warnings)
