from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from fractions import Fraction
from typing import Literal

GIB = 2**30
DEFAULT_MAX_NUM_SEQS = 256
DEFAULT_BLOCK_SIZE = 128


class InputError(ValueError):
    """An argument or input file violates the planner's input contract."""


class WarningCode(StrEnum):
    UNCALIBRATED = "uncalibrated"
    CALIBRATION_EXTRAPOLATION = "calibration_extrapolation"
    CALIBRATION_BLOCK_MISMATCH = "calibration_block_mismatch"


@dataclass(frozen=True)
class PlanInput:
    ep: int
    dp: int
    cp: int
    context_length: int
    hbm_gib: float
    max_num_seqs: int = DEFAULT_MAX_NUM_SEQS
    block_size: int = DEFAULT_BLOCK_SIZE
    num_extra_experts: int = 0
    gpu_memory_utilization: float = 0.9
    state_slots_ratio: float = 1.2

    @property
    def hbm_bytes(self) -> int:
        return int(Fraction(Decimal(str(self.hbm_gib))) * GIB)


@dataclass(frozen=True)
class MetricValue:
    value: int | None
    low: int
    high: int
    unit: str
    kind: Literal["exact", "approx"]
    source: str

    @classmethod
    def exact(cls, value: int, unit: str, source: str) -> "MetricValue":
        return cls(value, value, value, unit, "exact", source)

    @classmethod
    def approx(cls, band: tuple[int, int], unit: str, source: str) -> "MetricValue":
        return cls(None, *band, unit, "approx", source)


@dataclass(frozen=True)
class WarningItem:
    code: str
    message: str


@dataclass(frozen=True)
class SingleResult:
    inputs: Mapping[str, str | int | float]
    metrics: Mapping[str, MetricValue]
    warnings: tuple[WarningItem, ...] = ()


@dataclass(frozen=True)
class CompareResult:
    results: tuple[tuple[str, SingleResult], ...]
