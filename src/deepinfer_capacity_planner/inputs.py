import math
from collections.abc import Mapping
from pathlib import Path

import yaml

from .domain import InputError, PlanInput

INT_MINIMA = {
    "ep": 1,
    "dp": 1,
    "cp": 1,
    "context_length": 1,
    "max_num_seqs": 1,
    "block_size": 1,
    "num_extra_experts": 0,
}
REAL_OPTIONS = ("hbm_gib", "gpu_memory_utilization", "state_slots_ratio")
PLAN_KEYS = frozenset(INT_MINIMA) | frozenset(REAL_OPTIONS)


def integer(value: object, name: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise InputError(f"{name} must be an integer >= {minimum}")
    return value


def positive_number(value: object, name: str, maximum: float = math.inf) -> float:
    try:
        number = float(value) if type(value) is float or type(value) is int else math.nan
    except OverflowError:
        number = math.inf
    if not math.isfinite(number) or not 0 < number <= maximum:
        upper = f" and <= {maximum:g}" if math.isfinite(maximum) else ""
        raise InputError(f"{name} must be finite and > 0{upper}")
    return number


def validate_values(values: Mapping[str, object]) -> dict[str, int | float]:
    validated: dict[str, int | float] = {}
    for name, value in values.items():
        if name in INT_MINIMA:
            validated[name] = integer(value, name, INT_MINIMA[name])
        elif name in REAL_OPTIONS:
            limit = 1 if name == "gpu_memory_utilization" else math.inf
            validated[name] = positive_number(value, name, limit)
        else:
            raise InputError(f"unsupported input field {name!r}")
    return validated


def parse_plan(values: Mapping[str, object]) -> PlanInput:
    for required in ("ep", "context_length", "hbm_gib"):
        if required not in values:
            raise InputError(f"{required} is required")
    validated = validate_values(values)
    ep = int(validated["ep"])
    cp = int(validated.get("cp", 1))
    if ep % cp:
        raise InputError("cp must divide ep")
    dp = int(validated.get("dp", ep // cp))
    if (dp * cp) % ep:
        raise InputError("dp * cp must be divisible by ep")
    plan = PlanInput(
        ep=ep,
        cp=cp,
        dp=dp,
        context_length=int(validated["context_length"]),
        hbm_gib=float(validated["hbm_gib"]),
        max_num_seqs=int(validated.get("max_num_seqs", PlanInput.max_num_seqs)),
        block_size=int(validated.get("block_size", PlanInput.block_size)),
        num_extra_experts=int(validated.get("num_extra_experts", PlanInput.num_extra_experts)),
        gpu_memory_utilization=float(
            validated.get("gpu_memory_utilization", PlanInput.gpu_memory_utilization)
        ),
        state_slots_ratio=float(validated.get("state_slots_ratio", PlanInput.state_slots_ratio)),
    )
    try:
        valid_slots = math.isfinite(plan.max_num_seqs * plan.state_slots_ratio)
    except OverflowError:
        valid_slots = False
    if not valid_slots:
        raise InputError("max_num_seqs * state_slots_ratio is outside the supported range")
    return plan


def mapping(value: object, label: str, allowed: frozenset[str]) -> dict:
    if not isinstance(value, dict):
        raise InputError(f"{label} must be a mapping")
    for key in value:
        if key not in allowed:
            raise InputError(f"{label}: unsupported key {key!r}")
    return value


def text_value(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise InputError(f"{label} must be a non-empty printable string")
    return value


class UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        # Reject ambiguous duplicate keys (including keys introduced by YAML merges).
        self.flatten_mapping(node)
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if type(key) is not str:
                raise InputError("YAML mapping keys must be strings")
            if key in seen:
                raise InputError(
                    f"duplicate YAML key {key!r} at line {key_node.start_mark.line + 1}"
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def read_yaml(path: Path) -> object:
    try:
        with path.open(encoding="utf-8") as file:
            return yaml.load(file, Loader=UniqueKeyLoader)
    except (OSError, UnicodeError, ValueError, RecursionError, yaml.YAMLError) as error:
        raise InputError(f"invalid YAML in {path}: {error}") from error


def compare_plans(path: Path, cli: Mapping[str, object]) -> tuple[tuple[str, PlanInput], ...]:
    root = mapping(read_yaml(path), "compare", frozenset({"defaults", "configs"}))
    defaults = mapping(root.get("defaults", {}), "compare defaults", PLAN_KEYS)
    try:
        validate_values(defaults)
    except InputError as error:
        raise InputError(f"compare defaults: {error}") from error
    configs = root.get("configs")
    if not isinstance(configs, list) or not configs:
        raise InputError("compare configs must be a non-empty list")

    plans = {}
    for index, raw in enumerate(configs):
        label = f"configs[{index}]"
        try:
            if isinstance(raw, dict) and "name" in raw:
                label = text_value(raw["name"], f"{label}.name")
            item = mapping(raw, label, PLAN_KEYS | {"name"})
            if "name" not in item:
                raise InputError("name is required")
            if label in plans:
                raise InputError("duplicate configuration name")
            overrides = {key: value for key, value in item.items() if key != "name"}
            plans[label] = parse_plan({**cli, **defaults, **overrides})
        except InputError as error:
            raise InputError(f"{label}: {error}") from error
    return tuple(plans.items())
