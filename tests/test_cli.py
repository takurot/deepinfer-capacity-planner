import json
from pathlib import Path

import pytest

from deepinfer_capacity_planner import cli
from deepinfer_capacity_planner.domain import GIB, MetricValue
from deepinfer_capacity_planner.inputs import parse_plan


@pytest.mark.parametrize(
    "option, value",
    [
        ("ep", 0),
        ("dp", -1),
        ("cp", 3),
        ("dp", 3),
        ("context_length", True),
        ("max_num_seqs", 0),
        ("block_size", 0),
        ("num_extra_experts", -1),
        ("hbm_gib", float("nan")),
        ("hbm_gib", float("inf")),
        ("hbm_gib", 0),
        ("gpu_memory_utilization", 1.1),
        ("state_slots_ratio", 0),
    ],
)
def test_invalid_inputs(option, value):
    with pytest.raises(ValueError, match=option if option != "dp" else "dp"):
        parse_plan({"ep": 4, "context_length": 1024, "hbm_gib": 80, option: value})


def test_defaults_use_effective_cp():
    plan = parse_plan({"ep": 8, "cp": 2, "context_length": 1024, "hbm_gib": 1.5})
    assert (plan.dp, plan.hbm_bytes, plan.max_num_seqs, plan.block_size) == (
        4,
        3 * GIB // 2,
        256,
        128,
    )


@pytest.mark.parametrize("tail", [[], ["--format", "xml"], ["--ep", "many"]])
def test_cli_errors_leave_stdout_empty(tail, capsys):
    assert cli.main(["--model", "missing", *tail]) == 2
    assert capsys.readouterr().out == ""


def test_load_failures_are_input_errors(tmp_path, capsys):
    config = tmp_path / "config.json"
    args = ["--model", str(tmp_path), "--ep", "4", "--context-length", "512", "--hbm-gib", "80"]
    for data in (None, "{broken", json.dumps({"model_type": "other"})):
        if data is not None:
            config.write_text(data)
        assert cli.main(args) == 2
        result = capsys.readouterr()
        assert not result.out
        assert "config" in result.err


def test_unexpected_failure_maps_to_one(monkeypatch, capsys):
    def fail(*args):
        raise RuntimeError("details")

    monkeypatch.setattr(cli, "run", fail)
    assert cli.main(["--model", str(Path.cwd())]) == 1
    result = capsys.readouterr()
    assert not result.out
    assert "RuntimeError" in result.err


def test_metric_invariants():
    assert MetricValue.exact(42, "bytes", "fixture").value == 42
    approximate = MetricValue.approx((40, 42), "bytes", "fixture")
    assert (approximate.low, approximate.high, approximate.value) == (40, 42, None)
