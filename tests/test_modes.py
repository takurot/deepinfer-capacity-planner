import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import pytest

from deepinfer_capacity_planner.cli import main
from deepinfer_capacity_planner.domain import (
    GIB,
    CompareResult,
    MetricValue,
    SingleResult,
    WarningItem,
)
from deepinfer_capacity_planner.formatting import render, render_warnings

MODEL = Path(__file__).parent / "fixtures" / "v41"
SINGLE = ["--ep", "4", "--context-length", "1024", "--hbm-gib", "192"]


@pytest.fixture
def compare_file(tmp_path):
    path = tmp_path / "compare.yaml"
    path.write_text(
        "defaults: {ep: 4, hbm_gib: 192, context_length: 1024}\n"
        "configs:\n  - {name: first}\n"
        "  - {name: 'mirror | CP', cp: 2, context_length: 2048}\n"
    )
    return path


def test_render_dflash_and_escape_compare_heading():
    metrics = {
        "effective_num_extra_experts": MetricValue.exact(4, "count", "source"),
        "effective_dflash_extra_experts": MetricValue.exact(8, "count", "source"),
        "weights_bytes_per_rank": MetricValue.approx((GIB, 2 * GIB), "bytes", "source"),
    }
    single = SingleResult({"num_extra_experts": 2}, metrics, (WarningItem("test", "message"),))
    assert "2 -> 4" in render(single, "table")
    assert "2 -&#62; 8" in render(single, "markdown")
    assert "1.00 GiB" in render(single, "table")
    assert "message" in render_warnings(single)
    output = render(
        CompareResult((("a | b", single), ("![link](https://example.com)", single))), "markdown"
    )
    assert "a &#124; b" in output
    assert "&#33;&#91;link&#93;" in output


def test_json_contract_and_oom(capsys):
    args = ["--model", str(MODEL), *SINGLE[:-1], "0.0001", "--format", "json"]
    assert main(args) == 0
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["schema_version"] == "0.1"
    assert result["mode"] == "single"
    assert result["metrics"]["usable_kv_blocks"]["high"] == 0
    assert result["metrics"]["concurrent_sequences_per_rank"]["high"] == 0
    for metric in result["metrics"].values():
        if metric["kind"] == "exact":
            assert metric["low"] == metric["high"] == metric["value"]
        else:
            assert metric["low"] <= metric["high"]
            assert metric["value"] is None
    assert all(warning["message"] in err for warning in result["warnings"])
    assert {warning["code"] for warning in result["warnings"]} >= {"uncalibrated", "oom_certain"}


@pytest.mark.parametrize("format", ["table", "markdown", "json"])
def test_compare_resolves_precedence(compare_file, format, capsys):
    assert (
        main(
            [
                "--model",
                str(MODEL),
                "--ep",
                "8",
                "--context-length",
                "4096",
                "--compare",
                str(compare_file),
                "--format",
                format,
            ]
        )
        == 0
    )
    out, _ = capsys.readouterr()
    assert "first" in out and "mirror " in out
    if format == "json":
        results = json.loads(out)["results"]
        first, second = (entry["inputs"] for entry in results)
        assert (first["ep"], first["context_length"], second["context_length"], second["dp"]) == (
            4,
            1024,
            2048,
            2,
        )


@pytest.mark.parametrize(
    "data, message",
    [
        ("configs: []", "configs"),
        ("configs: [{name: a}, {name: a}]", "a"),
        ("configs: [{name: a}, {name: broken, model: other}]", "broken"),
        ("configs: [{name: a}, {name: broken, cp: 3}]", "broken"),
        ("configs: [", "YAML"),
        ("configs: [{name: a, ep: 4, ep: 8}]", "duplicate"),
    ],
)
def test_compare_invalid_input_fails_before_output(compare_file, data, message, capsys):
    compare_file.write_text(data)
    assert main(["--model", str(MODEL), *SINGLE, "--compare", str(compare_file)]) == 2
    out, err = capsys.readouterr()
    assert not out
    assert message in err


def test_calibration_self_consistency_and_compare(compare_file, tmp_path, capsys):
    path = tmp_path / "cal.yaml"
    path.write_text(
        "measured: {peak_allocated_memory_gib: 12, num_gpu_blocks: 2234172}\n"
        f"baseline: {{model: {MODEL.name}, ep: 4, context_length: 1024, max_num_seqs: 256, hbm_gib: 192}}\n"
    )
    before = {item: item.read_bytes() for item in tmp_path.iterdir()}
    assert (
        main(
            [
                "--model",
                str(MODEL),
                "--compare",
                str(compare_file),
                "--calibration",
                str(path),
                "--format",
                "json",
            ]
        )
        == 0
    )
    out, err = capsys.readouterr()
    first, second = json.loads(out)["results"]
    activation = first["metrics"]["activation_bytes_per_rank"]
    blocks = first["metrics"]["usable_kv_blocks"]
    assert activation["source"] == "calibration"
    assert (activation["low"], activation["high"]) == (2_122_582_864, 2_594_267_945)
    assert blocks["low"] <= 2_234_172 <= blocks["high"]
    assert not any(w["code"] == "calibration_block_mismatch" for w in first["warnings"])
    scaled = second["metrics"]["activation_bytes_per_rank"]
    assert (scaled["low"], scaled["high"]) == (2_053_088_888, 2_509_330_864)
    assert "uncalibrated" not in err
    assert any(w["code"] == "calibration_extrapolation" for w in second["warnings"])
    assert {item: item.read_bytes() for item in tmp_path.iterdir()} == before


@pytest.mark.parametrize(
    "yaml",
    [
        "{}",
        "[",
        "measured: {}",
        "measured: {peak_allocated_memory_gib: 0.01}\n"
        "baseline: {model: somewhere, ep: 4, context_length: 1024, max_num_seqs: 256, hbm_gib: 192}",
    ],
)
def test_calibration_errors_fail_fast(compare_file, tmp_path, yaml, capsys):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml)
    assert (
        main(["--model", str(MODEL), "--compare", str(compare_file), "--calibration", str(path)])
        == 2
    )
    assert capsys.readouterr().out == ""


def test_performance(tmp_path, capsys):
    start = perf_counter()
    assert main(["--model", str(MODEL), *SINGLE]) == 0
    assert perf_counter() - start <= 5
    capsys.readouterr()
    path = tmp_path / "perf.yaml"
    path.write_text("configs:\n" + "".join(f"  - {{name: config-{i}}}\n" for i in range(101)))
    start = perf_counter()
    assert main(["--model", str(MODEL), *SINGLE, "--compare", str(path)]) == 0
    assert perf_counter() - start <= 10


def test_installed_entrypoint_without_network():
    guarded_main = """
import socket
import sys
from importlib.metadata import entry_points

def blocked(*args, **kwargs):
    raise RuntimeError("network access attempted")

socket.socket.connect = blocked
socket.getaddrinfo = blocked
entry_point, = entry_points(group="console_scripts", name="deepinfer-capacity-planner")
status = entry_point.load()()
assert "torch" not in sys.modules
assert "deepinfer" not in sys.modules
sys.exit(status)
"""
    run = subprocess.run(
        [sys.executable, "-c", guarded_main, "--model", str(MODEL), *SINGLE, "--format", "json"],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    assert json.loads(run.stdout)["inputs"]["backend"] == "ported"


def test_compare_reports_invalid_model_dependent_layout(tmp_path, compare_file, capsys):
    config = json.loads((MODEL / "config.json").read_text())
    config["text_config"]["compress_ratios"] = [0, 2, 2, 2, 2, 1]
    (tmp_path / "config.json").write_text(json.dumps(config))
    compare_file.write_text("configs: [{name: valid}, {name: invalid-block, block_size: 1}]\n")
    assert main(["--model", str(tmp_path), *SINGLE, "--compare", str(compare_file)]) == 2
    out, err = capsys.readouterr()
    assert not out
    assert "invalid-block: block_size" in err


def test_calibration_warns_when_measured_blocks_are_outside_baseline(tmp_path, capsys):
    path = tmp_path / "cal.yaml"
    path.write_text(
        "measured: {peak_allocated_memory_gib: 12, num_gpu_blocks: 0}\n"
        f"baseline: {{model: {MODEL.name}, ep: 4, context_length: 1024, max_num_seqs: 256, hbm_gib: 192}}\n"
    )
    assert (
        main(["--model", str(MODEL), *SINGLE, "--format", "json", "--calibration", str(path)]) == 0
    )
    out, err = capsys.readouterr()
    warnings = {item["code"]: item["message"] for item in json.loads(out)["warnings"]}
    assert warnings["calibration_block_mismatch"] in err
    assert "calibration_extrapolation" not in warnings
