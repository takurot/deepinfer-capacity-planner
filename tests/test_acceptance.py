import json
import os
import socket
import subprocess
import sys
from html import unescape
from pathlib import Path

import pytest

MODEL = Path(__file__).parent / "fixtures" / "v41"
ENTRY_POINT = Path(sys.executable).with_name(
    "deepinfer-capacity-planner.exe" if os.name == "nt" else "deepinfer-capacity-planner"
)
SINGLE = ("--ep", "4", "--context-length", "1024", "--hbm-gib", "192")

# Source-executed CPU reference values from SPEC Appendix C for the synthetic model.
EXACT_METRICS = {
    "kv_block_bytes": (77_184, "bytes"),
    "state_slot_bytes": (349_536, "bytes"),
    "num_state_slots": (308, "count"),
    "state_cache_bytes": (107_657_088, "bytes"),
    "effective_num_extra_experts": (64, "count"),
    "effective_dflash_extra_experts": (32, "count"),
}
APPROX_UNITS = {
    "weights_bytes_per_rank": "bytes",
    "activation_bytes_per_rank": "bytes",
    "usable_kv_blocks": "blocks",
    "concurrent_sequences_per_rank": "sequences",
}


def run_cli(*args: str, model: Path = MODEL) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(ENTRY_POINT), "--model", str(model), *args],
        text=True,
        capture_output=True,
        encoding="utf-8",
        timeout=5,
    )


def result_json(run: subprocess.CompletedProcess[str]) -> dict:
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    assert "WARNING:" not in run.stdout
    assert result["schema_version"] == "0.1"
    for warning in result["warnings"]:
        assert warning["message"] in run.stderr
    return result


def test_ac1_ac2_ac6_cpu_reference_and_json_contract():
    data = result_json(
        run_cli(
            "--ep",
            "64",
            "--cp",
            "2",
            "--context-length",
            "131072",
            "--hbm-gib",
            "192",
            "--num-extra-experts",
            "1",
            "--format",
            "json",
        )
    )
    assert set(data) == {"schema_version", "mode", "inputs", "metrics", "warnings"}
    assert data["mode"] == "single"
    assert data["inputs"]["backend"] == "ported"
    assert data["inputs"]["dp"] == 32
    assert {item["code"] for item in data["warnings"]} == {
        "dflash_excluded",
        "yoco_excluded",
        "uncalibrated",
    }
    metrics = data["metrics"]
    assert set(metrics) == EXACT_METRICS.keys() | APPROX_UNITS.keys()
    for metric in metrics.values():
        assert set(metric) == {"value", "low", "high", "unit", "kind", "source"}
        assert type(metric["low"]) is int and type(metric["high"]) is int
        assert metric["source"]
    for name, (value, unit) in EXACT_METRICS.items():
        metric = metrics[name]
        assert metric["kind"] == "exact"
        assert metric["low"] == metric["high"] == metric["value"] == value
        assert type(metric["value"]) is int
        assert metric["unit"] == unit
    for name, unit in APPROX_UNITS.items():
        metric = metrics[name]
        assert metric["kind"] == "approx"
        assert 0 <= metric["low"] <= metric["high"]
        assert metric["value"] is None
        assert metric["unit"] == unit


def test_ac3_calibration_with_synthetic_baseline_and_holdout(tmp_path):
    # Synthetic peak inputs exercise FR-8; GPU observations are tracked in Issue #9.
    calibration = tmp_path / "calibration.yaml"
    calibration.write_text(
        "measured: {peak_allocated_memory_gib: 12, num_gpu_blocks: 2234172}\n"
        "baseline: {model: v41, ep: 4, context_length: 1024, max_num_seqs: 256, hbm_gib: 192}\n",
        encoding="utf-8",
    )
    comparison = tmp_path / "comparison.yaml"
    comparison.write_text(
        "configs:\n"
        "  - {name: baseline}\n"
        "  - {name: holdout, context_length: 1536, max_num_seqs: 320}\n"
        "  - {name: extrapolate, context_length: 2048}\n",
        encoding="utf-8",
    )
    files_before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    run = run_cli(
        *SINGLE,
        "--calibration",
        str(calibration),
        "--compare",
        str(comparison),
        "--format",
        "json",
    )
    data = result_json(run)
    baseline, holdout, extrapolate = data["results"]
    assert [case["name"] for case in data["results"]] == ["baseline", "holdout", "extrapolate"]
    # Independently apply FR-7 using a distinct hypothetical holdout peak of 12.05 GiB.
    gib = 2**30
    holdout_state = 385 * EXACT_METRICS["state_slot_bytes"][0]
    remaining = 192 * gib * 9 // 10 - (12 * gib + gib // 20) - 2 * holdout_state
    holdout_blocks = remaining // (2 * EXACT_METRICS["kv_block_bytes"][0]) * 2
    for case, reference_count in [(baseline, 2_234_172), (holdout, holdout_blocks)]:
        metric = case["metrics"]["usable_kv_blocks"]
        assert metric["low"] <= reference_count <= metric["high"]
        assert case["metrics"]["activation_bytes_per_rank"]["source"] == "calibration"
        assert not any(w["code"].startswith("calibration_") for w in case["warnings"])
    assert (
        baseline["metrics"]["activation_bytes_per_rank"]
        != holdout["metrics"]["activation_bytes_per_rank"]
    )
    warning = next(w for w in extrapolate["warnings"] if w["code"] == "calibration_extrapolation")
    assert "context_length" in warning["message"]
    assert f"[extrapolate] {warning['message']}" in run.stderr
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == files_before


@pytest.mark.parametrize(
    ("options", "diagnostic"),
    [
        (("--ep", "0"), "ep"),
        (("--cp", "3"), "cp must divide ep"),
        (("--hbm-gib", "nan"), "hbm_gib"),
        (("--format", "xml"), "invalid choice"),
    ],
)
def test_ac4_invalid_input(options, diagnostic):
    run = run_cli(*SINGLE, *options)
    assert run.returncode == 2
    assert not run.stdout
    assert diagnostic in run.stderr


def test_ac4_compare_failure_does_not_print_earlier_results(tmp_path):
    compare = tmp_path / "invalid.yaml"
    compare.write_text("configs: [{name: valid}, {name: rejected, cp: 3}]\n", encoding="utf-8")
    run = run_cli(*SINGLE, "--format", "json", "--compare", str(compare))
    assert run.returncode == 2
    assert run.stdout == ""
    assert "rejected: cp must divide ep" in run.stderr


def test_ac5_installed_console_script_with_only_local_config(tmp_path):
    if parent := os.environ.get("PLANNER_TEST_PARENT_NETNS"):
        assert os.readlink("/proc/self/ns/net") != parent
        assert {name for _, name in socket.if_nameindex()} == {"lo"}
        assert os.geteuid() != 0
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
        assert not list(Path("/dev").glob("nvidia*"))
        assert not Path("/dev/kfd").exists()

    model = tmp_path / "standalone"
    model.mkdir()
    (model / "config.json").write_bytes((MODEL / "config.json").read_bytes())
    data = result_json(run_cli(*SINGLE, "--format", "json", model=model))
    assert data["inputs"]["model"] == "standalone"


@pytest.mark.parametrize("output_format", ["table", "json", "markdown"])
def test_ac7_compare_formats(output_format, tmp_path):
    compare = tmp_path / "compare.yaml"
    compare.write_text("configs: [{name: baseline}, {name: mirror, cp: 2}]\n", encoding="utf-8")
    run = run_cli(*SINGLE, "--compare", str(compare), "--format", output_format)
    assert run.returncode == 0, run.stderr
    if output_format == "json":
        data = result_json(run)
        assert data["mode"] == "compare"
        assert [item["name"] for item in data["results"]] == ["baseline", "mirror"]
        assert [item["inputs"]["dp"] for item in data["results"]] == [4, 2]
    else:
        header = run.stdout.splitlines()[0]
        assert header.index("baseline") < header.index("mirror")
        assert ("| baseline | mirror |" in header) == (output_format == "markdown")
        assert "[exact] KV cache block" in unescape(run.stdout)
        assert "[approx] usable KV blocks" in unescape(run.stdout)


def test_ac8_guaranteed_oom_exits_successfully_with_zero_capacity():
    run = run_cli(*SINGLE, "--hbm-gib", "0.0001", "--format", "json")
    data = result_json(run)
    for name in ("usable_kv_blocks", "concurrent_sequences_per_rank"):
        assert data["metrics"][name]["low"] == data["metrics"][name]["high"] == 0
    assert "oom_certain" in {item["code"] for item in data["warnings"]}
    assert "shortfall:" in run.stderr and "GiB" in run.stderr
