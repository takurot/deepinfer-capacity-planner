# DeepInfer の GPU 実測データ採取

[Issue #9](https://github.com/takurot/deepinfer-capacity-planner/issues/9) 用の手順。対象は DeepInfer `553741557a57df44a46fb3ab72b6aafeaf945337` とローカルの DeepSeek-V4.1-Flash チェックポイント。GPU 実行と照合は未実施。比較基準は [仕様書の AC-1〜AC-3 と付録 A](SPEC.md)。

## 1. 計測条件

- DeepInfer がサポートする NVIDIA SM100 GPU（B200 など）の専用ノードまたはコンテナを使う。事前に `nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv` で GPU 型と総 HBM が構成に適合することを確認する。以下の例は同じ GPU 型・容量の全デバイスが CUDA 番号 `0` から連続して見える単一ノード用。本体の `examples/_config.py` は rank ごとに可視デバイスを書き換える。
- 固定コミットのビルド要件は Linux、GCC 13 以上、Python 3.12、CUDA 13。NVIDIA 用拡張を含む DeepInfer の実行環境と、重み、トークナイザー、必要な Engram 資産を含むローカルモデルを用意する。既に稼働している環境の起動手順やモデルは変更せず、別の DeepInfer 作業ツリーを使う。
- 基準構成とホールドアウトでモデル、GPU、EP・DP・CP、ブロックサイズ、冗長 expert の下限、HBM 使用率、state slot 比率、prefill トークン予算をそろえる。両構成で `context_length` と `max_num_seqs` の比をそれぞれ `1/2` より大きく `2` 未満とし、どちらかを変える。
- 付録 C の条件に合わせ、DFlash と YoCo の prefill truncation を無効にする。モデル設定が保持する backbone 内の KV 共有は有効のままにする。

## 2. 整数値の計測ログを追加する

DeepInfer の専用作業ツリーで次を一度実行する。通常の起動ログは表示単位で丸められるため、ゴールデンには `GPU_REFERENCE` の整数値を使う。この計測用の変更は DeepInfer にコミットする必要がない。

```bash
test "$(git rev-parse HEAD)" = 553741557a57df44a46fb3ab72b6aafeaf945337 || exit 1
test -z "$(git status --porcelain -- deepinfer/worker/base.py)" || exit 1
python - <<'PY'
from pathlib import Path

path = Path("deepinfer/worker/base.py")
source = path.read_text()

def replace(old, new):
    global source
    if source.count(old) != 1:
        raise SystemExit(f"unexpected source at anchor {old!r}")
    source = source.replace(old, new, 1)

replace("import gc\n", "import gc\nimport json\n")
replace(
    "        self.model_runner.load_model(skip_load)\n",
    """        cuda_before = torch.cuda.memory_allocated()
        self.model_runner.load_model(skip_load)
        cuda_after = torch.cuda.memory_allocated()
        logger.info("GPU_REFERENCE %s", json.dumps({
            "phase": "load_model", "rank": dist.get_rank(),
            "cuda_allocated_before_bytes": cuda_before,
            "cuda_allocated_after_bytes": cuda_after,
        }))
""",
)
replace(
    "        state_size = math.prod(CacheEngine.get_state_shape(self.model_runner.model.cfg, self.model_config.max_num_seqs))\n",
    """        cfg = self.model_runner.model.cfg
        max_num_seqs = self.model_config.max_num_seqs
        state_shape = CacheEngine.get_state_shape(cfg, max_num_seqs)
        state_size = math.prod(state_shape)
""",
)
replace(
    "        self.cache_config.num_gpu_blocks = num_gpu_blocks\n",
    """        self.cache_config.num_gpu_blocks = num_gpu_blocks
        block_size = self.cache_config.block_size
        backbone = cfg | {"attn_module_list": cfg.attn_module_list[:cfg.num_hidden_layers + 1]}
        backbone_kv_block_bytes = CacheEngine.get_cache_block_size(block_size, backbone)
        backbone_state_shape = CacheEngine.get_state_shape(backbone, max_num_seqs)
        # Restore the runtime layout class fields updated by the shape-only calls.
        CacheEngine.get_state_shape(cfg, max_num_seqs)
        logger.info("GPU_REFERENCE %s", json.dumps({
            "phase": "profile", "rank": dist.get_rank(),
            "gpu_model": torch.cuda.get_device_name(),
            "total_gpu_bytes": total_gpu_memory,
            "block_size": block_size,
            "kv_block_bytes": cache_block_size,
            "state_shape": state_shape,
            "backbone_kv_block_bytes": backbone_kv_block_bytes,
            "backbone_state_shape": backbone_state_shape,
            "peak_torch_bytes": peak_torch_allocated_memory,
            "non_torch_bytes": non_torch_allocated_memory,
            "peak_allocated_bytes": peak_allocated_memory,
            "num_gpu_blocks": num_gpu_blocks,
            "num_extra_experts": cfg.moe.n_redundant_experts,
            "dflash_num_extra_experts": cfg.dflash_cfg.moe.n_redundant_experts,
        }))
""",
)
compile(source, str(path), "exec")
path.write_text(source)
PY
```

計測を追加したのは `deepinfer/worker/base.py` の `load_model` と `profile_num_available_blocks`。実行時レイアウトは元の設定と実際の割り当てから取得する。DFlash の実行を無効にしても固定コミットのキャッシュ算術は設定の attention リスト全体を読むため、DFlash レイヤーを除いた backbone の shape も併記する。backbone 算術はプロファイルとブロック数決定の完了後に実行する。実効 expert 数の出典は `examples/benchmark.py` が `result_jsonl` に使う `moe.n_redundant_experts` と同じ。

## 3. 基準構成とホールドアウトを起動する

シェルで `MODEL_DIR` にローカルチェックポイントの絶対パス、`EP` に使用する物理 GPU 数を設定する。必要に応じて長さ、シーケンス数、`BATCH_TOKENS` を容量に合わせて調整する。全構成で共有する設定は同じ値を維持する。起動時のプロファイルで計測できるため、推論ベンチマークは不要。

```bash
set -euo pipefail
: "${MODEL_DIR:?set the local checkpoint directory}"
: "${EP:?set the number of dedicated GPUs}"
test -f "$MODEL_DIR/config.json"
umask 077
mkdir -p "$HOME/.cache"
capture="$(mktemp -d "$HOME/.cache/deepinfer-gpu-reference.XXXXXXXX")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DEEPINFER_ACCELERATOR=nvidia
export RANK=0 WORLD_SIZE=1 MASTER_ADDR=127.0.0.1
export MASTER_PORT="${MASTER_PORT:-23333}" DEVICE_OFFSET=0
export DEEPINFER_USE_NEXTN_DECODE=0 DEEPINFER_MAX_BACKTRACKING_TOKENS=1
export DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=off DEEPINFER_PREFILL_STORE_EXTRA_STATE=0
export DEEPINFER_ZERO_OVERHEAD_SCHEDULING=0 DEEPINFER_ENFORCE_EAGER=1
export DEEPINFER_ENABLE_MEMORY_TRACING=0 DEEPINFER_PROFILE_HTTP_ENABLE=0
export DEEPINFER_ENGRAM_FORCE_GPU_STORAGE=0
export DEEPINFER_NUM_STATE_SLOTS_RATIO=1.2 DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS=1
export MODEL_DIR EP CP=1 BATCH_TOKENS=32768 HBM_UTILIZATION=0.90
export BASE_CONTEXT=65536 BASE_SEQS=128 HOLDOUT_CONTEXT=98304 HOLDOUT_SEQS=192
export PYTHONPATH="$PWD/examples:$PWD${PYTHONPATH:+:$PYTHONPATH}"

cat > "$capture/startup.py" <<'PY'
import os

from _config import create_llm
from _launch import launch_dp


def run(dp_size, dp_rank):
    llm = create_llm(
        os.environ["MODEL_DIR"], dp_rank,
        ep_size=int(os.environ["EP"]), cp_size=int(os.environ["CP"]),
        data_parallel_size=dp_size,
        max_model_len=int(os.environ["CONTEXT_LENGTH"]),
        max_num_seqs=int(os.environ["MAX_NUM_SEQS"]),
        max_num_batched_tokens=int(os.environ["BATCH_TOKENS"]),
        gpu_memory_utilization=float(os.environ["HBM_UTILIZATION"]),
        tokens_per_block=128,
        lookahead_tokens=0,
    )
    llm.close()


if __name__ == "__main__":
    ep, cp = int(os.environ["EP"]), int(os.environ["CP"])
    assert ep > 0 and cp > 0 and ep % cp == 0
    launch_dp(run, dp_size=ep // cp)
PY

printf 'Capture directory: %s\n' "$capture"
CONTEXT_LENGTH="$BASE_CONTEXT" MAX_NUM_SEQS="$BASE_SEQS" python -u "$capture/startup.py" > "$capture/baseline.log" 2>&1
CONTEXT_LENGTH="$HOLDOUT_CONTEXT" MAX_NUM_SEQS="$HOLDOUT_SEQS" python -u "$capture/startup.py" > "$capture/holdout.log" 2>&1
```

## 4. ゴールデン候補の抽出と照合

```bash
python - "$capture" "$EP" "$MODEL_DIR/config.json" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

capture, ranks, config_path = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
cases = {
    "baseline": (int(os.environ["BASE_CONTEXT"]), int(os.environ["BASE_SEQS"])),
    "holdout": (int(os.environ["HOLDOUT_CONTEXT"]), int(os.environ["HOLDOUT_SEQS"])),
}
if cases["baseline"] == cases["holdout"]:
    raise SystemExit("holdout must differ from baseline")
if any(not 0.5 < holdout / baseline < 2 for baseline, holdout in zip(*cases.values())):
    raise SystemExit("holdout must stay within the twofold boundaries")

common = {
    "ep": ranks, "cp": int(os.environ["CP"]), "dp": ranks // int(os.environ["CP"]),
    "gpu_memory_utilization": float(os.environ["HBM_UTILIZATION"]),
    "state_slots_ratio": float(os.environ["DEEPINFER_NUM_STATE_SLOTS_RATIO"]),
    "num_extra_experts": int(os.environ["DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS"]),
}
comparison = {"configs": []}
for name, (context_length, max_num_seqs) in cases.items():
    records = {"load_model": {}, "profile": {}}
    for line in (capture / f"{name}.log").read_text().splitlines():
        if "GPU_REFERENCE " not in line:
            continue
        record = json.loads(line.split("GPU_REFERENCE ", 1)[1])
        phase, rank = record.pop("phase"), record.pop("rank")
        if rank in records[phase]:
            raise SystemExit(f"{name}: duplicate {phase} rank {rank}")
        records[phase][rank] = record
    for phase, by_rank in records.items():
        if set(by_rank) != set(range(ranks)):
            raise SystemExit(f"{name}: incomplete {phase} rank records")
    profile = records["profile"]
    for field in ("total_gpu_bytes", "gpu_model", "num_gpu_blocks", "backbone_kv_block_bytes",
                  "backbone_state_shape", "num_extra_experts", "dflash_num_extra_experts"):
        if any(run[field] != profile[0][field] for run in profile.values()):
            raise SystemExit(f"{name}: rank mismatch in {field}")
    reference = profile[0]
    config = {
        **common, "context_length": context_length, "max_num_seqs": max_num_seqs,
        "block_size": reference["block_size"], "hbm_gib": reference["total_gpu_bytes"] / 2**30,
    }
    comparison["configs"].append({"name": name, **config})
    payload = {
        "config_sha256": config_hash, "inputs": config,
        "max_num_batched_tokens": int(os.environ["BATCH_TOKENS"]), **records,
    }
    (capture / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")
    if name == "baseline":
        peak_bytes = sum(row["peak_allocated_bytes"] for row in profile.values()) / ranks
        calibration = {
            "measured": {
                "peak_allocated_memory_gib": peak_bytes / 2**30,
                "num_gpu_blocks": reference["num_gpu_blocks"],
            },
            "baseline": {"model": config_path.parent.name, **config},
        }
        (capture / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
(capture / "compare.json").write_text(json.dumps(comparison, indent=2) + "\n")
PY

deepinfer-capacity-planner --model "$MODEL_DIR" --compare "$capture/compare.json" \
    --calibration "$capture/calibration.json" --format json > "$capture/planner.json"
```

1. 基準とホールドアウトのそれぞれで、planner の JSON 出力と `backbone_kv_block_bytes`、`backbone_state_shape`（slot 数、slot あたり bytes）、その積、両方の実効 expert 数を比較する。実行時の `kv_block_bytes` と `state_shape` も保存し、backbone と差がある場合は差を記録する。
2. `cuda_allocated_after_bytes - cuda_allocated_before_bytes` を各ランクで求めて付録 A の重み区間と照合する。差分は checkpoint ロードからランタイムへの変換完了までに増えた PyTorch 使用量で、その間に確保され PyTorch が計上したバッファも含む。付録 A の静的照合で集計外とした領域や、PyTorch が計上しない DeepEP の領域は、プロファイルの `non_torch_bytes` と併せて確認する。区間外の場合は両者の計上範囲を確認してから台帳や係数の変更を判断する。
3. `calibration.json` は基準構成のみから作った FR-8 の YAML 入力で、CLI は JSON 形式の YAML も受け入れる。`measured.peak_allocated_memory_gib` に基準のランク平均 `peak_allocated_bytes / 2**30`、`measured.num_gpu_blocks` に全ランク共通の最終ブロック数を設定する。`baseline.hbm_gib` は `total_gpu_bytes / 2**30`、`baseline.model` はフィクスチャとして使うモデルディレクトリ名とする。残りの入力には実際の起動値を使う。
4. 同じ補正値を使った `planner.json` で、両構成の実測ブロック数が `usable_kv_blocks.low` と `usable_kv_blocks.high` に収まるか確認する。収まらない結果も記録する。外挿警告の確認では別途、基準から 2 倍以上離れた長さを CLI に入力する。

コミット候補は最小の `config.json`、整数値の記録、DeepInfer の完全なコミット ID、モデル識別子とリビジョン、測定時の GPU 型・ソフトウェア版、構成値、そして比較結果。最小化した設定でも同じ計算結果になることを確認し、絶対パスや環境固有の参照を設定内から取り除く。作業ログにはローカルパスや起動時の環境情報が含まれうるため、共有用のデータは上の JSON の項目と必要なメタデータを選んで作る。重み、トークナイザー、trace、環境変数のダンプは手元で管理する。
