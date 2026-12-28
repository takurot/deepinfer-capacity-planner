# 機能仕様書: deepinfer-capacity-planner

- 版: 0.3
- 対象: DeepInfer [`5537415`](https://github.com/deepseek-ai/DeepInfer/tree/553741557a57df44a46fb3ab72b6aafeaf945337)、モデルは DeepSeek-V4.1-Flash 系
- 以下で `file:line` と書く箇所は、すべて DeepInfer リポジトリ内のパスを指す。

## 1. 目的

DeepInfer で推論をデプロイする運用者が、GPU を確保して起動する前に、次の問いに数値で答えられるようにする。

- 「この HBM 容量と並列構成、コンテキスト長で、KV cache は何ブロック確保でき、長文リクエストを同時に何本さばけるか」

現状、この値は GPU 上で起動して `profile_num_available_blocks`（`deepinfer/worker/base.py:211-268`）のログを読むまでわからない。手がかりは `doc/inference_deployment_qa.md` の経験則しかない。

## 2. スコープ

### 対象

- KV cache・state cache のサイズを、DeepInfer 本体と同じ算術で厳密に計算する。
- 重みメモリ、活性化・CUDA Graph・ワークスペースメモリを近似で見積もる。
- 確保できる KV ブロック数と 1 DP ランクあたりの同時実行数を、幅を持たせて推定する。
- 複数構成を並べて比較する。

### 対象外

- 活性化メモリの厳密な予測。本体はダミーの forward を流して実測しており（`deepinfer/worker/model_runner.py:444-511`）、閉じた式は存在しない。
- Ascend（NPU）固有のメモリモデル。v0.1 の近似係数は NVIDIA GPU を前提とし、他のアクセラレータでは `--calibration` による実機補正で対応する。
- DeepSeek-V4.1 系以外のアーキテクチャ。
- DFlash や YoCo を有効にしたときのメモリ増分。v0.1 では FR-2 の冗長エキスパート数の丸めのみ対応し、メモリ計算では警告を出して除外する。

## 3. 用語

| 用語 | 意味 |
|---|---|
| KV ブロック（`block`） | KV cache の割り当て単位。`block_size` は 1 ブロックが圧縮前に表すトークン数 |
| state slot | V4.1 の state cache の 1 シーケンス分。個数は `int(max_num_seqs * ratio) + 1` |
| `cfg` | `config.json` を読み込んで得るモデル設定オブジェクト |
| `state_size` | 1 ランクあたりの state cache 合計サイズ（bytes） |
| 厳密値 | DeepInfer 本体の関数、または本体と同一の算術（対象コミット `5537415` の同一条件の算術を CPU 上の回帰テストで照合）で得た値 |
| 近似値 | 本ツール独自の推定式で得た値。必ず幅（`low` / `high`）で示す |

## 4. 入力

| 引数 | 必須 | 既定 | 説明 |
|---|---|---|---|
| `--model PATH` | ✓ | なし | ローカルの HF モデルディレクトリ。直下の `config.json` のみを読み、重みは読まない |
| `--ep`, `--dp`, `--cp` | ✓* / 任意 / 任意 | なし / `ep // cp` / `1` | 並列設定。`cp` は `ep` を割り切れること |
| `--context-length` | ✓* | なし | `max_model_len` に相当（トークン数） |
| `--max-num-seqs` | 任意 | `256` | 1 DP ランクあたりの同時シーケンス上限 |
| `--block-size` | 任意 | `128` | 1 KV ブロックあたりのトークン数。DeepInfer 本体で起動できる値は `128`。他の値はレイアウト算術上の比較用 |
| `--num-extra-experts` | 任意 | `0` | `DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS` に相当。下限値として扱う |
| `--hbm-gib` | ✓* | なし | GPU 1 枚あたりの HBM 容量（GiB、`1 GiB = 2^30 bytes`） |
| `--gpu-memory-utilization` | 任意 | `0.9` | `LLM(...)` の既定値に合わせる |
| `--state-slots-ratio` | 任意 | `1.2` | `DEEPINFER_NUM_STATE_SLOTS_RATIO` |
| `--calibration FILE` | 任意 | なし | 実機ログから得た補正用 YAML ファイル（FR-8） |
| `--format` | 任意 | `table` | `table` / `json` / `markdown` |
| `--compare FILE` | 任意 | なし | 複数構成を列挙した比較用 YAML ファイル（FR-9） |

### `--compare` 指定時の必須条件と優先順位

`✓*` の付いた引数（`--ep`, `--context-length`, `--hbm-gib`）は、単一実行時は必須とする。`--compare FILE` を指定した場合は CLI では任意とし、各構成ごとに次の優先順位で値を解決する。

1. 比較用 YAML の `configs[i]` の値
2. 比較用 YAML の `defaults` の値
3. CLI 引数の値
4. 既定値

`--model` は比較モードでも CLI で必須とし、全構成で同一の `cfg` を共有する。解決後に必須項目が欠けている構成が 1 つでもあれば、終了コード 2 で失敗する。

### 単位の規約

- バイト数とカウントは整数で保持する。GiB 入力はバイトへ切り下げ、使用率の積は切り下げる。推定区間は下限を切り下げ、上限を切り上げる。
- `table` と `markdown` の表示には 2 進接頭辞（`KiB` / `MiB` / `GiB`）を使う。
- `json` の数値は整形せず生の値（`bytes` / `count` / `blocks` / `sequences`）で出力し、`unit` フィールドを付与する。

### 入力の検証

次の条件に 1 つでも違反した場合、計算処理に入る前に原因を `stderr` に出力し、終了コード 2 で終了する。

- `--model` のディレクトリまたは直下の `config.json` が存在しない、JSON としてパースできない、または DeepSeek-V4.1 系以外のアーキテクチャである。
- 整数パラメータが範囲外である（`ep >= 1`、`dp >= 1`、`cp >= 1`、`context_length >= 1`、`max_num_seqs >= 1`、`block_size >= 1`、`num_extra_experts >= 0`）。
- 浮動小数パラメータが非有限値（`NaN` / `Inf`）または範囲外である（`hbm_gib > 0`、`0 < gpu_memory_utilization <= 1`、`state_slots_ratio > 0`）。
- `ep % cp != 0` または `(dp * cp) % ep != 0` である。後者は本体の並列構成の条件（`deepinfer/config.py:164-181`）。
- 指定したブロックサイズで圧縮 KV ブロックの合計バイト数が 0 になる。
- `--format` が `table` / `json` / `markdown` のいずれでもない。
- `--calibration` または `--compare` のファイルが存在しない、YAML としてパースできない、必須キーが欠落している、または値が上記制約に違反している（`--compare` で `configs` が 0 件、または `name` が重複している場合も含む）。

## 5. 出力

### 共通ルール

- 計算結果はすべて `stdout` に出力する。
- すべての警告（未キャリブレーション、キャリブレーション乖離、DFlash/YoCo 除外、OOM 不足など）は `stderr` に出力する。
- `--format json` の場合、`stdout` は常に単一の妥当な JSON ドキュメントのみとし、同じ警告をトップレベルの `warnings` 配列にも含める。

### 5.1 テーブル出力（既定）

リポジトリの合成設定を使った出力例を次に示す。

```sh
uv run --locked deepinfer-capacity-planner \
  --model tests/fixtures/v41 --ep 64 --context-length 131072 \
  --hbm-gib 192 --num-extra-experts 1
```

`stdout` に計算結果を出力する。

```text
[exact] num_extra_experts (backbone): 1 -> 64
[exact] KV cache block (block_size=128): 75.38 KiB
[exact] state cache per slot: 341.34 KiB
[exact] state slots: 308
[exact] state cache total: 102.67 MiB
[approx] weights/rank: 4.51 GiB - 4.70 GiB
[approx] activation+graph+workspace: 6.35 GiB - 12.28 GiB
[approx] usable KV blocks: 2,164,904 - 2,249,938
[approx] concurrent sequences/DP rank @131072 tokens: 256 - 256
[exact] num_extra_experts (DFlash): 1 -> 32
```

`stderr` に警告を出力する。

```text
WARNING: DFlash memory is excluded from this estimate.
WARNING: YoCo-specific memory changes are excluded from this estimate.
WARNING: approx values are not measured. Calibrate with --calibration from a real run.
```

比較モードでは項目を行、構成名（`configs[i].name`）を列とした表を出力する。

### 5.2 JSON 出力

同じ例に `--format json` を指定すると、次のデータを出力する。

```json
{
  "schema_version": "0.1",
  "mode": "single",
  "inputs": {"model": "v41", "backend": "ported", "ep": 64, "dp": 64, "cp": 1, "context_length": 131072, "hbm_gib": 192.0, "max_num_seqs": 256, "block_size": 128, "num_extra_experts": 1, "gpu_memory_utilization": 0.9, "state_slots_ratio": 1.2},
  "metrics": {
    "effective_num_extra_experts": {"value": 64, "low": 64, "high": 64, "unit": "count", "kind": "exact", "source": "resolve_num_extra_experts"},
    "kv_block_bytes": {"value": 77184, "low": 77184, "high": 77184, "unit": "bytes", "kind": "exact", "source": "CacheEngine.get_cache_block_size"},
    "state_slot_bytes": {"value": 349536, "low": 349536, "high": 349536, "unit": "bytes", "kind": "exact", "source": "CacheEngine.get_state_shape"},
    "num_state_slots": {"value": 308, "low": 308, "high": 308, "unit": "count", "kind": "exact", "source": "get_num_state_slots"},
    "state_cache_bytes": {"value": 107657088, "low": 107657088, "high": 107657088, "unit": "bytes", "kind": "exact", "source": "CacheEngine.get_state_shape"},
    "weights_bytes_per_rank": {"value": null, "low": 4845602607, "high": 5041384531, "unit": "bytes", "kind": "approx", "source": "Appendix A"},
    "activation_bytes_per_rank": {"value": null, "low": 6822303744, "high": 13189787239, "unit": "bytes", "kind": "approx", "source": "provisional_v0.1"},
    "usable_kv_blocks": {"value": null, "low": 2164904, "high": 2249938, "unit": "blocks", "kind": "approx", "source": "profile_num_available_blocks"},
    "concurrent_sequences_per_rank": {"value": null, "low": 256, "high": 256, "unit": "sequences", "kind": "approx", "source": "FR-7"},
    "effective_dflash_extra_experts": {"value": 32, "low": 32, "high": 32, "unit": "count", "kind": "exact", "source": "resolve_num_extra_experts"}
  },
  "warnings": [
    {"code": "dflash_excluded", "message": "DFlash memory is excluded from this estimate."},
    {"code": "yoco_excluded", "message": "YoCo-specific memory changes are excluded from this estimate."},
    {"code": "uncalibrated", "message": "approx values are not measured. Calibrate with --calibration from a real run."}
  ]
}
```

- `inputs` にはモデル名、バックエンド名、構成ごとの解決済み入力を格納する。
- `exact` の項目は `low == high == value`。幅のみを持つ `approx` の項目は `value: null`。代表値を持つ `approx` の項目は `low <= value <= high`。
- `effective_dflash_extra_experts` は DFlash レイヤーがある場合に出力する。
- 比較モードでは `mode: "compare"` とし、`results` 配列に `{"name": "...", "inputs": {...}, "metrics": {...}, "warnings": [...]}` を格納する。トップレベルの `warnings` は、構成名を表す `name` を各警告に加えて全構成分をまとめる。

### 5.3 Markdown 出力

- 単一モードでは `| 項目 | 精度 | 値 | 根拠 |` の GFM テーブルを出力する。
- 比較モードでは項目を行、構成名を列とした GFM テーブルを出力し、項目名または精度列に `exact` / `approx` を明記する。

### 5.4 終了コード

| コード | 意味 |
|---|---|
| `0` | 正常終了（警告が出た場合や、確保可能 KV ブロック数が 0 となった場合を含む） |
| `1` | 実行時エラー（予期しないバックエンド例外など） |
| `2` | 入力・設定エラー（CLI 引数不正、入力検証違反、ファイル読み込み・YAML/JSON パースエラー、非対応モデル、不正なキャリブレーション値） |

## 6. 機能要件

### FR-1 モデル設定の読み込み

`ported` バックエンドは `deepinfer.model_config_loader.load_model_config` と `deepinfer/hugging_face/config.py` の容量計算に必要な変換を移植する。読み込み対象はモデルディレクトリ直下の `config.json` で、登録されたアーキテクチャは `DeepseekV41ForCausalLM`、`model_type` は `deepseek_v41`。必要な形状、レイヤーの共有関係および量子化設定を検証し、同じモデル設定を全構成で共有する。ユーザーが指定した実行時の値はモデル設定と別に保持する。既定値の出典は `deepinfer/engine/arg_utils.py:36,84-86` と `deepinfer/config.py:164`。

### FR-2 冗長エキスパート数の確定

`deepinfer/model_executor/eplb/__init__.py:20-28` の式 `extra + (-(routed + extra) % ep)` を使い、実効値を求める。モデルに DFlash レイヤーがある場合は、それぞれの routed expert 数で backbone と DFlash を別々に丸める。DFlash と YoCo の追加メモリを推定から除外した場合は警告を出す。HF 設定で指定された backbone 内の KV 共有は FR-3 のレイアウトに反映する。

### FR-3 KV cache と state cache の厳密計算

- `CacheEngine.get_cache_block_size(block_size, cfg.gpt)` と同じレイアウト算術で `kv_block_bytes` を得る（`deepinfer/worker/cache_engine.py:890-893,969-978`）。
- `CacheEngine.get_state_shape(cfg.gpt, max_num_seqs)` に相当する shape は `(num_state_slots, state_slot_bytes)`。要素型は `uint8` なので、積が `state_cache_bytes` になる（同 `:901-905,951-955`）。SWA と圧縮器の固定領域は state slot に含まれる。
- 本体の `_kvcache_layout` は `gpu_blocks=None`、`state_blocks=None` のときテンソルを確保しない。同じレイアウト算術を、DFlash と YoCo のランタイム追加領域を外した条件で評価する。
- 比較中はモデル設定と `block_size` の組、モデル設定と `max_num_seqs`・`state_slots_ratio` の組をそれぞれキャッシュする。同じモデルの slot あたりバイトサイズを共有してもよい。

### FR-4 state slot 数

`get_num_state_slots`（`deepinfer/worker/cache_engine.py:202-203`）と同じ式 `int(max_num_seqs * ratio) + 1` で計算する。DeepInfer は `DEEPINFER_NUM_STATE_SLOTS_RATIO` を最初の属性アクセス時に読み、クラス属性にキャッシュする（`deepinfer/environ.py:49-62,169`）。ツールは実行環境の値を参照せず、構成ごとに CLI から解決した `ratio` を FR-3 と FR-4 に渡す。

### FR-5 重みメモリの近似

付録 A のテンソル台帳から 1 ランクあたりの重みメモリを求める。EP で分割するのは routed expert。attention、shared expert、norm、embedding と出力 head はランクに複製される。DP と EP が異なっても attention の TP 分割は加わらない。FP8・FP4 のスケールメタデータと非量子化テンソルの dtype を計上し、近似幅を付けて出力する。

### FR-6 活性化・CUDA Graph・ワークスペースメモリの近似

付録 B の式と係数で、活性化、通信、GEMM の作業領域とランタイムの余裕を含む単一の区間を推定する。本体の `peak_allocated_memory` は prefill プロファイルと非 PyTorch 割り当ての合計であり、後で行う CUDA Graph キャプチャは別途 GPU メモリを消費する。ツールは個別の CUDA Graph 容量や起動成功を判定しない。補正を指定しない場合は `uncalibrated` を警告する。

### FR-7 確保可能 KV ブロック数と同時実行数

本体（`deepinfer/worker/base.py:235-268`）と同じ予算式を、1 ランク分の近似区間に適用する。本体は rank ごとのブロック数の平均を偶数へ切り下げる。単一の rank モデルを使うツールは、区間の各端点で偶数に切り下げる。

```text
budget = floor(total_hbm_bytes * gpu_memory_utilization)
available_low  = budget - weights_high - activation_high - state_cache_bytes * 2
available_high = budget - weights_low  - activation_low  - state_cache_bytes * 2

blocks(available) = max(0, available // kv_block_bytes) // 2 * 2
blocks_per_seq = ceil(context_length / block_size)
concurrent_seqs(available) = min(max_num_seqs, blocks(available) // blocks_per_seq)
```

- `available_low <= 0` の場合は下限が 0 となり、OOM の可能性と悲観側の不足容量を警告する。`available_high <= 0` の場合は両端が 0 となり、楽観側でも容量不足になることを警告する。不足容量は GiB で示す。
- Mirror-CP は KV を CP ランク間で複製する（`deepinfer/model_executor/models/v4_modules/attn.py:686-733`）。`blocks_per_seq` は CP で割らない。圧縮層のストライドは FR-3 に含まれ、SWA は固定の state slot を消費するため、どちらも圧縮前トークンを単位とする scheduler のブロック数を変えない（`csrc/engine/sequence.hpp:291-293`）。この同時実行数は容量目安である。

### FR-8 キャリブレーション

`--calibration FILE` は読み込み専用。実行ごとに実機値から近似係数を求める。比較モードでも基準構成の逆算は 1 回で、補正と外挿警告を各構成へ適用する。

```yaml
measured:
  peak_allocated_memory_gib: 27.5  # 必須。GiB の正数
  num_gpu_blocks: 195000           # 任意。0 以上の整数
baseline:
  model: "DeepSeek-V4.1-Flash"     # 必須。--model ディレクトリの末尾名
  ep: 64                           # 必須
  context_length: 131072           # 必須
  max_num_seqs: 256                # 必須
  hbm_gib: 192                     # 必須
  cp: 1                            # 任意。既定 1
  dp: 64                           # 任意。既定 ep // cp
  block_size: 128                  # 任意。4 章の既定値を使用
  num_extra_experts: 0             # 任意。4 章の既定値を使用
  gpu_memory_utilization: 0.9       # 任意。4 章の既定値を使用
  state_slots_ratio: 1.2            # 任意。4 章の既定値を使用
```

実機の profiling ログでは `peak_torch_memory + max(non_torch_memory, 0)` を GiB で入力する（`deepinfer/worker/base.py:235,250-262`）。ログ表示は丸められている。実際に採用されたブロック数は初期化後の `# GPU blocks` で確認できる（`deepinfer/engine/llm_engine.py:438-439`）。

- 実効 expert 数を含む `baseline` の入力で `weights_mid = (weights_low + weights_high) / 2` を計算する。基準と対象のモデル名が異なる場合も、逆算には現在のローカル `config.json` を使う。
- `act_base = measured.peak_allocated_memory_bytes - weights_mid` を求める。`act_base <= 0` は終了コード 2。対象構成の点推定は `act_base * B_ref(target) / B_ref(baseline)`、区間は点推定の `[0.9, 1.1]` 倍。基準構成自身では `act_base` が点推定となる。
- 任意の実測ブロック数が基準構成の FR-7 区間外なら警告する。対象構成との比較には基準構成自身の予算、状態サイズ、ブロックサイズを使う。
- `context_length` または `max_num_seqs` が基準の 2 倍以上または 1/2 以下、もしくは `model`、`ep`、`dp`、`cp`、`hbm_gib`、`block_size`、`num_extra_experts`、`gpu_memory_utilization`、`state_slots_ratio` のいずれかが一致しないときは外挿を警告する。

### FR-9 比較モード

- `--compare FILE` で複数構成を指定すると、同一の `cfg` で各構成を計算し、項目を行、構成名を列とした表（または JSON の `results` 配列）を出力する。
- 入力 YAML の最小スキーマは次の通りとする。

```yaml
defaults:                # 任意
  hbm_gib: 192
  context_length: 131072
  gpu_memory_utilization: 0.9
configs:                 # 必須（1 件以上）
  - name: "ep64-cp1"     # 必須・一意
    ep: 64
    cp: 1
  - name: "ep64-cp2"
    ep: 64
    cp: 2
```

- `configs` 内の `model` 指定は v0.1 では許可せず、記述があれば終了コード 2 で拒否する。
- YAML 構文エラーや入力検証違反が 1 件でもあれば、`stdout` を空にして終了コード 2 で終了する。特定の構成に起因する場合は、構成名または配列インデックスを `stderr` に出す。

## 7. 非機能要件

- **CPU 専用・オフライン実行。** GPU も CUDA も不要で動作する。`--model PATH` はローカルの `config.json` のみを読み、ネットワークアクセスを行わない。
- **計算バックエンド。** v0.1 は純 Python の `ported` を使用する。DeepInfer、torch、CUDA ベンダーライブラリのインストールは不要。固定コミットの CPU 参照値で算術の回帰を検出する。調査結果は付録 C を参照。
- **性能。** 単一構成の実行は 5 秒以内とする（重みは読まない）。`--compare` では `cfg` の読み込みと FR-3 のレイアウト計算をメモ化し、2 構成目以降の追加時間は構成あたり 100 ms 以内を目標とする。
- **再現性と表示の誠実性。** 同一入力に対して常に同一結果を返す（実行シェルの `DEEPINFER_*` 環境変数による暗黙の上書きを防ぐ）。近似値はすべて `approx` と明示し、黙って厳密値のように見せない。

## 8. 受け入れ基準

1. **厳密計算の一致（FR-3）。** 同じ `config.json` とランタイム設定に対し、FR-3 の KV ブロックバイト数と `state_size` が CPU 参照算術と 1 byte 単位で一致する。実機照合では丸め前の `block_shape` と `state_shape` を使う。
2. **冗長エキスパート数の一致（FR-2）。** FR-2 の結果が本体の整数算術と一致する。実機照合では `examples/benchmark.py` の出力にある `num_extra_experts` と比較する。
3. **キャリブレーションの妥当性（FR-8）。**
   - 自己整合として、キャリブレーションに用いた構成で再計算したとき、`num_gpu_blocks` の実測値が `[low, high]` に収まる。
   - ホールドアウトとして、キャリブレーションに使っていない別構成（`context_length`・`max_num_seqs` の差が 2 倍未満）の実測値 1 件以上でも `[low, high]` に収まる。
   - 外挿警告として、`context_length` または `max_num_seqs` が 2 倍以上離れた構成、または `ep` / `cp` / `hbm_gib` が異なる構成では警告が出る。
4. **入力検証（4 章）。** 不正な入力が、計算処理に入る前に終了コード 2 で失敗し、原因を `stderr` に出力する。
5. **CPU 専用・オフライン実行（7 章）。** GPU・CUDA なし、かつネットワーク遮断の環境で単一構成の計算が終了コード 0 で完了する。
6. **JSON 出力（5.2 節）。** `--format json` の `stdout` が妥当な JSON としてパースでき、全項目が 5.2 節のスキーマ（`exact` は `low == high == value`）を満たし、警告テキストが `stdout` に混入しない。
7. **比較モード（FR-9）。** `--compare FILE` で複数構成を与えたとき、`table` / `json` / `markdown` の各形式で全構成が並べて出力される。
8. **OOM 境界（FR-7）。** `available <= 0` となる極小 `--hbm-gib` を与えたとき、`num_gpu_blocks` と同時実行数が負数にならず `0` となり、OOM 警告が `stderr` に出る。

## 9. 未決事項とリスク

- 付録 A の重み推定を、CPU 参照値に加えて NVIDIA GPU でモデルを読み込んだ直後の割り当てと照合する。実機 KV レイアウト、重み、キャリブレーションの照合は [Issue #9](https://github.com/takurot/deepinfer-capacity-planner/issues/9) で行う。[GPU 実測データ採取手順](GPU_REFERENCE.md) を参照。
- `max_num_batched_tokens`、DeepEP の構成、GPU の接続形態、キャプチャ後の CUDA Graph が実機の使用量を変える。付録 B の区間は測定前の計画値であり、起動可否を保証するものではない。
- DeepInfer の固定コミット更新時は CPU の参照算術と実機ログで再照合する。

## 付録 A. 重みのテンソル台帳

対象は通常エンジンで定常時に GPU に置く backbone の重み。読み込み時のみ存在するテンソル、ランタイムの作業領域、DFlash と YoCo の追加領域は台帳から外す。見積もった総バイト数を `W` とし、`weights_low = floor(0.99 * W)`、`weights_high = ceil(1.03 * W)` とする。幅の係数はパディングと未計上バッファを見込んだ暫定値。

`H` は hidden size、`V` は語彙数、`L` は backbone 層数、`M` は mHC の `hc_mult`、`N_h` は attention head 数、`D` は head 次元。`Q = q_lora_rank`、`O = o_groups * o_lora_rank`、`K_v = (N_h // o_groups) * D`。`I` は MoE 中間次元、`E_r` は routed expert 数、`E_s` は shared expert 数、`e = (E_r + effective_extra) // ep`。

### 量子化ごとのバイト数

`b` は非量子化 dtype の幅。BF16 または FP16 は 2 B、FP32 は 4 B。固定コミットの HF ローダーは BF16、FP8 attention・shared expert、FP4 routed expert の構成を受け入れる。以下には非量子化テンソルの算術も示す。

- 非量子化行列 `(N, K)` は `b * N * K`。FP32 に固定されたバッファは `b = 4`。
- SM100 上の FP8 行列 `F(N, K)` は `N * (K + ceil(K / 32))`。チェックポイント上の UE8M0 スケールは `32 × 32` ブロック単位。ロード後に DeepGEMM が出力行ごとに展開して再パックするため、FP8 のスケールは `1 × 32` 単位で計上する。fused `Wv` は DeepGEMM へ渡す前に同じ粒度へ展開する。量子化しない行列には非量子化式を使い、アラインメントの余裕は推定幅に含める。
- FP4 expert 行列 `X(N, K)` は `N * (ceil(K / 2) + ceil(K / 32))`。前半は 4 bit 値の詰め込み、後半は入力 32 要素ごとに 1 B のスケール。

根拠は `deepinfer/model_executor/layers/linear.py:67-76`、`deepinfer/model_executor/models/v4_modules/{containers,mlp,attn}.py`。

### コンポーネントと分割

| コンポーネント | ランクへの配置 | バイト数 |
|---|---|---|
| 入力 embedding、出力 head、最終 norm、画像特殊トークン | 複製 | `(2 * V + 1 + 6) * H * b`。backbone の語彙行列は 2 個。画像特殊トークン 3 個とそのスタックを計上 |
| ViT と projector | 複製 | 下記の式 |
| Attention 共通 | 全 `L` 層に複製 | 層ごとに `F(Q,H) + F(N_h*D,Q) + F(D,H) + F(H,O) + F(O,K_v) + (Q+D)*b + 4*N_h` |
| Main KV compressor | 圧縮 KV を保有する層に複製 | 層ごとに `(ratio * D * H + D) * b` |
| Indexer query と weight projection | Indexer を保有する sparse 層に複製 | 層ごとに `F(index_n_heads * index_head_dim,Q) + index_n_heads*H*b` |
| Indexer K projection と norm | Indexer K を保有する sparse 層に複製 | 層ごとに `index_head_dim * (D + 1) * b` |
| Attention と FFN の norm・mHC | 全 `L` 層に複製 | `C_h = M * (M + 2)` として、層ごとに `2 * H * b + 2 * (C_h * (1 + M * H) + 3) * 4`。`hc_shifted=false` では head に `(M + M*M*H + 1) * 4` を加算 |
| Shared expert とルーター | 全 `L` 層に複製 | 層ごとに `F(2*I*E_s,H) + F(H,I*E_s) + E_r*(H*b + 8)`。shared expert が 0 の場合、行列項は 0 |
| Routed expert | 全 `L` 層で `1 / ep` に分割 | 層ごとに `e * (X(2*I,H) + X(H,I))` |
| Engram projection | Engram を持つ層に複製 | 層ごとに `F(H*(M+1),N_e) + 2*M*H*b`。`N_e = (engram_max_ngram_size - 1) * engram_n_heads * engram_head_dim` |
| Engram lookup table 本体 | 既定の NVIDIA 構成でホストメモリに配置 | GPU 上のテーブル本体は 0 B。DeepEP の GPU バッファは下記参照 |

ViT は `d = 1024`、`n = 32`、`p = 14`、`f = 2816`、`h_v = 16`。ViT のバイト数は `(d*(3*p*p+1) + n*(4*d*d+6*d+3*d*f) + d)*b + (4096*(d//h_v//2) + d//h_v//4)*4`。projector のバイト数は `(d_in + H + 2) * H * b`。ここで `d_in = vision_config.hidden_size * vision_config.downsample_ratio ** 2`。

層の保有関係は `kv_source_layer_ids`、`index_source_layer_ids`、`index_k_source_layer_ids` を使う。根拠は `deepinfer/model_executor/models/v4_modules/{builder,mla_attn,hc_blocks,moe,engram_parameters,heads}.py` と `deepinfer/model_executor/models/vision_encoder/{vit,mlp_projector}.py`。

### 公開チェックポイントとの静的照合

DeepSeek-V4.1-Flash-1017 のリビジョン [`1bae0e1088993b9b82de08f59de5be5a34e42170`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170) から設定・インデックスと safetensors ヘッダーを取得した。[HTTP Range によるヘッダー取得](https://huggingface.co/docs/safetensors/en/metadata_parsing)で 48 シャードから 10,685,312 bytes を読み、96,085 テンソルの名前がインデックスと一致し、`data_offsets` の差の合計が `metadata.total_size` の 510,286,023,000 bytes に一致することを確認した。重みデータは取得していない。

テンソル名とロード経路を使って、チェックポイント内のバイトを以下のようにランクあたりの量へ変換した。

1. `mtp.*` の 7,932,874,632 B と `layers.*.engram.embed.{weight,scale}` の 202,758,032,400 B を集計から外す。Engram の射影と `q_weight` / `k_weight` は含める。
2. 普通のパラメータはランクに複製する。共有 expert の `w1` / `w3` は結合後もバイト数が同じ。routed expert は `get_initial_global_physical_to_logical_map` の順に物理スロットへ配置し、各 EP ランクの区間を取る。全40層・384 logical expert で、1 層あたり 1 expert の FP4 本体とスケールの合計は 18,800,640 B で一致した。
3. SM100 の通常 FP8 行列のスケールは `32 × 32` から `1 × 32` へ展開する（`layers/linear.py` の `ReplicatedLinear` と[固定版 DeepGEMM のレイアウト変換](https://github.com/deepseek-ai/DeepGEMM/blob/1fc9c66975ee322d628b3288534ca0e9ce12a64d/csrc/apis/layout.hpp#L45-L50)）。fused `Wv` の追加は全40層で 40,632,320 B、その他の FP8 行列の追加はランクあたり 166,338,560 B。公開設定では行・列のサイズがパック境界に揃うので、この変換でパディングを追加していない。
4. チェックポイントにない ViT の RoPE テーブルと逆周波数 524,352 B、画像特殊埋め込みのスタック 30,720 B を足す（`vision_encoder/vit.py`、`vision_encoder/vl_aligner.py`）。

| ランクに複製する項目 | 変換後のバイト数 |
|---|---:|
| 入出力 embedding・最終 norm・画像特殊埋め込み | 2,647,726,080 |
| ViT・projector・ViT RoPE | 971,030,592 |
| Attention・compressor・indexer | 5,306,149,888 |
| Attention/FFN norm・mHC | 158,114,240 |
| Shared expert・ルーター | 1,617,223,680 |
| Engram 射影 | 324,567,040 |
| 合計 | 11,024,811,520 |

| EP | DP | CP | 冗長 expert 下限 → 実効値 | 1 ランクの expert 数 | 参照値 `W`（B） | CLI の重み区間（B） |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 8 | 1 | 0 → 0 | 48 | 47,122,040,320 | 46,650,819,916〜48,535,701,530 |
| 8 | 8 | 1 | 1 → 8 | 49 | 47,874,065,920 | 47,395,325,260〜49,310,287,898 |
| 8 | 4 | 2 | 1 → 8 | 49 | 47,874,065,920 | 47,395,325,260〜49,310,287,898 |
| 64 | 64 | 1 | 1 → 64 | 7 | 16,288,990,720 | 16,126,100,812〜16,777,660,442 |
| 64 | 32 | 2 | 1 → 64 | 7 | 16,288,990,720 | 16,126,100,812〜16,777,660,442 |
| 256 | 256 | 1 | 1 → 128 | 2 | 12,528,862,720 | 12,403,574,092〜12,904,728,602 |

従来は `Wv` 以外の FP8 スケールに保存時の粒度を使い、ランクあたり 166,338,560 B を過小計上していた。実行時の粒度へ修正し、ヘッダーから再構成した `W` に係数と丸めを適用すると、全6構成で CLI の両端とバイト単位で一致した。[公開設定のフィクスチャ](../tests/fixtures/deepseek-v41-flash-1017/config.json)と、この参照値を使って CPU 上でも回帰検証する。この照合は、ロード経路から求めたテンソル容量が対象。CUDA アロケータの割り当て量、Engram ロード時の GPU 上のスケールと通信バッファ、カーネルの一時領域、近似幅が実測を覆うかどうかは実機で確認する。`DEEPINFER_ENGRAM_FORCE_GPU_STORAGE=1` によるテーブルの GPU 配置は集計に含めていない。

DeepEP の Engram バッファは、既定のホスト配置でも packed scale の一部と受信領域を GPU に置く。8 GPU が単一 NVLink ドメインを構成する例では、シェア数でパディングした各テーブルの行数は 384,006,400 と 384,016,896。1 行あたり 8 bytes のスケールを8ランクで分けるため、アラインメントを加える前の GPU スケール領域だけでランクあたり 768,023,296 B（約 0.715 GiB）になる。この GPU バッファは上の `W` の集計外で、トポロジーにより容量が変わる。ロード中はさらにローカルの FP32 スケールや一時 gather 領域も使う。[固定版 DeepEP の Engram バッファ](https://github.com/deepseek-ai/DeepEP/blob/f6aa38fe06cd4a0489e7730365d4e0114970a2f3/csrc/buffers/engram.hpp#L251-L270)

## 付録 B. 活性化と作業領域の暫定モデル

DeepInfer は `max_num_seqs` 本のダミー prefill を実行してピークを計測する（`deepinfer/worker/model_runner.py:415-421,444-511`）。`config.py:219-228` のデコード予算とプロファイル例の 32768 トークンを参考にして chunked prefill を表す。単一の係数で補正できるよう、各バイト項を合計して `B_ref` を作る。CUDA Graph のキャプチャはこの実測の後に行われる（`deepinfer/engine/llm_engine.py:249-255,488-514`）。

次の式で `C = context_length`、`S = max_num_seqs`、`R = qk_rope_head_dim`、`SW = sliding_window`。その他のモデル記号は付録 A と同じ。指示関数 `[条件]` は条件が真なら 1、偽なら 0。

```text
T = ceil(max(min(C, 32768), 4096, 6*S) / cp)
runtime = (1.5 + 0.75*[ep > 1] + 0.25*[cp > 1]) * 2**30
rope = 2 * (C + 16) * R * 4
gathered_kv = (C + S*SW + T) * D * 2
trunk_per_token = 2*M*H + (M*M + 2*M)*4 + 11*H + 6400*cp*[cp > 1]
attention = T * N_h * D * 3
index_rows = min(T, 8192, max(8, (10*2**30 // (2*C)) // 8 * 8))
indexer = index_rows*2*C + T*index_topk*4
B_ref = runtime + rope + gathered_kv + T*trunk_per_token + max(attention, indexer)
```

有効な sparse indexer がない場合、`indexer = 0`。モデルの作業領域は `deepinfer/model_executor/models/v4_modules/{hc,attn,index_attn}.py` のテンソル形状を参考にした。RoPE と通信領域の出典は `deepinfer/model_executor/layers/rotary_embedding.py` と `deepinfer/model_executor/parallel_utils/userbuffer.py`。固定項、`11*H`、`6400*cp`、デコード予算の係数 6 は概算で、DFlash 固有バッファは含めない。

| 補正の有無 | 下限 | 上限 |
|---|---|---|
| なし | `floor(0.75 * B_ref)` | `ceil(1.45 * B_ref)` |
| あり | `floor(0.90 * act_base * B_ref / B_ref_base)` | `ceil(1.10 * act_base * B_ref / B_ref_base)` |

既定幅は端点を外側に丸め、EP の負荷不均衡や通信方式による差を見込む。DeepInfer は prefill のプロファイル中に `DEEPINFER_FORCE_IMBALANCE_RATIO = 1.8` を使う（`model_runner.py:508-510`）。この近似式における上限は、その実行時パラメータを直接再現する値ではない。

## 付録 C. CPU 調査結果

DeepInfer `5537415` をソースツリーのまま、macOS arm64、Python 3.12.14、PyTorch 2.16.0、`CUDA_VISIBLE_DEVICES=""` で実行した。`torch.cuda.is_available()` は `False`。接続、非同期接続の開始、名前解決を例外にする Python のソケット設定と、合成した `config.json` だけを置いたモデルディレクトリで確認した。

| 呼び出し | 観測結果 |
|---|---|
| `load_model_config` | 成功。`DeepseekV41ForCausalLM` と `kv_lora_rank = 448` を取得。モデル実装、重み、`deepinfer._C` はロードされない |
| `resolve_num_extra_experts` を公開する EPLB モジュール | import 時に `ModuleNotFoundError`。依存先は CUDA 版の `deep_ep` |
| `CacheEngine` モジュール | import 時に `ImportError`。`deepinfer._C` の `cuda_utils` が必要 |
| `envs.DEEPINFER_NUM_STATE_SLOTS_RATIO` | 最初の `1.2` をキャッシュ。環境変数を `1.5` に変えると、`environ.rearm` の次のアクセスで `1.5` を取得 |

`ported` は CUDA 依存の import に入らず、必要な入力だけを関数に渡す。今後本体を直接検証に使う場合、数式へ渡すモデルは `cfg.gpt`。本体モジュールの環境変数キャッシュと `get_inference_compress_block_size` の LRU を初期化し、分散ランクに依存するレイアウトログの初期化状態を制御する。

### 参照算術の検証

合成設定 [`tests/fixtures/v41/config.json`](../tests/fixtures/v41/config.json) で、固定コミットの Python ソースから CPU で評価できる関数とクラスを抽出して実行した。DFlash レイヤーをリストから除き、`DEEPINFER_USE_NEXTN_DECODE=0`、`DEEPINFER_PREFILL_STORE_EXTRA_STATE=0`、`DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=off`、`DEEPINFER_ZERO_OVERHEAD_SCHEDULING=0` で backbone を評価した。検証ではテンソル確保や分散プロセスへのアクセスを例外にした。同じ条件を `ported` のテストでも使う。

| パラメータ | CPU 参照出力 |
|---|---|
| FP4 sparse KV。ブロックサイズ `128` / `64` / `1` | `77184` / `39168` / `1152` B |
| FP8 sparse KV。ブロックサイズ `128` / `64` / `1` | `126720` / `63360` / `4224` B |
| state。`max_num_seqs=256`、`ratio=1.2` | `(308, 349536)`、合計 `107657088` B |
| 冗長 expert。minimum `1`、`ep=64` | backbone `64`、DFlash `32` |
