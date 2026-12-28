# 機能仕様書: deepinfer-capacity-planner

- 版: 0.2（ドラフト）
- 対象: DeepInfer `main` @ `5537415`、モデルは DeepSeek-V4.1-Flash 系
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
| 厳密値 | DeepInfer 本体の関数、または本体と同一の算術（対象コミット `5537415` の出力と一致検証済み）で得た値 |
| 近似値 | 本ツール独自の推定式で得た値。必ず幅（`low` / `high`）で示す |

## 4. 入力

| 引数 | 必須 | 既定 | 説明 |
|---|---|---|---|
| `--model PATH` | ✓ | なし | ローカルの HF モデルディレクトリ。直下の `config.json` のみを読み、重みは読まない |
| `--ep`, `--dp`, `--cp` | ✓* / 任意 / 任意 | なし / `=ep` / `1` | 並列設定。`cp` は `ep` を割り切れること |
| `--context-length` | ✓* | なし | `max_model_len` に相当（トークン数） |
| `--max-num-seqs` | 任意 | 本体の既定値 | 1 DP ランクあたりの同時シーケンス上限 |
| `--block-size` | 任意 | 本体の既定値 | 1 KV ブロックあたりのトークン数 |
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

- 内部計算はすべて整数バイト（`bytes`）または整数カウントで行う。
- `table` と `markdown` の表示には 2 進接頭辞（`KiB` / `MiB` / `GiB`）を使う。
- `json` の数値は整形せず生の値（`bytes` / `count` / `blocks` / `sequences`）で出力し、`unit` フィールドを付与する。

### 入力の検証

次の条件に 1 つでも違反した場合、計算処理に入る前に原因を `stderr` に出力し、終了コード 2 で終了する。

- `--model` のディレクトリまたは直下の `config.json` が存在しない、JSON としてパースできない、または DeepSeek-V4.1 系以外のアーキテクチャである。
- 整数パラメータが範囲外である（`ep >= 1`、`dp >= 1`、`cp >= 1`、`context_length >= 1`、`max_num_seqs >= 1`、`block_size >= 1`、`num_extra_experts >= 0`）。
- 浮動小数パラメータが非有限値（`NaN` / `Inf`）または範囲外である（`hbm_gib > 0`、`0 < gpu_memory_utilization <= 1`、`state_slots_ratio > 0`）。
- `ep % cp != 0` である。
- `--format` が `table` / `json` / `markdown` のいずれでもない。
- `--calibration` または `--compare` のファイルが存在しない、YAML としてパースできない、必須キーが欠落している、または値が上記制約に違反している（`--compare` で `configs` が 0 件、または `name` が重複している場合も含む）。

## 5. 出力

### 共通ルール

- 計算結果はすべて `stdout` に出力する。
- すべての警告（未キャリブレーション、キャリブレーション乖離、DFlash/YoCo 除外、OOM 不足など）は `stderr` に出力する。
- `--format json` の場合、`stdout` は常に単一の妥当な JSON ドキュメントのみとし、同じ警告をトップレベルの `warnings` 配列にも含める。

### 5.1 テーブル出力（既定）

`stdout`:

```text
[exact]  num_extra_experts (effective): 32 -> 64   (rounded up so that routed+extra is divisible by ep=64)
[exact]  KV cache block: 12.4 KiB/block (block_size=64)
[exact]  state cache: 3.1 MiB/slot x 308 slots = 954 MiB
[approx] weights/rank: 21.0 - 21.8 GiB
[approx] activation+graph+workspace: 4.1 - 7.9 GiB
[approx] usable KV blocks: 180,000 - 210,000
[approx] concurrent sequences/rank @131072 tokens: 11 - 13
```

`stderr`:

```text
WARNING: approx values are not measured. Calibrate with --calibration from a real run.
```

この出力例の数値は書式を示すためのもので、実際の計算結果ではない。比較モードでは項目を行、構成名（`configs[i].name`）を列とした表を出力する。

### 5.2 JSON 出力

単一モードでは次のトップレベル構造を出力する。

```json
{
  "schema_version": "0.1",
  "mode": "single",
  "inputs": {},
  "metrics": {
    "effective_num_extra_experts": {
      "value": 64,
      "low": 64,
      "high": 64,
      "unit": "count",
      "kind": "exact",
      "source": "resolve_num_extra_experts"
    },
    "kv_block_bytes": {
      "value": 12698,
      "low": 12698,
      "high": 12698,
      "unit": "bytes",
      "kind": "exact",
      "source": "CacheEngine.get_cache_block_size"
    },
    "state_slot_bytes": {},
    "num_state_slots": {},
    "state_cache_bytes": {},
    "weights_bytes_per_rank": {},
    "activation_bytes_per_rank": {
      "value": null,
      "low": 4402341478,
      "high": 8482560410,
      "unit": "bytes",
      "kind": "approx",
      "source": "provisional_v0.1"
    },
    "usable_kv_blocks": {},
    "concurrent_sequences_per_rank": {}
  },
  "warnings": [
    {
      "code": "uncalibrated",
      "message": "approx values are not measured. Calibrate with --calibration from a real run."
    }
  ]
}
```

- `exact` の項目は `low == high == value` とする。
- 幅のみを持つ `approx` の項目は `value` を `null` とする。代表値を持つ `approx` 項目は `low <= value <= high` を満たす。
- 比較モード（`--compare`）は `"mode": "compare"` とし、`results` 配列に `{"name": "...", "inputs": {...}, "metrics": {...}, "warnings": [...]}` を格納する。

### 5.3 Markdown 出力

- 単一モードでは `| 項目 | 精度 | 値 | 根拠 |` の GFM テーブルを出力する。
- 比較モードでは項目を行、構成名を列とした GFM テーブルを出力し、項目名または精度列に `exact` / `approx` を明記する。

### 5.4 終了コード

| コード | 意味 |
|---|---|
| `0` | 正常終了（警告が出た場合や、確保可能 KV ブロック数が 0 となった場合を含む） |
| `1` | 実行時エラー（DeepInfer の import 失敗、予期しない内部例外など） |
| `2` | 入力・設定エラー（CLI 引数不正、入力検証違反、ファイル読み込み・YAML/JSON パースエラー、非対応モデル、不正なキャリブレーション値） |

## 6. 機能要件

### FR-1 モデル設定の読み込み

`deepinfer.model_config_loader.load_model_config`（`deepinfer/model_config_loader.py:8-23`）を呼んで `cfg` を得る。独自のパーサは書かない。DeepInfer 側でパース仕様が変わっても追従できるようにするためである。FR-3 の計算が `cfg` 上の並列設定や `max_model_len` を参照する場合は、CLI 引数の値を `cfg` に反映してから渡す。

### FR-2 冗長エキスパート数の確定

`deepinfer/model_executor/eplb/__init__.py:21-28` の `resolve_num_extra_experts` を呼ぶ。この関数は `routed + extra` が `ep` で割り切れるように切り上げる。`cfg` に DFlash 設定が含まれる場合は backbone と DFlash を本体と同様に別々に丸めて表示する。ただし DFlash または YoCo が有効な場合のメモリ増分は v0.1 の FR-5〜FR-7 に含めず、検出時に警告を出す。

### FR-3 KV cache / state cache の厳密計算

- `CacheEngine.get_cache_block_size(block_size, cfg)`（`deepinfer/worker/cache_engine.py:969-978`）を呼んで `block_bytes` を得る。
- `CacheEngine.get_state_shape(cfg, max_num_seqs)`（同 `:901-905`）と要素型サイズから `state_size` を得る。
- どちらも内部では `_kvcache_layout(..., gpu_blocks=None, state_blocks=None)` を通る。この経路はテンソルを確保しない純粋な算術である（同 `:402-477`、`:581-652`）。
- 実装開始時に、`get_state_shape` の戻り値が全 slot 合計か 1 slot 分か、および `DEEPINFER_NUM_STATE_SLOTS_RATIO` の参照タイミング（import 時か呼び出し時か）を確認する。`--state-slots-ratio` の値は FR-4 の slot 数と FR-3 の `state_size` の双方に一貫して反映し、`--compare` で構成ごとに異なる `ratio` を指定しても干渉しないようにする。
- 呼び出し回数を最小にする（docstring による要求）。比較モードでは KV ブロックサイズを `(cfg, block_size)`、state cache を `(cfg, max_num_seqs, state_slots_ratio)`（または 1 slot バイト数を `cfg` 単位）でメモ化する。

### FR-4 state slot 数

`get_num_state_slots`（`cache_engine.py:202`）と同じ式 `int(max_num_seqs * ratio) + 1` で計算する。

### FR-5 重みメモリの近似

- `cfg` から 1 ランクあたりの重みメモリを求める。
  - routed experts は `(n_routed + extra) / ep` を割り当てる。
  - shared experts、attention、norm は v0.1 では各ランクに複製する（`dp != ep` で attention の TP 分割が入る場合は、実装時に DeepInfer 本体を確認してシャーディング表へ反映する）。
  - embedding と lm_head は DeepInfer の実装に従う。
- 量子化形式（FP8 / FP4）ごとのバイト数は、`deepinfer/model_executor/models/deepseek.py` と `v4_modules/` の実装から導き、ブロックスケール等のメタデータ分を含める。非量子化層および量子化指定がない場合は `cfg` の既定 dtype（BF16 / FP16 等）にフォールバックする。
- シャーディング・パディング・未モデル化バッファの不確実性を見込み、`weights/rank` も `[low, high]` の幅で出力する。
- 実装時にシャーディングの式と幅の係数をコードから抽出して表にまとめ、本仕様の付録 A として追記する（未作成）。

### FR-6 活性化・CUDA Graph・ワークスペースメモリの近似

- v0.1 では、活性化メモリ、CUDA Graph キャプチャ領域、通信・GEMM ワークスペースを合算した単一の項（`activation+graph+workspace`）として `[low, high]` の幅で見積もる。本体の `profile_run` がこれらを合算したピークを `peak_allocated_memory` として計測しているためである。
- 本体の `profile_run` は、MoE の負荷不均衡を `DEEPINFER_FORCE_IMBALANCE_RATIO=1.8` で模擬したうえで測っている（`model_runner.py:505-510`）。このため、既定の近似は悲観側に寄せる。
- v0.1 の暫定係数の式形（FR-8 で一意に逆算できる形）と既定値表は、実装開始時に付録 B として確定し、初回の実機キャリブレーションで更新する。

### FR-7 確保可能 KV ブロック数と同時実行数

本体（`worker/base.py:235-244`）の式に従い、区間演算で求める。`state_size * 2` は本体の式をそのまま再現したものである。

```text
peak_allocated_low  = weights_low  + activation_low
peak_allocated_high = weights_high + activation_high

available_low  = total_hbm * gpu_memory_utilization - peak_allocated_high - state_size * 2
available_high = total_hbm * gpu_memory_utilization - peak_allocated_low  - state_size * 2

num_gpu_blocks_low  = max(0, available_low  // block_bytes)
num_gpu_blocks_high = max(0, available_high // block_bytes)
```

- `available_low <= 0`（OOM の恐れあり）または `available_high <= 0`（確実に OOM）の場合、`num_gpu_blocks` と同時実行数は `0` にクランプし、不足容量（`-available` GiB）を含む OOM 警告を `stderr`（JSON では `warnings` 配列にも）に出す。
- 1 DP ランクあたりの同時実行数は次式で求める。

```text
concurrent_seqs = min(max_num_seqs, num_gpu_blocks // blocks_per_seq)
```

- `blocks_per_seq` の既定式は `ceil(ceil(context_length / cp) / block_size)` とする（`cp > 1` 時の KV 分割仕様は実装開始時に DeepInfer 本体と照合して確定する）。圧縮 KV や SWA により 1 シーケンスのブロック消費量が線形にならない場合は、FR-3 の layout から 1 シーケンスあたりのブロック消費量を算出して使う。

### FR-8 キャリブレーション

- `--calibration FILE` はステートレスに読み込む。実行時にメモリ上で `activation+graph+workspace` を逆算してその回の近似計算に適用し、ツール側でファイルへの永続保存は行わない。
- 入力 YAML の最小スキーマは次の通りとする。

```yaml
measured:
  peak_allocated_memory_gib: 27.5  # 必須（GiB、正数。worker/base.py:250-262 のログ値）
  num_gpu_blocks: 195000           # 任意（整数。指定時は FR-7 の再現値と照合し、乖離があれば警告）
baseline:
  model: "DeepSeek-V4.1-Flash"     # 必須（モデル識別名）
  ep: 64                           # 必須
  dp: 64                           # 任意（既定: ep）
  cp: 1                            # 任意（既定: 1）
  context_length: 131072           # 必須
  max_num_seqs: 256                # 必須
  hbm_gib: 192                     # 必須
```

- 逆算した点推定 `act = peak_allocated_memory - weights_mid`（`weights_mid = (weights_low + weights_high) / 2`）に対し、安全マージン `±10%` を掛けて `[0.9 * act, 1.1 * act]` をキャリブレーション後の幅とする。`act <= 0` の場合はログ転記ミスまたは重み推定との不整合とみなし、終了コード 2 で失敗する。
- 次のいずれかに該当する場合は警告を出す。
  - `baseline` と入力構成で `context_length` または `max_num_seqs` のいずれかが 2 倍以上（または 1/2 以下）異なる。
  - `baseline` と入力構成で `model`, `ep`, `cp`, `hbm_gib` のいずれかが一致しない。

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

- `configs` 内の `model` 指定は v0.1 ではサポートせず、記述があれば終了コード 2 で拒否する。
- YAML 構文エラーや入力検証違反が 1 件でもあれば、計算・`stdout` 出力を行わずに該当構成名を `stderr` に出して終了コード 2 で終了する（fail-fast）。

## 7. 非機能要件

- **CPU 専用・オフライン実行。** GPU も CUDA も不要で動作する。`--model PATH` はローカルの `config.json` のみを読み、ネットワークアクセスを行わない。
- **計算バックエンド境界。** FR-1〜FR-3 の厳密計算は薄いバックエンド層越しに呼ぶ。
  - 既定（`live`）は CPU 版 torch と DeepInfer を直接 import して呼ぶ。
  - フォールバック（`ported`）として、DeepInfer の `_C` 拡張が CUDA 前提で CPU 環境から import できない場合は、FR-1〜FR-3 の純 Python 算術をツール側へ移植する。対象コミット `5537415` の実機出力から採取したゴールデンテストで一致を検証し、CI で回帰を防ぐ。
  - **未検証。** FR-1〜FR-3 の経路が `_C` を import せずに済むかは、実装の最初の作業で確認する。
- **性能。** 単一構成の実行は 5 秒以内とする（重みは読まない）。`--compare` では `cfg` の読み込みと FR-3 のレイアウト計算をメモ化し、2 構成目以降の追加時間は構成あたり 100 ms 以内を目標とする。
- **再現性と表示の誠実性。** 同一入力に対して常に同一結果を返す（実行シェルの `DEEPINFER_*` 環境変数による暗黙の上書きを防ぐ）。近似値はすべて `approx` と明示し、黙って厳密値のように見せない。

## 8. 受け入れ基準

1. **厳密計算の一致（FR-3）。** 同じ `config.json` に対し、FR-3 で得た KV ブロックのバイト数と `state_size` が実機ログ（`cache_engine.py:935,945` の `kb_per_block` 等）と一致する。GPU 環境で 1 回確認した後は、ゴールデン値による回帰テストにする。
2. **冗長エキスパート数の一致（FR-2）。** FR-2 の結果が、本体で実際に使われた値（`benchmark.py` の `result_jsonl` にある `num_extra_experts`）と一致する。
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

- 重みのシャーディング式は `deepseek.py` からの手作業での再現になるため、ずれる可能性がある。付録 A を作るときに実機の `torch.cuda.memory_allocated()` と照合し、`dp != ep` 時の扱いも確定する。
- 活性化メモリは `max_num_batched_tokens` や並列構成に依存して変動する。固定係数で誤差が大きい構成が見つかった場合は、`max_num_batched_tokens` 依存項を分離してパラメータ化する。
- `ported` バックエンドを採用した場合、DeepInfer 本体の仕様変更に追従できずドリフトするリスクがある。対象コミットを明示し、更新時は実機ログとのゴールデンテストを再照合する。
- DeepInfer の関数は `DEEPINFER_*` 環境変数を参照するため、実行環境の環境変数が計算結果へ混入するリスクがある。バックエンド呼び出し時に影響する環境変数を制御・隔離する。
- DFlash や YoCo を有効にしたときのメモリ増分は v0.1 では扱わない。
