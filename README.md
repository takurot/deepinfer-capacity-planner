# deepinfer-capacity-planner

[DeepInfer](https://github.com/deepseek-ai/DeepInfer) のデプロイ構成を、GPU を確保する前に見積もるサイジング用 CLI。

ローカルの DeepSeek-V4.1 モデル設定と GPU 1 枚あたりの HBM 容量から、ランクあたりの KV cache・state cache と冗長エキスパート数を計算します。重みと活性化メモリ、確保可能な KV ブロック数、1 DP ランクあたりの同時実行数は範囲で表示します。

## インストールと使用方法

Python 3.11 以上が必要です。このリポジトリのチェックアウトで次を実行します。

```bash
python -m pip install .
deepinfer-capacity-planner \
  --model /path/to/DeepSeek-V4.1-Flash \
  --ep 64 --cp 1 \
  --context-length 131072 --max-num-seqs 256 \
  --num-extra-experts 32 \
  --hbm-gib 192 --gpu-memory-utilization 0.9
```

モデルディレクトリから読むのは `config.json` のみです。実行時に GPU、PyTorch、DeepInfer のインストール、ネットワーク接続は不要です。厳密計算には DeepInfer `5537415` から移植した算術を使います。

- `--format json` は計算結果を単一の JSON として stdout に書き出します。警告は stderr と JSON の `warnings` に含まれます。
- `--compare configs.yaml` は、同一モデルの複数構成を入力順で比較します。
- `--calibration baseline.yaml` は、DeepInfer の `profile_num_available_blocks` のログに基づいて活性化の近似を補正します。

YAML の例、出力の契約、推定の前提は [機能仕様書](docs/SPEC.md) を参照してください。

## 開発

```bash
uv sync --locked
uv run --locked ruff check .
uv run --locked mypy src tests
uv run --locked pytest --cov
```

GitHub Actions では、ネットワーク名前空間を分離した CPU ランナーでもインストール済み CLI の受け入れテストを実行します。CPU 参照値と合成データでの補正検証を含みます。GPU 実測との照合は [Issue #9](https://github.com/takurot/deepinfer-capacity-planner/issues/9) で追跡しています。

## ライセンス

[MIT](LICENSE)
