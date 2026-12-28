# 実装ルール

対象は `deepinfer-capacity-planner`（DeepInfer のデプロイ構成を GPU 確保前に見積もるサイジング用 Python CLI）。
仕様は [docs/SPEC.md](docs/SPEC.md)（対象は DeepInfer `main` @ `5537415` と DeepSeek-V4.1-Flash 系）が正。

Claude Code / Codex は、以下の6ステージで作業する。
`AGENTS.md` と `CLAUDE.md` は同じ内容を保ち、変更時は両方を更新する。
通常の実装依頼はPR作成とレビュー・改善まで進める。ユーザーが作業範囲を限定した場合は、その指定を優先する。

## 技術スタック・設計原則

- Python パッケージ（`pyproject.toml`、`src/deepinfer_capacity_planner` と `tests/` の `src` レイアウト、CLI エントリポイント `deepinfer-capacity-planner`）として構成し、仮想環境・依存・lockfile 管理には `uv` を使う。
- GPU・CUDA なし、かつネットワーク遮断の CPU 専用・オフライン環境で動作させる。`--model PATH` はローカルの `config.json` のみを読み、重みファイルや外部通信に依存しない。
- FR-1〜FR-3 の厳密計算は薄いバックエンド境界（`live`: CPU 版 `torch` + `deepinfer` の直接呼び出し / `ported`: `_C` 拡張制約で CPU import できない場合の純 Python 移植 + コミット `5537415` 実機ゴールデン照合）越しに呼ぶ。バックエンド外で `config.json` の独自パーサを書かず、`live` では `load_model_config` を呼び、`ported` でも対象コミットの `load_model_config` 仕様を忠実に移植する。
- 実行シェルの `DEEPINFER_*` 環境変数が計算結果に暗黙混入しないよう、バックエンドの import・初期化時と呼び出し時の参照を確認し、影響する環境変数を隔離・制御する。
- 内部計算はすべて整数バイト（`bytes`）または整数カウントで行う。`table` / `markdown` 表示は 2 進接頭辞（`KiB` / `MiB` / `GiB`、`1 GiB = 2^30 bytes`）、`json` は生数値と `unit` を出力する。
- 厳密値（`exact`: `low == high == value`）と近似値（`approx`: `[low, high]` の幅。JSON では幅のみなら `value: null`、代表値ありなら `low <= value <= high`）を明確に区別し、近似値を厳密値のように見せない。
- 計算結果は `stdout`、警告はすべて `stderr` に分離する。`--format json` では `stdout` を単一の妥当な JSON ドキュメントのみとし、同じ警告を `warnings` 配列と `stderr` の双方に出す。
- `--calibration` はステートレスに読み込み、入力ファイルや作業ディレクトリへ永続書き込みを行わない。
- 終了コードは `0`（正常終了。警告あり・確保可能ブロック `0` を含む）、`1`（DeepInfer import 失敗や予期しない内部例外）、`2`（CLI 引数・YAML/JSON・境界条件・非対応モデル・`act <= 0` 等の入力・設定エラー。`stdout` に出力せず `stderr` へ原因を出して fail-fast し、入力境界違反は計算前に即終了）とする。

## 作業の共通ルール

- `git status` で既存差分を確認し、他の作業を保持する。1タスクにつき1ブランチ・1 worktree を基本とする。
- 通常の新規作業は、このリポジトリの最新 `main` を基点にする。remote名だけで対象を判断せず、接続先を確認する。
- Scheduler管理のworktreeでは、用意されたブランチで作業し、main同期やブランチ切り替えを行わない。
- 固定ツールチェーンとlockfile（`uv.lock`。初期骨格構築で導入）を使い、無関係な依存更新を混ぜない。
- 一時的な作業スペース（worktree、キャッシュ、テストの一時ディレクトリ）は `~/.cache` 配下に作る。`/private`（`/tmp` を含む）はディスクスペースを逼迫させるので使わない。使い終えたキャッシュや一時ファイルは片付ける。
- 数式・係数・対象コミット（DeepInfer `5537415`）は `docs/SPEC.md`（および付録 A・B）を出典とし、根拠のない数値をコードに埋め込まない。

## 1. 仕様プランニング

- Issue・依頼、`README.md`、`docs/SPEC.md`、既存の実装・テストを読み、要件と矛盾を確認する。矛盾は推測で解消しない。
- DeepInfer 本体の仕様に関わる未確定事項（`live` / `ported` の採否、`get_state_shape` の単位、重みシャーディング式、`dp != ep` や `cp > 1` の扱いなど）は推測で決めず、対象コミット `5537415` のコードまたは実機ログで確認して `docs/SPEC.md`（付録 A・B 等）へ記録する。
- 変更範囲・対象外・依存関係・設計・受け入れ条件（SPEC 8章 AC-1〜AC-8）・テスト方針を、既存の仕様文書または作業計画にまとめる。
- 複雑な計画は planner、設計判断は architect のサブエージェントを活用し、実装を小さな手順に分ける。

## 2. サブエージェントによる仕様レビュー

- 仕様の作成者とは別のサブエージェントに、要件の漏れ・数式や単位の整合性・設計の妥当性・エラー処理・テスト可能性をレビューさせる。
- 妥当な指摘を仕様へ反映し、再レビューする。不採用の指摘には根拠を残す。
- 妥当な未解決指摘がなくなってから、TDD実装へ進む。

## 3. TDD実装（Red → Green → Refactor）

- tdd-guide と進め、受け入れ条件を示すテストを先に書き、意図した理由で失敗することを確認する（Red）。
- テストを通す最小限の実装を行う（Green）。責務・重複・命名を整理し、再度テストを通す（Refactor）。
- 単体（算術・区間演算・バリデータ・フォーマッタ・メモ化）、統合（バックエンド境界・`DEEPINFER_*` 環境変数隔離・YAML 解決）、CLI サブプロセス E2E（AC-1〜AC-8、CPU 専用・ネットワーク遮断、終了コード `0` / `1` / `2`、`stdout` / `stderr` 分離）の該当層で正常系と重要な異常系を検証する。GPU 実機依存は最小 `config.json` とゴールデンフィクスチャで隔離する。
- 入力（CLI 引数、`config.json`、`--calibration` / `--compare` の YAML）は境界で検証し、範囲外・非有限値（`NaN` / `Inf`）・必須キー欠損・`ep % cp != 0`・`--compare` の構成エラーは計算前に終了コード `2` で fail-fast させる（`stdout` に途中出力や警告を混ぜない）。更新や計算結果はイミュータブルな値（DTO）として組み立てる。
- 区間演算の上下限反転（`peak_allocated_high` から `available_low` を算出する等）、`available <= 0` 時の `0` クランプと不足容量（GiB）を含む OOM 警告、`--compare` でのメモ化と構成間非干渉を守る。
- 秘密情報やローカル環境固有の絶対パス・ホスト情報をコード・ログ・ゴールデンフィクスチャへ残さない。
- 挙動変更と同時に関連文書（`docs/SPEC.md`、`README.md`）を更新する。文書のみの変更では実行時テストを増やさず、内容・リンク・数式・スキーマ例の整合性と差分を確認する。

## 4. 検証・品質ゲート

- まず対象テストを実行し、コード変更のPR前には以下のPython品質ゲートと変更領域に対応するCIチェックを実行する。パッケージ骨格・CI整備（Issue `#3` / `#10`）完了後は必須とし、導入前は未導入箇所を明記して未実行を成功扱いしない。

```sh
export TMPDIR="$HOME/.cache/deepinfer-capacity-planner/tmp"
mkdir -p "$TMPDIR"
uv run --frozen ruff format --check .
uv run --frozen ruff check .
uv run --frozen mypy src tests
CUDA_VISIBLE_DEVICES="" \
  uv run --frozen pytest --cov=deepinfer_capacity_planner --cov-branch --cov-report=term-missing --cov-fail-under=80
```

- line・branch coverageは80%以上を維持する（`--cov-branch` での総合閾値に加え、line・branch いずれも 80% 未満に落とさない）。計測結果を記録し、未計測を達成済みと表現しない。
- 性能目標（単一構成 5 秒以内、`--compare` の 2 構成目以降 100 ms/構成以内）と CPU 専用・オフライン動作（ネットワーク遮断下での実行）を該当変更で確認する。
- 依存変更ではlockfile（`uv.lock`）の差分と脆弱性を確認する。DeepInfer 対象コミットや厳密・近似計算式に関わる変更では、ゴールデンフィクスチャとの一致を確認する。
- 失敗は修正して再検証する。GPU実機未接続など環境制約で実行できない検証（実機ゴールデンログ採取など）は理由と未確認範囲を記録し、skipや環境制約による未検証をPASSと報告しない。

## 5. コミット・push・PR作成

- `git diff --check` と差分レビューを行い、秘密情報や無関係な変更（`__pycache__/`、`.pytest_cache/`、`.mypy_cache/`、`.ruff_cache/`、`.coverage`、`.venv/`、一時ファイル等）がないことを確認する。
- 対象ファイルだけをstageし、`<type>: <description>`（または `<type>(<scope>): <description>`）形式でコミットする。
- 接続先・作業ブランチ・送信する差分を確認してpushする。`main` への直接pushやforce pushは行わない。
- 必要な検証が成功してからPRを作成する。環境依存の未検証事項が残る場合はdraftとし、完了扱いしない。
- PRには対応Issue、変更内容と理由、受け入れ条件（AC-1〜AC-8 等）の充足、検証結果、CLI契約・出力スキーマ・精度区分（`exact` / `approx`）への影響、未検証事項を記載する。

## 6. サブエージェントによるPRレビュー・改善ループ

- 実装者とは別の code-reviewer サブエージェントに、最新PR headの差分・`docs/SPEC.md`・受け入れ条件・検証結果をレビューさせる。
- セキュリティや外部入力境界に関わる変更（YAML/JSON 読み込み、ファイルパス解決、環境変数制御、GitHub Actions workflow 等）は security-reviewer にも依頼する。サブエージェントのレビューはGitHub上の承認や必須CIの代わりにしない。
- 指摘を仕様・再現手順・テストで確かめ、妥当な指摘を修正する。不採用の指摘には根拠を残す。
- 修正 → 必要なテスト・品質ゲートの再実行 → コミット・push → 最新headの再レビューを繰り返す。仕様が変わる場合はステージ1・2へ戻る。
- 妥当な未解決指摘がなく、最新headで必要な品質ゲートと必須CIが成功したら、レビュー待ちの成果としてPRと検証結果を報告する。
- merge・release・deployはこのフローに含めず、別途明示された場合だけ行う。PR作成とmerge完了を区別する。
