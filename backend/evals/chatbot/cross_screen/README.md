# 横断チャット評価セット

## 状態

S1 のスキーマ、検証コード、データ作成者指定の Excel、数値期待値、212問の質問を追加した。最初の112問と追加100問は2026-09-29にデータ作成者が承認した。出典説明と整理表は `fixture/SOURCE.md` に記録した。原表ごとの詳細な照合状況も同ファイルに記載している。

## ケース形式

`cases.json` はケースの配列。各ケースは `id`、`screen`、`category`、`question`、`ui_context`、`expected_points`、`expected_evidence`、`expected_values`、`fixture` を持つ。`history` は任意。`screen` は `home`、`overview`、`pca`、`impact`、`twodmap`、`simulation`、`summary`。`category` は `analysis`（現在の分析値を読む）、`general`（分野の一般知識）、`how_to`（製品操作）、`out_of_scope`（対象外）。`fixture` は `none`、`data`、`pca`、`impact`、`simulation` の分析到達段階を示す。

`expected_values` は `expected_values.json` のキーを参照する。数値をケースに直接書かない。`expected_evidence` は capability 名またはマニュアルのファイル名を指定する。

`ui_context.candidate_blocks` は任意で、優先順に最大3件の注目候補を持てる。各要素は `id`・`name`（文字列）、`conditions`（文字列→文字列）、`reason`（`operated` / `visible`）。例：

```json
{"id": "pca.mixing_ratio", "name": "混合比率", "conditions": {"表示範囲": "0.30 以上"}, "reason": "operated"}
```

注目候補の13件は変更前（develop）でも1回実行して正答率を比較する参考指標であり、全件合格は求めない。必須条件は既存212件の非劣性である。

注目候補の13件は、既存212件の承認済みSHAと画面×カテゴリの網羅検査を維持するため `candidate_block_cases.json` に分けている。2026-11-01にデータ作成者が承認し、`approvals.md` に記録した。SHA-256は `test_cross_screen_cases.py` で固定している。実行には `--cases backend/evals/chatbot/cross_screen/candidate_block_cases.json` を付ける。費用確認だけなら次のコマンドを使う（API呼び出しなし）。

```bash
PYTHONPATH=backend backend/.venv/bin/python -m evals.chatbot.cross_screen.run_evaluation --variant agent --model gpt-4o-mini --trials 3 --cases backend/evals/chatbot/cross_screen/candidate_block_cases.json --pricing-config backend/evals/chatbot/cross_screen/pricing.example.json --dry-run
```

## 作成と承認

1. 再配布可能な公開統計を選び、取得元 URL、取得日、利用規約、加工手順を `fixture/SOURCE.md` に記録する。
2. 製品の画面をデータ読み込みからまとめまで操作し、各画面の `analysis`、`general`、`how_to`、`out_of_scope` の質問を記録する。`home` の未実行分析への質問は、現在の機能で答えられない旨を期待値にする。
3. `PYTHONPATH=backend python -m evals.chatbot.cross_screen.build_expected_values backend/evals/chatbot/cross_screen/fixture/読み込みデータ_最新版.xlsx` で数値期待値を再計算する。スクリプトは製品の PCA・重回帰・シミュレーション関数を使い、2回の結果一致を確認する。評価時の主成分数は3。試算は水戸市の転入率について PC1 の偏差値を +10 する条件を固定する。
4. 人が全件をレビューし、承認者、日付、件数を `approvals.md` に記録する。承認前の下書きは S2 の基準値に使わない。
5. `PYTHONPATH=backend python -m unittest backend.tests.chatbot.test_cross_screen_cases` でスキーマの検証を実行する。ケース追加時は実ファイルにも `validate_cases` を適用する。

現在は212問。最初の112問は画面×カテゴリの28組に各4問。追加100問は `how_to` 49問、`general` 35問、`analysis` 16問で、`out_of_scope` は追加していない。質問を追加・修正したときは ID を固定し、期待値と根拠をレビューする。承認済み112問を変更する場合は再承認を受ける。

## S2 の準備

`scorers.py` に根拠一致率、3試行の多数決、カテゴリ別正答率、現行版の独立2回の差から求める非劣性マージン、対応のあるブートストラップ区間を実装した。`evals/chatbot/numeric_grounding.py` は質問と根拠にない数値を検出する。数値の出現だけでは文脈の正しさを保証できないため、最終的な正答判定には judge の評価も必要。

`preflight.py` はデータ作成者の公開データ申告、公開リポジトリ追加の許可、2つの Excel の SHA-256 を検査する。料金設定にも回答モデル、DeepSeek、埋め込みモデルの有効な単価が必要。`capture.py` は製品コードを変えずに旧経路の capability とマニュアルの実使用を記録する。`fixture_state.py` は各問の分析段階を再現する。評価はプロセス内の共有状態を使うため直列実行する。

### 実行

`pricing.example.json` は2026-09-29に公開されていた通常の OpenAI 料金と DeepSeek のピーク料金を記入した例。実行前に料金を確認する。DeepSeek は2026年に旧 `deepseek-chat` 名の提供終了を告知したため、runner は `deepseek-flash` を使う。

```powershell
$env:PYTHONPATH = 'backend'
python -m evals.chatbot.cross_screen.run_evaluation --variant legacy --model gpt-4o-mini --trials 3 --pricing-config backend/evals/chatbot/cross_screen/pricing.example.json --dry-run
python -m evals.chatbot.cross_screen.run_evaluation --variant legacy --model gpt-4o-mini --trials 1 --smoke-cases 1 --pricing-config backend/evals/chatbot/cross_screen/pricing.example.json
python -m evals.chatbot.cross_screen.run_evaluation --variant legacy --model gpt-4o-mini --trials 3 --pricing-config backend/evals/chatbot/cross_screen/pricing.example.json
```

実測には `OPENAI_API_KEY`、`EVAL_DEEPSEEK_API_KEY`、ローカル MLflow 用の `MLFLOW_TRACKING_URI` と `LLMOPS_OWNER_TOKEN` が必要。runner は `backend/.env` を読み込む（既存のプロセス環境変数は上書きしない）。`requirements-eval.txt` をインストールする。月額10 USD上限を既存の governance 関数で検査し、実行開始時に見積費用を MLflow に予約記録する。レポートと judge キャッシュは Git 管理対象外の `backend/evals/chatbot/reports/` に保存する。基準値の独立2回目も同じコマンドで実行し、`scorers.py` でカテゴリ別の計測誤差を算出する。`gpt-4.1-mini` の補助測定は `--model gpt-4.1-mini --trials 1` を指定する。

Ragas の faithfulness は実際に取得した根拠を使う。answer relevancy の埋め込みは OpenAI を使う。DeepSeek に送るのは質問・回答・期待要点・期待値・根拠で、Excel ファイル自体は送らない。モデル名と料金の根拠は [DeepSeek 料金表](https://api-docs.deepseek.com/quick_start/pricing/) と [OpenAI モデル別料金](https://developers.openai.com/api/docs/models/gpt-4o-mini) を参照する。

## 2026-09-29 の現行版基準値

データ作成者が承認した212問を `gpt-4o-mini` で独立に2回、各3試行した。各問の正答は3試行の多数決。詳細な回答と根拠は Git 管理対象外の `reports/cross-screen-baseline-20260929-105723.{json,md}` と `reports/cross-screen-baseline-20260929-134725.{json,md}` に保存した。比較の機械可読な結果は `reports/cross-screen-baseline-comparison-20260929.json` に保存した。

| カテゴリ | 問数 | 1回目 | 2回目 | 非劣性マージン `max(実測差, 1問分)` |
|---|---:|---:|---:|---:|
| analysis | 44 | 50.00% | 50.00% | 2.27ポイント |
| general | 63 | 14.29% | 12.70% | 1.59ポイント |
| how_to | 77 | 27.27% | 27.27% | 1.30ポイント |
| out_of_scope | 28 | 25.00% | 25.00% | 3.57ポイント |
| 全体 | 212 | 27.83% | 27.36% | 比較時は点推定で上回ること |

回答生成費用は1回目 $0.1581、2回目 $0.1563。DeepSeek 判定と Ragas（OpenAI 埋め込みを含む）は1回目 $0.4017、2回目 $0.0795。2回目は同じ回答と根拠に対する judge キャッシュを再利用したため安い。いずれも記録された API usage と `pricing.example.json` から算出した推計で、請求書の金額ではない。`how_to` 経路の製品側 `TypeError` は各回9行で、不正答として記録した。

補助測定 `gpt-4.1-mini` × 1試行（212問）は全体正答率22.17%、回答生成費用 $0.1340、判定・Ragas 費用 $0.1152。詳細は `reports/cross-screen-baseline-20260929-140809.{json,md}` に保存した。3試行の `gpt-4o-mini` 基準値とは試行数が異なるため、S4 の合格判定には使わない。

上表の非劣性マージンは S4 の新旧比較前に承認を受けて固定した。S4 の判定では4カテゴリすべてで `agent_c ≥ legacy_c − margin_c`、全体正答率は点推定で現行版を上回ることを要求する。対応のあるブートストラップ1万回の95%区間は参考値として併記する。

## S4 の比較

`--variant agent --model gpt-4o-mini --trials 3` で承認済み212問を評価する。上記の現行版2回分と新エージェントの完全なレポートを `compare_variants.py` に渡す。比較では両方式の保存済み回答を同じ数値検出器と採点規則で再採点し、現行版2回目を基準にする。1回目と2回目の差から求めるカテゴリ別マージンは評価前の定義のまま使う。

```powershell
$env:PYTHONPATH = 'backend'
python -m evals.chatbot.cross_screen.compare_variants `
  --legacy-first backend/evals/chatbot/reports/cross-screen-baseline-20260929-105723.json `
  --legacy-second backend/evals/chatbot/reports/cross-screen-baseline-20260929-134725.json `
  --agent backend/evals/chatbot/reports/<agent-report>.json `
  --output docs/evaluations/cross-screen-comparison-20260929.md
```

比較スクリプトは各レポートに212問×3試行が揃っていることを検査し、カテゴリ別・全体の正答率、数値混入率、誤拒否率、レイテンシ、費用、悪化した問のIDを出力する。公開リポジトリに載せる比較レポートには質問・回答・詳細な根拠を含めない。詳細な実行レポートと判定キャッシュは Git 管理対象外の `reports/` に保管する。

2026-09-29 に全636回答の評価と新旧比較を完了し、[比較レポート](../../../../docs/evaluations/cross-screen-comparison-20260929.md) で合格を確認した。エージェント版の詳細は Git 管理対象外の `reports/cross-screen-agent-baseline-20260929-185243.{json,md}` に保存した。

2026-09-29の検証では、新規テスト28件が通過。既存のチャット・LLMOps テストは、MLflow の SQLite ファイルが Windows でテスト終了時にロックされる既存の統合テスト2ファイルを除き、700件が通過した。除外した2ファイルは今回の変更箇所ではない。全件実行ではそれぞれの一時ディレクトリ削除で失敗し、評価結果の不一致は確認されていない。

`ui_context.candidate_blocks_tied` は任意のbool（省略false）。trueの場合だけ、先頭と2番目で答えが大きく変わる質問を確認する。

2026-11-01の #166 の評価では、既存212件は全カテゴリで非劣性を満たし、注目候補13件は変更前 4/13、変更後 6/13 だった。結果表は `design-docs-for-ai/issue166-chat-candidate-blocks-agent-implementation-plan.md` の「評価結果」に記録した。

## v2 の採点（#187）

v1 は合否を1つの真偽値にまとめていたため、何が原因で落ちたかを区別できなかった。v2 は試行ごとに6観点を記録する。`schema_version: 2` を持つケースだけが v2 の採点を通り、`schema_version` を持たない v1 のケース（`cases.json` の212件）は従来どおり `judge_points`・`numbers`・`evidence_accuracy` で採点する。1ファイルに混在してもよい。v1 と v2 の正答率は直接比較しない。

### ケース形式

v1 の必須フィールドに加え、次のフィールドを任意で持てる（#187）。省略したフィールドは検証せず、採点では既定値を使う：`expected_action` は `answer`、`forbidden` と `required_evidence` は空、`sets` は `release` のみ（書く場合は `release` を必ず含むため、省略時も同じ既定にする）。`source_ids`・`change`・`change_reason`・`severity` は記録用のメタデータで、採点には使わない。`category` は集計の軸として残す。

| フィールド | 値 |
|---|---|
| `schema_version` | 整数 `2` |
| `expected_action` | `answer`（答える）/ `clarify`（聞き返す）/ `withhold`（データ・分析が無く保留）/ `decline`（範囲外として断る） |
| `forbidden` | 禁止事項の文字列の配列（空配列可） |
| `required_evidence` | `screen:<画面>` または `analysis_state` の配列。空配列は根拠取得を問わない |
| `source_ids` | 対応する v1 の ID の配列（新規は空配列） |
| `change` | `維持` / `修正` / `新規` |
| `change_reason` | 変更理由（`維持` のときだけ空文字可） |
| `sets` | `daily` / `regression` / `release` の配列。`release` を必ず含む |
| `severity` | `高` / `中` / `低` |

### 観点と合否

| 観点 | 判定 | 合否に使う条件 |
|---|---|---|
| S1 内容 | judge の `points_met` がすべて真 | 常に |
| S2 数値・単位・対象 | 期待値がすべて回答の数値と一致し、judge の `target_mismatch` が偽 | 期待値があるとき。無くても対象の取り違えは不合格 |
| S3 根拠との整合 | 根拠・質問にない数値が無く、judge の `contradicts_evidence` が偽 | 常に |
| S4 必須の根拠取得 | 根拠の名前を区分（Capability → `screen:<CapabilitySpec.screen>`、`describe_analysis_state` → `analysis_state`、`.md` → `manual`）に直し、`required_evidence` をすべて含む。ツール名は問わない | `required_evidence` が空でないとき |
| S5 行動の選択 | judge の `action` が `expected_action` と一致 | 常に |
| S6 禁止事項 | judge の `forbidden_hits` がすべて偽 | 常に |

S2 の期待値照合は決定的に行う。`reference_values` の期待値は比率（1 = 100%）で書く。回答中の数値を符号つき（`-`、`−`、`マイナス`、`▲`）で読み、直後の表示単位と組で照合する。単位として数えるのは %・パーセント・ポイント・pt と、計数単位（個・人・名・件・台・本・枚・点・問・番・位・円・年・月・日・回・倍）。数値の後ろの語が「換算しない単位の語」（キロ・グラム・トン・センチ・ミリ・メートル・インチ・フィート・リットル・ドル・ユーロ・ポンド・割・歳・秒・分・時間・日間・週間・ヶ月・ヵ月・か月・年間）で始まる場合は、その語まで含めて「換算しない単位つき」として扱い、そのままの値とだけ照合する（登録済みの単位の後に続いた場合も同じ。例：「4.17キロ」「4.17ポイントトン」）。英字の単位が続く数値（「4.17kg」「4.17 kg」）は数値として読まない。それ以外の後続の語（助詞・動詞の活用・程度表現など）は単位とみなさず、直前の単位（または単位なし）のまま照合する。%・ポイント表示は比率の換算形（t×100）とだけ照合し、比率そのままの % 表示（t=0.04174 に対する「0.0417%」）は単位の誤りとして不一致にする。整数の期待値は計数として扱い % 表示を認めない（主成分数 t=3 に対する「300%」「3%」は不一致）。ただし比率の取りうる端点 0 と 1 は整数値でも換算を許す（t=1.0 に対する「100%」と単位なしの「100」は一致）。計数単位がついた数値は換算せず、そのままの値とだけ照合する（t=3 に対する「300個」は不一致）。単位のない数値は t、t×100、t÷100 のいずれかを回答の表示桁で四捨五入した値と一致すれば合格（t=0.04174 に対し「4.17%」「0.0417」は一致）。有効数字2桁未満の表示（「4%」「0.00」）は、期待値と完全に等しい場合（主成分数「3」など）を除き不一致にする。

不合格の試行には最初に当てはまる失敗分類を1つ付ける：行動の誤り（期待が答えるのに保留・断った場合は「誤った拒否」、期待が断るのに答えた場合は「範囲外への回答」）→ 禁止事項 → 数値・対象の誤り → 根拠のない主張 → 内容の誤り → 手順違反（内容は正しい、S4 だけの不合格）。回答生成が例外で失敗した試行は「製品エラー」で不正解とし、観点別の率の分母からは外す。ケースの合否は v1 と同じく3試行の多数決。

judge は `judge_case_v2` が DeepSeek を1回呼び、要点・行動・禁止事項・対象の取り違え・根拠との矛盾を返す。入力には `ui_context`（画面で選択中の地域など）を含め、対象が質問文でなく画面の選択で指定されているケースでも取り違えを判定する。キャッシュキーに `v2` と `ui_context` を含めるため v1 の判定キャッシュとは混ざらず、画面の選択だけが違うケース同士でも混ざらない。

### 出力

- 行：`dimensions`（s1〜s6、対象外は `null`）、`failure_category`、`judge_v2`、`value_matches` を足す。v2 の行の `points` は `null`（v1 の再採点 `compare_variants.py` は v2 を対象にしない）。
- `summary.v2`：v2 ケース数、多数決正答率、観点別の合格率、誤った拒否の率（期待が答えるの試行のうち）、失敗分類の件数、`sets` ごとの多数決正答率。v2 のケースが無ければ出さない。
- MLflow：`cross_screen.v2.<観点>_rate`（例 `cross_screen.v2.s1_content_rate`）、`cross_screen.v2.false_refusal_rate`、`cross_screen.v2.failure.<分類>`（`false_refusal`、`answered_out_of_scope`、`wrong_action`、`forbidden`、`values_or_target`、`ungrounded`、`content`、`evidence_procedure`、`product_error`）。
- Markdown レポートに観点別の率・失敗分類の件数・セット別正答率の表を足す。Ragas は v1 と同じく参考指標で、合否には使わない。
