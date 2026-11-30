# 望ましい向きの評価（Issue #139）

AI 解説とチャットボットが、変数の **望ましい向き**（住民の暮らしにとって、値が大きいほど望ましいか小さいほど望ましいか）を取り違えていないかを自動で判定する。Issue #139 の合格基準である。

承認済みの横断評価セット `evals/chatbot/cross_screen/` は、212 問の件数と SHA-256 がテストと比較スクリプトで固定されているため、そこには足さずにこのディレクトリに置く。

## ケースの形式

`direction_cases.json` は JSON 配列で、各要素は次のキーを持つ。

| キー | 説明 |
|---|---|
| `id` | 一意な ID。`<surface>-<地域のローマ字>-<観点>` |
| `surface` | `overview_explanation` / `impact_gap_explanation` / `impact_contribution_explanation` / `summary_explanation` / `chat` |
| `fixture` | 固定ブックをどの段階まで適用するか。`data` または `impact`（主成分数 3） |
| `region` | 対象地域。`impact_contribution_explanation` では `null` |
| `question` | judge に渡す、何を生成したかの説明 |
| `expected_points` | 満たすべき要点。judge（DeepSeek、temperature 0）が1項目ずつ真偽を返す |
| `ui_context` | `chat` のみ必須。`{"screen", "region", "target"}` |
| `history` | `chat` のみ任意。`[{"role": "user" \| "assistant", "content": str}]` |

## 実行

`backend/.env` に `OPENAI_API_KEY`、`EVAL_DEEPSEEK_API_KEY`、`MLFLOW_TRACKING_URI`、`LLMOPS_OWNER_TOKEN` が必要。料金表は `evals/chatbot/cross_screen/pricing.example.json` を、実行日に公式の料金と照合してから使う。

```bash
cd backend
PYTHONPATH=..:. .venv/bin/python -m evals.premises.run_direction_evaluation \
  --pricing-config evals/chatbot/cross_screen/pricing.example.json --dry-run
PYTHONPATH=..:. .venv/bin/python -m evals.premises.run_direction_evaluation \
  --pricing-config evals/chatbot/cross_screen/pricing.example.json --trials 3
```

`--surface` を繰り返し指定すると、対象を絞れる。`summary_explanation` は、画面と同じく同じ地域の現状把握の解説を先に生成し、それを入力にしてまとめを生成する（1 試行で OpenAI を 2 回呼ぶ）。`chat` はチャットボットのエージェントを通すので、モデルは既定の `gpt-4o-mini` に固定され、`--model` は効かない。

## 合格基準

全ケースが、3 試行の多数決で合格すること。1 試行の合格は、`expected_points` をすべて満たすこと。終了コードは、全ケース合格なら 0、1 件でも不合格なら 1。

レポートは `evals/chatbot/reports/premises-direction-<日時>.json` に保存される（Git 管理外）。
