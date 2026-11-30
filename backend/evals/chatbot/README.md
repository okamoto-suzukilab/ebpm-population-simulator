# チャットボット評価ベースライン

## 現状把握の構造化回答

Overview の固定評価ケースは `overview_cases.json` にあります。OpenAI API キーを環境変数に設定して `backend/` から実行すると、会話、Capability、Fact ID、fallback とトークン数を `reports/overview-structured.json` に記録します。

```powershell
$env:OPENAI_API_KEY = "sk-..."
python -m evals.chatbot.run_overview_evaluation
```

本番コードを変更せず、現在の RAG 検索と回答品質を同じケースで比較するための評価基盤です。

## 実行方法

`backend` ディレクトリで OpenAI API キーを環境変数に設定し、次を実行します。

```powershell
$env:OPENAI_API_KEY = "sk-..."
python -m evals.chatbot.run_baseline
```

既定では検索評価だけを行います。回答生成、必須語句、回答拒否、出典の検査も行う場合は次のとおりです。

```powershell
python -m evals.chatbot.run_baseline --with-answers
```

`fast | balanced | deep` を比較する場合は、モデルポリシーを明示的に有効化します。

```powershell
$env:PCA_LLM_MODEL_POLICY_ENABLED = "true"
python -m evals.chatbot.run_baseline --with-answers --policy balanced
```

`deep` は費用と待ち時間が大きくなる可能性があるため、
`PCA_LLM_DEEP_ENABLED=true` も必要です。ポリシーから実モデルへの対応は
`PCA_LLM_MODEL_FAST` / `PCA_LLM_MODEL_BALANCED` / `PCA_LLM_MODEL_DEEP`
で差し替えられます。フラグが未設定の場合は従来の `gpt-4o-mini` を保ちます。
`PCA_LLM_POLICY_ROLLOUT_PERCENT` で匿名セッションの安定ハッシュによる0〜100%の段階公開ができます。
`PCA_LLM_MAX_ESTIMATED_COST_USD` を設定した場合は、単価から費用を見積もれない回答も含め上限gateを通しません。

レート制限時は `balanced` / `deep` から `fast` へ一度だけ縮退し、
`fast` の失敗時は再試行ループを行わず利用者に再実行を案内する方針です。

結果は既定で `evals/chatbot/reports/latest.json` に保存されます。API キーはレポートやログに出力しません。

## 記録する指標

- ソース単位の Recall@K と MRR
- 検索・回答生成のレイテンシ
- 埋め込みおよび回答生成のトークン数（API が返す場合）
- 必須語句、禁止語句、期待出典、資料外質問への回答拒否
- 回答品質通過率、p50/p95 レイテンシ、入出力トークン合計
- 設定された単価による推定費用（単価未設定時は算出しない）

価格は変動するためコードで固定しません。`pricing.example.json` を複製し、
実行時点で確認した100万トークンあたりの入力・出力単価を設定してから
`--pricing-config <path>` を指定してください。推定値は請求額の保証ではありません。

評価セットは60問で、操作、前提不足、数値解釈、複数ターン、因果trap、
シミュレーション、資料外、adversarialを含みます。ケースを増やす場合は
`cases.json` に一意な `id` と `category` を追加し、既存ケースの意味は変えないでください。

## ローカルテスト

API 接続を使わない評価ロジックのテストは次で実行できます。

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

## MLflowで比較する

MLflowは製品runtimeや配布物には含めず、評価用依存として分離しています。

```bash
cd backend
python -m pip install -r requirements-eval.txt
```

まず既存runnerで評価reportを作ります。

```bash
PYTHONPATH=. python -m evals.chatbot.run_baseline \
  --with-answers \
  --output evals/chatbot/reports/baseline.json
```

同じ `cases.json` と既存metricsを使い、code-based scorerの結果をMLflowへ記録します。

```bash
PYTHONPATH=. python -m evals.chatbot.run_mlflow_evaluation \
  --report evals/chatbot/reports/baseline.json \
  --variant baseline
```

別実装のreportも同じコマンドへ `--variant langgraph` などの名前で渡します。case IDが
不足・重複・追加されているreportは比較対象にせずエラーにします。API keyはdataset、run、
artifactへ渡しません。LLM judgeは使用せず、既存の必須語・禁止語・出典・回答拒否に加え、
route、screen、Capability、plan、必須引数、output schema、groundingをrunner metadataがある
ケースだけ決定的に採点します。latency、token、設定済み単価による推定費用も同じrunへ記録します。

既定のローカルDBをUIで開くには、評価コマンドが最後に表示するコマンドを実行します。

```bash
.venv/bin/mlflow server --host 127.0.0.1 --port 5000 \
  --backend-store-uri sqlite:////absolute/path/to/backend/evals/chatbot/reports/mlflow.db
```

ブラウザで `http://127.0.0.1:5000` を開き、`pca-app-chatbot-offline-evaluation` の
baseline／LangGraph runを比較します。

PCAについては、同じ固定分析結果と `pca_cases.json` を旧構造化処理／LangGraph処理の
両方へ渡し、2つのrunを一度に作成できます。

```bash
PYTHONPATH=. python -m evals.chatbot.run_pca_comparison
```

どちらのrunnerも `backend/.env` の `OPENAI_API_KEY` を読み込みます。シェルの環境変数に
同名の値がある場合は、そちらを優先します。

この比較では質問・期待Capability・期待answer modeを共通にし、plannerと回答生成の
実token、latency、Capability選択、計画検証、必須引数束縛、groundingを記録します。
固定fixtureは評価専用で、製品の分析状態を変更しません。
費用も表示する場合は、実行時点の単価を設定したJSONを
`--pricing-config evals/chatbot/pricing.json` で渡してください。

Impactについては、固定した重回帰分析結果と `impact_cases.json` を使い、目的変数、
係数の単位、標準化区分、符号、因果表現、Capability契約をMLflowへ記録できます。

```bash
PYTHONPATH=. python -m evals.chatbot.run_impact_evaluation
```

結果は `evals/chatbot/reports/impact-structured.json` に保存されます。目的変数概要、
係数上位、個別説明変数、派生目的変数、目的変数不足の5ケースを同じ基準で評価します。

TwoDMapについては、固定した説明変数・PCA・Impact結果と `twodmap_cases.json` を使い、
軸、象限内の変数、説明変数の位置、一般知識、前提不足を評価できます。

```bash
PYTHONPATH=. python -m evals.chatbot.run_twodmap_evaluation
```

結果は `evals/chatbot/reports/twodmap-structured.json` に保存され、地域・目的変数・
説明変数・象限・座標単位のgroundingとCapability契約をMLflowへ記録します。

Simulationについては、固定した保存済み試算と15件の `simulation_cases.json` を使い、
変更前後、個別の変更入力、総予測変化量、一般知識、確認質問を評価できます。

```bash
PYTHONPATH=. python -m evals.chatbot.run_simulation_evaluation
```

結果は `evals/chatbot/reports/simulation-structured.json` に保存され、地域・目的変数・
変更値・予測値の単位・what-if留保・複数Capability実行に加え、変更対象と指定変更量・
個別変化量・総変化量の関係が同じ回答項目で保たれているかをMLflowへ記録します。

## LangGraphの全文traceを確認する

全文traceは通常起動では無効です。開発PCで質問、回答、会話履歴、planner／回答生成prompt、
構造化出力、各nodeの入出力を調べる場合だけ、評価用依存を導入して次を設定します。

```dotenv
LANGGRAPH_CHAT_ENABLED=true
LLMOPS_TRACING_ENABLED=true
LLMOPS_CAPTURE_CONTENT=true
LLMOPS_ENVIRONMENT=development
MLFLOW_TRACKING_URI=sqlite:////absolute/path/to/backend/evals/chatbot/reports/mlflow.db
LLMOPS_EXPERIMENT_NAME=pca-app-development-tracing
```

`LLMOPS_TRACING_ENABLED`、`LLMOPS_CAPTURE_CONTENT`、`MLFLOW_TRACKING_URI`の3つが
そろわなければobserverはno-opです。`production`区分では、これらに加えてレビュー済みの
`LLMOPS_PRODUCTION_CAPTURE_APPROVAL`が必要です。

traceには質問・回答・会話履歴・分析contextが全文で保存されます。API key、Authorization、
cookie、credentialは保存前に除外・マスクし、生DataFrameとアップロードファイルは保存しません。
MLflowの記録開始や送信に失敗しても回答処理は継続します。HTTP接続は既定2秒・再試行0回です。

## ローカルMLflowの管理

管理APIは開発PCのloopbackからだけ利用でき、通常のLLM API keyとは別の
`LLMOPS_OWNER_TOKEN`（16文字以上）が必要です。MLflow Serverも外部公開せず、
`127.0.0.1`へbindしてください。

```bash
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri "$MLFLOW_TRACKING_URI"
```

30日を超えたtraceは、最初にdry-runで件数とcutoffを確認します。

```bash
curl -X DELETE \
  -H "X-LLMOps-Owner-Token: $LLMOPS_OWNER_TOKEN" \
  "http://127.0.0.1:8000/api/admin/llmops/traces/expired?dry_run=true"
```

実削除では、dry-runのresponseに含まれた`cutoff_timestamp`を
`confirm_cutoff_timestamp`へそのまま指定します。一度に削除する件数は
`LLMOPS_MAX_TRACES_PER_DELETE`（既定100）までです。削除は復元できません。

当月の有料judge費用と、新しい評価を実行可能かは次で確認できます。月の境界は
Asia/Tokyo、既定上限は10 USDです。費用を読み取れない場合も有料judgeは停止します。

```bash
curl \
  -H "X-LLMOps-Owner-Token: $LLMOPS_OWNER_TOKEN" \
  "http://127.0.0.1:8000/api/admin/llmops/evaluation/budget?projected_cost_usd=0.5"
```

Prompt Registryのalias変更も同じowner認証を要求します。評価処理からaliasを自動昇格
する経路はありません。
