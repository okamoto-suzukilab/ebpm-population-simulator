# LangGraphとMLflowで構造化チャットを運用可能にする

- Issue: ユーザー依頼による内部計画
- Status: in-review
- Reviewer: 未定

## 背景

`docs/design/PLAN-chatbot-intelligence.md` で計画した構造化チャットを、PCAだけでなく Overview、Impact、4象限、Simulation、Summary へ拡張する。あわせて、質問を受けてから回答を返すまでの判断を追跡し、prompt・model・コードの変更を同じ評価セットで比較できるLLMOps基盤が必要である。

参考実装 ローカルの参考実装 は、LangGraphによるagent、MLflow Tracing、GenAI Evaluation、Prompt Registry、feedback、token・cost監視を章ごとに分離している。この責務分離は採用する。一方、参考実装のReAct型tool loop、Milvus、環境変数からのAPI key取得、会話checkpointerは、現在の製品契約と配布方式にはそのまま適用しない。

### 確認済みの現状

- 製品はFastAPIの単一プロセス・インメモリ状態で、DBを持たない。
- API keyはリクエスト単位で受け取り、保存しない契約である。
- 手動検索は同梱した `index.json` とOpenAI embeddingを使い、PyInstallerにも索引を含めている。
- PCAには、質問計画、Capability登録、計画検証、実行、Fact生成、回答検証までの構造化経路がある。
- Overview、Impact、TwoDMap、Simulationにはread-only adapterがあるが、PCAと同等のCapability経路ではない。Summary adapterはない。
- `backend/evals/chatbot/cases.json` には60件以上の評価ケースがあり、検索、回答、latency、token、推定費用を集計する独自コードがある。
- `PromptContract` はローカルコード内でprompt名、temperature、token上限、出力形式を管理している。
- `requirements.txt` とPyInstaller specにはLangGraph、LangChain、MLflowはまだ含まれていない。

## やること

- 既存の構造化処理を、型付き状態と明示的な分岐を持つLangGraphへ段階移行する。
- Capability Registryと計画検証を実行権限の境界として維持し、登録済みread-only Capabilityだけを実行する。
- 既存のローカルRAGをLangGraphのmanual retrieval nodeとして再利用する。
- MLflowで開発時のtrace、offline evaluation、prompt version、品質・latency・token・cost比較を扱えるようにする。
- trace送信停止中やMLflow Server障害時も、利用者への回答を継続できるようにする。
- PCA以外の各画面を、共通のCapability・Fact・検証契約へ順次移行する。
- 一般的な統計用語の質問は、分析実行状態を要求せず、承認済みknowledgeから回答できるようにする。
- テスト段階では、質問全文、生成回答全文、APIへ渡された会話履歴、自治体名、分析根拠を開発用traceへ保存し、失敗原因と回答品質を確認できるようにする。

## やらないこと

- 初期PRで全画面を一括移行しない。
- LangGraphに任意のtool選択、外部Web検索、書込み操作、分析再実行を許可しない。
- PCA、重回帰、4象限、Simulationの分析式や正本データを変更しない。
- 初期段階でMilvus、Chroma、外部vector DBへ移行しない。
- MLflow Server、tracking DB、artifact storeをSupportTool.exe／SupportTool.appへ同梱しない。
- MLflowが利用できないことをchat APIの失敗理由にしない。
- API key、Authorization header、環境変数の秘密情報は、テスト段階を含むすべての環境でtraceへ保存しない。
- デプロイ前に本文保存、匿名化、保存期間、閲覧権限を改めてレビューし、本番設定を明示的に決定する。
- Prompt Registryのaliasを本番アプリがリクエストごとに直接取得しない。
- LLM judgeの点数だけでpromptを自動昇格しない。
- 初期段階でユーザー横断の会話永続化やLangGraph checkpointerを追加しない。

## 設計概要

LangGraphは「自由に行動するagent」ではなく、既存の安全な処理順を明示するworkflow engineとして使う。LLMが出したOperationPlanは、Capability Registry、object、metric、required argumentsに対して検証され、検証済みの計画だけが実行nodeへ進む。

MLflowはworkflowの外側に置く観測・評価層とする。製品の正しさはCapability schema、Fact schema、Evidence Checker、通常のunit／contract testで保証し、MLflowは実行経路の可視化、回帰比較、prompt lifecycle、任意の人手評価を担う。

```mermaid
flowchart LR
    UI["Chat UI"] --> API["POST /api/chat"]
    API --> G["LangGraph workflow"]
    G --> R["route"]
    R -->|操作案内| M["manual retrieval"]
    R -->|一般知識| K["approved knowledge"]
    R -->|分析解釈| P["plan"]
    P --> V["validate plan"]
    V -->|valid| E["execute registered capabilities"]
    V -->|invalid| F["clarify / explicit error"]
    E --> B["build facts"]
    M --> A["generate answer"]
    K --> A
    B --> A
    A --> C["validate claims"]
    C -->|pass| OUT["structured response"]
    C -->|fail once| A
    C -->|fail twice| SAFE["safe deterministic fallback"]
    G -. "content-filtered spans" .-> O["optional MLflow observer"]
    O --> T["Tracing"]
    O --> Q["Offline evaluation"]
    O --> PR["Prompt Registry"]
```

## 処理の流れ

1. API requestから `message`、直近history、`ui_context`、リクエスト内API keyを受け取る。
2. route nodeが操作案内、一般知識、分析解釈、比較、Simulation、資料外へ分類する。
3. 操作案内は既存ローカル索引を検索する。一般知識は承認済みknowledgeだけを参照し、分析状態を要求しない。
4. 分析解釈はscreen別plannerがOperationPlanを生成する。
5. validation nodeがCapability名だけでなく、object、metric、required arguments、screenでの許可範囲を検証する。不足Capabilityや不足引数を黙って捨てない。
6. execution nodeは検証済み計画だけを受け取り、Registryにhandlerが存在するread-only Capabilityだけを実行する。
7. Fact builderが出力を許可済みfieldだけへ正規化し、provenance、unit、interpretation limitを付与する。
8. answer nodeがmanual evidence／一般knowledge／analysis factsのうちrouteに必要なものだけを使って回答案を生成する。
9. claim validatorがcitation、数値、単位、地域、対象指標、主成分番号、因果表現、出力schemaを検査する。
10. 失敗時は検証理由付きで一度だけ再生成する。再失敗時は決定的な安全回答へ縮退し、loopを終了する。
11. テスト段階では各nodeの入出力と実行metadataを、API keyなどのcredentialを除外して任意のMLflow observerへ渡す。observer失敗は記録可能な範囲で握り、chat responseへ波及させない。

### Loop上限

LangGraphの条件edgeで再生成を最大1回に固定する。tool nodeからplannerへ無制限に戻すedgeは作らない。workflow stateに `attempt_count` と `terminal_reason` を持ち、すべての分岐が成功、確認要求、明示error、安全fallbackのいずれかで終了することをgraph contract testで固定する。

## データと状態

### Graph state案

```python
class ChatWorkflowState(TypedDict):
    request_id: str
    screen: str | None
    region: str | None
    target: str | None
    intent: str | None
    question_plan: dict | None
    validation_errors: list[dict]
    capability_results: list[dict]
    manual_evidence: list[dict]
    facts: list[dict]
    answer_draft: dict | None
    answer: dict | None
    attempt_count: int
    terminal_reason: str | None
    context_version: str | None
```

- API keyはGraph stateへ入れない。node実行時のrequest-scoped runtime dependencyとして渡す。
- historyは回答生成には必要最小限をinputへ渡す。テスト用traceにはAPI requestで受け取った会話履歴を全文保存するが、Graphの永続checkpointerは作らない。
- nodeはstateを直接変更せず、更新差分を返す。
- 初期版はcheckpointerなしでcompileし、現在と同じstateless requestを維持する。
- `request_id` はランダムな相関IDであり、利用者や自治体を復元できる値にしない。
- MLflow tracking storeは製品の分析状態DBではなく、開発・運用観測用の外部系として扱う。

## MLflow LLMOps

### Tracing

MLflow公式のLangGraph連携は `mlflow.langchain.autolog()` でgraph実行を自動traceできる。テスト段階では質問、回答、会話履歴、各nodeの入出力を含む全文traceを保存し、route誤判定、文脈の取り違え、回答loop、grounding失敗を追跡する。ただしautolog任せにはせず、requestの `api_key`、Authorization header、環境変数、credentialらしい値をtraceへ渡さないfilterを必須にする。

全文保存は、開発用MLflow Serverと明示的なcontent capture設定がそろった場合だけ有効にする。テストでは保存を有効にし、本番ではデプロイ前のステークホルダー承認を記録したrelease設定がある場合だけ有効にする。

### 所有者と運用場所

- MLflow Serverは開発PC上で起動し、loopback interfaceだけにbindする。
- 開発・テスト段階の閲覧者、管理者、評価費用の管理者、Prompt Registryの昇格承認者は開発者本人1名とする。
- trace閲覧、削除、evaluation実行、prompt alias変更などの管理操作を第三者へ付与しない。
- 本番でも質問・回答・履歴を保存する前提で設計を進めるが、実際のデプロイ前にステークホルダーと保存内容、利用者への説明、権限を再確認する。

テスト段階で保存する項目:

- graph version、prompt contract version、model policy
- screen、intent、answer mode
- 実行したCapability名と件数
- validation error code、terminal reason、claim checkの成否
- latency、retry回数、input/output/total token、推定費用
- manual chunk ID、index version、context versionの不可逆hash
- 質問全文、生成回答全文、APIへ渡された会話履歴
- route／planner／generatorへ渡したpromptと構造化出力
- 自治体名、Fact、Capability出力など、回答再現に必要な分析context

すべての環境で保存しない項目:

- API key、Authorization header、環境変数の秘密情報
- cookie、session token、MLflowやLLM providerのcredential
- 必要性のない生DataFrame全体やアップロード元ファイルそのもの

MLflowのmasking hookは送信前にspanを書き換えられるため、API keyやcredentialの防御層として利用する。ただしmaskingだけに依存せず、request-scoped API keyは最初からGraph state、span input、attributeへ渡さない。設定は通常起動で `LLMOPS_TRACING_ENABLED=false`、テスト環境で明示的にtrueとする。tracking URI未設定、timeout、送信errorではno-opにする。

### Offline evaluation

既存の `backend/evals/chatbot/cases.json` と独自metricsを正本として残し、MLflowの `mlflow.genai.evaluate()` から同じrunnerを呼べるadapterを追加する。最初にcode-based scorerを使い、次を決定的に採点する。

- route／screen／Capability選択の一致
- OperationPlanのvalidation結果
- required argumentsの束縛
- capability output schema
- citation precision、manual retrieval recall@k
- 数値、単位、地域、target、主成分番号の一致
- 因果断定、根拠なし断定、資料外回答の抑制
- schema valid、空回答、loop回数
- latency、token、推定費用

`Correctness`、`RetrievalGroundedness`、Guidelines等のLLM judgeは、自然さ、分かりやすさ、質問への直接性を補助評価するために使う。domain contractの合否はcode-based scorerを優先し、judge単独ではrelease gateを通さない。実利用traceを評価datasetへ入れる場合は、人間が内容と匿名化を確認してから明示的に追加する。

LLM judgeを含む評価費用の月次上限は10 USDとし、開発者本人が管理する。各evaluation runに推定費用と実績tokenを記録し、当月累計が上限へ達した場合は新しいLLM judge評価を停止する。費用を発生させないcode-based scorerと通常のunit／contract testは継続できるようにする。月次集計の基準timezoneは製品運用と同じAsia/Tokyoとする。

### Prompt Registry

MLflow Prompt Registryのimmutable versionとaliasは、prompt比較、承認、rollbackに使う。ただし製品runtimeが毎回 `@production` をnetwork取得すると、MLflow障害が製品障害になる。次の二段階に分ける。

1. 開発・評価時にPromptContractをRegistryへ登録し、candidate versionを評価する。
2. 人間承認後、固定versionのtemplate、model config、response format、hashをローカルmanifestへ同期し、アプリは同梱manifestを読む。

本番aliasの変更だけでexeの挙動を遠隔変更する機能は初期導入しない。alias昇格は評価結果と人間承認を必要とし、rollbackは以前に承認した固定versionへ戻す。

開発・テスト段階のalias昇格とrollbackを承認・実行できるのは開発者本人だけとする。評価処理が自動的にaliasを変更する経路は作らない。

### 保存期間と削除

- trace、質問、回答、会話履歴、analysis contextの保存期間は作成から30日とする。
- 30日を超えたtraceは、管理用routeからMLflowの `MlflowClient.delete_traces()` を呼んで完全削除する。archiveは閲覧可能なまま残るため、保存期間の実現手段には使わない。
- 削除routeは開発PCのloopbackからだけ利用でき、通常のchat APIとは別のowner-only管理credentialを要求する。
- 削除対象は設定済みexperimentと30日以前のtimestampに固定し、利用者入力で任意のtracking URIやexperimentを指定させない。
- 最初に `dry_run` でcutoff、対象件数、最古／最新timestampを確認し、同じ条件を明示確認してから削除する。
- 削除は不可逆なので、一度の処理件数に上限を設け、件数と実行時刻だけを監査metadataとして残す。削除した本文やtrace ID一覧は別保存しない。
- 初期運用は開発者本人が月次でrouteを実行する。30日超過traceが残っている場合はMLflow運用確認で警告し、デプロイ時には自動実行の要否を再検討する。

### Feedbackと監視

初期段階はoffline evaluationと全文を含む開発traceを優先する。回答への👍／👎、理由選択、traceへのfeedback紐付けは後続PRとする。質問・回答本文は一つのtrace内に保存し、feedback登録時に重複保存しない。online LLM judgeは費用とjudge用credential管理を決めるまで無効とする。

## インターフェース

既存 `POST /api/chat` の公開responseは維持し、LangGraphの内部stateを公開しない。必要な場合のみ互換的なoptional fieldを追加する。

```json
{
  "answer": "Markdown本文",
  "sources": [],
  "citations": [],
  "caveats": [],
  "suggested_questions": [],
  "answer_mode": "analysis_interpretation",
  "context_version": "..."
}
```

運用設定案:

| 設定 | 既定 | 意味 |
|---|---:|---|
| `LANGGRAPH_CHAT_ENABLED` | `false` | 新graphへの切替。初期はshadow／testのみ |
| `LLMOPS_TRACING_ENABLED` | `false` | MLflow trace送信 |
| `MLFLOW_TRACKING_URI` | 未設定 | 外部または開発用MLflow Server |
| `MLFLOW_EXPERIMENT_NAME` | `pca-app-chatbot` | trace／evaluationのexperiment |
| `LLMOPS_CAPTURE_CONTENT` | 通常起動は `false` | テスト時だけ明示的に `true` とし、質問・回答・履歴・node入出力を保存 |
| `LLMOPS_RETENTION_DAYS` | `30` | traceの保存期間。管理routeのcutoffに使用 |
| `LLMOPS_EVAL_MONTHLY_BUDGET_USD` | `10` | LLM judge評価の月次費用上限 |

設定値とcredentialをフロントへ返さない。API keyはMLflow設定として扱わない。

content captureを有効にする起動設定には環境区分も要求する。開発／テストでは明示flagで有効化できる。本番区分では、デプロイ前のステークホルダー承認を反映したrelease設定がない状態でcontent captureが指定された場合、黙って全文送信せず、起動時またはobserver初期化時に明示errorにする。環境区分と承認記録の具体的な形式は実装PRで既存設定方式を確認して決定する。

管理routeのinterface案:

```http
DELETE /api/admin/llmops/traces/expired?dry_run=true
```

responseには `cutoff_timestamp`、`matched_count`、`oldest_timestamp`、`newest_timestamp` を返す。実削除はdry-runと同じcutoffを確認値として送り、service層が `MlflowClient.delete_traces(experiment_id, max_timestamp_millis, max_traces)` を呼ぶ。Routeは認証、loopback判定、request validation、service呼出しだけを担当する。

## 画面別Capabilityの境界

| screen | 初期Capability例 | 必須の検証 |
|---|---|---|
| PCA | summary、component details、top features、region score | componentはselected count以内、feature順位、符号／絶対値 |
| Impact | target summary、top coefficients、feature detail | target、標準化／実数、相関を因果にしない |
| TwoDMap | quadrant、coordinates、axis meaning、region position | x/y指標、象限境界、座標単位 |
| Simulation | before/after、changed inputs、prediction delta | region、target、変更値、予測である留保 |
| Overview | indicator summary、region value、available analyses | region、指標、分析実行状態 |
| Summary | cross-screen evidence、consistent findings、open questions | 参照screen version一致、異種指標を混同しない |

Capability名は候補一覧ではなく、検証後のOperationPlanに残ったものを実行対象とする。複数Capabilityを必要とする質問では、すべてのrequired argumentsを操作列全体から解決し、一つでも不足したら実行前validation errorにする。部分実行して不完全な回答を生成しない。

## 既存機能への影響

- `backend/app/services/chatbot/chat.py`: feature flagの後ろでgraph entrypointを呼ぶ薄い境界へ段階的に変更する。
- `backend/app/services/chatbot/planner/`: Capability、OperationPlan、validation、execution、Factの正本として再利用する。
- `backend/app/services/chatbot/adapters/`: 画面別Capability handlerのread-onlyデータ取得へ再利用する。Summary adapterを追加する。
- `backend/app/services/chatbot/retriever.py` と `index.json`: 初期版では変更せずmanual retrieval nodeから呼ぶ。
- `backend/app/services/llm/prompt_registry.py`: ローカルfallbackを維持し、MLflow同期用metadataを追加する。
- `backend/evals/chatbot/`: MLflow adapter、graph path、画面別fixtureを追加する。
- `backend/requirements.txt`: 実装PRでversionを検証した `langgraph` を追加する。MLflowは配布物への影響を測定してからruntime依存とdev/eval依存を分離する。
- `backend/build.spec`、`backend/build_mac.spec`: LangGraphを製品経路へ有効化するPRでhidden importとbundle size、起動時間を検証する。MLflow Serverやartifactをdatasへ追加しない。

## 実装上の制約

- dependency追加は高リスク変更として、version、license、PyInstaller互換、bundle size、cold startを人間レビューする。
- LangGraph nodeは既存serviceを薄く呼び、分析ロジックをnode内へ複製しない。
- Graph compileはapplication startup時またはcacheされたfactoryで一度だけ行い、requestごとにgraph定義を再構築しない。
- Capability handlerの未登録、引数不足、不正出力は実行前後の明示errorにする。
- observerはfail-openとするが、回答生成・検証はfail-closedを維持する。
- trace filterにはAPI key、Authorization header、credential形式を含むfixtureを使い、質問・回答・履歴は残る一方で秘密情報だけが送信payloadに現れないcontract testを追加する。
- MLflowの閲覧、削除、evaluation、Prompt Registry操作はowner-onlyとし、通常のアプリ利用者向けrouteから到達させない。
- LLM judgeは月次10 USD上限を超えて実行せず、上限判定不能時も新規judge実行を停止する。
- PyInstaller版でtrackingを無効にした通常利用がnetwork接続を試みないことを確認する。
- dependency導入前後の配布物サイズと起動時間を記録する。

## 代替案

### 参考実装のReAct agentをそのまま採用する

実装は早いが、tool loop、任意tool選択、暗黙のAPI key、checkpointerが既存の検証・非保存契約と衝突する。StateGraphは採用し、edgeと実行回数を製品側で固定する。

### LangGraphを使わず現在の関数呼出しを拡張する

画面が少ない間は単純だが、分岐、再生成上限、trace単位、画面別移行状態が見えにくくなる。既存serviceは維持し、LangGraphはorchestrationだけを担当させる。

### Milvusへ移行する

大規模corpusでは有効だが、現在の同梱knowledgeにはDB、embedding依存、PyInstaller、状態管理の負担が大きい。まず現行retrieverを評価し、corpus量やrecallが明確な制約になった時点で比較する。

### MLflow autologをfilterなしで全面有効化する

trace構築は容易だが、request-scoped API keyやcredentialまで意図せず保存する可能性がある。テスト段階では本文を意図的に保存する一方、秘密情報filterと送信payloadのcontract testを先に導入する。

### Prompt Registryのproduction aliasをruntimeで直接読む

即時切替はできるが、network障害と遠隔変更がexeの再現性を損なう。承認済み固定versionを同梱し、Registryは評価と昇格の正本として使う。

## 懸念点・レビューしてほしいこと

### 推奨している決定

- LangGraphは決定的workflowとして使い、自由なagent loopにはしない。
- 現行ローカルRAGを維持し、Milvus移行は評価結果が必要になってから行う。
- MLflowはまず開発・評価環境だけで使い、配布アプリの通常利用では無効にする。
- テスト段階では質問、回答、履歴、node入出力を全文保存し、MLflow上で失敗経路を再現できるようにする。
- MLflow Serverは開発PCのloopbackで運用し、すべての管理権限は開発者本人だけが持つ。
- 保存期間は30日とし、owner-only管理routeから期限超過traceを削除する。
- LLM judge評価は月10 USDを上限とし、Prompt Registryの昇格も開発者本人だけが承認する。
- 本番も保存方式を前提にするが、デプロイ前にステークホルダーと最終条件を再レビューする。
- Prompt Registryからruntimeへ直接fetchせず、承認済みversionを同梱する。
- PCAの共通契約修正を先に完了し、その契約を画面別に横展開する。

### 未解決で人間判断が必要な事項

- 本番デプロイ時の保存内容、利用者への説明、閲覧権限、削除依頼への対応をステークホルダーと最終合意する。
- 月次の手動削除route運用を、本番ではschedulerによる自動削除へ変更するか。
- 開発PC故障時のprompt version、評価結果、承認済みmanifestのbackup範囲をどうするか。trace本文は30日削除を優先し、長期backup対象にはしない方針を推奨する。
- MLflowを製品runtime dependencyへ含めるか、開発用sidecar／adapterへ限定するか。推奨は後者から開始する。

## 検証計画

- graph contract: すべてのrouteが有限回で終端し、未検証計画がexecutionへ到達しない。
- capability contract: 複数Capability、操作列全体からのargument束縛、不足argument、未登録handler、余分なoutput fieldを検査する。
- screen contract: PCA、Impact、TwoDMap、Simulation、Overview、Summaryの代表質問と前提不足を固定する。
- knowledge contract: 一般知識は分析未実行でも回答でき、個別結果を断定しない。
- safety contract: 数値、単位、region、target、component、因果表現、citationを検査する。
- tracing contract: tracing off、URI未設定、server timeout、masking、observer例外でも同じchat responseを返す。
- privacy contract: テスト時は質問、回答、履歴、分析contextがtrace payloadへ含まれ、API key、Authorization header、credentialだけは含まれない。
- environment contract: 開発／テストでは明示設定によりcontent captureが有効になり、本番では承認済みrelease設定がない限り有効にならず、誤設定時は明示errorになる。
- access contract: MLflow Serverはloopback以外から到達できず、管理route、evaluation、prompt昇格をowner以外が実行できない。
- retention contract: dry-runと実削除のcutoffが一致し、30日以内のtraceを削除せず、期限超過分を件数上限付きで削除する。
- budget contract: 月次10 USDに到達したらLLM judgeだけを停止し、code-based evaluationは継続する。
- evaluation contract: 既存60件以上をMLflow adapter経由でも同じ判定にし、画面別ケースを追加する。
- packaging: Windows／macOS build、health check、chat smoke test、bundle size、cold start、offline起動を確認する。

## 実装単位

### PR 1: 共通Capability契約の完成

- 内容: 計画中の不足Capabilityをvalidation errorにし、required argumentsを操作列全体から束縛する。field grounding、一般知識経路、PCA loading順位の契約を固める。
- 完了条件: 複数Capability、不足引数、余分な列、未登録handler、主成分上限、地域／target／feature groundingのcontract testが通る。

### PR 2: LangGraph parity workflow

- 内容: route、plan、validate、execute、facts、generate、claim validation、fallbackをStateGraphへ載せ、feature flagとshadow testを追加する。
- 完了条件: 既存PCAのresponse contractと評価結果が同等以上で、全経路が有限回で終了し、flag off時の挙動が不変である。

### PR 3: MLflow offline evaluation adapter

- 内容: 既存eval datasetとmetricsを `mlflow.genai.evaluate()` から実行できるadapter、code-based scorer、run metadataを追加する。製品runtimeでは呼ばない。
- 完了条件: baselineとLangGraph版を同一datasetで比較し、route、Capability、grounding、品質、latency、token、costをMLflow UIで確認できる。

### PR 4: Development full-content tracing boundary

- 内容: 開発環境限定・opt-inのMLflow observer、質問／回答／履歴／node入出力の全文span、秘密情報filter、timeout／no-op処理、environment／privacy contract testを追加する。
- 完了条件: tracing onで本文とnode遷移を確認でき、API keyとcredentialは記録されず、tracing off／server障害で回答が変わらず、本番区分では承認済みrelease設定なしに全文保存を有効化できない。

### PR 5: Local MLflow governance

- 内容: loopback限定の開発MLflow設定、owner-only管理route、30日retentionのdry-run／削除service、月10 USDのjudge予算gate、Prompt Registry昇格権限を追加する。
- 完了条件: ownerだけが閲覧・削除・評価・prompt昇格でき、30日以内のtraceを残したまま期限超過分を削除でき、予算超過時に有料judgeだけが停止する。

### PR 6: Impact structured capabilities

- 内容: target summary、係数順位、feature詳細をCapability化し、Factとclaim validationを追加する。
- 完了条件: target、単位、符号、標準化区分、因果留保を検証し、Impactの評価ケースがgateを満たす。

### PR 7: TwoDMap structured capabilities

- 内容: 象限、座標、軸、地域位置をCapability化する。
- 完了条件: x/y指標、象限境界、座標値、重複地域の既存契約を保持する。

### PR 8: Simulation structured capabilities

- 内容: before/after、変更入力、prediction deltaをCapability化する。
- 完了条件: 選択地域、target、変更値、標準偏差0、予測留保を検証する。

### PR 9: Overview structured capabilities

- 内容: 指標要約、地域値、利用可能分析、次の分析案内をCapability化する。
- 完了条件: 個別結果と一般説明を分離し、前段分析状態を正しく案内する。

### PR 10: Summaryと画面横断回答

- 内容: Summary adapter、複数screenのversion整合、共通所見、未確認事項、施策検討の安全な表現を追加する。
- 完了条件: 異なるdataset versionや対象地域を混ぜず、相関から施策効果を断定しない。

### PR 11: Prompt Registry lifecycle

- 内容: PromptContractのRegistry同期、candidate評価、固定version manifest出力、人間承認後の昇格・rollback手順を追加する。
- 完了条件: Registry停止中も承認済みpromptで動作し、prompt hashと評価runの対応を再現できる。

### PR 12: Feedbackと運用monitoring

- 内容: opt-inの👍／👎、理由、匿名trace ID、集計dashboard、評価datasetへの人間承認付き追加を実装する。
- 完了条件: feedbackなしでも通常利用でき、デプロイ前に承認した本文保存方針と閲覧権限を満たし、低評価をprompt改善へ追跡できる。

## 参考情報

- [MLflow: LangGraph tracing](https://mlflow.org/docs/latest/genai/tracing/integrations/listing/langgraph)
- [MLflow: GenAI scorers](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/)
- [MLflow: Prompt Registry](https://mlflow.org/docs/latest/genai/prompt-registry/)
- [MLflow: trace masking](https://mlflow.org/docs/latest/genai/tracing/observe-with-traces/masking/)
- [MLflow: trace deletion](https://mlflow.org/docs/latest/genai/tracing/observe-with-traces/delete-traces/)
- [LangGraph: Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)
- ローカル参考: ローカルの参考実装の ch5 から `ch8`。設計の参考に限り、製品runtimeから依存しない。
