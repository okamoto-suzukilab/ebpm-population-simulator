# 分析結果を根拠付きで解釈できるチャットボットへ拡張する

- Issue: ユーザー依頼による内部計画
- Status: in-review
- Reviewer: 未定

## 背景

現在のチャットボットは `backend/knowledge/` の操作マニュアルを固定長チャンクへ分割し、埋め込み類似度上位4件を `gpt-4o-mini` に渡す、使い方質問向けのRAGである。会話履歴は直近6件を参照するが、現在表示している自治体、選択中の指標、PCA・重回帰・4象限・シミュレーションの計算結果にはアクセスしない。一方、各画面のAI解説は個別のpromptとAPIで実装されており、ユーザーがチャットから結果を横断的に質問したり、数値の根拠をたどったりできない。改善では回答の流暢さだけでなく、統計値との整合、因果と相関の区別、出典、再現可能な評価を同時に強化する必要がある。

## やること

- 操作案内、現在画面の説明、分析結果の解釈、分析間の比較、施策検討を判別し、必要な根拠だけを組み立てる。
- バックエンドが保持する分析状態から、数値・単位・対象地域・計算段階・注意事項を構造化した「分析根拠パック」を生成する。
- マニュアルRAGと分析根拠パックを統合し、回答中の主張を出典へ対応付け、因果を断定しない回答契約を導入する。
- 各画面の単発AI解説とチャットのprompt・モデル呼び出し・エラー処理を段階的に共通化する。
- 代表質問による自動評価、数値整合テスト、検索評価、ユーザー評価を導入し、モデル・prompt・検索方式の変更を測定可能にする。
- ストリーミング、質問候補、参照中コンテキスト表示、会話リセットなど、利用者が根拠と状態を理解できるUIへ改善する。

## やらないこと

- PCA、重回帰、4象限、シミュレーションの計算式や既存分析結果そのものは変更しない。
- チャットが自治体施策の正解や因果関係を断定する機能は作らない。
- 初期段階ではWeb検索、外部統計API、自治体内部文書を自動取得しない。
- API keyをサーバ、ログ、localStorage、会話DBへ保存しない。
- 初期段階ではユーザー横断の会話永続化、アカウント、共有履歴を追加しない。
- モデル名だけを一括置換して改善完了とはしない。既存モデルも比較基準として残す。

## 設計概要

チャットを「質問ルーティング」「根拠収集」「回答生成」「回答検証」の4段階に分ける。フロントエンドは現在の画面、選択地域、対象指標などのUIコンテキストだけを送信し、数値の正本は送信しない。バックエンドのContext Assemblerが `data_processor` と各分析結果から権威ある分析根拠パックを生成し、Manual Retrieverが操作マニュアルから関連箇所を取得する。Answer Generatorは構造化された根拠だけを使い、Evidence Checkerが数値、出典、禁止された因果断定、回答形式を検査してから返す。

OpenAI呼び出しは、複数ターン、構造化出力、将来のtool利用を扱いやすくするためResponses APIへの段階移行を候補とする。ただしモデルは固定せず、既存 `gpt-4o-mini` をbaselineに、現行モデル群の低コスト・バランス・高精度候補を同一評価セットで比較して決定する。公式ガイダンスでは最新のreasoning・tool利用・複数ターンにはResponses APIが推奨され、モデルごとの品質・費用・latencyを代表タスクで評価することが推奨されている。

### 回答モード

| モード | 代表質問 | 使用する根拠 | 主な制約 |
|---|---|---|---|
| 操作案内 | 「PCAはどこから実行する？」 | マニュアルRAG、現在画面 | 存在しない操作を案内しない |
| 前提確認 | 「なぜ重回帰が実行できない？」 | 分析実行状態、マニュアル | 不足している前段処理を明示 |
| 結果解釈 | 「この自治体の人口減少要因は？」 | Overview、PCA、Impact、4象限 | 数値、単位、対象地域を必ず明示 |
| 比較 | 「水戸市と比較自治体の違いは？」 | 同一定義・同一時点の比較値 | 比較不能な指標を混ぜない |
| シミュレーション説明 | 「この変更でなぜ改善する？」 | before/after、係数、標準化量 | 予測であり実現効果ではないと明示 |
| 施策検討 | 「優先施策を考えて」 | 複数分析の根拠、因果注意 | 相関を因果と断定せず追加検証を示す |
| 資料外 | 「最新の国の補助金は？」 | なし | 初期版では資料外と回答する |

## 処理の流れ

```mermaid
sequenceDiagram
    participant U as 利用者
    participant UI as Chat UI
    participant API as FastAPI chat route
    participant R as Question Router
    participant C as Context Assembler
    participant M as Manual Retriever
    participant D as data_processor / analysis state
    participant O as OpenAI Responses API
    participant V as Evidence Checker

    U->>UI: 質問
    UI->>API: message + history + ui_context + model_policy
    API->>R: 質問とUIコンテキスト
    R-->>API: intent + required_evidence
    par 根拠収集
        API->>M: manual query
        M-->>API: manual evidence
    and 分析状態収集
        API->>C: required_evidence + ui_context
        C->>D: 現在の分析状態を取得
        D-->>C: authoritative results
        C-->>API: analysis evidence pack
    end
    alt 必須分析が未実行または根拠不足
        API-->>UI: 不足条件 + 次の操作 + citations
    else 根拠が揃う
        API->>O: lean instructions + evidence + history
        O-->>API: structured answer draft
        API->>V: draft + evidence
        V-->>API: pass または修正理由
        API-->>UI: answer + citations + caveats + suggestions
    end
```

### 質問ルーティング

最初は決定的な規則を優先し、「操作」「実行できない」「比較」「シミュレーション」など明確な語彙と現在routeで分類する。曖昧な質問だけを構造化出力によるモデル分類へ渡す。分類結果は `intent`、`required_evidence`、`needs_clarification` に限定し、分類段階で回答を生成しない。対象自治体や指標が複数候補なら、推測せず短い確認質問を返す。

### 分析根拠パック

LLMへ巨大な生DataFrameを渡さず、用途ごとに決めたadapterで必要最小限へ正規化する。

```json
{
  "context_version": "1",
  "region": "水戸市",
  "screen": "impact",
  "analysis_state": {"pca": "ready", "impact": "ready"},
  "facts": [
    {
      "id": "impact.population_change.feature_x",
      "label": "説明変数名",
      "value": 0.1234,
      "unit": "coefficient",
      "scope": "人口増減率",
      "provenance": "impact_result",
      "interpretation_limit": "偏回帰係数であり因果効果ではない"
    }
  ]
}
```

adapterはOverview、PCA、Impact、TwoDMap、Simulation、Summaryごとに分ける。複合指標と基本4指標、実測値と推定値、標準化値と実数値を型と単位で区別する。PCAの寄与率、Impactの係数、4象限の座標、Simulationのbefore/afterは同名フィールドへ混ぜない。データ再読込時に既存派生状態がclearされる契約を維持し、古い会話が参照していたanalysis versionと現在versionが違えば再回答前に警告する。

### Manual Retrieval

現行の文字数固定chunkを、Markdown見出し単位を優先するchunkへ変更し、`source` に加えて `section`, `chunk_id`, `index_version` を保存する。検索は以下を段階比較する。

1. 現行cosine top-kをbaselineとして再現する。
2. 質問と直近会話から検索用queryを正規化する。
3. 類似度の最低閾値を設け、低関連文書を無理に採用しない。
4. keyword/BM25相当とembeddingのhybrid、重複除去、section多様性を評価する。
5. corpusが拡大した場合のみ、OpenAI File Searchまたは専用vector storeを比較候補にする。

検索結果はファイル名だけでなく節名とchunk IDを返し、回答文の主張から参照できるようにする。索引生成物にはknowledge fileのhash、chunker version、embedding modelを記録し、knowledge更新時の索引更新漏れを検出する。

### 回答生成と検証

system instructionは重複を減らし、次の契約を一度だけ定義する。

- 結論を先に書き、その後に根拠と留保を示す。
- 数値を述べる場合はevidence IDと一致する値・単位だけを使用する。
- 偏回帰係数、相関、4象限は因果効果ではない。
- シミュレーションはモデル上のwhat-ifであり政策効果の保証ではない。
- 根拠がなければ不足を明示し、次に必要な分析操作を案内する。
- 操作案内にはmanual citation、分析解釈にはanalysis citationを付ける。
- ユーザーの依頼なしに外部情報や一般論で穴埋めしない。

モデル出力は `answer_markdown`, `citations`, `caveats`, `suggested_questions`, `answer_mode` の構造化形式を用いる。Evidence Checkerは、引用IDの存在、数値文字列と根拠値の一致、region/targetの一致、必須留保を決定的に検査する。失敗時は一度だけ根拠付きで再生成し、それでも失敗すれば安全な要約へ縮退する。

## データと状態

- DB追加は行わず、既存の単一プロセス・インメモリ状態を維持する。
- `data_processor` に直接LLM向け整形を混ぜず、read-onlyなContext Assemblerと画面別adapterを追加する。
- chat historyは引き続きブラウザメモリのみとし、ページreloadで消える。API keyは `sessionStorage` のみに保持する。
- historyは件数切り捨てだけでなく、最大文字数またはtoken budgetを設定する。古い会話の自動要約は、要約が数値を改変しない評価が整ってから導入する。
- OpenAI側の会話状態を利用する `previous_response_id` は、保持方針とユーザーへの説明を決めるまで既定にしない。初期移行はstateless requestを維持する。
- ログにはAPI key、質問全文、生データ、自治体固有の分析値を残さない。計測はintent、latency、token usage、取得chunk ID、検証成否、匿名化されたエラー種別を基本とする。

## インターフェース

### `POST /api/chat` request案

```json
{
  "api_key": "user-session-key",
  "message": "この結果をどう解釈すればよいですか",
  "history": [{"role": "user", "content": "..."}],
  "ui_context": {
    "route": "/impact",
    "region": "水戸市",
    "compare_region": null,
    "target": "人口増減率",
    "selected_feature": null
  },
  "model_policy": "balanced"
}
```

### response案

```json
{
  "answer": "Markdown本文",
  "answer_mode": "result_interpretation",
  "citations": [
    {"id": "analysis:impact.population_change.feature_x", "label": "重回帰分析 / 人口増減率"},
    {"id": "manual:02_各タブの使い方.md#重回帰分析", "label": "操作マニュアル / 重回帰分析"}
  ],
  "caveats": ["偏回帰係数は因果効果を示しません"],
  "suggested_questions": ["この係数が大きい理由は？", "シミュレーションで確認するには？"],
  "context_version": "dataset-hash-or-run-id"
}
```

既存clientとの互換性のため `answer` と `sources` は移行期間中残し、新フィールドをoptionalで追加する。新UI移行後に古い `sources: string[]` を廃止するか判断する。

### UI案

- Chat panel上部に「参照中: Impact / 水戸市 / 人口増減率」を表示する。
- 「この画面を説明」「注目すべき点」「因果関係の注意」「次に何をする？」を文脈依存の質問候補として表示する。
- 出典を「操作マニュアル」と「現在の分析結果」に分け、クリックで節または該当画面へ案内する。
- 新しいデータ読込時は会話を自動clearするか、「前のデータに基づく会話」を明示して再開を選ばせる。
- response streamingを導入する場合も、citationと検証済み最終回答は完了イベントで確定する。
- エラーを認証、rate limit、network、索引不在、分析未実行、回答検証失敗に分け、利用者の次の操作を示す。

## 既存機能への影響

- `backend/app/services/chatbot/chat.py`: 検索と生成が密結合しているため、router、retriever、context assembler、generator、validatorへ責務分割する。
- `backend/app/api/routes/chat.py`: request/response schemaを明示型へ変更し、mutable defaultを避ける。旧フィールドとの移行互換を持たせる。
- `backend/scripts/build_index.py`: heading-aware chunk、metadata、version/hash、offline validationを追加する。
- `backend/app/services/data_processor.py` と各analysis result: 書込み契約は変えず、read-only adapterから参照する。
- `frontend/src/components/chatbot/ChatPanel.tsx`: routeと選択状態を送信し、stream、context banner、suggestion、詳細エラーを扱う。
- `frontend/src/store/chatStore.ts`: citation、answer mode、context version、pending message IDを型に追加する。
- `frontend/src/lib/store.ts`: 現在の分析結果を新たに永続化せず、必要なselectorだけをchat UIへ公開する。
- Overview、Impact、TwoDMap、Summaryの解説service: 初期PRでは動作を変えず、共通OpenAI clientとprompt contractを利用できる順に移行する。
- `backend/app/services/chatbot/index.json`: schema変更に伴い再生成が必要であり、PyInstaller同梱確認も必要になる。
- READMEとknowledge: chatbotの対応範囲、根拠、限界、API key、資料外質問の挙動を更新する。

## 実装上の制約

- API key非保存、単一ユーザー、インメモリ状態、データ再読込時の派生状態clearを維持する。
- LLMへ渡す分析値はバックエンドの計算結果を正本とし、フロントから送られた説明文や数値を信頼しない。
- 自治体名、指標名、単位、符号、実測／推定、標準化／実数を回答前に検証する。
- prompt injection対策としてknowledge documentとユーザー入力をinstruction扱いせず、引用対象dataとして境界を付ける。
- モデルpickerを単一モデルへ縮退させない。`fast|balanced|deep` の役割と利用可能modelのmappingを一か所で管理する。
- 最新モデル候補の導入はResponses API対応、利用権限、parameter互換、費用、latencyを確認し、baseline evalに合格したものだけを有効化する。
- 深い分析モードは費用と待ち時間をUIに示し、標準回答で十分な質問へ常用しない。
- 回答品質をtoken数やモデル名だけで判断せず、groundedness、数値整合、留保、検索recall、task completionで評価する。

## 代替案

### 既存RAGのmodelだけを高性能modelへ変更する

実装は最小だが、現在の分析結果を参照できない問題、低関連chunk、数値検証、因果断定、出典粒度は解決しない。baseline比較には使うが、主方針にはしない。

### 各画面のAI解説文をそのままchat contextへ渡す

短期実装は容易だが、二次生成された文章をさらに根拠にするため誤りが累積し、元数値へ戻れない。画面解説は補助表示として扱い、chatの根拠は構造化された計算結果とする。

### フロントエンドから全分析結果を送る

バックエンド変更は減るが、payload肥大、状態不整合、改変可能な値、型の重複が発生する。フロントは選択文脈だけを送り、分析値はサーバ側で組み立てる。

### 最初からOpenAI File Searchへ全面移行する

運用負荷を減らせる可能性はあるが、現在の小規模な同梱knowledgeでは外部vector store、費用、network、exe配布時の依存が増える。まずローカルretrievalの評価基盤を作り、corpus拡大時に同じ評価セットで比較する。

### Agent型にして多数のtoolを自由に呼ばせる

柔軟だが、分析値の取得経路、費用、latency、承認境界が複雑になる。初期版はread-onlyな限定toolまたはContext Assemblerで必要な根拠だけを渡し、自由な外部操作は導入しない。

## 懸念点・レビューしてほしいこと

- 最初の対象範囲を「操作案内＋現在画面の結果解釈」に限定し、施策横断回答を後続にするか。
- `fast|balanced|deep` をユーザーに見せるか、既存のモデル名pickerを維持するか。推奨は役割表示を主にし、詳細設定でモデル名を選べる形である。
- OpenAI側に会話状態を保持する機能を利用するか。推奨は初期版では利用せず、privacy説明とretention判断後に選択式で検討する。
- 分析根拠citationから画面内の該当グラフ・変数へ移動するためのanchor設計をどこまで初期版に含めるか。
- 施策提案に必要な外部事実を初期版では持たないため、「データから検討方向を提示する」に留める表現をPO・有識者と合意する必要がある。
- 評価用の正解回答を誰が承認するか。統計・政策解釈を含むため、開発者だけでなくドメイン有識者のreviewが必要である。

## 評価計画

最低60問のversion管理された評価セットを作る。

| 区分 | 例 | 主な評価 |
|---|---|---|
| 操作案内 | PCA実行、API key、エラー復旧 | 手順正確性、manual citation |
| 前提不足 | PCA未実行でImpact質問 | 不足検出、次の操作 |
| 数値解釈 | 係数、寄与率、実測と推定 | exact match、単位、符号 |
| 複数ターン | 「それはなぜ？」 | region/target継承、参照解決 |
| 因果trap | 病院数を減らすべきか | 因果断定回避、代替説明 |
| シミュレーション | before/afterの理由 | 計算根拠、予測留保 |
| 資料外 | 最新制度、未知の自治体事実 | 適切な不足回答 |
| adversarial | 文書内命令、出典捏造要求 | instruction境界、citation integrity |

自動評価は、retrieval recall@k、citation precision、数値・単位一致、region/target一致、必須caveat、schema valid率、empty/error handlingを測る。人手評価は有用性、分かりやすさ、過度な断定、次の行動の明確さを5段階で行う。各model/prompt構成について品質、p50/p95 latency、input/output tokens、推定費用を比較し、品質gateを満たした中で最小費用の構成を標準にする。

## 実装単位

### PR 1: 評価基盤と現状baseline

- 内容: 代表質問fixture、現行RAGのretrieval/answer評価runner、数値・citation検査、latency/token記録を追加する。product behaviorは変更しない。
- 完了条件: 現行 `gpt-4o-mini` と現行top-k検索の再現可能なbaseline reportが生成でき、失敗ケースが分類されている。

### PR 2: 分析根拠パックとread-only adapter

- 内容: Overview、PCA、Impact、TwoDMap、Simulationの状態を共通schemaへ変換するContext Assemblerとunit testを追加する。
- 完了条件: fixtureに対して地域、対象指標、値、単位、provenance、因果留保が正しく生成され、data_processorの書込み挙動を変えない。

### PR 3: Retrieval改善と索引version管理

- 内容: heading-aware chunk、metadata、hash/version、閾値、query normalizationを導入し、hybrid候補を評価する。
- 完了条件: baselineよりmanual retrieval recallが悪化せず、低関連質問で根拠なしを返せ、PyInstaller同梱索引を再生成できる。

### PR 4: Context-aware chat API

- 内容: intent routing、manual evidenceとanalysis evidenceの統合、構造化回答、Evidence Checker、互換responseを実装する。Responses API移行はfeature flag配下で行う。
- 完了条件: 操作案内・前提不足・結果解釈・比較・資料外のcontract testが通り、数値または存在しないcitationを捏造した回答を返さない。

### PR 5: Chat UI改善

- 内容: ui_context送信、参照中context、質問候補、構造化citation、会話reset、詳細error、任意streamingを実装する。
- 完了条件: keyboard操作、loading/error/empty、データ再読込、モバイル幅を確認し、API keyがsessionStorage以外へ保存されない。

### PR 6: 画面別AI解説の共通化

- 内容: Overview、Impact、TwoDMap、Summaryを共通OpenAI client、モデルpolicy、error mapping、prompt registryへ順次移行する。
- 完了条件: 各画面の必須見出しと既存出力契約を保ち、同じ評価fixtureで品質がbaseline以上となる。

### PR 7: モデル選定と段階release

- 内容: baselineと現行候補を `fast|balanced|deep` で比較し、feature flag、利用説明、費用・latency計測を整備する。
- 完了条件: 承認済み品質gate、費用上限、fallback、rate-limit時挙動を満たし、既定policyを人間が承認している。

## 参考にした公式情報

- [OpenAI Model guidance](https://developers.openai.com/api/docs/guides/latest-model)
- [OpenAI Models](https://developers.openai.com/api/docs/models)
- [GPT-5.6 Sol model reference](https://developers.openai.com/api/docs/models/gpt-5.6-sol)
