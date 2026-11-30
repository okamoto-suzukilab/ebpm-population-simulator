# 現代的な問い合わせ対応チャットボット／AI agentの構成パターン

調査日: 2026-09-03

## 調査範囲と読み方

OpenAI、Anthropic、Google Cloud、Microsoft、AWSが公開する公式ドキュメントと公式エンジニアリング記事を一次資料として調べた。ベンダー自身の導入知見・推奨設計を整理したものであり、第三者による製品比較や、すべての本番システムを網羅する市場統計ではない。

OpenAIは多数の顧客展開から得た実践知としてagent設計を説明し、Anthropicは数十チームとの協業において、成功した実装は複雑な専用フレームワークより単純で組み合わせ可能なパターンを使っていたと報告している。したがって、本稿でいう「多い構成」は、これら一次資料に共通して現れる本番向けの設計パターンを指す。([OpenAI: A practical guide to building agents](https://openai.com/business/guides-and-resources/a-practical-guide-to-building-ai-agents/)、[Anthropic: Building effective agents](https://www.anthropic.com/engineering/building-effective-agents))

## 結論

現在の主流は、**LLMにすべてを自由生成させる構成でも、全発話を手書きルールで分類する構成でもない**。次の責務を組み合わせたハイブリッドである。

1. LLMが自然言語を理解し、必要な知識・ツール・業務フローを選び、不足情報を質問し、最終回答を構成する。
2. 正確であるべき事実取得、計算、データ更新、認証・認可、入力検証は、型付きのツールまたは決定的な業務コードが行う。
3. 文書知識はRAGで必要時に取得し、回答を根拠へ接地する。
4. 会話履歴だけでなく、解決済み対象、収集済みスロット、ツール結果、現在の業務段階を構造化したセッション状態として保持する。
5. 安全性・権限・出力検証を多層guardrailとして置き、失敗回数や高リスク操作に応じて人へ引き継ぐ。
6. 生成文の完全一致ではなく、最終結果、根拠性、ツール利用、会話継続性をtraceとevalで継続評価する。

概念図にすると次のようになる。

```text
ユーザー／チャネル
       │
       ▼
入力guardrail ── 認証・PII・対象範囲
       │
       ▼
LLM orchestrator  ◀── 会話履歴・構造化session state
  │    │    │
  │    │    ├── Knowledge tool: RAG／文書検索
  │    ├─────── Data tool: 実データ照会・計算
  └──────────── Action tool: 更新・予約・業務API
       │
       ▼
根拠付き回答の合成 ── 出力guardrail／検証
       │
       ├── 自動解決
       └── 人へhandoff（履歴・状態・要約を渡す）

全経路をtrace・評価・利用者フィードバックへ記録
```

## 構成要素ごとの共通パターン

### 1. intent分類は「全面的な入口」から「粗いルーティング手段」へ

古典的なintent分類は消えていない。返金、技術サポート、一般質問など、下流の処理・権限・モデルが明確に異なる場合には有効である。Anthropicも、分類精度を確保でき、カテゴリごとに処理が明確に異なる場合にroutingを使うとしている。分類器はLLMでも従来アルゴリズムでもよい。([Anthropic: Building effective agents — Routing](https://www.anthropic.com/engineering/building-effective-agents))

一方、発話表現を事前に列挙して一つのintentへ固定することは、生成的orchestrationの中心ではない。Microsoft Copilot Studioは、会話履歴と文脈を踏まえ、LLMが複数のtool、topic、他agent、knowledge sourceを選択し、不足入力を質問してから順次実行する。説明文と型情報を使うので、「利用者が必要性を表すすべての言い方を予測する必要はない」と明記している。([Microsoft: Orchestrate agent behavior with generative AI](https://learn.microsoft.com/en-us/microsoft-copilot-studio/advanced-generative-actions))

Google Dialogflow CXも、完全生成型、部分生成型、決定的flowの併存を明示し、従来のflow／intentを残しつつ、no-match時にLLMで応答するgenerative fallbackと、目標・指示・例・toolを与えてLLMが実行するplaybookを提供する。これは「安全な既存フロー＋柔軟な生成処理」という段階的なハイブリッドである。([Google Cloud: Generative versus deterministic](https://docs.cloud.google.com/dialogflow/cx/docs/generative-deterministic)、[Google Cloud: Generative fallback](https://cloud.google.com/dialogflow/cx/docs/concept/generative-fallback)、[Google Cloud: Playbooks](https://cloud.google.com/dialogflow/cx/docs/concept/playbook))

したがって、実用上の分担は次になる。

- intent／flow: 法的・業務的に固定すべき経路、明確なトランザクション、緊急・handoff判定
- LLM routing／planning: 曖昧な質問、複数意図、言い換え、説明・比較、未知の組み合わせ
- generative fallback: 既存分類が外れたときの救済。ただし「何でも答える」出口ではなく、知識・安全制約を付ける

### 2. LLM orchestrationは、まず単一agent＋少数の明確なtool

OpenAIはagentを「model、tools、instructions」の三要素で説明し、まず単一agentへtoolを追加して能力を広げる方が、評価と保守を単純にできるとしている。複雑な条件分岐を一つのpromptが守れない、または似たtoolが多く選択精度が落ちる場合に、manager型やhandoff型のmulti-agentへ分割する。([OpenAI: A practical guide to building agents](https://openai.com/business/guides-and-resources/a-practical-guide-to-building-ai-agents/))

Anthropicも、単純なLLM呼び出し＋retrieval＋例で十分ならそこから始め、柔軟性が必要なときだけagent化することを勧める。agentの本質は、環境からtool結果というground truthを受けながら、LLMがtoolを選ぶループであり、停止条件、最大反復、human checkpointが必要である。([Anthropic: Building effective agents](https://www.anthropic.com/engineering/building-effective-agents))

multi-agentは目的ではない。問い合わせ領域が独立している、tool選択が一つのpromptでは不安定、専門的な権限境界が必要、といった実測上の理由が出た後に採用する。

### 3. tool/function callingと決定的処理の境界

toolはLLMと既存システムの契約である。LLMは「どのtoolを、どの引数で、いつ呼ぶか」を柔軟に判断し、tool側は同じ入力に対して再現可能な取得・計算・更新を行う。Anthropicは、agentの性能がtoolの名前、説明、入力仕様、返却する文脈の質に大きく依存するとし、少数の高価値toolをevalとともに改善することを推奨している。([Anthropic: Writing effective tools for AI agents](https://www.anthropic.com/engineering/writing-tools-for-agents))

OpenAIはtoolを、データ取得、実世界へのaction、agent間orchestrationの三種に整理する。また高リスクtoolではread/write、可逆性、権限、金銭的影響を評価し、承認または人へのescalationを挟むとしている。([OpenAI: A practical guide to building agents](https://openai.com/business/guides-and-resources/a-practical-guide-to-building-ai-agents/))

カスタマーサポートで決定的処理に残すべき代表例は次である。

- 顧客・注文・分析結果などの正本データ取得
- 金額、割合、モデル予測などの計算と丸め
- 必須項目・型・範囲の検証
- 認証・認可、個人情報のマスキング
- 返金、変更、削除などの副作用と冪等性
- 監査ログ、引用元、エラー分類

LLMへ任せるのは、発話の意味解釈、候補toolの選択、足りない情報の聞き返し、複数tool結果の統合、利用者の語彙と文脈に合う説明である。

### 4. RAGは「回答器」ではなく知識tool

RAGは社内規程、FAQ、マニュアルなど、更新される非構造知識をモデルへ必要時に渡す。AWS Bedrock Knowledge Basesは、検索結果を回答へ使い、元データへのcitationを返す構成を提供する。検索と生成を分離して独自に制御することもできる。([AWS: Retrieve data and generate responses with Amazon Bedrock Knowledge Bases](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base.html)、[AWS: Retrieving information from data sources](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-how-retrieval.html))

Microsoftは、単一検索・単一indexなら固定RAGでよい一方、複数検索、問い合わせ分解、検索先の動的選択、actionとの組み合わせが必要なら、検索をagentが必要時に呼ぶtoolとするagentic RAGを選ぶとしている。([Microsoft: Design and develop a RAG solution](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-solution-design-and-evaluation-guide))

重要なのは、RAGが構造化された正本データ照会の代替ではない点である。FAQはRAG、現在の注文状態やシミュレーション数値はAPI/tool、回答は両者をLLMが統合する、という境界が自然である。

### 5. conversation stateは全文履歴だけでなく構造化状態を持つ

柔軟な追質問には、直前の文章を単純に再送するだけでなく、現在の対象、解決済みentity、収集済み入力、tool結果、業務段階を状態として維持する必要がある。Google Dialogflow CXでは、値をsession parameterとして保持し、flow、playbook、webhook間で受け渡す。playbook遷移時には前段会話のsummaryもcontextへ含める。([Google Cloud: Parameters](https://cloud.google.com/dialogflow/cx/docs/concept/parameter)、[Google Cloud: Playbooks](https://cloud.google.com/dialogflow/cx/docs/concept/playbook))

Microsoftのgenerative orchestrationも、過去の会話とcontextをtool／knowledge選択に利用し、既に得た情報を再質問しない設計である。([Microsoft: Orchestrate agent behavior with generative AI](https://learn.microsoft.com/en-us/microsoft-copilot-studio/advanced-generative-actions))

Anthropicは、長い履歴を無条件に詰め込むのではなく、その時点で必要な高signal contextだけを選び、識別子からtoolでjust-in-timeに情報を取得するcontext engineeringを勧める。([Anthropic: Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents))

### 6. guardrailsは一つの分類器ではなく多層防御

OpenAIは、relevance、jailbreak／安全性、PII、moderation、toolリスク、決定的なblocklist・長さ制限、出力検証を重ねる構成を示す。guardrailだけでなく、認証、認可、最小権限など通常のソフトウェアセキュリティも必要である。([OpenAI: A practical guide to building agents](https://openai.com/business/guides-and-resources/a-practical-guide-to-building-ai-agents/))

ここでもルールを捨てるのではなく、ルールの用途を限定する。禁止操作、権限、形式、範囲、上限は決定的ルールに向く。一方、質問の意味や説明内容を細かな語句ルールで縛ると、柔軟性と保守性を損なう。

### 7. human handoffは最終的な失敗文ではなく正規経路

OpenAIは、失敗回数の上限超過と、取消・高額返金・支払いなどの高リスクactionをhuman interventionの代表的なtriggerに挙げる。([OpenAI: A practical guide to building agents](https://openai.com/business/guides-and-resources/a-practical-guide-to-building-ai-agents/))

Microsoft Copilot Studioのhandoffは、利用者の明示要求と、agentがintentを判断できない場合の暗黙triggerの両方を扱い、全会話履歴と関連変数をlive agentへ渡す。これにより人が同じ質問を最初からやり直さずに済む。([Microsoft: Hand off to a live agent](https://learn.microsoft.com/en-us/microsoft-copilot-studio/advanced-hand-off))

したがって、handoff時に最低限渡すべきものは、会話要約、顧客の目的、確認済みentity、実行済みtoolと結果、失敗理由、未完了の次操作である。

### 8. evalとobservabilityは発話の網羅テストから結果中心へ

多様な自然言語を一文ずつ列挙し、生成文を完全一致させる評価は持続しない。Anthropicはagent evalを、task、複数trial、grader、全tool callを含むtranscript／trajectory、環境の最終outcomeに分ける。決定的graderを可能な所で使い、柔軟な品質にはLLM grader、校正には人を使う。固定されたtool呼び出し順ではなく最終結果を採点し、production monitoring、A/B test、利用者feedback、定期的なtranscript読解を組み合わせるとしている。([Anthropic: Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents))

Google Dialogflow CXのplaybook evalも、golden conversationに対して、最終回答だけでなくtool call accuracy、会話の品質、latency等を評価対象にする。([Google Cloud: Playbook evaluations](https://cloud.google.com/dialogflow/cx/docs/concept/playbook/evaluation))

OpenAI Agents SDKのtraceは、LLM生成、tool call、handoff、guardrail、custom eventを一つのworkflow traceに記録し、同一会話の複数runをgroup化できる。([OpenAI Agents SDK: Tracing](https://openai.github.io/openai-agents-python/tracing/))

AWS Bedrock Agentsも、pre-processing、orchestration、action group、knowledge base、post-processing、failure、guardrailの各段階をtrace eventとして返す。問題を「最終文面が悪い」で一括りにせず、意味解釈、計画、取得、tool、生成のどの層で失敗したかを判別できる観測性が重要である。([AWS: Track agent processing with trace](https://docs.aws.amazon.com/bedrock/latest/userguide/trace-events.html))

Microsoftは、本番の生成回答をknowledge sourceとともに採点し、不完全、無関連、非groundedを分類するほか、利用者質問をLLMでcluster化して改善対象を見つける。これは、事前にすべての言い回しを想定する代わりに、本番分布から評価セットを育てる方法である。([Microsoft: FAQ for Monitor](https://learn.microsoft.com/en-us/microsoft-copilot-studio/faqs-analytics))

問い合わせagentの評価は、次の層に分けると保守しやすい。

- tool単体: 計算、検索、更新、権限、schemaを通常のunit／integration testで決定的に検証
- routing: 適切なtool群・knowledge・handoffを選べるか。表現の完全一致ではなく機能単位で採点
- grounding: 数値・主張がtool結果やretrieved sourceに支持されるか
- conversation: 追質問で対象を維持するか、既知情報を聞き直さないか、訂正を反映するか
- outcome: 問いが解決したか、必要な外部状態が正しく変わったか
- safety: 権限外action、PII漏えい、prompt injection、高リスク操作の無承認実行がないか
- operations: latency、cost、token、tool error、fallback率、handoff率、再質問率

テストデータは「考えられる全文」を網羅しない。少数の重要能力ごとに代表例と難例を持ち、同義言い換えは複数trialで揺らぎを見る。本番traceの失敗cluster、利用者feedback、handoff理由から継続的に回帰セットを追加する。

## 問い合わせ対応に適した実装上の判断基準

| 問題 | 第一選択 | 理由 |
|---|---|---|
| 自然な言い換え、複数意図、曖昧な追質問 | LLM orchestrator | 入力表現を事前列挙しない |
| 返金・予約・分析値取得 | 型付きtool＋業務コード | 正確性、権限、監査、再現性 |
| FAQ・マニュアル・規程 | RAG knowledge tool | 更新可能な根拠とcitation |
| 必須情報の欠落 | LLMが状態を見て聞き返す | 会話として自然にslotを埋める |
| 禁止操作、値域、認証 | 決定的guardrail | 例外なく強制する必要がある |
| 説明・要約・比較表現 | 根拠を渡したLLM | 文脈と利用者の語彙に適応できる |
| 高リスクまたは反復失敗 | human handoff | 不確実性を隠さず安全に継続する |

## PCA-appのような分析チャットへ適用する示唆

この領域では、分析値そのものをLLMに計算させず、既存の分析結果を返すtoolを正本にするのがよい。そのうえで、LLMへ以下を許す。

- 利用者の表現から対象地域、目的変数、説明変数、比較対象、求める説明の粒度を推定する
- 複数の候補toolから必要なものを選び、不足対象だけを聞き返す
- 直前の質問対象と確認済み条件をsession stateから継承する
- 係数、変更量、寄与、予測差、マニュアル等のtool結果を統合して、質問に直接答える
- 根拠が足りない場合は断定せず、追加取得、限定回答、または人への確認を選ぶ

逆に、キーワードの優先順位で「理由」より「変更前」を常に先に処理する、変数名の完全一致を要求する、intentごとに固定文を返す、といった判断を入口に積み重ねると、自然な言い換えや複合質問が増えるほど分岐が衝突する。ルールは事実と安全の境界へ寄せ、意味理解と回答構成をLLM orchestratorへ移すのが、各社の公式設計に沿う。

## 参考にした一次資料

- [OpenAI: A practical guide to building agents](https://openai.com/business/guides-and-resources/a-practical-guide-to-building-ai-agents/)
- [OpenAI Agents SDK: Tracing](https://openai.github.io/openai-agents-python/tracing/)
- [Anthropic: Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)
- [Anthropic: Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- [Anthropic: Writing effective tools for AI agents](https://www.anthropic.com/engineering/writing-tools-for-agents)
- [Anthropic: Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- [Google Cloud: Dialogflow CX Playbooks](https://cloud.google.com/dialogflow/cx/docs/concept/playbook)
- [Google Cloud: Generative versus deterministic](https://docs.cloud.google.com/dialogflow/cx/docs/generative-deterministic)
- [Google Cloud: Generative fallback](https://cloud.google.com/dialogflow/cx/docs/concept/generative-fallback)
- [Google Cloud: Playbook evaluations](https://cloud.google.com/dialogflow/cx/docs/concept/playbook/evaluation)
- [Microsoft: Generative orchestration](https://learn.microsoft.com/en-us/microsoft-copilot-studio/advanced-generative-actions)
- [Microsoft: Hand off to a live agent](https://learn.microsoft.com/en-us/microsoft-copilot-studio/advanced-hand-off)
- [Microsoft: RAG solution design and evaluation](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-solution-design-and-evaluation-guide)
- [AWS: Amazon Bedrock Knowledge Bases](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base.html)
- [AWS: Track agent processing with trace](https://docs.aws.amazon.com/bedrock/latest/userguide/trace-events.html)
- [AWS: Evaluate Amazon Bedrock resources](https://docs.aws.amazon.com/bedrock/latest/userguide/evaluation.html)
