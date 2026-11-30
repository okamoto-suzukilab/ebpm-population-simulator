# Issue #54 Simulation回答の意味関係Grounding 実装計画

- Issue: 開発リポジトリの Issue #54
- Status: **superseded**（2026-08-30）
- 後継: [design-docs-for-ai/issue54-simulation-answer-grounding-implementation-plan.md](../../design-docs-for-ai/issue54-simulation-answer-grounding-implementation-plan.md)
- 要件: [design-docs-for-ai/issue54-requirements.md](../../design-docs-for-ai/issue54-requirements.md)

> **この文書を実装に使わないこと。**
>
> 人間レビュー向けに先に書いた版であり、後継の実装計画に置き換わっている。
> 後継版は Codex による独立レビューを3ラウンド受け、指摘15件のうち11件を反映している。
> この版には反映されていない決定が少なくとも次の3つある。
>
> - plannerからLLMを外す判断の詳細と、未消費 `select` によるFact混入の実測
> - 対象解決の語境界チェック（`住宅` が `住宅着工` に一致する問題）
> - 6.2「総称語と未知の対象名が同居する質問」を許容するという決定
>
> 経緯を追う目的でのみ参照する。

## 背景

PR #53 でSimulation structured capabilitiesを導入し、Capability実行とFact生成までは正しく動作している。しかし実APIを使った会話評価で、次の誤回答が確認された。

- 入力変更率（住宅 +10%）を目的変数の予測効果として回答する。
- PC番号（`1`）を変更量として回答する。
- 「住宅だけ」「PC1だけ」を尋ねても他の変更が混ざる。
- これらが現在のGrounding validationを通過する。

### 基準fixture（既存コードと一致）

`backend/tests/chatbot/test_simulation_capabilities.py::simulation_result()` と
`backend/evals/chatbot/run_simulation_evaluation.py::fixed_simulation_result()` が
既にIssueの基準fixtureと同一値を持つ。新しいfixtureは作らず、これを正本として再利用する。

| 項目 | 値 | 保存形式上のfield |
|---|---|---|
| 地域 / 目的変数 | 水戸市 / 人口増減率 | `region` / `target` |
| 変更前モデル予測値 | -0.5%ポイント | `baseline.predicted` |
| 変更前実測値 | -0.6%ポイント | `baseline.actual` |
| 変更後モデル予測値 | -0.2%ポイント | `after` |
| 全体の予測変化量 | +0.3%ポイント | `delta` |
| 住宅の変更 | 20 → 22（+10%） | `variable_effects[0]` |
| 住宅の個別予測寄与 | +0.2%ポイント | `variable_effects[0].target_delta` |
| PC1（住環境）の変更 | 偏差値 +5 | `pc_effects[0]` |
| PC1の個別予測寄与 | +0.1%ポイント | `pc_effects[0].target_delta` |

### 調査で確認した根本原因（コード実測）

1. `simulation_capabilities.py::changed_input_records()` は、identity・requested change・before/after・prediction delta・各unitを**同一record内に正しく保持している**。データ側の欠陥ではない。
2. `get_simulation_changed_inputs` は `region` / `target` しか引数を取らず、**常に全changed-input recordを返す**。対象を絞る契約が存在しない。
3. `simulation_question_planner.py::_deterministic_result()` は「変更入力を尋ねている」ことまでは判定するが、質問中の「住宅」「PC1」を**planへ束縛しない**。
4. 数値事実の質問でも、回答本文の生成は**必ずLLM completionを経由する**。
5. `structured_answer.py::_simulation_contract_error()` は `_SIMULATION_VALUE_RE` のラベル付き数値（変更前／実測値／変更後／変化量）だけを検査し、changed-input recordのentity/value/unit/role関係を検査しない。
6. 最後の汎用検査 `_first_ungrounded_number()` は引用Fact全体の数値を**平坦化**するため、次がすべて通過する。
   - 「人口増減率が10%増加した」→ `10.0` は `requested_change` として存在するので通過。
   - 「PC1を1偏差値変更した」→ `1` は `component` として存在するので通過。
   - 住宅とPC1のrequested changeの交換 → 双方の値がFact集合内に存在するので通過。

したがって修正対象は、**質問対象の絞り込み・回答生成の境界・claimの関係検証**の3点である。分析計算とCapabilityのデータ表現は変更しない。

## やること

- Simulation質問の対象抽出（feature / component）とOperationPlanへの束縛
- Capability側での対象scope絞り込み契約
- 数値事実質問のLLM非依存（決定論的）回答生成
- Simulation固有のrole-aware Grounding（意味関係検証）
- 不正claimの部分除外と決定論的fallback
- 15問の評価datasetと関係scorer

## やらないこと

- Overview structured capabilities、Summary、画面横断回答
- PCA / Impact / TwoDMap の回答仕様とvalidation挙動
- 回帰分析・Simulationの計算式、保存形式、丸め方針
- `Operation` / `OperationPlan` の公開field追加
- chatbot HTTP APIのrequest/response schema、`answer_mode` の値集合
- Fact ID生成規則、context version、stale検査の仕組み
- frontend、依存パッケージ、PyInstaller設定、MLflowの権限・保存期間・費用設定

## 要件トレーサビリティ

| Issue要件 | 設計節 | Step | 主な検証 |
|---|---|---|---|
| FR-1 数値事実の決定論的回答 | 設計3・4 | 3 | planner/answer completion未呼出し、回答内容、citation |
| FR-2 全変更を尋ねる質問 | 設計1・2・4 | 2,3 | 住宅・PC1・各個別寄与・全体deltaの区別 |
| FR-3 特定対象を尋ねる質問 | 設計1・2 | 2 | 単体・複数指定でrecord集合が一致 |
| FR-4 対象名の解決 | 設計1 | 1,2 | alias、NFKC、未知、同名衝突、複数候補 |
| FR-5 意味関係Grounding | 設計5 | 4 | role/unit/cross-Fact/component番号の拒否code |
| FR-6 不正claim時の挙動 | 設計6 | 5 | partial、必須role欠落、全拒否fallback、確認ループ回避 |
| FR-7 根拠と安全表現 | 設計4・6 | 3,5 | citation、what-if留保、因果保証禁止 |
| FR-8 変更なし・ゼロ寄与 | 設計2・4 | 3 | 0件、全体delta 0、個別寄与0の区別 |
| 15問評価 | 設計7 | 6,7 | CI決定論テスト、手動API 15/15、MLflow記録 |
| 既存契約維持 | やらないこと・検証計画 | 全Step | chatbot 371件、backend全回帰、秘密情報非保存 |

## 設計概要

### 1. 変更対象をOperationPlanへ束縛する

`get_simulation_changed_inputs` の `required_arguments` に `simulation_change` を追加し、
`select` operation（`object="simulation_change"`）で対象scopeを渡す。

typed ID形式（予約prefixで実在名との衝突を防ぐ）:

| 種別 | ID | 例 |
|---|---|---|
| 全件 | `scope:all` | `scope:all` |
| 説明変数 | `feature:<正式名称>` | `feature:住宅` |
| 主成分 | `component:<番号>` | `component:1` |

**既存の共通引数binderで動作することを実測で確認済み**（`validation.py::_bind_capability_arguments`）。

- 単一値 → `simulation_change="scope:all"`、複数値 → `simulation_change=("feature:住宅","component:1")`
- scope selectが無いchanged-input planは `missing_required_arguments` で**実行前に失敗する**（fail-closed）
- `_argument_name_for_object()` は `pca_` prefixのみ除去するため、`simulation_change` はそのまま引数名になる

共通binder・`Operation`のfield・他画面のCapabilitySpecは変更しない。

#### 対象名resolver（新規モジュール2つ）

責務が名前から読めるよう、目録と質問解釈を分ける。

`planner/simulation_change_catalog.py` — 保存済み結果の変更対象目録

```
SimulationChangeTarget    # change_id, change_type, canonical_name, aliases
SimulationChangeCatalog   # targets（保存順を保持）
build_simulation_change_catalog(simulation_result) -> SimulationChangeCatalog
resolve_change_targets(catalog, normalised_question) -> ChangeTargetResolution
```

`planner/simulation_question_intent.py` — 質問の解釈結果

```
SimulationAnswerIntent    # strategy, change_ids, requested_roles,
                          # clarification_code, candidate_names
resolve_simulation_answer_intent(question, catalog) -> SimulationAnswerIntent
```

`ChangeTargetResolution` は「一意に解決した対象」「未知」「曖昧（候補一覧）」の3状態を持つ。
`get_*` で始まる新しい名前は作らない（既存のCapability名は契約なのでそのまま）。

解決規則（FR-4）:

- Unicode NFKC正規化と前後空白除去を行う。
- `PC1` / `ＰＣ１` / `主成分1` / `第1主成分` を `component:1` へ正規化する。
- 主成分ラベル（`住環境`）も候補にするが、feature正式名称と衝突したら**曖昧**とする。
- 説明変数は**正式名称の完全一致**が質問文に現れる場合だけ候補にする。包含関係にある既知名称は同一位置の最長一致を優先し、異なるidentityが残れば曖昧とする。**類似度・部分一致による推測はしない。**
- 「説明変数」「主成分」「入力条件」など**番号やラベルを伴わない総称語は対象名として扱わない**（→ `scope:all` の判定材料）。
- 明示された複数対象は catalog の保存順で重複排除する。
- 未知対象・同名衝突・複数候補は推測せず、Simulation clarificationを返す（対象候補を提示する）。

#### plannerからLLMを排除する（レビュー2の判断）

現行 `plan_simulation_question()` は、決定論的判定に失敗した質問をLLM plannerへ渡している。
これは2つの問題を持つ。

1. FR-1の「決定論的経路ではLLM APIを呼ばない」を、planner側で保証できない。
2. LLMが返したplanが `filter` を落とすと、**対象指定質問にbefore_after Factが混入する**。
   実測: `select target` + `select simulation_change`（filterなし）は
   `('get_simulation_before_after', 'get_simulation_changed_inputs')` を選ぶ。
   未消費の `select target` が、`target` を受け付ける全capabilityの候補になるためである。

TwoDMap（`plan_twodmap_question`）は既にLLMを使わない完全決定論plannerであり、同じ方式を採る。

- `SIMULATION_QUESTION_PLANNER_PROMPT` とLLM plan解析経路を削除する。
  この定数は同ファイル内でのみ参照されており、prompt registryの他テストへ影響しないことを確認済み。
- `completion` 引数はeval runnerと既存テストが渡すため**シグネチャに残し、呼ばない**。
- resolverが対象を確定できない自由記述は、clarificationへ落とす前に
  **既定の `interpretive` plan（before/after + `scope:all` + 全体delta）へフォールバックする**。
  これによりFR-6の「同じ確認質問を返し続ける経路へ戻さない」を満たす。
  clarificationは、対象名が未知・曖昧・scope不一致の場合に限る。

あわせて、resolverが決めた期待capability集合と `validate_operation_plan()` の
`capability_names` が**完全一致しない場合はplanを採用しない**（Simulation固有境界）。
既存の `execution_target_mismatch` はexecutionとplanningの一致しか見ないため、この検査を追加する。

#### 既存caller契約の変更

`plan_simulation_question()` の `available_changes: Sequence[str]` を
`catalog: SimulationChangeCatalog | None = None` へ置き換える（既定値ありで後方互換を保つ）。
catalogを渡さない呼び出しは `scope:all` しか解決できず、対象指定質問はclarificationになる。
`api_key` / `model` / `completion` は未使用のまま受け取り、既存callerを壊さない。

波及先: `simulation_structured_chat.py`（`_available_changes()` はcatalog構築へ置き換え）、
`evals/chatbot/run_simulation_evaluation.py`、`tests/chatbot/test_eval_cases.py`。

#### 回答戦略の決定

同じresolverが `SimulationAnswerIntent` を返し、plannerとchat orchestratorが共有する。
LLMが自由に設定できる `knowledge_types` は**信頼境界にしない**。

現行 `simulation_question_planner.py` に散在する次の判定を、すべてこのresolverへ一元化する
（二重管理を残さない）。

- `_deterministic_result()` のキーワード判定
- 「シミュレーションについて質問したい」等のcompact完全一致によるclarification判定

| strategy | 条件 | LLM呼出し |
|---|---|---|
| `factual` | 数値事実質問（before/after、実測値、変更入力、個別寄与、全体delta） | planner・answerとも**呼ばない** |
| `interpretive` | 「説明して」「どう解釈するか」など補足・解釈 | 決定論的にplanを確定した上でanswer LLMのみ |
| `general_knowledge` | 既存 `classify_simulation_knowledge_question()` に一致 | 呼ばない（既存経路） |
| `clarification` | 対象不明・曖昧・scope不一致 | 呼ばない（既存経路） |

`SimulationAnswerIntent` は次を持つ。

- `strategy`
- `change_ids`: `("scope:all",)` またはtyped IDs
- `requested_roles`: `before_predicted` / `before_actual` / `after` / `requested_change` / `prediction_delta` / `total_delta` の集合
- `clarification_code`: 未知・曖昧・scope不一致の理由コード
- `candidate_names`: 曖昧時にユーザーへ提示する候補名

「このシミュレーション結果を説明して」は `interpretive` かつ before/after・`scope:all`・全体deltaを取得するplanとし、LLMへ渡すFactを不足させない。**planner completionの出力で `factual` を `interpretive` へ昇格させない。**

#### 現行キーワード判定の実測欠陥（Step 2で必ず直す）

15問を現行コードへ通して確認した具体的な不具合。

| 症状 | 原因 | 対処 |
|---|---|---|
| 「PC1の予測寄与はいくつ？」が**LLM plannerへ落ちる**（FR-1違反） | `_deterministic_result()` のキーワードに 寄与／効果／個別／内訳 が無く、`operations` が1件のまま `None` を返す | roleキーワードへ 寄与／個別／効果／内訳／それぞれ を追加する |
| 「社会増減率の…」で `prediction_delta` が**誤って選ばれる** | 目的変数名 `社会増減率` の部分文字列 `増減` が `wants_delta` に一致する | キーワード判定の前に、**解決済みの目的変数名と地域名を質問文から除去**してから照合する |
| 「住宅の変更で注意すべき点は？」が**一般知識**に落ちる（個別対象を無視） | `classify_simulation_knowledge_question()` の `注意` `限界` が広く、scope解決より先に走る | 知識判定を下記の2段階に分ける |
| 「変更した説明変数と主成分を教えて」で**全体deltaのFactが無い** | `changed_inputs` だけがplanに入る。FR-2は全体deltaと増減方向まで要求する | 全変更質問（`change_ids == ("scope:all",)`）では `prediction_delta` capabilityも常にplanへ含める。既存eval期待値も更新する |

#### 一般知識判定の2段階化（既存テストを壊さないための制約）

`classify_simulation_knowledge_question()` を単純にcatalog照合の後ろへ移動してはならない。
既存テスト `test_general_knowledge_does_not_require_result_or_llm` と
`test_result_guarantee_question_is_answered_as_general_caution` が、
一般知識質問では `snapshotter` が**呼ばれないこと**を検証しているためである。
catalogは保存済み結果を読まなければ作れないので、順序を入れ替えると両テストが壊れる。

したがって判定を強度で2段階に分ける。

| 段階 | 一致条件 | 扱い |
|---|---|---|
| 確定一般知識 | `〜とは` / `what-ifとは` / `before` `after` の意味 / `結果どおり` / `必ず` / `保証` / `因果` / `政策効果` / `説明変数を変える` / `主成分を動かす` | 従来どおり即座に一般知識。**snapshotもresultも読まない** |
| 弱一致 | `注意` / `限界` のみ | 保留し、snapshot・result・catalogを読んだうえで、catalog内の対象名または個別結果を指す語（予測値／実測値／変化量／寄与）を含めば `interpretive`、含まなければ一般知識 |

15問のうち #9〜#12 はすべて確定一般知識側に入るため、既存の2テストはそのまま成立する。

#### 15問の期待経路（実装とevalの正本）

capabilityの順序はregistry登録順（before_after → changed_inputs → prediction_delta）に一致させる。

| # | strategy | change_ids | 期待capabilities | answer_mode |
|---:|---|---|---|---|
| 1 | factual | – | before_after | simulation_structured |
| 2 | factual | – | before_after | simulation_structured |
| 3 | factual | `scope:all` | changed_inputs, prediction_delta | simulation_structured |
| 4 | factual | `scope:all` | changed_inputs, prediction_delta | simulation_structured |
| 5 | factual | – | prediction_delta | simulation_structured |
| 6 | factual | `feature:住宅` | changed_inputs | simulation_structured |
| 7 | factual | `component:1` | changed_inputs | simulation_structured |
| 8 | interpretive | `scope:all` | before_after, changed_inputs, prediction_delta | simulation_structured |
| 9〜12 | general_knowledge | – | （なし） | simulation_general_guidance |
| 13 | clarification | – | request_simulation_clarification | simulation_clarification |
| 14, 15 | clarification（scope不一致） | – | （なし。planner到達前に停止） | simulation_clarification |

### 2. Capability handlerで対象recordだけを返す

`simulation_capabilities.py::changed_inputs()` が `simulation_change` 引数を解釈する。

- `scope:all` → 全recordを既存順序で返す
- `feature:<name>` → 一致するfeature recordだけ
- `component:<n>` → 一致するcomponent recordだけ
- 複数指定 → 指定順ではなく**保存済み結果の順序**を維持する
- 未知ID・重複ID・`scope:all` と個別IDの併用 → `ValueError`（別recordへfallbackしない）
- 防御コピーは維持し、source resultを書き換えない

変更0件の `scope:all` は**正常なscope**として空tupleを返す。
実測で `execute_operation_plan()` は空recordsを受理する（`invalid_capability_output` にならない）ことを確認済み。

### 3. 数値事実は決定論的経路で回答する

`generate_simulation_structured_answer()` の分岐を次の順序にする。

```
1. 一般知識判定（既存）
2. snapshot / stored result / stale 検査（既存）
3. scope解決（既存 _resolve_result_scope）
4. catalog構築 + resolve_simulation_answer_intent()      ← 新規
5. strategy == clarification → 既存clarification経路
6. plan生成（factual/interpretiveとも決定論的に確定）
7. capability実行 → FactPack構築（既存）
8. strategy == factual → compose_simulation_fact_answer()  ← LLM呼出しなし
   strategy == interpretive → answer LLM → validate → 必要ならcomposerへfallback
9. 回答直前にscenario versionを再計算し、不一致なら既存stale応答を優先
```

`planner` 引数は互換のため残すが、`factual` では呼ばない。

### 4. Factから決定論的に回答を組み立てる（新規 `simulation_fact_answer.py`）

```
SimulationFactAnswer            # answer_text, fact_ids, caveats, suggested_questions
compose_simulation_fact_answer(fact_pack, intent) -> SimulationFactAnswer
```

入出力を持たない純関数とし、**Fact値の再計算をしない**（表示整形のみ。`10.0` → `10`、必要な小数は保持）。

出力規則:

- before/after: 変更前予測値・実測値・変更後試算値を**名称付きで区別**する。
- feature: 正式名 / `value_before` → `value_after` / requested change + unit / 個別prediction delta + unit を**同一項目内**に並べる。
- component: `PC<n>`（label） / requested change + unit / 個別prediction delta + unit。存在しない before/after は**生成しない**。
- 全件: 各変更を1項目ずつ出し、その後に全体deltaとdirectionを**別文**で出す。
- 全体delta: target、値、unit、direction、what-if予測であることを明示する。
- prediction deltaまたは個別寄与に触れる場合のみ「現在の回帰モデル上の試算であり、因果効果や実現を保証しない」旨を1文添える（FR-7の「毎回長い注意書きを繰り返さない」に対応）。
- 数値を出したFactだけをcitationへ入れ、順序と重複排除を安定させる。
- FR-8の3状態を書き分ける。
  - 変更0件 → 「変更された説明変数・主成分はありません。」
  - 全体delta 0 → 「変更後の予測値に変化はありません。」
  - 個別prediction delta 0 → 変更内容を示した上で「このモデル上の予測寄与は0%ポイントです。」

変更0件のときcitationが空にならないよう、**全変更質問では常に `prediction_delta` capabilityも
planへ含める**（設計1の判断と同じ理由）。`changed_inputs` だけのplanで0件になると
FactPackが空になり、eval側の `grounding_passed`
（`answer_mode != "simulation_structured" or bool(citations)`）を満たせなくなる。
なお `_SimulationSource` は `delta == 各target_deltaの合計` を検証するため、
変更0件の結果では `delta` も0であり、上の2文は同時に成立する。

対象指定質問でcatalogが空（=変更0件）の場合は「未知対象」となり、
composerではなくclarificationで対象候補が無いことを伝える。

既存responseの `answer_mode="simulation_structured"` / `context_version` / `citations` / `caveats` /
`suggested_questions` / `omitted_claim_count` を維持する。決定論的回答では `omitted_claim_count=0`。

**answer_modeの値集合は増やさない**（既存eval・frontendとの互換のため）。

### 5. Simulation固有のrole-aware Grounding

`structured_answer.py` にchanged-input Fact専用の検証を追加する。PCA / Impact / TwoDMap には適用しない。
既存 `_simulation_contract_error()`（before/after/deltaのラベル付き検査）は**そのまま維持**し、その後段に追加する。

検証単位は「claimが引用したFact集合」ではなく「**claim内でentityが言及された文節と、そのentityのFact**」とする。

1. claim textを `、` `。` `／` で文節へ分割する。
2. 各文節で、引用changed-input Factのentity alias（feature正式名 / `PC<n>` / `第n主成分` / label）を検出する。
3. 文節にentityが1つだけあれば、その文節内の全数値をそのentityのFactに対して照合する。
   entityが複数ある文節は `ambiguous_simulation_change_entity` で拒否する。
   entityが無い文節は既存のラベル付き契約（`_SIMULATION_VALUE_RE`）に委ねる。
4. 数値のroleを、直後のunit文字列と近傍の語で判定する。
   - **unitは最長一致で判定する**（`%ポイント` を `%` と誤認しない）。
   - requested change: 直後が `requested_change_unit`、または近傍に 変更/変え/引き上げ/引き下げ
   - prediction delta: 直後が `prediction_unit`、または近傍に 予測/寄与/効果/変化
   - value before/after: 直後が `value_unit`、または `→` を含む表現
5. `component` は**identityであり変更量ではない**。requested changeの候補値から除外する。
6. 照合に失敗した数値・欠落したunit・別Factの値は専用codeで拒否する。

追加する拒否code:

- `incorrect_simulation_requested_change`
- `incorrect_simulation_requested_change_unit`
- `incorrect_simulation_prediction_delta_value`
- `incorrect_simulation_prediction_delta_unit`
- `ambiguous_simulation_change_entity`
- `cross_fact_simulation_value`

汎用 `_first_ungrounded_number()` は最後の防御として維持し、role検査を通っても
Factに存在しない数値は従来どおり拒否する。

### 6. 部分除外とfallback

既存 `StructuredAnswerValidation` のaccepted/rejected分離を維持したうえで、Simulationのresponse組み立てに追加する。

- 一部claim拒否 → accepted claimだけを回答し、`omitted_claim_count` を設定する。
- caveatsへ安定コード `omitted_ungrounded_claims` を追加する（「根拠を確認できない説明は省略しました」の表示に対応）。
  このコードは `run_simulation_evaluation.py` の `ANSWER_FAILURE_CAVEATS` へは**追加しない**。
  部分除外は回答の失敗ではなく、既に `omitted_claim_count != 0` で `grounding_passed` が
  falseになるため、二重に失敗判定しない。
- `intent.requested_roles` と `intent.change_ids` を、accepted claimが引用したFactと照合する。
  必要なentity/roleが残っていなければ、**回答全体を composer へfallbackする**（文章の重複連結はしない）。
- 全claim拒否時は汎用 `UNGROUNDED_ANSWER_FALLBACK` を返さず、同じFactPackをcomposerへ渡す。
- draftがparseできない（JSON不正）場合も、分析結果質問ならcomposerへfallbackする。
- **stale contextとexecution failureではfallbackしない**（古いFactで答えない）。
- fallbackでもcitation・model prediction留保・context versionを維持し、clarificationへ戻さない。

### 7. 評価datasetとscorer

`evals/chatbot/simulation_cases.json` を5件 → Issue記載の15件へ拡張する。
既存 `required_all` / `forbidden` に加え、Simulation専用の関係期待値を分析結果ケースへ持たせる。

```json
{
  "expected_relations": [
    {
      "entity_type": "feature",
      "entity": "住宅",
      "requested_change": 10.0,
      "requested_change_unit": "%",
      "prediction_delta": 0.2,
      "prediction_unit": "%ポイント"
    }
  ],
  "forbidden_entities": ["PC1", "住環境"]
}
```

`run_simulation_evaluation.py` にcode-based scorerを追加し、文面一致ではなく次を判定する。

- entityとrequested change/unitが**同じ回答項目**に現れる
- entityと個別prediction delta/unitが**同じ回答項目**に現れる
- 全体deltaを個別deltaとして扱っていない
- 特定対象質問に非対象entityが現れない
- route / capability / required arguments / answer mode / citation / failure caveat の既存記録を維持する
- `factual` ケースで answer completion token が 0 である

scorerはproductionのprivate helperを流用せず、ケース側のrelation期待値から独立に判定する
（productionと同じ誤りを共有しないため）。

## 実装手順

### Step 0: baselineを固定する

計画作成時に実行済み（2026-08-29）。

| コマンド | 結果 |
|---|---|
| `PYTHONPATH=backend backend/.venv/bin/python -m unittest backend.tests.chatbot.test_simulation_question_planner backend.tests.chatbot.test_simulation_capabilities backend.tests.chatbot.test_simulation_structured_chat backend.tests.chatbot.test_structured_answer` | Ran 48 / OK |
| `PYTHONPATH=backend backend/.venv/bin/python -m unittest discover -s backend/tests/chatbot -t . -p 'test_*.py'` | Ran 371 / OK |

### Step 1: 失敗を再現する契約テストを先に書く

1. plannerが住宅／PC1／複数指定／全件／未知／曖昧を区別する。
2. changed-input capabilityがtyped scopeでrecordを絞る。
3. 数値事実質問でplanner completionとanswer completionがどちらも呼ばれない。
4. 住宅10%の効果誤用、PC1番号の変更量誤用、cross-Fact swap、unit swap/欠落を拒否する。
5. partial除外、全拒否fallback、JSON不正fallback、stale優先、確認ループ回避。
6. 変更なし、全体delta 0、個別寄与0。

この時点で**新規テストが期待どおり失敗し、既存371件が成功**することを確認する。

### Step 2: plannerとCapabilityの対象scope契約

1. `planner/simulation_change_catalog.py` と `planner/simulation_question_intent.py` を追加。
2. `simulation_question_planner.py` をintentからplanを組み立てる完全決定論plannerにし、scope selectをplanへ含める。
3. `SIMULATION_QUESTION_PLANNER_PROMPT` とLLM plan解析経路を削除し、`completion` は受け取るだけにする。生成したplanの `capability_names` がintentの期待集合と完全一致することを検査する。
4. `capabilities.py` の `get_simulation_changed_inputs.required_arguments` に `simulation_change` を追加。
5. `simulation_capabilities.py` のhandlerでscopeを検証し、対象recordだけを返す。
6. 既存テスト（`changes_plan()` 等）をscope select込みへ更新する。

### Step 3: 決定論的composerと回答戦略

1. `simulation_fact_answer.py` を追加。
2. `simulation_structured_chat.py` の分岐をintentベースにする。
3. `factual` でplanner/answer completionを呼ばない。
4. citation / caveat / suggested questions / context version を既存responseへ組み込む。
5. FR-8の3状態を実装する（0件時に `simulation_clarification` へ落とさない）。
6. 回答直前のscenario version再検査を、決定論・LLM・fallbackの全経路へ適用する。

### Step 4: role-aware Grounding

1. entity検出と文節分割を追加。
2. unit最長一致でroleを判定し、同一Fact内の値と照合する。
3. component identityとrequested changeを区別する。
4. 専用rejection codeを返す。
5. 他画面と既存Simulation before/after契約の回帰テストを通す。

### Step 5: fallbackと診断情報

1. partial回答へcaveat codeを追加。
2. 必須role不足・全claim拒否・JSON不正をcomposer fallbackへ接続。
3. stale contextとexecution failureではfallbackしないことを固定。
4. 同じclarification文が連続しないことをテストする。

### Step 6: 15問評価の永続化

1. `simulation_cases.json` へ15件を保存。
2. relation期待値とSimulation専用scorerを追加。
3. `test_eval_cases.py` / MLflow adapterテストを更新（15件schema、planner期待値）。
4. `evals/chatbot/README.md` のSimulation節を15問と決定論/API境界へ更新。

### Step 7: 全検証とPR記録

1. import check、対象テスト、chatbot全回帰、backend全回帰。
2. 実API 15問を手動実行し、ケース別結果と 15/15 を記録。
3. API keyがreport / MLflow trace / Fact / ログへ含まれないことを確認。
4. PR説明へ変更契約・fallback・非変更範囲・コマンドと結果・未検証リスクを記載。

## 変更候補ファイル

| ファイル | 変更目的 |
|---|---|
| `backend/app/services/chatbot/planner/simulation_change_catalog.py`（新規） | 変更対象のtyped catalog構築と対象解決 |
| `backend/app/services/chatbot/planner/simulation_question_intent.py`（新規） | `SimulationAnswerIntent` の決定（strategy・scope・roles） |
| `backend/app/services/chatbot/simulation_fact_answer.py`（新規） | FactPackから決定論的に回答を構成 |
| `backend/app/services/chatbot/planner/simulation_question_planner.py` | intentからのplan組み立て、scope select、LLM経路の削除 |
| `backend/app/services/chatbot/planner/capabilities.py` | changed-inputのrequired argument追加 |
| `backend/app/services/chatbot/planner/simulation_capabilities.py` | scope検証とrecord絞り込み |
| `backend/app/services/chatbot/planner/simulation_knowledge.py` | 一般知識判定の2段階化（確定／弱一致の分離） |
| `backend/app/services/chatbot/simulation_structured_chat.py` | 回答戦略分岐、composer呼出し、fallback、response組み立て |
| `backend/app/services/chatbot/structured_answer.py` | changed-input role-aware Grounding |
| `backend/tests/chatbot/test_simulation_question_planner.py` | 対象解決とplan契約 |
| `backend/tests/chatbot/test_simulation_capabilities.py` | scope束縛、絞り込み、空・ゼロ |
| `backend/tests/chatbot/test_simulation_structured_chat.py` | LLM非呼出し、回答内容、fallback、citation |
| `backend/tests/chatbot/test_structured_answer.py` | role/cross-Fact/unitの拒否 |
| `backend/tests/chatbot/test_eval_cases.py` | 15件schemaとplanner期待値 |
| `backend/tests/chatbot/test_mlflow_evaluation_adapter.py` | runner/MLflow記録の回帰 |
| `backend/evals/chatbot/simulation_cases.json` | 15問と関係期待値 |
| `backend/evals/chatbot/run_simulation_evaluation.py` | relation scorerとmetrics |
| `backend/evals/chatbot/README.md` | 実行方法と評価境界 |

`Operation` / `OperationPlan` のfield追加が必要になった場合は公開契約の拡張として**計画を止めて人間確認**する。

## テスト方針

| 観点 | 対象 | 配置場所 |
|---|---|---|
| 対象解決（alias/NFKC/未知/曖昧/同名衝突） | `resolve_change_targets` / `resolve_simulation_answer_intent` | `backend/tests/chatbot/test_simulation_question_planner.py` |
| scope束縛とrecord絞り込み、空・ゼロ | capability handlerと `validate_operation_plan` | `backend/tests/chatbot/test_simulation_capabilities.py` |
| LLM非呼出し、回答内容、fallback、citation | `generate_simulation_structured_answer` | `backend/tests/chatbot/test_simulation_structured_chat.py` |
| role/cross-Fact/unitの拒否 | `validate_structured_answer` | `backend/tests/chatbot/test_structured_answer.py` |
| 15問schemaと期待capability | eval dataset | `backend/tests/chatbot/test_eval_cases.py` |

方針:

- `.agents/rules/principles.md` に従い、**private実装ではなく利用者が観測する振る舞い**を検証する。
  具体的には response dict（`answer` / `citations` / `caveats` / `answer_mode` / `omitted_claim_count`）と
  `capability_names`、および handler が返す record 集合を対象にする。
- OpenAI APIは呼ばない。`completion=Mock(side_effect=AssertionError(...))` で
  **呼ばれないこと自体をテストする**。LLM経路は completion を注入して固定JSONを返す。
- 誤りを拒否するテストには、必ず**正しい表現が通るテストを対で**置く（過剰拒否の検出）。
- 既存fixture `simulation_result()` を再利用し、0件・delta 0・個別寄与0はその派生として作る。

## 依存とライブラリ

- **新規依存を追加しない。** 使用するのは標準ライブラリ（`re` / `unicodedata` / `dataclasses` /
  `types.MappingProxyType` / `math`）と、既にこのコードベースで使われているpydantic v2のみ。
- 実環境で確認したバージョン: Python 3.12.12 / pydantic 2.13.4。
- pydanticは既存の `StructuredAnswerDraft` / `OperationPlan` と同じ書き方
  （`ConfigDict(frozen=True, extra="forbid")`、`Field(min_length=...)`、`field_validator`）に揃える。
  新しいpydantic APIは導入しないため、追加で参照すべき一次情報はない。
- `SimulationChangeTarget` など新規の内部値はpydanticではなく、既存の
  `CapabilityFact` / `CapabilitySpec` と同じ `@dataclass(frozen=True, slots=True)` に揃える。

## 検証計画

### import check

```bash
PYTHONPATH=backend backend/.venv/bin/python -c "from app.services.chatbot.simulation_structured_chat import generate_simulation_structured_answer; from app.services.chatbot.planner.simulation_question_planner import plan_simulation_question; from app.services.chatbot.structured_answer import validate_structured_answer"
```

### 対象テスト

```bash
PYTHONPATH=backend backend/.venv/bin/python -m unittest \
  backend.tests.chatbot.test_simulation_question_planner \
  backend.tests.chatbot.test_simulation_capabilities \
  backend.tests.chatbot.test_simulation_structured_chat \
  backend.tests.chatbot.test_structured_answer \
  backend.tests.chatbot.test_eval_cases \
  backend.tests.chatbot.test_mlflow_evaluation_adapter -v
```

合格条件: 全成功／`factual` caseでanswer completion呼出し0／誤対応claimが専用codeで拒否／partial・fallback・citation・空ゼロが要件どおり。

### chatbot全回帰

```bash
PYTHONPATH=backend backend/.venv/bin/python -m unittest discover \
  -s backend/tests/chatbot -t . -p 'test_*.py'
```

合格条件: 全成功（baseline 371件以上）。**PCA / Impact / TwoDMap の期待値を書き換えて通さない。**

### backend全回帰

```bash
PYTHONPATH=backend backend/.venv/bin/python -m unittest discover \
  -s backend/tests -t . -p 'test_*.py'
```

環境依存で実行できないテストは、コマンド・エラー・代替確認・残留リスクを記録する。

### 実API 15問評価（手動gate、CI必須ではない）

```bash
cd backend && PYTHONPATH=. .venv/bin/python -m evals.chatbot.run_simulation_evaluation
```

合格条件: case count 15／answer quality 15/15／capability・required arguments・output validation・answer mode・groundingが全件期待どおり／特定対象ケースに非対象entityが無い／`factual` caseのanswer completion tokenが0／reportとMLflow traceにcredentialが無い。

API/MLflow障害時は決定論テストの成功で代替せず、**手動gate未完了**として明記する。

### AGENTS.mdのVerificationとの対応

`AGENTS.md` は backend の検証に `backend/.venv/Scripts/python.exe -m pytest` を挙げているが、
**この環境ではpytestが未インストールであり（`No module named pytest`）、パスもWindows表記である**。
実際に実行できるのは本節の `unittest` コマンドなので、実装者はそちらを使い、
報告にはコマンドと結果をそのまま記録する（実行不能な検証を成功扱いしない）。

frontendの `npm run lint` / `npm run build` は、frontendを変更しないため対象外。

### ブラウザでの動作確認

決定論的テストは固定fixtureで意味関係を検証する。ブラウザ確認は、
実データでも対象の取り違えが起きないことを目視で確かめる補完手段とする。

1. backendを起動する。

   ```bash
   cd backend && .venv/bin/python -m uvicorn app.main:app --reload
   ```

2. frontendを起動する（別ターミナル）。

   ```bash
   cd frontend && npm run dev
   ```

3. `http://localhost:5173` を開く。`localhost` と `127.0.0.1` を混在させない。
4. 「データ読み込み」でExcelをアップロードし、「主成分分析」→「重回帰分析」を実行する。
5. 「シミュレーション」で地域=水戸市、目的変数=人口増減率を選び、
   説明変数モードで1つの変数を +10%、主成分モードでPC1を偏差値 +5 に設定して試算する。
6. 画面右下のチャットで次を順に送信し、期待を確認する。

   | 送信する質問 | 期待する結果 |
   |---|---|
   | 変更前と変更後の予測値を教えて | 変更前予測値・実測値・変更後試算値が区別され、画面の値と一致する |
   | 何を変更して予測値がどれだけ増えたの？ | 変更した各入力と個別寄与、全体の変化量が別々に示される |
   | （変更した説明変数名）はどのように変更したの？ | その変数だけが返り、PC1や他の変数が混ざらない |
   | 主成分PC1はどのように変更したの？ | PC1の偏差値変更と個別寄与だけが返る。`1` を変更量として述べない |
   | 日立市の変更前と変更後の予測値を教えて | 保存結果と地域が一致しない旨を返す |

7. 数値入りの回答に出典（citation）が表示され、予測変化量に触れる回答では
   モデル上の試算である旨が添えられていることを確認する。
8. 確認後、起動したサーバーを停止する。

なお基準fixtureの数値（-0.5 → -0.2 など）は実データでは再現しないため、
ブラウザ確認では**値の一致ではなく対象・単位・役割の対応**を見る。

### frontend・配布

frontend・公開API schema・依存・PyInstaller設定を変更しないため対象外。
波及した場合は計画逸脱として停止し、検証範囲を再承認する。

## リスクと対策

| リスク | 対策 |
|---|---|
| 日本語regexの過剰拒否・見逃し | 決定論的回答を主経路にし、validatorはchanged-inputに限定。正常表現と異常表現を対でテスト固定 |
| `%` と `%ポイント` のunit誤判定 | unit照合を最長一致にし、両unitの交換・欠落テストを必須にする |
| `scope:all` と実在feature名の衝突 | `scope:` / `feature:` / `component:` を予約prefixにし、catalog生成時に区別 |
| featureとcomponent labelの同名衝突 | typed IDで内部識別し、自然言語が曖昧ならclarification |
| required argument追加による既存plan破壊 | Simulation changed-inputのみに限定。既存テストのplanを同時更新し、他画面のSpecは触らない。実測で `changes_plan()` が `missing_required_arguments` になることを確認済み |
| 未消費の `select target` が余計なcapabilityを呼ぶ | resolverの期待capability集合と `capability_names` の完全一致を要求し、不一致planは採用しない |
| Fact数上限で全変更回答が失敗 | 既存 `MAX_ANSWER_FACTS=60` を維持し、超過時は既存の範囲縮小案内を返す |
| LLM解釈回答が全拒否される | 現FactPackから決定論的fallback。stale時は使用しない |
| live API評価の非決定性 | CIはMock/決定論契約をgateにし、live 15問は手動結果として記録 |
| scorerとproduction validatorが同じ誤りを共有 | evalはケース側relation期待値で独立判定 |
| 秘密情報の評価ログ混入 | 既存 `MeasuredCompletion` とMLflow masking契約を回帰テストし、report内をキー文字列で検索 |

## 停止・確認条件（needs_human）

- `Operation` / `OperationPlan` のfield追加が必要になった
- 公開API response schema、`answer_mode` の値集合の変更が必要になった
- Simulationの計算式または保存形式の変更が必要になった
- PCA / Impact / TwoDMap のvalidation挙動変更が必要になった
- 依存追加、frontend変更、配布設定変更が必要になった
- 15問の期待関係が互いに矛盾する、または実データで一意に解決できない

## PRへ残す証拠

- 変更ファイルと各責務
- 実行した検証コマンド、件数、結果
- 15問のケース別pass/failとMLflow runへの参照
- `factual` 質問でLLM answer completionが呼ばれない証拠
- rejected claim codeとfallbackの代表例
- API key非保存の確認
- 挙動変更点の明示（planner LLM廃止、全変更質問への全体delta追加、変更0件時のanswer_mode）
- 未実行の検証と残留リスク

## 懸念点・レビューしてほしいこと

1. **plannerからLLMを外す判断**（設計1）。TwoDMapと同じ完全決定論方式にすると、
   resolverが想定しない言い回しはすべて既定 `interpretive` planかclarificationになる。
   Issueの対象外リストには含まれないが、Simulationの挙動変更ではあるため承認可否を確認したい。
2. **全変更質問へ `prediction_delta` を常に含める判断**（設計1・4）。
   FR-2の「全体のprediction deltaと増減方向」を満たすために必要だが、
   既存eval `simulation-changes-and-delta` 以外の期待capability値が変わる。
3. **変更0件時のanswer_mode**。現行は `simulation_clarification` に落ちるが、
   FR-8に合わせて `simulation_structured` の確定回答へ変える。frontend表示の確認をお願いしたい。
4. **role判定に使う日本語の語彙集合**（設計5）。過剰拒否のリスクが最も高い箇所であり、
   実装時に語彙を増やす場合は正常表現のテストを必ず対で追加する方針でよいか。

## 計画レビュー履歴

3回とも、指摘は実際にコードを実行して裏付けを取った。

### 自己レビュー1: 要件適合性（15問を現行コードへ通す）

15問＋境界2問を `classify_simulation_knowledge_question()` と
`plan_simulation_question()` へ実際に通し、次の欠陥を確認した。

1. 「PC1の予測寄与はいくつ？」が決定論的判定に失敗し、**LLM plannerへ落ちる**。
   `_deterministic_result()` のキーワードに 寄与／効果／個別 が無いため。FR-1に直接違反する。
2. 「社会増減率の…」で、目的変数名の部分文字列 `増減` が `wants_delta` に一致し、
   **`prediction_delta` が誤って選ばれる**。目的変数名・地域名を除去してから照合する必要がある。
3. 「住宅の変更で注意すべき点は？」が、`注意` の広い一致で**一般知識へ落ちる**。
   個別対象名を含むのに個別結果を答えない。
4. 「変更した説明変数と主成分を教えて」は `changed_inputs` のみを選び、
   FR-2が要求する**全体deltaのFactが無い**。

改善:

- 上記4件を「現行キーワード判定の実測欠陥」表として本文へ明記し、Step 2の必須修正にした。
- 知識判定は、既存テスト（一般知識で `snapshotter` を呼ばない）を壊さないよう
  確定一般知識／弱一致の2段階に分ける設計へ変更した。
- 15問の期待経路（strategy・change_ids・capability・answer_mode）を対応表として追加し、
  実装とevalが同じ正本を参照するようにした。
- `plan_simulation_question()` のシグネチャ変更と波及先を明記した。

### 自己レビュー2: 実装可能性と既存契約（プランを実際に検証）

`required_arguments` に `simulation_change` を足した registry を組み、
実際に `validate_operation_plan()` と `execute_operation_plan()` を実行した。

確認できたこと:

- typed scopeは既存の共通binderで束縛される（単一値は文字列、複数値はタプル）。
- scope selectが無いchanged-input planは `missing_required_arguments` で失敗する（fail-closed）。
- 空recordsは `invalid_capability_output` にならない。
- 既存の `changes_plan()` が壊れる（テスト更新が必要）。

新たに見つけた欠陥:

1. `select target` + `select simulation_change`（filterなし）のplanは、
   **`get_simulation_before_after` も選んでしまう**。未消費の `select target` が
   `target` を受け付ける全capabilityの候補になるため。LLM plannerが `filter` を落とすと
   対象指定質問に無関係なFactが混入し、FR-3に違反する。
2. 変更0件で `changed_inputs` だけのplanだとFactPackが空になり、
   evalの `grounding_passed`（citation必須）を満たせない。

改善:

- plannerからLLMを排除し（TwoDMap前例）、intentの期待capability集合と
  `capability_names` の完全一致を要求する境界を追加した。
- 対象を確定できない自由記述は、clarificationではなく既定 `interpretive` planへ
  フォールバックし、FR-6の確認ループ回避を満たすようにした。
- 全変更質問には常に `prediction_delta` を含める方針を明記した。
- `omitted_ungrounded_claims` を `ANSWER_FAILURE_CAVEATS` へ入れない理由を明記した。

### 自己レビュー3: 命名と計画内整合

指摘:

1. Step 2の「LLM planner promptへtyped target IDを追加する」が、
   レビュー2で決めたLLM排除と**正面から矛盾**していた。
2. 新規モジュール `simulation_question_scope.py` が、対象目録と回答戦略という
   別の関心事を1つの名前に押し込んでおり、責務が名前から読めなかった。
3. `SimulationAnswerIntent.ambiguity` が状態か理由か候補かを名前から判断できなかった。
4. plannerのLLM廃止・全変更質問へのdelta追加・0件時のanswer_mode変更は、
   いずれも承認者の判断が要る挙動変更なのに、計画内で目立たなかった。

改善:

- Step 2の記述をLLM排除と整合する内容へ差し替えた。
- モジュールを `simulation_change_catalog.py`（目録）と
  `simulation_question_intent.py`（質問解釈）へ分割し、名前と責務を一致させた。
  新しい `get_*` 名は作らない方針を明記した。
- `ambiguity` を `clarification_code` と `candidate_names` へ分けた。
- 「懸念点・レビューしてほしいこと」節を追加し、承認が必要な4点を先頭に集約した。
- 初稿に「テスト方針（対象・配置場所・観点）」「依存とライブラリ」「ブラウザでの動作確認手順」が
  無く、別のエージェントが単体で実装に着手できない状態だった。3節を追加した。
- `AGENTS.md` のVerificationが指す `backend/.venv/Scripts/python.exe -m pytest` を実行確認したところ、
  **pytestは未インストールで、パスもWindows表記**だった。実行できるunittestコマンドを正本として明記し、
  実行不能な検証を成功扱いしない旨を添えた。

3回のレビューで未決定事項は残っていない。実API 15問評価とbackend全回帰は
コード実装後のgateであり、計画時点では未実行である（既存テストの成功で代替しない）。
