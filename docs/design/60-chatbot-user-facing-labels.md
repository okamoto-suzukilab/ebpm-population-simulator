# チャットボットのユーザー向け名称を日本語正称へ統一する

- Issue: 開発リポジトリの Issue #60
- Status: in-review
- Reviewer: 未定

## 背景

### 確認済み事実

チャットボットの回答本文と出典欄に、現在の画面では使われていない英語名や内部識別子が表示される経路がある。

- RAG が参照する `backend/knowledge/*.md` には `Overview`、`Impact`、`Summary` およびタブ名としての `PCA` が残っている。
- 通常チャットの分析出典は、`backend/app/services/chatbot/chat.py` で citation ID から `analysis:` を除いただけの値をラベルとしている。このため、provenance に由来する内部データパスが表示される。
- 画面別の構造化回答にある `_fact_label()` は、未知の capability を Python の関数名のまま返す。
- `pca_structured_chat.py` には、利用者向け文言として「PCA画面」が残っている。
- `SYSTEM_PROMPT` はツール名を「人口減少等対策支援ツール」としており、Issueで定義された正称「人口減少等対策シミュレーター」と一致しない。
- knowledge の Markdown と埋め込み索引の整合性を検証する `backend/scripts/validate_chatbot_index.py` は存在するが、CIでは実行されていない。
- 画面で現在表示されるタブ名は `frontend/src/components/ui/layout/layout.tsx` に定義されている。

利用者は自治体職員であり、画面上に存在しない名称やソースコード由来の識別子は、別製品や未完成機能への参照と受け取られるおそれがある。

### 提案

ユーザー向け名称の正本をチャットボット領域の1モジュールへ集約し、回答本文、出典ラベル、RAGナレッジの各出力経路で同じ日本語正称を使用する。内部処理用の識別子と利用者向け表示名は分離する。

### 未確定

- 実APIを使った手動確認を実装者の環境で実施できるかは、OpenAI APIキーの利用可否に依存する。
- `index.json` の再生成もOpenAI APIキーを必要とする。キーを利用できない場合は、索引未更新のまま完了扱いにせず、レビュー時のブロッカーとして報告する。

## やること

- ツール名、画面名、番号付き画面名、禁止語を `backend/app/services/chatbot/labels.py` に集約する。
- 通常チャットの分析出典を、画面名と対象地域から作る日本語ラベルへ変更する。
- PCA、重回帰分析、4象限分析、シミュレーションの構造化回答で、未知 capability の内部名を表示しない。
- 回答生成プロンプトに、日本語正称を使い英語タブ名や内部識別子を出力しない契約を追加する。
- knowledge 内の旧称を修正し、埋め込み索引を再生成する。
- knowledge の禁止語、出典ラベル、未知 capability のフォールバックを回帰テストで固定する。
- CIで knowledge と `index.json` の整合性を検証する。

## やらないこと

- `router.py` にある「影響度」「二次元マップ」などの入力側エイリアスは削除しない。
- citation ID、fact ID、provenance の内部形式は変更しない。
- 公開APIのレスポンス構造は変更しない。
- 分析式、分析結果、状態管理は変更しない。
- LLM出力後の文字列置換や禁止語サニタイザは追加しない。
- 学術用語としての「主成分分析（PCA）」や実在する「PCAを実行」ボタン名は変更しない。
- フロントエンドの出典描画、画面ヘッダー、APIタイトル、`CLAUDE.md` は変更しない。
- provenance ごとの詳細な日本語対訳表は作らない。

## 設計概要

### 名称の正本

`backend/app/services/chatbot/labels.py` を追加し、少なくとも次の値を公開する。

- `TOOL_NAME`: `人口減少等対策シミュレーター`
- `SCREEN_LABELS`: 内部画面キーから番号なし日本語名への対応
- `SCREEN_LABELS_NUMBERED`: 内部画面キーから番号付き日本語名への対応
- `FORBIDDEN_TERMS`: ユーザー向けknowledgeで禁止する8語

画面名は次を正称とする。

| 内部キー | 番号なし | 番号付き |
|---|---|---|
| `home` | データ読み込み | (1)データ読み込み |
| `overview` | 現状把握 | (2)現状把握 |
| `pca` | 主成分分析 | (3)主成分分析 |
| `impact` | 重回帰分析 | (4)重回帰分析 |
| `twodmap` | 4象限分析 | (5)4象限分析 |
| `simulation` | シミュレーション | (6)シミュレーション |
| `summary` | まとめ | (7)まとめ |

禁止語は大文字小文字を区別せず、`Overview`、`Impact`、`TwoDMap`、`2DMap`、`Simulation`、`Summary`、`影響度分析`、`二次元マップ` とする。`PCA` は学術用語として正当な場合があるため、この機械検査には含めない。

`labels.py` には、内部キーと表示名を分離する理由、および「PCA」をタブ名として出力しない運用ルールをコメントで残す。

### 通常チャットの出典ラベル

`chat.py` の出典ラベル生成を独立した副作用のない関数へ切り出す。ラベルは `analysis_pack.screen` を `SCREEN_LABELS` で解決し、`analysis_pack.region` があれば末尾に付ける。

例:

- screen=`twodmap`, region=`水戸市` → `4象限分析の結果 / 水戸市`
- screen=`impact`, regionなし → `重回帰分析の結果`

citation の `id` は従来どおり `analysis:` から始まる値を返す。照合処理に使うIDと、人が読むlabelを明確に分離する。

未知のscreenを受け取っても内部キーをそのまま表示せず、`分析結果` のような一般的な日本語へフォールバックする。

### 構造化回答の出典ラベル

既知 capability の詳細ラベルは維持する。各 `_fact_label()` のフォールバックだけを共通ルールへ置き換える。

`fact_id` の名前空間を次のように画面名へ変換する。

| fact ID名前空間 | 表示 |
|---|---|
| `pca:` | 主成分分析の結果 |
| `pca-method:` | 主成分分析の結果 |
| `impact:` | 重回帰分析の結果 |
| `twodmap:` | 4象限分析の結果 |
| `simulation:` | シミュレーションの結果 |
| 未知 | 分析結果 |

capability名から画面を推測すると新しい関数名が表示される危険が残るため、利用者へ既に返しているfact IDの名前空間を使用する。

### 回答本文

次の二層で旧称の生成を抑制する。

1. knowledge から旧英語名とタブ名としての `PCA` を除去する。
2. 通常チャットおよび4種類の構造化回答プロンプトへ、日本語正称だけを使い、英語タブ名・内部キー・関数名・内部データパスを出力しない指示を追加する。

`PromptContract.name` は変更しない。同じ名前で異なるプロンプトが同時登録されない現行契約を維持する。

## 処理の流れ

```mermaid
flowchart TD
    Q[利用者の質問] --> R{回答経路}
    R -->|通常チャット| K[knowledge検索]
    K --> L[LLM回答生成]
    L --> C[引用IDを回答から抽出・検証]
    C --> D[screenとregionから日本語ラベル生成]
    R -->|構造化回答| P[plannerとcapability実行]
    P --> F[fact ID付き回答生成]
    F --> E{既知capabilityか}
    E -->|はい| S[既存の詳細ラベル]
    E -->|いいえ| N[fact ID名前空間から日本語ラベル]
    D --> O[回答と出典を返す]
    S --> O
    N --> O
```

knowledge 更新時の索引生成は次の流れとする。

```mermaid
flowchart LR
    M[knowledge Markdown更新] --> B[build_index.py]
    B -->|OpenAI Embeddings API| I[index.json再生成]
    I --> V[validate_chatbot_index.py]
    V --> T[pytest]
    V --> CI[CIで再検証]
```

## データと状態

- 新しい永続状態やDBは追加しない。
- `SCREEN_LABELS` と `SCREEN_LABELS_NUMBERED` は読み取り専用の定数として扱う。
- `analysis_pack.screen` と `analysis_pack.region` の既存値だけを表示ラベル生成に利用する。
- `fact_id`、`citation_id`、provenance は変更せず、表示時だけ日本語ラベルへ変換する。
- `index.json` はknowledge本文に対応する埋め込みとmanifestを保持する既存形式のまま再生成する。
- OpenAI APIキーは環境変数または既存スクリプトの入力としてのみ使用し、リポジトリ、ログ、アプリ状態へ保存しない。

## インターフェース

### 公開API

レスポンスのフィールド構造は変更しない。

```json
{
  "citations": [
    {
      "id": "analysis:既存の内部ID",
      "label": "4象限分析の結果 / 水戸市"
    }
  ]
}
```

変更するのは `citations[].label` の表示内容のみである。`citations[].id`、`answer_mode`、`context_version`、その他のフィールドは既存契約を維持する。

### 内部インターフェース

- 各チャットサービスは表示名を独自定義せず、`labels.py` を参照する。
- ラベル生成関数はOpenAIクライアントやインメモリ分析状態へ依存させず、単体テスト可能にする。
- 入力側ルーティングは従来どおり旧称を受理する。

## 既存機能への影響

- 回答本文: ツール名とタブ名が日本語正称へ統一される。
- 出典欄: 内部データパスや関数名ではなく、画面単位の粗い日本語ラベルになる。
- RAG検索: knowledge本文の変更に伴って埋め込みが変わるが、チャンク形式と検索処理は変えない。
- 構造化回答: 既知 capability の詳細ラベルは維持され、未知 capability の表示だけが変わる。
- 旧称入力: 「二次元マップ」などの質問は引き続き解釈できる。
- フロントエンド: APIから受け取ったlabelをそのまま描画する現行実装を維持できる。

## 実装上の制約

- 変更対象はチャットボットのユーザー向け出力に限定する。
- 禁止語検査は `backend/knowledge/*.md` だけを対象にする。Pythonソースやプロンプトは内部キーの正当な使用と区別できないため一括検査しない。
- 「PCA」は機械的に禁止せず、タブ名・画面名として残っていないことをレビューで確認する。
- `index.json` はknowledge変更と同じPRに含める。
- 索引再生成ができなかった場合、`validate_chatbot_index.py` の失敗を無視しない。
- 分析根拠の照合に使われるIDは変更しない。
- 既存のプロンプト登録名は変更しない。

## 代替案

### 出力後に禁止語を置換する

採用しない。学術用語として正当な「PCA」を誤変換する可能性があり、Markdownや引用IDを破壊するおそれもある。誤った情報源と表示生成箇所を直接修正する。

### provenance ごとの詳細な日本語対訳表を作る

採用しない。provenanceが増えるたびに対訳追加が必要となり、未対応値が内部名として再流出する。今回は画面単位の安定したラベルを使用する。

### フロントエンドで内部名を日本語化する

採用しない。内部識別子の知識がフロントエンドへ漏れ、APIを利用する別クライアントでは問題が残る。APIレスポンスを構築するバックエンドで表示ラベルを確定する。

### 内部キー自体を日本語へ変更する

採用しない。ルーター、planner、分析コンテキストなど広範囲へ影響し、Issueの表示問題に対して変更範囲が大きすぎる。

## 懸念点・レビューしてほしいこと

- 通常チャットのregion付きラベルを `画面名の結果 / 地域名` とする粒度が利用者に十分か。
- 未知のscreenまたはfact ID名前空間を `分析結果` と表示するフォールバックでよいか。内部名を漏らさないことを優先している。
- `pca_structured_chat.py` に加え、planner内の説明文に残る「PCA画面」も将来ユーザーへ露出し得る。Issueの「タブ名としてPCAを使わない」という契約に従い、ユーザー向け回答・候補文へ到達するものは本PRで「主成分分析画面」へ直す方針が妥当か確認したい。
- OpenAI APIキーを使った索引再生成と手動シナリオ確認を、実装担当者またはレビュー担当者のどちらが実施するか。
- プロンプト指示だけではLLMが禁止語を生成しないことを完全保証できない。本Issueではサニタイザをスコープ外とし、knowledge修正、プロンプト、決定的な出典ラベル生成までを保証範囲とする。

## 実装単位

### PR 1: チャットボットのユーザー向け名称を日本語正称へ統一

- 内容:
  - `labels.py` に名称の正本と安全なフォールバックを追加する。
  - 通常チャットと4種類の構造化回答の出典ラベルを日本語化する。
  - ツール名、プロンプト、ユーザー向け「PCA画面」表記を正称へ修正する。
  - knowledgeの旧称を修正し、`index.json` を再生成する。
  - 禁止語とラベル生成の回帰テストを追加する。
  - CIに `python scripts/validate_chatbot_index.py` を追加する。
- 変更候補ファイル:
  - `backend/app/services/chatbot/labels.py`
  - `backend/app/services/chatbot/chat.py`
  - `backend/app/services/chatbot/pca_structured_chat.py`
  - `backend/app/services/chatbot/impact_structured_chat.py`
  - `backend/app/services/chatbot/twodmap_structured_chat.py`
  - `backend/app/services/chatbot/simulation_structured_chat.py`
  - 必要に応じて、利用者へ届く文言を持つ `backend/app/services/chatbot/planner/*.py`
  - `backend/knowledge/01_ツール概要とデータ読み込み.md`
  - `backend/knowledge/02_各タブの使い方.md`
  - `backend/knowledge/04_FAQとトラブルシューティング.md`
  - `backend/app/services/chatbot/index.json`
  - `backend/tests/chatbot/` 配下の関連テスト
  - `.github/workflows/ci.yml`
- 検証:
  - `python -m compileall -q app` を `backend/` で実行する。
  - `python scripts/validate_chatbot_index.py` を `backend/` で実行する。
  - `python -m pytest` を `backend/` で実行する。
  - APIキーを利用できる場合、Issue記載の通常回答、分析出典、旧称入力の手動シナリオを確認する。
- 完了条件:
  - knowledgeに禁止語8語が大文字小文字を問わず存在しない。
  - タブ名としての「PCA」が列挙済みknowledgeとユーザー向け回答文に残っていない。
  - 通常チャットと構造化回答の出典labelに内部キー、関数名、provenanceが含まれない。
  - citation IDとfact IDの形式が変わっていない。
  - `router.py` の旧称入力エイリアスが維持されている。
  - `index.json` がknowledgeと一致し、CIでも整合性検証が実行される。
  - backendの既存テストを含む全pytestが成功する。
