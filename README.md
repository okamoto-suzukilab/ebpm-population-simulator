# 人口減少対策等シミュレーター

> 茨城県政策企画部統計課 × 茨城大学大学院理工学研究科 複雑系データサイエンス研究室


都道府県・市区町村ごとの地域データを可視化し、人口増減（自然増減・社会増減）を
引き起こす要因を分析するための **EBPM（Evidence-Based Policy Making）支援ツール** です。
主成分分析・重回帰分析・要因分解・シミュレーションを通じて、人口減少を緩和する
仮説づくりとその効果検証を支援します。各分析結果は LLM（OpenAI）が自然言語で解説し、
全画面に常駐するチャットボットには、ツールの使い方と画面に表示中の分析結果を質問できます。

本リポジトリは、もともと Python（Plotly Dash）+ PyInstaller で配布されていたアプリを、
**React (Vite) + FastAPI** のモダンなフルスタック構成に再構築したものです。

> **このリポジトリについて**：開発は非公開のリポジトリで行っており、ここはその時点の
> ソースコードを 1 コミットにまとめた公開用のスナップショットです。Issue / PR 番号は
> 開発リポジトリのものを指します。ライセンスは付けていません（All rights reserved）。
> 閲覧は自由ですが、利用・改変・再配布には許可が必要です。

---

## 目次

- [目的](#目的)
- [前提（分析の考え方）](#前提分析の考え方)
- [画面と分析ステップ](#画面と分析ステップ)
- [LLM による説明補助](#llm-による説明補助)
- [チャットボット](#チャットボット)
- [技術スタック](#技術スタック)
- [アーキテクチャ](#アーキテクチャ)
- [起動方法](#起動方法)
- [テストと評価](#テストと評価)
- [ビルド（exe 配布）](#ビルドexe-配布)
- [Docker / デモ公開](#docker--デモ公開)
- [API エンドポイント](#api-エンドポイント)
- [使用データ](#使用データ)
- [KPI ツリー](#kpi-ツリー)
- [計算式](#計算式)
- [関連ドキュメント](#関連ドキュメント)

---

## 目的

- 都道府県・市町村ごとの地域データを可視化することで現状を把握しつつ、人口増減
  （自然増減・社会増減）を引き起こす要因を分析します。
- 主成分分析や重回帰分析を行うことで、地方自治体における人口増減が何によって発生
  しているのかを明らかにします。
- 分析結果から人口減少を緩和するヒント（仮説）を探り、シミュレーション機能によって
  仮説の効果を検証します。
- 自治体間の比較により強みや弱みを把握し、SWOT 分析等の基礎資料としても活用できます。

客観的なデータに基づいて施策を立案する方法論を **EBPM（Evidence-Based Policy Making）**
と呼びます。本アプリは EBPM を気軽に実践できることを目指しています。ただし本アプリ
のみで本質的な解決は難しいため、まずは担当部署を超えた横断的な議論のキッカケとして
ご活用ください。

---

## 前提（分析の考え方）

分析に用いる計算式は、人口増減などの **結果** が、いくつかの **原因** とその **影響力**
による掛け算と足し算で説明できることを前提としています（解釈を容易にするため）。

```
結果 = a1 × 原因1 + a2 × 原因2 + … + b + e
```

| 用語 | 意味 |
|------|------|
| 目的変数 | 説明したい対象（結果） |
| 説明変数 | 説明に用いる材料（原因） |
| 偏回帰係数（a） | 原因の影響力 |
| 切片（b） | 定数項 |
| 残差（e） | 説明できない部分 |

**注意事項**

- 計算式の妥当性を高めるには良い説明変数を選ぶ必要があるため、本アプリでは有識者への
  ヒアリングや予備分析を踏まえ、人口増減に影響し得るデータを厳選しています。
- ユーザー独自の判断で、新規データの追加・削除も可能です（添付 Excel ファイルが雛形）。
- データ数は有限であり過去に限定されるため、分析結果が絶対的な真実とは限りません
  （ChatGPT 等の AI ツールと同様）。直感に反する結果は「あくまで可能性の一つ」として
  捉えてください。

---

## 画面と分析ステップ

画面は **タブナビゲーション**（アクセントカラー `#e36209`）で構成され、以下の順番に
実行しながら分析を進めます。タブ定義は
[layout.tsx](frontend/src/components/ui/layout/layout.tsx)、ルートは
[App.tsx](frontend/src/App.tsx) を参照。加えて、全画面の右下に
[チャットボット](#チャットボット)が常駐します。

| # | タブ | ルート | 役割 |
|---|------|--------|------|
| 1 | データ読み込み | `/` | データのアップロードと相関ヒートマップ |
| 2 | 現状把握 | `/overview` | 自治体ごとの人口動態の可視化と AI 解説 |
| 3 | 主成分分析 | `/pca` | 説明変数を無相関な主成分に統合 |
| 4 | 重回帰分析 | `/impact` | 主成分・年齢構成から影響力を推定（2 段階回帰） |
| 5 | 4 象限分析 | `/twodmap` | 説明変数を 4 象限に分類して可視化 |
| 6 | シミュレーション | `/simulation` | 仮想的な変化で目的変数の改善度を試算 |
| 7 | まとめ | `/summary` | 各分析結果を統合し、施策レポートを AI 生成 |

> 注：旧 exe 版にあった「ロジックツリー」タブは廃止され、各分析を統合する
> 「まとめ（Summary）」タブに置き換わりました。KPI ツリー自体は分析の枠組みとして
> 引き続き採用しています（[KPI ツリー](#kpi-ツリー)参照）。

### (1) データ読み込み — [Home.tsx](frontend/src/pages/Home.tsx)

- 起動直後は同梱の **デフォルトデータ**（茨城県44市町村・5シート、
  `backend/app/data/default_data.xlsx`）が読み込まれており、アップロードせずに全画面を使えます
  （サーバ起動時に 1 回だけ解析し、同時アクセスがあっても二重に解析しません）。
  画面上部のデータステータスバーに適用中のデータを表示します（`GET /api/data/status`）。
- 別のデータを使うときは「別のデータを読み込む」を開き、人口増減に影響すると仮定される
  地域データ（Excel / CSV）をドラッグ＆ドロップ、またはクリックで選択してアップロードします
  （`POST /api/upload`）。Excel は全シートを保持し、先頭シートをメインデータとして扱います。
  「デフォルトに戻す」でアップロードしたデータを破棄し、デフォルトデータへ戻せます
  （`POST /api/data/reset-default`）。
- 「シートの中身を見る」を開くと、シートごとの行数・列数と列名を確認できます（`GET /api/data/sheets`）。
- 読み込み後、分析対象地域の既定値を選択でき、**「説明変数の相関行列」** と
  **「目的変数との相関行列」** の 2 つのヒートマップで変数間の関係を俯瞰できます
  （青＝正相関 / 赤＝負相関、各行で相関の絶対値上位 5 セルを強調）。
- ヒートマップのセルをクリックすると、その 2 変数の **散布図** をモーダルで表示します
  （`GET /api/data/scatter`、目的変数との組は `GET /api/data/target-scatter`）。
- 「県内市町村の比較」は `読込みデータ_市町村.xlsx`、「都道府県の比較」は
  `読込みデータ_都道府県.xlsx` を選択します。

### (2) 現状把握 — [Overview.tsx](frontend/src/pages/Overview.tsx)

- 分析したい自治体（必要なら比較自治体も）を選択し、読み込んだデータを可視化します。
- 指標テーブル（選択値・比較値・平均・平均との差・順位・**偏差値**）、偏差値のレーダー
  チャート、年齢別人口ピラミッド、特徴量の標準化値（Z-score による強み・弱み）、
  県外転出状況（サマリーカードと転出数の積み上げ棒）を表示します。
- 棒グラフをクリックすると、その指標の **市町村ランキング**（自分の順位・平均との比較）を
  表示します（`GET /api/overview/ranking`）。
- 「LLM 説明を生成」で、選択地域の特徴を AI が『強み』『課題』『特徴的な傾向』の 3 観点で
  解説します（`POST /api/overview/explain`）。

### (3) 主成分分析 — [PCA.tsx](frontend/src/pages/PCA.tsx)

- 「PCA を実行」で主成分分析を実行します（`POST /api/pca/run`、対象は「想定される原因」
  シート）。連動する地域データを統合し、無相関な主成分データに変換することで多重共線性を
  防ぎます。
- 寄与率・累積寄与率（目安 0.7〜0.8）を確認し、**スライダーで主成分の本数**を決めます
  （以降の重回帰分析・偏差値比較で使用、選択値はサーバに保存）。
- 各主成分の **負荷量（loading）** を閾値スライダー付きで表示し、主成分の意味を解釈します。
- **主成分ラベル**を手入力、または LLM で自動生成できます（`POST /api/pca/labels/auto`）。
  付けたラベルは他タブにも反映されます。
- 自治体を選び、各主成分の **偏差値**（全自治体平均＝50）をレーダーチャート・表で比較し、
  主成分内訳（`GET /api/pca/pc-breakdown`）とともに強み・弱みを確認します
  （`GET /api/pca/deviation`）。

### (4) 重回帰分析 — [Impact.tsx](frontend/src/pages/Impact.tsx)

PCA で得た主成分スコアを説明変数として、基本 4 目的変数（転入率・転出率・出生率・
死亡率）の重回帰分析を行います（`POST /api/impact/analyze`）。本実装は **2 段階回帰** です。

- **第 1 段階**：主成分スコア（属性-I）→ 各目的変数を回帰。
- **第 2 段階**：人口ピラミッドデータがある場合、第 1 段階の **残差** に対して
  年齢構成比（0-14 歳〜65 歳以上の 7 区分）を説明変数として追加回帰し、説明力を高めます。
  最終的な推定値は第 1 段階 + 第 2 段階の和です。

表示内容：

- 自由度調整済み決定係数（Adj. R²）。合成指標（人口増減率・社会増減率・自然増減率）と
  基本 4 目的変数（転入率・転出率・出生率・死亡率）を表示します。
- 主成分スコア（属性-I）の偏回帰係数（既定では折りたたみ表示。棒クリックで主成分×目的変数
  の散布図 `GET /api/impact/pc-scatter`）。
- 元の説明変数（属性-II）の偏回帰係数（主成分の係数を負荷量で展開した寄与）。グラフの棒
  （説明変数）をクリックすると散布図を表示し、その目的変数への影響について **LLM が因果の
  観点で解説**します（`POST /api/impact/explain-variable`）。解説は「因果のメカニズム」
  「相関にとどまる可能性」「偏回帰係数の妥当性」の 3 観点で出力されます。偏回帰係数全体の
  総括（`POST /api/impact/contribution-explain`）も生成できます。
- 「理想と現実のギャップ」：実現値 vs 推定値の散布図（点線 `y=x` が「実現値＝推定値」、
  緑＝実測が予測より大きい / 赤＝小さい）。選択地域のギャップを AI が解説します
  （`POST /api/impact/gap-explain`）。

### (5) 4 象限分析 — [TwoDMap.tsx](frontend/src/pages/TwoDMap.tsx)

選択した自治体について、各説明変数を 2 次元マップ上に配置します
（`GET /api/twodmap/data`、対象指標は人口増減率・社会増減率・自然増減率から選択）。

- **横軸**：その自治体における各説明変数の標準化値（平均 0）。
- **縦軸**：その変数の対象指標への寄与度（要因分解の偏回帰係数）。
- **色**：その変数で寄与が最も大きい主成分（PCA ラベルと連動）。変数は相関構造に基づく
  X-means クラスタリング（BIC でクラスタ数を自動決定）でグループ化されます。

これにより、各変数を 4 象限（強み×機会／弱み×機会／弱み×脅威／強み×脅威）に分類します。

| 象限 | 位置 | 条件 | 意味 |
|------|------|------|------|
| ① 強み×機会 | 右上 | 標準化値 ≥ 0 かつ 寄与度 ≥ 0 | 強みを活かして機会を獲得（積極活用） |
| ② 弱み×機会 | 左上 | 標準化値 < 0 かつ 寄与度 ≥ 0 | 弱みを克服して機会を獲得（改善優先） |
| ③ 弱み×脅威 | 左下 | 標準化値 < 0 かつ 寄与度 < 0 | 脅威化していない弱み（現状維持で防衛） |
| ④ 強み×脅威 | 右下 | 標準化値 ≥ 0 かつ 寄与度 < 0 | 強みが脅威に転じている変数（構造的見直し） |

- 点をクリックすると、その変数の **市町村ランキング**（自分の順位・平均との比較）を表示
  します（`GET /api/twodmap/ranking`）。
- マップ全体の解釈を AI が解説します（`POST /api/twodmap/explain`）。
- チャートは PNG 画像として保存できます（`html-to-image`）。

### (6) シミュレーション — [Simulation.tsx](frontend/src/pages/Simulation.tsx)

シミュレーション対象（KGI・KPI）と自治体を選ぶと、まず現状の **要因分解**
（積み上げ棒グラフ）を表示します。次に説明変数を仮想的に変化させて改善度を試算します
（`POST /api/simulation/run`）。操作モードは 2 種類：

- **属性-II のシミュレーション**：実際の変数（施設数・人数・所得など）を変化率（%）または
  絶対値で増減。変数選択時には、相関の高い説明変数 Top3 を併せて提示します。
- **属性-I のシミュレーション**：主成分（PC）を偏差値（+10＝+1σ）または標準偏差比（%、
  +100%＝+1σ）で増減。

結果として、変更前（回帰モデルの予測値）→ 変更後、各要因の寄与（緑＝押し上げ / 赤＝押し
下げ）、変数の実数値の変化を表示します（単位：%ポイント）。

### (7) まとめ — [Summary.tsx](frontend/src/pages/Summary.tsx)

現状把握・4 象限分析・重回帰分析の各タブで生成した解説や指標を集約し、LLM が 1 つの
**施策レポート** に統合します（`POST /api/summary/explain`）。出力は「分析から読み取れる
こと（目的変数 / 説明変数）」と「考えられる施策（7 指標ごとに複数案、寄与度の符号や象限を
根拠に提示）」で構成され、Markdown をカード形式に描画します。読み上げにも対応します。

> 各タブで少なくとも 1 つ AI 解説を生成しておくと、その内容がまとめの素材になります。

---

## LLM による説明補助

各画面では、分析結果を LLM が自然言語で説明・補助します。

- **利用プロバイダ / モデル**：OpenAI。各画面の
  [LlmModelSelector](frontend/src/components/LlmModelSelector.tsx) で応答モードを選び、
  選択値はブラウザの `localStorage` に保存されます。

  | 応答モード | モデル |
  |------------|--------|
  | 高速（推奨・既定） | `gpt-4o-mini` |
  | バランス | `gpt-4.1-mini` |
  | 深い分析 | `gpt-4.1` |

  モードとモデルの対応・出力上限はバックエンドの
  [model_policy.py](backend/app/services/llm/model_policy.py) で決めます。
- **API キーの扱い**：ユーザーが画面上で入力し、**ブラウザのセッション
  （`sessionStorage`、キー `openai_api_key`）にのみ保存**されます。サーバには保存されず、
  リクエストごとにボディで送信して利用します（サーバ側 `.env` への設定は不要）。
- **対象機能**：
  - 現状把握：地域特徴の説明（`POST /api/overview/explain`）。
  - 主成分分析：主成分ラベルの自動生成（`POST /api/pca/labels/auto`）。
  - 重回帰分析：説明変数の因果解説 / 偏回帰係数の総括 / 理想と現実のギャップ解説
    （`/api/impact/explain-variable`、`/api/impact/contribution-explain`、
    `/api/impact/gap-explain`）。
  - 4 象限分析：マップ全体の解釈（`POST /api/twodmap/explain`）。
  - まとめ：全分析を統合した施策レポート（`POST /api/summary/explain`）。

> 注：バックエンドの依存（`requirements.txt`）には Anthropic / OpenAI 両 SDK が含まれ、
> `config.py` にプロバイダ切り替えの土台がありますが、**現行実装の LLM 呼び出しはすべて
> OpenAI**（各種解説・チャットは既定で `gpt-4o-mini`、チャットボットの埋め込みは
> `text-embedding-3-small`）で、ユーザー入力キーを前提としています。

---

## チャットボット

全画面の右下に常駐するチャットボット
（[ChatWidget](frontend/src/components/chatbot/ChatWidget.tsx)）で、**ツールの使い方**と
**各画面の分析結果**に関する質問に答えます（`POST /api/chat`）。

- **既定の経路（エージェント）**：`gpt-4o-mini` のエージェント
  （[agent/](backend/app/services/chatbot/agent/)）が現在の分析状態を確認し、
  画面ごとの Capability（[planner/](backend/app/services/chatbot/planner/)）とマニュアル検索を
  ツールとして呼び出して回答します。
- **読める分析結果の例**：
  - 現状把握：指標表・偏差値、人口ピラミッド、特徴量の可視化とランキング、県外転出状況
  - 主成分分析：寄与率・負荷量・ラベル・偏差値
  - 重回帰分析：決定係数、主成分（属性-I）の偏回帰係数、元変数の寄与、理想と現実のギャップ（%単位）
  - 4 象限分析・シミュレーション・まとめの表示内容
  
  率ではない指標（実数）を聞かれた場合は、「想定される原因」を読むツールへ誘導します。
- **画面の注目候補**：フロントは、直前に操作した／表示中のブロック（最大 3 件）を
  `ui_context.candidate_blocks` として送り、質問が指す対象の特定に使います。
- **マニュアル検索（RAG）**：[backend/knowledge/](backend/knowledge/) の Markdown を埋め込んだ
  [index.json](backend/app/services/chatbot/index.json) をコサイン類似度で検索します
  （埋め込み `text-embedding-3-small`）。
- **回答の保護**：取得した根拠で確認できない数値があれば 1 回再生成し、解消しない場合は
  注意書きを付けます。候補質問は最大 3 件まで返します。分析が未実行のときは、利用できる
  情報を明示して案内します。
- **切り戻し**：問題が起きた場合は起動環境で `CHATBOT_AGENT_ENABLED=false` を設定して
  旧経路（画面別の構造化回答 + RAG）へ戻せます。
- **応答互換性**：`answer` / `sources` / `citations` / `caveats` / `suggested_questions` など、
  既存の API 応答形式を維持します。
- **API キー**：他の LLM 機能と同じく `sessionStorage` の `openai_api_key` を使用します。
- **索引の再生成**：マニュアルを更新したら
  [backend/scripts/build_index.py](backend/scripts/build_index.py) を実行して
  `index.json` を作り直します（OpenAI API キーが必要）。索引とマニュアルの整合は
  `python scripts/validate_chatbot_index.py` で検査できます（CI でも実行）。
- **評価**：横断評価セット（承認済み 212 問 + 注目候補 13 問ほか）で回答品質を測ります。
  詳細は [テストと評価](#テストと評価) を参照。

---

## 技術スタック

| レイヤー | 技術 |
|----------|------|
| フロントエンド | React 19 + TypeScript + Vite 8 |
| UI | Tailwind CSS v4 + shadcn/ui + lucide-react |
| グラフ | Recharts |
| 画像出力 | html-to-image（4 象限マップの PNG 保存） |
| Markdown 描画 | react-markdown + remark-gfm |
| 状態管理 | Zustand（クライアント状態）/ TanStack Query（サーバ状態） |
| API 通信 | axios |
| ルーティング | React Router |
| バックエンド | FastAPI + Uvicorn |
| データ処理 | Pandas, NumPy, SciPy, Scikit-learn, Statsmodels, openpyxl |
| LLM | OpenAI（解説・チャット 既定 `gpt-4o-mini` / 埋め込み `text-embedding-3-small`、ユーザー入力キー）、LangGraph（チャットの一部ワークフロー） |
| 分析状態の保存 | プロセス内メモリ（既定）/ PostgreSQL（`DATABASE_URL` 設定時、psycopg） |
| 監視（任意） | MLflow トレース（メタデータのみ、Railway デモ用） |
| 配布 | PyInstaller で単一 exe / Docker イメージ（Railway デモ） |
| CI | GitHub Actions（frontend lint・build、backend pytest・索引検証） |

---

## アーキテクチャ

![人口減少対策等シミュレーターのシステム全体構成図](docs/images/system-architecture.png)

起動・配布方式、共通の分析処理、保存先、AI連携、任意の監視構成をまとめた図です。起動・配布方式と保存先は、実行環境に応じて選択します。

```
PCA-app/
├── frontend/                  # React + Vite (TypeScript)
│   └── src/
│       ├── pages/             # Home, Overview, PCA, Impact, TwoDMap, Simulation, Summary
│       ├── components/        # FileUpload, DataStatusBar, AnalysisBlock, LlmModelSelector,
│       │                      #   chatbot/(ChatWidget, ChatPanel, ChatMessage), ui/ など
│       ├── lib/store.ts       # Zustand（LLMモデル・既定地域・各タブのUI状態と解説結果）
│       ├── store/chatStore.ts # Zustand（チャット開閉とメッセージ）
│       ├── services/api.ts    # axios クライアント
│       └── App.tsx            # ルーティング定義
├── backend/                   # FastAPI
│   ├── app/
│   │   ├── main.py            # エントリポイント / 既定データの事前解析 / CORS / 静的配信
│   │   ├── analysis_session_middleware.py  # Cookie ebpm_session によるセッション分離
│   │   ├── demo_hosting.py    # デモ用 Basic 認証と SPA 配信
│   │   ├── config.py          # 設定（LLM API キー等のひな形）
│   │   ├── api/routes/        # upload, data, overview, pca, impact, twodmap,
│   │   │                      #   simulation, summary, chat, llmops_admin
│   │   └── services/
│   │       ├── data_processor.py      # データ・PCA設定・ラベル・分析結果の読み書き
│   │       ├── analysis_session.py    # セッション保存先（インメモリ / PostgreSQL）と TTL
│   │       ├── postgres_session_state_store.py
│   │       ├── analysis/              # overview, pca, impact(2段階回帰), twodmap, simulation,
│   │       │                          #   correlation, scatter_correlation,
│   │       │                          #   各種 *_explanation（LLM 説明）, pca_labeling
│   │       ├── chatbot/               # chat.py（入口）, agent/（エージェント）,
│   │       │                          #   planner/（画面別 Capability）, answer/, adapters/,
│   │       │                          #   index.json（埋め込み索引）
│   │       ├── llm/                   # OpenAI クライアント・モデル方針・プロンプト管理
│   │       └── llmops/                # トレース・評価予算などのガバナンス
│   ├── knowledge/             # チャットボットの知識ソース（マニュアル md）
│   ├── evals/chatbot/         # チャットボットのオフライン評価（cross_screen/ ほか）
│   ├── tests/                 # pytest
│   ├── scripts/               # build_index.py, validate_chatbot_index.py, summarize_demo_traces.py
│   ├── run.py                 # ローカル起動（空きポート検出 + ブラウザ自動起動）
│   └── build.spec             # PyInstaller 設定（macOS は build_mac.spec）
├── docs/                      # ADR・設計・評価レポート・数学的解説
├── Dockerfile                 # デモ用イメージ
├── .github/workflows/ci.yml   # CI
├── GLOSSARY.md                # 用語集
└── README.md
```

**動作の仕組み**

- 開発時はフロント（`localhost:5173`）とバックエンド（`localhost:8000`）を別々に起動し、
  CORS 経由で通信します（CORS ミドルウェアは開発時のみ有効）。`api.ts` は開発時
  `http://localhost:8000`、本番時は同一オリジン（空文字）を baseURL とします。
- 本番（配布）時は、ビルド済みフロント（`dist/`）を FastAPI が静的配信し、PyInstaller で
  単一 exe にバンドルします。`run.py` が **空きポートを動的に検出**してサーバーを起動し、
  ブラウザを自動で開きます。
- アップロードしたデータ・PCA 結果・主成分の本数・ラベル・重回帰結果は、バックエンドの
  `data_processor` が `analysis_session` の保存先を通して読み書きします。Cookie `ebpm_session`
  ごとに分離し、新しいデータを読み込むと同じセッションの PCA 以降の派生状態は自動的に
  クリアされます。
  - 環境変数 `DATABASE_URL` がない場合（ローカル開発・exe）：**プロセス内メモリ**に保存。
    再起動で消え、ワーカーは 1 つに限られます（`WEB_CONCURRENCY` > 1 だと起動エラー）。
  - `DATABASE_URL` がある場合（Railway デモ）：**PostgreSQL** に保存。再デプロイ後も同じ
    ブラウザなら状態が残り、複数ワーカーで動かせます。接続できないときは起動に失敗します。

---

## 起動方法

### 開発

```bash
# バックエンド
cd backend
python -m venv .venv && source .venv/Scripts/activate   # Windows は .venv\Scripts\activate
pip install -r requirements.txt
python run.py                   # 空きポートで起動しブラウザを自動で開く
# もしくは固定ポートで: uvicorn app.main:app --reload   # http://localhost:8000

# フロントエンド（別ターミナル）
cd frontend
npm install
npm run dev                     # http://localhost:5173
```

開発画面は **http://localhost:5173** で開いてください。API 接続先は `http://localhost:8000`、CORS 許可元は `http://localhost:5173` です。`http://127.0.0.1:5173` や LAN IP で開くとブラウザ通信が拒否され、アップロード・分析を続けられません。接続エラーが出た場合は、画面の URL を `localhost` に統一して開き直してください。

LLM 機能・チャットボットは、各画面で OpenAI API キーを入力して利用します（サーバ側 `.env`
への設定は不要。キーはブラウザのセッションにのみ保存されます）。

主な環境変数（すべて任意）：

| 変数 | 既定 | 用途 |
|------|------|------|
| `SESSION_TTL_SECONDS` | `86400` | 最終アクセスからセッションを破棄するまでの秒数 |
| `SESSION_COOKIE_SECURE` | `false`（Docker イメージは `true`） | セッション Cookie に Secure を付ける |
| `DATABASE_URL` | なし | 設定すると分析状態を PostgreSQL に保存 |
| `WEB_CONCURRENCY` | `1` | uvicorn のワーカー数（2 以上は `DATABASE_URL` 必須） |
| `CHATBOT_AGENT_ENABLED` | `true` 相当 | `false` でチャットを旧経路に切り戻す |
| `DEMO_ACCESS_ENABLED` / `DEMO_ACCESS_USERNAME` / `DEMO_ACCESS_PASSWORD` | 無効 | デモ公開時の Basic 認証 |
| `LLMOPS_TRACING_ENABLED` / `LLMOPS_CAPTURE_CONTENT` / `MLFLOW_TRACKING_URI` ほか | 無効 | MLflow へのトレース送信 |

---

## テストと評価

```bash
# バックエンドのテスト（backend/ で実行）
pip install -r requirements-eval.txt -r requirements-demo.txt pytest httpx
python -m pytest
python scripts/validate_chatbot_index.py   # マニュアルと索引の整合検査

# フロントエンド（frontend/ で実行）
npm run lint
npm run build
```

- PostgreSQL 保存先のテストは `TEST_DATABASE_URL` を設定したときだけ実行されます
  （CI では postgres サービスを起動して実行）。
- CI（[.github/workflows/ci.yml](.github/workflows/ci.yml)）は `main` / `develop` への push と
  PR で、上記の lint・build・pytest・索引検証を実行します。
- チャットボットのオフライン評価は [backend/evals/chatbot/](backend/evals/chatbot/) にあります。
  画面横断の評価セットと実行方法は
  [cross_screen/README.md](backend/evals/chatbot/cross_screen/README.md) を参照してください。
  採点は 6 観点に分かれ、v2 形式のケースでは単位付き数値の換算も照合します。
  OpenAI API キーと料金設定が必要なため、CI では実行しません。
- 新旧経路の比較結果：[docs/evaluations/cross-screen-comparison-20260929.md](docs/evaluations/cross-screen-comparison-20260929.md)

---

## ビルド（exe 配布）

```bash
# 1) フロントをビルド（backend が dist/ を取り込むため先に実行）
cd frontend
npm run build                   # frontend/dist を生成

# 2) チャットボット索引を更新する場合（任意）
cd ../backend
python scripts/build_index.py   # OpenAI API キーが必要

# 3) PyInstaller でバンドル
pyinstaller build.spec          # macOS は build_mac.spec
```

- `build.spec` は `run.py` をエントリに、`frontend/dist` と `index.json` を同梱します。
- 生成物は `backend/dist/SupportTool/SupportTool.exe`。ダブルクリックするとローカル Web
  サーバーが起動し、自動的にブラウザでアプリが開きます。

---

## Docker / デモ公開

ルートの [Dockerfile](Dockerfile) は、フロントをビルドして FastAPI から同一オリジンで配信する
デモ用イメージを作ります（`/api/health` 以外は Basic 認証が必要。`DEMO_ACCESS_*` を設定）。

```bash
docker build -t ebpm-demo .
# SESSION_COOKIE_SECURE=false はローカルの HTTP で確認するときだけ付ける
docker run -p 127.0.0.1:8000:8000 \
  -e DEMO_ACCESS_ENABLED=true -e DEMO_ACCESS_USERNAME=... -e DEMO_ACCESS_PASSWORD=... \
  -e SESSION_COOKIE_SECURE=false \
  ebpm-demo   # http://localhost:8000 を開く
```

デモは Railway 上でこのイメージを動かし、`/api/health` を healthcheck に使っています。
`DATABASE_URL` を設定すると分析状態を PostgreSQL に保存し、再デプロイ後も状態が残ります。
LLM の API キーはサーバの環境変数に保存せず、利用者がブラウザで入力します。
Basic 認証は資格情報を暗号化しないため、外部に公開するときは必ず HTTPS で配信してください
（イメージの既定 `SESSION_COOKIE_SECURE=true` も HTTPS を前提にしています）。

---

## API エンドポイント

すべて prefix `/api`。Cookie `ebpm_session`（HttpOnly・SameSite=Lax）でブラウザごとに分析状態
（アップロードデータ・PCA / 重回帰結果など）を分離し、各分析が参照します。同じブラウザのタブは
状態を共有し、最終アクセスから `SESSION_TTL_SECONDS`（既定 86400 秒）で期限切れになります。
保存先はインメモリ（再起動で消える）または PostgreSQL です（[動作の仕組み](#アーキテクチャ)参照）。

| メソッド | パス | 説明 |
|----------|------|------|
| `POST` | `/api/upload` | ファイルアップロード（CSV / Excel 全シート） |
| `GET` | `/api/data/status` | 適用中のデータ（デフォルト／アップロード）の情報 |
| `GET` | `/api/data/sheets` | 適用中のデータのシートごとのシート名・行数・列名 |
| `POST` | `/api/data/reset-default` | アップロードしたデータを破棄し、デフォルトデータへ戻す |
| `GET` | `/api/data/columns` | カラム情報取得 |
| `GET` | `/api/data/preview` | データプレビュー（先頭 10 行） |
| `GET` | `/api/data/correlation` | 説明変数間の相関行列（ヒートマップ用） |
| `GET` | `/api/data/target-correlation` | 説明変数 × 目的変数の相関行列 |
| `GET` | `/api/data/scatter` | 説明変数 2 つの散布図（`col_x`, `col_y`） |
| `GET` | `/api/data/target-scatter` | 説明変数 × 目的変数の散布図（`col_x`, `col_y`） |
| `GET` | `/api/overview/options` | Overview 選択肢（地域・指標一覧） |
| `GET` | `/api/overview/region` | 自治体の基礎データ（`region`, `compare_region`） |
| `GET` | `/api/overview/pyramid[/available]` | 年齢別人口ピラミッド（と利用可否） |
| `GET` | `/api/overview/causes[/available]` | 特徴量データ（と利用可否） |
| `GET` | `/api/overview/migration[/available]` | 県外転出状況（と利用可否） |
| `GET` | `/api/overview/ranking` | 指標別の市町村ランキング（`feature`, `region`） |
| `POST` | `/api/overview/explain` | LLM による Overview 説明 |
| `POST` | `/api/pca/run` | 主成分分析の実行 |
| `GET` | `/api/pca/result` | PCA 結果取得 |
| `GET/POST` | `/api/pca/components` | 主成分本数の取得・設定 |
| `GET/POST` | `/api/pca/labels` | 主成分ラベルの取得・設定 |
| `POST` | `/api/pca/labels/auto` | LLM による主成分ラベル自動生成 |
| `GET` | `/api/pca/regions` | 地域一覧 |
| `GET` | `/api/pca/deviation` | 主成分スコアの偏差値（`region`, `n_components`） |
| `GET` | `/api/pca/pc-breakdown` | 主成分の変数内訳（`region`, `pc_index`, `loading_threshold`） |
| `GET` | `/api/impact/options` | Impact 選択肢 |
| `POST` | `/api/impact/analyze` | 重回帰分析（2 段階回帰）の実行 |
| `GET` | `/api/impact/pc-scatter` | 主成分 × 目的変数の散布図（`pc`, `target`） |
| `POST` | `/api/impact/explain-variable` | LLM による偏回帰係数の因果解説 |
| `POST` | `/api/impact/contribution-explain` | LLM による偏回帰係数の総括 |
| `POST` | `/api/impact/gap-explain` | LLM による理想と現実のギャップ解説 |
| `GET` | `/api/twodmap/options` | 4 象限分析の選択肢 |
| `GET` | `/api/twodmap/data` | 4 象限マップ用データ（`region`, `target`） |
| `GET` | `/api/twodmap/ranking` | 変数別の市町村ランキング（`feature`, `region`） |
| `POST` | `/api/twodmap/explain` | LLM による 4 象限マップ説明 |
| `GET` | `/api/simulation/options` | シミュレーション選択肢・要因分解 |
| `POST` | `/api/simulation/run` | シミュレーション実行 |
| `POST` | `/api/summary/explain` | LLM による分析全体の施策レポート生成 |
| `POST` | `/api/chat` | チャットボットへの問い合わせ（エージェント / 旧経路） |
| `GET` | `/api/health` | ヘルスチェック |

このほか、ローカル専用の管理 API（`DELETE /api/traces/expired`、`GET /api/evaluation/budget`、
`POST /api/prompts/aliases`）があります。ループバック接続とオーナートークンが必要で、デモ公開時
（`DEMO_ACCESS_ENABLED=true`）は登録されません。

---

## 使用データ

同梱の `backend/app/data/default_data.xlsx` と評価用 fixture の Excel は、茨城県・国の公開統計
（2020〜2024 年）を組み合わせて加工したものです。主な出典は下記と
[fixture/SOURCE.md](backend/evals/chatbot/cross_screen/fixture/SOURCE.md) に記載しています。
原表ごとの再配布条件の照合は完了していないため、データを二次利用する場合は各原表の
利用条件を確認してください。

### 目的変数（分析したい対象）

率（％）で統一されているため標準化は行いません。転入率・転出率・出生率・死亡率は生データ
に無いため、人口・転入数等から派生列として動的に計算します。

| 変数名 | 定義 |
|--------|------|
| 人口増減率 | (人口 − 前年度人口) ÷ 前年度人口 |
| 社会増減率 | (転入数 − 転出数) ÷ 前年度人口 |
| 自然増減率 | (出生数 − 死亡数) ÷ 前年度人口 |
| 転入率 | 転入数 ÷ 前年度人口 |
| 転出率 | 転出数 ÷ 前年度人口 |
| 出生率 | 出生数 ÷ 前年度人口 |
| 死亡率 | 死亡数 ÷ 前年度人口 |

### 説明変数（想定される原因）

人口・面積、教育、暮らしやすさ、多様性、経済、医療・福祉などのカテゴリにわたり、
有識者ヒアリングと予備分析（決定係数 R²）を踏まえて厳選した項目を用います。

### データの標準化

各説明変数は平均・標準偏差が異なるため単純比較できません。前処理として変数ごとに

```
標準化値 = (ある変数の値 − その変数の平均値) ÷ その変数の標準偏差
```

を施し、平均 0・標準偏差 1 に揃えて平等に比較します（標準化はアプリ内で実施するため、
Excel ファイル側で標準化する必要はありません）。

### カスタマイズ

- 添付の Excel ファイルがデータ管理の雛形です（主なシート：「人口関係データ」＝目的変数、
  「想定される原因」＝説明変数、「県外転出状況」「平均値」「人口ピラミッド」＝Overview 用）。
- 【人口関係データ】目的変数：変数名は変更不可ですが、別データへの置き換えは可能です。
- 【想定される原因】説明変数：列単位で追加・削除が可能です（1 行目に変数名を入力）。
- 【県外転出状況】【平均値】【人口ピラミッド】：Overview 画面で表示。変更不可。

#### 市区町村の比較

茨城県の各種統計（令和 5 年茨城県の人口、市町村早わかり、経済センサス、国土数値情報、
国勢調査、デジタル庁 Well-being 指標 ほか）を出典とします。

#### 都道府県の比較

茨城県ホームページ「指標から見た茨城」の EXCEL 一覧データ（全 47 都道府県・104 項目）
を使用します。ただし、変えようがない項目（総面積）、目的変数と同等・類似の概念
（人口増減率・自然増減率・転入超過率・合計特殊出生率・死亡率）、人口増減の結果である
項目（総人口・平均寿命・年齢区分別人口割合）は除外します。

---

## KPI ツリー

各自治体の **人口増減率を KGI（Key Goal Indicator）** と位置付け、これを段階的に分解
してツリーを構成します。

```
KGI       : 人口増減率
KPI-I     : 社会増減率 / 自然増減率
KPI-II    : 転入率 / 転出率 / 出生率 / 死亡率
属性-I    : 主成分スコア PC1, PC2, …, PCi
属性-II   : 説明変数 x1, x2, …, xk
```

- **要因の分解方向**（上 → 下）：KGI を KPI、属性へと分解していく方向。
- **統計分析の方向**（下 → 上）：重回帰分析は **KPI-II** に対して行い、その推定値から
  上位指標を組み立てます。

```
社会増減率 = 転入率 − 転出率
自然増減率 = 出生率 − 死亡率
人口増減率 = 社会増減率 + 自然増減率
```

---

## 計算式

### 主成分分析

属性-II（説明変数 x）を標準化（`StandardScaler`）した上で主成分分析（`scikit-learn`）で
統合し、互いに無相関な属性-I（主成分スコア PC）を作成します。

```
PCi(m) = a(i,1)·x1(m) + a(i,2)·x2(m) + … + a(i,k)·xk(m)
```

- `m`：自治体の識別番号（m = 1〜M）
- `a(i,k)`：混合比率（固有ベクトル / 負荷量）。全主成分スコアが無相関になるよう導出。
- 最初は説明変数と同数の主成分が得られますが（i = k）、累積寄与率を踏まえて主要な主成分
  に制限します（i ≦ k）。これにより重回帰分析の複雑さを抑え、過学習を防ぎます。

### 重回帰分析（2 段階）

KPI-II の各目的変数 y を、主成分スコア PC を説明変数として回帰します（第 1 段階、
`statsmodels` OLS）。各 PC は無相関なため多重共線性は起こりません。

```
y(m) = b1·PC1(m) + b2·PC2(m) + … + bi·PCi(m) + g + e(m)
```

- `b`：偏回帰係数（残差 e の二乗和が最小になるよう導出）
- `g`：切片（目的変数 y の平均値）
- `e`：残差

人口ピラミッドデータがある場合、**第 2 段階**として残差 e を年齢構成比（7 区分）で回帰し、
最終的な推定値は第 1 段階 + 第 2 段階の和とします。推定値 ŷ と実現値 y の比較から
自由度調整済み決定係数（Adj. R²、1 に近いほど説明力が高い）を算出します。

### 要因分解

主成分スコア PC の式を重回帰式に代入すると、元の説明変数 x に関する要因分解になります。

```
y(m) = c1·x1(m) + c2·x2(m) + … + ck·xk(m) + g + e(m)
ck = b1·a(1,k) + b2·a(2,k) + … + bi·a(i,k)
```

偏回帰係数 `c1〜ck` は重回帰分析画面で確認できます。**4 象限分析**ではこの `ck`（人口
増減率への寄与度）を縦軸、各変数の標準化値を横軸にとって可視化し、**シミュレーション**
ではこの要因分解の様子を積み上げ棒グラフで表示します。

### シミュレーション

上式の説明変数（属性-II）または主成分（属性-I）の値を手動で増減させ、目的変数 y(m) の
変化を調べます。属性-II は実数の変化を標準化変化（Δz）に換算して寄与度 `ck` を掛け、
属性-I は主成分の標準偏差を基準（偏差値 +10 = +1σ）に係数 `b` を掛けて効果を積み上げます。

> 「説明変数（自治体 m の現状）が何 % 変わると、目的変数（人口増減率など）をどの程度
> 改善できるか？」を、自治体ごとの現状に応じてシミュレーションできます。

---

## 関連ドキュメント

- 用語は [GLOSSARY.md](GLOSSARY.md)、設計判断の記録は [docs/adr/](docs/adr/) を参照してください。
- 分析手法の詳細は [docs/分析手法の数学的解説.md](docs/分析手法の数学的解説.md) にまとめています。
