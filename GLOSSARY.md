# PCA-app Domain Glossary

Domain terminology for the PCA-app data analysis and population policy platform.

## Data & Sessions

**デフォルトデータ (Default Embedded Data)**:
アプリ同梱の標準データセット（茨城県44市町村の人口・転出入・指標データ）。利用者がファイルをアップロードしなくても即座に分析を開始できる。
_Avoid_: 初期データ, プリセット, サンプルデータ

**カスタムデータ (Uploaded Data)**:
利用者が画面からCSVまたはExcel形式でアップロードした独自の分析用データセット。セッション固有の状態として保持される。
_Avoid_: 外部データ, ユーザーデータ

**デフォルト復帰 (Reset to Default)**:
カスタムデータを破棄し、同梱のデフォルトデータによる分析状態へとセッションを初期化する操作。
_Avoid_: データクリア, 初期化

## UI Components

**データステータスバー (Data Status Bar)**:
Home画面上部に配置され、現在適用されているデータソース（デフォルトデータまたはカスタムデータ名）の表示と、アップロード展開・デフォルト復帰操作を集約するコントロールバー。
_Avoid_: アップロードヘッダー, データ管理パネル
