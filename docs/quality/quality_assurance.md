# Quality Assurance

PCA-appのQAは、画面が表示されることだけでなく、同じ入力から一貫した分析結果と説明が得られることを確認する。

## Core scenarios

- CSV／Excel、必須sheet、列名候補、欠損、非数値、空行、少数地域を扱う。
- データ読込後、Overview → PCA → Impact → 4象限／Simulation → Summaryの順で完了できる。
- 前段分析が未実行の場合、操作不能ではなく理由と次の操作を表示する。
- データ再読込後、古いPCA、Impact、説明、simulation結果を表示しない。
- 自治体、比較自治体、目的変数、主成分数を変えたとき、表示とAPI requestが一致する。
- 数値の符号、単位、桁、率、パーセントポイント、標準化値を誤表示しない。
- LLM失敗、無効API key、rate limit、network errorから安全に復旧できる。
- API keyがsessionStorage以外へ残らない。
- 開発版とPyInstaller版でroute、asset、knowledge index、SPA fallbackが一致する。

## UI states

変更画面ではloading、error、empty、disabled、success、再実行、keyboard操作、狭い画面幅を確認する。グラフだけに意味を依存せず、凡例、単位、選択状態を読めるようにする。
