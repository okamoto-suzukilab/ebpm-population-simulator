# #108 エージェントの分析根拠対応

旧 `adapters/*` が回答に渡していた根拠を、公開ツールの capability と照合した。現在の adapter に固有の分析値はなく、別の adapter ツールは追加しない。

| 旧 adapter | 旧経路の主な根拠 | エージェントのツール |
|---|---|---|
| `overview` | 対象地域の指標値・偏差値・順位、比較地域との差 | `get_overview_region_metric`、`get_overview_metric_summary`、`get_overview_compare_diff` |
| `pca` | 主成分の寄与率、地域の主成分偏差値 | `get_pca_component_details`、`get_pca_region_scores` |
| `impact` | 説明変数の係数、自由度調整済み決定係数 | `get_impact_top_coefficients`、`get_impact_feature_detail`、`get_impact_target_summary` |
| `twodmap` | 説明変数の標準化値・寄与度・象限 | `get_twodmap_feature_position`、`get_twodmap_quadrant_points` |
| `simulation` | 変更前の推計値・実績値、変更後・差、入力ごとの寄与 | `get_simulation_before_after`、`get_simulation_prediction_delta`、`get_simulation_changed_inputs` |

旧 adapter は選択画面の根拠を一括で生成する。エージェントは質問に必要な capability だけを呼ぶため、同じ画面でもツールを呼ばなければ数値は根拠として使えない。数値検出は実際に返ったツール結果と質問文に限定する。
