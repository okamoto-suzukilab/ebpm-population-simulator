"""Column names that the analyses treat as variables."""

from __future__ import annotations

import pandas as pd

from app.services.analysis.overview import TARGET_RATE_COLUMN_ORDER
from app.services.analysis.region_column import find_region_column


def list_analysis_variable_columns(explanatory_df: pd.DataFrame | None) -> list[str]:
    # The raw columns of 「人口関係データ」 (人口, 転入数, ...) are not candidates: a short name
    # like 人口 matches inside 人口増減率 and almost any sentence, flooding the prompt with
    # undefined-variable lines. Targets are represented by their computed rate columns only.
    names = list(TARGET_RATE_COLUMN_ORDER)
    if explanatory_df is not None:
        region_column = find_region_column(explanatory_df, required=False)
        names.extend(str(column) for column in explanatory_df.columns if column != region_column)
    return list(dict.fromkeys(names))
