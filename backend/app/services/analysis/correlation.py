import pandas as pd
from app.services.analysis.pca import prepare_pca_dataframe


def compute_correlation(df, method='pearson') -> dict:
    analysis_df, region_col, numeric_cols = prepare_pca_dataframe(df)
    corr = analysis_df[numeric_cols].corr(method=method)   
    matrix = [[None if pd.isna(v) else v for v in row] for row in corr.values.tolist()]
    return {'columns': numeric_cols, 'matrix': matrix}
