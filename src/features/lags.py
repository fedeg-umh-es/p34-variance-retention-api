"""Lag feature builders."""

import pandas as pd


def add_lag_features(df: pd.DataFrame, target_col: str = "y", lags: list[int] | None = None) -> pd.DataFrame:
    """Create lag features from past observations only."""
    lags = lags or [1, 2, 3, 7, 14]
    out = df.copy()
    for lag in lags:
        out[f"lag_{lag}"] = out[target_col].shift(lag)
    return out
