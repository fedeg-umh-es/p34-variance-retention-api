"""Forecasting evaluation helpers."""

import numpy as np
import pandas as pd

from data.schema import PREDICTION_COLUMNS


def build_prediction_frame(
    dataset: str,
    model: str,
    fold: int,
    origin_date: pd.Timestamp,
    test_df: pd.DataFrame,
    y_pred: np.ndarray,
    target_col: str = "y",
) -> pd.DataFrame:
    """Build the normalized prediction table for a single fold."""
    out = pd.DataFrame(
        {
            "dataset": dataset,
            "model": model,
            "fold": fold,
            "origin_date": pd.to_datetime(origin_date),
            "horizon": np.arange(1, len(test_df) + 1, dtype=int),
            "date": pd.to_datetime(test_df["date"]).to_numpy(),
            "y_true": test_df[target_col].to_numpy(dtype=float),
            "y_pred": y_pred.astype(float),
        }
    )
    return out.loc[:, PREDICTION_COLUMNS]
