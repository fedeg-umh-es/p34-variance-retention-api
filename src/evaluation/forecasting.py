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
    _origin = pd.to_datetime(origin_date)
    _test_start = pd.to_datetime(test_df["date"].iloc[0])
    out = pd.DataFrame(
        {
            "dataset": dataset,
            "model": model,
            "fold": fold,
            "origin_date": _origin,
            "train_end": _origin,        # explicit: last training date (== origin_date)
            "test_start": _test_start,   # explicit: first forecast date
            "horizon": np.arange(1, len(test_df) + 1, dtype=int),
            "date": pd.to_datetime(test_df["date"]).to_numpy(),
            "y_true": test_df[target_col].to_numpy(dtype=float),
            "y_pred": y_pred.astype(float),
        }
    )
    return out.loc[:, PREDICTION_COLUMNS]
