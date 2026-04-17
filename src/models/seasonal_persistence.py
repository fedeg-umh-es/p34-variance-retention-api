"""Seasonal persistence baseline."""

import numpy as np
import pandas as pd


def predict_seasonal_persistence(
    train_df: pd.DataFrame,
    horizon: int,
    seasonal_lag: int = 7,
    target_col: str = "y",
) -> np.ndarray:
    """Forecast using values observed one seasonal lag before each future step."""
    values = train_df[target_col].to_numpy()
    preds = []
    for step_ahead in range(1, horizon + 1):
        idx = len(values) - seasonal_lag + step_ahead - 1
        if idx < 0 or idx >= len(values):
            preds.append(float(values[-1]))
        else:
            preds.append(float(values[idx]))
    return np.array(preds, dtype=float)
