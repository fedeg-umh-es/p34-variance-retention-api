"""Persistence baseline."""

import numpy as np
import pandas as pd


def predict_persistence(train_df: pd.DataFrame, horizon: int, target_col: str = "y") -> np.ndarray:
    """Repeat the last observed value for all forecast steps."""
    last_value = float(train_df[target_col].iloc[-1])
    return np.repeat(last_value, horizon)
