"""Minimal boosting-style tabular autoregressive model."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from features.lags import add_lag_features


def fit_predict_boosting_tabular(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    lags: list[int] | None = None,
    target_col: str = "y",
) -> np.ndarray:
    """Fit a single boosting regressor over lagged tabular features."""
    lags = lags or [1, 2, 3, 7, 14]
    design = add_lag_features(train_df[[target_col]].copy(), target_col=target_col, lags=lags).dropna()
    if design.empty:
        return np.repeat(float(train_df[target_col].iloc[-1]), len(test_df))

    X_train = design[[f"lag_{lag}" for lag in lags]].to_numpy()
    y_train = design[target_col].to_numpy()
    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(X_train, y_train)

    history = train_df[target_col].tolist()
    preds: list[float] = []
    for _ in range(len(test_df)):
        row = np.array([[history[-lag] for lag in lags]], dtype=float)
        pred = float(model.predict(row)[0])
        preds.append(pred)
        history.append(pred)
    return np.array(preds, dtype=float)
