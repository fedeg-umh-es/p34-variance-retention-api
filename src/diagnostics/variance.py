"""Variance retention diagnostics for forecasting skill tables."""

import numpy as np
import pandas as pd


def compute_alpha(group: pd.DataFrame) -> float:
    """Compute variance retention as var(y_pred) / var(y_true)."""
    true_var = float(np.var(group["y_true"].to_numpy(), ddof=0))
    pred_var = float(np.var(group["y_pred"].to_numpy(), ddof=0))
    if true_var == 0:
        return 0.0
    return pred_var / true_var


def build_variance_retention_summary(predictions_df: pd.DataFrame, skill_df: pd.DataFrame) -> pd.DataFrame:
    """Build the final variance retention summary table."""
    rows: list[dict] = []
    grouped = predictions_df.groupby(["dataset", "model", "horizon"], sort=True)
    for keys, group in grouped:
        dataset, model, horizon = keys
        alpha = compute_alpha(group)
        rows.append({"dataset": dataset, "model": model, "horizon": int(horizon), "alpha": alpha})

    alpha_df = pd.DataFrame(rows)
    summary = skill_df.merge(alpha_df, on=["dataset", "model", "horizon"], how="left")
    summary["skill_vp"] = summary["skill"] * summary["alpha"]
    summary["collapse_flag"] = summary["alpha"] < 0.50
    summary["inflation_flag"] = summary["alpha"] > 1.20
    summary["near_ideal_flag"] = summary["alpha"].between(0.90, 1.10, inclusive="both") & (summary["skill"] > 0)
    return summary.loc[
        :,
        ["dataset", "model", "horizon", "skill", "alpha", "skill_vp", "collapse_flag", "inflation_flag", "near_ideal_flag"],
    ]
