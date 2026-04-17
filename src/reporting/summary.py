"""Build compact run summaries."""

import pandas as pd


def build_run_summary(metrics_df: pd.DataFrame, variance_df: pd.DataFrame) -> pd.DataFrame:
    """Create a minimal run summary at model level."""
    metrics_summary = (
        metrics_df.groupby(["dataset", "model"], as_index=False)[["rmse", "mae"]]
        .mean()
        .rename(columns={"rmse": "mean_rmse", "mae": "mean_mae"})
    )
    variance_summary = (
        variance_df.groupby(["dataset", "model"], as_index=False)[["skill", "alpha", "skill_vp"]]
        .mean()
        .rename(columns={"skill": "mean_skill", "alpha": "mean_alpha", "skill_vp": "mean_skill_vp"})
    )
    return metrics_summary.merge(variance_summary, on=["dataset", "model"], how="left")
