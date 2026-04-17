"""Aggregation routines for metrics and skill by horizon."""

import pandas as pd

from evaluation.metrics import mae, rmse
from evaluation.skill import relative_skill


def aggregate_metrics_by_horizon(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate RMSE and MAE per dataset, model and horizon."""
    rows: list[dict] = []
    for keys, group in predictions_df.groupby(["dataset", "model", "horizon"], sort=True):
        dataset, model, horizon = keys
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "horizon": int(horizon),
                "rmse": rmse(group["y_true"].to_numpy(), group["y_pred"].to_numpy()),
                "mae": mae(group["y_true"].to_numpy(), group["y_pred"].to_numpy()),
            }
        )
    return pd.DataFrame(rows)


def aggregate_skill_against_baseline(metrics_df: pd.DataFrame, baseline_model: str = "persistence") -> pd.DataFrame:
    """Compute relative skill per horizon against the selected baseline."""
    baseline = metrics_df.loc[metrics_df["model"] == baseline_model, ["dataset", "horizon", "rmse"]].rename(
        columns={"rmse": "baseline_rmse"}
    )
    merged = metrics_df.merge(baseline, on=["dataset", "horizon"], how="left")
    merged["skill"] = merged.apply(lambda row: relative_skill(row["rmse"], row["baseline_rmse"]), axis=1)
    return merged.loc[:, ["dataset", "model", "horizon", "skill"]]
