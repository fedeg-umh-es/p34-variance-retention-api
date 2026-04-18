"""Variance retention diagnostics for forecasting skill tables."""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Schema contract
# ---------------------------------------------------------------------------

VARIANCE_RETENTION_COLUMNS: list[str] = [
    "dataset",
    "model",
    "horizon",
    "skill",
    "alpha",
    "skill_vp",
    "collapse_flag",
    "inflation_flag",
    "near_ideal_flag",
]


def validate_variance_retention_schema(df: pd.DataFrame) -> None:
    """Validate that *df* conforms to the variance retention summary contract.

    Raises
    ------
    ValueError
        If required columns are missing or critical invariants are violated.
    """
    missing = set(VARIANCE_RETENTION_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    for col in ("collapse_flag", "inflation_flag", "near_ideal_flag"):
        if not df[col].dtype == "bool":
            raise ValueError(f"Column '{col}' must be bool, got {df[col].dtype}")

    for col in ("skill", "alpha", "skill_vp"):
        if not np.issubdtype(df[col].dtype, np.floating):
            raise ValueError(f"Column '{col}' must be float, got {df[col].dtype}")


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------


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
    summary = summary.loc[:, VARIANCE_RETENTION_COLUMNS]

    validate_variance_retention_schema(summary)
    return summary
