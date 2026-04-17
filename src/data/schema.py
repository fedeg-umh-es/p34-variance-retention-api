"""Data contracts for raw, processed and prediction tables."""

PROCESSED_COLUMNS = ["date", "y"]
PREDICTION_COLUMNS = ["dataset", "model", "fold", "origin_date", "horizon", "date", "y_true", "y_pred"]
SKILL_COLUMNS = ["dataset", "model", "horizon", "skill"]
VARIANCE_RETENTION_COLUMNS = [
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
