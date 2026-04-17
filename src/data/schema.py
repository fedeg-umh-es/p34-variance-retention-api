"""Data contracts for raw, processed and prediction tables."""

# Columns present in H* canonical parquet panels (before normalization).
CANONICAL_COLUMNS = ["dataset", "timestamp", "y", "pollutant", "city", "station_id"]

# Minimal processed contract: what every series-level function receives/returns.
PROCESSED_COLUMNS = ["date", "y"]

# Full prediction contract.
# - origin_date: last observation date in the training window (= train_end)
# - train_end:   explicit alias of origin_date — for auditing leakage-free property
# - test_start:  first forecast date — verifiable: test_start > train_end always holds
PREDICTION_COLUMNS = [
    "dataset", "model", "fold",
    "origin_date", "train_end", "test_start",
    "horizon", "date", "y_true", "y_pred",
]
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
