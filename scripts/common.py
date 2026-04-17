"""Shared script utilities."""

from pathlib import Path

from utils.paths import DATA_DIR, OUTPUTS_DIR


def dataset_raw_path(dataset: str) -> Path:
    return DATA_DIR / "raw" / f"{dataset}.csv"


def dataset_processed_path(dataset: str) -> Path:
    return DATA_DIR / "processed" / f"{dataset}.csv"


def predictions_path(name: str) -> Path:
    return OUTPUTS_DIR / "predictions" / f"{name}.csv"


def metrics_path(name: str) -> Path:
    return OUTPUTS_DIR / "metrics" / f"{name}.csv"


def tables_path(name: str) -> Path:
    return OUTPUTS_DIR / "tables" / f"{name}.csv"


def reports_path(name: str) -> Path:
    return OUTPUTS_DIR / "reports" / f"{name}.csv"


# ---------------------------------------------------------------------------
# Incremental per-series artifacts (parquet, memory-efficient pipeline)
# ---------------------------------------------------------------------------


def series_predictions_dir() -> Path:
    """Directory for incremental per-series prediction parquets."""
    return OUTPUTS_DIR / "predictions" / "by_series"


def series_predictions_parquet(series_id: str) -> Path:
    """Parquet path for a single series' predictions."""
    safe_id = series_id.replace("/", "_").replace(" ", "_")
    return series_predictions_dir() / f"{safe_id}.parquet"


def all_predictions_parquet() -> Path:
    """Merged predictions artifact (parquet, primary format)."""
    return OUTPUTS_DIR / "predictions" / "all_predictions.parquet"
