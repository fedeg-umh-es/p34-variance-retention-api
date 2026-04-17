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
