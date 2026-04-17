"""Validation routines for raw and processed PM10 datasets."""

import pandas as pd

from data.schema import PROCESSED_COLUMNS
from utils.checks import require_columns, require_non_empty


def validate_processed_contract(df: pd.DataFrame) -> None:
    """Validate the minimal processed contract."""
    require_non_empty(df, "processed dataset")
    require_columns(df, PROCESSED_COLUMNS)
    if df["date"].isna().any():
        raise ValueError("Column `date` contains missing values.")
    if df["y"].isna().any():
        raise ValueError("Column `y` contains missing values.")
    if not df["date"].is_monotonic_increasing:
        raise ValueError("Column `date` must be sorted ascending.")
    if df["date"].duplicated().any():
        raise ValueError("Column `date` contains duplicates.")
