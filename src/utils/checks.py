"""Common validation checks used across the pipeline."""

import pandas as pd


def require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    """Raise when required columns are missing."""
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def require_non_empty(df: pd.DataFrame, name: str = "DataFrame") -> None:
    """Raise when a dataframe is empty."""
    if df.empty:
        raise ValueError(f"{name} is empty.")
