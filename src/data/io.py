"""I/O helpers for tabular forecasting data."""

from pathlib import Path

import pandas as pd

from data.schema import PROCESSED_COLUMNS
from utils.checks import require_columns


def read_daily_dataset(path: Path) -> pd.DataFrame:
    """Read a CSV dataset with at least `date` and `y`."""
    df = pd.read_csv(path, parse_dates=["date"])
    require_columns(df, PROCESSED_COLUMNS)
    return df.sort_values("date").reset_index(drop=True)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """Persist a dataframe as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Persist a dataframe as parquet (preferred for large prediction artifacts)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
