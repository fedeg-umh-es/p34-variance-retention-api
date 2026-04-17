"""Helpers to persist reporting tables."""

from pathlib import Path

import pandas as pd


def write_table(df: pd.DataFrame, path: Path) -> None:
    """Persist a table as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
