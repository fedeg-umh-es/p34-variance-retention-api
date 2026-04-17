"""Processing steps for train-only safe daily datasets."""

import pandas as pd

from data.validation import validate_processed_contract


def build_processed_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Return the minimal processed dataset with normalized schema."""
    processed = df.loc[:, ["date", "y"]].copy()
    processed["date"] = pd.to_datetime(processed["date"])
    processed = processed.sort_values("date").reset_index(drop=True)
    validate_processed_contract(processed)
    return processed
