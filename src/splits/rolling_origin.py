"""Rolling-origin split generation without temporal leakage."""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class RollingOriginSplit:
    """Single rolling-origin fold specification."""

    fold: int
    origin_idx: int
    train_start_idx: int
    train_end_idx: int
    test_start_idx: int
    test_end_idx: int


def generate_rolling_origin_splits(
    df: pd.DataFrame,
    min_train_size: int,
    horizon: int,
    step: int = 1,
    max_folds: int | None = None,
) -> list[RollingOriginSplit]:
    """Generate expanding-window rolling-origin folds.

    Each fold trains on `[0:origin_idx]` and tests on the subsequent `horizon` rows.
    """
    if min_train_size <= 0 or horizon <= 0 or step <= 0:
        raise ValueError("min_train_size, horizon and step must be positive.")

    n_obs = len(df)
    splits: list[RollingOriginSplit] = []
    fold = 0

    for origin_idx in range(min_train_size - 1, n_obs - horizon, step):
        split = RollingOriginSplit(
            fold=fold,
            origin_idx=origin_idx,
            train_start_idx=0,
            train_end_idx=origin_idx,
            test_start_idx=origin_idx + 1,
            test_end_idx=origin_idx + horizon,
        )
        splits.append(split)
        fold += 1
        if max_folds is not None and len(splits) >= max_folds:
            break

    return splits
