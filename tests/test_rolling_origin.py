import pandas as pd

from splits.rolling_origin import generate_rolling_origin_splits


def test_rolling_origin_respects_temporal_order() -> None:
    df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=20, freq="D"), "y": range(20)})
    splits = generate_rolling_origin_splits(df, min_train_size=10, horizon=3, step=3)

    assert splits
    for split in splits:
        assert split.train_end_idx < split.test_start_idx
        assert split.test_end_idx - split.test_start_idx + 1 == 3
