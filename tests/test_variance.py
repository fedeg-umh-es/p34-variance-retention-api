import pandas as pd

from diagnostics.variance import build_variance_retention_summary


def test_build_variance_retention_summary_outputs_expected_columns() -> None:
    predictions_df = pd.DataFrame(
        {
            "dataset": ["d"] * 4,
            "model": ["m"] * 4,
            "fold": [0, 1, 0, 1],
            "origin_date": pd.to_datetime(["2020-01-01"] * 4),
            "horizon": [1, 1, 2, 2],
            "date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-03", "2020-01-04"]),
            "y_true": [10.0, 14.0, 10.0, 14.0],
            "y_pred": [9.0, 13.0, 11.0, 15.0],
        }
    )
    skill_df = pd.DataFrame({"dataset": ["d", "d"], "model": ["m", "m"], "horizon": [1, 2], "skill": [0.1, 0.2]})
    out = build_variance_retention_summary(predictions_df, skill_df)

    assert list(out.columns) == [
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
    assert len(out) == 2
