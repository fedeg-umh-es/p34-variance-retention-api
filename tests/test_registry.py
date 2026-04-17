import pandas as pd

from data.registry import filter_catalog_by_coverage


def test_filter_catalog_by_coverage_marks_short_series_as_ineligible() -> None:
    catalog_df = pd.DataFrame(
        {
            "dataset": ["pm10__a", "pm10__b"],
            "series_id": ["pm10__a", "pm10__b"],
            "pollutant": ["PM10", "PM10"],
        }
    )
    panel_df = pd.DataFrame(
        {
            "dataset": ["pm10__a"] * 4 + ["pm10__b"] * 2,
            "date": pd.to_datetime(
                [
                    "2020-01-01",
                    "2020-01-02",
                    "2020-01-03",
                    "2020-01-04",
                    "2020-01-01",
                    "2020-01-02",
                ]
            ),
            "y": [1.0, 2.0, 3.0, 4.0, 1.0, None],
        }
    )

    eligible_df, coverage_df = filter_catalog_by_coverage(
        catalog_df,
        panel_df,
        series_id_col="dataset",
        time_col="date",
        min_observed=3,
    )

    assert eligible_df["dataset"].tolist() == ["pm10__a"]
    assert coverage_df.loc[coverage_df["dataset"] == "pm10__a", "eligible_flag"].item() is True
    assert coverage_df.loc[coverage_df["dataset"] == "pm10__b", "eligible_flag"].item() is False
    assert (
        coverage_df.loc[coverage_df["dataset"] == "pm10__b", "excluded_reason"].item()
        == "insufficient_observed"
    )


def test_filter_catalog_by_coverage_overwrites_catalog_coverage_columns() -> None:
    catalog_df = pd.DataFrame(
        {
            "dataset": ["pm10__a"],
            "n_observed": [999],
            "eligible_flag": [True],
        }
    )
    panel_df = pd.DataFrame(
        {
            "dataset": ["pm10__a", "pm10__a"],
            "date": pd.to_datetime(["2020-01-01", "2020-01-02"]),
            "y": [1.0, None],
        }
    )

    eligible_df, coverage_df = filter_catalog_by_coverage(
        catalog_df,
        panel_df,
        series_id_col="dataset",
        time_col="date",
        min_observed=2,
    )

    assert eligible_df.empty
    assert coverage_df["n_observed"].item() == 1
    assert coverage_df["eligible_flag"].item() is False
