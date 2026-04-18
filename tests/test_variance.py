"""Tests for the variance retention diagnostic artifact contract."""

import math

import numpy as np
import pandas as pd
import pytest

from diagnostics.variance import (
    VARIANCE_RETENTION_COLUMNS,
    build_variance_retention_summary,
    validate_variance_retention_schema,
)
from data.io import write_csv


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_predictions(
    datasets: list[str] | None = None,
    models: list[str] | None = None,
    horizons: list[int] | None = None,
    n_obs: int = 4,
    seed: int = 42,
) -> pd.DataFrame:
    """Build a synthetic predictions DataFrame."""
    datasets = datasets or ["d"]
    models = models or ["m"]
    horizons = horizons or [1, 2]
    rng = np.random.RandomState(seed)

    rows: list[dict] = []
    for ds in datasets:
        for model in models:
            for fold in range(2):
                for h in horizons:
                    base_date = pd.Timestamp("2020-01-01") + pd.Timedelta(days=fold)
                    for i in range(n_obs):
                        y_true = 10.0 + rng.randn()
                        y_pred = y_true + rng.randn() * 0.5
                        rows.append(
                            {
                                "dataset": ds,
                                "model": model,
                                "fold": fold,
                                "origin_date": base_date,
                                "horizon": h,
                                "date": base_date + pd.Timedelta(days=h + i),
                                "y_true": y_true,
                                "y_pred": y_pred,
                            }
                        )
    return pd.DataFrame(rows)


def _make_skill(
    datasets: list[str] | None = None,
    models: list[str] | None = None,
    horizons: list[int] | None = None,
    skill_value: float = 0.15,
) -> pd.DataFrame:
    """Build a synthetic skill DataFrame."""
    datasets = datasets or ["d"]
    models = models or ["m"]
    horizons = horizons or [1, 2]

    rows: list[dict] = []
    for ds in datasets:
        for model in models:
            for h in horizons:
                rows.append({"dataset": ds, "model": model, "horizon": h, "skill": skill_value})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. Schema — minimum required columns
# ---------------------------------------------------------------------------


def test_schema_columns() -> None:
    """Output must contain exactly the contracted columns, in order."""
    predictions_df = _make_predictions()
    skill_df = _make_skill()
    out = build_variance_retention_summary(predictions_df, skill_df)

    assert list(out.columns) == VARIANCE_RETENTION_COLUMNS
    assert len(out) == 2  # 1 dataset × 1 model × 2 horizons


# ---------------------------------------------------------------------------
# 2. Schema stability — varied inputs produce same schema
# ---------------------------------------------------------------------------


def test_schema_stability_on_varied_input() -> None:
    """Schema must not change when input complexity grows."""
    predictions_df = _make_predictions(
        datasets=["d1", "d2"],
        models=["m1", "m2"],
        horizons=[1, 3, 7],
    )
    skill_df = _make_skill(
        datasets=["d1", "d2"],
        models=["m1", "m2"],
        horizons=[1, 3, 7],
    )
    out = build_variance_retention_summary(predictions_df, skill_df)

    assert list(out.columns) == VARIANCE_RETENTION_COLUMNS
    assert len(out) == 2 * 2 * 3  # 2 datasets × 2 models × 3 horizons


# ---------------------------------------------------------------------------
# 3. Persistence — written to output_root
# ---------------------------------------------------------------------------


def test_output_written_to_output_root(tmp_path: object) -> None:
    """The summary CSV must be writable inside an arbitrary output_root."""
    predictions_df = _make_predictions()
    skill_df = _make_skill()
    summary_df = build_variance_retention_summary(predictions_df, skill_df)

    out_path = tmp_path / "tables" / "variance_retention_summary.csv"  # type: ignore[operator]
    write_csv(summary_df, out_path)

    assert out_path.exists()
    roundtripped = pd.read_csv(out_path)
    assert list(roundtripped.columns) == VARIANCE_RETENTION_COLUMNS
    assert len(roundtripped) == len(summary_df)


# ---------------------------------------------------------------------------
# 4. Coherence — skill_vp == skill * alpha
# ---------------------------------------------------------------------------


def test_skill_alpha_skill_vp_coherence() -> None:
    """skill_vp must equal skill * alpha for every row."""
    predictions_df = _make_predictions()
    skill_df = _make_skill()
    out = build_variance_retention_summary(predictions_df, skill_df)

    expected = out["skill"] * out["alpha"]
    np.testing.assert_allclose(out["skill_vp"].to_numpy(), expected.to_numpy(), rtol=1e-12)


# ---------------------------------------------------------------------------
# 5. Flag rules — deterministic, reproducible
# ---------------------------------------------------------------------------


def test_collapse_flag_rules() -> None:
    """collapse_flag ↔ alpha < 0.50."""
    predictions_df = _make_predictions()
    skill_df = _make_skill()
    out = build_variance_retention_summary(predictions_df, skill_df)

    for _, row in out.iterrows():
        assert row["collapse_flag"] == (row["alpha"] < 0.50), (
            f"collapse_flag mismatch at alpha={row['alpha']}"
        )


def test_inflation_flag_rules() -> None:
    """inflation_flag ↔ alpha > 1.20."""
    # Use seed that produces high-variance predictions to cover both True/False
    predictions_df = _make_predictions(seed=99)
    skill_df = _make_skill()
    out = build_variance_retention_summary(predictions_df, skill_df)

    for _, row in out.iterrows():
        assert row["inflation_flag"] == (row["alpha"] > 1.20), (
            f"inflation_flag mismatch at alpha={row['alpha']}"
        )


def test_near_ideal_flag_rules() -> None:
    """near_ideal_flag ↔ alpha ∈ [0.90, 1.10] AND skill > 0."""
    predictions_df = _make_predictions()
    # Mix of positive and zero/negative skill to exercise both branches.
    skill_df = _make_skill(horizons=[1], skill_value=0.15)
    neg_skill = _make_skill(horizons=[2], skill_value=-0.05)
    skill_df = pd.concat([skill_df, neg_skill], ignore_index=True)

    out = build_variance_retention_summary(predictions_df, skill_df)

    for _, row in out.iterrows():
        expected = (0.90 <= row["alpha"] <= 1.10) and (row["skill"] > 0)
        assert row["near_ideal_flag"] == expected, (
            f"near_ideal_flag mismatch at alpha={row['alpha']}, skill={row['skill']}"
        )


# ---------------------------------------------------------------------------
# 6. Validation — rejects malformed DataFrames
# ---------------------------------------------------------------------------


def test_validate_schema_rejects_missing_columns() -> None:
    """validate_variance_retention_schema must raise on missing columns."""
    df = pd.DataFrame({"dataset": ["d"], "model": ["m"]})
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_variance_retention_schema(df)


def test_validate_schema_rejects_wrong_flag_dtype() -> None:
    """validate_variance_retention_schema must raise on non-bool flags."""
    df = pd.DataFrame(
        {
            "dataset": ["d"],
            "model": ["m"],
            "horizon": [1],
            "skill": [0.1],
            "alpha": [0.9],
            "skill_vp": [0.09],
            "collapse_flag": [0],       # int, not bool
            "inflation_flag": [False],
            "near_ideal_flag": [True],
        }
    )
    with pytest.raises(ValueError, match="must be bool"):
        validate_variance_retention_schema(df)
