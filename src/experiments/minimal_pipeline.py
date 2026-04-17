"""Core rolling-origin pipeline for P34 minimal experiments.

run_panel_experiment() is the primary library entry point.
It is called by scripts/run_minimal_experiments.py (CLI) and can be
called directly from tests or notebooks without any CLI dependency.

ModelFn contract: (train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray
  Both persistence and fitted models must accept (train_df, test_df).
  Persistence models ignore test_df; fitted models use it for horizon length.

Memory design (Mac mini M2, 8 GB RAM):
  - Panel loaded once; series iterated by group inside iter_panel_series().
  - Each series' predictions written to parquet immediately and released.
  - Final merge reads per-series parquets sequentially, not concurrently.
  - No parallelism; no global state.
"""

from __future__ import annotations

import datetime
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data.io import write_csv, write_parquet
from data.registry import filter_catalog_by_coverage, iter_panel_series, load_panel, load_station_catalog
from diagnostics.variance import build_variance_retention_summary
from evaluation.aggregation import aggregate_metrics_by_horizon, aggregate_skill_against_baseline
from evaluation.forecasting import build_prediction_frame
from reporting.summary import build_run_summary
from splits.rolling_origin import generate_rolling_origin_splits
from utils.logging import get_logger

# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------

# A model callable receives (train_df, test_df) and returns a 1-D array of
# predictions of length len(test_df). Parameters like lags or seasonal_lag
# must be captured via functools.partial or a closure before passing here.
ModelFn = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


# ---------------------------------------------------------------------------
# Default model factory
# ---------------------------------------------------------------------------


def default_models(
    lags_ar: list[int] | None = None,
    lags_boost: list[int] | None = None,
    seasonal_lag: int = 7,
) -> dict[str, ModelFn]:
    """Return the standard P34 model dict with configurable lags.

    lags_ar:    lags for linear_ar (default [1, 2, 3, 7])
    lags_boost: lags for boosting_tabular (default [1, 2, 3, 7, 14])
    seasonal_lag: lag for seasonal_persistence (default 7 — fixed by protocol)
    """
    from models.boosting_tabular import fit_predict_boosting_tabular
    from models.linear_ar import fit_predict_linear_ar
    from models.persistence import predict_persistence
    from models.seasonal_persistence import predict_seasonal_persistence

    _lags_ar = lags_ar or [1, 2, 3, 7]
    _lags_boost = lags_boost or [1, 2, 3, 7, 14]
    _sl = seasonal_lag  # bind at factory time, not at call time

    return {
        "persistence": lambda train, test: predict_persistence(train, len(test)),
        "seasonal_persistence": (
            lambda train, test, sl=_sl: predict_seasonal_persistence(train, len(test), seasonal_lag=sl)
        ),
        "linear_ar": partial(fit_predict_linear_ar, lags=_lags_ar),
        "boosting_tabular": partial(fit_predict_boosting_tabular, lags=_lags_boost),
    }


# ---------------------------------------------------------------------------
# Per-series runner (internal)
# ---------------------------------------------------------------------------


def _run_one_series(
    series_id: str,
    series_df: pd.DataFrame,
    models: dict[str, ModelFn],
    min_train_size: int,
    horizon: int,
    step: int,
    logger,
) -> tuple[pd.DataFrame, int]:
    """Run all models for one series; return (predictions_df, n_folds)."""
    splits = generate_rolling_origin_splits(series_df, min_train_size, horizon, step)

    if not splits:
        logger.warning(
            "    no folds for %s (n=%d, min_train=%d, horizon=%d)",
            series_id, len(series_df), min_train_size, horizon,
        )
        return pd.DataFrame(), 0

    frames: list[pd.DataFrame] = []

    for split in splits:
        train_df = series_df.iloc[split.train_start_idx : split.train_end_idx + 1]
        test_df = series_df.iloc[split.test_start_idx : split.test_end_idx + 1]
        origin_date = series_df.iloc[split.origin_idx]["date"]

        for model_name, model_fn in models.items():
            try:
                y_pred = model_fn(train_df, test_df)
            except Exception as exc:
                logger.error(
                    "    model=%s fold=%d series=%s: %s",
                    model_name, split.fold, series_id, exc,
                )
                continue
            frames.append(
                build_prediction_frame(
                    series_id, model_name, split.fold, origin_date, test_df, y_pred
                )
            )

    if not frames:
        return pd.DataFrame(), 0

    return pd.concat(frames, ignore_index=True), len(splits)


# ---------------------------------------------------------------------------
# Merge helper (internal)
# ---------------------------------------------------------------------------


def _merge_series_parquets(series_dir: Path, series_ids: list[str]) -> pd.DataFrame:
    """Read and concat per-series parquets one at a time (low peak RAM)."""
    frames: list[pd.DataFrame] = []
    for sid in series_ids:
        safe_id = sid.replace("/", "_").replace(" ", "_")
        path = series_dir / f"{safe_id}.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _series_parquet_path(series_dir: Path, series_id: str) -> Path:
    return series_dir / f"{series_id.replace('/', '_').replace(' ', '_')}.parquet"


# ---------------------------------------------------------------------------
# Primary entry point
# ---------------------------------------------------------------------------


def run_panel_experiment(
    panel_name: str,
    models: dict[str, ModelFn],
    horizon: int,
    min_train_size: int,
    output_root: Path,
    skip_existing: bool = False,
    selected_series: list[str] | None = None,
    step: int = 7,
    min_observed: int = 365,
) -> dict[str, Any]:
    """Run rolling-origin experiments for all series in one panel.

    Parameters
    ----------
    panel_name:      Key in PANEL_REGISTRY (e.g. 'pm10_regular').
    models:          Model callables — use default_models() or build a custom dict.
    horizon:         Forecast horizon in days.
    min_train_size:  Minimum observations before the first fold.
    output_root:     Root for all output directories (typically REPO/outputs).
    skip_existing:   If True, skip series whose per-series parquet already exists.
    selected_series: Optional list of series IDs to process; None = all in panel.
    step:            Rolling-origin step size in days.

    Returns
    -------
    Manifest dict with artifact paths, counts, and configuration metadata.
    The script uses this dict to write run_summary.txt.
    """
    logger = get_logger(
        f"pipeline.{panel_name}",
        output_root / "logs" / f"pipeline_{panel_name}.log",
    )
    started_at = datetime.datetime.now()

    series_dir = output_root / "predictions" / "by_series"
    series_dir.mkdir(parents=True, exist_ok=True)

    panel_df = load_panel(panel_name)
    catalog_df = load_station_catalog()
    panel_catalog_df = catalog_df.loc[catalog_df["dataset"].isin(panel_df["dataset"].unique())].copy()
    if selected_series is not None:
        selected_set = set(selected_series)
        panel_catalog_df = panel_catalog_df.loc[panel_catalog_df["dataset"].isin(selected_set)].copy()
        panel_df = panel_df.loc[panel_df["dataset"].isin(selected_set)].copy()

    eligible_catalog_df, coverage_df = filter_catalog_by_coverage(
        panel_catalog_df,
        panel_df,
        series_id_col="dataset",
        time_col="date",
        min_observed=min_observed,
    )
    eligible_series = eligible_catalog_df["dataset"].sort_values().tolist()
    total = len(panel_catalog_df)

    coverage_csv = output_root / "tables" / f"{panel_name}_series_coverage.csv"
    write_csv(coverage_df, coverage_csv)

    processed_ids: list[str] = []
    fold_counts: dict[str, int] = {}
    n_skipped = 0
    n_errors = 0
    n_index = 0

    for series_id, series_df in iter_panel_series(panel_name, series_ids=eligible_series):
        n_index += 1
        out_path = _series_parquet_path(series_dir, series_id)

        if skip_existing and out_path.exists():
            logger.info("  [%d/%d] %s — exists, skipped", n_index, total, series_id)
            processed_ids.append(series_id)
            continue

        logger.info("  [%d/%d] %s (n=%d)", n_index, total, series_id, len(series_df))

        try:
            preds, n_folds = _run_one_series(
                series_id, series_df, models,
                min_train_size, horizon, step, logger,
            )
        except Exception as exc:
            logger.error("  ERROR %s: %s", series_id, exc)
            n_errors += 1
            continue

        if preds.empty:
            n_skipped += 1
            continue

        write_parquet(preds, out_path)
        processed_ids.append(series_id)
        fold_counts[series_id] = n_folds

    logger.info(
        "Series done — processed=%d, no_folds=%d, errors=%d",
        len(processed_ids), n_skipped, n_errors,
    )

    if not processed_ids:
        logger.error("No predictions generated for panel '%s'.", panel_name)
        return {
            "panel_name": panel_name,
            "series_processed": 0,
            "series_skipped_no_folds": n_skipped,
            "series_errors": n_errors,
            "min_observed": min_observed,
            "coverage_rule": f"n_observed >= {min_observed}",
            "n_series_total": len(panel_catalog_df),
            "n_series_eligible": len(eligible_series),
            "n_series_excluded": len(panel_catalog_df) - len(eligible_series),
            "coverage_table_path": str(coverage_csv),
        }

    # -------------------------------------------------------------------
    # Merge
    # -------------------------------------------------------------------
    logger.info("Merging %d per-series parquets ...", len(processed_ids))
    predictions_df = _merge_series_parquets(series_dir, processed_ids)
    all_preds_path = output_root / "predictions" / f"{panel_name}_all_predictions.parquet"
    write_parquet(predictions_df, all_preds_path)
    logger.info(
        "Merged: %d rows | %d datasets | %d models",
        len(predictions_df),
        predictions_df["dataset"].nunique(),
        predictions_df["model"].nunique(),
    )

    # -------------------------------------------------------------------
    # Metrics + skill
    # -------------------------------------------------------------------
    metrics_df = aggregate_metrics_by_horizon(predictions_df)
    skill_df = aggregate_skill_against_baseline(metrics_df, baseline_model="persistence")
    metrics_csv = output_root / "metrics" / f"{panel_name}_forecast_metrics.csv"
    skill_csv = output_root / "metrics" / f"{panel_name}_skill_by_horizon.csv"
    write_csv(metrics_df, metrics_csv)
    write_csv(skill_df, skill_csv)
    logger.info("Metrics and skill saved.")

    # -------------------------------------------------------------------
    # Variance retention
    # -------------------------------------------------------------------
    variance_df = build_variance_retention_summary(predictions_df, skill_df)
    variance_csv = output_root / "tables" / f"{panel_name}_variance_retention_summary.csv"
    write_csv(variance_df, variance_csv)
    logger.info("Variance retention summary saved — %d rows.", len(variance_df))

    # -------------------------------------------------------------------
    # Run summary CSV
    # -------------------------------------------------------------------
    run_sum_df = build_run_summary(metrics_df, variance_df)
    run_sum_csv = output_root / "reports" / f"{panel_name}_run_summary.csv"
    write_csv(run_sum_df, run_sum_csv)

    del predictions_df  # release before next panel

    elapsed = datetime.datetime.now() - started_at

    return {
        "panel_name": panel_name,
        "started_at": started_at.isoformat(timespec="seconds"),
        "elapsed_seconds": round(elapsed.total_seconds(), 1),
        "series_processed": len(processed_ids),
        "series_skipped_no_folds": n_skipped,
        "series_errors": n_errors,
        "fold_counts": fold_counts,
        "models": list(models.keys()),
        "horizon": horizon,
        "min_train_size": min_train_size,
        "step": step,
        "min_observed": min_observed,
        "coverage_rule": f"n_observed >= {min_observed}",
        "n_series_total": len(panel_catalog_df),
        "n_series_eligible": len(eligible_series),
        "n_series_excluded": len(panel_catalog_df) - len(eligible_series),
        "excluded_series_ids": coverage_df.loc[~coverage_df["eligible_flag"], "dataset"].sort_values().tolist(),
        "coverage_table_path": str(coverage_csv),
        "predictions_by_series_dir": str(series_dir),
        "all_predictions_path": str(all_preds_path),
        "metrics_csv": str(metrics_csv),
        "skill_csv": str(skill_csv),
        "variance_retention_csv": str(variance_csv),
        "run_summary_csv": str(run_sum_csv),
    }
