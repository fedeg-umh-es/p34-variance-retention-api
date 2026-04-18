"""CLI wrapper for P34 minimal rolling-origin experiments.

This script only handles:
  - CLI argument parsing
  - Building the models dict (with configured lags)
  - Calling run_panel_experiment() for each panel
  - Writing the human-readable run manifest (run_summary.txt)

All experimental logic lives in src/experiments/minimal_pipeline.py.

Usage examples
--------------
# Full run (all default panels):
python scripts/run_minimal_experiments.py

# PM10 only:
python scripts/run_minimal_experiments.py --panels pm10_regular

# Single series (smoke test / debugging):
python scripts/run_minimal_experiments.py --series pm10__madrid__18

# Resume interrupted run:
python scripts/run_minimal_experiments.py --skip-existing

# Faster folds (step=14):
python scripts/run_minimal_experiments.py --step 14
"""

import argparse
import datetime
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from experiments.minimal_pipeline import default_models, run_panel_experiment
from reporting.manifest import write_run_manifest
from utils.logging import get_logger
from utils.paths import OUTPUTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(
        description="P34 minimal rolling-origin experiments (Mac mini M2 conservative).",
    )
    parser.add_argument(
        "--panels", nargs="+", default=["pm10_regular", "pm25_regular"],
        metavar="PANEL",
        help="Panel names to process (default: pm10_regular pm25_regular)",
    )
    parser.add_argument(
        "--series", nargs="+", default=None,
        metavar="SERIES_ID",
        help="Specific series IDs (default: all in --panels)",
    )
    parser.add_argument(
        "--min-train-size", type=int, default=180,
        help="Min training observations per fold (default: 180)",
    )
    parser.add_argument(
        "--horizon", type=int, default=7,
        help="Forecast horizon in days (default: 7)",
    )
    parser.add_argument(
        "--step", type=int, default=7,
        help="Rolling-origin step in days (default: 7)",
    )
    parser.add_argument(
        "--seasonal-lag", type=int, default=7,
        help="Lag for seasonal persistence baseline (default: 7 — fixed by protocol)",
    )
    parser.add_argument(
        "--lags-ar", nargs="+", type=int, default=[1, 2, 3, 7],
        metavar="LAG",
        help="Lags for linear_ar (default: 1 2 3 7)",
    )
    parser.add_argument(
        "--lags-boost", nargs="+", type=int, default=[1, 2, 3, 7, 14],
        metavar="LAG",
        help="Lags for boosting_tabular (default: 1 2 3 7 14)",
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip series whose per-series parquet already exists (resumable)",
    )
    parser.add_argument(
        "--min-observed", type=int, default=365,
        help="Minimum observed rows required for a series to be eligible (default: 365)",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Run-scoped output root.  Every run writes to its own directory
    # under outputs/runs/<run_id>/ so artefacts are isolated and
    # traceable.
    # ------------------------------------------------------------------
    run_id = f"{datetime.datetime.now().strftime('%Y%m%dT%H%M%S%f')}_{os.getpid()}"
    run_root = OUTPUTS_DIR / "runs" / run_id
    run_root.mkdir(parents=True, exist_ok=True)

    logger = get_logger(
        "run_minimal_experiments",
        run_root / "logs" / "run_minimal_experiments.log",
    )

    # ------------------------------------------------------------------
    # Models dict — configured once, shared across panels.
    # All model parameters captured at build time via default_models().
    # ------------------------------------------------------------------
    models = default_models(
        lags_ar=args.lags_ar,
        lags_boost=args.lags_boost,
        seasonal_lag=args.seasonal_lag,
    )

    # ------------------------------------------------------------------
    # Determine panels and per-panel series filter.
    # If --series is given, infer which panel each series belongs to.
    # ------------------------------------------------------------------
    if args.series:
        series_by_panel: dict[str, list[str] | None] = {}
        for s in args.series:
            panel = "pm10_regular" if s.startswith("pm10") else "pm25_regular"
            series_by_panel.setdefault(panel, []).append(s)
        panels = list(series_by_panel.keys())
    else:
        panels = args.panels
        series_by_panel = {p: None for p in panels}

    started_at = datetime.datetime.now()
    logger.info(
        "Starting P34 experiments — run_id=%s, panels=%s, horizon=%d, step=%d, "
        "min_train=%d, seasonal_lag=%d, lags_ar=%s, lags_boost=%s",
        run_id, panels, args.horizon, args.step, args.min_train_size,
        args.seasonal_lag, args.lags_ar, args.lags_boost,
    )

    # ------------------------------------------------------------------
    # Run each panel sequentially.
    # ------------------------------------------------------------------
    results: list[dict] = []
    for panel_name in panels:
        logger.info("=== Panel: %s ===", panel_name)
        result = run_panel_experiment(
            panel_name=panel_name,
            models=models,
            horizon=args.horizon,
            min_train_size=args.min_train_size,
            output_root=run_root,
            skip_existing=args.skip_existing,
            selected_series=series_by_panel.get(panel_name),
            step=args.step,
            min_observed=args.min_observed,
        )
        results.append(result)
        logger.info(
            "Panel %s done — %d series, %.1fs",
            panel_name, result.get("series_processed", 0), result.get("elapsed_seconds", 0),
        )

    # ------------------------------------------------------------------
    # Write human-readable run manifest.
    # ------------------------------------------------------------------
    elapsed_total = (datetime.datetime.now() - started_at).total_seconds()
    cli_args = {
        "run_id": run_id,
        "panels": panels,
        "horizon": args.horizon,
        "step": args.step,
        "min_train_size": args.min_train_size,
        "seasonal_lag": args.seasonal_lag,
        "lags_ar": args.lags_ar,
        "lags_boost": args.lags_boost,
        "skip_existing": args.skip_existing,
        "min_observed": args.min_observed,
        "series_filter": args.series,
    }
    manifest_path = run_root / "reports" / "run_summary.txt"
    write_run_manifest(results, cli_args, started_at.isoformat(timespec="seconds"), elapsed_total, manifest_path)
    logger.info("Run manifest written: %s", manifest_path)

    total_processed = sum(r.get("series_processed", 0) for r in results)
    total_errors = sum(r.get("series_errors", 0) for r in results)
    logger.info(
        "All done — %d series processed, %d errors, %.1fs total",
        total_processed, total_errors, elapsed_total,
    )


if __name__ == "__main__":
    main()
