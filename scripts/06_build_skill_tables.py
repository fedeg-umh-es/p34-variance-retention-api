"""Aggregate metrics and skill tables from prediction outputs."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from common import metrics_path, predictions_path
from data.io import write_csv
from evaluation.aggregation import aggregate_metrics_by_horizon, aggregate_skill_against_baseline
from utils.logging import get_logger
from utils.paths import OUTPUTS_DIR


def main() -> None:
    logger = get_logger("build_skill_tables", OUTPUTS_DIR / "logs" / "06_build_skill_tables.log")
    frames = [
        pd.read_csv(predictions_path("baselines_predictions"), parse_dates=["origin_date", "date"]),
        pd.read_csv(predictions_path("linear_models_predictions"), parse_dates=["origin_date", "date"]),
        pd.read_csv(predictions_path("boosting_predictions"), parse_dates=["origin_date", "date"]),
    ]
    predictions_df = pd.concat(frames, ignore_index=True)
    metrics_df = aggregate_metrics_by_horizon(predictions_df)
    skill_df = aggregate_skill_against_baseline(metrics_df, baseline_model="persistence")
    write_csv(metrics_df, metrics_path("forecast_metrics"))
    write_csv(skill_df, metrics_path("skill_by_horizon"))
    logger.info("Metrics and skill tables generated.")


if __name__ == "__main__":
    main()
