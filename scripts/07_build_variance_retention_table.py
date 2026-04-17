"""Build the variance retention summary table."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from common import metrics_path, predictions_path, tables_path
from data.io import write_csv
from diagnostics.variance import build_variance_retention_summary
from utils.logging import get_logger
from utils.paths import OUTPUTS_DIR


def main() -> None:
    logger = get_logger("build_variance_retention", OUTPUTS_DIR / "logs" / "07_build_variance_retention_table.log")
    predictions_df = pd.concat(
        [
            pd.read_csv(predictions_path("baselines_predictions"), parse_dates=["origin_date", "date"]),
            pd.read_csv(predictions_path("linear_models_predictions"), parse_dates=["origin_date", "date"]),
            pd.read_csv(predictions_path("boosting_predictions"), parse_dates=["origin_date", "date"]),
        ],
        ignore_index=True,
    )
    skill_df = pd.read_csv(metrics_path("skill_by_horizon"))
    summary_df = build_variance_retention_summary(predictions_df, skill_df)
    write_csv(summary_df, tables_path("variance_retention_summary"))
    logger.info("Variance retention summary generated.")


if __name__ == "__main__":
    main()
