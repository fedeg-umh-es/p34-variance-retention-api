"""Build a compact run summary report."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from common import metrics_path, reports_path, tables_path
from data.io import write_csv
from reporting.summary import build_run_summary
from utils.logging import get_logger
from utils.paths import OUTPUTS_DIR


def main() -> None:
    logger = get_logger("build_run_summary", OUTPUTS_DIR / "logs" / "08_build_run_summary.log")
    metrics_df = pd.read_csv(metrics_path("forecast_metrics"))
    variance_df = pd.read_csv(tables_path("variance_retention_summary"))
    summary_df = build_run_summary(metrics_df, variance_df)
    write_csv(summary_df, reports_path("run_summary"))
    logger.info("Run summary generated.")


if __name__ == "__main__":
    main()
