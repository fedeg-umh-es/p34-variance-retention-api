"""Run the single boosting tabular model."""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from common import dataset_processed_path, predictions_path
from data.io import read_daily_dataset, write_csv
from evaluation.forecasting import build_prediction_frame
from models.boosting_tabular import fit_predict_boosting_tabular
from splits.rolling_origin import generate_rolling_origin_splits
from utils.logging import get_logger
from utils.paths import OUTPUTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--min-train-size", type=int, default=180)
    parser.add_argument("--horizon", type=int, default=7)
    parser.add_argument("--step", type=int, default=7)
    args = parser.parse_args()

    logger = get_logger("run_boosting", OUTPUTS_DIR / "logs" / "05_run_boosting_model.log")
    df = read_daily_dataset(dataset_processed_path(args.dataset))
    splits = generate_rolling_origin_splits(df, args.min_train_size, args.horizon, args.step)
    frames: list[pd.DataFrame] = []

    for split in splits:
        train_df = df.iloc[split.train_start_idx : split.train_end_idx + 1]
        test_df = df.iloc[split.test_start_idx : split.test_end_idx + 1]
        origin_date = df.iloc[split.origin_idx]["date"]
        preds = fit_predict_boosting_tabular(train_df, test_df)
        frames.append(build_prediction_frame(args.dataset, "boosting_tabular", split.fold, origin_date, test_df, preds))

    write_csv(pd.concat(frames, ignore_index=True), predictions_path("boosting_predictions"))
    logger.info("Boosting model completed for %s.", args.dataset)


if __name__ == "__main__":
    main()
