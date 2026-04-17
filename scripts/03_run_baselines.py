"""Run persistence and seasonal persistence baselines under rolling-origin."""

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
from models.persistence import predict_persistence
from models.seasonal_persistence import predict_seasonal_persistence
from splits.rolling_origin import generate_rolling_origin_splits
from utils.logging import get_logger
from utils.paths import OUTPUTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--min-train-size", type=int, default=180)
    parser.add_argument("--horizon", type=int, default=7)
    parser.add_argument("--step", type=int, default=7)
    parser.add_argument("--seasonal-lag", type=int, default=7)
    args = parser.parse_args()

    logger = get_logger("run_baselines", OUTPUTS_DIR / "logs" / "03_run_baselines.log")
    df = read_daily_dataset(dataset_processed_path(args.dataset))
    splits = generate_rolling_origin_splits(df, args.min_train_size, args.horizon, args.step)

    frames: list[pd.DataFrame] = []
    for split in splits:
        train_df = df.iloc[split.train_start_idx : split.train_end_idx + 1]
        test_df = df.iloc[split.test_start_idx : split.test_end_idx + 1]
        origin_date = df.iloc[split.origin_idx]["date"]

        frames.append(
            build_prediction_frame(
                args.dataset,
                "persistence",
                split.fold,
                origin_date,
                test_df,
                predict_persistence(train_df, len(test_df)),
            )
        )
        frames.append(
            build_prediction_frame(
                args.dataset,
                "seasonal_persistence",
                split.fold,
                origin_date,
                test_df,
                predict_seasonal_persistence(train_df, len(test_df), seasonal_lag=args.seasonal_lag),
            )
        )

    write_csv(pd.concat(frames, ignore_index=True), predictions_path("baselines_predictions"))
    logger.info("Baselines completed for %s with %s folds.", args.dataset, len(splits))


if __name__ == "__main__":
    main()
