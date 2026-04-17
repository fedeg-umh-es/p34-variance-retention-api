"""Build processed datasets with the minimal `date`, `y` contract."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from common import dataset_processed_path, dataset_raw_path
from data.io import read_daily_dataset, write_csv
from data.processing import build_processed_dataset
from utils.logging import get_logger
from utils.paths import OUTPUTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()

    logger = get_logger("build_processed", OUTPUTS_DIR / "logs" / "02_build_processed_datasets.log")
    raw_df = read_daily_dataset(dataset_raw_path(args.dataset))
    processed_df = build_processed_dataset(raw_df)
    write_csv(processed_df, dataset_processed_path(args.dataset))
    logger.info("Processed dataset written for %s.", args.dataset)


if __name__ == "__main__":
    main()
