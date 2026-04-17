"""Validate a raw PM10 CSV file against the minimal contract."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from common import dataset_raw_path
from data.io import read_daily_dataset
from data.validation import validate_processed_contract
from utils.logging import get_logger
from utils.paths import OUTPUTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()

    logger = get_logger("validate_raw_data", OUTPUTS_DIR / "logs" / "01_validate_raw_data.log")
    df = read_daily_dataset(dataset_raw_path(args.dataset))
    validate_processed_contract(df)
    logger.info("Raw dataset %s passed validation with %s rows.", args.dataset, len(df))


if __name__ == "__main__":
    main()
