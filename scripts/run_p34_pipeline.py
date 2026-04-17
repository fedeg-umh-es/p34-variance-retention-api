"""Run the paper-first P34 pipeline end to end."""

import argparse
import subprocess
import sys
from pathlib import Path


SCRIPTS = [
    "01_validate_raw_data.py",
    "02_build_processed_datasets.py",
    "03_run_baselines.py",
    "04_run_linear_models.py",
    "05_run_boosting_model.py",
    "06_build_skill_tables.py",
    "07_build_variance_retention_table.py",
    "08_build_run_summary.py",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--min-train-size", type=int, default=180)
    parser.add_argument("--horizon", type=int, default=7)
    parser.add_argument("--step", type=int, default=7)
    args = parser.parse_args()

    scripts_dir = Path(__file__).resolve().parent

    for script_name in SCRIPTS:
        command = [sys.executable, str(scripts_dir / script_name)]
        if script_name.startswith(("01_", "02_", "03_", "04_", "05_")):
            command.extend(
                [
                    "--dataset",
                    args.dataset,
                ]
            )
        if script_name.startswith(("03_", "04_", "05_")):
            command.extend(
                [
                    "--min-train-size",
                    str(args.min_train_size),
                    "--horizon",
                    str(args.horizon),
                    "--step",
                    str(args.step),
                ]
            )
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
