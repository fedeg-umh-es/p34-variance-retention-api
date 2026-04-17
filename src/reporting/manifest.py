"""Run manifest generation for P34 experiment pipelines.

Produces a human-readable run_summary.txt that captures configuration,
counts, artifact paths, and any warnings — separate from the tabular
run_summary.csv which is for downstream analysis.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


def _git_commit() -> str:
    """Return short HEAD commit hash, or 'unknown' if git is unavailable."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return "unknown"


def format_run_manifest(
    results: list[dict],
    cli_args: dict,
    started_at: str,
    elapsed_total_seconds: float,
) -> str:
    """Format a human-readable run manifest from panel results.

    Parameters
    ----------
    results:               List of dicts returned by run_panel_experiment().
    cli_args:              Dict of CLI arguments used (for reproducibility).
    started_at:            ISO timestamp when the full run started.
    elapsed_total_seconds: Total wall-clock seconds for all panels.
    """
    lines: list[str] = []

    def _line(s: str = "") -> None:
        lines.append(s)

    _line("=" * 70)
    _line("P34 — Run Manifest")
    _line("=" * 70)
    _line(f"started_at       : {started_at}")
    _line(f"elapsed_total_s  : {elapsed_total_seconds:.1f}")
    _line(f"git_commit       : {_git_commit()}")
    _line()

    _line("── CLI parameters ──")
    for k, v in cli_args.items():
        _line(f"  {k:<22}: {v}")
    _line()

    total_processed = sum(r.get("series_processed", 0) for r in results)
    total_skipped = sum(r.get("series_skipped_no_folds", 0) for r in results)
    total_errors = sum(r.get("series_errors", 0) for r in results)

    _line("── Summary ──")
    _line(f"  panels run       : {len(results)}")
    _line(f"  series processed : {total_processed}")
    _line(f"  series skipped   : {total_skipped}  (no valid folds)")
    _line(f"  series errors    : {total_errors}")
    _line()

    for r in results:
        if not r.get("series_processed"):
            _line(f"── Panel: {r.get('panel_name', '?')} — NO OUTPUT ──")
            _line()
            continue

        _line(f"── Panel: {r['panel_name']} ──")
        _line(f"  elapsed_s          : {r.get('elapsed_seconds', '?')}")
        _line(f"  series_processed   : {r['series_processed']}")
        _line(f"  series_skipped     : {r.get('series_skipped_no_folds', 0)}")
        _line(f"  series_errors      : {r.get('series_errors', 0)}")
        _line(f"  models             : {r.get('models', [])}")
        _line(f"  horizon            : {r.get('horizon')}")
        _line(f"  min_train_size     : {r.get('min_train_size')}")
        _line(f"  step               : {r.get('step')}")
        _line(f"  min_observed       : {r.get('min_observed')}")
        _line(f"  coverage_rule      : {r.get('coverage_rule')}")
        _line(f"  n_series_total     : {r.get('n_series_total')}")
        _line(f"  n_series_eligible  : {r.get('n_series_eligible')}")
        _line(f"  n_series_excluded  : {r.get('n_series_excluded')}")

        fold_counts = r.get("fold_counts", {})
        if fold_counts:
            folds = list(fold_counts.values())
            _line(f"  folds per series   : min={min(folds)}, max={max(folds)}, mean={sum(folds)/len(folds):.1f}")

        _line()
        _line("  artifacts:")
        for key in (
            "predictions_by_series_dir",
            "all_predictions_path",
            "metrics_csv",
            "skill_csv",
            "variance_retention_csv",
            "run_summary_csv",
            "coverage_table_path",
        ):
            if key in r:
                _line(f"    {key:<34}: {r[key]}")
        _line()

    _line("=" * 70)
    return "\n".join(lines)


def write_run_manifest(
    results: list[dict],
    cli_args: dict,
    started_at: str,
    elapsed_total_seconds: float,
    path: Path,
) -> None:
    """Write the run manifest text file to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = format_run_manifest(results, cli_args, started_at, elapsed_total_seconds)
    path.write_text(text, encoding="utf-8")
