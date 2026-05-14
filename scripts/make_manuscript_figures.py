"""Generate manuscript figures for the PM10 variance-retention paper.

Produces:
  figures/fig_rolling_origin_design.pdf
  figures/fig_rolling_origin_design.png
  figures/fig_episode_trace_<label>.pdf  (one per candidate file, if data available)
  figures/fig_episode_trace_<label>.png

Wide-format prediction files need columns:
  (at least one of): timestamp, datetime, date, time, forecast_timestamp
  (at least one of): observed, y_true, obs, target
  boosting model  : lightgbm | lgbm | lgb | xgboost | xgb | xgboost_direct
  sarima model    : sarima | sarimax | arima
  persistence     : persistence | naive
  horizon         : horizon

Long-format prediction files (model + y_pred columns) are auto-pivoted.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT / "figures"

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.patches import FancyArrowPatch
except ImportError:
    print("ERROR: matplotlib is not installed.", file=sys.stderr)
    print("Install it with:", file=sys.stderr)
    print("  python3 -m venv .venv", file=sys.stderr)
    print("  source .venv/bin/activate", file=sys.stderr)
    print("  pip install -U pip", file=sys.stderr)
    print("  pip install matplotlib pandas pyarrow", file=sys.stderr)
    sys.exit(1)

try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

CANDIDATE_DIRS = ["data", "results", "outputs", "artifacts", "evaluation"]
CANDIDATE_EXTS = {".csv", ".parquet", ".pq", ".feather"}
CANDIDATE_KEYWORDS = {"forecast", "prediction", "rolling", "eval", "horizon"}

TIME_COLS = ["forecast_timestamp", "timestamp", "datetime", "date", "time"]
OBS_COLS = ["observed", "y_true", "obs", "target"]

# Boosting model: prefer lightgbm names, fall back to xgboost variants
BOOST_NAMES = ["lightgbm", "lgbm", "lgb", "xgboost_direct", "xgboost", "xgb"]
SARIMA_NAMES = ["sarima", "sarimax", "arima"]
PERSIST_NAMES = ["persistence", "naive"]


def _find_candidates() -> list[Path]:
    candidates: list[Path] = []
    for dirname in CANDIDATE_DIRS:
        d = ROOT / dirname
        if not d.is_dir():
            continue
        for ext in CANDIDATE_EXTS:
            for p in d.rglob(f"*{ext}"):
                stem = p.stem.lower()
                if any(kw in stem for kw in CANDIDATE_KEYWORDS):
                    candidates.append(p)
    return candidates


def _read_file(path: Path) -> "pd.DataFrame | None":
    if pd is None:
        return None
    try:
        if path.suffix == ".csv":
            return pd.read_csv(path)
        if path.suffix in {".parquet", ".pq"}:
            return pd.read_parquet(path)
        if path.suffix == ".feather":
            return pd.read_feather(path)
    except Exception as exc:  # noqa: BLE001
        print(f"  [warn] could not read {path}: {exc}", file=sys.stderr)
    return None


def _find_col(df: "pd.DataFrame", candidates: list[str]) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
        for col_lower, col in lower.items():
            if cand in col_lower:
                return col
    return None


# ---------------------------------------------------------------------------
# Figure 1 – Rolling-origin cross-validation design
# ---------------------------------------------------------------------------

def _fig_rolling_origin_design() -> None:
    """Schematic of the rolling-origin evaluation design."""
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, 5.5)
    ax.axis("off")

    n_folds = 5
    min_train = 20
    horizon = 7
    step = 7

    palette = {
        "train": "#4C72B0",
        "test": "#DD8452",
        "future": "#EEEEEE",
    }

    for fold in range(n_folds):
        train_end = min_train + fold * step
        test_start = train_end + 1
        test_end = test_start + horizon - 1
        total = 100

        y = n_folds - fold - 1
        height = 0.6

        # training bar
        ax.barh(y, train_end, left=0, height=height,
                color=palette["train"], alpha=0.85, edgecolor="none")
        # test bar
        ax.barh(y, horizon, left=test_start, height=height,
                color=palette["test"], alpha=0.85, edgecolor="none")
        # future / unused
        if test_end < total:
            ax.barh(y, total - test_end - 1, left=test_end + 1, height=height,
                    color=palette["future"], edgecolor="none")

        ax.text(-1, y, f"Fold {fold + 1}", ha="right", va="center",
                fontsize=9, color="#333333")

    legend_handles = [
        mpatches.Patch(color=palette["train"], alpha=0.85, label="Training"),
        mpatches.Patch(color=palette["test"], alpha=0.85, label="Test (horizon)"),
        mpatches.Patch(color=palette["future"], label="Unused"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=False, fontsize=9)
    ax.set_title("Rolling-Origin Cross-Validation Design", fontsize=13, pad=12)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = FIGURES_DIR / f"fig_rolling_origin_design.{ext}"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"  saved: {out.relative_to(ROOT)}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Long-format pivot
# ---------------------------------------------------------------------------

def _pivot_long_to_wide(df: "pd.DataFrame") -> "pd.DataFrame | None":
    """Pivot long-format (model, y_pred) to wide if possible. Returns None if not applicable."""
    cols = {c.lower(): c for c in df.columns}
    if "model" not in cols or "y_pred" not in cols:
        return None

    model_col = cols["model"]
    ypred_col = cols["y_pred"]

    # time column
    time_col = None
    for t in TIME_COLS:
        if t in cols:
            time_col = cols[t]
            break
    if time_col is None:
        return None

    # observed column (may be y_true in long format)
    obs_col = None
    for o in OBS_COLS:
        if o in cols:
            obs_col = cols[o]
            break

    group_cols = [time_col]
    if obs_col:
        group_cols.append(obs_col)

    wide = df.pivot_table(index=group_cols, columns=model_col, values=ypred_col, aggfunc="mean")
    wide = wide.reset_index()
    wide.columns.name = None
    return wide


# ---------------------------------------------------------------------------
# Figure 2 – Episode trace (requires prediction data)
# ---------------------------------------------------------------------------

def _fig_episode_trace(df: "pd.DataFrame", label: str) -> None:
    """Line plot of observed vs model predictions for one episode/station."""
    # Auto-pivot long-format files
    pivoted = _pivot_long_to_wide(df)
    if pivoted is not None:
        print(f"  detected long format → pivoted to wide ({list(pivoted.columns)})")
        df = pivoted

    time_col = _find_col(df, TIME_COLS)
    obs_col = _find_col(df, OBS_COLS)
    boost_col = _find_col(df, BOOST_NAMES)
    sar_col = _find_col(df, SARIMA_NAMES)
    per_col = _find_col(df, PERSIST_NAMES)

    missing = []
    if time_col is None:
        missing.append("time column")
    if obs_col is None:
        missing.append("observed column")
    if boost_col is None:
        missing.append("boosting model column (lightgbm/xgboost)")
    if sar_col is None:
        missing.append("sarima column")
    if per_col is None:
        missing.append("persistence column")

    if missing:
        print(f"  [skip episode trace for {label}]: missing {', '.join(missing)}")
        return

    # Use a horizon-1 slice if horizon column exists (cleaner trace)
    hor_col = _find_col(df, ["horizon"])
    plot_df = df.copy()
    if hor_col is not None and 1 in plot_df[hor_col].values:
        plot_df = plot_df[plot_df[hor_col] == 1].copy()
        print(f"  using horizon=1 slice ({len(plot_df)} rows)")

    plot_df[time_col] = pd.to_datetime(plot_df[time_col], errors="coerce")
    plot_df = plot_df.dropna(subset=[time_col]).sort_values(time_col)

    boost_label = "XGBoost" if "xgboost" in boost_col.lower() else "LightGBM"

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(plot_df[time_col], plot_df[obs_col],
            color="#333333", lw=1.5, label="Observed", zorder=5)
    ax.plot(plot_df[time_col], plot_df[boost_col],
            color="#4C72B0", lw=1.2, ls="--", label=boost_label, alpha=0.9)
    ax.plot(plot_df[time_col], plot_df[sar_col],
            color="#DD8452", lw=1.2, ls="-.", label="SARIMA", alpha=0.9)
    ax.plot(plot_df[time_col], plot_df[per_col],
            color="#55A868", lw=1.0, ls=":", label="Persistence", alpha=0.9)

    ax.set_xlabel("Date")
    ax.set_ylabel("PM10 (µg/m³)")
    ax.set_title(f"Episode Trace – {label}", fontsize=12)
    ax.legend(frameon=False, fontsize=9)
    fig.autofmt_xdate()

    safe_label = label.replace("/", "_").replace(" ", "_")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = FIGURES_DIR / f"fig_episode_trace_{safe_label}.{ext}"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"  saved: {out.relative_to(ROOT)}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=== make_manuscript_figures.py ===")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Figure 1 – always generated (no data needed)
    print("\n[1/2] Rolling-origin design schematic …")
    _fig_rolling_origin_design()

    # Figure 2 – episode trace (data-dependent)
    print("\n[2/2] Episode trace …")
    candidates = _find_candidates()
    if not candidates:
        print("  No prediction candidates found – skipping episode trace.")
        return

    for path in candidates:
        print(f"  reading {path.relative_to(ROOT)} …")
        df = _read_file(path)
        if df is None or df.empty:
            continue
        _fig_episode_trace(df, path.stem)

    print("\nDone.")


if __name__ == "__main__":
    main()
