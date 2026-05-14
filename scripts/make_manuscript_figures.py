"""Generate manuscript figures for the PM10 variance-retention paper.

Produces (always, from metrics CSV if present):
  figures/figure1_skill_variance.png  – variance retention by horizon
  figures/figure2_skillvp_events.png  – Skill_VP diagnostic profiles
  figures/fig_rolling_origin_design.pdf/png  – evaluation-design schematic

Metrics CSV columns used:
  model, horizon, skill, alpha (VR ratio), skill_vp,
  collapse_flag, inflation_flag, near_ideal_flag

Episode-trace figure (optional, needs raw prediction files):
  figures/fig_episode_trace_<label>.pdf/png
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
# Constants
# ---------------------------------------------------------------------------

CANDIDATE_DIRS = ["data", "results", "outputs", "artifacts", "evaluation"]
CANDIDATE_EXTS = {".csv", ".parquet", ".pq", ".feather"}
CANDIDATE_KEYWORDS = {"forecast", "prediction", "rolling", "eval", "horizon"}

TIME_COLS = ["forecast_timestamp", "timestamp", "datetime", "date", "time"]
OBS_COLS = ["observed", "y_true", "obs", "target"]
BOOST_NAMES = ["lightgbm", "lgbm", "lgb", "xgboost_direct", "xgboost", "xgb",
               "boosting_tabular", "boosting"]
SARIMA_NAMES = ["sarima", "sarimax", "arima", "linear_ar"]
PERSIST_NAMES = ["persistence", "naive"]

# Friendly display names for model keys
MODEL_DISPLAY = {
    "lightgbm": "LightGBM",
    "lgbm": "LightGBM",
    "lgb": "LightGBM",
    "xgboost_direct": "XGBoost",
    "xgboost": "XGBoost",
    "xgb": "XGBoost",
    "boosting_tabular": "LightGBM",
    "boosting": "LightGBM",
    "sarima": "SARIMA",
    "sarimax": "SARIMA",
    "arima": "SARIMA",
    "linear_ar": "Linear AR",
    "persistence": "Persistence",
    "seasonal_persistence": "Seasonal persistence",
    "naive": "Persistence",
}

MODEL_COLORS = {
    "LightGBM":            "#4C72B0",
    "XGBoost":             "#4C72B0",
    "Linear AR":           "#4C72B0",
    "SARIMA":              "#DD8452",
    "Persistence":         "#55A868",
    "Seasonal persistence": "#8172B2",
}
MODEL_LS = {
    "LightGBM":            "--",
    "XGBoost":             "--",
    "Linear AR":           "--",
    "SARIMA":              "-.",
    "Persistence":         ":",
    "Seasonal persistence": (0, (3, 1, 1, 1)),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_col(df: "pd.DataFrame", candidates: list[str]) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
        for col_lower, col in lower.items():
            if cand in col_lower:
                return col
    return None


def _save(fig: "plt.Figure", name: str, exts: tuple[str, ...] = ("png",)) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in exts:
        out = FIGURES_DIR / f"{name}.{ext}"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"  saved: {out.relative_to(ROOT)}")
    plt.close(fig)


def _find_metrics_csv() -> "pd.DataFrame | None":
    """Find and load the first variance-retention metrics CSV."""
    if pd is None:
        return None
    # Preferred location
    preferred = [
        ROOT / "outputs" / "archive" / "variance_retention_summary_pre_coverage_filter.csv",
        ROOT / "outputs" / "tables" / "variance_retention_summary.csv",
    ]
    for p in preferred:
        if p.exists():
            df = pd.read_csv(p)
            if {"model", "horizon", "alpha"}.issubset(df.columns):
                print(f"  metrics CSV: {p.relative_to(ROOT)}")
                return df

    # Fallback: search
    for dirname in CANDIDATE_DIRS:
        d = ROOT / dirname
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*.csv")):
            try:
                df = pd.read_csv(p, nrows=2)
                if {"model", "horizon", "alpha"}.issubset(df.columns):
                    df = pd.read_csv(p)
                    print(f"  metrics CSV (found): {p.relative_to(ROOT)}")
                    return df
            except Exception:  # noqa: BLE001
                continue
    return None


# ---------------------------------------------------------------------------
# Figure 1 – Variance retention by horizon  (figure1_skill_variance.png)
# ---------------------------------------------------------------------------

def _fig_skill_variance(df: "pd.DataFrame") -> None:
    """Variance retention (alpha) across forecast horizons, one line per model."""
    models_raw = sorted(df["model"].unique())
    horizons = sorted(df["horizon"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)

    # Left panel: VR (alpha × 100)
    ax = axes[0]
    for m in models_raw:
        sub = df[df["model"] == m].sort_values("horizon")
        label = MODEL_DISPLAY.get(m, m)
        color = MODEL_COLORS.get(label, "#888888")
        ls = MODEL_LS.get(label, "-")
        ax.plot(sub["horizon"], sub["alpha"] * 100, marker="o", ms=5,
                color=color, ls=ls, label=label, lw=1.6)

    ax.axhline(100, color="#AAAAAA", lw=0.8, ls="--")
    ax.set_xlabel("Forecast horizon")
    ax.set_ylabel("Variance retention (%)")
    ax.set_title("Variance Retention by Horizon", fontsize=11)
    ax.set_xticks(horizons)
    ax.legend(frameon=False, fontsize=9)

    # Right panel: RMSE skill
    ax2 = axes[1]
    if "skill" in df.columns:
        for m in models_raw:
            sub = df[df["model"] == m].sort_values("horizon")
            label = MODEL_DISPLAY.get(m, m)
            color = MODEL_COLORS.get(label, "#888888")
            ls = MODEL_LS.get(label, "-")
            ax2.plot(sub["horizon"], sub["skill"], marker="o", ms=5,
                     color=color, ls=ls, label=label, lw=1.6)
        ax2.axhline(0, color="#AAAAAA", lw=0.8, ls="--")
        ax2.set_xlabel("Forecast horizon")
        ax2.set_ylabel("Persistence-relative RMSE skill")
        ax2.set_title("RMSE Skill by Horizon", fontsize=11)
        ax2.set_xticks(horizons)
        ax2.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    _save(fig, "figure1_skill_variance", exts=("png", "pdf"))


# ---------------------------------------------------------------------------
# Figure 2 – Skill_VP diagnostic profiles  (figure2_skillvp_events.png)
# ---------------------------------------------------------------------------

def _fig_skillvp_events(df: "pd.DataFrame") -> None:
    """Skill_VP and flag diagnostics per model and horizon."""
    models_raw = [m for m in df["model"].unique()
                  if m not in ("persistence",)]
    horizons = sorted(df["horizon"].unique())

    has_flags = all(c in df.columns for c in
                    ("collapse_flag", "inflation_flag", "near_ideal_flag"))

    n_panels = 2 if has_flags else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 4.5))
    if n_panels == 1:
        axes = [axes]

    # Left: Skill_VP
    ax = axes[0]
    if "skill_vp" in df.columns:
        for m in models_raw:
            sub = df[df["model"] == m].sort_values("horizon")
            label = MODEL_DISPLAY.get(m, m)
            color = MODEL_COLORS.get(label, "#888888")
            ls = MODEL_LS.get(label, "-")
            ax.plot(sub["horizon"], sub["skill_vp"], marker="s", ms=5,
                    color=color, ls=ls, label=f"{label} Skill$_{{VP}}$", lw=1.6)
            if "skill" in df.columns:
                ax.plot(sub["horizon"], sub["skill"], marker="o", ms=4,
                        color=color, ls=":", alpha=0.5,
                        label=f"{label} Skill (RMSE)", lw=1.2)
    ax.axhline(0, color="#AAAAAA", lw=0.8, ls="--")
    ax.set_xlabel("Forecast horizon")
    ax.set_ylabel("Score")
    ax.set_title("Skill$_{VP}$ vs RMSE Skill", fontsize=11)
    ax.set_xticks(horizons)
    ax.legend(frameon=False, fontsize=8)

    # Right: diagnostic flags
    if has_flags and n_panels > 1:
        ax2 = axes[1]
        flag_cols = {"collapse_flag": "#DD8452",
                     "inflation_flag": "#4C72B0",
                     "near_ideal_flag": "#55A868"}
        flag_labels = {"collapse_flag": "Variance collapse",
                       "inflation_flag": "Variance inflation",
                       "near_ideal_flag": "Near-ideal"}
        x = list(range(len(horizons)))
        width = 0.25
        for i, (fc, color) in enumerate(flag_cols.items()):
            counts = [df[(df["horizon"] == h)][fc].sum() for h in horizons]
            offset = (i - 1) * width
            ax2.bar([xi + offset for xi in x], counts, width=width,
                    color=color, alpha=0.8, label=flag_labels[fc])
        ax2.set_xticks(x)
        ax2.set_xticklabels(horizons)
        ax2.set_xlabel("Forecast horizon")
        ax2.set_ylabel("Number of series")
        ax2.set_title("Diagnostic Flags by Horizon", fontsize=11)
        ax2.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    _save(fig, "figure2_skillvp_events", exts=("png", "pdf"))


# ---------------------------------------------------------------------------
# Figure 3 – Rolling-origin design schematic  (fig_rolling_origin_design)
# ---------------------------------------------------------------------------

def _fig_rolling_origin_design() -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, 5.5)
    ax.axis("off")

    n_folds, min_train, horizon, step = 5, 20, 7, 7
    palette = {"train": "#4C72B0", "test": "#DD8452", "future": "#EEEEEE"}

    for fold in range(n_folds):
        train_end = min_train + fold * step
        test_start = train_end + 1
        test_end = test_start + horizon - 1
        total = 100
        y, height = n_folds - fold - 1, 0.6
        ax.barh(y, train_end, left=0, height=height,
                color=palette["train"], alpha=0.85, edgecolor="none")
        ax.barh(y, horizon, left=test_start, height=height,
                color=palette["test"], alpha=0.85, edgecolor="none")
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
    _save(fig, "fig_rolling_origin_design", exts=("pdf", "png"))


# ---------------------------------------------------------------------------
# Figure 4 – Episode trace  (optional, needs raw prediction files)
# ---------------------------------------------------------------------------

def _find_prediction_candidates() -> list[Path]:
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


def _pivot_long_to_wide(df: "pd.DataFrame") -> "pd.DataFrame | None":
    cols = {c.lower(): c for c in df.columns}
    if "model" not in cols or "y_pred" not in cols:
        return None
    model_col = cols["model"]
    ypred_col = cols["y_pred"]
    time_col = next((cols[t] for t in TIME_COLS if t in cols), None)
    if time_col is None:
        return None
    obs_col = next((cols[o] for o in OBS_COLS if o in cols), None)
    group_cols = [time_col] + ([obs_col] if obs_col else [])
    wide = df.pivot_table(index=group_cols, columns=model_col,
                          values=ypred_col, aggfunc="mean")
    wide = wide.reset_index()
    wide.columns.name = None
    return wide


def _fig_episode_trace(df: "pd.DataFrame", label: str) -> None:
    # skip metrics-only files (no time column, just model/horizon/skill)
    if "alpha" in df.columns and _find_col(df, TIME_COLS) is None:
        print(f"  [skip episode trace for {label}]: metrics-only file")
        return

    pivoted = _pivot_long_to_wide(df)
    if pivoted is not None:
        print(f"  detected long format → pivoted ({list(pivoted.columns)})")
        df = pivoted

    time_col = _find_col(df, TIME_COLS)
    obs_col = _find_col(df, OBS_COLS)
    boost_col = _find_col(df, BOOST_NAMES)
    sar_col = _find_col(df, SARIMA_NAMES)
    per_col = _find_col(df, PERSIST_NAMES)

    missing = [name for col, name in [
        (time_col, "time"), (obs_col, "observed"),
        (boost_col, "boosting model"), (sar_col, "sarima"), (per_col, "persistence"),
    ] if col is None]
    if missing:
        print(f"  [skip episode trace for {label}]: missing {', '.join(missing)}")
        return

    hor_col = _find_col(df, ["horizon"])
    plot_df = df.copy()
    if hor_col is not None and 1 in plot_df[hor_col].values:
        plot_df = plot_df[plot_df[hor_col] == 1].copy()

    plot_df[time_col] = pd.to_datetime(plot_df[time_col], errors="coerce")
    plot_df = plot_df.dropna(subset=[time_col]).sort_values(time_col)

    boost_label = MODEL_DISPLAY.get(boost_col.lower(), "Model")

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
    _save(fig, f"fig_episode_trace_{label.replace('/', '_').replace(' ', '_')}",
          exts=("pdf", "png"))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=== make_manuscript_figures.py ===")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Figure 3 – design schematic (no data needed)
    print("\n[1/3] Rolling-origin design schematic …")
    _fig_rolling_origin_design()

    # Figures 1 & 2 – from metrics CSV
    print("\n[2/3] Manuscript figures (figure1 + figure2) from metrics CSV …")
    metrics_df = _find_metrics_csv()
    if metrics_df is not None:
        _fig_skill_variance(metrics_df)
        _fig_skillvp_events(metrics_df)
    else:
        print("  No metrics CSV found — skipping figure1 and figure2.")
        print("  Run the pipeline first: scripts/06_build_skill_tables.py, "
              "then scripts/07_build_variance_retention_table.py")

    # Figure 4 – episode trace (optional)
    print("\n[3/3] Episode trace (optional, from raw prediction files) …")
    candidates = _find_prediction_candidates()
    if not candidates:
        print("  No prediction candidates found – skipping episode trace.")
    else:
        for path in candidates:
            print(f"  reading {path.relative_to(ROOT)} …")
            df = _read_file(path)
            if df is None or df.empty:
                continue
            _fig_episode_trace(df, path.stem)

    print("\nDone.")


if __name__ == "__main__":
    main()
