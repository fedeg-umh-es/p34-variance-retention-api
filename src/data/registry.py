"""Canonical dataset registry linking P34 to H* parquet data sources.

Panel paths are absolute references to the Hstar_PM10_PM25_Madrid_Valencia repo.
Do not copy data into P34 — load directly from the canonical source.

Design decisions (Mac mini M2, 8 GB RAM):
- Panels are small (~32–40k rows each); safe to load fully.
- load_panel() is the primitive; callers iterate by dataset group to avoid
  re-reading parquet N times per series.
- iter_panel_series() is the recommended pattern for batch pipelines.
- All series-level data is returned as ["date", "y"] with NaN-y rows dropped.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from data.schema import PROCESSED_COLUMNS
from utils.checks import require_columns, require_non_empty

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

HSTAR_DATA_DIR = Path(
    "/Users/federicogarciacrespi/Public/Hstar_PM10_PM25_Madrid_Valencia/data/modeling"
)

PANEL_REGISTRY: dict[str, Path] = {
    "pm10_regular": HSTAR_DATA_DIR / "pm10_daily_regular.parquet",
    "pm25_regular": HSTAR_DATA_DIR / "pm25_daily_regular.parquet",
    "pm10_observed": HSTAR_DATA_DIR / "pm10_daily.parquet",
    "pm25_observed": HSTAR_DATA_DIR / "pm25_daily.parquet",
}

STATION_CATALOG_PATH = HSTAR_DATA_DIR / "station_catalog.csv"

# Default panels for batch experiments.
DEFAULT_PANELS: list[str] = ["pm10_regular", "pm25_regular"]

# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------


def load_station_catalog() -> pd.DataFrame:
    """Load the station catalog with per-series coverage metadata."""
    if not STATION_CATALOG_PATH.exists():
        raise FileNotFoundError(f"Station catalog not found: {STATION_CATALOG_PATH}")
    catalog = pd.read_csv(STATION_CATALOG_PATH)
    if "series_id" not in catalog.columns and "dataset" in catalog.columns:
        catalog["series_id"] = catalog["dataset"]
    return catalog


def filter_catalog_by_coverage(
    catalog_df: pd.DataFrame,
    panel_df: pd.DataFrame,
    *,
    series_id_col: str = "series_id",
    time_col: str = "date",
    min_observed: int = 365,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter a panel catalog using a simple minimum observed-count rule.

    Returns
    -------
    eligible_catalog_df
        Catalog subset with series meeting `n_observed >= min_observed`.
    coverage_df
        Per-series coverage audit table with eligibility and exclusion reason.
    """
    if series_id_col not in catalog_df.columns:
        raise ValueError(f"Catalog missing series id column: {series_id_col}")
    if series_id_col not in panel_df.columns:
        raise ValueError(f"Panel missing series id column: {series_id_col}")
    if time_col not in panel_df.columns:
        raise ValueError(f"Panel missing time column: {time_col}")
    if min_observed <= 0:
        raise ValueError("min_observed must be positive.")

    panel = panel_df.copy()
    panel[time_col] = pd.to_datetime(panel[time_col])

    coverage = (
        panel.groupby(series_id_col, as_index=False)
        .agg(
            first_timestamp=(time_col, "min"),
            last_timestamp=(time_col, "max"),
            n_observed=("y", lambda s: int(pd.Series(s).notna().sum())),
        )
        .sort_values(series_id_col)
        .reset_index(drop=True)
    )
    coverage["span_days"] = (
        coverage["last_timestamp"] - coverage["first_timestamp"]
    ).dt.days + 1
    coverage["min_observed"] = int(min_observed)
    coverage["eligible_flag"] = coverage["n_observed"] >= int(min_observed)
    coverage["excluded_reason"] = coverage["eligible_flag"].map(
        lambda ok: "eligible" if ok else "insufficient_observed"
    )

    catalog = catalog_df.drop(
        columns=[
            column
            for column in [
                "n_observed",
                "min_observed",
                "eligible_flag",
                "excluded_reason",
                "first_timestamp",
                "last_timestamp",
                "span_days",
            ]
            if column in catalog_df.columns
        ],
        errors="ignore",
    )
    coverage_df = catalog.merge(coverage, on=series_id_col, how="left")
    coverage_df["n_observed"] = coverage_df["n_observed"].fillna(0).astype(int)
    coverage_df["min_observed"] = coverage_df["min_observed"].fillna(int(min_observed)).astype(int)
    coverage_df["eligible_flag"] = coverage_df["eligible_flag"].fillna(False).astype(bool)
    coverage_df["excluded_reason"] = coverage_df["excluded_reason"].fillna("missing_from_panel")
    coverage_df["span_days"] = coverage_df["span_days"].fillna(0).astype(int)

    eligible_catalog_df = coverage_df.loc[coverage_df["eligible_flag"]].copy()
    return eligible_catalog_df, coverage_df


# ---------------------------------------------------------------------------
# Panel loading
# ---------------------------------------------------------------------------


def load_panel(panel_name: str) -> pd.DataFrame:
    """Load a full panel parquet, normalize timestamp → date.

    Keeps all original columns. Caller is responsible for selecting
    relevant columns (e.g. ["date", "y"]) to avoid unnecessary memory use.
    """
    if panel_name not in PANEL_REGISTRY:
        raise ValueError(
            f"Unknown panel '{panel_name}'. Available: {sorted(PANEL_REGISTRY)}"
        )
    path = PANEL_REGISTRY[panel_name]
    if not path.exists():
        raise FileNotFoundError(f"Panel parquet not found: {path}")
    df = pd.read_parquet(path)
    if "timestamp" in df.columns and "date" not in df.columns:
        df = df.rename(columns={"timestamp": "date"})
    df["date"] = pd.to_datetime(df["date"])
    return df


def list_series(panel_name: str) -> list[str]:
    """Return sorted series identifiers available in a panel."""
    df = load_panel(panel_name)
    return sorted(df["dataset"].unique().tolist())


# ---------------------------------------------------------------------------
# Series-level loaders
# ---------------------------------------------------------------------------


def load_modeling_dataset(dataset_name: str, panel: str | None = None) -> pd.DataFrame:
    """Load and validate a single station-pollutant series.

    Auto-detects the panel from the dataset name prefix when panel is None
    (pm10* → pm10_regular, pm25* → pm25_regular).

    Returns a DataFrame with columns [date, y], sorted ascending, NaN-y
    rows dropped. Fails fast if the series is not found or validation fails.

    For batch usage over a full panel, prefer iter_panel_series() to avoid
    re-reading the parquet file on every call.
    """
    resolved_panel = _resolve_panel(dataset_name, panel)
    full = load_panel(resolved_panel)
    mask = full["dataset"] == dataset_name
    if not mask.any():
        available = sorted(full["dataset"].unique().tolist())
        raise ValueError(
            f"Series '{dataset_name}' not found in panel '{resolved_panel}'. "
            f"Available (first 10): {available[:10]}"
        )
    series = _extract_series(full.loc[mask])
    _validate_series(series, dataset_name)
    return series


def iter_panel_series(
    panel_name: str,
    series_ids: list[str] | None = None,
) -> Iterator[tuple[str, pd.DataFrame]]:
    """Yield (series_id, series_df) for each series in a panel.

    Loads the panel parquet once and iterates in-memory by group.
    This is the memory-efficient pattern for batch pipelines: load once,
    process one series at a time, discard each group before moving on.

    series_ids: optional filter; if None, all series in the panel are yielded.
    """
    panel_df = load_panel(panel_name)
    requested = set(series_ids) if series_ids else None

    for series_id, group in panel_df.groupby("dataset", sort=True):
        if requested is not None and series_id not in requested:
            continue
        series = _extract_series(group)
        try:
            _validate_series(series, series_id)
        except ValueError:
            # Skip series that fail validation (e.g. too short after NaN drop).
            continue
        yield series_id, series


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _resolve_panel(dataset_name: str, panel: str | None) -> str:
    if panel is not None:
        return panel
    if dataset_name.startswith("pm10"):
        return "pm10_regular"
    if dataset_name.startswith("pm25"):
        return "pm25_regular"
    raise ValueError(
        f"Cannot auto-detect panel for '{dataset_name}'. "
        "Name must start with 'pm10' or 'pm25', or pass panel= explicitly."
    )


def _extract_series(group: pd.DataFrame) -> pd.DataFrame:
    """Extract [date, y], drop NaN-y, sort ascending."""
    series = group[["date", "y"]].copy()
    series = series.dropna(subset=["y"])
    return series.sort_values("date").reset_index(drop=True)


def _validate_series(df: pd.DataFrame, name: str) -> None:
    require_non_empty(df, f"Series '{name}'")
    require_columns(df, PROCESSED_COLUMNS)
    if df["date"].duplicated().any():
        raise ValueError(f"Series '{name}': duplicate dates after normalization.")
    if not df["date"].is_monotonic_increasing:
        raise ValueError(f"Series '{name}': dates not monotonically increasing.")
