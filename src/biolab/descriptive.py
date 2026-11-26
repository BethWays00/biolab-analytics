"""Exploratory descriptive statistics, group-stratified outliers, and correlations.

Scientific safeguards:
    - Exploratory findings are descriptive only and do not constitute confirmed
      inferential results.
    - Original DataFrames are never mutated; outliers are never removed.
    - Correlation analysis does not establish biological causation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUTLIER_CAVEAT = (
    "Group-stratified outliers are flagged via the 1.5 * IQR rule for investigation only. "
    "They are NOT automatically erroneous and are NEVER removed by this module."
)

CORRELATION_CAVEAT = (
    "Exploratory correlation measures linear (Pearson) or monotonic (Spearman) association "
    "only. Correlation does NOT imply biological causation. For SYNTHETIC datasets, "
    "markers may be simulated independently and do not reflect real physiological covariance."
)


@dataclass(frozen=True)
class GroupOutlierReport:
    """Structured result for group-stratified IQR outlier screening."""

    outliers_df: pd.DataFrame
    total_flagged: int
    iqr_multiplier: float
    caveat: str = OUTLIER_CAVEAT


@dataclass(frozen=True)
class CorrelationResult:
    """Structured result for exploratory biomarker correlation analysis."""

    matrix: pd.DataFrame
    method: str
    constant_columns: list[str]
    n_complete_rows: int
    caveat: str = CORRELATION_CAVEAT


def _summarize_series(series: pd.Series, confidence: float = 0.95) -> dict[str, float | int]:
    """Compute parametric and non-parametric summary statistics for a single series."""
    n_total = int(len(series))
    valid = pd.to_numeric(series, errors="coerce").dropna()
    valid = valid[np.isfinite(valid)]
    n_valid = int(len(valid))
    n_missing = n_total - n_valid

    if n_valid == 0:
        return {
            "n_total": n_total,
            "n_valid": 0,
            "n_missing": n_missing,
            "mean": np.nan,
            "sd": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "median": np.nan,
            "q1": np.nan,
            "q3": np.nan,
            "iqr": np.nan,
            "min": np.nan,
            "max": np.nan,
        }

    mean_val = float(valid.mean())
    q1 = float(valid.quantile(0.25))
    median_val = float(valid.median())
    q3 = float(valid.quantile(0.75))

    if n_valid >= 2:
        sd_val = float(valid.std(ddof=1))
        if sd_val == 0.0:
            ci_low, ci_high = mean_val, mean_val
        else:
            se = sd_val / np.sqrt(n_valid)
            t_crit = float(stats.t.ppf((1.0 + confidence) / 2.0, df=n_valid - 1))
            ci_low = mean_val - t_crit * se
            ci_high = mean_val + t_crit * se
    else:
        sd_val = np.nan
        ci_low, ci_high = np.nan, np.nan

    return {
        "n_total": n_total,
        "n_valid": n_valid,
        "n_missing": n_missing,
        "mean": round(mean_val, 4),
        "sd": round(sd_val, 4) if np.isfinite(sd_val) else np.nan,
        "ci_lower": round(ci_low, 4) if np.isfinite(ci_low) else np.nan,
        "ci_upper": round(ci_high, 4) if np.isfinite(ci_high) else np.nan,
        "median": round(median_val, 4),
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(q3 - q1, 4),
        "min": round(float(valid.min()), 4),
        "max": round(float(valid.max()), 4),
    }


def compute_descriptive_stats(
    df: pd.DataFrame,
    numeric_cols: list[str],
    group_col: str | None = None,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Compute overall or group-stratified descriptive statistics."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError("df must be a pandas DataFrame.")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be strictly between 0 and 1.")

    missing_cols = [c for c in numeric_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Numeric columns not found in DataFrame: {missing_cols}.")
    if group_col is not None and group_col not in df.columns:
        raise ValueError(f"Grouping column '{group_col}' not found in DataFrame.")

    rows: list[dict[str, object]] = []
    if group_col is None:
        for col in numeric_cols:
            row: dict[str, object] = {"variable": col, "group": "Overall"}
            row.update(_summarize_series(df[col], confidence=confidence))
            rows.append(row)
    else:
        for group_name, group_df in df.groupby(group_col, sort=False, dropna=False):
            label = "<MISSING_GROUP>" if pd.isna(group_name) else str(group_name)
            for col in numeric_cols:
                row = {"variable": col, "group": label}
                row.update(_summarize_series(group_df[col], confidence=confidence))
                rows.append(row)

    return pd.DataFrame(rows)


def detect_group_outliers(
    df: pd.DataFrame,
    numeric_cols: list[str],
    group_col: str,
    iqr_multiplier: float = 1.5,
) -> GroupOutlierReport:
    """Flag potential outliers within each experimental group using the IQR rule."""
    if group_col not in df.columns:
        raise ValueError(f"Grouping column '{group_col}' not found in DataFrame.")
    if iqr_multiplier <= 0:
        raise ValueError("iqr_multiplier must be > 0.")

    flagged: list[dict[str, object]] = []
    for group_name, group_df in df.groupby(group_col, sort=False, dropna=True):
        for col in numeric_cols:
            if col not in df.columns:
                raise ValueError(f"Column '{col}' not found in DataFrame.")
            valid = pd.to_numeric(group_df[col], errors="coerce").dropna()
            valid = valid[np.isfinite(valid)]
            if len(valid) < 4:
                continue
            q1 = float(valid.quantile(0.25))
            q3 = float(valid.quantile(0.75))
            iqr = q3 - q1
            if iqr == 0.0:
                continue
            lower = q1 - iqr_multiplier * iqr
            upper = q3 + iqr_multiplier * iqr
            mask = (valid < lower) | (valid > upper)
            for idx, val in valid[mask].items():
                flagged.append({
                    "row_index": int(idx),
                    "group": str(group_name),
                    "variable": col,
                    "value": float(val),
                    "q1": round(q1, 4),
                    "q3": round(q3, 4),
                    "iqr": round(iqr, 4),
                    "lower_fence": round(lower, 4),
                    "upper_fence": round(upper, 4),
                })

    columns = [
        "row_index", "group", "variable", "value",
        "q1", "q3", "iqr", "lower_fence", "upper_fence",
    ]
    outliers_df = pd.DataFrame(flagged, columns=columns)
    return GroupOutlierReport(
        outliers_df=outliers_df,
        total_flagged=len(outliers_df),
        iqr_multiplier=iqr_multiplier,
    )


def compute_correlation_matrix(
    df: pd.DataFrame,
    numeric_cols: list[str],
    method: str = "pearson",
) -> CorrelationResult:
    """Compute exploratory pairwise correlations across numerical biomarkers."""
    if method not in {"pearson", "spearman"}:
        raise ValueError("method must be 'pearson' or 'spearman'.")
    missing_cols = [c for c in numeric_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Columns not found in DataFrame: {missing_cols}.")

    numeric_df = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    constant_cols = [
        col for col in numeric_cols if numeric_df[col].dropna().nunique() <= 1
    ]
    n_complete = int(numeric_df.dropna().shape[0])
    corr_matrix = numeric_df.corr(method=method)

    return CorrelationResult(
        matrix=corr_matrix,
        method=method,
        constant_columns=constant_cols,
        n_complete_rows=n_complete,
    )


def summarize_missing_data(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-column missing-value counts and percentages."""
    n_total = len(df)
    rows = []
    for col in df.columns:
        n_miss = int(df[col].isna().sum())
        pct = round((n_miss / n_total) * 100.0, 2) if n_total > 0 else 0.0
        rows.append({
            "column": col,
            "n_total": n_total,
            "n_missing": n_miss,
            "pct_missing": pct,
        })
    return pd.DataFrame(rows)


def export_eda_summary(
    tables: dict[str, pd.DataFrame],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Export named EDA summary tables as CSV files."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}
    for name, table in tables.items():
        file_path = out_path / f"{name}.csv"
        table.to_csv(file_path, index=False)
        saved[name] = file_path
    return saved
