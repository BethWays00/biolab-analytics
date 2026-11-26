"""Non-destructive data validation and quality reporting for BioLab Analytics.

This module never deletes rows, imputes missing values, or alters measurements.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

OUTLIER_METHOD_NOTE = (
    "Potential outliers are flagged using the 1.5 * IQR rule. Statistical outlier "
    "detection does NOT establish that a measurement is erroneous; extreme values "
    "may reflect genuine biological variation and must never be removed automatically."
)

INDEPENDENCE_WARNING = (
    "Experimental-unit independence has NOT been confirmed by the user. Unique "
    "sample_id values alone do not guarantee independent biological replicates "
    "(e.g., littermates, cages, or repeated measures). Confirm independence before "
    "running inferential statistics to avoid pseudoreplication."
)


@dataclass
class DataQualityReport:
    """Structured data-quality audit without mutating the source dataset."""

    n_rows: int
    n_cols: int
    missing_required_columns: list[str]
    missing_values_by_column: dict[str, int]
    total_missing_values: int
    exact_duplicate_rows: int
    duplicate_sample_ids: list[str]
    non_numeric_in_numeric_columns: dict[str, int]
    inconsistent_group_labels: dict[str, list[str]]
    unexpected_group_labels: list[str]
    impossible_values: dict[str, list[dict[str, Any]]]
    potential_outliers: dict[str, list[dict[str, Any]]]
    independent_replicates_confirmed: bool
    warnings: list[str] = field(default_factory=list)
    outlier_note: str = OUTLIER_METHOD_NOTE

    @property
    def has_critical_issues(self) -> bool:
        return bool(
            self.missing_required_columns
            or self.non_numeric_in_numeric_columns
            or self.impossible_values
            or self.duplicate_sample_ids
        )


def validate_dataset(
    df: pd.DataFrame,
    required_columns: list[str] | None = None,
    sample_id_col: str | None = "sample_id",
    group_col: str | None = "experimental_group",
    expected_groups: list[str] | None = None,
    numeric_columns: list[str] | None = None,
    non_negative_columns: list[str] | None = None,
    independent_replicates_confirmed: bool = False,
) -> DataQualityReport:
    """Run comprehensive, non-destructive validation checks on an experimental DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError("df must be a pandas DataFrame.")

    warnings: list[str] = []

    # 1. Required columns
    missing_req = [c for c in (required_columns or []) if c not in df.columns]
    if missing_req:
        warnings.append(f"Missing required columns: {missing_req}.")

    # 2. Missing values
    missing_by_col = {col: int(df[col].isna().sum()) for col in df.columns if df[col].isna().any()}
    total_missing = int(sum(missing_by_col.values()))
    if total_missing > 0:
        warnings.append(f"Detected {total_missing} missing value(s) across {len(missing_by_col)} column(s).")

    # 3. Exact duplicate rows
    exact_dups = int(df.duplicated().sum())
    if exact_dups > 0:
        warnings.append(f"Detected {exact_dups} exact duplicate row(s).")

    # 4. Duplicate sample IDs (pseudoreplication / repeated-measures signal)
    dup_ids: list[str] = []
    if sample_id_col and sample_id_col in df.columns:
        non_null_ids = df[sample_id_col].dropna().astype(str)
        dup_ids = sorted(non_null_ids[non_null_ids.duplicated()].unique().tolist())
        if dup_ids:
            warnings.append(
                f"Duplicate {sample_id_col} values detected ({len(dup_ids)} ID(s)): {dup_ids}. "
                "Possible repeated measurements or technical replicates."
            )

    # 5. Experimental group label consistency & expected set
    inconsistent_groups: dict[str, list[str]] = {}
    unexpected_groups: list[str] = []
    if group_col and group_col in df.columns:
        raw_labels = df[group_col].dropna().astype(str).unique().tolist()
        normalized_map: dict[str, list[str]] = {}
        for label in raw_labels:
            norm = " ".join(label.strip().lower().split())
            normalized_map.setdefault(norm, []).append(label)
        inconsistent_groups = {k: sorted(v) for k, v in normalized_map.items() if len(v) > 1}
        if inconsistent_groups:
            warnings.append(f"Inconsistent group label formatting detected: {inconsistent_groups}.")

        if expected_groups is not None:
            unexpected_groups = sorted(set(raw_labels) - set(expected_groups))
            if unexpected_groups:
                warnings.append(f"Unexpected experimental group labels: {unexpected_groups}.")

    # 6. Numeric dtype validation, impossible values, and IQR outlier flagging
    cols_to_check = numeric_columns if numeric_columns is not None else df.select_dtypes(include=["number"]).columns.tolist()
    non_neg_set = set(non_negative_columns if non_negative_columns is not None else cols_to_check)

    non_numeric_counts: dict[str, int] = {}
    impossible_vals: dict[str, list[dict[str, Any]]] = {}
    outliers: dict[str, list[dict[str, Any]]] = {}

    for col in cols_to_check:
        if col not in df.columns:
            continue
        series = df[col]
        coerced = pd.to_numeric(series, errors="coerce")
        non_numeric_mask = series.notna() & coerced.isna()
        if non_numeric_mask.any():
            non_numeric_counts[col] = int(non_numeric_mask.sum())
            warnings.append(
                f"Column '{col}' contains {non_numeric_counts[col]} non-numeric value(s)."
            )

        valid_numeric = coerced.dropna()
        # Non-finite or negative values (where biologically impossible)
        bad_records: list[dict[str, Any]] = []
        for idx, val in valid_numeric.items():
            if not np.isfinite(val):
                bad_records.append({"row_index": int(idx), "value": float(val), "reason": "non-finite"})
            elif col in non_neg_set and val < 0:
                bad_records.append({"row_index": int(idx), "value": float(val), "reason": "negative_value"})
        if bad_records:
            impossible_vals[col] = bad_records
            warnings.append(f"Column '{col}' has {len(bad_records)} impossible/suspicious value(s).")

        # IQR outlier flagging (finite values only; never deleted)
        finite_vals = valid_numeric[np.isfinite(valid_numeric)]
        if len(finite_vals) >= 4:
            q1 = float(finite_vals.quantile(0.25))
            q3 = float(finite_vals.quantile(0.75))
            iqr = q3 - q1
            if iqr > 0:
                lower_fence = q1 - 1.5 * iqr
                upper_fence = q3 + 1.5 * iqr
                out_mask = (finite_vals < lower_fence) | (finite_vals > upper_fence)
                if out_mask.any():
                    outliers[col] = [
                        {
                            "row_index": int(idx),
                            "value": float(val),
                            "lower_fence": round(lower_fence, 4),
                            "upper_fence": round(upper_fence, 4),
                        }
                        for idx, val in finite_vals[out_mask].items()
                    ]

    # 7. Independent biological replicate confirmation
    if not independent_replicates_confirmed:
        warnings.append(INDEPENDENCE_WARNING)

    return DataQualityReport(
        n_rows=int(len(df)),
        n_cols=int(df.shape[1]),
        missing_required_columns=missing_req,
        missing_values_by_column=missing_by_col,
        total_missing_values=total_missing,
        exact_duplicate_rows=exact_dups,
        duplicate_sample_ids=dup_ids,
        non_numeric_in_numeric_columns=non_numeric_counts,
        inconsistent_group_labels=inconsistent_groups,
        unexpected_group_labels=unexpected_groups,
        impossible_values=impossible_vals,
        potential_outliers=outliers,
        independent_replicates_confirmed=independent_replicates_confirmed,
        warnings=warnings,
    )
