"""Transparent, opt-in preprocessing with an explicit audit trail."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class TransformationRecord:
    """Single logged preprocessing step."""

    step: str
    rationale: str
    rows_before: int
    rows_after: int
    details: dict[str, Any]
    timestamp_utc: str


@dataclass
class PreprocessingAuditTrail:
    """Ordered audit log of all explicit transformations applied to a dataset."""

    records: list[TransformationRecord] = field(default_factory=list)

    def add(
        self,
        step: str,
        rationale: str,
        rows_before: int,
        rows_after: int,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.records.append(
            TransformationRecord(
                step=step,
                rationale=rationale,
                rows_before=rows_before,
                rows_after=rows_after,
                details=details or {},
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
            )
        )


def standardize_group_labels(
    df: pd.DataFrame,
    group_col: str,
    label_mapping: dict[str, str] | None = None,
    strip_whitespace: bool = True,
    rationale: str = "Standardize inconsistent experimental group label formatting.",
    audit: PreprocessingAuditTrail | None = None,
) -> tuple[pd.DataFrame, PreprocessingAuditTrail]:
    """Explicitly standardize group labels and log every change."""
    if group_col not in df.columns:
        raise ValueError(f"Column '{group_col}' not found in DataFrame.")

    trail = audit if audit is not None else PreprocessingAuditTrail()
    out = df.copy()
    before_series = out[group_col].copy()

    if strip_whitespace:
        out[group_col] = out[group_col].map(lambda v: v.strip() if isinstance(v, str) else v)
    if label_mapping:
        out[group_col] = out[group_col].replace(label_mapping)

    changed_count = int((before_series.astype(str) != out[group_col].astype(str)).sum())
    trail.add(
        step="standardize_group_labels",
        rationale=rationale,
        rows_before=len(df),
        rows_after=len(out),
        details={"column": group_col, "values_modified": changed_count, "mapping": label_mapping or {}},
    )
    return out, trail


def drop_exact_duplicates(
    df: pd.DataFrame,
    rationale: str = "Remove exact duplicate rows confirmed as data-entry artifacts.",
    audit: PreprocessingAuditTrail | None = None,
) -> tuple[pd.DataFrame, PreprocessingAuditTrail]:
    """Explicitly remove exact duplicate rows and record the exact count removed."""
    trail = audit if audit is not None else PreprocessingAuditTrail()
    out = df.drop_duplicates().reset_index(drop=True)
    removed = len(df) - len(out)
    trail.add(
        step="drop_exact_duplicates",
        rationale=rationale,
        rows_before=len(df),
        rows_after=len(out),
        details={"rows_removed": removed},
    )
    return out, trail


def handle_missing_values(
    df: pd.DataFrame,
    strategy: str,
    columns: list[str] | None = None,
    rationale: str = "",
    audit: PreprocessingAuditTrail | None = None,
) -> tuple[pd.DataFrame, PreprocessingAuditTrail]:
    """Apply an explicit missing-data strategy ('keep' or 'drop_rows').

    Imputation is intentionally not performed silently; any row removal must be
    explicitly requested and documented.
    """
    if strategy not in {"keep", "drop_rows"}:
        raise ValueError("strategy must be 'keep' or 'drop_rows'.")

    target_cols = columns if columns is not None else list(df.columns)
    missing_cols = [c for c in target_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Columns not found in DataFrame: {missing_cols}.")

    trail = audit if audit is not None else PreprocessingAuditTrail()
    out = df.copy()
    if strategy == "drop_rows":
        out = out.dropna(subset=target_cols).reset_index(drop=True)

    trail.add(
        step=f"handle_missing_values:{strategy}",
        rationale=rationale or f"Explicit user-selected missing-data strategy: {strategy}.",
        rows_before=len(df),
        rows_after=len(out),
        details={"columns": target_cols, "rows_removed": len(df) - len(out)},
    )
    return out, trail
