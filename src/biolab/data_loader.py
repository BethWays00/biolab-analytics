"""Data importation and dataset inspection utilities for BioLab Analytics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


@dataclass(frozen=True)
class DatasetSummary:
    """Structured overview of an imported experimental dataset."""

    source_path: str
    n_rows: int
    n_cols: int
    columns: list[str]
    dtypes: dict[str, str]
    categorical_columns: list[str]
    numerical_columns: list[str]
    numeric_summary: pd.DataFrame
    head_preview: pd.DataFrame
    tail_preview: pd.DataFrame


def load_dataset(
    file_path: str | Path,
    required_columns: list[str] | None = None,
    sheet_name: str | int = 0,
) -> pd.DataFrame:
    """Load a CSV or Excel dataset with strict file and schema checks."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{ext}'. Supported formats: {sorted(SUPPORTED_EXTENSIONS)}."
        )

    try:
        if ext == ".csv":
            df = pd.read_csv(path)
        else:
            df = pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl")
    except Exception as exc:
        raise ValueError(f"Failed to parse '{path.name}': {exc}") from exc

    if df.empty:
        raise ValueError(f"Loaded dataset '{path.name}' contains no rows.")

    if required_columns:
        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Dataset is missing required columns: {missing}.")

    return df


def inspect_dataset(
    df: pd.DataFrame,
    source_path: str | Path = "<in-memory>",
    preview_rows: int = 5,
) -> DatasetSummary:
    """Inspect dimensions, variable types, statistical summary, and head/tail previews."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError("df must be a pandas DataFrame.")
    if preview_rows < 1:
        raise ValueError("preview_rows must be >= 1.")

    numerical_cols = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [col for col in df.columns if col not in numerical_cols]
    numeric_summary = df[numerical_cols].describe().T if numerical_cols else pd.DataFrame()

    return DatasetSummary(
        source_path=str(source_path),
        n_rows=int(df.shape[0]),
        n_cols=int(df.shape[1]),
        columns=list(df.columns),
        dtypes={col: str(dtype) for col, dtype in df.dtypes.items()},
        categorical_columns=categorical_cols,
        numerical_columns=numerical_cols,
        numeric_summary=numeric_summary,
        head_preview=df.head(preview_rows).copy(),
        tail_preview=df.tail(preview_rows).copy(),
    )
