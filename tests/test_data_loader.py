"""Automated tests for CSV/Excel data loading and dataset inspection."""

from pathlib import Path
import pandas as pd
import pytest

from biolab.data_loader import inspect_dataset, load_dataset
from biolab.synthetic_data import generate_synthetic_dataset


def test_load_csv_and_inspect(tmp_path: Path) -> None:
    df, _ = generate_synthetic_dataset(n_per_group=5, seed=42)
    csv_path = tmp_path / "demo.csv"
    df.to_csv(csv_path, index=False)

    loaded = load_dataset(csv_path, required_columns=["sample_id", "experimental_group", "ALT"])
    assert loaded.shape == (30, 9)

    summary = inspect_dataset(loaded, source_path=csv_path, preview_rows=3)
    assert summary.n_rows == 30
    assert summary.n_cols == 9
    assert "ALT" in summary.numerical_columns
    assert "experimental_group" in summary.categorical_columns
    assert len(summary.head_preview) == 3
    assert len(summary.tail_preview) == 3


def test_load_excel(tmp_path: Path) -> None:
    df, _ = generate_synthetic_dataset(n_per_group=3, seed=42)
    xlsx_path = tmp_path / "demo.xlsx"
    df.to_excel(xlsx_path, index=False)

    loaded = load_dataset(xlsx_path)
    assert loaded.shape == (18, 9)


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "does_not_exist.csv")


def test_unsupported_extension_raises(tmp_path: Path) -> None:
    bad_file = tmp_path / "data.txt"
    bad_file.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file format"):
        load_dataset(bad_file)


def test_missing_required_columns_raises(tmp_path: Path) -> None:
    csv_path = tmp_path / "partial.csv"
    pd.DataFrame({"sample_id": ["R1"], "ALT": [30.0]}).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_dataset(csv_path, required_columns=["sample_id", "experimental_group"])


def test_empty_csv_raises(tmp_path: Path) -> None:
    csv_path = tmp_path / "empty.csv"
    pd.DataFrame(columns=["sample_id", "ALT"]).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="contains no rows"):
        load_dataset(csv_path)
