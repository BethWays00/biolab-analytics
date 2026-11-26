"""Automated tests for Phase 4 Exploratory Data Analysis and visualisations."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from biolab.descriptive import (
    compute_correlation_matrix,
    compute_descriptive_stats,
    detect_group_outliers,
    export_eda_summary,
    summarize_missing_data,
)
from biolab.synthetic_data import MARKER_UNITS, generate_synthetic_dataset
from biolab.visualisation import (
    plot_correlation_heatmap,
    plot_distribution_histogram,
    plot_group_comparison,
    plot_missing_data,
    save_figure,
)


def test_descriptive_stats_overall_and_grouped() -> None:
    df, _ = generate_synthetic_dataset(n_per_group=10, seed=42)
    overall = compute_descriptive_stats(df, numeric_cols=["ALT", "AST"])
    assert len(overall) == 2
    assert (overall["n_valid"] == 60).all()
    assert (overall["n_missing"] == 0).all()

    grouped = compute_descriptive_stats(df, numeric_cols=["ALT"], group_col="experimental_group")
    assert len(grouped) == 6
    assert (grouped["n_valid"] == 10).all()
    assert (grouped["ci_lower"] < grouped["mean"]).all()
    assert (grouped["mean"] < grouped["ci_upper"]).all()


def test_descriptive_stats_edge_cases() -> None:
    df = pd.DataFrame({
        "group": ["Single", "Const", "Const", "Const", "AllNaN", "AllNaN"],
        "val": [12.0, 5.0, 5.0, 5.0, np.nan, np.nan],
    })
    res = compute_descriptive_stats(df, numeric_cols=["val"], group_col="group").set_index("group")

    # Single observation: SD and CI undefined
    assert res.loc["Single", "n_valid"] == 1
    assert np.isnan(res.loc["Single", "sd"])
    assert np.isnan(res.loc["Single", "ci_lower"])

    # Constant variable: SD=0, CI collapses to mean
    assert res.loc["Const", "sd"] == 0.0
    assert res.loc["Const", "ci_lower"] == 5.0
    assert res.loc["Const", "ci_upper"] == 5.0

    # All-NaN group
    assert res.loc["AllNaN", "n_valid"] == 0
    assert res.loc["AllNaN", "n_missing"] == 2
    assert np.isnan(res.loc["AllNaN", "mean"])


def test_group_stratified_outlier_detection_non_destructive() -> None:
    df = pd.DataFrame({
        "group": ["A"] * 6 + ["B"] * 3 + ["C"] * 5,
        "ALT": [10.0, 11.0, 10.5, 11.2, 10.8, 95.0, 20.0, 21.0, 100.0, 5.0, 5.0, 5.0, 5.0, 5.0],
    })
    original = df.copy(deep=True)
    report = detect_group_outliers(df, numeric_cols=["ALT"], group_col="group")

    pd.testing.assert_frame_equal(df, original)
    assert report.total_flagged == 1
    assert report.outliers_df.iloc[0]["group"] == "A"
    assert report.outliers_df.iloc[0]["value"] == 95.0
    assert "NEVER removed" in report.caveat


def test_correlation_matrix_and_constant_variable() -> None:
    df = pd.DataFrame({
        "X": [1.0, 2.0, 3.0, 4.0, 5.0],
        "Y": [2.0, 4.0, 6.0, 8.0, 10.0],
        "CONST": [7.0, 7.0, 7.0, 7.0, 7.0],
    })
    res = compute_correlation_matrix(df, numeric_cols=["X", "Y", "CONST"], method="pearson")
    assert res.matrix.loc["X", "Y"] == pytest.approx(1.0)
    assert res.constant_columns == ["CONST"]
    assert np.isnan(res.matrix.loc["X", "CONST"])
    assert "does NOT imply biological causation" in res.caveat


def test_missing_data_summary_and_export(tmp_path: Path) -> None:
    df = pd.DataFrame({"A": [1.0, np.nan, 3.0, 4.0], "B": [10.0, 20.0, 30.0, 40.0]})
    summary = summarize_missing_data(df).set_index("column")
    assert summary.loc["A", "n_missing"] == 1
    assert summary.loc["A", "pct_missing"] == 25.0
    assert summary.loc["B", "n_missing"] == 0

    exported = export_eda_summary({"missing": summary.reset_index()}, output_dir=tmp_path)
    assert exported["missing"].exists()


def test_eda_plots_and_export(tmp_path: Path) -> None:
    df, _ = generate_synthetic_dataset(n_per_group=10, seed=42)
    df_with_const = df.copy()
    df_with_const["CONST"] = 1.0

    # Histogram (normal + constant variable edge case)
    fig_hist = plot_distribution_histogram(df, "ALT", units=MARKER_UNITS["ALT"], is_synthetic=True)
    saved_hist = save_figure(fig_hist, tmp_path / "alt_hist", formats=("png", "pdf"))
    plt.close(fig_hist)
    assert all(p.exists() and p.stat().st_size > 0 for p in saved_hist)

    fig_const = plot_distribution_histogram(df_with_const, "CONST")
    plt.close(fig_const)

    # Boxplot & Violin plot
    for kind in ("box", "violin"):
        fig = plot_group_comparison(df, "ALT", "experimental_group", kind=kind, units="U/L", is_synthetic=True)
        saved = save_figure(fig, tmp_path / f"alt_{kind}", formats=("png",))
        plt.close(fig)
        assert saved[0].exists() and saved[0].stat().st_size > 0

    # Correlation heatmap
    corr = compute_correlation_matrix(df, numeric_cols=list(MARKER_UNITS.keys()), method="spearman")
    fig_corr = plot_correlation_heatmap(corr, is_synthetic=True)
    saved_corr = save_figure(fig_corr, tmp_path / "corr_heatmap", formats=("png",))
    plt.close(fig_corr)
    assert saved_corr[0].exists()

    # Missing data plot (both complete and incomplete)
    fig_miss_zero = plot_missing_data(summarize_missing_data(df))
    plt.close(fig_miss_zero)

    df_miss = df.copy()
    df_miss.loc[0, "ALT"] = np.nan
    fig_miss_some = plot_missing_data(summarize_missing_data(df_miss))
    plt.close(fig_miss_some)
