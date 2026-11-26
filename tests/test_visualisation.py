"""Automated tests for Phase 6 publication-style visualisations and residual diagnostics."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from biolab.statistics import (
    check_parametric_assumptions,
    run_games_howell,
    run_oneway_anova,
    run_tukey_hsd,
)
from biolab.synthetic_data import MARKER_UNITS, generate_synthetic_dataset
from biolab.visualisation import (
    plot_mean_ci_comparison,
    plot_parametric_diagnostics,
    plot_qq_residuals,
    plot_residuals_vs_fitted,
    save_figure,
)


def test_qq_and_residuals_vs_fitted_plots_and_exports(tmp_path: Path) -> None:
    df, _ = generate_synthetic_dataset(n_per_group=10, seed=42)
    anova = run_oneway_anova(df, "ALT", "experimental_group", independent_replicates_confirmed=True)

    fig_qq = plot_qq_residuals(anova.residuals, variable="ALT", is_synthetic=True)
    saved_qq = save_figure(fig_qq, tmp_path / "qq_alt", formats=("png", "pdf", "svg"))
    plt.close(fig_qq)
    assert len(saved_qq) == 3
    assert all(p.exists() and p.stat().st_size > 0 for p in saved_qq)
    assert "<svg" in (tmp_path / "qq_alt.svg").read_text(encoding="utf-8")

    fig_rvf = plot_residuals_vs_fitted(anova.fitted_values, anova.residuals, variable="ALT", is_synthetic=True)
    saved_rvf = save_figure(fig_rvf, tmp_path / "rvf_alt", formats=("png",))
    plt.close(fig_rvf)
    assert saved_rvf[0].exists() and saved_rvf[0].stat().st_size > 0

    diag = check_parametric_assumptions(df, "ALT", "experimental_group", independent_replicates_confirmed=True)
    fig_panel = plot_parametric_diagnostics(diag, is_synthetic=True)
    assert len(fig_panel.axes) == 2
    plt.close(fig_panel)


def test_degenerate_residuals_handled_gracefully() -> None:
    zeros = np.zeros(6)
    fig_qq = plot_qq_residuals(zeros, variable="CONST")
    plt.close(fig_qq)

    fig_rvf = plot_residuals_vs_fitted(np.array([1.0]), np.array([0.0]), variable="TINY")
    plt.close(fig_rvf)


def test_mean_ci_comparison_with_posthoc_and_non_mutation(tmp_path: Path) -> None:
    df, _ = generate_synthetic_dataset(n_per_group=10, seed=42)
    original = df.copy(deep=True)

    tukey = run_tukey_hsd(df, "ALT", "experimental_group", independent_replicates_confirmed=True)
    fig = plot_mean_ci_comparison(
        df,
        variable="ALT",
        group_col="experimental_group",
        units=MARKER_UNITS["ALT"],
        posthoc=tukey,
        max_annotations=4,
        is_synthetic=True,
    )
    pd.testing.assert_frame_equal(df, original)

    saved = save_figure(fig, tmp_path / "alt_mean_ci", formats=("png", "pdf", "svg"))
    plt.close(fig)
    assert all(p.exists() and p.stat().st_size > 0 for p in saved)

    # Also verify Games-Howell posthoc annotations work seamlessly
    gh = run_games_howell(df, "AST", "experimental_group", independent_replicates_confirmed=True)
    fig_gh = plot_mean_ci_comparison(df, "AST", "experimental_group", posthoc=gh, is_synthetic=True)
    plt.close(fig_gh)


def test_mean_ci_edge_cases_unequal_missing_and_single_obs() -> None:
    df = pd.DataFrame({
        "group": ["Single", "Const", "Const", "Const", "WithNaN", "WithNaN", "WithNaN", "WithNaN"],
        "val": [12.0, 5.0, 5.0, 5.0, 10.0, 14.0, np.nan, 12.0],
    })
    fig = plot_mean_ci_comparison(df, variable="val", group_col="group")
    plt.close(fig)


def test_save_figure_rejects_unsupported_format(tmp_path: Path) -> None:
    fig, _ = plt.subplots()
    with pytest.raises(ValueError, match="Unsupported export format"):
        save_figure(fig, tmp_path / "bad", formats=("jpg",))
    plt.close(fig)
