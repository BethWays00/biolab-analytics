"""End-to-end integration tests verifying pipeline reproducibility and dashboard consistency."""

from pathlib import Path
import importlib.util
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from biolab.data_loader import inspect_dataset, load_dataset
from biolab.descriptive import compute_descriptive_stats
from biolab.preprocessing import PreprocessingAuditTrail
from biolab.reporting import AnalysisReportBundle, ReportFigure, save_reports
from biolab.statistics import (
    check_parametric_assumptions,
    run_games_howell,
    run_kruskal_wallis,
    run_oneway_anova,
    run_pairwise_mannwhitney_holm,
    run_tukey_hsd,
    run_welch_anova,
)
from biolab.synthetic_data import (
    EXPERIMENTAL_GROUPS,
    MARKER_UNITS,
    generate_synthetic_dataset,
    save_synthetic_dataset,
)
from biolab.validation import validate_dataset
from biolab.visualisation import plot_mean_ci_comparison, plot_parametric_diagnostics

APP_PATH = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def _load_dashboard_module():
    spec = importlib.util.spec_from_file_location("biolab_dashboard_integration", APP_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_end_to_end_programmatic_workflow_and_reproducibility(tmp_path: Path) -> None:
    """Verify full 9-step workflow, seed reproducibility, and non-mutation of source data."""
    df1, meta1 = generate_synthetic_dataset(n_per_group=10, seed=42)
    df2, _ = generate_synthetic_dataset(n_per_group=10, seed=42)
    pd.testing.assert_frame_equal(df1, df2)

    csv_path, _ = save_synthetic_dataset(output_dir=tmp_path / "data", n_per_group=10, seed=42)
    loaded = load_dataset(csv_path, required_columns=["sample_id", "experimental_group", "ALT"])
    snapshot = loaded.copy(deep=True)

    summary = inspect_dataset(loaded, source_path=csv_path)
    val = validate_dataset(
        loaded,
        expected_groups=EXPERIMENTAL_GROUPS,
        numeric_columns=list(MARKER_UNITS.keys()),
        independent_replicates_confirmed=True,
    )
    assert not val.has_critical_issues

    audit = PreprocessingAuditTrail()
    audit.add("inspect", "Confirmed clean synthetic data.", len(loaded), len(loaded))

    desc = compute_descriptive_stats(loaded, numeric_cols=["ALT"], group_col="experimental_group")
    diag = check_parametric_assumptions(loaded, "ALT", "experimental_group", independent_replicates_confirmed=True)
    anova = run_oneway_anova(loaded, "ALT", "experimental_group", independent_replicates_confirmed=True)
    tukey = run_tukey_hsd(loaded, "ALT", "experimental_group", independent_replicates_confirmed=True)

    fig_diag = plot_parametric_diagnostics(diag, is_synthetic=True)
    fig_ci = plot_mean_ci_comparison(
        loaded, "ALT", "experimental_group", units=MARKER_UNITS["ALT"], posthoc=tukey, is_synthetic=True
    )
    try:
        bundle = AnalysisReportBundle(
            title="Integration Verification Report",
            outcome_variable="ALT",
            group_column="experimental_group",
            units=MARKER_UNITS["ALT"],
            is_synthetic=True,
            dataset_metadata=meta1,
            dataset_summary=summary,
            validation_report=val,
            preprocessing_audit=audit,
            descriptive_stats=desc,
            assumption_diagnostics=diag,
            inferential_result=anova,
            posthoc_result=tukey,
            figures=[
                ReportFigure("Diagnostics", "Q-Q & Residuals.", "Diagnostic", fig_diag),
                ReportFigure("Means ± 95% CI", "Tukey HSD.", "Inferential", fig_ci),
            ],
        )
        paths = save_reports(bundle, output_dir=tmp_path / "reports", basename="e2e")
        md_text = paths["markdown"].read_text(encoding="utf-8")
        html_text = paths["html"].read_text(encoding="utf-8")

        assert "- **Outcome Variable:** ALT (U/L)" in md_text
        assert "\n- **Grouping Variable:** experimental_group" in md_text
        assert "data:image/png;base64," in html_text
        pd.testing.assert_frame_equal(loaded, snapshot)
    finally:
        plt.close(fig_diag)
        plt.close(fig_ci)


def test_programmatic_and_dashboard_statistical_consistency() -> None:
    """Confirm dashboard helper produces identical numerical results to direct core API calls."""
    app = _load_dashboard_module()
    df, _ = generate_synthetic_dataset(n_per_group=10, seed=42)

    # 1. Ordinary ANOVA + Tukey HSD
    _, d_anova, d_tukey = app.run_selected_analysis(
        df, "ALT", "experimental_group", "Ordinary One-Way ANOVA + Tukey HSD", 0.05, False, True
    )
    p_anova = run_oneway_anova(df, "ALT", "experimental_group", alpha=0.05, independent_replicates_confirmed=True)
    p_tukey = run_tukey_hsd(df, "ALT", "experimental_group", alpha=0.05, independent_replicates_confirmed=True)
    assert d_anova.f_statistic == pytest.approx(p_anova.f_statistic, rel=1e-12)
    assert d_anova.p_value == pytest.approx(p_anova.p_value, rel=1e-12)
    pd.testing.assert_frame_equal(d_tukey.comparisons, p_tukey.comparisons)

    # 2. Welch ANOVA + Games-Howell
    _, d_welch, d_gh = app.run_selected_analysis(
        df, "ALT", "experimental_group", "Welch's One-Way ANOVA + Games-Howell", 0.05, False, True
    )
    p_welch = run_welch_anova(df, "ALT", "experimental_group", alpha=0.05, independent_replicates_confirmed=True)
    p_gh = run_games_howell(df, "ALT", "experimental_group", alpha=0.05, independent_replicates_confirmed=True)
    assert d_welch.f_statistic == pytest.approx(p_welch.f_statistic, rel=1e-12)
    pd.testing.assert_frame_equal(d_gh.comparisons, p_gh.comparisons)

    # 3. Kruskal-Wallis + Pairwise Mann-Whitney U (Holm)
    _, d_kw, d_mw = app.run_selected_analysis(
        df, "ALT", "experimental_group", "Kruskal-Wallis + Pairwise Mann-Whitney U (Holm)", 0.05, False, True
    )
    p_kw = run_kruskal_wallis(df, "ALT", "experimental_group", alpha=0.05, independent_replicates_confirmed=True)
    p_mw = run_pairwise_mannwhitney_holm(df, "ALT", "experimental_group", alpha=0.05, independent_replicates_confirmed=True)
    assert d_kw.h_statistic == pytest.approx(p_kw.h_statistic, rel=1e-12)
    pd.testing.assert_frame_equal(d_mw.comparisons, p_mw.comparisons)
