"""Automated tests for Phase 7 Markdown and self-contained HTML scientific reporting."""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

from biolab.data_loader import inspect_dataset
from biolab.descriptive import compute_descriptive_stats
from biolab.preprocessing import PreprocessingAuditTrail
from biolab.reporting import (
    AnalysisReportBundle,
    ReportFigure,
    render_html_report,
    render_markdown_report,
    save_reports,
)
from biolab.statistics import (
    check_parametric_assumptions,
    run_oneway_anova,
    run_tukey_hsd,
)
from biolab.synthetic_data import EXPERIMENTAL_GROUPS, MARKER_UNITS, generate_synthetic_dataset
from biolab.validation import INDEPENDENCE_WARNING, validate_dataset
from biolab.visualisation import plot_mean_ci_comparison, plot_parametric_diagnostics


def _build_full_synthetic_bundle() -> tuple[pd.DataFrame, AnalysisReportBundle]:
    df, meta = generate_synthetic_dataset(n_per_group=10, seed=42)
    summary = inspect_dataset(df, source_path="data/synthetic/synthetic_biolab_data.csv")
    val_report = validate_dataset(
        df,
        expected_groups=EXPERIMENTAL_GROUPS,
        numeric_columns=list(MARKER_UNITS.keys()),
        independent_replicates_confirmed=False,
    )
    trail = PreprocessingAuditTrail()
    trail.add("audit_check", "Verified raw synthetic dataset without row deletion.", 60, 60)

    desc = compute_descriptive_stats(df, numeric_cols=["ALT"], group_col="experimental_group")
    diag = check_parametric_assumptions(df, "ALT", "experimental_group", independent_replicates_confirmed=False)
    anova = run_oneway_anova(df, "ALT", "experimental_group", independent_replicates_confirmed=False)
    tukey = run_tukey_hsd(df, "ALT", "experimental_group", independent_replicates_confirmed=False)

    fig_diag = plot_parametric_diagnostics(diag, is_synthetic=True)
    fig_ci = plot_mean_ci_comparison(
        df, "ALT", "experimental_group", units=MARKER_UNITS["ALT"], posthoc=tukey, is_synthetic=True
    )

    bundle = AnalysisReportBundle(
        title="BioLab Analytics — ALT Synthetic Demonstration Report",
        outcome_variable="ALT",
        group_column="experimental_group",
        units=MARKER_UNITS["ALT"],
        is_synthetic=True,
        dataset_metadata=meta,
        dataset_summary=summary,
        validation_report=val_report,
        preprocessing_audit=trail,
        descriptive_stats=desc,
        assumption_diagnostics=diag,
        inferential_result=anova,
        posthoc_result=tukey,
        figures=[
            ReportFigure("Parametric Residual Diagnostics", "Q-Q and Residuals vs. Fitted for ALT.", "Diagnostic", fig_diag),
            ReportFigure("ALT Group Means ± 95% CI", "Individual observations with Tukey HSD brackets.", "Inferential", fig_ci),
        ],
        interpretation_notes=["Synthetic demonstration only; no biological causation inferred."],
    )
    return df, bundle


def test_full_markdown_html_generation_consistency_and_self_containment(tmp_path: Path) -> None:
    df, bundle = _build_full_synthetic_bundle()
    original_df = df.copy(deep=True)
    try:
        paths = save_reports(bundle, output_dir=tmp_path, basename="alt_demo")
        md_text = paths["markdown"].read_text(encoding="utf-8")
        html_text = paths["html"].read_text(encoding="utf-8")

        assert paths["markdown"].exists() and paths["markdown"].stat().st_size > 500
        assert paths["html"].exists() and paths["html"].stat().st_size > 5000

        for text in (md_text, html_text):
            assert "SYNTHETIC" in text
            assert "Ordinary One-Way ANOVA" in text
            assert "Tukey HSD" in text
            assert INDEPENDENCE_WARNING in text
            assert "audit_check" in text
            assert "Normal_Control" in text
            assert "does NOT establish biological or clinical importance" in text

        assert "data:image/png;base64," in html_text
        assert "http://" not in html_text
        assert "https://" not in html_text
        assert "<style>" in html_text

        pd.testing.assert_frame_equal(df, original_df)
    finally:
        for rf in bundle.figures:
            if rf.figure is not None:
                plt.close(rf.figure)


def test_incomplete_bundle_and_undefined_stats_do_not_fabricate() -> None:
    df = pd.DataFrame({"group": ["A", "B", "B"], "y": [10.0, 5.0, 5.0]})
    desc = compute_descriptive_stats(df, numeric_cols=["y"], group_col="group")
    diag = check_parametric_assumptions(df, "y", "group", independent_replicates_confirmed=True)

    bundle = AnalysisReportBundle(
        title="Incomplete Edge-Case Report",
        outcome_variable="y",
        group_column="group",
        descriptive_stats=desc,
        assumption_diagnostics=diag,
    )
    md = render_markdown_report(bundle)
    html = render_html_report(bundle)

    for text in (md, html):
        assert "Undefined" in text
        assert "Inferential statistical analysis not provided." in text
        assert "Post-hoc comparisons not provided or not applicable." in text
        assert "No figures attached." in text


def test_html_escaping_of_special_characters() -> None:
    bundle = AnalysisReportBundle(
        title="Report <script>alert('xss')</script> & Verification",
        interpretation_notes=["Check <tag> & 'quotes' safely."],
    )
    html = render_html_report(bundle)
    assert "<script>alert" not in html
    assert "&lt;script&gt;alert" in html
    assert "&amp; Verification" in html
