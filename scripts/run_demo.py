"""Reproducible end-to-end demonstration using the SYNTHETIC dataset."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from biolab.data_loader import inspect_dataset
from biolab.descriptive import compute_descriptive_stats
from biolab.preprocessing import PreprocessingAuditTrail
from biolab.reporting import AnalysisReportBundle, ReportFigure, save_reports
from biolab.statistics import check_parametric_assumptions, run_oneway_anova, run_tukey_hsd
from biolab.synthetic_data import (
    EXPERIMENTAL_GROUPS,
    MARKER_UNITS,
    generate_synthetic_dataset,
    save_synthetic_dataset,
)
from biolab.validation import validate_dataset
from biolab.visualisation import plot_mean_ci_comparison, plot_parametric_diagnostics, save_figure


def main() -> None:
    out_dir = ROOT / "demo_outputs"
    fig_dir = out_dir / "figures"
    rep_dir = out_dir / "reports"
    data_dir = out_dir / "data"

    df, meta = generate_synthetic_dataset(n_per_group=10, seed=42)
    csv_path, _ = save_synthetic_dataset(output_dir=data_dir, n_per_group=10, seed=42)

    summary = inspect_dataset(df, source_path=csv_path.relative_to(ROOT))
    val_report = validate_dataset(
        df,
        expected_groups=EXPERIMENTAL_GROUPS,
        numeric_columns=list(MARKER_UNITS.keys()),
        independent_replicates_confirmed=True,
    )
    audit = PreprocessingAuditTrail()
    audit.add("verify_raw", "Verified synthetic dataset; no rows removed or modified.", len(df), len(df))

    desc = compute_descriptive_stats(df, numeric_cols=["ALT"], group_col="experimental_group")
    diag = check_parametric_assumptions(df, "ALT", "experimental_group", independent_replicates_confirmed=True)
    anova = run_oneway_anova(df, "ALT", "experimental_group", independent_replicates_confirmed=True)
    tukey = run_tukey_hsd(df, "ALT", "experimental_group", independent_replicates_confirmed=True)

    fig_diag = plot_parametric_diagnostics(diag, is_synthetic=True)
    fig_ci = plot_mean_ci_comparison(
        df, "ALT", "experimental_group", units=MARKER_UNITS["ALT"], posthoc=tukey, is_synthetic=True
    )
    save_figure(fig_diag, fig_dir / "alt_diagnostics", formats=("png", "pdf", "svg"))
    save_figure(fig_ci, fig_dir / "alt_mean_ci", formats=("png", "pdf", "svg"))

    bundle = AnalysisReportBundle(
        title="BioLab Analytics — Synthetic ALT Demonstration Report",
        outcome_variable="ALT",
        group_column="experimental_group",
        units=MARKER_UNITS["ALT"],
        is_synthetic=True,
        dataset_metadata=meta,
        dataset_summary=summary,
        validation_report=val_report,
        preprocessing_audit=audit,
        descriptive_stats=desc,
        assumption_diagnostics=diag,
        inferential_result=anova,
        posthoc_result=tukey,
        figures=[
            ReportFigure("Parametric Residual Diagnostics", "Normal Q-Q and Residuals vs. Fitted for simulated ALT.", "Diagnostic", fig_diag),
            ReportFigure("ALT Group Means ± 95% CI", "Individual simulated observations with Tukey HSD brackets.", "Inferential", fig_ci),
        ],
        interpretation_notes=["Generated from seeded SYNTHETIC data (seed=42) for portfolio demonstration."],
    )
    saved_reports = save_reports(bundle, output_dir=rep_dir, basename="synthetic_alt_demo")
    plt.close(fig_diag)
    plt.close(fig_ci)

    print("Demo completed successfully.")
    print("  Figures:", fig_dir)
    print("  Reports:", {k: str(v.relative_to(ROOT)) for k, v in saved_reports.items()})


if __name__ == "__main__":
    main()
