"""Interactive Streamlit dashboard for BioLab Analytics.

Thin presentation layer over the core `biolab` analysis engine.
No statistical calculations or report templates are duplicated here.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Ensure `src/` is importable when launched directly via `streamlit run dashboard/app.py`
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from biolab import __version__ as BIOLAB_VERSION
from biolab.data_loader import SUPPORTED_EXTENSIONS, inspect_dataset
from biolab.descriptive import (
    compute_correlation_matrix,
    compute_descriptive_stats,
    detect_group_outliers,
    summarize_missing_data,
)
from biolab.reporting import (
    AnalysisReportBundle,
    ReportFigure,
    SYNTHETIC_BANNER_TEXT,
    render_html_report,
    render_markdown_report,
)
from biolab.statistics import (
    NONPARAMETRIC_DISTRIBUTION_NOTE,
    NORMALITY_SELECTION_NOTE,
    SIGNIFICANCE_DISTINCTION_NOTE,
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
)
from biolab.validation import INDEPENDENCE_WARNING, validate_dataset
from biolab.visualisation import (
    plot_correlation_heatmap,
    plot_distribution_histogram,
    plot_group_comparison,
    plot_mean_ci_comparison,
    plot_missing_data,
    plot_parametric_diagnostics,
)

TEST_OPTIONS = {
    "Ordinary One-Way ANOVA + Tukey HSD": (
        "Assumes independent biological replicates, approximately normal within-group "
        "residuals, and homogeneous variances across groups."
    ),
    "Welch's One-Way ANOVA + Games-Howell": (
        "Assumes independent biological replicates and approximately normal residuals, "
        "but allows unequal variances (heteroscedasticity) across groups."
    ),
    "Kruskal-Wallis + Pairwise Mann-Whitney U (Holm)": (
        "Non-parametric rank-based alternative assuming independent observations. "
        + NONPARAMETRIC_DISTRIBUTION_NOTE
    ),
}


def load_uploaded_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Parse an uploaded CSV or Excel file with explicit validation."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}."
        )
    buf = io.BytesIO(file_bytes)
    try:
        if ext == ".csv":
            df = pd.read_csv(buf)
        else:
            df = pd.read_excel(buf, engine="openpyxl")
    except Exception as exc:
        raise ValueError(f"Could not parse '{filename}': {exc}") from exc

    if df.empty:
        raise ValueError(f"Uploaded file '{filename}' contains no rows.")
    return df


def run_selected_analysis(
    df: pd.DataFrame,
    outcome_col: str,
    group_col: str,
    test_choice: str,
    alpha: float,
    allow_missing: bool,
    independent_confirmed: bool,
) -> tuple[Any, Any, Any]:
    """Execute assumption diagnostics, selected omnibus test, and paired post-hoc test."""
    diag = check_parametric_assumptions(
        df,
        outcome_col,
        group_col,
        allow_missing=allow_missing,
        independent_replicates_confirmed=independent_confirmed,
    )
    if test_choice == "Ordinary One-Way ANOVA + Tukey HSD":
        omnibus = run_oneway_anova(
            df, outcome_col, group_col, alpha=alpha,
            allow_missing=allow_missing,
            independent_replicates_confirmed=independent_confirmed,
        )
        posthoc = run_tukey_hsd(
            df, outcome_col, group_col, alpha=alpha,
            allow_missing=allow_missing,
            independent_replicates_confirmed=independent_confirmed,
        )
    elif test_choice == "Welch's One-Way ANOVA + Games-Howell":
        omnibus = run_welch_anova(
            df, outcome_col, group_col, alpha=alpha,
            allow_missing=allow_missing,
            independent_replicates_confirmed=independent_confirmed,
        )
        posthoc = run_games_howell(
            df, outcome_col, group_col, alpha=alpha,
            allow_missing=allow_missing,
            independent_replicates_confirmed=independent_confirmed,
        )
    else:
        omnibus = run_kruskal_wallis(
            df, outcome_col, group_col, alpha=alpha,
            allow_missing=allow_missing,
            independent_replicates_confirmed=independent_confirmed,
        )
        posthoc = run_pairwise_mannwhitney_holm(
            df, outcome_col, group_col, alpha=alpha,
            allow_missing=allow_missing,
            independent_replicates_confirmed=independent_confirmed,
        )
    return diag, omnibus, posthoc


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "df": None,
        "source_name": None,
        "is_synthetic": False,
        "metadata": {},
        "independent_confirmed": False,
        "allow_missing": False,
        "md_report": None,
        "html_report": None,
        "report_basename": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def main() -> None:
    st.set_page_config(
        page_title="BioLab Analytics",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _init_session_state()

    st.title("BioLab Analytics")
    st.caption(
        f"Reproducible Experimental Biology Data Analysis Toolkit (v{BIOLAB_VERSION}) — "
        "Educational & research-support software; does not replace professional statistical consultation."
    )

    if st.session_state["is_synthetic"] and st.session_state["df"] is not None:
        st.info(f"**SYNTHETIC DATA ACTIVE:** {SYNTHETIC_BANNER_TEXT}")

    # Sidebar: global analysis controls
    with st.sidebar:
        st.header("Analysis Controls")
        if st.session_state["df"] is not None:
            df_active: pd.DataFrame = st.session_state["df"]
            summary = inspect_dataset(df_active, source_path=st.session_state["source_name"] or "uploaded")
            num_cols = summary.numerical_columns
            cat_cols = summary.categorical_columns or list(df_active.columns)

            outcome_col = st.selectbox("Outcome Variable (Numerical)", options=num_cols) if num_cols else None
            default_grp_idx = cat_cols.index("experimental_group") if "experimental_group" in cat_cols else 0
            group_col = st.selectbox("Grouping Variable", options=cat_cols, index=default_grp_idx)
            alpha = st.slider("Significance Threshold (alpha)", min_value=0.01, max_value=0.10, value=0.05, step=0.01)

            st.divider()
            st.subheader("Scientific Safeguards")
            st.session_state["independent_confirmed"] = st.checkbox(
                "Confirm independent biological replicates",
                value=st.session_state["independent_confirmed"],
                help="Required to certify that rows are independent biological units, not technical replicates or repeated measures.",
            )
            st.session_state["allow_missing"] = st.checkbox(
                "Explicitly exclude missing values in tests",
                value=st.session_state["allow_missing"],
                help="Missing values are never silently dropped. Enable this to explicitly exclude incomplete rows and log the count.",
            )
        else:
            outcome_col, group_col, alpha = None, None, 0.05
            st.write("Load a dataset in the **Data Upload** tab to configure analysis variables.")

    tabs = st.tabs([
        "1. Overview",
        "2. Data Upload",
        "3. Data Validation",
        "4. Exploratory Analysis",
        "5. Statistical Analysis",
        "6. Visualisations",
        "7. Reports",
    ])

    # --- TAB 1: OVERVIEW ---
    with tabs[0]:
        st.subheader("Workflow Overview")
        st.markdown(
            """
            1. **Data Upload:** Import a CSV/Excel dataset or load the seeded **SYNTHETIC** biomedical demonstration dataset.
            2. **Data Validation:** Inspect missing values, duplicates, potential pseudoreplication, and IQR-flagged outliers (never auto-deleted).
            3. **Exploratory Analysis:** Review group-level descriptive statistics (Mean, SD, 95% CI, Median, IQR) and exploratory distributions.
            4. **Statistical Analysis:** Evaluate assumptions alongside Q-Q plots, then run Ordinary ANOVA + Tukey HSD, Welch's ANOVA + Games-Howell, or Kruskal-Wallis + Mann-Whitney U (Holm).
            5. **Visualisations & Reports:** Export publication-style figures and self-contained Markdown/HTML scientific reports.
            """
        )
        if st.session_state["df"] is not None:
            st.success(
                f"Active dataset: **{st.session_state['source_name']}** "
                f"({len(st.session_state['df'])} rows x {st.session_state['df'].shape[1]} columns)"
            )
        else:
            st.warning("No dataset loaded yet. Go to **2. Data Upload** to begin.")

    # --- TAB 2: DATA UPLOAD ---
    with tabs[1]:
        st.subheader("Load Experimental Dataset")
        col1, col2 = st.columns([2, 1])

        with col1:
            uploaded = st.file_uploader("Upload CSV or Excel (.xlsx/.xls)", type=["csv", "xlsx", "xls"])
            if uploaded is not None:
                try:
                    df_up = load_uploaded_file(uploaded.getvalue(), uploaded.name)
                    st.session_state["df"] = df_up
                    st.session_state["source_name"] = uploaded.name
                    st.session_state["is_synthetic"] = False
                    st.session_state["metadata"] = {}
                    st.session_state["md_report"] = None
                    st.session_state["html_report"] = None
                    st.success(f"Loaded '{uploaded.name}' ({df_up.shape[0]} rows x {df_up.shape[1]} columns).")
                except ValueError as exc:
                    st.error(str(exc))

        with col2:
            st.markdown("**Or use the demonstration dataset:**")
            if st.button("Load SYNTHETIC Demo Dataset (Seed 42)", use_container_width=True):
                df_syn, meta_syn = generate_synthetic_dataset(n_per_group=10, seed=42)
                st.session_state["df"] = df_syn
                st.session_state["source_name"] = "synthetic_biolab_data.csv (SYNTHETIC)"
                st.session_state["is_synthetic"] = True
                st.session_state["metadata"] = meta_syn
                st.session_state["md_report"] = None
                st.session_state["html_report"] = None
                st.rerun()

        if st.session_state["df"] is not None:
            df_cur = st.session_state["df"]
            summary = inspect_dataset(df_cur, source_path=st.session_state["source_name"])
            st.markdown(f"**Dimensions:** {summary.n_rows} rows x {summary.n_cols} columns")
            st.markdown("**Schema & Preview (First 10 rows):**")
            st.dataframe(df_cur.head(10), use_container_width=True)
            st.markdown("**Column Data Types:**")
            st.dataframe(
                pd.DataFrame({"Column": list(summary.dtypes.keys()), "Dtype": list(summary.dtypes.values())}),
                use_container_width=True,
                hide_index=True,
            )

    # Guard remaining tabs if no dataset loaded
    if st.session_state["df"] is None or outcome_col is None or group_col is None:
        for t in tabs[2:]:
            with t:
                st.info("Upload a dataset with at least one numerical column in **2. Data Upload**.")
        return

    df_cur = st.session_state["df"]
    is_syn = st.session_state["is_synthetic"]
    units = MARKER_UNITS.get(outcome_col) if is_syn else None
    indep_ok = st.session_state["independent_confirmed"]
    allow_miss = st.session_state["allow_missing"]

    # --- TAB 3: DATA VALIDATION ---
    with tabs[2]:
        st.subheader("Non-Destructive Data Quality Audit")
        expected_grps = EXPERIMENTAL_GROUPS if is_syn else None
        val_report = validate_dataset(
            df_cur,
            sample_id_col="sample_id" if "sample_id" in df_cur.columns else None,
            group_col=group_col,
            expected_groups=expected_grps,
            numeric_columns=inspect_dataset(df_cur).numerical_columns,
            independent_replicates_confirmed=indep_ok,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Rows", val_report.n_rows)
        m2.metric("Missing Values", val_report.total_missing_values)
        m3.metric("Exact Duplicates", val_report.exact_duplicate_rows)
        m4.metric("Duplicate Sample IDs", len(val_report.duplicate_sample_ids))

        if val_report.warnings:
            for w in val_report.warnings:
                st.warning(w)
        else:
            st.success("No validation warnings detected.")

        st.caption(val_report.outlier_note)

    # --- TAB 4: EXPLORATORY ANALYSIS ---
    with tabs[3]:
        st.subheader(f"Exploratory Data Analysis — {outcome_col}")
        desc_df = compute_descriptive_stats(df_cur, numeric_cols=[outcome_col], group_col=group_col)
        st.dataframe(desc_df, use_container_width=True, hide_index=True)
        st.caption("`sd` = sample standard deviation; `ci_lower`/`ci_upper` = 95% confidence interval for the mean (distinct from SD and SE).")

        out_report = detect_group_outliers(df_cur, numeric_cols=[outcome_col], group_col=group_col)
        st.markdown(f"**Group-Stratified Potential Outliers (1.5 x IQR):** {out_report.total_flagged} flagged (never auto-removed)")
        if not out_report.outliers_df.empty:
            st.dataframe(out_report.outliers_df, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            fig_hist = plot_distribution_histogram(df_cur, outcome_col, units=units, is_synthetic=is_syn)
            st.pyplot(fig_hist)
            plt.close(fig_hist)
        with c2:
            plot_kind = st.radio("Group distribution plot", ["box", "violin"], horizontal=True)
            fig_grp = plot_group_comparison(df_cur, outcome_col, group_col, kind=plot_kind, units=units, is_synthetic=is_syn)
            st.pyplot(fig_grp)
            plt.close(fig_grp)

        num_cols_all = inspect_dataset(df_cur).numerical_columns
        if len(num_cols_all) >= 2:
            corr_res = compute_correlation_matrix(df_cur, numeric_cols=num_cols_all, method="pearson")
            fig_corr = plot_correlation_heatmap(corr_res, is_synthetic=is_syn)
            st.pyplot(fig_corr)
            plt.close(fig_corr)
            st.caption(corr_res.caveat)

        fig_miss = plot_missing_data(summarize_missing_data(df_cur))
        st.pyplot(fig_miss)
        plt.close(fig_miss)

    # --- TAB 5: STATISTICAL ANALYSIS ---
    with tabs[4]:
        st.subheader(f"Inferential Statistical Analysis — {outcome_col} by {group_col}")
        test_choice = st.selectbox("Select Statistical Test", options=list(TEST_OPTIONS.keys()))
        st.info(f"**Assumptions & Scope:** {TEST_OPTIONS[test_choice]}")
        st.caption(NORMALITY_SELECTION_NOTE)

        if not indep_ok:
            st.warning(INDEPENDENCE_WARNING)

        try:
            diag, omnibus, posthoc = run_selected_analysis(
                df_cur, outcome_col, group_col, test_choice, alpha, allow_miss, indep_ok
            )
            st.markdown("### Assumption Diagnostics")
            st.write(
                f"**Levene's Test (median-centered):** Statistic = `{diag.levene_stat:.4f}`, "
                f"p-value = `{diag.levene_p:.4f}` | Included: `{diag.n_included}/{diag.n_total}` (Excluded: `{diag.n_excluded}`)"
            )
            st.dataframe(diag.shapiro_by_group, use_container_width=True, hide_index=True)

            st.markdown(f"### Omnibus Test: {omnibus.test_name}")
            if hasattr(omnibus, "f_statistic"):
                st.write(
                    f"**F({omnibus.df_between:.2f}, {omnibus.df_within:.2f})** = `{omnibus.f_statistic:.4f}`, "
                    f"**p-value** = `{omnibus.p_value:.4e}` | "
                    f"**eta^2** = `{omnibus.eta_squared:.4f}`, **omega^2** = `{omnibus.omega_squared:.4f}`"
                )
            else:
                st.write(
                    f"**H(df={omnibus.df})** = `{omnibus.h_statistic:.4f}`, "
                    f"**p-value** = `{omnibus.p_value:.4e}` | **epsilon^2** = `{omnibus.epsilon_squared:.4f}`"
                )
            st.caption(omnibus.effect_size_context)
            st.caption(SIGNIFICANCE_DISTINCTION_NOTE)

            st.markdown(f"### Post-Hoc Comparisons: {posthoc.method}")
            st.dataframe(posthoc.comparisons, use_container_width=True, hide_index=True)
            st.caption(posthoc.interpretation_note)
        except ValueError as exc:
            st.error(f"Analysis halted: {exc}")
            diag, omnibus, posthoc = None, None, None

    # --- TAB 6: VISUALISATIONS ---
    with tabs[5]:
        st.subheader("Publication-Style Figures & Residual Diagnostics")
        if diag is not None and posthoc is not None:
            fig_diag = plot_parametric_diagnostics(diag, is_synthetic=is_syn)
            st.pyplot(fig_diag)
            plt.close(fig_diag)

            fig_ci = plot_mean_ci_comparison(
                df_cur, outcome_col, group_col, units=units, posthoc=posthoc, is_synthetic=is_syn
            )
            st.pyplot(fig_ci)
            plt.close(fig_ci)
        else:
            st.warning("Resolve statistical analysis errors in **5. Statistical Analysis** to render diagnostic and inferential plots.")

    # --- TAB 7: REPORTS ---
    with tabs[6]:
        st.subheader("Reproducible Scientific Reports (Markdown & Self-Contained HTML)")
        if st.button("Generate Markdown & HTML Reports", type="primary"):
            if diag is None or omnibus is None or posthoc is None:
                st.error("Cannot generate report: statistical analysis has unresolved errors.")
            else:
                fig_diag_r = plot_parametric_diagnostics(diag, is_synthetic=is_syn)
                fig_ci_r = plot_mean_ci_comparison(
                    df_cur, outcome_col, group_col, units=units, posthoc=posthoc, is_synthetic=is_syn
                )
                bundle = AnalysisReportBundle(
                    title=f"BioLab Analytics Report — {outcome_col} by {group_col}",
                    outcome_variable=outcome_col,
                    group_column=group_col,
                    units=units,
                    is_synthetic=is_syn,
                    dataset_metadata=st.session_state["metadata"],
                    dataset_summary=inspect_dataset(df_cur, source_path=st.session_state["source_name"]),
                    validation_report=val_report,
                    descriptive_stats=desc_df,
                    assumption_diagnostics=diag,
                    inferential_result=omnibus,
                    posthoc_result=posthoc,
                    figures=[
                        ReportFigure("Parametric Residual Diagnostics", f"Q-Q and Residuals vs. Fitted for {outcome_col}.", "Diagnostic", fig_diag_r),
                        ReportFigure(f"{outcome_col} Group Means ± 95% CI", f"Individual observations with {posthoc.method} brackets.", "Inferential", fig_ci_r),
                    ],
                )
                st.session_state["md_report"] = render_markdown_report(bundle)
                st.session_state["html_report"] = render_html_report(bundle)
                st.session_state["report_basename"] = f"biolab_{outcome_col.lower()}_report"
                plt.close(fig_diag_r)
                plt.close(fig_ci_r)
                st.success("Reports generated and ready for download.")

        if st.session_state["md_report"] and st.session_state["html_report"]:
            base = st.session_state["report_basename"]
            d1, d2 = st.columns(2)
            d1.download_button(
                "Download Markdown Report (.md)",
                data=st.session_state["md_report"],
                file_name=f"{base}.md",
                mime="text/markdown",
                use_container_width=True,
            )
            d2.download_button(
                "Download Self-Contained HTML Report (.html)",
                data=st.session_state["html_report"],
                file_name=f"{base}.html",
                mime="text/html",
                use_container_width=True,
            )
            with st.expander("Preview Markdown Report"):
                st.markdown(st.session_state["md_report"])


if __name__ == "__main__":
    main()
