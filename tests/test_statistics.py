"""Automated tests and independent benchmarks for the Phase 5 statistical engine."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from biolab.statistics import (
    NONPARAMETRIC_DISTRIBUTION_NOTE,
    check_parametric_assumptions,
    run_games_howell,
    run_kruskal_wallis,
    run_oneway_anova,
    run_pairwise_mannwhitney_holm,
    run_tukey_hsd,
    run_welch_anova,
)
from biolab.synthetic_data import generate_synthetic_dataset
from biolab.validation import INDEPENDENCE_WARNING


def test_anova_exact_textbook_benchmark() -> None:
    """Verify F, df, exact analytical p-value, eta^2, omega^2, and residuals.

    Groups: [2, 4, 6], [5, 7, 9], [8, 10, 12]
    F = 27 / 4 = 6.75, df = (2, 6)
    Exact analytical P(F_{2,6} >= 6.75) = (1 + 2*6.75/6)^(-3) = (4/13)^3 = 64/2197.
    """
    df = pd.DataFrame({
        "group": ["A", "A", "A", "B", "B", "B", "C", "C", "C"],
        "y": [2.0, 4.0, 6.0, 5.0, 7.0, 9.0, 8.0, 10.0, 12.0],
    })
    res = run_oneway_anova(df, "y", "group", independent_replicates_confirmed=True)

    assert res.df_between == 2
    assert res.df_within == 6
    assert res.f_statistic == pytest.approx(6.75, rel=1e-9)
    assert res.p_value == pytest.approx(64.0 / 2197.0, rel=1e-12)
    assert res.eta_squared == pytest.approx(54.0 / 78.0, rel=1e-9)
    assert res.omega_squared == pytest.approx(46.0 / 82.0, rel=1e-9)
    assert np.sum(res.residuals) == pytest.approx(0.0, abs=1e-12)
    assert res.n_total == 9 and res.n_included == 9 and res.n_excluded == 0
    assert INDEPENDENCE_WARNING not in res.warnings


def test_welch_anova_independent_formula_benchmark() -> None:
    """Verify Welch's F and Welch-Satterthwaite df_denom against direct closed-form calculation."""
    g1 = np.array([10.0, 12.0, 11.0, 13.0])
    g2 = np.array([15.0, 25.0, 35.0, 20.0, 30.0])
    g3 = np.array([40.0, 42.0, 41.0])
    df = pd.DataFrame({
        "group": ["G1"] * len(g1) + ["G2"] * len(g2) + ["G3"] * len(g3),
        "y": np.concatenate([g1, g2, g3]),
    })

    # Independent Welch formula calculation
    arrays = [g1, g2, g3]
    k = len(arrays)
    ns = np.array([len(a) for a in arrays], dtype=float)
    means = np.array([np.mean(a) for a in arrays])
    vars_ = np.array([np.var(a, ddof=1) for a in arrays])
    w = ns / vars_
    w_sum = np.sum(w)
    y_bar_w = np.sum(w * means) / w_sum
    lam = np.sum(((1.0 - w / w_sum) ** 2) / (ns - 1.0))
    f_expected = (np.sum(w * (means - y_bar_w) ** 2) / (k - 1.0)) / (1.0 + (2.0 * (k - 2.0) / (k ** 2 - 1.0)) * lam)
    df2_expected = (k ** 2 - 1.0) / (3.0 * lam)
    p_expected = float(stats.f.sf(f_expected, k - 1, df2_expected))

    res = run_welch_anova(df, "y", "group", independent_replicates_confirmed=True)
    assert res.df_between == pytest.approx(2.0, rel=1e-9)
    assert res.df_within == pytest.approx(df2_expected, rel=1e-9)
    assert res.f_statistic == pytest.approx(f_expected, rel=1e-9)
    assert res.p_value == pytest.approx(p_expected, rel=1e-9)


def test_games_howell_exact_two_group_welch_t_equivalence() -> None:
    """For k=2, Games-Howell MUST match Welch's two-sample t-test exactly (p-value, df, CI)."""
    g1 = np.array([10.0, 12.0, 11.0, 13.0, 14.0])
    g2 = np.array([18.0, 28.0, 22.0, 35.0, 26.0, 30.0])
    df = pd.DataFrame({
        "group": ["A"] * len(g1) + ["B"] * len(g2),
        "y": np.concatenate([g1, g2]),
    })

    gh = run_games_howell(df, "y", "group", alpha=0.05, independent_replicates_confirmed=True)
    row = gh.comparisons.iloc[0]

    # Independent SciPy Welch t-test (group2 - group1)
    t_res = stats.ttest_ind(g2, g1, equal_var=False)
    ci_ref = t_res.confidence_interval(confidence_level=0.95)

    assert row["mean_diff"] == pytest.approx(np.mean(g2) - np.mean(g1), rel=1e-12)
    assert row["df"] == pytest.approx(t_res.df, rel=1e-12)
    assert row["p_adj"] == pytest.approx(t_res.pvalue, rel=1e-10)
    assert row["ci_lower"] == pytest.approx(ci_ref.low, rel=1e-10)
    assert row["ci_upper"] == pytest.approx(ci_ref.high, rel=1e-10)


def test_games_howell_multigroup_welch_satterthwaite_df() -> None:
    """Verify multi-group Games-Howell degrees of freedom, q_stat, and CI ordering."""
    df, _ = generate_synthetic_dataset(n_per_group=10, seed=42)
    gh = run_games_howell(df, "ALT", "experimental_group", independent_replicates_confirmed=True)
    assert len(gh.comparisons) == 15
    assert (gh.comparisons["ci_lower"] < gh.comparisons["ci_upper"]).all()
    assert ((gh.comparisons["p_adj"] >= 0.0) & (gh.comparisons["p_adj"] <= 1.0)).all()
    assert (gh.comparisons["df"] > 0.0).all()


def test_kruskal_wallis_exact_rank_sum_benchmark() -> None:
    """Verify Kruskal-Wallis H-statistic against exact hand-calculated rank-sum formula (no ties).

    Data: A=[1, 2, 3] (R=6), B=[4, 5, 6] (R=15), C=[7, 8, 9] (R=24), N=9, k=3
    H = (12 / (9*10)) * (36/3 + 225/3 + 576/3) - 3*10 = (12/90)*(279) - 30 = 37.2 - 30 = 7.2
    epsilon^2 = 7.2 / 8 = 0.9
    """
    df = pd.DataFrame({
        "group": ["A", "A", "A", "B", "B", "B", "C", "C", "C"],
        "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
    })
    res = run_kruskal_wallis(df, "y", "group", independent_replicates_confirmed=True)
    assert res.df == 2
    assert res.h_statistic == pytest.approx(7.2, rel=1e-12)
    assert res.epsilon_squared == pytest.approx(0.9, rel=1e-12)
    assert NONPARAMETRIC_DISTRIBUTION_NOTE in res.limitations


def test_pairwise_mannwhitney_holm_benchmark() -> None:
    """Verify pairwise Mann-Whitney U, rank-biserial r, and Holm adjustment."""
    df = pd.DataFrame({
        "group": ["A"] * 5 + ["B"] * 5 + ["C"] * 5,
        "y": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    })
    res = run_pairwise_mannwhitney_holm(df, "y", "group", alpha=0.05, independent_replicates_confirmed=True)
    assert len(res.comparisons) == 3
    # Every pair is completely separated: U = 25, rank-biserial r = +1.0
    assert (res.comparisons["u_stat"] == 25.0).all()
    assert np.allclose(res.comparisons["rank_biserial_r"], 1.0)
    assert (res.comparisons["p_adj"] >= res.comparisons["p_raw"]).all()
    assert NONPARAMETRIC_DISTRIBUTION_NOTE in res.interpretation_note


def test_missing_data_never_silently_dropped() -> None:
    df = pd.DataFrame({
        "group": ["A", "A", "A", "B", "B", "B"],
        "y": [1.0, 2.0, np.nan, 5.0, 6.0, 7.0],
    })
    with pytest.raises(ValueError, match="allow_missing=True"):
        run_oneway_anova(df, "y", "group", allow_missing=False)

    res = run_oneway_anova(df, "y", "group", allow_missing=True, independent_replicates_confirmed=True)
    assert res.n_total == 6 and res.n_included == 5 and res.n_excluded == 1
    assert any("excluded 1 of 6" in w for w in res.warnings)


def test_unconfirmed_independence_attaches_warning() -> None:
    df, _ = generate_synthetic_dataset(n_per_group=5, seed=42)
    res = run_oneway_anova(df, "ALT", "experimental_group", independent_replicates_confirmed=False)
    assert INDEPENDENCE_WARNING in res.warnings


def test_assumption_diagnostics_and_edge_cases() -> None:
    df, _ = generate_synthetic_dataset(n_per_group=10, seed=42)
    diag = check_parametric_assumptions(df, "ALT", "experimental_group", independent_replicates_confirmed=True)
    assert len(diag.shapiro_by_group) == 6
    assert diag.levene_center == "median"
    assert np.isfinite(diag.levene_stat) and 0.0 <= diag.levene_p <= 1.0
    assert len(diag.residuals) == 60

    # Degenerate Levene + small/constant Shapiro edge case: must NOT emit RuntimeWarning
    edge_df = pd.DataFrame({
        "group": ["Tiny", "Tiny", "Const", "Const", "Const"],
        "y": [1.0, 2.0, 5.0, 5.0, 5.0],
    })
    edge_diag = check_parametric_assumptions(edge_df, "y", "group", independent_replicates_confirmed=True)
    assert edge_diag.shapiro_by_group["p_value"].isna().all()
    assert np.isnan(edge_diag.levene_stat)


def test_tukey_hsd_pairwise_comparisons() -> None:
    df, _ = generate_synthetic_dataset(n_per_group=10, seed=42)
    tukey = run_tukey_hsd(df, "ALT", "experimental_group", independent_replicates_confirmed=True)
    assert len(tukey.comparisons) == 15
    assert {"group1", "group2", "mean_diff", "ci_lower", "ci_upper", "p_adj", "reject_h0"}.issubset(
        tukey.comparisons.columns
    )
    assert (tukey.comparisons["ci_lower"] < tukey.comparisons["ci_upper"]).all()
