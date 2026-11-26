"""Inferential statistical analysis engine for BioLab Analytics.

Scientific safeguards:
    - Never silently drops missing values; requires explicit `allow_missing=True`
      and logs exact included/excluded observation counts.
    - Never assumes row-level independence without explicit user confirmation.
    - Never auto-selects a statistical test solely from a normality p-value.
    - Distinguishes statistical significance from biological significance.
    - Frames Kruskal-Wallis and Mann-Whitney U as rank-distribution (stochastic
      dominance) tests rather than automatic median comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway

from biolab.validation import INDEPENDENCE_WARNING

NORMALITY_SELECTION_NOTE = (
    "Do not select a statistical test solely from a Shapiro-Wilk p-value. "
    "At small sample sizes (e.g., n=10 per group), normality tests have low power; "
    "always pair them with Q-Q plots, residual diagnostics, and domain knowledge."
)

EFFECT_SIZE_CONTEXT_NOTE = (
    "Effect-size magnitude labels (small/medium/large) are statistical context only "
    "and do NOT represent universal biological or clinical importance."
)

SIGNIFICANCE_DISTINCTION_NOTE = (
    "Statistical significance (p < alpha) indicates evidence against the null hypothesis "
    "under the model assumptions; it does NOT establish biological or clinical importance."
)

NONPARAMETRIC_DISTRIBUTION_NOTE = (
    "Kruskal-Wallis and Mann-Whitney U compare rank distributions (stochastic dominance) "
    "across groups. They should NOT automatically be interpreted as median comparisons "
    "unless group distributions share similar shapes."
)


@dataclass(frozen=True)
class AssumptionDiagnosticsResult:
    """Parametric assumption checks and pooled model residuals."""

    variable: str
    group_col: str
    n_total: int
    n_included: int
    n_excluded: int
    shapiro_by_group: pd.DataFrame
    levene_stat: float
    levene_p: float
    levene_center: str
    residuals: np.ndarray
    fitted_values: np.ndarray
    warnings: list[str] = field(default_factory=list)
    guidance_note: str = NORMALITY_SELECTION_NOTE


@dataclass(frozen=True)
class OneWayAnovaResult:
    """Ordinary or Welch one-way ANOVA result with effect sizes, residuals, and audit counts."""

    test_name: str
    variable: str
    group_col: str
    null_hypothesis: str
    alternative_hypothesis: str
    f_statistic: float
    df_between: float
    df_within: float
    p_value: float
    alpha: float
    eta_squared: float
    omega_squared: float
    effect_size_context: str
    n_total: int
    n_included: int
    n_excluded: int
    group_counts: dict[str, int]
    residuals: np.ndarray
    fitted_values: np.ndarray
    independent_replicates_confirmed: bool
    warnings: list[str] = field(default_factory=list)
    limitations: str = SIGNIFICANCE_DISTINCTION_NOTE


@dataclass(frozen=True)
class KruskalWallisResult:
    """Non-parametric Kruskal-Wallis test result."""

    test_name: str
    variable: str
    group_col: str
    null_hypothesis: str
    alternative_hypothesis: str
    h_statistic: float
    df: int
    p_value: float
    alpha: float
    epsilon_squared: float
    effect_size_context: str
    n_total: int
    n_included: int
    n_excluded: int
    group_counts: dict[str, int]
    independent_replicates_confirmed: bool
    warnings: list[str] = field(default_factory=list)
    limitations: str = f"{NONPARAMETRIC_DISTRIBUTION_NOTE} {SIGNIFICANCE_DISTINCTION_NOTE}"


@dataclass(frozen=True)
class PostHocResult:
    """Structured pairwise post-hoc comparison table."""

    method: str
    variable: str
    group_col: str
    alpha: float
    comparisons: pd.DataFrame
    n_total: int
    n_included: int
    n_excluded: int
    independent_replicates_confirmed: bool
    warnings: list[str] = field(default_factory=list)
    interpretation_note: str = SIGNIFICANCE_DISTINCTION_NOTE


def _prepare_grouped_data(
    df: pd.DataFrame,
    variable: str,
    group_col: str,
    allow_missing: bool = False,
    independent_replicates_confirmed: bool = False,
) -> tuple[pd.DataFrame, int, int, int, list[str]]:
    """Validate columns, account for missing data explicitly, and attach design warnings."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError("df must be a pandas DataFrame.")
    for col in (variable, group_col):
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in DataFrame.")

    n_total = int(len(df))
    working = df[[group_col, variable]].copy()
    working[variable] = pd.to_numeric(working[variable], errors="coerce")

    valid_mask = working[group_col].notna() & working[variable].notna() & np.isfinite(working[variable])
    n_included = int(valid_mask.sum())
    n_excluded = n_total - n_included

    if n_excluded > 0 and not allow_missing:
        raise ValueError(
            f"Detected {n_excluded} observation(s) with missing or non-finite values in "
            f"'{variable}' or '{group_col}'. Pass allow_missing=True to explicitly exclude "
            "them and log the exclusion count."
        )

    clean = working.loc[valid_mask].copy()
    clean[group_col] = clean[group_col].astype(str)

    if clean[group_col].nunique() < 2:
        raise ValueError("At least two groups with valid observations are required.")

    warnings: list[str] = []
    if n_excluded > 0:
        warnings.append(
            f"Explicitly excluded {n_excluded} of {n_total} observation(s) due to missing/non-finite values."
        )
    if not independent_replicates_confirmed:
        warnings.append(INDEPENDENCE_WARNING)

    return clean, n_total, n_included, n_excluded, warnings


def _contextualize_variance_effect(value: float, metric_name: str) -> str:
    """Contextual statistical magnitude label (never universal biological meaning)."""
    if value < 0.01:
        label = "negligible"
    elif value < 0.06:
        label = "small"
    elif value < 0.14:
        label = "medium"
    else:
        label = "large"
    return f"{label} statistical effect ({metric_name}={value:.4f}). {EFFECT_SIZE_CONTEXT_NOTE}"


def check_parametric_assumptions(
    df: pd.DataFrame,
    variable: str,
    group_col: str,
    allow_missing: bool = False,
    independent_replicates_confirmed: bool = False,
) -> AssumptionDiagnosticsResult:
    """Run per-group Shapiro-Wilk, median-centered Levene's test, and compute model residuals."""
    clean, n_total, n_included, n_excluded, warnings = _prepare_grouped_data(
        df, variable, group_col, allow_missing, independent_replicates_confirmed
    )

    shapiro_rows: list[dict[str, Any]] = []
    group_arrays: list[np.ndarray] = []

    for group_name, grp in clean.groupby(group_col, sort=False):
        vals = grp[variable].to_numpy(dtype=float)
        group_arrays.append(vals)
        n_g = len(vals)
        if n_g < 3:
            shapiro_rows.append({
                "group": group_name, "n": n_g, "w_stat": np.nan, "p_value": np.nan,
                "note": "n < 3: Shapiro-Wilk requires at least 3 observations.",
            })
        elif np.ptp(vals) == 0.0:
            shapiro_rows.append({
                "group": group_name, "n": n_g, "w_stat": np.nan, "p_value": np.nan,
                "note": "Zero variance within group: Shapiro-Wilk undefined.",
            })
        else:
            w_stat, p_val = stats.shapiro(vals)
            shapiro_rows.append({
                "group": group_name, "n": n_g, "w_stat": float(w_stat), "p_value": float(p_val),
                "note": "Computed; interpret alongside Q-Q plot.",
            })

    # Guard against degenerate zero within-group variance of absolute deviations
    abs_devs = [np.abs(arr - np.median(arr)) for arr in group_arrays]
    within_dev_ss = sum(float(np.sum((d - np.mean(d)) ** 2)) for d in abs_devs)
    if within_dev_ss == 0.0:
        levene_stat, levene_p = np.nan, np.nan
        warnings.append(
            "Levene's test undefined: zero within-group variance in absolute deviations from group medians."
        )
    else:
        levene_stat, levene_p = stats.levene(*group_arrays, center="median")
        levene_stat, levene_p = float(levene_stat), float(levene_p)

    fitted = clean.groupby(group_col)[variable].transform("mean").to_numpy(dtype=float)
    residuals = clean[variable].to_numpy(dtype=float) - fitted

    return AssumptionDiagnosticsResult(
        variable=variable,
        group_col=group_col,
        n_total=n_total,
        n_included=n_included,
        n_excluded=n_excluded,
        shapiro_by_group=pd.DataFrame(shapiro_rows),
        levene_stat=levene_stat,
        levene_p=levene_p,
        levene_center="median",
        residuals=residuals,
        fitted_values=fitted,
        warnings=warnings,
    )


def _compute_anova_components(
    clean: pd.DataFrame, variable: str, group_col: str
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute fitted values, residuals, eta^2, and omega^2."""
    grand_mean = float(clean[variable].mean())
    fitted = clean.groupby(group_col)[variable].transform("mean").to_numpy(dtype=float)
    observed = clean[variable].to_numpy(dtype=float)
    residuals = observed - fitted

    k = int(clean[group_col].nunique())
    n_included = len(clean)
    ss_between = float(np.sum((fitted - grand_mean) ** 2))
    ss_within = float(np.sum(residuals ** 2))
    ss_total = ss_between + ss_within
    df_between = k - 1
    df_within = n_included - k
    ms_within = ss_within / df_within

    eta_sq = ss_between / ss_total if ss_total > 0 else 0.0
    omega_sq = max(0.0, (ss_between - df_between * ms_within) / (ss_total + ms_within)) if ss_total > 0 else 0.0
    return fitted, residuals, float(eta_sq), float(omega_sq)


def run_oneway_anova(
    df: pd.DataFrame,
    variable: str,
    group_col: str,
    alpha: float = 0.05,
    allow_missing: bool = False,
    independent_replicates_confirmed: bool = False,
) -> OneWayAnovaResult:
    """Run ordinary one-way ANOVA with exact effect sizes (eta^2, omega^2) and residuals."""
    clean, n_total, n_included, n_excluded, warnings = _prepare_grouped_data(
        df, variable, group_col, allow_missing, independent_replicates_confirmed
    )

    group_arrays = [grp[variable].to_numpy(dtype=float) for _, grp in clean.groupby(group_col, sort=False)]
    group_counts = {str(k): int(len(g)) for k, g in clean.groupby(group_col, sort=False)}
    k = len(group_arrays)
    if n_included <= k:
        raise ValueError("Insufficient observations for one-way ANOVA (need N > number of groups).")

    f_stat, p_val = stats.f_oneway(*group_arrays)
    fitted, residuals, eta_sq, omega_sq = _compute_anova_components(clean, variable, group_col)

    return OneWayAnovaResult(
        test_name="Ordinary One-Way ANOVA",
        variable=variable,
        group_col=group_col,
        null_hypothesis=f"All group means of {variable} are equal across {group_col}.",
        alternative_hypothesis=f"At least one group mean of {variable} differs across {group_col}.",
        f_statistic=float(f_stat),
        df_between=float(k - 1),
        df_within=float(n_included - k),
        p_value=float(p_val),
        alpha=alpha,
        eta_squared=eta_sq,
        omega_squared=omega_sq,
        effect_size_context=_contextualize_variance_effect(omega_sq, "omega^2"),
        n_total=n_total,
        n_included=n_included,
        n_excluded=n_excluded,
        group_counts=group_counts,
        residuals=residuals,
        fitted_values=fitted,
        independent_replicates_confirmed=independent_replicates_confirmed,
        warnings=warnings,
    )


def run_welch_anova(
    df: pd.DataFrame,
    variable: str,
    group_col: str,
    alpha: float = 0.05,
    allow_missing: bool = False,
    independent_replicates_confirmed: bool = False,
) -> OneWayAnovaResult:
    """Run Welch's one-way ANOVA for groups with unequal variances."""
    clean, n_total, n_included, n_excluded, warnings = _prepare_grouped_data(
        df, variable, group_col, allow_missing, independent_replicates_confirmed
    )

    group_counts = {str(k): int(len(g)) for k, g in clean.groupby(group_col, sort=False)}
    if any(n < 2 for n in group_counts.values()):
        raise ValueError("Welch's ANOVA requires at least 2 observations per group.")
    for gname, grp in clean.groupby(group_col, sort=False):
        if float(grp[variable].var(ddof=1)) == 0.0:
            raise ValueError(f"Welch's ANOVA undefined: group '{gname}' has zero variance.")

    welch = anova_oneway(
        data=clean[variable].to_numpy(dtype=float),
        groups=clean[group_col].to_numpy(),
        use_var="unequal",
        welch_correction=True,
    )
    fitted, residuals, eta_sq, omega_sq = _compute_anova_components(clean, variable, group_col)

    return OneWayAnovaResult(
        test_name="Welch's One-Way ANOVA",
        variable=variable,
        group_col=group_col,
        null_hypothesis=f"All group means of {variable} are equal across {group_col} (unequal variances allowed).",
        alternative_hypothesis=f"At least one group mean of {variable} differs across {group_col}.",
        f_statistic=float(welch.statistic),
        df_between=float(welch.df_num),
        df_within=float(welch.df_denom),
        p_value=float(welch.pvalue),
        alpha=alpha,
        eta_squared=eta_sq,
        omega_squared=omega_sq,
        effect_size_context=_contextualize_variance_effect(omega_sq, "omega^2"),
        n_total=n_total,
        n_included=n_included,
        n_excluded=n_excluded,
        group_counts=group_counts,
        residuals=residuals,
        fitted_values=fitted,
        independent_replicates_confirmed=independent_replicates_confirmed,
        warnings=warnings,
    )


def run_tukey_hsd(
    df: pd.DataFrame,
    variable: str,
    group_col: str,
    alpha: float = 0.05,
    allow_missing: bool = False,
    independent_replicates_confirmed: bool = False,
) -> PostHocResult:
    """Run Tukey's Honestly Significant Difference (HSD) pairwise comparisons."""
    clean, n_total, n_included, n_excluded, warnings = _prepare_grouped_data(
        df, variable, group_col, allow_missing, independent_replicates_confirmed
    )

    tukey = pairwise_tukeyhsd(endog=clean[variable], groups=clean[group_col], alpha=alpha)
    raw_table = tukey.summary().data
    comp_df = pd.DataFrame(raw_table[1:], columns=raw_table[0]).rename(columns={
        "meandiff": "mean_diff",
        "p-adj": "p_adj",
        "lower": "ci_lower",
        "upper": "ci_upper",
        "reject": "reject_h0",
    })

    return PostHocResult(
        method="Tukey HSD",
        variable=variable,
        group_col=group_col,
        alpha=alpha,
        comparisons=comp_df,
        n_total=n_total,
        n_included=n_included,
        n_excluded=n_excluded,
        independent_replicates_confirmed=independent_replicates_confirmed,
        warnings=warnings,
    )


def run_games_howell(
    df: pd.DataFrame,
    variable: str,
    group_col: str,
    alpha: float = 0.05,
    allow_missing: bool = False,
    independent_replicates_confirmed: bool = False,
) -> PostHocResult:
    """Run Games-Howell pairwise comparisons for heteroscedastic groups.

    Convention: mean_diff = mean(group2) - mean(group1), matching statsmodels Tukey HSD.
    Uses Welch-Satterthwaite degrees of freedom and scipy.stats.studentized_range.
    """
    clean, n_total, n_included, n_excluded, warnings = _prepare_grouped_data(
        df, variable, group_col, allow_missing, independent_replicates_confirmed
    )

    groups_order = list(dict.fromkeys(clean[group_col].tolist()))
    k = len(groups_order)
    stats_map: dict[str, tuple[int, float, float]] = {}
    for g in groups_order:
        vals = clean.loc[clean[group_col] == g, variable].to_numpy(dtype=float)
        if len(vals) < 2:
            raise ValueError(f"Games-Howell requires at least 2 observations in group '{g}'.")
        stats_map[g] = (len(vals), float(np.mean(vals)), float(np.var(vals, ddof=1)))

    rows: list[dict[str, Any]] = []
    for g1, g2 in combinations(groups_order, 2):
        n1, m1, v1 = stats_map[g1]
        n2, m2, v2 = stats_map[g2]
        mean_diff = m2 - m1
        v1_n1 = v1 / n1
        v2_n2 = v2 / n2
        se_sq = v1_n1 + v2_n2

        if se_sq == 0.0:
            rows.append({
                "group1": g1, "group2": g2, "mean_diff": mean_diff, "se": 0.0,
                "df": np.nan, "q_stat": np.nan, "ci_lower": mean_diff, "ci_upper": mean_diff,
                "p_adj": np.nan, "reject_h0": False,
            })
            continue

        se = float(np.sqrt(se_sq))
        df_ws = float((se_sq ** 2) / ((v1_n1 ** 2) / (n1 - 1) + (v2_n2 ** 2) / (n2 - 1)))
        q_stat = float(np.sqrt(2.0) * abs(mean_diff) / se)
        p_adj = float(stats.studentized_range.sf(q_stat, k, df_ws))
        q_crit = float(stats.studentized_range.ppf(1.0 - alpha, k, df_ws))
        margin = (q_crit / np.sqrt(2.0)) * se

        rows.append({
            "group1": g1,
            "group2": g2,
            "mean_diff": mean_diff,
            "se": se,
            "df": df_ws,
            "q_stat": q_stat,
            "ci_lower": mean_diff - margin,
            "ci_upper": mean_diff + margin,
            "p_adj": p_adj,
            "reject_h0": bool(p_adj < alpha),
        })

    return PostHocResult(
        method="Games-Howell",
        variable=variable,
        group_col=group_col,
        alpha=alpha,
        comparisons=pd.DataFrame(rows),
        n_total=n_total,
        n_included=n_included,
        n_excluded=n_excluded,
        independent_replicates_confirmed=independent_replicates_confirmed,
        warnings=warnings,
    )


def run_kruskal_wallis(
    df: pd.DataFrame,
    variable: str,
    group_col: str,
    alpha: float = 0.05,
    allow_missing: bool = False,
    independent_replicates_confirmed: bool = False,
) -> KruskalWallisResult:
    """Run non-parametric Kruskal-Wallis H-test with epsilon-squared effect size."""
    clean, n_total, n_included, n_excluded, warnings = _prepare_grouped_data(
        df, variable, group_col, allow_missing, independent_replicates_confirmed
    )

    group_arrays = [grp[variable].to_numpy(dtype=float) for _, grp in clean.groupby(group_col, sort=False)]
    group_counts = {str(k): int(len(g)) for k, g in clean.groupby(group_col, sort=False)}
    k = len(group_arrays)

    h_stat, p_val = stats.kruskal(*group_arrays)
    epsilon_sq = float(h_stat / (n_included - 1)) if n_included > 1 else 0.0

    return KruskalWallisResult(
        test_name="Kruskal-Wallis H-Test",
        variable=variable,
        group_col=group_col,
        null_hypothesis=f"The rank distributions of {variable} are identical across {group_col}.",
        alternative_hypothesis=(
            f"At least one group stochastically dominates another in {variable} across {group_col}."
        ),
        h_statistic=float(h_stat),
        df=k - 1,
        p_value=float(p_val),
        alpha=alpha,
        epsilon_squared=epsilon_sq,
        effect_size_context=_contextualize_variance_effect(epsilon_sq, "epsilon^2"),
        n_total=n_total,
        n_included=n_included,
        n_excluded=n_excluded,
        group_counts=group_counts,
        independent_replicates_confirmed=independent_replicates_confirmed,
        warnings=warnings,
    )


def run_pairwise_mannwhitney_holm(
    df: pd.DataFrame,
    variable: str,
    group_col: str,
    alpha: float = 0.05,
    allow_missing: bool = False,
    independent_replicates_confirmed: bool = False,
) -> PostHocResult:
    """Run pairwise two-sided Mann-Whitney U tests with Holm-Bonferroni correction."""
    clean, n_total, n_included, n_excluded, warnings = _prepare_grouped_data(
        df, variable, group_col, allow_missing, independent_replicates_confirmed
    )

    groups_order = list(dict.fromkeys(clean[group_col].tolist()))
    group_data = {
        g: clean.loc[clean[group_col] == g, variable].to_numpy(dtype=float)
        for g in groups_order
    }

    rows: list[dict[str, Any]] = []
    raw_pvals: list[float] = []
    for g1, g2 in combinations(groups_order, 2):
        x1, x2 = group_data[g1], group_data[g2]
        # Compute U for group2 relative to group1 so positive rank-biserial r means group2 > group1
        res = stats.mannwhitneyu(x2, x1, alternative="two-sided")
        u_stat = float(res.statistic)
        p_raw = float(res.pvalue)
        rank_biserial = float((2.0 * u_stat) / (len(x1) * len(x2)) - 1.0)
        raw_pvals.append(p_raw)
        rows.append({
            "group1": g1,
            "group2": g2,
            "u_stat": u_stat,
            "rank_biserial_r": rank_biserial,
            "p_raw": p_raw,
        })

    reject, p_adj, _, _ = multipletests(raw_pvals, alpha=alpha, method="holm")
    for idx, row in enumerate(rows):
        row["p_adj"] = float(p_adj[idx])
        row["reject_h0"] = bool(reject[idx])

    return PostHocResult(
        method="Pairwise Mann-Whitney U (Holm-Bonferroni)",
        variable=variable,
        group_col=group_col,
        alpha=alpha,
        comparisons=pd.DataFrame(rows),
        n_total=n_total,
        n_included=n_included,
        n_excluded=n_excluded,
        independent_replicates_confirmed=independent_replicates_confirmed,
        warnings=warnings,
        interpretation_note=f"{NONPARAMETRIC_DISTRIBUTION_NOTE} {SIGNIFICANCE_DISTINCTION_NOTE}",
    )
