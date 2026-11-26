"""Publication-style scientific visualisations and residual diagnostics for BioLab Analytics.

Exploratory plots are labelled [Exploratory]; inferential and diagnostic plots are
labelled [Inferential] or [Diagnostic] to keep descriptive and confirmatory
visualisations clearly distinguishable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from biolab.descriptive import CorrelationResult
from biolab.statistics import (
    AssumptionDiagnosticsResult,
    OneWayAnovaResult,
    PostHocResult,
)

sns.set_theme(style="whitegrid", context="notebook")

SUPPORTED_EXPORT_FORMATS = {"png", "pdf", "svg"}
STAR_THRESHOLD_LEGEND = "Adjusted p-value thresholds: * p < 0.05, ** p < 0.01, *** p < 0.001"
BIO_SIGNIFICANCE_FOOTNOTE = (
    "Statistical significance reflects evidence against H0 under model assumptions; "
    "it does NOT establish biological or clinical importance."
)


def _axis_label(variable: str, units: str | None) -> str:
    return f"{variable} ({units})" if units else variable


def _apply_synthetic_note(fig: plt.Figure, is_synthetic: bool) -> None:
    if is_synthetic:
        fig.text(
            0.99,
            0.01,
            "SYNTHETIC DEMONSTRATION DATA — Not actual laboratory measurements",
            ha="right",
            va="bottom",
            fontsize=8,
            style="italic",
            color="#555555",
        )


def _p_to_stars(p_adj: float) -> str:
    if p_adj < 0.001:
        return "***"
    if p_adj < 0.01:
        return "**"
    if p_adj < 0.05:
        return "*"
    return "ns"


def save_figure(
    fig: plt.Figure,
    output_path: str | Path,
    formats: Sequence[str] = ("png", "pdf", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Export a Matplotlib figure to high-resolution PNG, PDF, and/or SVG."""
    base = Path(output_path)
    base.parent.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for fmt in formats:
        fmt_clean = fmt.lower().lstrip(".")
        if fmt_clean not in SUPPORTED_EXPORT_FORMATS:
            raise ValueError(
                f"Unsupported export format '{fmt}'. Supported: {sorted(SUPPORTED_EXPORT_FORMATS)}."
            )
        target = base.with_suffix(f".{fmt_clean}")
        save_kwargs = {"bbox_inches": "tight"}
        if fmt_clean == "png":
            save_kwargs["dpi"] = dpi
        fig.savefig(target, **save_kwargs)
        saved_paths.append(target)
    return saved_paths


# ---------------------------------------------------------------------------
# Phase 4: Exploratory Visualisations
# ---------------------------------------------------------------------------

def plot_distribution_histogram(
    df: pd.DataFrame,
    variable: str,
    units: str | None = None,
    group_col: str | None = None,
    bins: int = 15,
    is_synthetic: bool = False,
) -> plt.Figure:
    """[Exploratory] Plot a histogram (with KDE when variance > 0) for a numerical biomarker."""
    if variable not in df.columns:
        raise ValueError(f"Variable '{variable}' not found in DataFrame.")

    valid = pd.to_numeric(df[variable], errors="coerce").dropna()
    use_kde = len(valid) >= 2 and valid.nunique() > 1

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    if group_col and group_col in df.columns:
        sns.histplot(
            data=df,
            x=variable,
            hue=group_col,
            bins=bins,
            kde=use_kde,
            alpha=0.45,
            ax=ax,
        )
    else:
        sns.histplot(valid, bins=bins, kde=use_kde, color="#2b5c8f", alpha=0.75, ax=ax)

    ax.set_title(f"[Exploratory] Distribution of {variable}", fontsize=12, fontweight="bold")
    ax.set_xlabel(_axis_label(variable, units))
    ax.set_ylabel("Count")
    _apply_synthetic_note(fig, is_synthetic)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    return fig


def plot_group_comparison(
    df: pd.DataFrame,
    variable: str,
    group_col: str,
    kind: str = "box",
    units: str | None = None,
    show_points: bool = True,
    is_synthetic: bool = False,
) -> plt.Figure:
    """[Exploratory] Plot group distributions using boxplot or violin plot with raw points."""
    if kind not in {"box", "violin"}:
        raise ValueError("kind must be 'box' or 'violin'.")
    for col in (variable, group_col):
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in DataFrame.")

    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    if kind == "box":
        sns.boxplot(
            data=df,
            x=group_col,
            y=variable,
            color="#d9e4f1",
            showfliers=not show_points,
            width=0.55,
            ax=ax,
        )
    else:
        sns.violinplot(
            data=df,
            x=group_col,
            y=variable,
            color="#d9e4f1",
            inner="quartile",
            cut=0,
            ax=ax,
        )

    if show_points:
        sns.stripplot(
            data=df,
            x=group_col,
            y=variable,
            color="#1f3b5c",
            size=5,
            alpha=0.8,
            jitter=0.15,
            ax=ax,
        )

    ax.set_title(
        f"[Exploratory] {variable} by {group_col} ({kind.title()} Plot)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel(group_col.replace("_", " ").title())
    ax.set_ylabel(_axis_label(variable, units))
    ax.tick_params(axis="x", rotation=25)
    _apply_synthetic_note(fig, is_synthetic)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    return fig


def plot_correlation_heatmap(
    corr_result: CorrelationResult,
    is_synthetic: bool = False,
) -> plt.Figure:
    """[Exploratory] Plot an annotated exploratory correlation matrix heatmap."""
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    sns.heatmap(
        corr_result.matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": f"{corr_result.method.title()} r"},
        ax=ax,
    )
    ax.set_title(
        f"[Exploratory] Biomarker Correlation ({corr_result.method.title()})",
        fontsize=12,
        fontweight="bold",
    )
    fig.text(
        0.01,
        0.01,
        "Exploratory association only — correlation does not imply biological causation.",
        ha="left",
        va="bottom",
        fontsize=8,
        color="#444444",
    )
    _apply_synthetic_note(fig, is_synthetic)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    return fig


def plot_missing_data(missing_df: pd.DataFrame) -> plt.Figure:
    """[Exploratory] Visualize per-column missing-data counts."""
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    if missing_df["n_missing"].sum() == 0:
        ax.text(
            0.5,
            0.5,
            "No missing values detected across all columns.",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="#2e6b3e",
        )
        ax.set_axis_off()
    else:
        plot_df = missing_df.sort_values("n_missing", ascending=True)
        ax.barh(plot_df["column"], plot_df["n_missing"], color="#b84a4a")
        ax.set_xlabel("Missing Observation Count")
        ax.set_ylabel("Column")
        ax.set_title("[Exploratory] Missing Data Summary by Column", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Phase 6: Parametric Residual Diagnostics & Inferential Group Comparisons
# ---------------------------------------------------------------------------

def _draw_qq_on_ax(ax: plt.Axes, residuals: np.ndarray, title: str) -> None:
    finite = residuals[np.isfinite(residuals)]
    if len(finite) < 3 or np.ptp(finite) == 0.0:
        ax.text(
            0.5,
            0.5,
            "Q-Q plot unavailable:\ninsufficient or zero-variance residuals.",
            ha="center",
            va="center",
            fontsize=10,
            color="#666666",
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Theoretical Normal Quantiles")
        ax.set_ylabel("Observed Residuals")
        return

    (osm, osr), (slope, intercept, _) = stats.probplot(finite, dist="norm")
    ax.scatter(osm, osr, color="#1f4e79", alpha=0.8, edgecolors="white", linewidth=0.5, s=36)
    x_line = np.array([np.min(osm), np.max(osm)])
    ax.plot(x_line, slope * x_line + intercept, color="#b84a4a", linestyle="--", linewidth=1.5)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Theoretical Normal Quantiles")
    ax.set_ylabel("Model Residuals")


def _draw_resid_vs_fitted_on_ax(
    ax: plt.Axes, fitted: np.ndarray, residuals: np.ndarray, title: str
) -> None:
    mask = np.isfinite(fitted) & np.isfinite(residuals)
    if mask.sum() < 2:
        ax.text(
            0.5,
            0.5,
            "Residuals vs. Fitted unavailable:\ninsufficient finite observations.",
            ha="center",
            va="center",
            fontsize=10,
            color="#666666",
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        return

    ax.scatter(
        fitted[mask],
        residuals[mask],
        color="#2b5c8f",
        alpha=0.8,
        edgecolors="white",
        linewidth=0.5,
        s=36,
    )
    ax.axhline(0.0, color="#b84a4a", linestyle="--", linewidth=1.3)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Fitted Group Mean")
    ax.set_ylabel("Model Residuals")


def plot_qq_residuals(
    residuals: np.ndarray,
    variable: str = "Outcome",
    is_synthetic: bool = False,
) -> plt.Figure:
    """[Diagnostic] Plot a Normal Q-Q plot of parametric model residuals."""
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    _draw_qq_on_ax(ax, np.asarray(residuals, dtype=float), f"[Diagnostic] Normal Q-Q Plot ({variable})")
    _apply_synthetic_note(fig, is_synthetic)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    return fig


def plot_residuals_vs_fitted(
    fitted_values: np.ndarray,
    residuals: np.ndarray,
    variable: str = "Outcome",
    is_synthetic: bool = False,
) -> plt.Figure:
    """[Diagnostic] Plot model residuals against fitted group means to check homoscedasticity."""
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    _draw_resid_vs_fitted_on_ax(
        ax,
        np.asarray(fitted_values, dtype=float),
        np.asarray(residuals, dtype=float),
        f"[Diagnostic] Residuals vs. Fitted ({variable})",
    )
    _apply_synthetic_note(fig, is_synthetic)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    return fig


def plot_parametric_diagnostics(
    result: AssumptionDiagnosticsResult | OneWayAnovaResult,
    is_synthetic: bool = False,
) -> plt.Figure:
    """[Diagnostic] Two-panel figure: Normal Q-Q plot and Residuals vs. Fitted."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    _draw_qq_on_ax(ax1, result.residuals, f"Normal Q-Q Plot ({result.variable})")
    _draw_resid_vs_fitted_on_ax(
        ax2, result.fitted_values, result.residuals, f"Residuals vs. Fitted ({result.variable})"
    )
    fig.suptitle(
        f"[Diagnostic] Parametric Residual Diagnostics — {result.variable} (n={result.n_included})",
        fontsize=12,
        fontweight="bold",
    )
    _apply_synthetic_note(fig, is_synthetic)
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    return fig


def plot_mean_ci_comparison(
    df: pd.DataFrame,
    variable: str,
    group_col: str,
    units: str | None = None,
    confidence: float = 0.95,
    posthoc: PostHocResult | None = None,
    max_annotations: int = 6,
    is_synthetic: bool = False,
) -> plt.Figure:
    """[Inferential] Plot group means ± 95% CI, individual observations, and post-hoc brackets.

    Error bars strictly represent confidence intervals (never SD or SE).
    Original DataFrame is never mutated.
    """
    for col in (variable, group_col):
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in DataFrame.")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be strictly between 0 and 1.")

    working = df[[group_col, variable]].copy()
    working[variable] = pd.to_numeric(working[variable], errors="coerce")
    valid = working.dropna(subset=[group_col, variable])
    valid = valid[np.isfinite(valid[variable])]
    if valid.empty:
        raise ValueError(f"No valid finite observations found for '{variable}'.")

    groups = list(dict.fromkeys(valid[group_col].astype(str).tolist()))
    group_to_x = {g: idx for idx, g in enumerate(groups)}

    means: list[float] = []
    ci_half_widths: list[float] = []
    counts: list[int] = []

    for g in groups:
        vals = valid.loc[valid[group_col].astype(str) == g, variable].to_numpy(dtype=float)
        n_g = len(vals)
        counts.append(n_g)
        m = float(np.mean(vals))
        means.append(m)
        if n_g >= 2:
            sd = float(np.std(vals, ddof=1))
            if sd > 0.0:
                t_crit = float(stats.t.ppf((1.0 + confidence) / 2.0, df=n_g - 1))
                ci_half_widths.append(t_crit * sd / np.sqrt(n_g))
            else:
                ci_half_widths.append(0.0)
        else:
            ci_half_widths.append(np.nan)

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    rng = np.random.default_rng(0)

    # 1. Individual observations
    for g in groups:
        x_pos = group_to_x[g]
        vals = valid.loc[valid[group_col].astype(str) == g, variable].to_numpy(dtype=float)
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(
            np.full(len(vals), x_pos) + jitter,
            vals,
            color="#5b7fa6",
            alpha=0.65,
            s=30,
            zorder=2,
            label="Individual observations" if x_pos == 0 else None,
        )

    # 2. Group means ± 95% CI (explicitly labelled)
    ci_pct = int(round(confidence * 100))
    for idx, (m, hw) in enumerate(zip(means, ci_half_widths)):
        if np.isfinite(hw):
            ax.errorbar(
                idx,
                m,
                yerr=hw,
                fmt="o",
                color="#142d4c",
                ecolor="#142d4c",
                elinewidth=2.0,
                capsize=5,
                markersize=7,
                zorder=4,
                label=f"Group Mean ± {ci_pct}% CI" if idx == 0 else None,
            )
        else:
            ax.scatter(
                [idx],
                [m],
                color="#142d4c",
                s=49,
                zorder=4,
                label=f"Group Mean (n=1, CI undefined)" if idx == 0 else None,
            )

    # 3. Post-hoc multiplicity-adjusted significance brackets
    y_max = float(valid[variable].max())
    y_min = float(valid[variable].min())
    y_span = max(y_max - y_min, 1.0)
    bracket_step = 0.08 * y_span
    current_y = y_max + 0.06 * y_span
    annotations_drawn = 0

    if posthoc is not None and not posthoc.comparisons.empty:
        sig_df = posthoc.comparisons[posthoc.comparisons["reject_h0"].astype(bool)].copy()
        sig_df = sig_df.sort_values("p_adj", ascending=True).head(max_annotations)

        for _, row in sig_df.iterrows():
            g1, g2 = str(row["group1"]), str(row["group2"])
            if g1 not in group_to_x or g2 not in group_to_x:
                continue
            x1, x2 = sorted([group_to_x[g1], group_to_x[g2]])
            p_adj = float(row["p_adj"])
            stars = _p_to_stars(p_adj)
            p_text = "p_adj < 0.001" if p_adj < 0.001 else f"p_adj = {p_adj:.3f}"
            h = 0.02 * y_span
            ax.plot([x1, x1, x2, x2], [current_y, current_y + h, current_y + h, current_y], color="#222222", lw=1.1)
            ax.text(
                (x1 + x2) / 2.0,
                current_y + h + 0.008 * y_span,
                f"{stars} ({p_text})",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#222222",
            )
            current_y += bracket_step
            annotations_drawn += 1

    if annotations_drawn > 0:
        ax.set_ylim(top=current_y + 0.06 * y_span)

    x_labels = [f"{g}\n(n={n})" for g, n in zip(groups, counts)]
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(x_labels, rotation=20, ha="right")
    ax.set_ylabel(_axis_label(variable, units))
    ax.set_xlabel(group_col.replace("_", " ").title())
    ax.set_title(
        f"[Inferential] {variable} — Group Means ± {ci_pct}% CI with Individual Observations",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)

    caption_parts = [BIO_SIGNIFICANCE_FOOTNOTE]
    if posthoc is not None:
        caption_parts.insert(0, f"Post-hoc: {posthoc.method}. {STAR_THRESHOLD_LEGEND}.")
    fig.text(0.01, 0.01, " ".join(caption_parts), ha="left", va="bottom", fontsize=7.5, color="#444444")
    _apply_synthetic_note(fig, is_synthetic)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    return fig
