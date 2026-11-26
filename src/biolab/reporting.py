"""Reproducible scientific report generation (Markdown & self-contained HTML).

This module is strictly a presentation layer: it consumes validated outputs from
`data_loader`, `validation`, `preprocessing`, `descriptive`, `statistics`, and
`visualisation` without duplicating statistical calculations or inventing values.
"""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.figure
import pandas as pd
from jinja2 import Environment, select_autoescape

from biolab import __version__ as BIOLAB_VERSION
from biolab.data_loader import DatasetSummary
from biolab.preprocessing import PreprocessingAuditTrail
from biolab.statistics import (
    AssumptionDiagnosticsResult,
    KruskalWallisResult,
    OneWayAnovaResult,
    PostHocResult,
    SIGNIFICANCE_DISTINCTION_NOTE,
)
from biolab.validation import DataQualityReport

SYNTHETIC_BANNER_TEXT = (
    "SYNTHETIC DEMONSTRATION DATA: Results in this report are computed from "
    "programmatically simulated data and do NOT represent actual laboratory "
    "measurements, clinical reference ranges, or biological discoveries."
)

GENERAL_LIMITATIONS_TEXT = (
    "BioLab Analytics is an educational and research-support software toolkit. "
    "It does not replace professional statistical consultation, laboratory quality "
    "assurance, or domain-specific scientific judgement. Observed group differences "
    "or statistical associations do not establish biological causation or clinical utility."
)


@dataclass(frozen=True)
class ReportFigure:
    """Container for a figure and its scientific caption."""

    title: str
    caption: str
    category: str = "Visualisation"
    figure: matplotlib.figure.Figure | None = None
    png_base64: str | None = None


@dataclass(frozen=True)
class AnalysisReportBundle:
    """Validated analysis artifacts to be rendered into Markdown and HTML reports."""

    title: str
    outcome_variable: str | None = None
    group_column: str | None = None
    units: str | None = None
    is_synthetic: bool = False
    dataset_metadata: dict[str, Any] = field(default_factory=dict)
    dataset_summary: DatasetSummary | None = None
    validation_report: DataQualityReport | None = None
    preprocessing_audit: PreprocessingAuditTrail | None = None
    descriptive_stats: pd.DataFrame | None = None
    assumption_diagnostics: AssumptionDiagnosticsResult | None = None
    inferential_result: OneWayAnovaResult | KruskalWallisResult | None = None
    posthoc_result: PostHocResult | None = None
    figures: list[ReportFigure] = field(default_factory=list)
    interpretation_notes: list[str] = field(default_factory=list)


def encode_figure_to_base64(fig: matplotlib.figure.Figure, dpi: int = 200) -> str:
    """Render a Matplotlib figure to an in-memory PNG and return a base64 string."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _format_value(val: Any, decimals: int = 4) -> str:
    """Format numeric and missing/undefined values transparently without fabrication."""
    if val is None:
        return "N/A"
    if isinstance(val, bool):
        return "Yes" if val else "No"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if math.isnan(val):
            return "Undefined"
        if not math.isfinite(val):
            return "Non-finite"
        if abs(val) > 0 and abs(val) < 1e-4:
            return f"{val:.3e}"
        return f"{val:.{decimals}f}"
    if pd.isna(val):
        return "Undefined"
    return str(val)


def _df_to_table_dict(df: pd.DataFrame | None) -> dict[str, Any] | None:
    """Convert a DataFrame into a template-friendly headers + formatted rows dict."""
    if df is None or df.empty:
        return None
    headers = [str(col) for col in df.columns]
    rows = [
        [_format_value(val) for val in row]
        for row in df.itertuples(index=False, name=None)
    ]
    return {"headers": headers, "rows": rows}


def _collect_warnings(bundle: AnalysisReportBundle) -> list[str]:
    """Aggregate unique warnings across validation, assumptions, inferential, and post-hoc outputs."""
    seen: set[str] = set()
    ordered: list[str] = []
    sources = [
        bundle.validation_report,
        bundle.assumption_diagnostics,
        bundle.inferential_result,
        bundle.posthoc_result,
    ]
    for src in sources:
        if src is not None and hasattr(src, "warnings"):
            for w in src.warnings:
                if w not in seen:
                    seen.add(w)
                    ordered.append(w)
    return ordered


def _extract_inferential_rows(
    result: OneWayAnovaResult | KruskalWallisResult | None,
) -> list[tuple[str, str]]:
    """Extract standardized key-value metrics from an inferential result dataclass."""
    if result is None:
        return []
    if isinstance(result, OneWayAnovaResult):
        return [
            ("Test", result.test_name),
            ("Outcome Variable", result.variable),
            ("Grouping Variable", result.group_col),
            ("Null Hypothesis (H0)", result.null_hypothesis),
            ("Alternative Hypothesis (H1)", result.alternative_hypothesis),
            ("F-statistic", _format_value(result.f_statistic)),
            ("Degrees of Freedom (between, within)", f"({_format_value(result.df_between, 2)}, {_format_value(result.df_within, 2)})"),
            ("p-value", _format_value(result.p_value)),
            ("Significance Threshold (alpha)", _format_value(result.alpha, 3)),
            ("Effect Size (eta-squared)", _format_value(result.eta_squared)),
            ("Effect Size (omega-squared)", _format_value(result.omega_squared)),
            ("Effect Size Context", result.effect_size_context),
            ("Observations (Total / Included / Excluded)", f"{result.n_total} / {result.n_included} / {result.n_excluded}"),
            ("Independent Replicates Confirmed", "Yes" if result.independent_replicates_confirmed else "No"),
        ]
    return [
        ("Test", result.test_name),
        ("Outcome Variable", result.variable),
        ("Grouping Variable", result.group_col),
        ("Null Hypothesis (H0)", result.null_hypothesis),
        ("Alternative Hypothesis (H1)", result.alternative_hypothesis),
        ("H-statistic", _format_value(result.h_statistic)),
        ("Degrees of Freedom", str(result.df)),
        ("p-value", _format_value(result.p_value)),
        ("Significance Threshold (alpha)", _format_value(result.alpha, 3)),
        ("Effect Size (epsilon-squared)", _format_value(result.epsilon_squared)),
        ("Effect Size Context", result.effect_size_context),
        ("Observations (Total / Included / Excluded)", f"{result.n_total} / {result.n_included} / {result.n_excluded}"),
        ("Independent Replicates Confirmed", "Yes" if result.independent_replicates_confirmed else "No"),
    ]


def _build_report_context(bundle: AnalysisReportBundle) -> dict[str, Any]:
    """Build a single normalized context shared by both Markdown and HTML templates."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    encoded_figures: list[dict[str, Any]] = []
    for idx, rf in enumerate(bundle.figures, start=1):
        b64 = rf.png_base64
        if b64 is None and rf.figure is not None:
            b64 = encode_figure_to_base64(rf.figure)
        encoded_figures.append({
            "index": idx,
            "title": rf.title,
            "caption": rf.caption,
            "category": rf.category,
            "png_base64": b64,
        })

    group_counts = (
        bundle.inferential_result.group_counts
        if bundle.inferential_result is not None
        else {}
    )

    meta = bundle.dataset_metadata or {}
    is_synthetic = bool(bundle.is_synthetic or meta.get("designation") == "SYNTHETIC")

    audit_records = (
        [
            {
                "step": r.step,
                "rationale": r.rationale,
                "rows_before": r.rows_before,
                "rows_after": r.rows_after,
                "timestamp_utc": r.timestamp_utc,
            }
            for r in bundle.preprocessing_audit.records
        ]
        if bundle.preprocessing_audit is not None
        else []
    )

    return {
        "title": bundle.title,
        "generated_at": generated_at,
        "biolab_version": BIOLAB_VERSION,
        "outcome_variable": bundle.outcome_variable or "Not specified",
        "group_column": bundle.group_column or "Not specified",
        "units": bundle.units or "N/A",
        "is_synthetic": is_synthetic,
        "synthetic_banner": SYNTHETIC_BANNER_TEXT,
        "metadata": meta,
        "dataset_summary": bundle.dataset_summary,
        "group_counts": group_counts,
        "validation_report": bundle.validation_report,
        "warnings": _collect_warnings(bundle),
        "audit_records": audit_records,
        "descriptive_table": _df_to_table_dict(bundle.descriptive_stats),
        "assumptions": bundle.assumption_diagnostics,
        "shapiro_table": (
            _df_to_table_dict(bundle.assumption_diagnostics.shapiro_by_group)
            if bundle.assumption_diagnostics is not None
            else None
        ),
        "levene_stat": (
            _format_value(bundle.assumption_diagnostics.levene_stat)
            if bundle.assumption_diagnostics is not None
            else "N/A"
        ),
        "levene_p": (
            _format_value(bundle.assumption_diagnostics.levene_p)
            if bundle.assumption_diagnostics is not None
            else "N/A"
        ),
        "inferential_rows": _extract_inferential_rows(bundle.inferential_result),
        "inferential_limitations": (
            bundle.inferential_result.limitations
            if bundle.inferential_result is not None
            else SIGNIFICANCE_DISTINCTION_NOTE
        ),
        "posthoc": bundle.posthoc_result,
        "posthoc_table": (
            _df_to_table_dict(bundle.posthoc_result.comparisons)
            if bundle.posthoc_result is not None
            else None
        ),
        "figures": encoded_figures,
        "interpretation_notes": list(bundle.interpretation_notes),
        "significance_note": SIGNIFICANCE_DISTINCTION_NOTE,
        "general_limitations": GENERAL_LIMITATIONS_TEXT,
    }


_MARKDOWN_TEMPLATE = """# {{ title }}

- **Generated:** {{ generated_at }}
- **Toolkit:** BioLab Analytics v{{ biolab_version }}
- **Outcome Variable:** {{ outcome_variable }}{% if units != "N/A" %} ({{ units }}){% endif %}  

- **Grouping Variable:** {{ group_column }}

{% if is_synthetic %}
> **SYNTHETIC DATA NOTICE:** {{ synthetic_banner }}
{% endif %}

## 1. Dataset Provenance & Overview
{% if dataset_summary %}
- **Source:** {{ dataset_summary.source_path }}
- **Dimensions:** {{ dataset_summary.n_rows }} rows x {{ dataset_summary.n_cols }} columns
- **Numerical Variables:** {{ dataset_summary.numerical_columns | join(", ") }}
- **Categorical Variables:** {{ dataset_summary.categorical_columns | join(", ") }}
{% else %}
- Dataset summary not provided.
{% endif %}
{% if metadata %}
- **Designation:** {{ metadata.get("designation", "Not specified") }}
- **Dataset Version:** {{ metadata.get("dataset_version", "N/A") }}
- **Random Seed:** {{ metadata.get("random_seed", "N/A") }}
- **Distribution Model:** {{ metadata.get("distribution_model", "N/A") }}
{% endif %}
{% if group_counts %}

### Experimental Group Sample Sizes
| Experimental Group | Valid Observations (n) |
| :--- | :--- |
{% for grp, cnt in group_counts.items() %}| {{ grp }} | {{ cnt }} |
{% endfor %}{% endif %}

## 2. Data Validation & Warnings
{% if validation_report %}
- **Total Missing Values:** {{ validation_report.total_missing_values }}
- **Exact Duplicate Rows:** {{ validation_report.exact_duplicate_rows }}
- **Duplicate Sample IDs:** {{ validation_report.duplicate_sample_ids | length }}
- **Independent Replicates Confirmed:** {{ "Yes" if validation_report.independent_replicates_confirmed else "No" }}
- **Outlier Policy:** {{ validation_report.outlier_note }}
{% else %}
- Data validation report not provided.
{% endif %}
{% if warnings %}

### Active Warnings
{% for w in warnings %}- {{ w }}
{% endfor %}{% endif %}

## 3. Preprocessing & Exclusion Audit Trail
{% if audit_records %}
| Step | Rationale | Rows Before | Rows After | Timestamp (UTC) |
| :--- | :--- | :--- | :--- | :--- |
{% for r in audit_records %}| {{ r.step }} | {{ r.rationale }} | {{ r.rows_before }} | {{ r.rows_after }} | {{ r.timestamp_utc }} |
{% endfor %}{% else %}
- No explicit preprocessing transformations were applied (raw dataset preserved).
{% endif %}

## 4. Descriptive Statistics
{% if descriptive_table %}
| {{ descriptive_table.headers | join(" | ") }} |
| {% for _ in descriptive_table.headers %}:--- | {% endfor %}
{% for row in descriptive_table.rows %}| {{ row | join(" | ") }} |
{% endfor %}
*Note: `sd` denotes sample standard deviation; `ci_lower` and `ci_upper` denote the confidence interval for the mean (distinct from SD and SE).*
{% else %}
- Descriptive statistics not provided.
{% endif %}

## 5. Parametric Assumption Diagnostics
{% if assumptions %}
- **Levene's Test (center={{ assumptions.levene_center }}):** Statistic = {{ levene_stat }}, p-value = {{ levene_p }}
- **Observations (Total / Included / Excluded):** {{ assumptions.n_total }} / {{ assumptions.n_included }} / {{ assumptions.n_excluded }}
- **Guidance:** {{ assumptions.guidance_note }}
{% if shapiro_table %}

### Shapiro-Wilk Normality Checks by Group
| {{ shapiro_table.headers | join(" | ") }} |
| {% for _ in shapiro_table.headers %}:--- | {% endfor %}
{% for row in shapiro_table.rows %}| {{ row | join(" | ") }} |
{% endfor %}{% endif %}{% else %}
- Parametric assumption diagnostics not provided.
{% endif %}

## 6. Inferential Statistical Results
{% if inferential_rows %}
| Metric | Value |
| :--- | :--- |
{% for k, v in inferential_rows %}| {{ k }} | {{ v }} |
{% endfor %}{% else %}
- Inferential statistical analysis not provided.
{% endif %}

## 7. Post-Hoc Pairwise Comparisons
{% if posthoc and posthoc_table %}
- **Method:** {{ posthoc.method }} (alpha = {{ posthoc.alpha }})
- **Observations (Total / Included / Excluded):** {{ posthoc.n_total }} / {{ posthoc.n_included }} / {{ posthoc.n_excluded }}

| {{ posthoc_table.headers | join(" | ") }} |
| {% for _ in posthoc_table.headers %}:--- | {% endfor %}
{% for row in posthoc_table.rows %}| {{ row | join(" | ") }} |
{% endfor %}
*Note: {{ posthoc.interpretation_note }}*
{% else %}
- Post-hoc comparisons not provided or not applicable.
{% endif %}

## 8. Visualisations
{% if figures %}
{% for fig in figures %}
### Figure {{ fig.index }}: [{{ fig.category }}] {{ fig.title }}
- **Caption:** {{ fig.caption }}
- **Embedded in HTML:** {{ "Yes (base64 PNG)" if fig.png_base64 else "Not attached" }}
{% endfor %}{% else %}
- No figures attached.
{% endif %}

## 9. Interpretation & Statistical Limitations
{% if interpretation_notes %}
{% for note in interpretation_notes %}- {{ note }}
{% endfor %}{% endif %}
- **Statistical vs. Biological Significance:** {{ significance_note }}
- **Inferential Limitations:** {{ inferential_limitations }}
- **General Disclaimer:** {{ general_limitations }}
"""


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{{ title }} — BioLab Analytics</title>
  <style>
    :root {
      --bg: #f8f9fb;
      --card: #ffffff;
      --ink: #1b2430;
      --muted: #526071;
      --accent: #1f4e79;
      --border: #dce2ea;
      --warn-bg: #fff8e6;
      --warn-border: #d99b26;
      --syn-bg: #eef4fb;
      --syn-border: #2b5c8f;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 1.5rem 1rem 3rem;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      color: var(--ink);
      background: var(--bg);
      line-height: 1.55;
    }
    .container { max-width: 1020px; margin: 0 auto; }
    header, section, footer {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 1.25rem 1.5rem;
      margin-bottom: 1.25rem;
    }
    header { border-top: 4px solid var(--accent); }
    h1 { margin: 0 0 0.5rem; font-size: 1.65rem; color: var(--accent); }
    h2 { margin: 0 0 0.75rem; font-size: 1.2rem; color: var(--accent); border-bottom: 1px solid var(--border); padding-bottom: 0.35rem; }
    h3 { margin: 1rem 0 0.5rem; font-size: 1rem; color: var(--ink); }
    .meta-grid { display: flex; flex-wrap: wrap; gap: 0.75rem 1.5rem; font-size: 0.9rem; color: var(--muted); }
    .banner {
      padding: 0.85rem 1rem;
      border-radius: 6px;
      margin-bottom: 1.25rem;
      font-size: 0.92rem;
    }
    .banner-synthetic { background: var(--syn-bg); border-left: 4px solid var(--syn-border); }
    .banner-warning { background: var(--warn-bg); border-left: 4px solid var(--warn-border); }
    .table-wrap { overflow-x: auto; margin: 0.75rem 0; }
    table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
    th, td { border: 1px solid var(--border); padding: 0.45rem 0.6rem; text-align: left; }
    th { background: #f1f4f8; font-weight: 600; }
    tr:nth-child(even) td { background: #fafbfd; }
    figure { margin: 1.25rem 0; text-align: center; }
    figure img { max-width: 100%; height: auto; border: 1px solid var(--border); border-radius: 4px; }
    figcaption { margin-top: 0.5rem; font-size: 0.86rem; color: var(--muted); text-align: left; }
    .note { font-size: 0.88rem; color: var(--muted); }
    ul { padding-left: 1.25rem; }
    footer { font-size: 0.85rem; color: var(--muted); }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>{{ title }}</h1>
      <div class="meta-grid">
        <span><strong>Generated:</strong> {{ generated_at }}</span>
        <span><strong>Toolkit:</strong> BioLab Analytics v{{ biolab_version }}</span>
        <span><strong>Outcome:</strong> {{ outcome_variable }}{% if units != "N/A" %} ({{ units }}){% endif %}</span>
        <span><strong>Grouping:</strong> {{ group_column }}</span>
      </div>
    </header>

    {% if is_synthetic %}
    <div class="banner banner-synthetic" role="note">
      <strong>SYNTHETIC DATA NOTICE:</strong> {{ synthetic_banner }}
    </div>
    {% endif %}

    <main>
      <section>
        <h2>1. Dataset Provenance &amp; Overview</h2>
        {% if dataset_summary %}
        <ul>
          <li><strong>Source:</strong> {{ dataset_summary.source_path }}</li>
          <li><strong>Dimensions:</strong> {{ dataset_summary.n_rows }} rows &times; {{ dataset_summary.n_cols }} columns</li>
          <li><strong>Numerical Variables:</strong> {{ dataset_summary.numerical_columns | join(", ") }}</li>
          <li><strong>Categorical Variables:</strong> {{ dataset_summary.categorical_columns | join(", ") }}</li>
        </ul>
        {% else %}
        <p class="note">Dataset summary not provided.</p>
        {% endif %}
        {% if metadata %}
        <ul>
          <li><strong>Designation:</strong> {{ metadata.get("designation", "Not specified") }}</li>
          <li><strong>Dataset Version:</strong> {{ metadata.get("dataset_version", "N/A") }}</li>
          <li><strong>Random Seed:</strong> {{ metadata.get("random_seed", "N/A") }}</li>
          <li><strong>Distribution Model:</strong> {{ metadata.get("distribution_model", "N/A") }}</li>
        </ul>
        {% endif %}
        {% if group_counts %}
        <h3>Experimental Group Sample Sizes</h3>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Experimental Group</th><th>Valid Observations (n)</th></tr></thead>
            <tbody>
              {% for grp, cnt in group_counts.items() %}
              <tr><td>{{ grp }}</td><td>{{ cnt }}</td></tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
        {% endif %}
      </section>

      <section>
        <h2>2. Data Validation &amp; Warnings</h2>
        {% if validation_report %}
        <ul>
          <li><strong>Total Missing Values:</strong> {{ validation_report.total_missing_values }}</li>
          <li><strong>Exact Duplicate Rows:</strong> {{ validation_report.exact_duplicate_rows }}</li>
          <li><strong>Duplicate Sample IDs:</strong> {{ validation_report.duplicate_sample_ids | length }}</li>
          <li><strong>Independent Replicates Confirmed:</strong> {{ "Yes" if validation_report.independent_replicates_confirmed else "No" }}</li>
          <li><strong>Outlier Policy:</strong> {{ validation_report.outlier_note }}</li>
        </ul>
        {% else %}
        <p class="note">Data validation report not provided.</p>
        {% endif %}
        {% if warnings %}
        <div class="banner banner-warning">
          <strong>Active Warnings:</strong>
          <ul>
            {% for w in warnings %}<li>{{ w }}</li>{% endfor %}
          </ul>
        </div>
        {% endif %}
      </section>

      <section>
        <h2>3. Preprocessing &amp; Exclusion Audit Trail</h2>
        {% if audit_records %}
        <div class="table-wrap">
          <table>
            <thead><tr><th>Step</th><th>Rationale</th><th>Rows Before</th><th>Rows After</th><th>Timestamp (UTC)</th></tr></thead>
            <tbody>
              {% for r in audit_records %}
              <tr><td>{{ r.step }}</td><td>{{ r.rationale }}</td><td>{{ r.rows_before }}</td><td>{{ r.rows_after }}</td><td>{{ r.timestamp_utc }}</td></tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
        {% else %}
        <p class="note">No explicit preprocessing transformations were applied (raw dataset preserved).</p>
        {% endif %}
      </section>

      <section>
        <h2>4. Descriptive Statistics</h2>
        {% if descriptive_table %}
        <div class="table-wrap">
          <table>
            <thead><tr>{% for h in descriptive_table.headers %}<th>{{ h }}</th>{% endfor %}</tr></thead>
            <tbody>
              {% for row in descriptive_table.rows %}
              <tr>{% for cell in row %}<td>{{ cell }}</td>{% endfor %}</tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
        <p class="note">Note: <code>sd</code> denotes sample standard deviation; <code>ci_lower</code> and <code>ci_upper</code> denote the confidence interval for the mean (distinct from SD and SE).</p>
        {% else %}
        <p class="note">Descriptive statistics not provided.</p>
        {% endif %}
      </section>

      <section>
        <h2>5. Parametric Assumption Diagnostics</h2>
        {% if assumptions %}
        <ul>
          <li><strong>Levene's Test (center={{ assumptions.levene_center }}):</strong> Statistic = {{ levene_stat }}, p-value = {{ levene_p }}</li>
          <li><strong>Observations (Total / Included / Excluded):</strong> {{ assumptions.n_total }} / {{ assumptions.n_included }} / {{ assumptions.n_excluded }}</li>
          <li><strong>Guidance:</strong> {{ assumptions.guidance_note }}</li>
        </ul>
        {% if shapiro_table %}
        <h3>Shapiro-Wilk Normality Checks by Group</h3>
        <div class="table-wrap">
          <table>
            <thead><tr>{% for h in shapiro_table.headers %}<th>{{ h }}</th>{% endfor %}</tr></thead>
            <tbody>
              {% for row in shapiro_table.rows %}
              <tr>{% for cell in row %}<td>{{ cell }}</td>{% endfor %}</tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
        {% endif %}
        {% else %}
        <p class="note">Parametric assumption diagnostics not provided.</p>
        {% endif %}
      </section>

      <section>
        <h2>6. Inferential Statistical Results</h2>
        {% if inferential_rows %}
        <div class="table-wrap">
          <table>
            <thead><tr><th>Metric</th><th>Value</th></tr></thead>
            <tbody>
              {% for k, v in inferential_rows %}
              <tr><td><strong>{{ k }}</strong></td><td>{{ v }}</td></tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
        {% else %}
        <p class="note">Inferential statistical analysis not provided.</p>
        {% endif %}
      </section>

      <section>
        <h2>7. Post-Hoc Pairwise Comparisons</h2>
        {% if posthoc and posthoc_table %}
        <p><strong>Method:</strong> {{ posthoc.method }} (&alpha; = {{ posthoc.alpha }}) | <strong>Observations (Total / Included / Excluded):</strong> {{ posthoc.n_total }} / {{ posthoc.n_included }} / {{ posthoc.n_excluded }}</p>
        <div class="table-wrap">
          <table>
            <thead><tr>{% for h in posthoc_table.headers %}<th>{{ h }}</th>{% endfor %}</tr></thead>
            <tbody>
              {% for row in posthoc_table.rows %}
              <tr>{% for cell in row %}<td>{{ cell }}</td>{% endfor %}</tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
        <p class="note">{{ posthoc.interpretation_note }}</p>
        {% else %}
        <p class="note">Post-hoc comparisons not provided or not applicable.</p>
        {% endif %}
      </section>

      <section>
        <h2>8. Visualisations</h2>
        {% if figures %}
          {% for fig in figures %}
          <figure>
            <h3>Figure {{ fig.index }}: [{{ fig.category }}] {{ fig.title }}</h3>
            {% if fig.png_base64 %}
            <img src="data:image/png;base64,{{ fig.png_base64 }}" alt="{{ fig.title }}">
            {% else %}
            <p class="note">Image data not attached.</p>
            {% endif %}
            <figcaption>{{ fig.caption }}</figcaption>
          </figure>
          {% endfor %}
        {% else %}
        <p class="note">No figures attached.</p>
        {% endif %}
      </section>

      <section>
        <h2>9. Interpretation &amp; Statistical Limitations</h2>
        <ul>
          {% for note in interpretation_notes %}<li>{{ note }}</li>{% endfor %}
          <li><strong>Statistical vs. Biological Significance:</strong> {{ significance_note }}</li>
          <li><strong>Inferential Limitations:</strong> {{ inferential_limitations }}</li>
        </ul>
      </section>
    </main>

    <footer>
      <strong>Disclaimer:</strong> {{ general_limitations }}
    </footer>
  </div>
</body>
</html>
"""


def render_markdown_report(bundle: AnalysisReportBundle) -> str:
    """Render an AnalysisReportBundle as a structured Markdown scientific report."""
    env = Environment(autoescape=False, trim_blocks=True, lstrip_blocks=True)
    template = env.from_string(_MARKDOWN_TEMPLATE)
    return template.render(**_build_report_context(bundle))


def render_html_report(bundle: AnalysisReportBundle) -> str:
    """Render an AnalysisReportBundle as a self-contained, browser-ready HTML document."""
    env = Environment(autoescape=select_autoescape(["html", "xml"]), trim_blocks=True, lstrip_blocks=True)
    template = env.from_string(_HTML_TEMPLATE)
    return template.render(**_build_report_context(bundle))


def save_reports(
    bundle: AnalysisReportBundle,
    output_dir: str | Path,
    basename: str = "biolab_report",
) -> dict[str, Path]:
    """Generate and save both Markdown (.md) and self-contained HTML (.html) reports."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    md_path = out_path / f"{basename}.md"
    html_path = out_path / f"{basename}.html"

    md_path.write_text(render_markdown_report(bundle), encoding="utf-8")
    html_path.write_text(render_html_report(bundle), encoding="utf-8")

    return {"markdown": md_path, "html": html_path}
