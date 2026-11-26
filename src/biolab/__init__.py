"""BioLab Analytics: A reproducible toolkit for experimental biology data analysis."""

from importlib import import_module
from typing import Any

__version__ = "0.1.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DEFAULT_GENERATION_PARAMS": ("biolab.synthetic_data", "DEFAULT_GENERATION_PARAMS"),
    "EXPERIMENTAL_GROUPS": ("biolab.synthetic_data", "EXPERIMENTAL_GROUPS"),
    "MARKER_UNITS": ("biolab.synthetic_data", "MARKER_UNITS"),
    "generate_synthetic_dataset": ("biolab.synthetic_data", "generate_synthetic_dataset"),
    "save_synthetic_dataset": ("biolab.synthetic_data", "save_synthetic_dataset"),
    "DatasetSummary": ("biolab.data_loader", "DatasetSummary"),
    "load_dataset": ("biolab.data_loader", "load_dataset"),
    "inspect_dataset": ("biolab.data_loader", "inspect_dataset"),
    "DataQualityReport": ("biolab.validation", "DataQualityReport"),
    "validate_dataset": ("biolab.validation", "validate_dataset"),
    "PreprocessingAuditTrail": ("biolab.preprocessing", "PreprocessingAuditTrail"),
    "standardize_group_labels": ("biolab.preprocessing", "standardize_group_labels"),
    "drop_exact_duplicates": ("biolab.preprocessing", "drop_exact_duplicates"),
    "handle_missing_values": ("biolab.preprocessing", "handle_missing_values"),
    "GroupOutlierReport": ("biolab.descriptive", "GroupOutlierReport"),
    "CorrelationResult": ("biolab.descriptive", "CorrelationResult"),
    "compute_descriptive_stats": ("biolab.descriptive", "compute_descriptive_stats"),
    "detect_group_outliers": ("biolab.descriptive", "detect_group_outliers"),
    "compute_correlation_matrix": ("biolab.descriptive", "compute_correlation_matrix"),
    "summarize_missing_data": ("biolab.descriptive", "summarize_missing_data"),
    "export_eda_summary": ("biolab.descriptive", "export_eda_summary"),
    "save_figure": ("biolab.visualisation", "save_figure"),
    "plot_distribution_histogram": ("biolab.visualisation", "plot_distribution_histogram"),
    "plot_group_comparison": ("biolab.visualisation", "plot_group_comparison"),
    "plot_correlation_heatmap": ("biolab.visualisation", "plot_correlation_heatmap"),
    "plot_missing_data": ("biolab.visualisation", "plot_missing_data"),
    "plot_qq_residuals": ("biolab.visualisation", "plot_qq_residuals"),
    "plot_residuals_vs_fitted": ("biolab.visualisation", "plot_residuals_vs_fitted"),
    "plot_parametric_diagnostics": ("biolab.visualisation", "plot_parametric_diagnostics"),
    "plot_mean_ci_comparison": ("biolab.visualisation", "plot_mean_ci_comparison"),
    "AssumptionDiagnosticsResult": ("biolab.statistics", "AssumptionDiagnosticsResult"),
    "OneWayAnovaResult": ("biolab.statistics", "OneWayAnovaResult"),
    "KruskalWallisResult": ("biolab.statistics", "KruskalWallisResult"),
    "PostHocResult": ("biolab.statistics", "PostHocResult"),
    "check_parametric_assumptions": ("biolab.statistics", "check_parametric_assumptions"),
    "run_oneway_anova": ("biolab.statistics", "run_oneway_anova"),
    "run_welch_anova": ("biolab.statistics", "run_welch_anova"),
    "run_tukey_hsd": ("biolab.statistics", "run_tukey_hsd"),
    "run_games_howell": ("biolab.statistics", "run_games_howell"),
    "run_kruskal_wallis": ("biolab.statistics", "run_kruskal_wallis"),
    "run_pairwise_mannwhitney_holm": ("biolab.statistics", "run_pairwise_mannwhitney_holm"),
    "ReportFigure": ("biolab.reporting", "ReportFigure"),
    "AnalysisReportBundle": ("biolab.reporting", "AnalysisReportBundle"),
    "encode_figure_to_base64": ("biolab.reporting", "encode_figure_to_base64"),
    "render_markdown_report": ("biolab.reporting", "render_markdown_report"),
    "render_html_report": ("biolab.reporting", "render_html_report"),
    "save_reports": ("biolab.reporting", "save_reports"),
}

__all__ = ["__version__", *_LAZY_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module 'biolab' has no attribute {name!r}")
