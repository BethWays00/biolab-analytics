# BioLab Analytics

A reproducible Python toolkit and interactive Streamlit dashboard for experimental biology data analysis.

> **Synthetic Data & Scope Notice:** All demonstration datasets, figures, and reports included in this repository are generated from **SYNTHETIC** simulated data and do **not** represent real laboratory measurements or biological findings. BioLab Analytics is an educational and research-support toolkit; it is **not** clinically validated and does **not** replace professional biostatistical consultation.

---

## Purpose & Target Users

BioLab Analytics provides a transparent, audit-friendly workflow for undergraduate/graduate researchers, laboratory analysts, and educators analysing single-factor experimental biology datasets (e.g., biochemical markers across control and treatment groups). It enforces explicit statistical safeguards rather than silent data cleaning or automated black-box test selection.

## Verified Capabilities

- **Seeded Synthetic Data Generator (`biolab.synthetic_data`):** Reproducibly simulates 6 experimental groups (`Normal_Control`, `Disease_Model`, `Low_Dose`, `Medium_Dose`, `High_Dose`, `Positive_Control`) across 7 biochemical/oxidative-stress markers (`ALT`, `AST`, `ALP`, `SOD`, `CAT`, `GPx`, `MDA`) with explicit `SYNTHETIC` provenance metadata.
- **Data Importation, Validation & Audited Preprocessing (`biolab.data_loader`, `biolab.validation`, `biolab.preprocessing`):** CSV and Excel (`.xlsx`) loading, schema/dtype inspection, duplicate and `sample_id` screening, non-destructive 1.5 x IQR outlier flagging, explicit biological replicate independence confirmation, and opt-in preprocessing with an audit trail.
- **Exploratory Data Analysis (`biolab.descriptive`, `biolab.visualisation`):** Overall and group-stratified parametric (`mean`, `sd`, `95% CI`) and non-parametric (`median`, `IQR`) summaries, group-stratified outlier screening, Pearson/Spearman correlations, and missingness plots.
- **Inferential Statistics (`biolab.statistics`):**
  - Assumption diagnostics: per-group Shapiro-Wilk, median-centered Levene's test, and model residuals.
  - Ordinary One-Way ANOVA (eta-squared, omega-squared) + Tukey's HSD.
  - Welch's One-Way ANOVA + Games-Howell post-hoc (for unequal variances).
  - Kruskal-Wallis H-test (epsilon-squared) + Pairwise Mann-Whitney U with Holm-Bonferroni correction.
- **Publication-Style Visualisations (`biolab.visualisation`):** Normal Q-Q plots, Residuals vs. Fitted, and Mean +/- 95% CI plots with individual observations and multiplicity-adjusted post-hoc brackets; exports to `PNG` (300 DPI), `PDF`, and `SVG`.
- **Reproducible Scientific Reports (`biolab.reporting`):** Generates structured Markdown (`.md`) and self-contained, offline-ready HTML (`.html`) reports with embedded base64 PNG plots.
- **Interactive Streamlit Dashboard (`dashboard/app.py`):** 7-tab interface (`Overview`, `Data Upload`, `Data Validation`, `Exploratory Analysis`, `Statistical Analysis`, `Visualisations`, `Reports`) calling the core analysis engine directly with zero duplicated statistical logic.

## Planned Features (Not Yet Implemented)

- Multi-way (factorial) ANOVA and interaction plots.
- Repeated-measures and mixed-effects models for longitudinal biological data.
- Dose-response curve fitting (e.g., 4PL/IC50) and power/sample-size calculators.
- Permanent cloud deployment configuration (e.g., Streamlit Community Cloud / Docker).

---

## Installation

```bash
git clone https://github.com/BethWays00/biolab-analytics.git
cd biolab-analytics
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Basic Usage

### Run the Reproducible Synthetic Demonstration
```bash
python scripts/run_demo.py
```
This generates the seeded synthetic dataset, runs validation, descriptive statistics, Ordinary One-Way ANOVA + Tukey HSD on `ALT`, exports `PNG`/`PDF`/`SVG` figures, and writes Markdown and self-contained HTML reports to `demo_outputs/`.

### Programmatic Example
```python
from biolab.synthetic_data import generate_synthetic_dataset
from biolab.statistics import check_parametric_assumptions, run_oneway_anova, run_tukey_hsd

df, meta = generate_synthetic_dataset(n_per_group=10, seed=42)
diag = check_parametric_assumptions(df, "ALT", "experimental_group", independent_replicates_confirmed=True)
anova = run_oneway_anova(df, "ALT", "experimental_group", independent_replicates_confirmed=True)
posthoc = run_tukey_hsd(df, "ALT", "experimental_group", independent_replicates_confirmed=True)
```

### Launch the Interactive Dashboard
```bash
streamlit run dashboard/app.py
```

### Curated Demonstration Outputs
- **Offline Self-Contained HTML Report:** [`examples/synthetic_alt_demo.html`](examples/synthetic_alt_demo.html) (open directly in any browser; no Python or internet connection required).
- **Publication-Style Figures:** [`examples/figures/alt_diagnostics.png`](examples/figures/alt_diagnostics.png) and [`examples/figures/alt_mean_ci.png`](examples/figures/alt_mean_ci.png).

---

## Scientific Safeguards & Known Limitations

### Safeguards
- **No silent row deletion or imputation:** Missing values halt inferential tests unless `allow_missing=True` is explicitly enabled and logged.
- **No assumed independence:** Unique `sample_id` values do not suppress pseudoreplication warnings; users must explicitly confirm independent biological replicates.
- **Outliers are never auto-deleted:** 1.5 x IQR flagging is strictly investigative.
- **No automated test selection from normality p-values:** Assumption tests are paired with Q-Q plots and residual diagnostics.
- **Clear statistical distinctions:** SD, SE, and 95% CIs are kept distinct; Kruskal-Wallis / Mann-Whitney U are framed as rank-distribution tests; statistical significance is explicitly separated from biological importance.

### Known Limitations
- Supports single-factor (one-way) between-group designs only.
- Legacy `.xls` files require `xlrd` (only modern `.xlsx` via `openpyxl` is bundled).
- Educational and research-support scope only; not clinically validated.

---

## Testing

```bash
pytest -v
```
The test suite covers synthetic data provenance, CSV/Excel loading, validation safeguards, preprocessing audit trails, descriptive statistics, textbook/formula statistical benchmarks, visualisation exports, Markdown/HTML reporting, Streamlit dashboard startup (`AppTest`), and end-to-end programmatic/dashboard consistency.

## Project Structure

```text
biolab-analytics/
├── dashboard/
│   └── app.py                  # 7-tab Streamlit dashboard
├── examples/
│   ├── synthetic_alt_demo.html # Curated offline HTML report (SYNTHETIC)
│   └── figures/                # Curated publication-style PNG figures
├── scripts/
│   └── run_demo.py             # Reproducible end-to-end synthetic demo
├── src/biolab/
│   ├── synthetic_data.py       # Seeded synthetic biomedical generator
│   ├── data_loader.py          # CSV/Excel ingestion & inspection
│   ├── validation.py           # Non-destructive quality & safeguard checks
│   ├── preprocessing.py        # Explicit, audited preprocessing steps
│   ├── descriptive.py          # Parametric & non-parametric EDA
│   ├── statistics.py           # Assumptions, ANOVA, Welch, Kruskal-Wallis & post-hoc
│   ├── visualisation.py        # Diagnostic & publication-style plots
│   └── reporting.py            # Markdown & self-contained HTML reporting
├── tests/                      # Automated unit, dashboard & integration tests
├── DEVELOPMENT_LOG.md          # Phase-by-phase engineering & verification log
├── LICENSE                     # MIT License
├── pyproject.toml              # Package metadata & dependencies
└── requirements.txt            # Pinned dependency ranges
```

## License & Contributions

Released under the [MIT License](LICENSE). Issues and pull requests that preserve scientific safeguards and include automated tests are welcome.
