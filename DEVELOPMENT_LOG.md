# BioLab Analytics — Development & Verification Log

## Phase 1: Requirements & Architecture
- **Status:** Approved & Complete
- **Key Decisions:** `src/` package layout, lazy `__init__.py` exports, Welch ANOVA + Games-Howell alongside ordinary ANOVA + Tukey HSD, Kruskal-Wallis + Mann-Whitney U (Holm), explicit missing-data accounting, explicit biological replicate independence confirmation.

## Phase 2: Synthetic Dataset Generation
- **Status:** Execution-Verified
- **Environment:** Google Colab (Linux), Python 3.13.18, pytest 8.4.2
- **Dependencies:** pandas 2.2.3, numpy 2.4.6, scipy 1.16.3, statsmodels 0.15.0
- **Test Results:** 21 collected, 21 passed, 0 failed, 0 skipped (1.47s)
- **Artifacts Verified:**
  - `data/synthetic/synthetic_biolab_data.csv` (60 rows x 9 columns, 6 groups x 10 replicates, 7 markers)
  - `data/synthetic/synthetic_biolab_metadata.json` (`SYNTHETIC`, v1.0.0, seed=42, `lower_truncated_normal`)
- **Adjustment:** Widened `pyproject.toml` upper bounds to `numpy<3.0.0` and `statsmodels<0.16.0` for Python 3.13 compatibility.

## Phase 3: Data Importation, Validation & Preprocessing
- **Status:** Execution-Verified
- **Test Results:** 32 collected, 32 passed, 0 failed, 0 skipped (2.64s)

## Phase 4: Exploratory Data Analysis (EDA)
- **Status:** Execution-Verified
- **Test Results:** 38 collected, 38 passed, 0 failed, 0 skipped (7.28s)
- **Artifacts:** `src/biolab/descriptive.py`, `src/biolab/visualisation.py`, `tests/test_eda.py`

## Phase 5: Statistical Analysis Engine
- **Status:** Execution-Verified
- **Test Results:** 48 collected, 48 passed, 0 failed, 0 skipped, 0 warnings (9.75s)
- **Artifacts:** `src/biolab/statistics.py`, `tests/test_statistics.py`
- **Benchmarks Verified:** Exact analytical F/p/eta^2/omega^2 (ANOVA), closed-form Welch F/df, exact k=2 Welch t-test equivalence for Games-Howell, exact rank-sum H/epsilon^2 (Kruskal-Wallis), pairwise Mann-Whitney U with Holm correction.

## Phase 6: Publication-Style Visualisation & Parametric Residual Diagnostics
- **Status:** Execution-Verified
- **Test Results:** 53 collected, 53 passed, 0 failed, 0 skipped, 0 warnings (15.04s)
- **Artifacts:** `src/biolab/visualisation.py`, `tests/test_visualisation.py`
- **Verified:** Q-Q plot, Residuals vs. Fitted, 2-panel diagnostics, Mean ± 95% CI with individual points and multiplicity-adjusted post-hoc brackets, PNG/PDF/SVG exports.

## Phase 7: Scientific Report Generation (Markdown & Self-Contained HTML)
- **Status:** Execution-Verified
- **Test Results:** 56 collected, 56 passed, 0 failed, 0 skipped, 0 warnings (18.80s)
- **Artifacts:** `src/biolab/reporting.py`, `tests/test_reporting.py`, `reports/synthetic_alt_report.md`, `reports/synthetic_alt_report.html`
- **Verified:** Shared normalized context, base64 PNG embedding, zero external CDN/HTTP dependencies, XSS HTML escaping, inline Colab HTML preview.

## Phase 8: Interactive Streamlit Dashboard
- **Status:** Execution-Verified
- **Test Results:** 59 collected, 59 passed, 0 failed, 0 skipped, 0 warnings (32.91s)
- **Artifacts:** `dashboard/app.py`, `tests/test_dashboard.py`
- **Verified:** Headless `AppTest` startup, synthetic demo workflow, safeguard enforcement, and live browser launch via Colab/Cloudflare tunnel (`streamlit 1.67.0`).

## Phase 9: End-to-End Integration, Scientific QA & Portfolio Readiness
- **Status:** Execution-Verified
- **Test Results:** 61 collected, 61 passed, 0 failed, 0 skipped, 0 warnings (42.80s)
- **Artifacts:** `scripts/run_demo.py`, `tests/test_integration.py`, `README.md`, `pyproject.toml`, `requirements.txt`, `.gitignore`
- **Verified:** Full 9-step programmatic workflow, exact numerical parity (`rel=1e-12`) between `dashboard/app.py` and core `biolab.statistics` across all 3 test pathways, seed reproducibility, non-mutation of source data, and portable editable install.
- **Known Limitations:** One-way between-group designs only; `.xls` requires `xlrd`; Colab quick-tunnel URLs are temporary; educational/research-support scope only.

## Phase 10: GitHub Publication & Portfolio Release
- **Status:** Verified & Ready for Publication
- **Repository:** `https://github.com/BethWays00/biolab-analytics`
- **Artifacts Added:** `LICENSE` (MIT), `examples/synthetic_alt_demo.html`, `examples/figures/alt_diagnostics.png`, `examples/figures/alt_mean_ci.png`
- **QA & Security:** 61/61 tests passed; 0 secrets, 0 hardcoded Colab paths, 0 files >2MB.
