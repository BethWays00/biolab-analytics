"""Automated tests for Phase 8 Streamlit dashboard integration and startup."""

from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from biolab.synthetic_data import generate_synthetic_dataset
from biolab.validation import INDEPENDENCE_WARNING

APP_PATH = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def _load_app_module():
    spec = importlib.util.spec_from_file_location("biolab_dashboard_app", APP_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dashboard_startup_and_synthetic_workflow_via_apptest() -> None:
    """Headless AppTest verifies clean startup, synthetic demo load, and zero exceptions."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=20)
    at.run()
    assert not at.exception

    # Click 'Load SYNTHETIC Demo Dataset (Seed 42)' button
    demo_btns = [b for b in at.button if "SYNTHETIC" in b.label]
    assert len(demo_btns) == 1
    demo_btns[0].click().run()
    assert not at.exception
    assert at.session_state["is_synthetic"] is True
    assert len(at.session_state["df"]) == 60

    # Generate reports button
    gen_btns = [b for b in at.button if "Generate Markdown & HTML Reports" in b.label]
    assert len(gen_btns) == 1
    gen_btns[0].click().run()
    assert not at.exception
    assert at.session_state["md_report"] is not None
    assert "data:image/png;base64," in at.session_state["html_report"]


def test_upload_helper_validates_formats_and_empty_files() -> None:
    app = _load_app_module()
    with pytest.raises(ValueError, match="Unsupported file format"):
        app.load_uploaded_file(b"a,b\n1,2\n", "bad.txt")

    with pytest.raises(ValueError, match="contains no rows"):
        app.load_uploaded_file(b"sample_id,ALT\n", "empty.csv")

    df = app.load_uploaded_file(b"sample_id,group,ALT\nR1,A,30.0\n", "ok.csv")
    assert df.shape == (1, 3)


def test_dashboard_analysis_helper_enforces_safeguards() -> None:
    app = _load_app_module()
    df, _ = generate_synthetic_dataset(n_per_group=5, seed=42)
    df_miss = df.copy()
    df_miss.loc[0, "ALT"] = np.nan

    # Missing data blocked when allow_missing=False
    with pytest.raises(ValueError, match="allow_missing=True"):
        app.run_selected_analysis(
            df_miss, "ALT", "experimental_group",
            "Ordinary One-Way ANOVA + Tukey HSD", 0.05, False, False,
        )

    # Unconfirmed independence attaches warning
    diag, omnibus, posthoc = app.run_selected_analysis(
        df_miss, "ALT", "experimental_group",
        "Welch's One-Way ANOVA + Games-Howell", 0.05, True, False,
    )
    assert INDEPENDENCE_WARNING in omnibus.warnings
    assert omnibus.n_excluded == 1
    assert posthoc.method == "Games-Howell"
