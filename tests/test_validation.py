"""Automated tests for non-destructive validation and audited preprocessing."""

import numpy as np
import pandas as pd
import pytest

from biolab.preprocessing import (
    drop_exact_duplicates,
    handle_missing_values,
    standardize_group_labels,
)
from biolab.synthetic_data import EXPERIMENTAL_GROUPS, MARKER_UNITS, generate_synthetic_dataset
from biolab.validation import INDEPENDENCE_WARNING, validate_dataset


def test_clean_synthetic_dataset_passes_with_confirmation() -> None:
    df, _ = generate_synthetic_dataset(n_per_group=10, seed=42)
    report = validate_dataset(
        df,
        required_columns=["sample_id", "experimental_group", *MARKER_UNITS.keys()],
        expected_groups=EXPERIMENTAL_GROUPS,
        numeric_columns=list(MARKER_UNITS.keys()),
        independent_replicates_confirmed=True,
    )
    assert report.total_missing_values == 0
    assert report.exact_duplicate_rows == 0
    assert report.duplicate_sample_ids == []
    assert report.unexpected_group_labels == []
    assert report.impossible_values == {}
    assert not report.has_critical_issues
    assert INDEPENDENCE_WARNING not in report.warnings


def test_unconfirmed_independence_triggers_warning() -> None:
    df, _ = generate_synthetic_dataset(n_per_group=5, seed=42)
    report = validate_dataset(df, independent_replicates_confirmed=False)
    assert INDEPENDENCE_WARNING in report.warnings


def test_validation_detects_issues_without_mutating_data() -> None:
    df = pd.DataFrame({
        "sample_id": ["R1", "R1", "R2", "R3", "R4", "R5"],
        "experimental_group": ["Control", " control ", "Disease", "Disease", "Unknown", "Control"],
        "ALT": [30.0, 30.0, -5.0, np.nan, 32.0, 500.0],
    })
    original = df.copy(deep=True)

    report = validate_dataset(
        df,
        required_columns=["sample_id", "experimental_group", "ALT", "AST"],
        expected_groups=["Control", "Disease"],
        numeric_columns=["ALT"],
        non_negative_columns=["ALT"],
        independent_replicates_confirmed=True,
    )

    # Non-destructive guarantee
    pd.testing.assert_frame_equal(df, original)

    assert report.missing_required_columns == ["AST"]
    assert report.total_missing_values == 1
    assert report.duplicate_sample_ids == ["R1"]
    assert "control" in report.inconsistent_group_labels
    assert "Unknown" in report.unexpected_group_labels
    assert "ALT" in report.impossible_values
    assert "ALT" in report.potential_outliers
    assert report.has_critical_issues


def test_non_numeric_values_detected() -> None:
    df = pd.DataFrame({
        "sample_id": ["R1", "R2"],
        "experimental_group": ["Control", "Control"],
        "ALT": ["35.2", "invalid_reading"],
    })
    report = validate_dataset(df, numeric_columns=["ALT"], independent_replicates_confirmed=True)
    assert report.non_numeric_in_numeric_columns == {"ALT": 1}


def test_preprocessing_audit_trail_is_explicit_and_non_mutating() -> None:
    df = pd.DataFrame({
        "sample_id": ["R1", "R1", "R2", "R3"],
        "experimental_group": [" Control ", " Control ", "Disease", "Disease"],
        "ALT": [30.0, 30.0, np.nan, 90.0],
    })
    original = df.copy(deep=True)

    step1, trail = standardize_group_labels(df, "experimental_group")
    step2, trail = drop_exact_duplicates(step1, audit=trail)
    step3, trail = handle_missing_values(step2, strategy="drop_rows", columns=["ALT"], audit=trail)

    pd.testing.assert_frame_equal(df, original)
    assert len(step3) == 2
    assert len(trail.records) == 3
    assert [r.step for r in trail.records] == [
        "standardize_group_labels",
        "drop_exact_duplicates",
        "handle_missing_values:drop_rows",
    ]
    assert trail.records[1].details["rows_removed"] == 1
    assert trail.records[2].details["rows_removed"] == 1
