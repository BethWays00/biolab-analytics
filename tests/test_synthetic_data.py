"""Automated tests for synthetic dataset generation, validation, and provenance."""

from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from biolab.synthetic_data import (
    BOUNDING_METHOD,
    DATASET_VERSION,
    DEFAULT_GENERATION_PARAMS,
    DESIGNATION,
    DISTRIBUTION_MODEL,
    EXPERIMENTAL_GROUPS,
    MARKER_UNITS,
    generate_synthetic_dataset,
    save_synthetic_dataset,
)


def test_default_dimensions_and_group_sizes() -> None:
    df, metadata = generate_synthetic_dataset()
    assert len(df) == 60
    assert metadata["total_observations"] == 60
    assert df["sample_id"].nunique() == 60
    group_counts = df["experimental_group"].value_counts()
    assert set(group_counts.index) == set(EXPERIMENTAL_GROUPS)
    assert all(count == 10 for count in group_counts.values)


def test_custom_sample_size() -> None:
    df, metadata = generate_synthetic_dataset(n_per_group=5, seed=42)
    assert len(df) == 30
    assert metadata["n_per_group"] == 5
    assert metadata["total_observations"] == 30
    assert all(df["experimental_group"].value_counts() == 5)


def test_schema_and_dtypes() -> None:
    df, _ = generate_synthetic_dataset()
    assert list(df.columns) == ["sample_id", "experimental_group", *MARKER_UNITS.keys()]
    for marker in MARKER_UNITS:
        assert pd.api.types.is_numeric_dtype(df[marker])


def test_reproducibility_with_same_seed() -> None:
    df_a, meta_a = generate_synthetic_dataset(seed=42)
    df_b, meta_b = generate_synthetic_dataset(seed=42)
    pd.testing.assert_frame_equal(df_a, df_b)
    assert meta_a["random_seed"] == meta_b["random_seed"] == 42


def test_different_seeds_produce_different_data() -> None:
    df_a, _ = generate_synthetic_dataset(seed=42)
    df_b, _ = generate_synthetic_dataset(seed=99)
    assert not df_a["ALT"].equals(df_b["ALT"])


def test_individual_marker_bounds_and_no_missing_values() -> None:
    df, _ = generate_synthetic_dataset(n_per_group=50, seed=42)
    assert not df.isna().any().any()
    for marker, group_specs in DEFAULT_GENERATION_PARAMS.items():
        assert np.isfinite(df[marker]).all()
        for group, spec in group_specs.items():
            group_vals = df.loc[df["experimental_group"] == group, marker]
            assert (group_vals >= spec["min_bound"]).all()


def test_metadata_completeness_and_provenance() -> None:
    _, metadata = generate_synthetic_dataset(n_per_group=10, seed=42)
    assert metadata["designation"] == DESIGNATION
    assert "SYNTHETIC" in metadata["disclaimer"]
    assert metadata["dataset_version"] == DATASET_VERSION
    assert metadata["random_seed"] == 42
    assert metadata["distribution_model"] == DISTRIBUTION_MODEL
    assert metadata["bounding_method"] == BOUNDING_METHOD
    assert "prior to lower truncation" in metadata["parameter_interpretation"]
    assert "independent" in metadata["correlation_structure"]
    assert metadata["n_per_group"] == 10
    assert metadata["total_observations"] == 60
    assert metadata["experimental_groups"] == EXPERIMENTAL_GROUPS
    assert metadata["marker_units"] == MARKER_UNITS
    assert metadata["generation_parameters"] == DEFAULT_GENERATION_PARAMS
    assert isinstance(metadata["generated_at_utc"], str) and len(metadata["generated_at_utc"]) > 0


def test_default_parameters_immutability() -> None:
    original_alt_mean = DEFAULT_GENERATION_PARAMS["ALT"]["Normal_Control"]["mean"]
    _, metadata = generate_synthetic_dataset()
    metadata["generation_parameters"]["ALT"]["Normal_Control"]["mean"] = 9999.0
    assert DEFAULT_GENERATION_PARAMS["ALT"]["Normal_Control"]["mean"] == original_alt_mean


@pytest.mark.parametrize("bad_n", [0, -5, True, False, 3.5, "10"])
def test_invalid_n_per_group_raises(bad_n: object) -> None:
    with pytest.raises(ValueError, match="n_per_group"):
        generate_synthetic_dataset(n_per_group=bad_n)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_seed", [-1, True, False, 1.5, "42"])
def test_invalid_seed_raises(bad_seed: object) -> None:
    with pytest.raises(ValueError, match="seed"):
        generate_synthetic_dataset(seed=bad_seed)  # type: ignore[arg-type]


def test_malformed_custom_params_raises() -> None:
    with pytest.raises(ValueError, match="dictionary"):
        generate_synthetic_dataset(params="invalid")  # type: ignore[arg-type]

    missing_marker = deepcopy(DEFAULT_GENERATION_PARAMS)
    del missing_marker["ALT"]
    with pytest.raises(ValueError, match="missing required markers"):
        generate_synthetic_dataset(params=missing_marker)

    extra_marker = deepcopy(DEFAULT_GENERATION_PARAMS)
    extra_marker["BILIRUBIN"] = deepcopy(DEFAULT_GENERATION_PARAMS["ALT"])
    with pytest.raises(ValueError, match="unexpected markers"):
        generate_synthetic_dataset(params=extra_marker)

    missing_group = deepcopy(DEFAULT_GENERATION_PARAMS)
    del missing_group["ALT"]["Low_Dose"]
    with pytest.raises(ValueError, match="missing experimental groups"):
        generate_synthetic_dataset(params=missing_group)

    extra_group = deepcopy(DEFAULT_GENERATION_PARAMS)
    extra_group["ALT"]["Extra_Group"] = {"mean": 50.0, "sd": 5.0, "min_bound": 5.0}
    with pytest.raises(ValueError, match="unexpected experimental groups"):
        generate_synthetic_dataset(params=extra_group)

    bad_mean = deepcopy(DEFAULT_GENERATION_PARAMS)
    bad_mean["ALT"]["Normal_Control"]["mean"] = math.nan
    with pytest.raises(ValueError, match="Invalid mean"):
        generate_synthetic_dataset(params=bad_mean)

    bad_sd = deepcopy(DEFAULT_GENERATION_PARAMS)
    bad_sd["ALT"]["Normal_Control"]["sd"] = 0.0
    with pytest.raises(ValueError, match="Invalid sd"):
        generate_synthetic_dataset(params=bad_sd)

    bad_bound = deepcopy(DEFAULT_GENERATION_PARAMS)
    bad_bound["ALT"]["Normal_Control"]["min_bound"] = -1.0
    with pytest.raises(ValueError, match="Invalid min_bound"):
        generate_synthetic_dataset(params=bad_bound)


def test_save_synthetic_dataset_csv_json_consistency(tmp_path: Path) -> None:
    csv_path, meta_path = save_synthetic_dataset(output_dir=tmp_path, n_per_group=10, seed=42)
    assert csv_path.exists()
    assert meta_path.exists()
    loaded_df = pd.read_csv(csv_path)
    loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert len(loaded_df) == loaded_meta["total_observations"] == 60
    assert list(loaded_df.columns) == ["sample_id", "experimental_group", *loaded_meta["marker_units"].keys()]
    assert set(loaded_df["experimental_group"].unique()) == set(loaded_meta["experimental_groups"])
    assert loaded_meta["designation"] == "SYNTHETIC"
    assert loaded_meta["random_seed"] == 42
