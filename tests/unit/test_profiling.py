"""Unit tests for data profiling and structure detection."""

import numpy as np
import pandas as pd

from stat_runtime.data.profiling import (
    detect_data_structure,
    flag_variable_candidates,
    profile_column,
)


def test_profile_column_numeric():
    """Verify numeric column profile metrics."""
    series = pd.Series([10.0, 20.0, 30.0, np.nan], name="metric_col")
    profile = profile_column(series)

    assert profile.name == "metric_col"
    assert profile.missing_count == 1
    assert profile.missing_rate == 0.25
    assert profile.unique_count == 3
    assert profile.is_numeric is True
    assert profile.summary["mean"] == 20.0
    assert profile.summary["min"] == 10.0
    assert profile.summary["max"] == 30.0


def test_detect_data_structure_cross_sectional():
    """Verify structure detection for standard cross-sectional data."""
    df = pd.DataFrame(
        {
            "user_id": [f"u_{i}" for i in range(100)],
            "metric_val": np.random.randn(100),
        }
    )

    res = detect_data_structure(df)
    assert res["tool"] == "detect_data_structure"
    assert res["result"]["data_type"] == "cross_sectional"


def test_detect_data_structure_panel():
    """Verify structure detection for panel data."""
    df = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2", "u2"],
            "timestamp": [1, 2, 1, 2],
            "metric_val": [10, 11, 20, 21],
        }
    )

    res = detect_data_structure(df, unit_col="user_id", time_col="timestamp")
    assert res["result"]["data_type"] == "panel"
    assert res["result"]["is_balanced_panel"] is True


def test_flag_variable_candidates():
    """Verify flagging of potential confounding variables based on correlation."""
    rng = np.random.default_rng(42)
    n = 100

    # Confounder correlates with both treatment and outcome
    confounder = rng.normal(0, 1, n)
    treatment = rng.binomial(1, 1 / (1 + np.exp(-confounder)))
    outcome = 2.0 * treatment + 1.5 * confounder + rng.normal(0, 0.1, n)

    df = pd.DataFrame(
        {
            "treatment": treatment,
            "outcome": outcome,
            "cov_confounder": confounder,
            "cov_noise": rng.normal(0, 1, n),
        }
    )

    res = flag_variable_candidates(
        df=df,
        treatment_col="treatment",
        outcome_col="outcome",
        covariate_cols=["cov_confounder", "cov_noise"],
    )

    associations = res["result"]["associations"]
    confounder_assoc = next(a for a in associations if a["variable"] == "cov_confounder")
    noise_assoc = next(a for a in associations if a["variable"] == "cov_noise")

    assert confounder_assoc["potential_confounder_flag"] is True
    assert noise_assoc["potential_confounder_flag"] is False
