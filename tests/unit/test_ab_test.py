"""Unit tests for A/B test estimation."""

import pytest
import numpy as np
import pandas as pd
from stat_runtime.experiment.ab_test import estimate_ab_test


def test_ab_test_estimation(sample_ab_data):
    """Test ATE estimation on known simulated lift."""
    res = estimate_ab_test(
        df=sample_ab_data,
        treatment_col="is_treated",
        outcome_col="conversion",
        control_val=0,
        treatment_val=1,
    )
    assert res["tool"] == "estimate_ate"
    r = res["result"]
    assert 0.02 < r["effect"] < 0.08
    assert r["ci_low"] < r["effect"] < r["ci_high"]
    assert r["p_value"] < 0.01
    assert r["n_control"] > 900
    assert r["n_treatment"] > 900


def test_ab_test_insufficient_sample():
    """Test error handling with small sample size."""
    tiny_df = pd.DataFrame({"is_treated": [0], "conversion": [1.0]})
    with pytest.raises(ValueError, match="Insufficient sample size"):
        estimate_ab_test(tiny_df, "is_treated", "conversion")
