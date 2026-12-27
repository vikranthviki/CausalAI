"""Unit tests for CUPED variance reduction module."""

import numpy as np
import pandas as pd

from stat_runtime.experiment.cuped import estimate_cuped


def test_cuped_estimation():
    """Verify CUPED variance reduction and effect estimation."""
    rng = np.random.default_rng(42)
    n = 2000

    # Pre-experiment metric X
    x = rng.normal(100, 15, size=n)
    w = rng.binomial(1, 0.5, size=n)

    # Post-experiment outcome correlated with pre-metric X + true lift +5.0
    true_lift = 5.0
    y = x + true_lift * w + rng.normal(0, 5, size=n)

    df = pd.DataFrame(
        {
            "w": w,
            "y": y,
            "pre_x": x,
        }
    )

    res = estimate_cuped(
        df=df,
        treatment_col="w",
        outcome_col="y",
        pre_experiment_outcome_col="pre_x",
    )

    assert res["tool"] == "estimate_cuped"
    r = res["result"]
    assert abs(r["effect"] - true_lift) < 0.5
    assert r["variance_reduction_pct"] > 50.0
    assert r["p_value"] < 0.001
