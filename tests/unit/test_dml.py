"""Unit tests for Double Machine Learning (DML) estimator."""

import numpy as np
import pandas as pd

from stat_runtime.causal.dml import estimate_dml


def test_dml_estimation_clean():
    """Verify DML estimation on synthetic observational dataset with confounding."""
    rng = np.random.default_rng(42)
    n = 1000

    x1 = rng.normal(0, 1, size=n)
    x2 = rng.normal(0, 1, size=n)

    # Treatment depends on confounders x1 and x2
    p_treat = 1.0 / (1.0 + np.exp(-(0.8 * x1 - 0.5 * x2)))
    d = rng.binomial(1, p_treat)

    # Outcome depends on x1, x2, and true treatment effect tau = 3.0
    true_tau = 3.0
    noise = rng.normal(0, 0.5, size=n)
    y = 1.5 * x1 + 2.0 * x2 + true_tau * d + noise

    df = pd.DataFrame(
        {
            "d": d,
            "y": y,
            "x1": x1,
            "x2": x2,
        }
    )

    res = estimate_dml(
        df=df,
        treatment_col="d",
        outcome_col="y",
        covariate_cols=["x1", "x2"],
        n_splits=3,
        model_type="linear",
        random_state=42,
    )

    assert res["tool"] == "estimate_dml"
    r = res["result"]
    assert abs(r["effect"] - true_tau) < 0.25
    assert r["ci_low"] < true_tau < r["ci_high"]
    assert r["p_value"] < 0.001
