"""Unit tests for Difference-in-Differences (DiD) estimation."""

import numpy as np
import pandas as pd

from stat_runtime.causal.did import estimate_did


def test_did_estimation_clean():
    """Verify DiD estimation on simulated 2x2 panel/cross-sectional data."""
    rng = np.random.default_rng(42)
    n = 1000

    # Half treatment group, half control
    group = rng.binomial(1, 0.5, size=n)
    # Half pre-period, half post-period
    post = rng.binomial(1, 0.5, size=n)

    # Injected DiD effect = +5.0, baseline = 10.0, group effect = 2.0, time trend = 3.0
    true_tau = 5.0
    noise = rng.normal(0, 1.0, size=n)
    y = 10.0 + 2.0 * group + 3.0 * post + true_tau * (group * post) + noise

    df = pd.DataFrame(
        {
            "user_id": [f"u_{i}" for i in range(n)],
            "outcome": y,
            "is_treatment_group": group,
            "is_post_period": post,
        }
    )

    res = estimate_did(
        df=df,
        outcome_col="outcome",
        treatment_group_col="is_treatment_group",
        post_period_col="is_post_period",
        unit_id_col="user_id",
    )

    assert res["tool"] == "estimate_did"
    r = res["result"]
    assert abs(r["effect"] - true_tau) < 0.3
    assert r["ci_low"] < true_tau < r["ci_high"]
    assert r["p_value"] < 0.001
