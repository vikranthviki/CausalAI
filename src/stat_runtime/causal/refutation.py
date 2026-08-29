"""Causal refutation and sensitivity analysis module.

Rule (§1 & §5 of plan.md):
Placebo treatments, data subsets/bootstrap, and sensitivity checks.
Returns structured measurements, never verdicts.
"""

from typing import Any, Callable, Dict, List, Optional
import numpy as np
import pandas as pd
from scipy import stats


def run_placebo_treatment_refuter(
    df: pd.DataFrame,
    estimator_func: Callable[[pd.DataFrame], Dict[str, Any]],
    treatment_col: str,
    n_simulations: int = 50,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run Placebo Treatment refutation test by permuting the treatment assignment.

    Expected placebo effect is ~0.
    """
    rng = np.random.default_rng(random_state)
    placebo_effects = []

    df_copy = df.copy()
    treatment_vals = df_copy[treatment_col].values.copy()

    for _ in range(n_simulations):
        df_copy[treatment_col] = rng.permutation(treatment_vals)
        res = estimator_func(df_copy)
        # Extract effect from structured result
        effect = res["result"]["effect"]
        placebo_effects.append(float(effect))

    mean_placebo = float(np.mean(placebo_effects))
    std_placebo = float(np.std(placebo_effects))
    p_val_zero = float(stats.ttest_1samp(placebo_effects, 0.0)[1]) if std_placebo > 1e-9 else 1.0

    return {
        "tool": "refute_placebo_treatment",
        "result": {
            "n_simulations": n_simulations,
            "mean_placebo_effect": round(mean_placebo, 6),
            "std_placebo_effect": round(std_placebo, 6),
            "placebo_p_value_vs_zero": round(p_val_zero, 4),
            "min_placebo_effect": round(float(np.min(placebo_effects)), 6),
            "max_placebo_effect": round(float(np.max(placebo_effects)), 6),
        },
        "status": "informational",
    }


def run_bootstrap_refuter(
    df: pd.DataFrame,
    estimator_func: Callable[[pd.DataFrame], Dict[str, Any]],
    n_bootstrap: int = 50,
    sample_fraction: float = 0.8,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Evaluate stability of effect estimates across bootstrap subsamples."""
    rng = np.random.default_rng(random_state)
    n = len(df)
    subsample_size = int(n * sample_fraction)
    effects = []

    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=subsample_size, replace=True)
        sub_df = df.iloc[idx].reset_index(drop=True)
        res = estimator_func(sub_df)
        effects.append(float(res["result"]["effect"]))

    mean_est = float(np.mean(effects))
    std_est = float(np.std(effects))
    ci_low = float(np.percentile(effects, 2.5))
    ci_high = float(np.percentile(effects, 97.5))

    return {
        "tool": "refute_bootstrap_stability",
        "result": {
            "n_bootstrap": n_bootstrap,
            "subsample_fraction": sample_fraction,
            "mean_bootstrap_effect": round(mean_est, 6),
            "bootstrap_std_error": round(std_est, 6),
            "bootstrap_ci_low": round(ci_low, 6),
            "bootstrap_ci_high": round(ci_high, 6),
        },
        "status": "informational",
    }
