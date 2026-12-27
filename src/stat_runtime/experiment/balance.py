"""Covariate balance diagnostic for randomized experiments.

Rule (§5 of plan.md):
Returns structured measurements, never verdicts.
Computes Standardized Mean Differences (SMD) and t-tests across variants.
"""

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats


def check_covariate_balance(
    df: pd.DataFrame,
    treatment_col: str,
    covariates: List[str],
    control_val: Any = 0,
    treatment_val: Any = 1,
) -> Dict[str, Any]:
    """Calculate Standardized Mean Differences (SMD) and p-values for pre-experiment covariates.

    Returns:
        Structured measurement dictionary.
    """
    control_mask = df[treatment_col] == control_val
    treat_mask = df[treatment_col] == treatment_val

    n_control = int(control_mask.sum())
    n_treat = int(treat_mask.sum())

    balance_results = []

    for cov in covariates:
        if cov not in df.columns:
            continue

        ctrl_data = df.loc[control_mask, cov].dropna()
        treat_data = df.loc[treat_mask, cov].dropna()

        if len(ctrl_data) == 0 or len(treat_data) == 0:
            continue

        mean_ctrl = float(ctrl_data.mean())
        mean_treat = float(treat_data.mean())
        var_ctrl = float(ctrl_data.var())
        var_treat = float(treat_data.var())

        # Pooled standard deviation
        pooled_sd = np.sqrt((var_ctrl + var_treat) / 2.0) if (var_ctrl + var_treat) > 0 else 1e-9
        smd = float((mean_treat - mean_ctrl) / pooled_sd)

        # Welch's t-test for covariate difference
        t_stat, p_val = stats.ttest_ind(treat_data, ctrl_data, equal_var=False)

        balance_results.append(
            {
                "covariate": cov,
                "control_mean": round(mean_ctrl, 4),
                "treatment_mean": round(mean_treat, 4),
                "control_std": round(float(ctrl_data.std()), 4) if len(ctrl_data) > 1 else 0.0,
                "treatment_std": round(float(treat_data.std()), 4) if len(treat_data) > 1 else 0.0,
                "smd": round(smd, 4),
                "abs_smd": round(abs(smd), 4),
                "p_value": float(p_val) if not np.isnan(p_val) else 1.0,
                "t_statistic": round(float(t_stat), 4) if not np.isnan(t_stat) else 0.0,
            }
        )

    max_smd = max([r["abs_smd"] for r in balance_results]) if balance_results else 0.0

    return {
        "tool": "check_covariate_balance",
        "result": {
            "n_control": n_control,
            "n_treatment": n_treat,
            "max_abs_smd": max_smd,
            "covariates_checked": len(balance_results),
            "balance_details": balance_results,
        },
        "status": "informational",
    }
