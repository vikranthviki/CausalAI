"""A/B test estimation module.

Rule (§5 of plan.md):
Returns structured measurements, never verdicts.
Computes ATE, standard error, confidence intervals, relative lift, and p-value.
"""

from typing import Any, Dict

import numpy as np
import pandas as pd
from scipy import stats


def estimate_ab_test(
    df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    control_val: Any = 0,
    treatment_val: Any = 1,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Estimate Average Treatment Effect (ATE) for a two-sample experiment.

    Uses Welch's t-test (heteroskedasticity-robust).
    """
    clean_df = df[[treatment_col, outcome_col]].dropna()

    ctrl = clean_df[clean_df[treatment_col] == control_val][outcome_col].values
    treat = clean_df[clean_df[treatment_col] == treatment_val][outcome_col].values

    n_ctrl = len(ctrl)
    n_treat = len(treat)

    if n_ctrl < 2 or n_treat < 2:
        raise ValueError("Insufficient sample size in control or treatment group.")

    mean_ctrl = float(np.mean(ctrl))
    mean_treat = float(np.mean(treat))
    var_ctrl = float(np.var(ctrl, ddof=1))
    var_treat = float(np.var(treat, ddof=1))

    diff = mean_treat - mean_ctrl
    se = float(np.sqrt(var_ctrl / n_ctrl + var_treat / n_treat))

    # Welch-Satterthwaite degrees of freedom
    dof_num = (var_ctrl / n_ctrl + var_treat / n_treat) ** 2
    dof_den = ((var_ctrl / n_ctrl) ** 2) / (n_ctrl - 1) + ((var_treat / n_treat) ** 2) / (
        n_treat - 1
    )
    dof = dof_num / dof_den if dof_den > 0 else (n_ctrl + n_treat - 2)

    t_stat = diff / se if se > 0 else 0.0
    p_value = float(2 * (1 - stats.t.cdf(abs(t_stat), df=dof)))

    # Confidence intervals
    t_crit = stats.t.ppf(1 - alpha / 2, df=dof)
    ci_low = float(diff - t_crit * se)
    ci_high = float(diff + t_crit * se)

    relative_lift = float(diff / mean_ctrl) if abs(mean_ctrl) > 1e-9 else None

    return {
        "tool": "estimate_ate",
        "result": {
            "treatment_col": treatment_col,
            "outcome_col": outcome_col,
            "effect": round(diff, 6),
            "std_error": round(se, 6),
            "ci_low": round(ci_low, 6),
            "ci_high": round(ci_high, 6),
            "p_value": float(p_value),
            "t_stat": round(float(t_stat), 4),
            "degrees_of_freedom": round(float(dof), 2),
            "control_mean": round(mean_ctrl, 6),
            "treatment_mean": round(mean_treat, 6),
            "relative_lift": round(relative_lift, 6) if relative_lift is not None else None,
            "n_control": n_ctrl,
            "n_treatment": n_treat,
            "alpha": alpha,
        },
        "status": "informational",
    }
