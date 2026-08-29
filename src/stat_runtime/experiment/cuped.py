"""CUPED (Controlled-experiment Using Pre-Experiment Data) variance reduction.

Rule (§5 of plan.md):
Returns structured measurements, never verdicts.
Adjusts the outcome variable using pre-experiment metric baseline to reduce variance.
"""

from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
from scipy import stats


def estimate_cuped(
    df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    pre_experiment_outcome_col: str,
    control_val: Any = 0,
    treatment_val: Any = 1,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Calculate CUPED-adjusted average treatment effect.

    Y_cuped = Y - theta * (X - E[X])
    where theta = Cov(Y, X) / Var(X)
    """
    clean_df = df[[treatment_col, outcome_col, pre_experiment_outcome_col]].dropna()

    y = clean_df[outcome_col].values
    x = clean_df[pre_experiment_outcome_col].values
    w = clean_df[treatment_col].values

    var_x = float(np.var(x, ddof=1))
    if var_x < 1e-12:
        theta = 0.0
        var_reduction = 0.0
    else:
        cov_yx = float(np.cov(y, x)[0, 1])
        theta = float(cov_yx / var_x)
        corr_yx = float(np.corrcoef(y, x)[0, 1])
        var_reduction = float(corr_yx ** 2)

    # Compute adjusted outcome
    mean_x = float(np.mean(x))
    y_cuped = y - theta * (x - mean_x)

    ctrl_mask = (w == control_val)
    treat_mask = (w == treatment_val)

    y_ctrl = y_cuped[ctrl_mask]
    y_treat = y_cuped[treat_mask]

    n_ctrl = len(y_ctrl)
    n_treat = len(y_treat)

    if n_ctrl < 2 or n_treat < 2:
        raise ValueError("Insufficient sample size for CUPED estimation.")

    mean_ctrl = float(np.mean(y_ctrl))
    mean_treat = float(np.mean(y_treat))
    var_ctrl = float(np.var(y_ctrl, ddof=1))
    var_treat = float(np.var(y_treat, ddof=1))

    diff = mean_treat - mean_ctrl
    se = float(np.sqrt(var_ctrl / n_ctrl + var_treat / n_treat))

    dof_num = (var_ctrl / n_ctrl + var_treat / n_treat) ** 2
    dof_den = ((var_ctrl / n_ctrl) ** 2) / (n_ctrl - 1) + ((var_treat / n_treat) ** 2) / (n_treat - 1)
    dof = dof_num / dof_den if dof_den > 0 else (n_ctrl + n_treat - 2)

    t_stat = diff / se if se > 0 else 0.0
    p_value = float(2 * (1 - stats.t.cdf(abs(t_stat), df=dof)))

    t_crit = stats.t.ppf(1 - alpha / 2, df=dof)
    ci_low = float(diff - t_crit * se)
    ci_high = float(diff + t_crit * se)

    return {
        "tool": "estimate_cuped",
        "result": {
            "treatment_col": treatment_col,
            "outcome_col": outcome_col,
            "pre_experiment_col": pre_experiment_outcome_col,
            "theta": round(theta, 6),
            "variance_reduction_pct": round(var_reduction * 100.0, 2),
            "effect": round(diff, 6),
            "std_error": round(se, 6),
            "ci_low": round(ci_low, 6),
            "ci_high": round(ci_high, 6),
            "p_value": float(p_value),
            "t_stat": round(float(t_stat), 4),
            "control_mean_adjusted": round(mean_ctrl, 6),
            "treatment_mean_adjusted": round(mean_treat, 6),
            "n_control": n_ctrl,
            "n_treatment": n_treat,
            "alpha": alpha,
        },
        "status": "informational",
    }
