"""Double Machine Learning (DML) causal estimator for observational & conditional settings.

Rule (§1 & §5 of plan.md):
Thin wrapper over StatsPAI / EconML / cross-fitted residualization (Chernozhukov et al. 2018).
Returns structured measurements, never verdicts.
"""

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV
from sklearn.model_selection import KFold


def estimate_dml(
    df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    covariate_cols: List[str],
    n_splits: int = 5,
    model_type: str = "random_forest",
    alpha: float = 0.05,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Estimate Average Treatment Effect using Double Machine Learning (Partially Linear Regression).

    Cross-fitted residual-on-residual regression (DML2):
    1. Fit E[Y|X] -> Y_res = Y - Yhat
    2. Fit E[T|X] -> T_res = T - That
    3. Regress Y_res on T_res without intercept to get causal parameter theta.
    """
    clean_df = df[[treatment_col, outcome_col] + covariate_cols].dropna()
    n = len(clean_df)
    if n < 30:
        raise ValueError(f"Sample size ({n}) is too small for DML estimation.")

    X = clean_df[covariate_cols].values
    y = clean_df[outcome_col].values
    d = clean_df[treatment_col].values

    if model_type == "random_forest":
        base_model_y = RandomForestRegressor(
            n_estimators=100, max_depth=5, random_state=random_state
        )
        base_model_d = RandomForestRegressor(
            n_estimators=100, max_depth=5, random_state=random_state
        )
    elif model_type == "gradient_boosting":
        base_model_y = GradientBoostingRegressor(
            n_estimators=100, max_depth=3, random_state=random_state
        )
        base_model_d = GradientBoostingRegressor(
            n_estimators=100, max_depth=3, random_state=random_state
        )
    else:
        base_model_y = LassoCV(cv=3, random_state=random_state)
        base_model_d = LassoCV(cv=3, random_state=random_state)

    y_res = np.zeros(n)
    d_res = np.zeros(n)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for train_idx, test_idx in kf.split(X):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        d_tr, d_te = d[train_idx], d[test_idx]

        model_y = clone(base_model_y)
        model_y.fit(X_tr, y_tr)
        y_res[test_idx] = y_te - model_y.predict(X_te)

        model_d = clone(base_model_d)
        model_d.fit(X_tr, d_tr)
        d_res[test_idx] = d_te - model_d.predict(X_te)

    # Regress y_res on d_res (no intercept)
    d_var = np.mean(d_res**2)
    if d_var < 1e-12:
        raise ValueError("Treatment variation after conditioning on covariates is virtually zero.")

    theta = np.mean(d_res * y_res) / d_var

    # Influence function for robust standard errors
    psi = (y_res - theta * d_res) * d_res / d_var
    variance = np.mean(psi**2) / n
    se = float(np.sqrt(variance))

    z_stat = theta / se if se > 0 else 0.0
    p_value = float(2 * (1 - stats.norm.cdf(abs(z_stat))))

    z_crit = stats.norm.ppf(1 - alpha / 2)
    ci_low = float(theta - z_crit * se)
    ci_high = float(theta + z_crit * se)

    return {
        "tool": "estimate_dml",
        "result": {
            "design": "double_machine_learning",
            "treatment_col": treatment_col,
            "outcome_col": outcome_col,
            "covariates": covariate_cols,
            "effect": round(float(theta), 6),
            "std_error": round(se, 6),
            "ci_low": round(ci_low, 6),
            "ci_high": round(ci_high, 6),
            "p_value": float(p_value),
            "z_stat": round(float(z_stat), 4),
            "n_observations": n,
            "n_splits": n_splits,
            "nuisance_model": model_type,
            "alpha": alpha,
        },
        "status": "informational",
    }
