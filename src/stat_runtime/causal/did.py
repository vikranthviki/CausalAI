"""Difference-in-Differences (DiD) causal estimator.

Rule (§1 & §5 of plan.md):
Thin wrapper over StatsPAI / statsmodels - no custom estimators.
Returns structured measurements, never verdicts.
"""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def estimate_did(
    df: pd.DataFrame,
    outcome_col: str,
    treatment_group_col: str,  # 1 if in treatment group, 0 if in control group
    post_period_col: str,      # 1 if post-intervention, 0 if pre-intervention
    unit_id_col: Optional[str] = None,
    covariates: Optional[List[str]] = None,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Estimate standard 2x2 Difference-in-Differences (DiD).

    Model: Y = beta_0 + beta_1 * Group + beta_2 * Post + beta_3 * (Group * Post) + gamma'X + epsilon
    where beta_3 is the DiD ATE.
    """
    clean_df = df.copy()
    req_cols = [outcome_col, treatment_group_col, post_period_col]
    if covariates:
        req_cols.extend(covariates)
    if unit_id_col:
        req_cols.append(unit_id_col)

    clean_df = clean_df.dropna(subset=req_cols)
    if len(clean_df) < 10:
        raise ValueError("Insufficient sample size for DiD estimation.")

    formula = f"{outcome_col} ~ {treatment_group_col} * {post_period_col}"
    if covariates:
        cov_formula = " + ".join(covariates)
        formula = f"{formula} + {cov_formula}"

    # Fit OLS with robust (HC1) or cluster-robust standard errors
    if unit_id_col and unit_id_col in clean_df.columns and clean_df[unit_id_col].nunique() > 1:
        model = smf.ols(formula=formula, data=clean_df)
        results = model.fit(cov_type="cluster", cov_kwds={"groups": clean_df[unit_id_col]})
        cov_type = "cluster_robust"
    else:
        model = smf.ols(formula=formula, data=clean_df)
        results = model.fit(cov_type="HC1")
        cov_type = "robust_HC1"

    # Identify interaction term in results params
    interaction_term = f"{treatment_group_col}:{post_period_col}"
    if interaction_term not in results.params:
        interaction_term = f"{post_period_col}:{treatment_group_col}"
        if interaction_term not in results.params:
            # Look for any matching term
            for term in results.params.index:
                if treatment_group_col in term and post_period_col in term and ":" in term:
                    interaction_term = term
                    break

    if interaction_term in results.params:
        did_effect = float(results.params[interaction_term])
        did_se = float(results.bse[interaction_term])
        did_pvalue = float(results.pvalues[interaction_term])
        ci = results.conf_int(alpha=alpha).loc[interaction_term]
        ci_low = float(ci[0])
        ci_high = float(ci[1])
        t_stat = float(results.tvalues[interaction_term])
    else:
        raise ValueError("Interaction term could not be extracted from DiD regression.")

    return {
        "tool": "estimate_did",
        "result": {
            "design": "difference_in_differences",
            "outcome_col": outcome_col,
            "treatment_group_col": treatment_group_col,
            "post_period_col": post_period_col,
            "effect": round(did_effect, 6),
            "std_error": round(did_se, 6),
            "ci_low": round(ci_low, 6),
            "ci_high": round(ci_high, 6),
            "p_value": float(did_pvalue),
            "t_stat": round(t_stat, 4),
            "cov_type": cov_type,
            "r_squared": round(float(results.rsquared), 4),
            "n_observations": int(results.nobs),
            "covariates_included": covariates if covariates else [],
            "alpha": alpha,
        },
        "status": "informational",
    }
