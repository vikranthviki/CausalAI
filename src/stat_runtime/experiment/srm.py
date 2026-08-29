"""Sample Ratio Mismatch (SRM) diagnostic.

Rule (§5 of plan.md):
Returns structured measurements, never verdicts.
"""

from typing import Any, Dict, List, Optional
import numpy as np
from scipy import stats


def check_srm(
    observed_counts: List[int],
    expected_weights: Optional[List[float]] = None,
    variant_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Perform Chi-Square goodness-of-fit test for Sample Ratio Mismatch (SRM).

    Args:
        observed_counts: List of observed unit counts per variant.
        expected_weights: Expected ratio or split proportions (default: equal split).
        variant_names: Names for each variant (default: ["control", "treatment", ...]).

    Returns:
        Structured measurement dictionary.
    """
    k = len(observed_counts)
    if k < 2:
        raise ValueError("At least two variants are required for SRM check.")

    if expected_weights is None:
        expected_weights = [1.0 / k] * k
    else:
        weight_sum = sum(expected_weights)
        expected_weights = [w / weight_sum for w in expected_weights]

    total_observed = sum(observed_counts)
    expected_counts = [w * total_observed for w in expected_weights]

    chi2_stat, p_val = stats.chisquare(f_obs=observed_counts, f_exp=expected_counts)

    if variant_names is None:
        if k == 2:
            variant_names = ["control", "treatment"]
        else:
            variant_names = [f"variant_{i}" for i in range(k)]

    observed_proportions = [c / total_observed if total_observed > 0 else 0.0 for c in observed_counts]

    sample_counts_dict = {
        name: int(count) for name, count in zip(variant_names, observed_counts)
    }

    return {
        "tool": "check_srm",
        "result": {
            "variant_names": variant_names,
            "sample_counts": sample_counts_dict,
            "total_sample_size": int(total_observed),
            "expected_ratio": [round(float(w), 4) for w in expected_weights],
            "observed_ratio": [round(float(p), 4) for p in observed_proportions],
            "chi2_stat": round(float(chi2_stat), 4),
            "p_value": float(p_val),
            "degrees_of_freedom": k - 1,
        },
        "status": "informational",
    }
