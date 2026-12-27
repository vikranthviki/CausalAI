"""Time-series trend analysis and structural break detection.

New module for answering questions like "Why is revenue falling?" when
the data is pure time-series with no treatment variable.

Rule (§5 of plan.md):
Returns structured measurements, never verdicts.
"""

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats


def analyze_trend(
    df: pd.DataFrame,
    outcome_col: str,
    time_col: str,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Analyze time-series trend via linear regression on the time index.

    Returns structured measurements: slope, intercept, R², p-value, direction.
    """
    work_df = df[[time_col, outcome_col]].dropna().copy()
    if len(work_df) < 5:
        raise ValueError("Insufficient data points for trend analysis (need >= 5).")

    # Convert time to numeric ordinal for regression
    if pd.api.types.is_datetime64_any_dtype(work_df[time_col]):
        t_numeric = (work_df[time_col] - work_df[time_col].min()).dt.total_seconds().values
    else:
        t_numeric = pd.to_numeric(work_df[time_col], errors="coerce").values
        if np.isnan(t_numeric).all():
            t_numeric = np.arange(len(work_df), dtype=float)

    y = work_df[outcome_col].values.astype(float)

    slope, intercept, r_value, p_value, std_err = stats.linregress(t_numeric, y)

    # Determine direction
    if p_value < alpha:
        direction = "increasing" if slope > 0 else "decreasing"
    else:
        direction = "flat"

    # Overall change
    y_start = float(y[: max(1, len(y) // 10)].mean())
    y_end = float(y[-max(1, len(y) // 10) :].mean())
    pct_change = ((y_end - y_start) / abs(y_start) * 100) if abs(y_start) > 1e-12 else 0.0

    return {
        "tool": "analyze_trend",
        "result": {
            "outcome_col": outcome_col,
            "time_col": time_col,
            "n_observations": len(work_df),
            "trend_slope": round(float(slope), 6),
            "trend_intercept": round(float(intercept), 6),
            "trend_r_squared": round(float(r_value**2), 4),
            "trend_p_value": float(p_value),
            "trend_std_error": round(float(std_err), 6),
            "trend_direction": direction,
            "overall_pct_change": round(pct_change, 2),
            "start_value": round(y_start, 4),
            "end_value": round(y_end, 4),
            "alpha": alpha,
        },
        "status": "informational",
    }


def detect_structural_breaks(
    df: pd.DataFrame,
    outcome_col: str,
    time_col: str,
    min_segment_size: int = 10,
    significance_threshold: float = 0.01,
) -> Dict[str, Any]:
    """Detect structural breaks (change points) in a time-series using CUSUM-style detection.

    Scans for points where the mean shifts significantly using a rolling window comparison.
    Returns structured measurements with break locations and magnitudes.
    """
    work_df = df[[time_col, outcome_col]].dropna().sort_values(time_col).reset_index(drop=True)
    n = len(work_df)

    if n < 2 * min_segment_size:
        return {
            "tool": "detect_structural_breaks",
            "result": {
                "outcome_col": outcome_col,
                "n_observations": n,
                "breaks": [],
                "message": f"Insufficient data for structural break detection (need >= {2 * min_segment_size} observations).",
            },
            "status": "informational",
        }

    y = work_df[outcome_col].values.astype(float)
    breaks: List[Dict[str, Any]] = []

    # Scan for structural breaks using two-sample t-test at each candidate point
    best_stat = 0.0
    best_idx = -1
    best_pval = 1.0

    for i in range(min_segment_size, n - min_segment_size):
        left = y[:i]
        right = y[i:]
        t_stat, p_val = stats.ttest_ind(left, right, equal_var=False)
        if abs(t_stat) > abs(best_stat):
            best_stat = float(t_stat)
            best_idx = i
            best_pval = float(p_val)

    if best_idx >= 0 and best_pval < significance_threshold:
        left_mean = float(y[:best_idx].mean())
        right_mean = float(y[best_idx:].mean())
        shift = right_mean - left_mean

        # Get the time value at break point
        break_time = work_df.iloc[best_idx][time_col]
        if pd.api.types.is_datetime64_any_dtype(work_df[time_col]):
            break_time_str = str(break_time)
        else:
            break_time_str = str(break_time)

        breaks.append(
            {
                "index": best_idx,
                "time_value": break_time_str,
                "left_mean": round(left_mean, 4),
                "right_mean": round(right_mean, 4),
                "shift": round(shift, 4),
                "t_statistic": round(best_stat, 4),
                "p_value": best_pval,
            }
        )

        # Recursively check for a second break in the larger segment
        if best_idx > 2 * min_segment_size:
            left_y = y[:best_idx]
            sub_best_stat = 0.0
            sub_best_idx = -1
            sub_best_pval = 1.0
            for j in range(min_segment_size, len(left_y) - min_segment_size):
                t_s, p_s = stats.ttest_ind(left_y[:j], left_y[j:], equal_var=False)
                if abs(t_s) > abs(sub_best_stat):
                    sub_best_stat = float(t_s)
                    sub_best_idx = j
                    sub_best_pval = float(p_s)
            if sub_best_idx >= 0 and sub_best_pval < significance_threshold:
                sub_left_mean = float(left_y[:sub_best_idx].mean())
                sub_right_mean = float(left_y[sub_best_idx:].mean())
                sub_break_time = work_df.iloc[sub_best_idx][time_col]
                breaks.insert(
                    0,
                    {
                        "index": sub_best_idx,
                        "time_value": str(sub_break_time),
                        "left_mean": round(sub_left_mean, 4),
                        "right_mean": round(sub_right_mean, 4),
                        "shift": round(float(sub_right_mean - sub_left_mean), 4),
                        "t_statistic": round(sub_best_stat, 4),
                        "p_value": sub_best_pval,
                    },
                )

    return {
        "tool": "detect_structural_breaks",
        "result": {
            "outcome_col": outcome_col,
            "n_observations": n,
            "breaks": breaks,
            "n_breaks_detected": len(breaks),
            "significance_threshold": significance_threshold,
        },
        "status": "informational",
    }
