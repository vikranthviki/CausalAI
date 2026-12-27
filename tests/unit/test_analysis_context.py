"""Unit tests for dataset analysis context detection."""

import numpy as np
import pandas as pd

from stat_runtime.data.profiling import detect_analysis_context


def test_detect_experiment_context():
    """Verify experiment context detection when treatment and outcome exist."""
    df = pd.DataFrame(
        {
            "user_id": [f"u_{i}" for i in range(100)],
            "variant": ["control" if i % 2 == 0 else "treatment" for i in range(100)],
            "conversion": np.random.binomial(1, 0.2, 100),
        }
    )
    res = detect_analysis_context(df)
    ctx = res["result"]
    assert ctx["analysis_context"] == "experiment"
    assert ctx["has_experiment_structure"] is True
    assert ctx["best_treatment_col"] == "variant"
    assert "conversion" in ctx["outcome_candidates"]


def test_detect_timeseries_context():
    """Verify time series context detection when date exists without treatment."""
    df = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=60, freq="D"),
            "revenue": np.random.normal(1000, 50, 60),
        }
    )
    res = detect_analysis_context(df, question="Why is revenue falling?")
    ctx = res["result"]
    assert ctx["analysis_context"] == "time_series"
    assert ctx["has_experiment_structure"] is False
    assert "trend_analysis" in ctx["feasible_methods"]
    assert "revenue" in ctx["outcome_candidates"]


def test_detect_panel_context():
    """Verify panel context detection when user and time are repeated."""
    df = pd.DataFrame(
        {
            "user_id": [f"u_{i % 10}" for i in range(50)],
            "date": [f"2026-01-0{i // 10 + 1}" for i in range(50)],
            "variant": [1 if (i % 10) >= 5 else 0 for i in range(50)],
            "revenue": np.random.normal(50, 5, 50),
        }
    )
    res = detect_analysis_context(df)
    ctx = res["result"]
    assert ctx["analysis_context"] == "panel_did"
    assert "did" in ctx["feasible_methods"]


def test_detect_identifiers_and_excluded_columns():
    """Verify identifier, constant, and high-missingness columns are excluded."""
    n = 100
    df = pd.DataFrame(
        {
            "customer_id": range(1, n + 1),  # sequential ID
            "uuid_code": [f"user_{i:04d}" for i in range(n)],  # string ID
            "is_treated": np.random.binomial(1, 0.5, n),
            "purchased": np.random.binomial(1, 0.2, n),
            "age": np.random.randint(18, 70, n),  # valid confounder
            "constant_platform": ["web"] * n,  # zero variance
            "rare_notes": [None if i > 5 else f"note_{i}" for i in range(n)],  # >85% missing
            "free_text_feedback": [
                f"Feedback sentence with details {i}" for i in range(n)
            ],  # high cardinality text
        }
    )
    res = detect_analysis_context(df)
    ctx = res["result"]

    # Identifiers detected
    assert "customer_id" in ctx["identifier_columns"]
    assert "uuid_code" in ctx["identifier_columns"]

    # Constants detected
    assert "constant_platform" in ctx["constant_columns"]

    # Excluded columns map populated
    assert "customer_id" in ctx["excluded_columns"]
    assert "uuid_code" in ctx["excluded_columns"]
    assert "constant_platform" in ctx["excluded_columns"]
    assert "rare_notes" in ctx["excluded_columns"]
    assert "free_text_feedback" in ctx["excluded_columns"]

    # Valid confounder retained, excluded columns not in confounders
    assert "age" in ctx["confounder_candidates"]
    for exc_col in ctx["excluded_columns"]:
        assert exc_col not in ctx["confounder_candidates"]
