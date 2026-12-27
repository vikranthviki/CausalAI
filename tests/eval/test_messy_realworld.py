"""Messy real-world data stress tests for CausalMCPServer and profiling."""

import numpy as np
import pandas as pd

from causal_agent.server.mcp_server import CausalMCPServer


def test_strongly_confounded_observational_csv(tmp_path, memory_db):
    """Naive mean diff is +5.0, but true causal effect after DML adjustment is -3.0."""
    rng = np.random.default_rng(123)
    n = 800
    confounder = rng.normal(50.0, 10.0, n)
    propensity = 1.0 / (1.0 + np.exp(-(0.12 * (confounder - 50.0))))
    treatment = rng.binomial(1, np.clip(propensity, 0.08, 0.92))
    # Strong positive confounder (+0.8 * confounder) masks -3.0 true treatment effect
    outcome = 10.0 + 0.8 * confounder - 3.0 * treatment + rng.normal(0.0, 1.5, n)

    df = pd.DataFrame(
        {
            "user_id": [f"usr_{i}" for i in range(n)],
            "treatment": treatment,
            "revenue": outcome,
            "cov_loyalty_score": confounder,
        }
    )
    csv_path = tmp_path / "messy_confounded.csv"
    df.to_csv(csv_path, index=False)

    server = CausalMCPServer(data_source=memory_db)
    res = server.analyze_question(
        question="What is the causal impact of treatment on revenue?",
        file_path=str(csv_path),
        table_name="messy_confounded",
    )

    assert res["analysis_design"] == "observational"
    assert res["verdict"] not in ("rollout", "likely_positive")
    assert res["effect_estimate"]["effect"] < -1.0


def test_categorical_confounders_dirty_nulls_and_outliers(tmp_path, memory_db):
    """Dirty CSV with string nulls ('N/A', 'null'), categorical confounders, and extreme outliers."""
    rng = np.random.default_rng(456)
    n = 600
    regions = rng.choice(["us", "eu", "apac"], size=n, p=[0.4, 0.35, 0.25])
    reg_effect = np.where(regions == "us", 15.0, np.where(regions == "eu", 5.0, 0.0))
    propensity = np.where(regions == "us", 0.75, np.where(regions == "eu", 0.45, 0.20))
    treatment = rng.binomial(1, propensity)

    revenue = 20.0 + reg_effect + 4.0 * treatment + rng.normal(0, 2.0, n)
    # Inject heavy-tailed whale outliers
    revenue[0] = 5000.0
    revenue[1] = 4500.0

    # Inject string nulls into numeric column
    rev_str = [f"{v:.2f}" for v in revenue]
    rev_str[5] = "N/A"
    rev_str[10] = "null"
    rev_str[15] = ""

    df = pd.DataFrame(
        {
            "customer_id": range(1, n + 1),
            "region": regions,
            "variant": treatment,
            "revenue": rev_str,
            "free_text_notes": [f"Customer note #{i} with random text" for i in range(n)],
        }
    )
    csv_path = tmp_path / "messy_dirty.csv"
    df.to_csv(csv_path, index=False)

    server = CausalMCPServer(data_source=memory_db)
    res = server.analyze_question(
        question="Does variant increase revenue?",
        file_path=str(csv_path),
        table_name="messy_dirty",
    )

    assert res["analysis_design"] == "observational"
    assert res["effect_estimate"]["effect"] > 0.0
    summary_text = res["evidence_summary"].lower()
    assert "outlier" in summary_text or "categorical" in summary_text
