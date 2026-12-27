"""Unit tests for question-first MCP server interface."""

import json

import pytest

from causal_agent.server.mcp_server import CausalMCPServer, mcp


def test_mcp_server_analyze_question(populated_db):
    """Verify analyze_question works with experiment data in the canonical schema."""
    db, scenarios = populated_db
    server = CausalMCPServer(data_source=db)

    # Load experiment data into a general table for testing
    exp_data = db.get_experiment_data("exp_01_clean_win", "conversion")
    db.conn.register("exp_df", exp_data)
    db.conn.execute("CREATE OR REPLACE TABLE exp01_data AS SELECT * FROM exp_df")
    db.conn.unregister("exp_df")

    result = server.analyze_question(
        question="Does the treatment improve conversion?",
        table_name="exp01_data",
        outcome="metric_value",
        treatment="is_treated",
    )
    assert "verdict" in result
    assert "probability_of_positive_effect" in result
    assert "summary" in result
    assert result["analysis_design"] in (
        "randomized_experiment",
        "observational",
        "panel",
        "time_series",
        "descriptive",
    )


def test_mcp_server_profile_data(populated_db):
    """Verify profile_data returns data structure and candidate columns."""
    db, scenarios = populated_db
    server = CausalMCPServer(data_source=db)

    # Create a simple table
    import numpy as np
    import pandas as pd

    df = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=50, freq="D"),
            "revenue": np.random.randn(50).cumsum() + 100,
            "user_count": np.random.randint(50, 200, 50),
        }
    )
    db.conn.register("test_df", df)
    db.conn.execute("CREATE OR REPLACE TABLE test_revenue AS SELECT * FROM test_df")
    db.conn.unregister("test_df")

    result = server.profile_data(table_name="test_revenue")
    assert result["total_rows"] == 50
    assert result["data_type"] in ("cross_sectional", "time_series", "panel")
    assert "column_profiles" in result
    assert "revenue" in result["column_profiles"]


def test_mcp_server_estimate_causal_effect(populated_db):
    """Verify estimate_causal_effect runs direct estimation."""
    db, scenarios = populated_db
    server = CausalMCPServer(data_source=db)

    # Create observational data
    import numpy as np
    import pandas as pd

    np.random.seed(42)
    n = 200
    treatment = np.random.binomial(1, 0.5, n)
    covariate = np.random.randn(n)
    outcome = 0.5 * treatment + 0.3 * covariate + np.random.randn(n) * 0.5
    df = pd.DataFrame(
        {
            "treatment": treatment,
            "outcome_value": outcome,
            "covariate_1": covariate,
        }
    )
    db.conn.register("obs_df", df)
    db.conn.execute("CREATE OR REPLACE TABLE obs_data AS SELECT * FROM obs_df")
    db.conn.unregister("obs_df")

    result = server.estimate_causal_effect(
        treatment="treatment",
        outcome="outcome_value",
        table_name="obs_data",
    )
    assert "verdict" in result
    assert "effect_estimate" in result
    assert "probability_of_positive_effect" in result


def test_mcp_server_streamed_records_analysis():
    """Verify MCP server analyzes streamed record dictionaries from an upstream MCP."""
    server = CausalMCPServer()
    # Mocking rows returned by Snowflake / Postgres MCP query
    streamed_records = [
        {
            "user_id": f"u_{i}",
            "is_treated": i % 2,
            "revenue": 50.0 + (10.0 if i % 2 == 1 else 0.0) + (i % 5),
        }
        for i in range(100)
    ]
    result = server.analyze_question(
        question="Did the treatment increase revenue?",
        data_records=streamed_records,
        outcome="revenue",
        treatment="is_treated",
    )
    assert result["verdict"] in ("rollout", "hold", "investigate")
    assert "probability_of_positive_effect" in result
    assert result["effect_estimate"] is not None


def test_mcp_server_streamed_json_profiling():
    """Verify MCP server profiles JSON payload directly."""
    server = CausalMCPServer()
    json_payload = json.dumps(
        [{"ad_spend": 1000 + i * 50, "sales": 5000 + i * 120, "region": "US"} for i in range(30)]
    )
    result = server.profile_data(data_json=json_payload)
    assert result["total_rows"] == 30
    assert "ad_spend" in result["column_profiles"]
    assert "sales" in result["column_profiles"]


@pytest.mark.asyncio
async def test_fastmcp_registration():
    """Verify new tool registrations on the FastMCP instance."""
    tools = await mcp.list_tools()
    tool_names = [t.name for t in tools]

    assert "analyze_question" in tool_names
    assert "profile_data" in tool_names
    assert "estimate_causal_effect" in tool_names
    assert "attach_database" in tool_names
    # Old experiment tools should NOT be registered
    assert "check_experiment_health" not in tool_names
    assert "analyze_experiment" not in tool_names
