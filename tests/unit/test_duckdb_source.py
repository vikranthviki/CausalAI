"""Unit tests for DuckDBSource canonical data store."""

import pandas as pd


def test_duckdb_canonical_schema(memory_db):
    """Verify that canonical tables are initialized."""
    schemas = memory_db.schema()
    expected_tables = ["experiments", "assignments", "metrics", "metric_definitions", "guardrails"]
    for tbl in expected_tables:
        assert tbl in schemas, f"Table {tbl} missing in DuckDB schema"


def test_duckdb_data_insert_and_query(memory_db):
    """Test insert and query operations."""
    exp_df = pd.DataFrame(
        [
            {
                "experiment_id": "exp_test_1",
                "name": "Test Experiment",
                "start_date": pd.Timestamp("2026-01-01"),
                "end_date": pd.Timestamp("2026-01-14"),
                "treatment": "variant_b",
                "control": "control",
            }
        ]
    )
    memory_db.insert_dataframe("experiments", exp_df)

    res = memory_db.query("SELECT * FROM experiments WHERE experiment_id = 'exp_test_1'")
    assert len(res) == 1
    assert res.iloc[0]["name"] == "Test Experiment"
