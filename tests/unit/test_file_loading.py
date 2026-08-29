"""Unit tests for DuckDBSource file loading and general querying."""

import json
import os
import tempfile
import numpy as np
import pandas as pd
import pytest

from causal_agent.data.duckdb_source import DuckDBSource


def test_duckdb_load_csv():
    """Verify loading CSV into DuckDB and retrieving data."""
    db = DuckDBSource(":memory:")
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w") as f:
        f.write("user_id,revenue,variant\n1,100,0\n2,200,1\n3,150,1\n")
        csv_path = f.name

    try:
        table_name = db.load_file(csv_path)
        assert table_name in db.list_tables()
        df = db.get_table_data(table_name)
        assert len(df) == 3
        assert list(df.columns) == ["user_id", "revenue", "variant"]
    finally:
        if os.path.exists(csv_path):
            os.remove(csv_path)
        db.close()


def test_duckdb_load_parquet():
    """Verify loading Parquet file into DuckDB."""
    db = DuckDBSource(":memory:")
    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as f:
        pq_path = f.name

    try:
        db.conn.execute("CREATE TABLE temp_pq (product_id VARCHAR, sales DOUBLE)")
        db.conn.execute("INSERT INTO temp_pq VALUES ('p1', 10.5), ('p2', 20.0), ('p3', 35.2)")
        safe_path = pq_path.replace("\\", "/")
        db.conn.execute(f"COPY temp_pq TO '{safe_path}' (FORMAT PARQUET)")
        db.conn.execute("DROP TABLE temp_pq")

        table_name = db.load_file(pq_path, table_name="custom_sales")
        assert table_name == "custom_sales"
        df = db.get_table_data("custom_sales")
        assert len(df) == 3
        assert "sales" in df.columns
    finally:
        if os.path.exists(pq_path):
            os.remove(pq_path)
        db.close()


def test_duckdb_load_records():
    """Verify loading in-memory record dictionaries into DuckDB."""
    db = DuckDBSource(":memory:")
    records = [
        {"user_id": "u1", "spend": 45.0, "is_treated": 1},
        {"user_id": "u2", "spend": 20.0, "is_treated": 0},
        {"user_id": "u3", "spend": 55.0, "is_treated": 1},
    ]
    table_name = db.load_records(records, table_name="streamed_users")
    assert table_name == "streamed_users"
    assert table_name in db.list_tables()
    df = db.get_table_data(table_name)
    assert len(df) == 3
    assert list(df.columns) == ["user_id", "spend", "is_treated"]
    db.close()


def test_duckdb_load_json():
    """Verify loading JSON array strings directly into DuckDB."""
    db = DuckDBSource(":memory:")
    json_data = json.dumps([
        {"country": "US", "conversion": 0.12},
        {"country": "CA", "conversion": 0.09},
        {"country": "UK", "conversion": 0.14},
    ])
    table_name = db.load_json(json_data, table_name="json_conversion")
    assert table_name == "json_conversion"
    df = db.get_table_data(table_name)
    assert len(df) == 3
    assert "conversion" in df.columns
    db.close()


def test_duckdb_attach_sqlite():
    """Verify attaching an external SQLite database into DuckDB."""
    import sqlite3
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        sqlite_path = f.name

    try:
        sconn = sqlite3.connect(sqlite_path)
        sconn.execute("CREATE TABLE orders (order_id INT, amount REAL)")
        sconn.execute("INSERT INTO orders VALUES (1, 99.5), (2, 149.0)")
        sconn.commit()
        sconn.close()

        db = DuckDBSource(":memory:")
        alias = db.attach_database(sqlite_path, db_type="sqlite", alias="sqlite_orders")
        assert alias == "sqlite_orders"
        df = db.conn.execute("SELECT * FROM sqlite_orders.orders").df()
        assert len(df) == 2
        assert "amount" in df.columns
        db.close()
    finally:
        if os.path.exists(sqlite_path):
            os.remove(sqlite_path)

