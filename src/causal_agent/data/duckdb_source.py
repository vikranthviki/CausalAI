import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import duckdb
import pandas as pd

from causal_agent.data.base import DataSource

CANONICAL_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id VARCHAR PRIMARY KEY,
    name VARCHAR NOT NULL,
    start_date TIMESTAMP NOT NULL,
    end_date TIMESTAMP,
    treatment VARCHAR NOT NULL,
    control VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS assignments (
    user_id VARCHAR NOT NULL,
    experiment_id VARCHAR NOT NULL,
    variant VARCHAR NOT NULL,
    assigned_at TIMESTAMP NOT NULL,
    PRIMARY KEY (user_id, experiment_id)
);

CREATE TABLE IF NOT EXISTS metrics (
    user_id VARCHAR NOT NULL,
    metric_name VARCHAR NOT NULL,
    metric_value DOUBLE NOT NULL,
    timestamp TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS metric_definitions (
    metric_name VARCHAR PRIMARY KEY,
    definition VARCHAR NOT NULL,
    "window" VARCHAR NOT NULL,
    aggregation VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS guardrails (
    experiment_id VARCHAR NOT NULL,
    metric_name VARCHAR NOT NULL,
    direction VARCHAR NOT NULL,
    threshold DOUBLE NOT NULL,
    PRIMARY KEY (experiment_id, metric_name)
);
"""


class DuckDBSource(DataSource):
    """DuckDB data source connecting to in-memory or on-disk database."""

    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        self.conn = duckdb.connect(db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        """Initialize the canonical schema tables."""
        self.conn.execute(CANONICAL_SCHEMA_SQL)

    def query(self, sql: str, params: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
        """Execute SQL query in DuckDB and return DataFrame."""
        if params:
            return self.conn.execute(sql, params).df()
        return self.conn.execute(sql).df()

    def schema(self, table_name: Optional[str] = None) -> Dict[str, Any]:
        """Get schema information from DuckDB."""
        if table_name:
            df = self.conn.execute(f"DESCRIBE {table_name}").df()
            return {
                "table": table_name,
                "columns": [
                    {"name": row["column_name"], "type": row["column_type"]}
                    for _, row in df.iterrows()
                ],
            }
        else:
            tables_df = self.conn.execute("SHOW TABLES").df()
            all_schemas = {}
            for tbl in tables_df["name"]:
                col_df = self.conn.execute(f"DESCRIBE {tbl}").df()
                all_schemas[tbl] = [
                    {"name": row["column_name"], "type": row["column_type"]}
                    for _, row in col_df.iterrows()
                ]
            return all_schemas

    def sample(self, table_name: str, n: int = 5) -> pd.DataFrame:
        """Sample n rows from table."""
        return self.conn.execute(f"SELECT * FROM {table_name} LIMIT {int(n)}").df()

    # --- General data access methods (new) ---

    def load_file(self, file_path: str, table_name: Optional[str] = None) -> str:
        """Load a CSV or Parquet file into DuckDB. Returns the table name.

        Uses DuckDB's built-in read_csv_auto / read_parquet for zero-config ingestion.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {file_path}")

        name = table_name or path.stem.replace("-", "_").replace(" ", "_")
        ext = path.suffix.lower()

        # Use forward slashes for DuckDB path compatibility
        safe_path = str(path).replace("\\", "/")

        if ext == ".csv":
            self.conn.execute(
                f"CREATE OR REPLACE TABLE \"{name}\" AS SELECT * FROM read_csv_auto('{safe_path}')"
            )
        elif ext in (".parquet", ".pq"):
            self.conn.execute(
                f"CREATE OR REPLACE TABLE \"{name}\" AS SELECT * FROM read_parquet('{safe_path}')"
            )
        else:
            raise ValueError(f"Unsupported file format '{ext}'. Supported: .csv, .parquet, .pq")

        return name

    def load_records(
        self,
        records: List[Dict[str, Any]],
        table_name: Optional[str] = None,
    ) -> str:
        """Load in-memory record dictionaries directly into DuckDB. Returns table name.

        Ideal for multi-MCP tandem orchestration where upstream MCPs (Snowflake,
        PostgreSQL, BigQuery) return rows/dictionaries.
        """
        if not records:
            raise ValueError("records list cannot be empty")

        df = pd.DataFrame(records)
        name = table_name or f"mcp_streamed_data_{int(pd.Timestamp.now().timestamp() * 1000)}"
        self.conn.register("temp_stream_df", df)
        self.conn.execute(f'CREATE OR REPLACE TABLE "{name}" AS SELECT * FROM temp_stream_df')
        self.conn.unregister("temp_stream_df")
        return name

    def load_json(
        self,
        json_str: str,
        table_name: Optional[str] = None,
    ) -> str:
        """Load a JSON string or JSON array directly into DuckDB. Returns table name.

        Supports standard JSON arrays `[{"col1": val, ...}, ...]` or DuckDB's
        `read_json_auto`.
        """
        if not json_str or not json_str.strip():
            raise ValueError("json_str cannot be empty")

        name = table_name or f"mcp_json_data_{int(pd.Timestamp.now().timestamp() * 1000)}"
        try:
            parsed = json.loads(json_str)
            if isinstance(parsed, list):
                return self.load_records(parsed, table_name=name)
            elif isinstance(parsed, dict):
                # If dict of records or columnar dict
                df = pd.DataFrame(parsed)
                return self.load_records(df.to_dict(orient="records"), table_name=name)
        except Exception:
            # Fallback to duckdb json reader
            self.conn.execute(
                f"CREATE OR REPLACE TABLE \"{name}\" AS SELECT * FROM read_json_auto('{json_str}')"
            )
            return name

        return name

    def attach_database(
        self,
        connection_string: str,
        db_type: str = "sqlite",
        alias: Optional[str] = None,
    ) -> str:
        """Attach an external SQLite or PostgreSQL database directly to DuckDB.

        Allows zero-copy querying against existing production database files/servers.
        """
        db_alias = alias or f"attached_{db_type}"
        if db_type.lower() == "sqlite":
            safe_conn = connection_string.replace("\\", "/")
            self.conn.execute(f"ATTACH '{safe_conn}' AS {db_alias} (TYPE SQLITE)")
        elif db_type.lower() in ("postgres", "postgresql"):
            try:
                self.conn.execute("INSTALL postgres; LOAD postgres;")
            except Exception:
                pass
            self.conn.execute(f"ATTACH '{connection_string}' AS {db_alias} (TYPE POSTGRES)")
        else:
            self.conn.execute(f"ATTACH '{connection_string}' AS {db_alias}")
        return db_alias

    def get_table_data(self, table_name: str) -> pd.DataFrame:
        """Return full table contents as a DataFrame."""
        return self.conn.execute(f'SELECT * FROM "{table_name}"').df()

    def list_tables(self) -> List[str]:
        """List all available table names."""
        df = self.conn.execute("SHOW TABLES").df()
        return df["name"].tolist()

    # --- Experiment-specific methods (existing) ---

    def get_experiment_data(self, experiment_id: str, metric_name: str) -> pd.DataFrame:
        """Join assignments, metrics, and experiments for an experiment and outcome metric."""
        sql = """
        SELECT
            a.user_id,
            a.experiment_id,
            a.variant,
            a.assigned_at,
            e.treatment,
            e.control,
            CASE WHEN a.variant = e.treatment THEN 1 ELSE 0 END AS is_treated,
            COALESCE(m.metric_value, 0.0) AS metric_value,
            m.timestamp AS metric_timestamp
        FROM assignments a
        JOIN experiments e ON a.experiment_id = e.experiment_id
        LEFT JOIN (
            SELECT user_id, metric_value, timestamp
            FROM metrics
            WHERE metric_name = $metric_name
        ) m ON a.user_id = m.user_id
        WHERE a.experiment_id = $experiment_id
        """
        return self.conn.execute(
            sql, {"experiment_id": experiment_id, "metric_name": metric_name}
        ).df()

    def get_guardrails(self, experiment_id: str) -> List[Dict[str, Any]]:
        """Fetch guardrail configurations for an experiment."""
        sql = "SELECT metric_name, direction, threshold FROM guardrails WHERE experiment_id = $experiment_id"
        df = self.conn.execute(sql, {"experiment_id": experiment_id}).df()
        return df.to_dict(orient="records")

    def insert_dataframe(self, table_name: str, df: pd.DataFrame) -> None:
        """Insert a pandas DataFrame into a canonical table."""
        self.conn.register("temp_df", df)
        self.conn.execute(f"INSERT INTO {table_name} SELECT * FROM temp_df")
        self.conn.unregister("temp_df")

    def close(self) -> None:
        """Close DuckDB connection."""
        self.conn.close()
