"""DataSource abstract interface.

Rule (§4 of plan.md):
DataSource is an interface (query(), schema(), sample()) with a DuckDBSource implementation in v1.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import pandas as pd


class DataSource(ABC):
    """Abstract data source interface for querying experiment and metric data."""

    @abstractmethod
    def query(self, sql: str, params: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
        """Execute a SQL query and return results as a pandas DataFrame."""
        pass

    @abstractmethod
    def schema(self, table_name: Optional[str] = None) -> Dict[str, Any]:
        """Return schema information for tables or a specific table."""
        pass

    @abstractmethod
    def sample(self, table_name: str, n: int = 5) -> pd.DataFrame:
        """Return a random or head sample of n rows from a given table."""
        pass

    @abstractmethod
    def load_file(self, file_path: str, table_name: Optional[str] = None) -> str:
        """Load a CSV or Parquet file into the data source. Returns the table name."""
        pass

    @abstractmethod
    def get_table_data(self, table_name: str) -> pd.DataFrame:
        """Return full table contents as a DataFrame."""
        pass

    @abstractmethod
    def list_tables(self) -> List[str]:
        """List all available table names in the data source."""
        pass

    @abstractmethod
    def get_experiment_data(self, experiment_id: str, metric_name: str) -> pd.DataFrame:
        """Join assignments, metrics, and experiments for a given experiment and metric."""
        pass

    @abstractmethod
    def get_guardrails(self, experiment_id: str) -> List[Dict[str, Any]]:
        """Return guardrail definitions for a specific experiment."""
        pass
