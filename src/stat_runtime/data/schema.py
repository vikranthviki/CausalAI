"""Data schema definitions for statistical runtime."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import pandas as pd


@dataclass
class ColumnProfile:
    """Statistical profile of a dataset column."""
    name: str
    dtype: str
    missing_count: int
    missing_rate: float
    unique_count: int
    is_numeric: bool
    is_datetime: bool
    summary: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetProfile:
    """Profile of a dataset including detected design structure."""
    num_rows: int
    num_cols: int
    columns: Dict[str, ColumnProfile]
    data_type: str  # "cross_sectional" | "time_series" | "panel"
    unit_id_col: Optional[str] = None
    time_col: Optional[str] = None
    candidate_confounders: List[str] = field(default_factory=list)
    candidate_mediators: List[str] = field(default_factory=list)
    candidate_colliders: List[str] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)
