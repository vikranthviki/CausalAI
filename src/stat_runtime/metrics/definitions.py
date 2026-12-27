"""Metric definitions, aggregation logic, and guardrail structures.

Rule (§4 & §5 of plan.md):
Canonical data model for metrics, windows, aggregations, and guardrails.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional

import pandas as pd


class AggregationType(str, Enum):
    SUM = "sum"
    MEAN = "mean"
    COUNT = "count"
    RATE = "rate"
    MAX = "max"
    MIN = "min"


class GuardrailDirection(str, Enum):
    GREATER_THAN = "greater_than"  # Regression if value decreases below threshold
    LESS_THAN = "less_than"  # Regression if value increases above threshold
    MAX_DROP_PCT = "max_drop_pct"  # Regression if relative drop exceeds threshold
    MAX_INCREASE_PCT = "max_increase_pct"


@dataclass
class MetricDefinition:
    """Definition of a business or experiment metric."""

    metric_name: str
    definition: str
    window: str  # e.g., "7d", "14d", "30d"
    aggregation: AggregationType = AggregationType.MEAN
    is_guardrail: bool = False
    unit: str = ""


@dataclass
class GuardrailRule:
    """Guardrail rule attached to an experiment or business metric."""

    experiment_id: str
    metric_name: str
    direction: GuardrailDirection
    threshold: float  # e.g. -0.01 (-1.0% drop maximum)
    description: str = ""


def compute_metric_aggregate(
    df: pd.DataFrame,
    metric_col: str,
    agg_type: AggregationType,
    group_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute aggregated metric values per group or overall."""
    if group_col and group_col in df.columns:
        if agg_type == AggregationType.MEAN or agg_type == AggregationType.RATE:
            grouped = (
                df.groupby(group_col)[metric_col]
                .agg(["mean", "std", "count"])
                .to_dict(orient="index")
            )
        elif agg_type == AggregationType.SUM:
            grouped = (
                df.groupby(group_col)[metric_col].agg(["sum", "count"]).to_dict(orient="index")
            )
        else:
            grouped = df.groupby(group_col)[metric_col].agg(["count"]).to_dict(orient="index")
        return {"metric": metric_col, "aggregation": agg_type.value, "grouped": grouped}
    else:
        val = (
            float(df[metric_col].mean())
            if agg_type in [AggregationType.MEAN, AggregationType.RATE]
            else float(df[metric_col].sum())
        )
        return {"metric": metric_col, "aggregation": agg_type.value, "value": val, "n": len(df)}
