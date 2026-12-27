"""Analysis Planner base interfaces and plan schemas.

Rule (§3, §10 of plan.md):
The planner produces a structured analysis plan specifying design, metrics, estimand, and diagnostics.
Generalized to support both experiment-based and general data-based questions.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional

from causal_agent.data.base import DataSource
from causal_agent.evidence.state import EvidenceState


@dataclass
class AnalysisPlan:
    """Structured plan specifying design, estimand, and diagnostics to run.

    Supports both experiment-based and general data-based analysis.
    When experiment_id is set, the plan routes through experiment-specific pipelines.
    When table_name is set, the plan works with arbitrary data via profiling + auto-detection.
    """

    question: str
    design: str = (
        "descriptive"  # "randomized_experiment" | "panel" | "observational" | "time_series" | "descriptive"
    )
    estimand: str = "ATE"

    # Data source identification (at least one should be set)
    experiment_id: Optional[str] = None
    table_name: Optional[str] = None

    # Column mappings (auto-detected or user-specified)
    treatment: Optional[str] = None
    primary_metric: Optional[str] = None
    outcome_col: Optional[str] = None
    time_col: Optional[str] = None
    unit_col: Optional[str] = None

    # Analysis configuration
    guardrails: List[str] = field(default_factory=list)
    diagnostics: List[str] = field(default_factory=list)
    pre_experiment_metric: Optional[str] = None
    covariates: List[str] = field(default_factory=list)

    # Context from profiling
    analysis_context: Optional[str] = None
    feasible_methods: List[str] = field(default_factory=list)
    profiling_warnings: List[str] = field(default_factory=list)


class AnalysisPlanner(ABC):
    """Abstract planner interface.

    Accepts a question and data source, designs the right statistical analysis,
    and executes it to produce structured evidence.
    """

    @abstractmethod
    def plan(
        self,
        question: str,
        data_source: DataSource,
        experiment_id: Optional[str] = None,
        table_name: Optional[str] = None,
        outcome: Optional[str] = None,
        treatment: Optional[str] = None,
    ) -> AnalysisPlan:
        """Design the right statistical analysis for this question + data."""
        pass

    @abstractmethod
    def execute_plan(self, plan: AnalysisPlan, data_source: DataSource) -> EvidenceState:
        """Execute the statistical runtime according to plan and construct EvidenceState."""
        pass
