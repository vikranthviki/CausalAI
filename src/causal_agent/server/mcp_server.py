"""Model Context Protocol (MCP) Server for Causal Decision Agent.

Rule (§3, §8, & §10 Phase 6 of plan.md):
- Question-first MCP interface — accepts any business question + data,
  auto-detects data structure, designs the right statistical analysis,
  runs it, and returns probabilistic evidence-backed answers.
- Tools: analyze_question, profile_data, estimate_causal_effect
- Uses FastMCP for clean tool definition and transport handling.
"""

import json
import os
from typing import Any, Dict, List, Optional

from fastmcp import FastMCP

from causal_agent.data.base import DataSource
from causal_agent.data.duckdb_source import DuckDBSource
from causal_agent.decision.engine import DecisionEngine
from causal_agent.planner.deterministic import DeterministicPlanner
from stat_runtime.data.profiling import detect_analysis_context, profile_column


class CausalMCPServer:
    """Question-first causal reasoning engine backend.

    Takes any business question + data, designs and runs statistical
    experiments internally, and returns probabilistic answers.
    """

    def __init__(self, data_source: Optional[DataSource] = None):
        default_db = (
            "causal_decision_agent.db" if os.path.exists("causal_decision_agent.db") else ":memory:"
        )
        self.db = (
            data_source
            if data_source is not None
            else DuckDBSource(os.environ.get("CAUSAL_DB_PATH", default_db))
        )
        self.planner = DeterministicPlanner()
        self.decision_engine = DecisionEngine()

    def _resolve_data(
        self,
        table_name: Optional[str] = None,
        file_path: Optional[str] = None,
        data_json: Optional[str] = None,
        data_records: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """Resolve data source: load in-memory records/JSON, load file, or use table name."""
        if data_records:
            return self.db.load_records(data_records, table_name=table_name)
        if data_json:
            return self.db.load_json(data_json, table_name=table_name)
        if file_path:
            return self.db.load_file(file_path, table_name=table_name)
        if table_name:
            return table_name
        raise ValueError(
            "No data provided. Pass data_json / data_records (from upstream Snowflake/Postgres MCP), "
            "file_path (CSV/Parquet), or table_name (existing table)."
        )

    def analyze_question(
        self,
        question: str,
        table_name: Optional[str] = None,
        file_path: Optional[str] = None,
        data_json: Optional[str] = None,
        data_records: Optional[List[Dict[str, Any]]] = None,
        outcome: Optional[str] = None,
        treatment: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Answer a business question with statistical evidence.

        Takes a question and data, auto-profiles the data, designs the right
        statistical analysis, runs it, and returns a probabilistic answer.
        """
        resolved_table = self._resolve_data(table_name, file_path, data_json, data_records)

        # Plan the analysis
        plan = self.planner.plan(
            question=question,
            data_source=self.db,
            table_name=resolved_table,
            outcome=outcome,
            treatment=treatment,
        )

        # Execute the statistical experiment
        evidence = self.planner.execute_plan(plan, self.db)

        # Interpret results
        decision = self.decision_engine.evaluate(evidence)

        return {
            "question": question,
            "data_source": resolved_table,
            "analysis_design": plan.design,
            "analysis_context": plan.analysis_context,
            "verdict": decision.verdict.value,
            "probability_of_positive_effect": decision.probability_of_positive_effect,
            "confidence": decision.confidence,
            "effect_estimate": decision.primary_metric_effect,
            "diagnostics_passed": decision.diagnostics_passed,
            "summary": decision.summary,
            "reasons": decision.reasons,
            "caveats": decision.caveats,
            "evidence_summary": evidence.render_summary(),
        }

    def profile_data(
        self,
        table_name: Optional[str] = None,
        file_path: Optional[str] = None,
        data_json: Optional[str] = None,
        data_records: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Profile a dataset: detect structure, summarize columns, identify candidates."""
        resolved_table = self._resolve_data(table_name, file_path, data_json, data_records)
        df = self.db.get_table_data(resolved_table)

        context = detect_analysis_context(df)
        ctx = context["result"]

        # Add column-level profiles
        column_profiles = {}
        for col in df.columns:
            cp = profile_column(df[col])
            column_profiles[col] = {
                "dtype": cp.dtype,
                "missing_count": cp.missing_count,
                "missing_rate": round(cp.missing_rate, 4),
                "unique_count": cp.unique_count,
                "is_numeric": cp.is_numeric,
                "is_datetime": cp.is_datetime,
                "summary": cp.summary,
            }

        return {
            "table_name": resolved_table,
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "data_type": ctx["data_type"],
            "analysis_context": ctx["analysis_context"],
            "has_experiment_structure": ctx["has_experiment_structure"],
            "treatment_candidates": ctx["treatment_candidates"],
            "outcome_candidates": ctx["outcome_candidates"],
            "confounder_candidates": ctx["confounder_candidates"],
            "time_candidates": ctx["time_candidates"],
            "identifier_columns": ctx.get("identifier_columns", []),
            "constant_columns": ctx.get("constant_columns", []),
            "excluded_columns": ctx.get("excluded_columns", {}),
            "feasible_methods": ctx["feasible_methods"],
            "warnings": ctx["warnings"],
            "column_profiles": column_profiles,
        }

    def estimate_causal_effect(
        self,
        treatment: str,
        outcome: str,
        table_name: Optional[str] = None,
        file_path: Optional[str] = None,
        data_json: Optional[str] = None,
        data_records: Optional[List[Dict[str, Any]]] = None,
        method: Optional[str] = None,
        covariates: Optional[str] = None,
        time_col: Optional[str] = None,
        unit_col: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Directly estimate a causal effect between treatment and outcome.

        Auto-selects method based on data structure, or use the specified method.
        """
        resolved_table = self._resolve_data(table_name, file_path, data_json, data_records)

        # Build question from parameters
        question = f"What is the causal effect of {treatment} on {outcome}?"
        if method:
            question += f" (method: {method})"

        plan = self.planner.plan(
            question=question,
            data_source=self.db,
            table_name=resolved_table,
            outcome=outcome,
            treatment=treatment,
        )

        # Override design if method explicitly specified
        if method:
            method_lower = method.lower()
            if method_lower in ("did", "difference_in_differences"):
                plan.design = "panel"
                plan.estimand = "DiD_ATT"
                plan.time_col = time_col
                plan.unit_col = unit_col
            elif method_lower in ("dml", "double_machine_learning"):
                plan.design = "observational"
                plan.estimand = "DML_ATE"
            elif method_lower in ("ab_test", "welch", "t_test"):
                plan.design = "randomized_experiment"
                plan.estimand = "ATE"

        # Override covariates if specified
        if covariates:
            plan.covariates = [c.strip() for c in covariates.split(",")]

        if time_col:
            plan.time_col = time_col
        if unit_col:
            plan.unit_col = unit_col

        evidence = self.planner.execute_plan(plan, self.db)
        decision = self.decision_engine.evaluate(evidence)

        return {
            "treatment": treatment,
            "outcome": outcome,
            "method_used": plan.design,
            "verdict": decision.verdict.value,
            "probability_of_positive_effect": decision.probability_of_positive_effect,
            "effect_estimate": decision.primary_metric_effect,
            "confidence": decision.confidence,
            "summary": decision.summary,
            "caveats": decision.caveats,
            "evidence_summary": evidence.render_summary(),
        }

    def attach_database(
        self,
        connection_string: str,
        db_type: str = "sqlite",
        alias: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Attach an external database (SQLite, PostgreSQL) directly into the causal engine."""
        db_alias = self.db.attach_database(connection_string, db_type, alias)
        return {
            "status": "success",
            "database_alias": db_alias,
            "tables": self.db.list_tables(),
            "message": f"Successfully attached {db_type} database as '{db_alias}'.",
        }


# --- FastMCP tool definitions ---

mcp = FastMCP("CausalDecisionAgent")
_default_backend: Optional[CausalMCPServer] = None


def get_backend() -> CausalMCPServer:
    """Lazy initialize default backend to prevent connection locks during module import."""
    global _default_backend
    if _default_backend is None:
        _default_backend = CausalMCPServer()
    return _default_backend


@mcp.tool()
def analyze_question(
    question: str,
    table_name: Optional[str] = None,
    file_path: Optional[str] = None,
    data_json: Optional[str] = None,
    data_records: Optional[List[Dict[str, Any]]] = None,
    outcome: Optional[str] = None,
    treatment: Optional[str] = None,
) -> str:
    """Answer a business or causal question using statistical evidence.

    WHEN TO USE THIS TOOL:
    - Use as the PRIMARY tool when the user asks an open-ended business, causal, or statistical question.
    - MULTI-MCP CHAINING: Upstream MCPs (Snowflake Cortex, PostgreSQL, BigQuery) can pass query results
      directly as `data_json` (JSON array) or `data_records` (list of dictionaries) without saving files.
    - Examples:
        * "Should I increase marketing spend?" (observational/causal question)
        * "Why is revenue falling?" (time-series question)
        * "Should we roll out experiment 142?" (A/B test question)
        * "Does our loyalty program improve customer retention?" (panel/observational question)

    WHAT IT DOES AUTOMATICALLY:
    1. Ingests data from `data_json`, `data_records`, `file_path` (CSV/Parquet), or existing `table_name`.
    2. Runs data profiling to classify data structure (cross-sectional, time-series, panel, experiment).
    3. Formulates a statistical analysis plan selecting the appropriate design (A/B test, DiD, DML, Trend/Break analysis).
    4. Executes statistical runtime estimators (StatsPAI / DoWhy / EconML).
    5. Returns an evidence-backed probabilistic answer with confidence intervals, P(effect > 0), diagnostics, and caveats.

    Args:
        question: The natural language question to answer (e.g. "Should I increase marketing spend?")
        table_name: Name of a table already in the database
        file_path: Absolute or relative path to a CSV (.csv) or Parquet (.parquet, .pq) file
        data_json: Raw JSON string or JSON array from an upstream MCP (e.g. Snowflake/Postgres query result)
        data_records: In-memory list of record dicts (e.g. `[{"user_id": 1, "spend": 10.5, ...}]`)
        outcome: Optional explicit target column name (auto-detected if omitted)
        treatment: Optional explicit treatment/intervention column name (auto-detected if omitted)

    Returns:
        JSON string containing verdict, probability_of_positive_effect, effect_estimate, confidence, summary, reasons, caveats, and evidence_summary.
    """
    return json.dumps(
        get_backend().analyze_question(
            question,
            table_name,
            file_path,
            data_json,
            data_records,
            outcome,
            treatment,
        ),
        indent=2,
        default=str,
    )


@mcp.tool()
def profile_data(
    table_name: Optional[str] = None,
    file_path: Optional[str] = None,
    data_json: Optional[str] = None,
    data_records: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Inspect and profile a dataset to understand its statistical structure.

    WHEN TO USE THIS TOOL:
    - Use FIRST when exploring an unfamiliar dataset before formulating questions or causal models.
    - Pass `data_json` or `data_records` directly from Snowflake/Postgres query outputs.
    - Use when you need to know:
        * What columns exist and their data types, distributions, and missing rates
        * What data type it is (cross-sectional, time-series, or panel)
        * Candidate treatment variables (e.g. variant, group, is_treated)
        * Candidate outcome metrics (e.g. revenue, conversion, retention)
        * Candidate confounding variables (covariates for DML adjustment)
        * Which causal methods are statistically feasible (A/B test, DiD, DML, Trend analysis)

    Args:
        table_name: Name of a table already in the database
        file_path: Path to a CSV (.csv) or Parquet (.parquet, .pq) file to profile
        data_json: Raw JSON array string from an upstream MCP tool
        data_records: In-memory list of record dictionaries

    Returns:
        JSON string containing data_type, analysis_context, candidate column lists, feasible methods, data warnings, and column-level summary profiles.
    """
    return json.dumps(
        get_backend().profile_data(table_name, file_path, data_json, data_records),
        indent=2,
        default=str,
    )


@mcp.tool()
def estimate_causal_effect(
    treatment: str,
    outcome: str,
    table_name: Optional[str] = None,
    file_path: Optional[str] = None,
    data_json: Optional[str] = None,
    data_records: Optional[List[Dict[str, Any]]] = None,
    method: Optional[str] = None,
    covariates: Optional[str] = None,
    time_col: Optional[str] = None,
    unit_col: Optional[str] = None,
) -> str:
    """Directly estimate the causal effect of a specific treatment on an outcome.

    WHEN TO USE THIS TOOL:
    - Use when the treatment variable and outcome variable are already known/specified.
    - Use when you want direct estimation with specific controls or a designated causal method.
    - Supports in-memory data streamed from upstream database MCPs via `data_json` or `data_records`.

    SUPPORTED METHODS:
    - "auto": Automatically selects best method based on data structure (recommended)
    - "dml": Double Machine Learning for observational data with continuous or high-dimensional confounders
    - "did": Difference-in-Differences for panel or repeated pre/post intervention data
    - "ab_test": Standard randomized experiment comparison with Welch t-test / CUPED

    Args:
        treatment: Column name representing the treatment / intervention / policy
        outcome: Column name representing the target metric / outcome
        table_name: Name of a table already in the database
        file_path: Path to a CSV or Parquet data file
        data_json: Raw JSON string or JSON array from an upstream MCP
        data_records: In-memory list of record dicts
        method: Causal method: "auto", "dml", "did", or "ab_test" (default: "auto")
        covariates: Comma-separated column names for confounding adjustment (e.g. "age,income,region")
        time_col: Time or date column name (required/used for DiD)
        unit_col: Entity / unit identifier column (used for clustered SE in DiD)

    Returns:
        JSON string with effect estimate, confidence interval, p-value, P(effect > 0), diagnostics, and caveats.
    """
    return json.dumps(
        get_backend().estimate_causal_effect(
            treatment,
            outcome,
            table_name,
            file_path,
            data_json,
            data_records,
            method,
            covariates,
            time_col,
            unit_col,
        ),
        indent=2,
        default=str,
    )


@mcp.tool()
def attach_database(
    connection_string: str,
    db_type: str = "sqlite",
    alias: Optional[str] = None,
) -> str:
    """Attach an external database (SQLite, PostgreSQL) directly into the causal engine.

    Args:
        connection_string: Path to SQLite file or PostgreSQL connection string (e.g. 'postgresql://user:pass@host:5432/dbname')
        db_type: Database type: 'sqlite' or 'postgres' (default: 'sqlite')
        alias: Optional namespace alias for attached tables (default: 'attached_<db_type>')

    Returns:
        JSON confirmation with attached alias and available tables.
    """
    return json.dumps(
        get_backend().attach_database(connection_string, db_type, alias),
        indent=2,
        default=str,
    )


if __name__ == "__main__":
    # Start the FastMCP stdio server
    mcp.run()
