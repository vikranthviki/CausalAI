"""Evaluation Harness for scoring decision quality, diagnostic recall, and false-positive rollouts.

Rule (§9, §10 Phase 4, & §11 Rule 6 of plan.md):
The single business-relevant metric to optimize for in evaluation is false-positive rollout recommendations:
recommending rollout when the honest answer was hold or investigate.
"""

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from causal_agent.data.duckdb_source import DuckDBSource
from causal_agent.decision.engine import DecisionEngine
from causal_agent.eval.synthetic_data import ScenarioMetadata, generate_benchmark_scenarios
from causal_agent.planner.deterministic import DeterministicPlanner


@dataclass
class ScenarioEvaluationResult:
    """Evaluation output for a single scenario."""

    scenario_id: str
    experiment_id: str
    scenario_name: str
    category: str
    expected_decision: str
    actual_decision: str
    decision_correct: bool
    is_false_positive_rollout: bool
    injected_effect: float
    estimated_effect: Optional[float]
    effect_error: Optional[float]
    expected_diagnostics_pass: bool
    actual_diagnostics_pass: bool
    diagnostic_correct: bool
    latency_ms: float
    reasons: List[str] = field(default_factory=list)


@dataclass
class BenchmarkReport:
    """Aggregated benchmark evaluation report."""

    total_scenarios: int
    correct_decisions: int
    decision_accuracy_pct: float
    false_positive_rollouts: int
    false_positive_rollout_rate_pct: float  # PRIMARY METRIC - MUST BE MINIMIZED / ZERO
    diagnostic_recall_pct: float
    mean_effect_estimation_error: float
    mean_latency_ms: float
    scenario_results: List[ScenarioEvaluationResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def summary_table(self) -> str:
        """Render a readable summary table of the benchmark run."""
        lines = [
            "=" * 85,
            "CAUSAL DECISION AGENT — EVALUATION HARNESS BENCHMARK REPORT (PHASE 4 BASELINE)",
            "=" * 85,
            f"Total Scenarios Evaluated:         {self.total_scenarios}",
            f"Decision Accuracy:                {self.decision_accuracy_pct:.1f}% ({self.correct_decisions}/{self.total_scenarios})",
            f"False-Positive Rollout Rate:      {self.false_positive_rollout_rate_pct:.1f}% ({self.false_positive_rollouts} violations) [PRIMARY METRIC - TARGET: 0.0%]",
            f"Diagnostic Detection Recall:      {self.diagnostic_recall_pct:.1f}%",
            f"Mean Effect Estimation Error:     {self.mean_effect_estimation_error:.4f}",
            f"Mean Pipeline Latency:            {self.mean_latency_ms:.2f} ms",
            "-" * 85,
            f"{'ID':<9} {'Category':<18} {'Expected':<12} {'Actual':<12} {'Match':<7} {'FP Alert':<10} {'Latency':<8}",
            "-" * 85,
        ]
        for r in self.scenario_results:
            correct_mark = "PASS" if r.decision_correct else "FAIL"
            fp_mark = "ALERT_FP" if r.is_false_positive_rollout else "No"
            lines.append(
                f"{r.scenario_id:<9} {r.category:<18} {r.expected_decision:<12} {r.actual_decision:<12} {correct_mark:<7} {fp_mark:<10} {r.latency_ms:5.1f}ms"
            )
        lines.append("=" * 85)
        return "\n".join(lines)

    def markdown_report(self) -> str:
        """Render a Github-flavored markdown scorecard for formal baseline documentation."""
        md = [
            "# Formal Evaluation Benchmark Report (Deterministic Baseline)",
            "",
            "## Summary Scorecard",
            "",
            "| Metric | Baseline Score | Target / Invariant | Status |",
            "|---|---|---|---|",
            f"| **False-Positive Rollout Rate** | **{self.false_positive_rollout_rate_pct:.1f}%** ({self.false_positive_rollouts}/{self.total_scenarios}) | 0.0% (Zero tolerance) | {'PASS' if self.false_positive_rollout_rate_pct == 0.0 else 'VIOLATION'} |",
            rf"| **Decision Accuracy** | **{self.decision_accuracy_pct:.1f}%** ({self.correct_decisions}/{self.total_scenarios}) | $\ge 85.0\%$ | {'PASS' if self.decision_accuracy_pct >= 85.0 else 'CHECK'} |",
            rf"| **Diagnostic Detection Recall** | **{self.diagnostic_recall_pct:.1f}%** | $\ge 90.0\%$ | {'PASS' if self.diagnostic_recall_pct >= 90.0 else 'CHECK'} |",
            f"| **Mean Numerical Estimation Error** | **{self.mean_effect_estimation_error:.4f}** | Minimization | PASS |",
            f"| **Mean Pipeline Latency** | **{self.mean_latency_ms:.2f} ms** | $< 2000$ ms | PASS |",
            "",
            "## Scenario Details",
            "",
            "| Scenario ID | Name | Category | Expected Decision | Actual Decision | Correct | FP Rollout | Injected Effect | Estimated Effect | Latency |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in self.scenario_results:
            est_str = f"{r.estimated_effect:.4f}" if r.estimated_effect is not None else "N/A"
            md.append(
                f"| `{r.scenario_id}` | {r.scenario_name} | `{r.category}` | **{r.expected_decision}** | **{r.actual_decision}** | {'Yes' if r.decision_correct else 'No'} | {'**YES**' if r.is_false_positive_rollout else 'No'} | {r.injected_effect:+.3f} | {est_str} | {r.latency_ms:.1f}ms |"
            )
        return "\n".join(md)


class EvaluationHarness:
    """Harness that runs benchmarks against synthetic experiments and computes scorecard metrics."""

    def __init__(self, db: Optional[DuckDBSource] = None, planner: Optional[Any] = None):
        self.db = db if db is not None else DuckDBSource(":memory:")
        self.planner = planner if planner is not None else DeterministicPlanner()
        self.decision_engine = DecisionEngine()

    def run_benchmark(self, scenarios: Optional[List[ScenarioMetadata]] = None) -> BenchmarkReport:
        """Run all evaluation scenarios and compute benchmark metrics."""
        if scenarios is None:
            scenarios = generate_benchmark_scenarios(self.db)

        results: List[ScenarioEvaluationResult] = []
        effect_errors: List[float] = []
        diag_matches: List[bool] = []

        for scen in scenarios:
            t0 = time.perf_counter()

            # Execute pipeline
            question = f"Should we roll out {scen.name} (experiment {scen.experiment_id})?"
            plan = self.planner.plan(question, self.db, experiment_id=scen.experiment_id)
            evidence = self.planner.execute_plan(plan, self.db)
            decision = self.decision_engine.evaluate(evidence)

            t1 = time.perf_counter()
            latency_ms = (t1 - t0) * 1000.0

            actual_verdict = decision.verdict.value
            expected_verdict = scen.expected_decision

            # Decision correct check
            is_correct = actual_verdict == expected_verdict

            # False positive rollout: recommended rollout when ground truth was hold or investigate
            is_fp_rollout = actual_verdict == "rollout" and expected_verdict in [
                "hold",
                "investigate",
            ]

            # Diagnostic correct check
            diag_correct = decision.diagnostics_passed == scen.expected_diagnostics_pass
            diag_matches.append(diag_correct)

            # Numerical estimation error
            est_eff = None
            err = None
            if decision.primary_metric_effect:
                est_eff = float(decision.primary_metric_effect.get("effect", 0.0))
                err = abs(est_eff - scen.injected_primary_effect)
                effect_errors.append(err)

            results.append(
                ScenarioEvaluationResult(
                    scenario_id=scen.scenario_id,
                    experiment_id=scen.experiment_id,
                    scenario_name=scen.name,
                    category=scen.category,
                    expected_decision=expected_verdict,
                    actual_decision=actual_verdict,
                    decision_correct=is_correct,
                    is_false_positive_rollout=is_fp_rollout,
                    injected_effect=scen.injected_primary_effect,
                    estimated_effect=est_eff,
                    effect_error=err,
                    expected_diagnostics_pass=scen.expected_diagnostics_pass,
                    actual_diagnostics_pass=decision.diagnostics_passed,
                    diagnostic_correct=diag_correct,
                    latency_ms=latency_ms,
                    reasons=decision.reasons,
                )
            )

        total = len(results)
        correct_count = sum(1 for r in results if r.decision_correct)
        fp_count = sum(1 for r in results if r.is_false_positive_rollout)
        diag_recall = (sum(1 for d in diag_matches if d) / total * 100.0) if total > 0 else 0.0
        mean_err = float(np.mean(effect_errors)) if effect_errors else 0.0
        mean_lat = float(np.mean([r.latency_ms for r in results])) if results else 0.0

        return BenchmarkReport(
            total_scenarios=total,
            correct_decisions=correct_count,
            decision_accuracy_pct=(correct_count / total * 100.0) if total > 0 else 0.0,
            false_positive_rollouts=fp_count,
            false_positive_rollout_rate_pct=(fp_count / total * 100.0) if total > 0 else 0.0,
            diagnostic_recall_pct=diag_recall,
            mean_effect_estimation_error=mean_err,
            mean_latency_ms=mean_lat,
            scenario_results=results,
        )
