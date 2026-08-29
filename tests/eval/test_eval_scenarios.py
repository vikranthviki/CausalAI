"""Evaluation harness test running the benchmark scenarios (§9 & §10 Phase 4)."""

import pytest
from causal_agent.eval.harness import EvaluationHarness


def test_benchmark_scenarios_evaluation(memory_db):
    """Run full evaluation harness and verify that false-positive rollout rate is 0.0%."""
    harness = EvaluationHarness(db=memory_db)
    report = harness.run_benchmark()

    print("\n" + report.summary_table())

    # Critical invariant (§7 & §9 & §11 Rule 6):
    # The single business-relevant metric to optimize for is false-positive rollout recommendations.
    # Must be 0.0% (Zero tolerance).
    assert report.false_positive_rollouts == 0, f"CRITICAL: Detected {report.false_positive_rollouts} false-positive rollouts!"
    assert report.false_positive_rollout_rate_pct == 0.0

    # Decision accuracy baseline (§10 Phase 4)
    assert report.decision_accuracy_pct >= 90.0, f"Decision accuracy {report.decision_accuracy_pct:.1f}% is below 90.0% baseline threshold."

    # Diagnostic detection recall
    assert report.diagnostic_recall_pct >= 85.0

    # Verify total scenarios coverage
    assert report.total_scenarios >= 16


def test_llm_planner_benchmark_scenarios(memory_db):
    """Run evaluation harness with LLMPlanner and verify that false-positive rollout rate is 0.0%."""
    from causal_agent.planner.llm import LLMPlanner
    llm_planner = LLMPlanner()
    harness = EvaluationHarness(db=memory_db, planner=llm_planner)
    report = harness.run_benchmark()

    print("\nLLM PLANNER BENCHMARK REPORT:")
    print(report.summary_table())

    # Invariant: 0% false positives for LLMPlanner
    assert report.false_positive_rollouts == 0
    assert report.false_positive_rollout_rate_pct == 0.0
    assert report.decision_accuracy_pct >= 90.0

