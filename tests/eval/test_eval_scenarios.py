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
    assert (
        report.false_positive_rollouts == 0
    ), f"CRITICAL: Detected {report.false_positive_rollouts} false-positive rollouts!"
    assert report.false_positive_rollout_rate_pct == 0.0

    # Decision accuracy baseline (§10 Phase 4)
    assert (
        report.decision_accuracy_pct >= 90.0
    ), f"Decision accuracy {report.decision_accuracy_pct:.1f}% is below 90.0% baseline threshold."

    # Diagnostic detection recall
    assert report.diagnostic_recall_pct >= 85.0

    # Verify total scenarios coverage
    assert report.total_scenarios >= 32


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
    assert report.total_scenarios >= 32


def test_golden_datasets_evaluation(memory_db):
    """Evaluate CausalMCPServer against downloaded golden causal datasets (IHDP, Twins, LaLonde)."""
    from pathlib import Path

    from causal_agent.eval.golden_datasets import DEFAULT_GOLDEN_DIR, load_golden_manifest
    from causal_agent.server.mcp_server import CausalMCPServer

    manifest_path = DEFAULT_GOLDEN_DIR / "manifest.json"
    if not manifest_path.exists():
        pytest.skip(
            "Golden datasets not downloaded. Run python -m causal_agent.eval.golden_datasets"
        )

    manifest = load_golden_manifest(DEFAULT_GOLDEN_DIR)
    server = CausalMCPServer(data_source=memory_db)

    for ds in manifest["datasets"]:
        csv_path = str(Path(DEFAULT_GOLDEN_DIR) / ds["file"])
        result = server.analyze_question(
            question=f"What is the causal effect of {ds['treatment_col']} on {ds['outcome_col']}?",
            file_path=csv_path,
            table_name=f"golden_{ds['name']}",
            treatment=ds["treatment_col"],
            outcome=ds["outcome_col"],
        )
        est = result["effect_estimate"]["effect"]
        print(
            f"\n[GOLDEN: {ds['name']}] design={result['analysis_design']} "
            f"verdict={result['verdict']} est={est:.4f} true_ate={ds['true_ate']}"
        )

        if ds["name"] == "lalonde":
            assert result["verdict"] in ("rollout", "likely_positive")
            assert abs(est - ds["true_ate"]) < 500.0
        elif ds["name"] == "ihdp":
            assert result["verdict"] in ("rollout", "likely_positive")
            assert abs(est - ds["true_ate"]) < 1.5
        elif ds["name"] == "twins":
            assert result["verdict"] not in ("rollout", "likely_positive")
