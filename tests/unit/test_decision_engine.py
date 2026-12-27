"""Unit tests for Decision Engine logic, guardrail precedence, and identification checks."""

from causal_agent.decision.engine import DecisionEngine, DecisionVerdict
from causal_agent.evidence.state import EvidenceState


def test_decision_engine_clean_rollout():
    """Verify rollout recommendation when primary metric is positive and all checks pass."""
    evidence = EvidenceState(
        question="Should we roll out?",
        findings=["randomized assignment", "SRM absent", "conversion +3.1pp"],
        estimates=[
            {
                "metric_name": "conversion",
                "effect": 0.031,
                "ci_low": 0.015,
                "ci_high": 0.047,
                "p_value": 0.001,
                "is_guardrail": False,
            }
        ],
    )
    engine = DecisionEngine()
    result = engine.evaluate(evidence)
    assert result.verdict == DecisionVerdict.ROLLOUT
    assert result.diagnostics_passed is True


def test_decision_engine_guardrail_precedence():
    """Verify that guardrail drop forces HOLD even when primary metric is positive (§7)."""
    evidence = EvidenceState(
        question="Should we roll out?",
        findings=["randomized assignment", "SRM absent", "conversion +3.1pp"],
        warnings=["retention_30d declined 1.1pp (statistically significant drop)"],
        estimates=[
            {
                "metric_name": "conversion",
                "effect": 0.031,
                "ci_low": 0.015,
                "ci_high": 0.047,
                "p_value": 0.001,
                "is_guardrail": False,
            },
            {
                "metric_name": "retention_30d",
                "effect": -0.011,
                "ci_low": -0.018,
                "ci_high": -0.004,
                "p_value": 0.005,
                "is_guardrail": True,
            },
        ],
    )
    engine = DecisionEngine()
    result = engine.evaluate(evidence)
    assert result.verdict == DecisionVerdict.HOLD
    assert any("Guardrail" in r for r in result.reasons)


def test_decision_engine_srm_investigate():
    """Verify that SRM triggers INVESTIGATE and never ROLLOUT."""
    evidence = EvidenceState(
        question="Should we roll out?",
        warnings=["Sample Ratio Mismatch detected (p < 0.0001)"],
        estimates=[
            {
                "metric_name": "conversion",
                "effect": 0.05,
                "ci_low": 0.02,
                "ci_high": 0.08,
                "p_value": 0.001,
                "is_guardrail": False,
            }
        ],
    )
    engine = DecisionEngine()
    result = engine.evaluate(evidence)
    assert result.verdict == DecisionVerdict.INVESTIGATE
    assert result.diagnostics_passed is False


def test_decision_engine_parallel_trends_investigate():
    """Verify that parallel trends failure triggers INVESTIGATE."""
    evidence = EvidenceState(
        question="Should we roll out policy via DiD?",
        design="panel",
        warnings=["Parallel trends concern: pre-period baseline divergence observed (0.35)"],
        estimates=[
            {
                "metric_name": "conversion",
                "effect": 4.5,
                "ci_low": 2.0,
                "ci_high": 7.0,
                "p_value": 0.002,
                "is_guardrail": False,
            }
        ],
    )
    engine = DecisionEngine()
    result = engine.evaluate(evidence)
    assert result.verdict == DecisionVerdict.INVESTIGATE
    assert result.diagnostics_passed is False


def test_decision_engine_refutation_failure_investigate():
    """Verify that DML placebo refutation failure triggers INVESTIGATE."""
    evidence = EvidenceState(
        question="Should we roll out observational program?",
        design="observational",
        warnings=["Placebo treatment refutation failed: non-zero placebo effect detected (+0.12)"],
        estimates=[
            {
                "metric_name": "conversion",
                "effect": 3.0,
                "ci_low": 1.0,
                "ci_high": 5.0,
                "p_value": 0.005,
                "is_guardrail": False,
            }
        ],
    )
    engine = DecisionEngine()
    result = engine.evaluate(evidence)
    assert result.verdict == DecisionVerdict.INVESTIGATE
    assert result.diagnostics_passed is False


def test_decision_engine_multiple_testing_fdr_investigate():
    """Verify that multiple testing false discovery alert triggers INVESTIGATE."""
    evidence = EvidenceState(
        question="Should we roll out noisy multi-endpoint test?",
        warnings=[
            "Multiple testing flag: conversion unadjusted p=0.0350 but FDR-adjusted p=0.1800 >= 0.05"
        ],
        estimates=[
            {
                "metric_name": "conversion",
                "effect": 0.015,
                "ci_low": 0.001,
                "ci_high": 0.029,
                "p_value": 0.035,
                "fdr_adjusted_p_value": 0.18,
                "is_guardrail": False,
            }
        ],
    )
    engine = DecisionEngine()
    result = engine.evaluate(evidence)
    assert result.verdict == DecisionVerdict.INVESTIGATE
    assert any(
        "Multiple testing" in r or "not statistically significant" in r for r in result.reasons
    )
