"""Unit tests for the LLM Planner and context formulation."""

import pytest
from causal_agent.planner.llm import LLMPlanner


def test_llm_planner_fallback(populated_db):
    """Verify that LLMPlanner falls back to DeterministicPlanner when API keys are absent."""
    db, scenarios = populated_db
    planner = LLMPlanner()

    scen = scenarios[0]  # exp_01_clean_win
    question = f"Should we roll out {scen.name}?"
    plan = planner.plan(question, db, experiment_id=scen.experiment_id)

    assert plan.experiment_id == scen.experiment_id
    assert plan.primary_metric == "conversion"
    assert plan.design == "randomized_experiment"
    assert plan.treatment == "variant_b"
