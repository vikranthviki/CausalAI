"""Demo pipeline runner for Causal Decision Agent.

Demonstrates end-to-end execution of data profiling, deterministic planning,
statistical runtime execution, and decision assessment across all benchmark scenarios.
"""

import sys
from causal_agent.data.duckdb_source import DuckDBSource
from causal_agent.eval.synthetic_data import generate_benchmark_scenarios
from causal_agent.planner.deterministic import DeterministicPlanner
from causal_agent.decision.engine import DecisionEngine
from stat_runtime.data.profiling import detect_data_structure, flag_variable_candidates


def print_available_scenarios(scenarios):
    print(f"\nAVAILABLE BENCHMARK SCENARIOS (1 to {len(scenarios)}):")
    print("-" * 80)
    for idx, s in enumerate(scenarios, 1):
        print(f" [{idx:2d}] {s.name:<40} | Expected: {s.expected_decision.upper():<11} | Category: {s.category}")
    print("-" * 80)
    print("Usage Options:")
    print("  python demo_pipeline.py              -> Runs default (Scenario 9: Guardrail Regression)")
    print(f"  python demo_pipeline.py <number>     -> Runs scenario by number (1 to {len(scenarios)})")
    print("  python demo_pipeline.py --all        -> Runs all benchmark scenarios")
    print("  python demo_pipeline.py --list       -> Lists all scenarios\n")


def run_scenario(scen, db):
    print("\n" + "=" * 80)
    print(f"RUNNING SCENARIO: {scen.name} ({scen.scenario_id})")
    print(f"Goal/Description: {scen.description}")
    print(f"Expected Ground-Truth Decision: {scen.expected_decision.upper()}")
    print("=" * 80)

    # 1. Profile the Data
    print("\n--- STEP 1: Data Profiling (Structure & Confounding Checks) ---")
    raw_df = db.get_experiment_data(scen.experiment_id, "conversion")
    
    struct = detect_data_structure(raw_df)
    print(f"Detected Structure: {struct['result']['data_type'].upper()}")
    print(f"Total Sample Size:  {struct['result']['total_rows']} rows")
    print(f"Variant Split:      {struct['result']['unique_units']} unique units")

    assoc = flag_variable_candidates(raw_df, "is_treated", "metric_value")
    if assoc["result"]["associations"]:
        print("Variable Association Profile:")
        for assoc_item in assoc["result"]["associations"]:
            print(f"  - Var: {assoc_item['variable']} | Corr with Treatment: {assoc_item['corr_with_treatment']:.4f} | Corr with Outcome: {assoc_item['corr_with_outcome']:.4f}")

    # 2. Formulate the Analysis Plan
    print("\n--- STEP 2: Plan Formulation (Deterministic Planner) ---")
    planner = DeterministicPlanner()
    question = f"Should we rollout experiment '{scen.name}' ({scen.experiment_id})?"
    plan = planner.plan(question, scen.experiment_id, db)
    
    print(f"Question:         {plan.question}")
    print(f"Identified Design: {plan.design}")
    print(f"Primary Metric:    {plan.primary_metric}")
    print(f"Estimand:          {plan.estimand}")
    print(f"Guardrail Metrics: {plan.guardrails}")
    print(f"Diagnostics:       {plan.diagnostics}")

    # 3. Run Statistical Runtime Estimators and Diagnostics
    print("\n--- STEP 3: Executing Statistical Runtime (Evidence Collection) ---")
    evidence = planner.execute_plan(plan, db)
    
    print("Evidence Summary:")
    print(evidence.render_summary())
    print("\nNumerical Estimates:")
    for est in evidence.estimates:
        sig_flag = "SIG WIN" if est["p_value"] < 0.05 and est["effect"] > 0 else "SIG LOSS" if est["p_value"] < 0.05 and est["effect"] < 0 else "NEUTRAL"
        print(f"  - Metric: {est['metric_name']:<15} | Method: {est['method']:<25} | Effect: {est['effect']:+0.4f} | CI: [{est['ci_low']:.4f}, {est['ci_high']:.4f}] | p-value: {est['p_value']:.4f} ({sig_flag})")

    # 4. Evaluate Decision Verdict
    print("\n--- STEP 4: Decision Engine Assessment (Final Recommendation) ---")
    engine = DecisionEngine()
    decision = engine.evaluate(evidence)
    
    print(f"FINAL VERDICT: {decision.verdict.value.upper()}")
    print(f"CONFIDENCE:    {decision.confidence.upper()}")
    print(f"SUMMARY:       {decision.summary}")
    print("REASONS:")
    for reason in decision.reasons:
        print(f"  - {reason}")
    
    match = (decision.verdict.value.lower() == scen.expected_decision.lower())
    match_str = "SUCCESS (Matches Expectation)" if match else "MISMATCH"
    print(f"EVALUATION RESULT: [{match_str}] Expected '{scen.expected_decision.upper()}', Got '{decision.verdict.value.upper()}'")
    print("=" * 80)


def run_demo():
    db = DuckDBSource(":memory:")
    scenarios = generate_benchmark_scenarios(db, random_seed=42)

    args = sys.argv[1:]
    
    if len(args) > 0:
        arg = args[0].strip().lower()
        if arg == "--list" or arg == "-l":
            print_available_scenarios(scenarios)
            db.close()
            return
        elif arg == "--all" or arg == "-a":
            print(f"\nRunning all {len(scenarios)} benchmark scenarios sequentially...\n")
            for scen in scenarios:
                run_scenario(scen, db)
            db.close()
            return
        elif arg.isdigit():
            idx = int(arg) - 1
            if 0 <= idx < len(scenarios):
                run_scenario(scenarios[idx], db)
                db.close()
                return
            else:
                print(f"Error: Scenario index must be between 1 and {len(scenarios)}.")
                print_available_scenarios(scenarios)
                db.close()
                return

    # Default if no arguments passed: run Scenario 9 (Guardrail Regression)
    print("Tip: Pass a scenario number, '--all', or '--list' as a CLI argument to test other scenarios.")
    print_available_scenarios(scenarios)
    run_scenario(scenarios[8], db)
    db.close()


if __name__ == "__main__":
    run_demo()
