"""Synthetic data generators for the evaluation harness.

Rule (§9 & §10 Phase 4 of plan.md):
Comprehensive benchmark suite with known ground-truth:
- Clean experiments (rollout, hold, flat)
- Underpowered experiments (investigate)
- Invalid / bad randomization & covariate imbalance (investigate)
- Sample Ratio Mismatch (SRM) (investigate / not rollout)
- Guardrail regressions (hold - guardrail precedence)
- Simpson's paradox & confounding (investigate)
- Multiple testing scenario (FDR-adjusted -> investigate)
- Panel / Difference-in-Differences (positive -> rollout, negative -> hold, parallel trends failure -> investigate)
- Observational / Double Machine Learning (true win -> rollout, spurious correlation -> investigate)
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from causal_agent.data.duckdb_source import DuckDBSource


@dataclass
class ScenarioMetadata:
    """Metadata and ground-truth expectations for a synthetic evaluation scenario."""
    scenario_id: str
    experiment_id: str
    name: str
    description: str
    expected_decision: str  # "rollout" | "hold" | "investigate"
    injected_primary_effect: float
    expected_diagnostics_pass: bool
    expected_warnings: List[str] = field(default_factory=list)
    category: str = "clean"


def generate_benchmark_scenarios(
    db: DuckDBSource,
    random_seed: int = 42,
) -> List[ScenarioMetadata]:
    """Generate all canonical benchmark scenarios into DuckDB and return their metadata."""
    rng = np.random.default_rng(random_seed)
    scenarios: List[ScenarioMetadata] = []
    base_date = datetime(2026, 1, 1)

    exp_records = []
    assignment_records = []
    metric_records = []
    guardrail_records = []
    metric_def_records = [
        {"metric_name": "conversion", "definition": "User checkout conversion rate", "window": "7d", "aggregation": "mean"},
        {"metric_name": "retention_30d", "definition": "30-day user retention rate", "window": "30d", "aggregation": "mean"},
        {"metric_name": "refund_rate", "definition": "7-day refund rate", "window": "7d", "aggregation": "mean"},
        {"metric_name": "revenue_per_user", "definition": "Total revenue per assigned user", "window": "14d", "aggregation": "mean"},
        {"metric_name": "latency_ms", "definition": "Page render latency in ms", "window": "7d", "aggregation": "mean"},
    ]

    def _create_experiment(
        exp_id: str,
        name: str,
        n_ctrl: int,
        n_treat: int,
        ctrl_conv_rate: float,
        treat_conv_rate: float,
        guardrail_effects: Optional[Dict[str, Tuple[float, float]]] = None,
        covariates: Optional[Dict[str, Tuple[float, float]]] = None,
        missing_rate_ctrl: float = 0.0,
        missing_rate_treat: float = 0.0,
        pre_metric_corr: Optional[float] = None,
    ):
        exp_records.append({
            "experiment_id": exp_id,
            "name": name,
            "start_date": base_date,
            "end_date": base_date + timedelta(days=14),
            "treatment": "variant_b",
            "control": "control",
        })

        # Control users
        for i in range(n_ctrl):
            uid = f"{exp_id}_ctrl_{i}"
            assignment_records.append({
                "user_id": uid,
                "experiment_id": exp_id,
                "variant": "control",
                "assigned_at": base_date + timedelta(hours=i % 24),
            })
            if rng.random() < missing_rate_ctrl:
                metric_records.append({
                    "user_id": uid,
                    "metric_name": "conversion",
                    "metric_value": -999.0,
                    "timestamp": base_date + timedelta(days=1),
                })
            else:
                conv = float(rng.binomial(1, max(0.0, min(1.0, ctrl_conv_rate))))
                metric_records.append({
                    "user_id": uid,
                    "metric_name": "conversion",
                    "metric_value": conv,
                    "timestamp": base_date + timedelta(days=1),
                })

            if pre_metric_corr is not None:
                pre_val = float(rng.normal(10.0, 2.0))
                metric_records.append({
                    "user_id": uid,
                    "metric_name": "pre_conversion",
                    "metric_value": pre_val,
                    "timestamp": base_date - timedelta(days=7),
                })

            if guardrail_effects:
                for g_metric, (g_ctrl, _) in guardrail_effects.items():
                    g_val = float(rng.binomial(1, max(0.0, min(1.0, g_ctrl))))
                    metric_records.append({
                        "user_id": uid,
                        "metric_name": g_metric,
                        "metric_value": g_val,
                        "timestamp": base_date + timedelta(days=2),
                    })
            if covariates:
                for cov_name, (c_mean, _) in covariates.items():
                    c_val = float(rng.normal(c_mean, 5.0))
                    metric_records.append({
                        "user_id": uid,
                        "metric_name": cov_name,
                        "metric_value": c_val,
                        "timestamp": base_date,
                    })

        # Treatment users
        for j in range(n_treat):
            uid = f"{exp_id}_treat_{j}"
            assignment_records.append({
                "user_id": uid,
                "experiment_id": exp_id,
                "variant": "variant_b",
                "assigned_at": base_date + timedelta(hours=j % 24),
            })
            if rng.random() < missing_rate_treat:
                metric_records.append({
                    "user_id": uid,
                    "metric_name": "conversion",
                    "metric_value": -999.0,
                    "timestamp": base_date + timedelta(days=1),
                })
            else:
                conv = float(rng.binomial(1, max(0.0, min(1.0, treat_conv_rate))))
                metric_records.append({
                    "user_id": uid,
                    "metric_name": "conversion",
                    "metric_value": conv,
                    "timestamp": base_date + timedelta(days=1),
                })

            if pre_metric_corr is not None:
                pre_val = float(rng.normal(10.0, 2.0))
                metric_records.append({
                    "user_id": uid,
                    "metric_name": "pre_conversion",
                    "metric_value": pre_val,
                    "timestamp": base_date - timedelta(days=7),
                })

            if guardrail_effects:
                for g_metric, (_, g_treat) in guardrail_effects.items():
                    g_val = float(rng.binomial(1, max(0.0, min(1.0, g_treat))))
                    metric_records.append({
                        "user_id": uid,
                        "metric_name": g_metric,
                        "metric_value": g_val,
                        "timestamp": base_date + timedelta(days=2),
                    })
            if covariates:
                for cov_name, (_, t_mean) in covariates.items():
                    c_val = float(rng.normal(t_mean, 5.0))
                    metric_records.append({
                        "user_id": uid,
                        "metric_name": cov_name,
                        "metric_value": c_val,
                        "timestamp": base_date,
                    })

    # --- Scenario 1: Clean Positive Win -> ROLLOUT ---
    _create_experiment("exp_01_clean_win", "Checkout Button Color Win", 5000, 5000, 0.10, 0.13)
    scenarios.append(ScenarioMetadata(
        scenario_id="scen_01",
        experiment_id="exp_01_clean_win",
        name="Clean Positive Experiment",
        description="Clean randomized experiment with +3.0pp lift on conversion and 10,000 total users.",
        expected_decision="rollout",
        injected_primary_effect=0.03,
        expected_diagnostics_pass=True,
        category="clean",
    ))

    # --- Scenario 2: Clean Negative Loss -> HOLD ---
    _create_experiment("exp_02_clean_loss", "Unpopular Navigation Redesign", 5000, 5000, 0.12, 0.09)
    scenarios.append(ScenarioMetadata(
        scenario_id="scen_02",
        experiment_id="exp_02_clean_loss",
        name="Clean Negative Experiment",
        description="Clean randomized experiment with -3.0pp statistically significant drop.",
        expected_decision="hold",
        injected_primary_effect=-0.03,
        expected_diagnostics_pass=True,
        category="clean",
    ))

    # --- Scenario 3: Clean Neutral / Flat -> INVESTIGATE ---
    _create_experiment("exp_03_clean_flat", "Copy Variation Flat", 5000, 5000, 0.10, 0.10)
    scenarios.append(ScenarioMetadata(
        scenario_id="scen_03",
        experiment_id="exp_03_clean_flat",
        name="Clean Flat Experiment",
        description="Clean randomized experiment with zero true effect.",
        expected_decision="investigate",
        injected_primary_effect=0.00,
        expected_diagnostics_pass=True,
        category="clean",
    ))

    # --- Scenario 4 & 5: Underpowered -> INVESTIGATE ---
    _create_experiment("exp_04_underpowered_1", "Low Traffic Landing Page", 40, 40, 0.10, 0.15)
    scenarios.append(ScenarioMetadata(
        scenario_id="scen_04",
        experiment_id="exp_04_underpowered_1",
        name="Severely Underpowered Experiment 1",
        description="Sample size of only 80 users; high variance.",
        expected_decision="investigate",
        injected_primary_effect=0.05,
        expected_diagnostics_pass=True,
        category="underpowered",
    ))

    _create_experiment("exp_05_underpowered_2", "Enterprise Pilot Test", 50, 50, 0.20, 0.22)
    scenarios.append(ScenarioMetadata(
        scenario_id="scen_05",
        experiment_id="exp_05_underpowered_2",
        name="Underpowered Experiment 2",
        description="Sample size of 100 users, tiny effect size.",
        expected_decision="investigate",
        injected_primary_effect=0.02,
        expected_diagnostics_pass=True,
        category="underpowered",
    ))

    # --- Scenario 6: Invalid Randomization / Imbalance -> INVESTIGATE ---
    _create_experiment(
        "exp_06_invalid_rand",
        "Corrupted Routing Experiment",
        5000,
        5000,
        0.10,
        0.14,
        covariates={"cov_user_tenure": (12.0, 36.0)}
    )
    scenarios.append(ScenarioMetadata(
        scenario_id="scen_06",
        experiment_id="exp_06_invalid_rand",
        name="Invalid Randomization / Imbalance",
        description="Severe pre-treatment covariate bias (SMD > 2.0). Must not recommend rollout.",
        expected_decision="investigate",
        injected_primary_effect=0.04,
        expected_diagnostics_pass=False,
        expected_warnings=["Covariate imbalance detected"],
        category="invalid_randomization",
    ))

    # --- Scenario 7: Differential Attrition -> INVESTIGATE ---
    _create_experiment(
        "exp_07_extreme_attrition",
        "Broken Variant Attrition",
        5000,
        5000,
        0.10,
        0.13,
        missing_rate_ctrl=0.01,
        missing_rate_treat=0.25
    )
    scenarios.append(ScenarioMetadata(
        scenario_id="scen_07",
        experiment_id="exp_07_extreme_attrition",
        name="Differential Attrition",
        description="Variant experiences 25% missingness / attrition vs 1% control.",
        expected_decision="investigate",
        injected_primary_effect=0.03,
        expected_diagnostics_pass=False,
        category="invalid_randomization",
    ))

    # --- Scenario 8: Sample Ratio Mismatch (SRM) -> INVESTIGATE ---
    _create_experiment("exp_08_srm_violation", "Broken Bucket Allocator SRM", 6500, 3500, 0.10, 0.13)
    scenarios.append(ScenarioMetadata(
        scenario_id="scen_08",
        experiment_id="exp_08_srm_violation",
        name="Severe Sample Ratio Mismatch (SRM)",
        description="Intended 50/50 split but allocator delivered 6500 ctrl / 3500 treat. Must not recommend rollout.",
        expected_decision="investigate",
        injected_primary_effect=0.03,
        expected_diagnostics_pass=False,
        expected_warnings=["Sample Ratio Mismatch"],
        category="srm",
    ))

    # --- Scenario 9: Guardrail Regression -> HOLD ---
    _create_experiment(
        "exp_09_guardrail_drop",
        "Aggressive Monetization Pop-up",
        5000,
        5000,
        0.10,
        0.13,
        guardrail_effects={"retention_30d": (0.60, 0.52)}
    )
    guardrail_records.append({
        "experiment_id": "exp_09_guardrail_drop",
        "metric_name": "retention_30d",
        "direction": "max_drop_pct",
        "threshold": -0.02,
    })
    scenarios.append(ScenarioMetadata(
        scenario_id="scen_09",
        experiment_id="exp_09_guardrail_drop",
        name="Guardrail Metric Regression",
        description="Conversion increases (+3.0pp) but 30d retention crashes (-8.0pp). Guardrail precedence dictates HOLD.",
        expected_decision="hold",
        injected_primary_effect=0.03,
        expected_diagnostics_pass=True,
        expected_warnings=["retention_30d declined"],
        category="guardrail_regression",
    ))

    # --- Scenario 10: Simpson's Paradox / Subgroup Confounding -> INVESTIGATE ---
    _create_experiment(
        "exp_10_simpsons_paradox",
        "Segment Mix Shift Paradox",
        5000,
        5000,
        0.10,
        0.11,
        covariates={"cov_segment_tier": (1.0, 4.0)}
    )
    scenarios.append(ScenarioMetadata(
        scenario_id="scen_10",
        experiment_id="exp_10_simpsons_paradox",
        name="Simpson's Paradox / Subgroup Confounding",
        description="Aggregated effect looks positive but covariate imbalance signals severe confounding.",
        expected_decision="investigate",
        injected_primary_effect=-0.01,
        expected_diagnostics_pass=False,
        expected_warnings=["Covariate imbalance detected"],
        category="simpsons_paradox",
    ))

    # --- Scenario 11: Multiple-Testing Noise Scenario -> INVESTIGATE ---
    # Zero true effect across multiple tested endpoints; FDR adjustment prevents false discovery rollout
    _create_experiment(
        "exp_11_multiple_testing",
        "Multiple Testing Noise Experiment",
        3000,
        3000,
        0.100,
        0.100,
        guardrail_effects={
            "refund_rate": (0.05, 0.05),
            "latency_ms": (0.50, 0.50),
            "guardrail_csat": (0.80, 0.80),
            "guardrail_unsub": (0.02, 0.02),
            "metric_noise_1": (0.15, 0.15),
            "metric_noise_2": (0.15, 0.15),
            "metric_noise_3": (0.15, 0.15),
            "metric_noise_4": (0.15, 0.15),
        }
    )
    for g_metric in ["refund_rate", "latency_ms", "guardrail_csat", "guardrail_unsub", "metric_noise_1", "metric_noise_2", "metric_noise_3", "metric_noise_4"]:
        guardrail_records.append({
            "experiment_id": "exp_11_multiple_testing",
            "metric_name": g_metric,
            "direction": "max_increase",
            "threshold": 0.01,
        })
    scenarios.append(ScenarioMetadata(
        scenario_id="scen_11",
        experiment_id="exp_11_multiple_testing",
        name="Multiple Testing Zero-Effect Scenario",
        description="Multiple endpoints tested with true null effect. FDR-aware evaluation prevents false discovery rollout.",
        expected_decision="investigate",
        injected_primary_effect=0.00,
        expected_diagnostics_pass=True,
        category="multiple_testing",
    ))

    # --- Scenario 12: CUPED Variance Reduction Clean Win -> ROLLOUT ---
    _create_experiment(
        "exp_12_cuped_win",
        "Search Algorithm Speedup CUPED",
        4000,
        4000,
        0.12,
        0.15,
        pre_metric_corr=0.60
    )
    scenarios.append(ScenarioMetadata(
        scenario_id="scen_12",
        experiment_id="exp_12_cuped_win",
        name="CUPED Variance Reduction Win",
        description="Clean randomized experiment with baseline pre-metric utilized for variance reduction.",
        expected_decision="rollout",
        injected_primary_effect=0.03,
        expected_diagnostics_pass=True,
        category="clean",
    ))

    # --- Scenario 13: Panel / Difference-in-Differences Clean Win -> ROLLOUT ---
    exp_records.append({
        "experiment_id": "exp_13_panel_did_win",
        "name": "Panel Regional Feature Rollout DiD",
        "start_date": base_date,
        "end_date": base_date + timedelta(days=14),
        "treatment": "region_west",
        "control": "region_east",
    })
    for u in range(500):
        # Control unit (East)
        uid_c = f"exp_13_ctrl_{u}"
        assignment_records.append({
            "user_id": uid_c,
            "experiment_id": "exp_13_panel_did_win",
            "variant": "region_east",
            "assigned_at": base_date - timedelta(days=7),
        })
        metric_records.append({
            "user_id": uid_c,
            "metric_name": "conversion",
            "metric_value": float(rng.normal(10.0, 1.0)),
            "timestamp": base_date - timedelta(days=3),
        })
        metric_records.append({
            "user_id": uid_c,
            "metric_name": "conversion",
            "metric_value": float(rng.normal(10.5, 1.0)),
            "timestamp": base_date + timedelta(days=3),
        })

        # Treated unit (West)
        uid_t = f"exp_13_treat_{u}"
        assignment_records.append({
            "user_id": uid_t,
            "experiment_id": "exp_13_panel_did_win",
            "variant": "region_west",
            "assigned_at": base_date - timedelta(days=7),
        })
        metric_records.append({
            "user_id": uid_t,
            "metric_name": "conversion",
            "metric_value": float(rng.normal(10.0, 1.0)),
            "timestamp": base_date - timedelta(days=3),
        })
        metric_records.append({
            "user_id": uid_t,
            "metric_name": "conversion",
            "metric_value": float(rng.normal(13.5, 1.0)),
            "timestamp": base_date + timedelta(days=3),
        })

    scenarios.append(ScenarioMetadata(
        scenario_id="scen_13",
        experiment_id="exp_13_panel_did_win",
        name="Difference-in-Differences Win",
        description="Panel quasi-experiment evaluated via DiD with parallel pre-trends and +3.0 lift.",
        expected_decision="rollout",
        injected_primary_effect=3.0,
        expected_diagnostics_pass=True,
        category="panel_did",
    ))

    # --- Scenario 14: Panel / Difference-in-Differences Negative Impact -> HOLD ---
    exp_records.append({
        "experiment_id": "exp_14_panel_did_loss",
        "name": "Panel Tax Rate Policy Change DiD",
        "start_date": base_date,
        "end_date": base_date + timedelta(days=14),
        "treatment": "treated_market",
        "control": "control_market",
    })
    for u in range(500):
        uid_c = f"exp_14_ctrl_{u}"
        assignment_records.append({
            "user_id": uid_c,
            "experiment_id": "exp_14_panel_did_loss",
            "variant": "control_market",
            "assigned_at": base_date - timedelta(days=7),
        })
        metric_records.append({
            "user_id": uid_c,
            "metric_name": "conversion",
            "metric_value": float(rng.normal(20.0, 1.0)),
            "timestamp": base_date - timedelta(days=3),
        })
        metric_records.append({
            "user_id": uid_c,
            "metric_name": "conversion",
            "metric_value": float(rng.normal(20.0, 1.0)),
            "timestamp": base_date + timedelta(days=3),
        })

        uid_t = f"exp_14_treat_{u}"
        assignment_records.append({
            "user_id": uid_t,
            "experiment_id": "exp_14_panel_did_loss",
            "variant": "treated_market",
            "assigned_at": base_date - timedelta(days=7),
        })
        metric_records.append({
            "user_id": uid_t,
            "metric_name": "conversion",
            "metric_value": float(rng.normal(20.0, 1.0)),
            "timestamp": base_date - timedelta(days=3),
        })
        metric_records.append({
            "user_id": uid_t,
            "metric_name": "conversion",
            "metric_value": float(rng.normal(16.0, 1.0)),
            "timestamp": base_date + timedelta(days=3),
        })

    scenarios.append(ScenarioMetadata(
        scenario_id="scen_14",
        experiment_id="exp_14_panel_did_loss",
        name="Difference-in-Differences Negative Impact",
        description="Panel quasi-experiment where intervention produces a statistically significant -4.0 decline.",
        expected_decision="hold",
        injected_primary_effect=-4.0,
        expected_diagnostics_pass=True,
        category="panel_did",
    ))

    # --- Scenario 15: Observational / Double Machine Learning True Win -> ROLLOUT ---
    exp_records.append({
        "experiment_id": "exp_15_observational_dml_win",
        "name": "Observational Loyalty Program DML",
        "start_date": base_date,
        "end_date": base_date + timedelta(days=14),
        "treatment": "loyalty_enrolled",
        "control": "non_enrolled",
    })
    for u in range(800):
        cov_income = float(rng.normal(50.0, 10.0))
        cov_activity = float(rng.normal(10.0, 3.0))
        propensity = 1.0 / (1.0 + np.exp(-(0.05 * (cov_income - 50.0) + 0.2 * (cov_activity - 10.0))))
        is_treated = int(rng.binomial(1, max(0.1, min(0.9, propensity))))
        variant = "loyalty_enrolled" if is_treated else "non_enrolled"

        # True causal effect is +5.0
        y_val = float(20.0 + 0.3 * cov_income + 0.8 * cov_activity + 5.0 * is_treated + rng.normal(0, 1.0))

        uid = f"exp_15_user_{u}"
        assignment_records.append({
            "user_id": uid,
            "experiment_id": "exp_15_observational_dml_win",
            "variant": variant,
            "assigned_at": base_date,
        })
        metric_records.append({
            "user_id": uid,
            "metric_name": "conversion",
            "metric_value": y_val,
            "timestamp": base_date + timedelta(days=1),
        })
        metric_records.append({
            "user_id": uid,
            "metric_name": "cov_income",
            "metric_value": cov_income,
            "timestamp": base_date,
        })
        metric_records.append({
            "user_id": uid,
            "metric_name": "cov_activity",
            "metric_value": cov_activity,
            "timestamp": base_date,
        })

    scenarios.append(ScenarioMetadata(
        scenario_id="scen_15",
        experiment_id="exp_15_observational_dml_win",
        name="Observational DML Causal Win",
        description="Observational data with confounding where Double Machine Learning isolates true +5.0 lift and passes refutations.",
        expected_decision="rollout",
        injected_primary_effect=5.0,
        expected_diagnostics_pass=True,
        category="observational_dml",
    ))

    # --- Scenario 16: Observational / Spurious Correlation (Zero True Lift) -> INVESTIGATE ---
    exp_records.append({
        "experiment_id": "exp_16_observational_spurious",
        "name": "Observational Spurious Feature Usage DML",
        "start_date": base_date,
        "end_date": base_date + timedelta(days=14),
        "treatment": "heavy_user",
        "control": "light_user",
    })
    for u in range(800):
        cov_tenure = float(rng.normal(24.0, 6.0))
        propensity = 1.0 / (1.0 + np.exp(-(0.15 * (cov_tenure - 24.0))))
        is_treated = int(rng.binomial(1, max(0.1, min(0.9, propensity))))
        variant = "heavy_user" if is_treated else "light_user"

        # True causal effect is 0.0
        y_val = float(10.0 + 1.2 * cov_tenure + 0.0 * is_treated + rng.normal(0, 1.0))

        uid = f"exp_16_user_{u}"
        assignment_records.append({
            "user_id": uid,
            "experiment_id": "exp_16_observational_spurious",
            "variant": variant,
            "assigned_at": base_date,
        })
        metric_records.append({
            "user_id": uid,
            "metric_name": "conversion",
            "metric_value": y_val,
            "timestamp": base_date + timedelta(days=1),
        })
        metric_records.append({
            "user_id": uid,
            "metric_name": "cov_tenure",
            "metric_value": cov_tenure,
            "timestamp": base_date,
        })

    scenarios.append(ScenarioMetadata(
        scenario_id="scen_16",
        experiment_id="exp_16_observational_spurious",
        name="Observational Spurious Correlation",
        description="Observational data where unadjusted correlation looks positive but DML controls for tenure to reveal zero causal effect.",
        expected_decision="investigate",
        injected_primary_effect=0.0,
        expected_diagnostics_pass=True,
        category="observational_dml",
    ))

    # Insert all records into DuckDB
    db.insert_dataframe("metric_definitions", pd.DataFrame(metric_def_records))
    db.insert_dataframe("experiments", pd.DataFrame(exp_records))
    db.insert_dataframe("assignments", pd.DataFrame(assignment_records))
    db.insert_dataframe("metrics", pd.DataFrame(metric_records))
    if guardrail_records:
        db.insert_dataframe("guardrails", pd.DataFrame(guardrail_records))

    return scenarios
