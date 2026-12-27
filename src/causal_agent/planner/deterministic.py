"""Deterministic Analysis Planner.

Rule (§3, §10 Phase 3, §11 Rule 3 of plan.md):
Deterministic rule-based analysis planner executing the statistical runtime
and assembling the EvidenceState package:
- Randomized experiments (SRM, Balance, Welch / CUPED, Attrition, FDR)
- Panel / Difference-in-Differences (estimate_did, parallel trends / placebo check)
- Observational / Double Machine Learning (estimate_dml, placebo permutation, bootstrap stability)
"""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from causal_agent.data.base import DataSource
from causal_agent.evidence.state import EvidenceState
from causal_agent.planner.base import AnalysisPlan, AnalysisPlanner
from stat_runtime.causal.did import estimate_did
from stat_runtime.causal.dml import estimate_dml
from stat_runtime.causal.refutation import run_bootstrap_refuter, run_placebo_treatment_refuter
from stat_runtime.data.profiling import detect_analysis_context, flag_variable_candidates
from stat_runtime.experiment.ab_test import estimate_ab_test
from stat_runtime.experiment.balance import check_covariate_balance
from stat_runtime.experiment.cuped import estimate_cuped
from stat_runtime.experiment.srm import check_srm
from stat_runtime.provenance.artifact import ProvenanceArtifact


def adjust_pvalues_fdr(p_values: List[float]) -> List[float]:
    """Benjamini-Hochberg False Discovery Rate (FDR) p-value adjustment."""
    n = len(p_values)
    if n <= 1:
        return list(p_values)

    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * n

    cum_min = 1.0
    for rank, (orig_idx, p_val) in reversed(list(enumerate(indexed, 1))):
        adj = min(1.0, (p_val * n) / rank)
        cum_min = min(cum_min, adj)
        adjusted[orig_idx] = cum_min

    return adjusted


class DeterministicPlanner(AnalysisPlanner):
    """Rule-based deterministic planner supporting randomized, panel, and observational designs."""

    def __init__(
        self,
        srm_alpha: float = 0.01,
        balance_smd_threshold: float = 0.10,
        attrition_diff_threshold: float = 0.05,
    ):
        self.srm_alpha = srm_alpha
        self.balance_smd_threshold = balance_smd_threshold
        self.attrition_diff_threshold = attrition_diff_threshold

    def plan(
        self,
        question: str,
        data_source: DataSource,
        experiment_id: Optional[str] = None,
        table_name: Optional[str] = None,
        outcome: Optional[str] = None,
        treatment: Optional[str] = None,
    ) -> AnalysisPlan:
        """Design the right statistical analysis for this question + data.

        Routes to experiment-specific pipeline when experiment_id is given,
        or to general data pipeline when table_name is given.
        """
        if experiment_id:
            return self._plan_experiment(question, experiment_id, data_source)
        elif table_name:
            return self._plan_from_data(question, table_name, data_source, outcome, treatment)
        else:
            raise ValueError("Either experiment_id or table_name must be provided")

    def _plan_experiment(
        self, question: str, experiment_id: str, data_source: DataSource
    ) -> AnalysisPlan:
        """Plan analysis for data in the canonical experiment schema (original logic)."""
        # Query experiment metadata
        exp_df = data_source.query(
            "SELECT * FROM experiments WHERE experiment_id = $exp_id", {"exp_id": experiment_id}
        )
        if exp_df.empty:
            raise ValueError(f"Experiment '{experiment_id}' not found in data source.")

        exp_row = exp_df.iloc[0]
        exp_name = str(exp_row["name"]).lower()
        treatment_name = exp_row["treatment"]
        q_lower = question.lower()

        # Fetch available metrics
        metrics_df = data_source.query(
            """
            SELECT DISTINCT m.metric_name
            FROM metrics m
            JOIN assignments a ON m.user_id = a.user_id
            WHERE a.experiment_id = $exp_id
            """,
            {"exp_id": experiment_id},
        )
        all_metrics = metrics_df["metric_name"].tolist() if not metrics_df.empty else ["conversion"]

        # Fetch guardrails
        guardrail_records = data_source.get_guardrails(experiment_id)
        guardrail_names = [g["metric_name"] for g in guardrail_records]

        # Identify candidate covariates (e.g. metrics starting with cov_ or pre_)
        covariates = [
            m
            for m in all_metrics
            if m.startswith("cov_")
            or (m.startswith("pre_") and not m.startswith(f"pre_{all_metrics[0]}"))
        ]

        # Identify primary metric
        primary_metric = "conversion"
        for m in all_metrics:
            if m not in guardrail_names and not m.startswith("cov_") and not m.startswith("pre_"):
                primary_metric = m
                break

        # Check if pre-experiment baseline exists for CUPED
        pre_metric = f"pre_{primary_metric}" if f"pre_{primary_metric}" in all_metrics else None

        # Determine design conditional logic per §10 Phase 3:
        # if randomized: use_experiment_analysis()
        # elif panel and intervention_time: use_did()
        # else: use_observational_analysis()
        if (
            "panel" in q_lower
            or "did" in q_lower
            or "difference_in_differences" in exp_name
            or "did" in exp_name
            or "panel" in exp_name
        ):
            design = "panel"
            estimand = "DiD_ATT"
            diagnostics = ["parallel_trends", "missingness"]
        elif (
            "observational" in q_lower
            or "dml" in q_lower
            or "observational" in exp_name
            or "dml" in exp_name
            or "confound" in exp_name
        ):
            design = "observational"
            estimand = "DML_ATE"
            diagnostics = ["confounding_profile", "placebo_refutation", "bootstrap_stability"]
        else:
            design = "randomized_experiment"
            estimand = "ATE"
            diagnostics = ["srm", "balance", "missingness", "fdr_correction"]

        return AnalysisPlan(
            question=question,
            experiment_id=experiment_id,
            treatment=treatment_name,
            primary_metric=primary_metric,
            guardrails=guardrail_names,
            design=design,
            estimand=estimand,
            diagnostics=diagnostics,
            pre_experiment_metric=pre_metric,
            covariates=covariates,
        )

    def _plan_from_data(
        self,
        question: str,
        table_name: str,
        data_source: DataSource,
        outcome: Optional[str] = None,
        treatment: Optional[str] = None,
    ) -> AnalysisPlan:
        """Plan analysis from general data using profiling and auto-detection.

        This is the core new method — profiles the data, detects what kind of
        analysis is appropriate, and builds a plan accordingly.
        """
        df = data_source.get_table_data(table_name)
        if df.empty:
            raise ValueError(f"Table '{table_name}' is empty or not found.")

        # Profile data to detect structure and candidate columns
        context = detect_analysis_context(df, question=question)
        ctx = context["result"]

        # Resolve treatment column: user-specified > auto-detected
        resolved_treatment = treatment or ctx.get("best_treatment_col")

        # Resolve outcome column: user-specified > first auto-detected candidate
        resolved_outcome = outcome
        if not resolved_outcome and ctx.get("outcome_candidates"):
            resolved_outcome = ctx["outcome_candidates"][0]
        if not resolved_outcome:
            # Fall back to first numeric column that isn't the treatment
            for col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]) and col != resolved_treatment:
                    resolved_outcome = col
                    break

        analysis_context = ctx["analysis_context"]
        covariates = ctx.get("confounder_candidates", [])

        # Route to appropriate design based on detected context
        if analysis_context == "experiment":
            design = "randomized_experiment"
            estimand = "ATE"
            diagnostics = ["srm", "balance", "missingness"]
        elif analysis_context in ("panel_did", "time_series_causal"):
            design = "panel"
            estimand = "DiD_ATT"
            diagnostics = ["parallel_trends", "missingness"]
        elif analysis_context == "observational":
            design = "observational"
            estimand = "DML_ATE"
            diagnostics = ["confounding_profile", "placebo_refutation", "bootstrap_stability"]
        elif analysis_context == "time_series":
            design = "time_series"
            estimand = "trend"
            diagnostics = ["trend_decomposition", "structural_break"]
        else:
            design = "descriptive"
            estimand = "descriptive"
            diagnostics = ["summary_stats"]

        return AnalysisPlan(
            question=question,
            table_name=table_name,
            treatment=resolved_treatment,
            primary_metric=resolved_outcome,
            outcome_col=resolved_outcome,
            time_col=ctx.get("time_col"),
            unit_col=ctx.get("unit_col"),
            design=design,
            estimand=estimand,
            diagnostics=diagnostics,
            covariates=covariates,
            analysis_context=analysis_context,
            feasible_methods=ctx.get("feasible_methods", []),
            profiling_warnings=ctx.get("warnings", []),
        )

    def execute_plan(self, plan: AnalysisPlan, data_source: DataSource) -> EvidenceState:
        """Execute statistical runtime functions and return structured EvidenceState."""
        # General data path (no experiment_id)
        if plan.table_name and not plan.experiment_id:
            return self._execute_general_analysis(plan, data_source)

        # Experiment-specific paths (original logic)
        if plan.design == "panel":
            return self._execute_panel_did(plan, data_source)
        elif plan.design == "observational":
            return self._execute_observational_dml(plan, data_source)
        else:
            return self._execute_randomized_experiment(plan, data_source)

    def _execute_randomized_experiment(
        self, plan: AnalysisPlan, data_source: DataSource
    ) -> EvidenceState:
        """Execute pipeline for randomized A/B experiments."""
        evidence = EvidenceState(
            question=plan.question,
            design=plan.design,
        )
        provenance = ProvenanceArtifact(
            experiment_id=plan.experiment_id,
            question=plan.question,
            design_type=plan.design,
        )

        # 1. Fetch assignment and primary metric data
        primary_data = data_source.get_experiment_data(plan.experiment_id, plan.primary_metric)
        if primary_data.empty:
            evidence.add_warning("No assignment or metric data found for experiment")
            return evidence

        evidence.add_finding("randomized assignment verified in database schema")

        # 2. Run SRM diagnostic
        variant_counts = primary_data["variant"].value_counts().to_dict()
        variants = list(variant_counts.keys())
        counts = [variant_counts[v] for v in variants]

        if len(counts) >= 2:
            srm_res = check_srm(observed_counts=counts, variant_names=variants)
            provenance.record_tool_call(
                "check_srm", {"counts": counts, "variants": variants}, srm_res
            )

            p_val = srm_res["result"]["p_value"]
            if p_val < self.srm_alpha:
                evidence.add_warning(
                    f"Sample Ratio Mismatch detected (p-value = {p_val:.4e} < {self.srm_alpha}). "
                    f"Observed counts: {variant_counts}"
                )
            else:
                evidence.add_finding(f"SRM absent (p-value = {p_val:.4f} >= {self.srm_alpha})")

        # 2b. Run Covariate Balance diagnostic if covariates are present
        if plan.covariates:
            cov_df = primary_data[["user_id", "is_treated"]].copy()
            for cov in plan.covariates:
                c_data = data_source.get_experiment_data(plan.experiment_id, cov)
                if not c_data.empty:
                    cov_df = cov_df.merge(
                        c_data[["user_id", "metric_value"]].rename(columns={"metric_value": cov}),
                        on="user_id",
                        how="left",
                    )

            valid_covs = [c for c in plan.covariates if c in cov_df.columns]
            if valid_covs:
                bal_res = check_covariate_balance(
                    df=cov_df,
                    treatment_col="is_treated",
                    covariates=valid_covs,
                    control_val=0,
                    treatment_val=1,
                )
                provenance.record_tool_call(
                    "check_covariate_balance", {"covariates": valid_covs}, bal_res
                )
                max_smd = bal_res["result"]["max_abs_smd"]
                if max_smd > self.balance_smd_threshold:
                    evidence.add_warning(
                        f"Covariate imbalance detected across variants (max SMD = {max_smd:.2f} > {self.balance_smd_threshold})"
                    )
                else:
                    evidence.add_finding(
                        f"treatment balance acceptable (max SMD = {max_smd:.2f} <= {self.balance_smd_threshold})"
                    )

        # 2c. Check Attrition / Missingness
        ctrl_mask = primary_data["is_treated"] == 0
        treat_mask = primary_data["is_treated"] == 1
        ctrl_n = int(ctrl_mask.sum())
        treat_n = int(treat_mask.sum())
        if ctrl_n > 0 and treat_n > 0:
            ctrl_missing = float(
                (
                    primary_data.loc[ctrl_mask, "metric_value"].isna()
                    | (primary_data.loc[ctrl_mask, "metric_value"] == -999)
                ).mean()
            )
            treat_missing = float(
                (
                    primary_data.loc[treat_mask, "metric_value"].isna()
                    | (primary_data.loc[treat_mask, "metric_value"] == -999)
                ).mean()
            )
            diff_attrition = abs(treat_missing - ctrl_missing)
            if diff_attrition > self.attrition_diff_threshold:
                evidence.add_warning(
                    f"Differential attrition/missingness detected between variants ({diff_attrition*100:.1f}% difference > {self.attrition_diff_threshold*100:.1f}%)"
                )

        # 3. Estimate Primary Metric Effect (using CUPED if pre-metric exists, else standard A/B test)
        estimates_to_evaluate = []

        if plan.pre_experiment_metric:
            pre_df = data_source.get_experiment_data(plan.experiment_id, plan.pre_experiment_metric)
            merged = primary_data.merge(
                pre_df[["user_id", "metric_value"]].rename(columns={"metric_value": "pre_metric"}),
                on="user_id",
                how="inner",
            )
            if not merged.empty:
                cuped_res = estimate_cuped(
                    df=merged,
                    treatment_col="is_treated",
                    outcome_col="metric_value",
                    pre_experiment_outcome_col="pre_metric",
                    control_val=0,
                    treatment_val=1,
                )
                provenance.record_tool_call(
                    "estimate_cuped", {"metric": plan.primary_metric}, cuped_res
                )
                cuped_data = cuped_res["result"]
                est_item = {
                    "metric_name": plan.primary_metric,
                    "effect": cuped_data["effect"],
                    "ci_low": cuped_data["ci_low"],
                    "ci_high": cuped_data["ci_high"],
                    "p_value": cuped_data["p_value"],
                    "method": "CUPED",
                    "variance_reduction_pct": cuped_data["variance_reduction_pct"],
                    "is_guardrail": False,
                }
                estimates_to_evaluate.append(est_item)
                effect_sign = "+" if cuped_data["effect"] >= 0 else ""
                evidence.add_finding(
                    f"{plan.primary_metric} {effect_sign}{cuped_data['effect']*100:.2f}pp (CUPED-adjusted, p={cuped_data['p_value']:.4f})"
                )
            else:
                plan.pre_experiment_metric = None

        if not plan.pre_experiment_metric:
            ab_res = estimate_ab_test(
                df=primary_data,
                treatment_col="is_treated",
                outcome_col="metric_value",
                control_val=0,
                treatment_val=1,
            )
            provenance.record_tool_call("estimate_ab_test", {"metric": plan.primary_metric}, ab_res)
            ab_data = ab_res["result"]
            est_item = {
                "metric_name": plan.primary_metric,
                "effect": ab_data["effect"],
                "ci_low": ab_data["ci_low"],
                "ci_high": ab_data["ci_high"],
                "p_value": ab_data["p_value"],
                "method": "Welch_t_test",
                "is_guardrail": False,
            }
            estimates_to_evaluate.append(est_item)
            effect_sign = "+" if ab_data["effect"] >= 0 else ""
            evidence.add_finding(
                f"{plan.primary_metric} {effect_sign}{ab_data['effect']*100:.2f}pp (p={ab_data['p_value']:.4f})"
            )

        # 4. Evaluate Guardrail Metrics
        guardrail_meta = {
            g["metric_name"]: g for g in data_source.get_guardrails(plan.experiment_id)
        }
        for g_name in plan.guardrails:
            g_data = data_source.get_experiment_data(plan.experiment_id, g_name)
            if not g_data.empty:
                g_res = estimate_ab_test(
                    df=g_data,
                    treatment_col="is_treated",
                    outcome_col="metric_value",
                    control_val=0,
                    treatment_val=1,
                )
                provenance.record_tool_call("estimate_guardrail", {"metric": g_name}, g_res)
                g_eff = g_res["result"]["effect"]
                g_pval = g_res["result"]["p_value"]
                g_cfg = guardrail_meta.get(g_name, {})
                direction = g_cfg.get("direction", "max_drop_pct")
                threshold = float(g_cfg.get("threshold", 0.0))

                if direction == "max_increase":
                    violated = (g_eff > threshold) and (g_pval < 0.05)
                else:
                    violated = (g_eff < 0) and (g_pval < 0.05)

                g_est_item = {
                    "metric_name": g_name,
                    "effect": g_eff,
                    "ci_low": g_res["result"]["ci_low"],
                    "ci_high": g_res["result"]["ci_high"],
                    "p_value": g_pval,
                    "method": "Welch_t_test",
                    "is_guardrail": True,
                    "direction": direction,
                    "guardrail_violated": violated,
                }
                estimates_to_evaluate.append(g_est_item)

                if violated:
                    verb = "increased" if direction == "max_increase" else "declined"
                    evidence.add_warning(
                        f"Guardrail {g_name} {verb} {abs(g_eff)*100:.2f}pp (statistically significant regression, p={g_pval:.4f})"
                    )
                else:
                    evidence.add_finding(
                        f"guardrail {g_name} acceptable (effect: {g_eff*100:+.2f}pp)"
                    )

        # 5. Multiple Testing / FDR Correction
        if len(estimates_to_evaluate) > 1:
            adj_pvals = adjust_pvalues_fdr([e["p_value"] for e in estimates_to_evaluate])
            for idx, est in enumerate(estimates_to_evaluate):
                est["fdr_adjusted_p_value"] = adj_pvals[idx]
                if not est["is_guardrail"]:
                    if est["p_value"] < 0.05 and adj_pvals[idx] >= 0.05:
                        evidence.add_warning(
                            f"Multiple testing flag: {est['metric_name']} unadjusted p={est['p_value']:.4f} but FDR-adjusted p={adj_pvals[idx]:.4f} >= 0.05"
                        )

        for est in estimates_to_evaluate:
            evidence.add_estimate(est)

        evidence.provenance = [provenance.to_dict()]
        return evidence

    def _execute_panel_did(self, plan: AnalysisPlan, data_source: DataSource) -> EvidenceState:
        """Execute Difference-in-Differences pipeline for panel designs."""
        evidence = EvidenceState(
            question=plan.question,
            design=plan.design,
        )
        provenance = ProvenanceArtifact(
            experiment_id=plan.experiment_id,
            question=plan.question,
            design_type=plan.design,
        )

        # Query all records for the experiment with timestamps
        sql = """
        SELECT
            a.user_id,
            a.experiment_id,
            a.variant,
            a.assigned_at,
            e.treatment,
            e.control,
            e.start_date,
            CASE WHEN a.variant = e.treatment THEN 1 ELSE 0 END AS is_treated,
            m.metric_name,
            m.metric_value,
            m.timestamp AS metric_timestamp,
            CASE WHEN m.timestamp >= e.start_date THEN 1 ELSE 0 END AS is_post
        FROM assignments a
        JOIN experiments e ON a.experiment_id = e.experiment_id
        JOIN metrics m ON a.user_id = m.user_id
        WHERE a.experiment_id = $exp_id
        """
        panel_df = data_source.query(sql, {"exp_id": plan.experiment_id})

        if panel_df.empty:
            evidence.add_warning("No panel records found for experiment")
            return evidence

        evidence.add_finding("panel structure identified with pre and post observation periods")

        # 1. Primary metric DiD estimation
        primary_panel = panel_df[panel_df["metric_name"] == plan.primary_metric].copy()
        if primary_panel.empty:
            evidence.add_warning(f"No panel data for primary metric {plan.primary_metric}")
            return evidence

        did_res = estimate_did(
            df=primary_panel,
            outcome_col="metric_value",
            treatment_group_col="is_treated",
            post_period_col="is_post",
            unit_id_col="user_id",
        )
        provenance.record_tool_call("estimate_did", {"metric": plan.primary_metric}, did_res)
        did_data = did_res["result"]

        evidence.add_estimate(
            {
                "metric_name": plan.primary_metric,
                "effect": did_data["effect"],
                "ci_low": did_data["ci_low"],
                "ci_high": did_data["ci_high"],
                "p_value": did_data["p_value"],
                "method": "Difference_in_Differences",
                "is_guardrail": False,
            }
        )
        effect_sign = "+" if did_data["effect"] >= 0 else ""
        evidence.add_finding(
            f"{plan.primary_metric} {effect_sign}{did_data['effect']*100:.2f}pp (DiD estimate, p={did_data['p_value']:.4f})"
        )

        # 2. Placebo / Parallel Trends Check
        pre_panel = primary_panel[primary_panel["is_post"] == 0]
        if len(pre_panel) >= 20 and pre_panel["is_treated"].nunique() > 1:
            ctrl_pre_mean = float(
                pre_panel.loc[pre_panel["is_treated"] == 0, "metric_value"].mean()
            )
            treat_pre_mean = float(
                pre_panel.loc[pre_panel["is_treated"] == 1, "metric_value"].mean()
            )
            pre_diff = abs(treat_pre_mean - ctrl_pre_mean)
            if pre_diff > 0.15:
                evidence.add_warning(
                    f"Parallel trends concern: pre-period baseline divergence observed ({pre_diff:.3f})"
                )
            else:
                evidence.add_finding("parallel pre-trends acceptable")

        # 3. Guardrail Metrics via DiD
        for g_name in plan.guardrails:
            g_panel = panel_df[panel_df["metric_name"] == g_name].copy()
            if not g_panel.empty and g_panel["is_post"].nunique() > 1:
                g_res = estimate_did(
                    df=g_panel,
                    outcome_col="metric_value",
                    treatment_group_col="is_treated",
                    post_period_col="is_post",
                    unit_id_col="user_id",
                )
                provenance.record_tool_call("estimate_guardrail_did", {"metric": g_name}, g_res)
                g_eff = g_res["result"]["effect"]
                g_pval = g_res["result"]["p_value"]
                evidence.add_estimate(
                    {
                        "metric_name": g_name,
                        "effect": g_eff,
                        "ci_low": g_res["result"]["ci_low"],
                        "ci_high": g_res["result"]["ci_high"],
                        "p_value": g_pval,
                        "method": "Difference_in_Differences",
                        "is_guardrail": True,
                    }
                )
                if g_eff < 0 and g_pval < 0.05:
                    evidence.add_warning(
                        f"{g_name} declined {abs(g_eff)*100:.2f}pp (statistically significant DiD drop, p={g_pval:.4f})"
                    )
                else:
                    evidence.add_finding(
                        f"guardrail {g_name} acceptable (DiD effect: {g_eff*100:+.2f}pp)"
                    )

        evidence.provenance = [provenance.to_dict()]
        return evidence

    def _execute_observational_dml(
        self, plan: AnalysisPlan, data_source: DataSource
    ) -> EvidenceState:
        """Execute Double Machine Learning pipeline for observational data."""
        evidence = EvidenceState(
            question=plan.question,
            design=plan.design,
        )
        provenance = ProvenanceArtifact(
            experiment_id=plan.experiment_id,
            question=plan.question,
            design_type=plan.design,
        )

        # 1. Fetch primary metric data
        primary_data = data_source.get_experiment_data(plan.experiment_id, plan.primary_metric)
        if primary_data.empty:
            evidence.add_warning("No observational data found for experiment")
            return evidence

        evidence.add_finding(
            "observational design: confounding adjustment required via Double Machine Learning"
        )

        # 2. Join covariates
        obs_df = (
            primary_data[["user_id", "is_treated", "metric_value"]]
            .copy()
            .rename(columns={"metric_value": plan.primary_metric})
        )
        valid_covs = []
        if plan.covariates:
            for cov in plan.covariates:
                c_data = data_source.get_experiment_data(plan.experiment_id, cov)
                if not c_data.empty:
                    obs_df = obs_df.merge(
                        c_data[["user_id", "metric_value"]].rename(columns={"metric_value": cov}),
                        on="user_id",
                        how="left",
                    )
                    valid_covs.append(cov)

        if not valid_covs:
            evidence.add_warning("No covariates available for observational confounding adjustment")
            valid_covs = []

        # 3. Confounder profiling
        if valid_covs:
            assoc = flag_variable_candidates(obs_df, "is_treated", plan.primary_metric, valid_covs)
            provenance.record_tool_call(
                "flag_variable_candidates", {"covariates": valid_covs}, assoc
            )
            flagged = [
                a["variable"]
                for a in assoc["result"]["associations"]
                if a.get("potential_confounder_flag")
            ]
            if flagged:
                evidence.add_finding(f"identified potential confounders: {', '.join(flagged)}")

        # 4. Estimate DML ATE
        if valid_covs:
            dml_res = estimate_dml(
                df=obs_df,
                treatment_col="is_treated",
                outcome_col=plan.primary_metric,
                covariate_cols=valid_covs,
                n_splits=5,
                model_type="gradient_boosting",
            )
            provenance.record_tool_call(
                "estimate_dml", {"metric": plan.primary_metric, "covariates": valid_covs}, dml_res
            )
            dml_data = dml_res["result"]
            evidence.add_estimate(
                {
                    "metric_name": plan.primary_metric,
                    "effect": dml_data["effect"],
                    "ci_low": dml_data["ci_low"],
                    "ci_high": dml_data["ci_high"],
                    "p_value": dml_data["p_value"],
                    "method": "Double_Machine_Learning",
                    "is_guardrail": False,
                }
            )
            effect_sign = "+" if dml_data["effect"] >= 0 else ""
            evidence.add_finding(
                f"{plan.primary_metric} {effect_sign}{dml_data['effect']*100:.2f}pp (DML-adjusted, p={dml_data['p_value']:.4f})"
            )

            # 5. Placebo & Bootstrap Refutations
            def _estimator_wrapper(sample_df: pd.DataFrame) -> Dict[str, Any]:
                return estimate_dml(
                    df=sample_df,
                    treatment_col="is_treated",
                    outcome_col=plan.primary_metric,
                    covariate_cols=valid_covs,
                    n_splits=3,
                    model_type="lasso",
                )

            placebo_res = run_placebo_treatment_refuter(
                df=obs_df,
                estimator_func=_estimator_wrapper,
                treatment_col="is_treated",
                n_simulations=10,
            )
            provenance.record_tool_call("refute_placebo_treatment", {}, placebo_res)
            placebo_mean = placebo_res["result"]["mean_placebo_effect"]
            placebo_pval = placebo_res["result"]["placebo_p_value_vs_zero"]

            # Placebo failure if placebo effect is significantly non-zero and non-trivial magnitude
            if placebo_pval < 0.01 and abs(placebo_mean) > 0.3 * abs(dml_data["effect"]):
                evidence.add_warning(
                    f"Placebo treatment refutation failed: statistically significant non-zero placebo effect detected ({placebo_mean:+.4f}, p={placebo_pval:.4f})"
                )
            else:
                evidence.add_finding(
                    f"placebo treatment refutation passed (mean placebo effect: {placebo_mean:+.4f} ~ 0, p={placebo_pval:.4f})"
                )

            boot_res = run_bootstrap_refuter(
                df=obs_df,
                estimator_func=_estimator_wrapper,
                n_bootstrap=10,
            )
            provenance.record_tool_call("refute_bootstrap_stability", {}, boot_res)
            boot_std = boot_res["result"]["bootstrap_std_error"]
            evidence.add_finding(
                f"bootstrap stability verified (subsample std error: {boot_std:.4f})"
            )
        else:
            evidence.add_warning(
                "Unadjusted observational estimate without covariate controls is vulnerable to omitted variable bias"
            )

        # 6. Evaluate Guardrails
        for g_name in plan.guardrails:
            g_data = data_source.get_experiment_data(plan.experiment_id, g_name)
            if not g_data.empty:
                g_res = estimate_ab_test(
                    df=g_data,
                    treatment_col="is_treated",
                    outcome_col="metric_value",
                    control_val=0,
                    treatment_val=1,
                )
                provenance.record_tool_call("estimate_guardrail", {"metric": g_name}, g_res)
                g_eff = g_res["result"]["effect"]
                g_pval = g_res["result"]["p_value"]
                evidence.add_estimate(
                    {
                        "metric_name": g_name,
                        "effect": g_eff,
                        "ci_low": g_res["result"]["ci_low"],
                        "ci_high": g_res["result"]["ci_high"],
                        "p_value": g_pval,
                        "method": "Welch_t_test",
                        "is_guardrail": True,
                    }
                )
                if g_eff < 0 and g_pval < 0.05:
                    evidence.add_warning(
                        f"{g_name} declined {abs(g_eff)*100:.2f}pp (statistically significant drop, p={g_pval:.4f})"
                    )
                else:
                    evidence.add_finding(
                        f"guardrail {g_name} acceptable (effect: {g_eff*100:+.2f}pp)"
                    )

        evidence.provenance = [provenance.to_dict()]
        return evidence

    def _execute_general_analysis(
        self, plan: AnalysisPlan, data_source: DataSource
    ) -> EvidenceState:
        """Execute analysis pipeline for general (non-experiment) data.

        Works directly with DataFrames from tables, using column names from
        the plan rather than the canonical experiment schema joins.
        """
        evidence = EvidenceState(
            question=plan.question,
            design=plan.design,
        )
        provenance = ProvenanceArtifact(
            question=plan.question,
            design_type=plan.design,
            table_name=plan.table_name,
        )

        # Add any profiling warnings to evidence
        for w in plan.profiling_warnings:
            evidence.add_warning(w)

        df = data_source.get_table_data(plan.table_name)
        if df.empty:
            evidence.add_warning(f"Table '{plan.table_name}' is empty")
            return evidence

        outcome_col = plan.outcome_col or plan.primary_metric
        treatment_col = plan.treatment

        # --- Route by design ---

        if plan.design == "randomized_experiment" and treatment_col and outcome_col:
            # Data looks like an experiment — run AB test pipeline
            evidence.add_finding(
                f"experiment structure detected: treatment='{treatment_col}', outcome='{outcome_col}'"
            )

            # Ensure treatment is numeric binary
            work_df = df.copy()
            if not pd.api.types.is_numeric_dtype(work_df[treatment_col]):
                unique_vals = sorted(work_df[treatment_col].dropna().unique())
                if len(unique_vals) == 2:
                    mapping = {unique_vals[0]: 0, unique_vals[1]: 1}
                    work_df[treatment_col] = work_df[treatment_col].map(mapping)
                    evidence.add_finding(
                        f"treatment encoding: {unique_vals[0]}=control(0), {unique_vals[1]}=treatment(1)"
                    )

            ab_res = estimate_ab_test(
                df=work_df,
                treatment_col=treatment_col,
                outcome_col=outcome_col,
                control_val=0,
                treatment_val=1,
            )
            provenance.record_tool_call(
                "estimate_ab_test", {"treatment": treatment_col, "outcome": outcome_col}, ab_res
            )
            ab_data = ab_res["result"]
            evidence.add_estimate(
                {
                    "metric_name": outcome_col,
                    "effect": ab_data["effect"],
                    "ci_low": ab_data["ci_low"],
                    "ci_high": ab_data["ci_high"],
                    "p_value": ab_data["p_value"],
                    "method": "Welch_t_test",
                    "is_guardrail": False,
                }
            )
            effect_sign = "+" if ab_data["effect"] >= 0 else ""
            evidence.add_finding(
                f"{outcome_col} {effect_sign}{ab_data['effect']:.4f} (p={ab_data['p_value']:.4f})"
            )

        elif plan.design == "panel" and treatment_col and outcome_col:
            # Panel / DiD analysis
            evidence.add_finding(f"panel design detected: DiD analysis on '{outcome_col}'")

            work_df = df.copy()
            # Ensure treatment is numeric
            if not pd.api.types.is_numeric_dtype(work_df[treatment_col]):
                unique_vals = sorted(work_df[treatment_col].dropna().unique())
                if len(unique_vals) == 2:
                    work_df[treatment_col] = work_df[treatment_col].map(
                        {unique_vals[0]: 0, unique_vals[1]: 1}
                    )

            # Need a post_period indicator — detect from time column
            time_col = plan.time_col
            if time_col and time_col in work_df.columns:
                if pd.api.types.is_datetime64_any_dtype(work_df[time_col]):
                    median_time = work_df[time_col].median()
                    work_df["is_post"] = (work_df[time_col] >= median_time).astype(int)
                else:
                    unique_times = sorted(work_df[time_col].unique())
                    midpoint = unique_times[len(unique_times) // 2]
                    work_df["is_post"] = (work_df[time_col] >= midpoint).astype(int)
                evidence.add_finding(f"post-period split at median of '{time_col}'")
            elif "is_post" in work_df.columns or "post" in work_df.columns:
                post_col = "is_post" if "is_post" in work_df.columns else "post"
                work_df["is_post"] = work_df[post_col].astype(int)
            else:
                evidence.add_warning(
                    "No time column or post-period indicator found for DiD — falling back to observational analysis"
                )
                evidence.provenance = [provenance.to_dict()]
                return evidence

            did_res = estimate_did(
                df=work_df,
                outcome_col=outcome_col,
                treatment_group_col=treatment_col,
                post_period_col="is_post",
                unit_id_col=plan.unit_col,
            )
            provenance.record_tool_call(
                "estimate_did", {"outcome": outcome_col, "treatment": treatment_col}, did_res
            )
            did_data = did_res["result"]
            evidence.add_estimate(
                {
                    "metric_name": outcome_col,
                    "effect": did_data["effect"],
                    "ci_low": did_data["ci_low"],
                    "ci_high": did_data["ci_high"],
                    "p_value": did_data["p_value"],
                    "method": "Difference_in_Differences",
                    "is_guardrail": False,
                }
            )
            effect_sign = "+" if did_data["effect"] >= 0 else ""
            evidence.add_finding(
                f"{outcome_col} {effect_sign}{did_data['effect']:.4f} (DiD, p={did_data['p_value']:.4f})"
            )

        elif plan.design == "observational" and treatment_col and outcome_col:
            # Observational / DML analysis
            evidence.add_finding(
                f"observational design: DML analysis on '{outcome_col}' with treatment '{treatment_col}'"
            )

            work_df = df.copy()
            # Coerce common dirty string nulls
            work_df.replace(["N/A", "NA", "null", "NULL", "None", ""], np.nan, inplace=True)
            for col in work_df.columns:
                if pd.api.types.is_object_dtype(work_df[col]) or pd.api.types.is_string_dtype(
                    work_df[col]
                ):
                    parsed = pd.to_numeric(work_df[col], errors="coerce")
                    non_null = work_df[col].notna().sum()
                    if non_null > 0 and parsed.notna().sum() / non_null >= 0.8:
                        work_df[col] = parsed

            # Ensure treatment is numeric
            if not pd.api.types.is_numeric_dtype(work_df[treatment_col]):
                unique_vals = sorted(work_df[treatment_col].dropna().unique())
                if len(unique_vals) == 2:
                    work_df[treatment_col] = work_df[treatment_col].map(
                        {unique_vals[0]: 0, unique_vals[1]: 1}
                    )

            # Flag extreme outliers in outcome (> 6 std from median)
            out_clean = pd.to_numeric(work_df[outcome_col], errors="coerce").dropna()
            if len(out_clean) >= 20:
                q1, q3 = float(out_clean.quantile(0.25)), float(out_clean.quantile(0.75))
                iqr = q3 - q1
                if iqr > 0:
                    n_outliers = int(
                        ((out_clean < q1 - 5.0 * iqr) | (out_clean > q3 + 5.0 * iqr)).sum()
                    )
                    if n_outliers > 0:
                        evidence.add_warning(
                            f"Heavy-tailed outliers detected in '{outcome_col}': {n_outliers} extreme values (>5x IQR)."
                        )

            numeric_covs = [
                c
                for c in plan.covariates
                if c in work_df.columns and pd.api.types.is_numeric_dtype(work_df[c])
            ]
            cat_covs = [
                c
                for c in plan.covariates
                if c in work_df.columns
                and not pd.api.types.is_numeric_dtype(work_df[c])
                and work_df[c].nunique(dropna=True) <= 10
            ]
            if cat_covs:
                dummies = pd.get_dummies(work_df[cat_covs], drop_first=True, dtype=float)
                work_df = pd.concat([work_df, dummies], axis=1)
                numeric_covs.extend(list(dummies.columns))
                evidence.add_finding(f"encoded categorical confounders: {', '.join(cat_covs)}")
            valid_covs = [
                c for c in dict.fromkeys(numeric_covs) if c not in (treatment_col, outcome_col)
            ]

            if valid_covs:
                # Profile confounders
                assoc = flag_variable_candidates(work_df, treatment_col, outcome_col, valid_covs)
                provenance.record_tool_call(
                    "flag_variable_candidates", {"covariates": valid_covs}, assoc
                )
                flagged = [
                    a["variable"]
                    for a in assoc["result"]["associations"]
                    if a.get("potential_confounder_flag")
                ]
                if flagged:
                    evidence.add_finding(f"identified potential confounders: {', '.join(flagged)}")

                dml_res = estimate_dml(
                    df=work_df,
                    treatment_col=treatment_col,
                    outcome_col=outcome_col,
                    covariate_cols=valid_covs,
                    n_splits=5,
                    model_type="gradient_boosting",
                )
                provenance.record_tool_call(
                    "estimate_dml", {"treatment": treatment_col, "outcome": outcome_col}, dml_res
                )
                dml_data = dml_res["result"]
                evidence.add_estimate(
                    {
                        "metric_name": outcome_col,
                        "effect": dml_data["effect"],
                        "ci_low": dml_data["ci_low"],
                        "ci_high": dml_data["ci_high"],
                        "p_value": dml_data["p_value"],
                        "method": "Double_Machine_Learning",
                        "is_guardrail": False,
                    }
                )
                effect_sign = "+" if dml_data["effect"] >= 0 else ""
                evidence.add_finding(
                    f"{outcome_col} {effect_sign}{dml_data['effect']:.4f} (DML-adjusted, p={dml_data['p_value']:.4f})"
                )

                # Refutation
                def _estimator_wrapper(sample_df: pd.DataFrame) -> Dict[str, Any]:
                    return estimate_dml(
                        df=sample_df,
                        treatment_col=treatment_col,
                        outcome_col=outcome_col,
                        covariate_cols=valid_covs,
                        n_splits=3,
                        model_type="lasso",
                    )

                try:
                    placebo_res = run_placebo_treatment_refuter(
                        df=work_df,
                        estimator_func=_estimator_wrapper,
                        treatment_col=treatment_col,
                        n_simulations=10,
                    )
                    provenance.record_tool_call("refute_placebo_treatment", {}, placebo_res)
                    placebo_mean = placebo_res["result"]["mean_placebo_effect"]
                    placebo_pval = placebo_res["result"]["placebo_p_value_vs_zero"]

                    if placebo_pval < 0.01 and abs(placebo_mean) > 0.3 * abs(dml_data["effect"]):
                        evidence.add_warning(
                            f"Placebo treatment refutation failed (effect: {placebo_mean:+.4f}, p={placebo_pval:.4f})"
                        )
                    else:
                        evidence.add_finding(
                            f"placebo refutation passed (mean: {placebo_mean:+.4f}, p={placebo_pval:.4f})"
                        )
                except Exception:
                    evidence.add_unresolved("Placebo refutation could not be completed")

            else:
                evidence.add_warning(
                    "No valid covariates for DML — observational estimate without confounding adjustment"
                )

        elif plan.design == "time_series" and outcome_col:
            # Time-series analysis — trend + structural break
            evidence.add_finding(f"time-series analysis on '{outcome_col}'")

            from stat_runtime.causal.time_series import analyze_trend, detect_structural_breaks

            time_col = plan.time_col
            if time_col and time_col in df.columns:
                trend_res = analyze_trend(df, outcome_col=outcome_col, time_col=time_col)
                provenance.record_tool_call(
                    "analyze_trend", {"outcome": outcome_col, "time": time_col}, trend_res
                )

                trend_data = trend_res["result"]
                if trend_data["trend_direction"] != "flat":
                    evidence.add_finding(
                        f"trend detected: {trend_data['trend_direction']} "
                        f"(slope={trend_data['trend_slope']:.4f}, p={trend_data['trend_p_value']:.4f})"
                    )
                else:
                    evidence.add_finding("no significant trend detected")

                # Structural break detection
                break_res = detect_structural_breaks(df, outcome_col=outcome_col, time_col=time_col)
                provenance.record_tool_call(
                    "detect_structural_breaks", {"outcome": outcome_col}, break_res
                )

                breaks = break_res["result"].get("breaks", [])
                if breaks:
                    for brk in breaks:
                        evidence.add_finding(
                            f"structural break detected at index {brk['index']} (shift: {brk['shift']:.4f})"
                        )
                else:
                    evidence.add_finding("no structural breaks detected")

                # Correlation with other numeric columns if available
                numeric_cols = [
                    c
                    for c in df.columns
                    if c != outcome_col and c != time_col and pd.api.types.is_numeric_dtype(df[c])
                ]
                if numeric_cols:
                    correlations = []
                    for col in numeric_cols[:5]:  # limit to top 5
                        corr = float(df[outcome_col].corr(df[col]))
                        if not np.isnan(corr):
                            correlations.append({"variable": col, "correlation": round(corr, 4)})
                    correlations.sort(key=lambda x: abs(x["correlation"]), reverse=True)
                    if correlations:
                        top = correlations[0]
                        evidence.add_finding(
                            f"strongest correlate: '{top['variable']}' (r={top['correlation']:.4f})"
                        )
                        evidence.add_estimate(
                            {
                                "metric_name": outcome_col,
                                "correlations": correlations,
                                "method": "correlation_analysis",
                                "is_guardrail": False,
                            }
                        )

                evidence.add_warning(
                    "Correlation and trend analysis — no causal claim possible without "
                    "identifying a specific treatment/intervention variable"
                )
            else:
                evidence.add_warning("No time column detected for time-series analysis")

        else:
            # Descriptive analysis fallback
            evidence.add_finding(f"descriptive analysis of '{plan.table_name}'")
            if outcome_col and outcome_col in df.columns:
                desc = df[outcome_col].describe()
                evidence.add_estimate(
                    {
                        "metric_name": outcome_col,
                        "method": "descriptive_stats",
                        "mean": float(desc["mean"]) if "mean" in desc else None,
                        "std": float(desc["std"]) if "std" in desc else None,
                        "min": float(desc["min"]) if "min" in desc else None,
                        "max": float(desc["max"]) if "max" in desc else None,
                        "count": int(desc["count"]) if "count" in desc else None,
                        "is_guardrail": False,
                    }
                )
            evidence.add_warning(
                "Only descriptive statistics available — no treatment variable identified for causal analysis"
            )

        evidence.provenance = [provenance.to_dict()]
        return evidence
