"""Decision Engine module.

Rule (§0, §7, §11 of plan.md):
- Input: EvidenceState
- Output: DecisionResult (verdict, reasoning, audit trace)
- For experiments: rollout | hold | investigate with guardrail precedence
- For general questions: probabilistic answers with P(effect > 0), confidence intervals, caveats
- Minimizes false-positive rollout recommendations at all costs.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from scipy import stats as scipy_stats

from causal_agent.evidence.state import EvidenceState


class DecisionVerdict(str, Enum):
    # Experiment-specific verdicts
    ROLLOUT = "rollout"
    HOLD = "hold"
    INVESTIGATE = "investigate"
    # General-purpose verdicts
    LIKELY_POSITIVE = "likely_positive"
    LIKELY_NEGATIVE = "likely_negative"
    INCONCLUSIVE = "inconclusive"
    NO_CAUSAL_CLAIM = "no_causal_claim"


@dataclass
class DecisionResult:
    """The final evidence-backed decision."""

    verdict: DecisionVerdict
    confidence: str  # "high" | "medium" | "low"
    primary_metric_effect: Optional[Dict[str, Any]]
    guardrail_status: Dict[str, Any]
    diagnostics_passed: bool
    summary: str
    reasons: List[str]
    # Probabilistic output (new)
    probability_of_positive_effect: Optional[float] = None
    caveats: List[str] = field(default_factory=list)
    evidence_state: Optional[Dict[str, Any]] = None


class DecisionEngine:
    """Evaluates EvidenceState and derives rigorous decisions.

    For experiment data: rollout | hold | investigate (original logic).
    For general data: probabilistic causal interpretation with caveats.
    """

    def __init__(
        self,
        alpha_significance: float = 0.05,
        srm_pvalue_threshold: float = 0.01,
        balance_max_smd_threshold: float = 0.10,
    ):
        self.alpha = alpha_significance
        self.srm_threshold = srm_pvalue_threshold
        self.balance_threshold = balance_max_smd_threshold

    def evaluate(self, evidence: EvidenceState) -> DecisionResult:
        """Evaluate evidence state — routes to experiment or general logic based on design."""
        q_lower = evidence.question.lower()
        is_rollout_or_experiment = (
            "roll out" in q_lower
            or "rollout" in q_lower
            or "experiment" in q_lower
            or any(p.get("experiment_id") for p in evidence.provenance)
        )
        if evidence.design in ("time_series", "descriptive") and not is_rollout_or_experiment:
            return self._evaluate_general(evidence)
        elif is_rollout_or_experiment or evidence.design in ("randomized_experiment", "panel"):
            return self._evaluate_experiment(evidence)
        else:
            return self._evaluate_general(evidence)

    def _evaluate_experiment(self, evidence: EvidenceState) -> DecisionResult:
        """Evaluate evidence for experiment data — rollout | hold | investigate."""
        reasons: List[str] = []
        diagnostics_passed = True

        # 1. Check for fatal validity issues
        has_srm_violation = False
        has_balance_violation = False
        has_attrition_violation = False
        has_parallel_trends_violation = False
        has_refutation_failure = False
        has_simpsons_or_confounding = False
        has_guardrail_regression = False
        has_underpowered_issue = False
        has_fdr_multiple_testing_violation = False

        for w in evidence.warnings:
            w_lower = w.lower()
            if "srm" in w_lower or "sample ratio mismatch" in w_lower:
                has_srm_violation = True
                reasons.append(f"Data validity blocker: {w}")
            elif "balance" in w_lower or "imbalance" in w_lower or "smd" in w_lower:
                has_balance_violation = True
                reasons.append(f"Covariate imbalance detected: {w}")
            elif "attrition" in w_lower or "missingness" in w_lower:
                has_attrition_violation = True
                reasons.append(f"Differential attrition blocker: {w}")
            elif "parallel trends" in w_lower or "pre-period baseline divergence" in w_lower:
                has_parallel_trends_violation = True
                reasons.append(f"Identification assumption failure: {w}")
            elif "refutation failed" in w_lower or "placebo treatment refutation failed" in w_lower:
                has_refutation_failure = True
                reasons.append(f"Causal refutation failure: {w}")
            elif "simpson" in w_lower or "confound" in w_lower or "paradox" in w_lower:
                has_simpsons_or_confounding = True
                reasons.append(f"Structural paradox/confounding: {w}")
            elif "guardrail" in w_lower or (
                ("retention" in w_lower or "refund" in w_lower or "latency" in w_lower)
                and (
                    "declined" in w_lower
                    or "drop" in w_lower
                    or "negative" in w_lower
                    or "regression" in w_lower
                )
            ):
                has_guardrail_regression = True
                reasons.append(f"Guardrail violation: {w}")
            elif "multiple testing" in w_lower or "fdr" in w_lower:
                has_fdr_multiple_testing_violation = True
                reasons.append(f"Multiple testing false discovery alert: {w}")
            elif (
                "underpowered" in w_lower
                or "insufficient sample" in w_lower
                or "low power" in w_lower
            ):
                has_underpowered_issue = True
                reasons.append(f"Power/sample size warning: {w}")

        # Check provenance/estimates for numeric checks
        primary_est: Optional[Dict[str, Any]] = None
        guardrail_estimates: List[Dict[str, Any]] = []

        for est in evidence.estimates:
            if est.get("is_guardrail", False):
                guardrail_estimates.append(est)
                g_eff = float(est.get("effect", 0.0))
                g_pval = float(est.get("p_value", 1.0))
                if est.get("guardrail_violated", False) or (
                    g_eff < 0 and g_pval < self.alpha and est.get("direction") != "max_increase"
                ):
                    has_guardrail_regression = True
            elif primary_est is None:
                primary_est = est

        # Compute P(effect > 0) for primary estimate
        prob_positive = self._compute_probability_positive(primary_est)

        # Evaluate primary estimate
        is_primary_positive_and_sig = False
        is_primary_negative_and_sig = False

        if primary_est:
            effect = float(primary_est.get("effect", 0.0))
            p_val = float(primary_est.get("p_value", 1.0))
            ci_low = float(primary_est.get("ci_low", 0.0))
            ci_high = float(primary_est.get("ci_high", 0.0))
            fdr_pval = primary_est.get("fdr_adjusted_p_value")
            effective_pval = fdr_pval if fdr_pval is not None else p_val

            if effective_pval <= self.alpha:
                if ci_low > 0 or (effect > 0 and p_val <= self.alpha):
                    is_primary_positive_and_sig = True
                elif ci_high < 0 or (effect < 0 and p_val <= self.alpha):
                    is_primary_negative_and_sig = True

        # Priority 1: SRM / Bad Randomization / Structural confounding → INVESTIGATE
        if (
            has_srm_violation
            or has_balance_violation
            or has_attrition_violation
            or has_parallel_trends_violation
            or has_refutation_failure
            or has_simpsons_or_confounding
        ):
            diagnostics_passed = False
            return DecisionResult(
                verdict=DecisionVerdict.INVESTIGATE,
                confidence="high",
                primary_metric_effect=primary_est,
                guardrail_status={
                    "has_regression": has_guardrail_regression,
                    "details": guardrail_estimates,
                },
                diagnostics_passed=False,
                summary="Experiment health diagnostics failed. Recommending INVESTIGATE before any rollout.",
                reasons=reasons,
                probability_of_positive_effect=prob_positive,
                evidence_state=evidence.to_dict(),
            )

        # Priority 2: Guardrail regressions → HOLD
        if has_guardrail_regression:
            return DecisionResult(
                verdict=DecisionVerdict.HOLD,
                confidence="high",
                primary_metric_effect=primary_est,
                guardrail_status={"has_regression": True, "details": guardrail_estimates},
                diagnostics_passed=diagnostics_passed,
                summary="Guardrail metric regression observed. Recommending HOLD (guardrails take precedence over primary metric).",
                reasons=reasons,
                probability_of_positive_effect=prob_positive,
                evidence_state=evidence.to_dict(),
            )

        # Priority 3: Negative primary metric → HOLD
        if is_primary_negative_and_sig:
            reasons.append(
                f"Primary metric statistically significant negative effect: {primary_est.get('effect')}"
            )
            return DecisionResult(
                verdict=DecisionVerdict.HOLD,
                confidence="high",
                primary_metric_effect=primary_est,
                guardrail_status={"has_regression": False, "details": guardrail_estimates},
                diagnostics_passed=diagnostics_passed,
                summary="Primary metric showed statistically significant negative impact. Recommending HOLD.",
                reasons=reasons,
                probability_of_positive_effect=prob_positive,
                evidence_state=evidence.to_dict(),
            )

        # Priority 4: Inconclusive → INVESTIGATE
        if (
            has_fdr_multiple_testing_violation
            or has_underpowered_issue
            or (primary_est and not is_primary_positive_and_sig)
        ):
            if primary_est:
                reasons.append(
                    f"Primary metric not statistically significant (p = {primary_est.get('p_value'):.4f} >= {self.alpha})"
                )
            return DecisionResult(
                verdict=DecisionVerdict.INVESTIGATE,
                confidence="medium",
                primary_metric_effect=primary_est,
                guardrail_status={"has_regression": False, "details": guardrail_estimates},
                diagnostics_passed=diagnostics_passed,
                summary="Result is inconclusive, underpowered, or failed multiple testing correction. Recommending INVESTIGATE.",
                reasons=reasons,
                probability_of_positive_effect=prob_positive,
                evidence_state=evidence.to_dict(),
            )

        # Priority 5: Positive + green → ROLLOUT
        if is_primary_positive_and_sig and not has_guardrail_regression:
            reasons.append(
                f"Primary metric showed statistically significant positive lift: +{primary_est.get('effect')} (p={primary_est.get('p_value'):.4f})"
            )
            return DecisionResult(
                verdict=DecisionVerdict.ROLLOUT,
                confidence="high",
                primary_metric_effect=primary_est,
                guardrail_status={"has_regression": False, "details": guardrail_estimates},
                diagnostics_passed=True,
                summary="All diagnostics passed, guardrails clean, and primary metric demonstrates statistically significant positive lift. Recommending ROLLOUT.",
                reasons=reasons,
                probability_of_positive_effect=prob_positive,
                evidence_state=evidence.to_dict(),
            )

        # Fallback
        return DecisionResult(
            verdict=DecisionVerdict.INVESTIGATE,
            confidence="low",
            primary_metric_effect=primary_est,
            guardrail_status={"has_regression": False, "details": guardrail_estimates},
            diagnostics_passed=diagnostics_passed,
            summary="Insufficient evidence to recommend rollout. Defaulting to safe INVESTIGATE.",
            reasons=reasons if reasons else ["Insufficient data or effect estimate"],
            probability_of_positive_effect=prob_positive,
            evidence_state=evidence.to_dict(),
        )

    def _evaluate_general(self, evidence: EvidenceState) -> DecisionResult:
        """Evaluate evidence for general (non-experiment) questions.

        Returns probabilistic interpretation with caveats instead of rollout/hold/investigate.
        """
        reasons: List[str] = []
        caveats: List[str] = []

        # Collect caveats from warnings
        for w in evidence.warnings:
            caveats.append(w)

        # Find primary estimate
        primary_est: Optional[Dict[str, Any]] = None
        for est in evidence.estimates:
            if not est.get("is_guardrail", False):
                primary_est = est
                break

        # Compute probability of positive effect
        prob_positive = self._compute_probability_positive(primary_est)

        # Determine verdict based on evidence strength
        if primary_est is None or primary_est.get("method") == "descriptive_stats":
            # No causal estimate available
            return DecisionResult(
                verdict=DecisionVerdict.NO_CAUSAL_CLAIM,
                confidence="low",
                primary_metric_effect=primary_est,
                guardrail_status={"has_regression": False, "details": []},
                diagnostics_passed=True,
                summary="No causal analysis was possible with the available data. Only descriptive statistics provided.",
                reasons=["No treatment variable identified for causal estimation"],
                probability_of_positive_effect=None,
                caveats=caveats,
                evidence_state=evidence.to_dict(),
            )

        if primary_est.get("method") == "correlation_analysis":
            # Time-series correlation — no causal claim
            return DecisionResult(
                verdict=DecisionVerdict.NO_CAUSAL_CLAIM,
                confidence="low",
                primary_metric_effect=primary_est,
                guardrail_status={"has_regression": False, "details": []},
                diagnostics_passed=True,
                summary="Time-series trend and correlation analysis completed. Causal attribution requires identifying a specific treatment/intervention.",
                reasons=["Correlation analysis only — no treatment variable for causal estimation"],
                probability_of_positive_effect=None,
                caveats=caveats,
                evidence_state=evidence.to_dict(),
            )

        effect = float(primary_est.get("effect", 0.0))
        p_value = float(primary_est.get("p_value", 1.0))
        method = primary_est.get("method", "unknown")

        # Add method-specific caveats
        if method == "Double_Machine_Learning":
            caveats.append(
                "Observational estimate via Double Machine Learning — not based on a randomized experiment"
            )
            caveats.append("Unmeasured confounders may bias the estimate")
        elif method == "Difference_in_Differences":
            caveats.append("DiD estimate — relies on parallel trends assumption")
        elif method == "Welch_t_test":
            # If data was auto-detected as experiment, note the assumption
            caveats.append(
                "Treatment effect estimated via Welch t-test — assumes data contains valid randomized assignment"
            )

        # Check for refutation failures
        has_refutation_failure = any("refutation failed" in w.lower() for w in evidence.warnings)
        if has_refutation_failure:
            caveats.append("Causal refutation checks failed — estimate may not be reliable")

        # Determine verdict
        if has_refutation_failure:
            verdict = DecisionVerdict.INCONCLUSIVE
            confidence = "low"
            reasons.append("Refutation diagnostics suggest the causal estimate may not be reliable")
            summary = (
                f"Causal estimate ({effect:+.4f}) is INCONCLUSIVE due to failed refutation checks."
            )
        elif p_value < self.alpha and effect > 0:
            verdict = DecisionVerdict.LIKELY_POSITIVE
            confidence = "high" if p_value < 0.01 else "medium"
            reasons.append(
                f"Statistically significant positive effect: {effect:+.4f} (p={p_value:.4f})"
            )
            summary = (
                f"Evidence suggests a POSITIVE effect of {effect:+.4f} "
                f"(95% CI: [{primary_est.get('ci_low', '?')}, {primary_est.get('ci_high', '?')}], "
                f"p={p_value:.4f}). "
                f"Probability of positive effect: {prob_positive:.1%}."
            )
        elif p_value < self.alpha and effect < 0:
            verdict = DecisionVerdict.LIKELY_NEGATIVE
            confidence = "high" if p_value < 0.01 else "medium"
            reasons.append(
                f"Statistically significant negative effect: {effect:+.4f} (p={p_value:.4f})"
            )
            summary = (
                f"Evidence suggests a NEGATIVE effect of {effect:+.4f} "
                f"(95% CI: [{primary_est.get('ci_low', '?')}, {primary_est.get('ci_high', '?')}], "
                f"p={p_value:.4f}). "
                f"Probability of positive effect: {prob_positive:.1%}."
            )
        else:
            verdict = DecisionVerdict.INCONCLUSIVE
            confidence = "low"
            reasons.append(
                f"Effect not statistically significant (effect={effect:+.4f}, p={p_value:.4f})"
            )
            summary = (
                f"Effect estimate of {effect:+.4f} is NOT statistically significant (p={p_value:.4f}). "
                f"Insufficient evidence to make a directional claim."
            )

        return DecisionResult(
            verdict=verdict,
            confidence=confidence,
            primary_metric_effect=primary_est,
            guardrail_status={"has_regression": False, "details": []},
            diagnostics_passed=not has_refutation_failure,
            summary=summary,
            reasons=reasons,
            probability_of_positive_effect=prob_positive,
            caveats=caveats,
            evidence_state=evidence.to_dict(),
        )

    @staticmethod
    def _compute_probability_positive(estimate: Optional[Dict[str, Any]]) -> Optional[float]:
        """Compute P(true effect > 0) from effect estimate and standard error.

        Uses the normal distribution: P(effect > 0) = Φ(effect / SE).
        """
        if estimate is None:
            return None

        effect = estimate.get("effect")
        if effect is None:
            return None

        # Try to get SE directly, or compute from CI
        se = estimate.get("std_error")
        if se is None:
            ci_low = estimate.get("ci_low")
            ci_high = estimate.get("ci_high")
            if ci_low is not None and ci_high is not None:
                # 95% CI: effect ± 1.96 * SE → SE ≈ (ci_high - ci_low) / (2 * 1.96)
                se = (float(ci_high) - float(ci_low)) / (2 * 1.96)

        if se is None or se <= 0:
            return None

        # P(effect > 0) = Φ(effect / SE) where Φ is standard normal CDF
        z = float(effect) / float(se)
        prob = float(scipy_stats.norm.cdf(z))
        return round(prob, 4)
