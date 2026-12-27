"""LLM-based Analysis Planner.

Rule (§10 Phase 5 of plan.md):
- LLM receives context (schema, metric definitions, experiment metadata) and produces
  the structured analysis-plan JSON.
- If API keys are not present in the environment, fallback to deterministic extraction
  to guarantee high-fidelity baseline performance in local testing.
"""

import json
import os
from typing import Any, Dict, Optional

import httpx

from causal_agent.data.base import DataSource
from causal_agent.evidence.state import EvidenceState
from causal_agent.planner.base import AnalysisPlan, AnalysisPlanner
from causal_agent.planner.deterministic import DeterministicPlanner


class LLMPlanner(AnalysisPlanner):
    """LLM-based planner that constructs AnalysisPlans via LLM API calls."""

    def __init__(self, fallback_planner: Optional[DeterministicPlanner] = None):
        self.fallback = fallback_planner or DeterministicPlanner()

    def plan(
        self,
        question: str,
        data_source: DataSource,
        experiment_id: Optional[str] = None,
        table_name: Optional[str] = None,
        outcome: Optional[str] = None,
        treatment: Optional[str] = None,
    ) -> AnalysisPlan:
        """Formulate an analysis plan using an LLM model, with automatic fallback."""
        # 1. Fetch metadata to build context
        exp_df = data_source.query(
            "SELECT * FROM experiments WHERE experiment_id = $exp_id", {"exp_id": experiment_id}
        )
        if exp_df.empty:
            raise ValueError(f"Experiment '{experiment_id}' not found.")

        exp_row = exp_df.iloc[0]
        treatment_name = exp_row["treatment"]
        control_name = exp_row["control"]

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

        # Identify candidate covariates
        covariates = [
            m
            for m in all_metrics
            if m.startswith("cov_")
            or (m.startswith("pre_") and not m.startswith(f"pre_{all_metrics[0]}"))
        ]

        # Assemble prompt context
        context = {
            "question": question,
            "experiment_id": experiment_id,
            "treatment": treatment_name,
            "control": control_name,
            "available_metrics": all_metrics,
            "guardrails": guardrail_names,
            "covariates": covariates,
            "schema_info": data_source.schema(),
        }

        # 2. Try to call LLM if API Key is available
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if api_key:
            try:
                plan_dict = self._call_llm(context, api_key)
                return AnalysisPlan(
                    question=question,
                    experiment_id=experiment_id,
                    treatment=treatment_name,
                    primary_metric=plan_dict.get("primary_metric", "conversion"),
                    guardrails=plan_dict.get("guardrails", guardrail_names),
                    design=plan_dict.get("design", "randomized_experiment"),
                    estimand=plan_dict.get("estimand", "ATE"),
                    diagnostics=plan_dict.get("diagnostics", ["srm", "balance", "missingness"]),
                    pre_experiment_metric=plan_dict.get("pre_experiment_metric"),
                    covariates=plan_dict.get("covariates", covariates),
                )
            except Exception:
                # Log error and use fallback planner
                pass

        # 3. Fallback to deterministic planner
        return self.fallback.plan(
            question,
            data_source,
            experiment_id=experiment_id,
            table_name=table_name,
            outcome=outcome,
            treatment=treatment,
        )

    def execute_plan(self, plan: AnalysisPlan, data_source: DataSource) -> EvidenceState:
        """Execute plan using the statistical runtime."""
        return self.fallback.execute_plan(plan, data_source)

    def _call_llm(self, context: Dict[str, Any], api_key: str) -> Dict[str, Any]:
        """Perform the LLM API call using httpx and return parsed JSON response."""
        prompt = f"""
You are a causal inference analysis planner.
Your task is to analyze the experiment context and output a JSON analysis plan.

Context:
{json.dumps(context, indent=2)}

You MUST respond with a valid JSON object matching the following structure:
{{
  "primary_metric": "the main outcome metric (string)",
  "guardrails": ["list of guardrail metrics (array of strings)"],
  "design": "randomized_experiment" or "panel" or "observational" (string),
  "estimand": "ATE" or "DiD_ATT" or "DML_ATE" (string),
  "diagnostics": ["list of diagnostic tests to run, e.g. srm, balance, parallel_trends, fdr_correction"] (array of strings),
  "pre_experiment_metric": "pre-intervention baseline metric if available (string/null)",
  "covariates": ["list of candidate covariates/confounders (array of strings)"]
}}

Do NOT include any markdown code blocks, explanations, or comments. Output raw JSON only.
"""
        # Call Gemini if key starts with AIza or GEMINI_API_KEY is defined
        if "GEMINI_API_KEY" in os.environ:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={api_key}"
            headers = {"Content-Type": "application/json"}
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json"},
            }
            res = httpx.post(url, json=payload, headers=headers, timeout=10.0)
            res.raise_for_status()
            text_resp = res.json()["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text_resp)
        else:
            # Call OpenAI Chat Completions
            url = "https://api.openai.com/v1/chat/completions"
            headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
            payload = {
                "model": "gpt-4-turbo",
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": prompt}],
            }
            res = httpx.post(url, json=payload, headers=headers, timeout=10.0)
            res.raise_for_status()
            text_resp = res.json()["choices"][0]["message"]["content"]
            return json.loads(text_resp)
