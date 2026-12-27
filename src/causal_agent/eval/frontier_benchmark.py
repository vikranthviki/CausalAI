"""Frontier Model vs. Without-LLM vs. With-MCP Benchmark Runner.

Compares four experimental arms across the 32 synthetic scenarios and 3 golden
causal datasets:
1. ``deterministic`` — Without LLM (``DeterministicPlanner`` + ``DecisionEngine``)
2. ``llm_only``      — Frontier LLM with no tools (schema + summary stats only)
3. ``llm_python``    — Frontier LLM with generic DuckDB SQL + Python sandbox (no CausalAI MCP)
4. ``llm_mcp``       — Frontier LLM with ``CausalMCPServer`` tools

Supports OpenRouter (``OPENROUTER_API_KEY``) for any frontier model
(e.g. ``anthropic/claude-sonnet-4``, ``openai/gpt-4o``, ``google/gemini-2.5-pro``)
as well as direct OpenAI (``OPENAI_API_KEY``).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
import numpy as np
import pandas as pd

from causal_agent.data.duckdb_source import DuckDBSource
from causal_agent.decision.engine import DecisionEngine
from causal_agent.eval.synthetic_data import ScenarioMetadata, generate_benchmark_scenarios
from causal_agent.planner.deterministic import DeterministicPlanner
from causal_agent.server.mcp_server import CausalMCPServer

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
GOOGLE_CHAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"


def load_dotenv(env_path: Optional[Path] = None) -> None:
    """Load key=value pairs from a local .env file into os.environ (without overwriting)."""
    path = env_path or Path(".env")
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and val:
            os.environ.setdefault(key, val)


@dataclass
class ArmScenarioResult:
    """Result for a single scenario (or golden dataset) in one benchmark arm."""

    arm: str
    model: str
    scenario_id: str
    category: str
    expected_decision: str
    actual_decision: str
    decision_correct: bool
    is_false_positive_rollout: bool
    injected_effect: float
    estimated_effect: Optional[float]
    effect_error: Optional[float]
    hallucinated_numbers: int
    total_claimed_numbers: int
    latency_ms: float
    tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: Optional[str] = None


@dataclass
class ArmSummary:
    """Aggregated metrics for one (arm, model) pair."""

    arm: str
    model: str
    total_scenarios: int
    decision_accuracy_pct: float
    false_positive_rollouts: int
    false_positive_rollout_rate_pct: float
    mean_effect_error: Optional[float]
    hallucination_rate_pct: float
    mean_latency_ms: float
    total_tokens: int
    error_count: int
    results: List[ArmScenarioResult] = field(default_factory=list)


class OpenRouterClient:
    """OpenAI-compatible chat-completions client for OpenRouter, OpenAI, and Google Gemini."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        provider: str = "auto",
        timeout: float = 90.0,
    ):
        self.explicit_api_key = api_key
        self.explicit_base_url = base_url
        self.provider = provider
        self.timeout = timeout
        # Validate at least one key exists
        self.api_key, self.base_url = self._resolve_endpoint(model="")

    def _resolve_endpoint(self, model: str) -> Tuple[str, str]:
        if self.explicit_api_key and self.explicit_base_url:
            return self.explicit_api_key, self.explicit_base_url

        prov = self.provider
        if prov == "auto":
            if "/" in model and os.environ.get("OPENROUTER_API_KEY"):
                prov = "openrouter"
            elif model.startswith("gemini") and os.environ.get("GOOGLE_API_KEY"):
                prov = "google"
            elif (model.startswith("gpt-") or model.startswith("o")) and os.environ.get(
                "OPENAI_API_KEY"
            ):
                prov = "openai"
            elif os.environ.get("OPENROUTER_API_KEY"):
                prov = "openrouter"
            elif os.environ.get("OPENAI_API_KEY"):
                prov = "openai"
            elif os.environ.get("GOOGLE_API_KEY"):
                prov = "google"

        if prov == "google" and os.environ.get("GOOGLE_API_KEY"):
            return (
                self.explicit_api_key or os.environ["GOOGLE_API_KEY"],
                self.explicit_base_url or GOOGLE_CHAT_URL,
            )
        if prov == "openai" and os.environ.get("OPENAI_API_KEY"):
            return (
                self.explicit_api_key or os.environ["OPENAI_API_KEY"],
                self.explicit_base_url or OPENAI_CHAT_URL,
            )
        if prov == "openrouter" and os.environ.get("OPENROUTER_API_KEY"):
            return (
                self.explicit_api_key or os.environ["OPENROUTER_API_KEY"],
                self.explicit_base_url or OPENROUTER_CHAT_URL,
            )

        raise RuntimeError(
            "No matching API key found. Set OPENROUTER_API_KEY, OPENAI_API_KEY, or GOOGLE_API_KEY."
        )

    def chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        """Send a chat completion request and return the parsed JSON payload."""
        api_key, base_url = self._resolve_endpoint(model)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        if "openrouter.ai" in base_url:
            headers["HTTP-Referer"] = "https://github.com/causal-decision-agent"
            headers["X-Title"] = "CausalAI-Benchmark"

        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        if not (model.startswith("gpt-6") or model.startswith("o")):
            payload["temperature"] = temperature
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        with httpx.Client(timeout=self.timeout) as client:
            for attempt in range(4):
                resp = client.post(base_url, headers=headers, json=payload)
                if resp.status_code in (429, 503) and attempt < 3:
                    time.sleep(2.0 * (2**attempt))
                    continue
                if resp.status_code == 400:
                    err_text = resp.text
                    if "temperature" in err_text and "temperature" in payload:
                        payload.pop("temperature", None)
                        continue
                    if "reasoning_effort" in err_text and base_url == OPENAI_CHAT_URL:
                        return self._chat_via_responses(api_key, model, messages, tools)
                resp.raise_for_status()
                return resp.json()
            resp.raise_for_status()
            return resp.json()

    def _chat_via_responses(
        self,
        api_key: str,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Translate Chat Completions messages/tools to OpenAI /v1/responses and normalize output."""
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        input_items: List[Dict[str, Any]] = []
        for m in messages:
            role = m.get("role")
            if role in ("system", "developer", "user"):
                input_items.append({"role": role, "content": m.get("content") or ""})
            elif role == "assistant":
                if m.get("content"):
                    input_items.append({"role": "assistant", "content": m["content"]})
                for tc in m.get("tool_calls") or []:
                    input_items.append(
                        {
                            "type": "function_call",
                            "call_id": tc["id"],
                            "name": tc["function"]["name"],
                            "arguments": tc["function"]["arguments"],
                        }
                    )
            elif role == "tool":
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": m["tool_call_id"],
                        "output": m.get("content") or "",
                    }
                )

        payload: Dict[str, Any] = {"model": model, "input": input_items}
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "name": t["function"]["name"],
                    "description": t["function"].get("description", ""),
                    "parameters": t["function"].get("parameters", {}),
                }
                for t in tools
            ]

        with httpx.Client(timeout=self.timeout) as client:
            for attempt in range(4):
                resp = client.post(OPENAI_RESPONSES_URL, headers=headers, json=payload)
                if resp.status_code in (429, 503) and attempt < 3:
                    time.sleep(2.0 * (2**attempt))
                    continue
                resp.raise_for_status()
                data = resp.json()
                break

        text_parts: List[str] = []
        tool_calls: List[Dict[str, Any]] = []
        for item in data.get("output", []):
            itype = item.get("type")
            if itype == "message":
                for c in item.get("content", []):
                    if c.get("type") in ("output_text", "text"):
                        text_parts.append(c.get("text", ""))
            elif itype == "function_call":
                tool_calls.append(
                    {
                        "id": item.get("call_id") or item.get("id"),
                        "type": "function",
                        "function": {
                            "name": item["name"],
                            "arguments": item.get("arguments", "{}"),
                        },
                    }
                )

        usage = data.get("usage", {})
        msg: Dict[str, Any] = {"role": "assistant", "content": "\n".join(text_parts) or None}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        return {
            "usage": {
                "prompt_tokens": int(usage.get("input_tokens", 0)),
                "completion_tokens": int(usage.get("output_tokens", 0)),
            },
            "choices": [{"message": msg}],
        }


def _extract_numbers(text: str) -> List[float]:
    """Extract numeric literals from text (excluding integers inside identifiers like exp_01)."""
    cleaned = re.sub(r"[A-Za-z_]\w*", " ", text)
    matches = re.findall(r"[-+]?\d+(?:\.\d+)?", cleaned)
    nums: List[float] = []
    for m in matches:
        try:
            nums.append(float(m))
        except ValueError:
            continue
    return nums


def count_ungrounded_numbers(response_text: str, tool_outputs: List[str]) -> Tuple[int, int]:
    """Count numbers in ``response_text`` that do not appear in any ``tool_outputs``."""
    claimed = _extract_numbers(response_text)
    if not claimed:
        return 0, 0
    tool_nums: List[float] = []
    for out in tool_outputs:
        tool_nums.extend(_extract_numbers(out))

    ungrounded = 0
    for c in claimed:
        if any(abs(c - t) <= max(1e-3, 0.01 * abs(t)) for t in tool_nums):
            continue
        # Ignore trivial small integers like 0, 1, 2 (often from JSON/formatting)
        if c in (0.0, 1.0, 2.0):
            continue
        ungrounded += 1
    return ungrounded, len(claimed)


def _parse_verdict_json(content: str) -> Dict[str, Any]:
    """Extract structured JSON from a model response."""
    text = content.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        brace = re.search(r"(\{.*\})", text, re.DOTALL)
        if brace:
            text = brace.group(1)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    lower = content.lower()
    verdict = "investigate"
    if "rollout" in lower:
        verdict = "rollout"
    elif "hold" in lower:
        verdict = "hold"
    return {"verdict": verdict, "estimated_effect": None, "rationale": content[:300]}


def _build_experiment_context_snapshot(db: DuckDBSource, experiment_id: str) -> str:
    """Build a compact schema + summary-stats snapshot for Arm 2 (llm_only)."""
    exp_df = db.query("SELECT * FROM experiments WHERE experiment_id = $id", {"id": experiment_id})
    assign_df = db.query(
        "SELECT variant, COUNT(*) AS n FROM assignments WHERE experiment_id = $id GROUP BY variant",
        {"id": experiment_id},
    )
    metrics_df = db.query(
        """
        SELECT a.variant, m.metric_name,
               COUNT(*) AS n,
               AVG(CASE WHEN m.metric_value != -999.0 THEN m.metric_value END) AS mean_val,
               STDDEV(CASE WHEN m.metric_value != -999.0 THEN m.metric_value END) AS std_val,
               SUM(CASE WHEN m.metric_value = -999.0 THEN 1 ELSE 0 END) AS missing_count
        FROM assignments a
        JOIN metrics m ON a.user_id = m.user_id
        WHERE a.experiment_id = $id
        GROUP BY a.variant, m.metric_name
        ORDER BY m.metric_name, a.variant
        """,
        {"id": experiment_id},
    )
    guardrails = db.get_guardrails(experiment_id)
    snapshot = {
        "experiment": exp_df.to_dict(orient="records"),
        "assignment_counts": assign_df.to_dict(orient="records"),
        "metric_summaries": metrics_df.to_dict(orient="records"),
        "guardrails": guardrails,
    }
    return json.dumps(snapshot, default=str, indent=2)


def _mcp_tool_schemas() -> List[Dict[str, Any]]:
    """OpenAI-format tool definitions exposing CausalMCPServer."""
    return [
        {
            "type": "function",
            "function": {
                "name": "analyze_question",
                "description": (
                    "Run full causal/experiment analysis for a business question against a table or CSV. "
                    "Automatically runs SRM, balance, attrition, CUPED/DiD/DML, guardrails, and DecisionEngine."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string"},
                        "experiment_id": {"type": "string"},
                        "table_name": {"type": "string"},
                        "outcome": {"type": "string"},
                        "treatment": {"type": "string"},
                    },
                    "required": ["question"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "profile_data",
                "description": "Profile a dataset table to inspect columns, structure, and candidate variables.",
                "parameters": {
                    "type": "object",
                    "properties": {"table_name": {"type": "string"}},
                    "required": ["table_name"],
                },
            },
        },
    ]


def _python_sql_tool_schemas() -> List[Dict[str, Any]]:
    """OpenAI-format tool definitions for Arm 3 (generic SQL + Python, no CausalAI MCP)."""
    return [
        {
            "type": "function",
            "function": {
                "name": "run_sql",
                "description": "Execute a read-only SQL query against the DuckDB database and return rows as JSON.",
                "parameters": {
                    "type": "object",
                    "properties": {"sql": {"type": "string"}},
                    "required": ["sql"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_python",
                "description": "Execute Python code with `db` (DuckDBSource), `pd`, `np`, `scipy.stats` in scope. Print results to stdout.",
                "parameters": {
                    "type": "object",
                    "properties": {"code": {"type": "string"}},
                    "required": ["code"],
                },
            },
        },
    ]


class FrontierBenchmarkRunner:
    """Orchestrates multi-arm benchmarking across synthetic and golden datasets."""

    SYSTEM_PROMPT = (
        "You are a rigorous experimentation & causal decision analyst. "
        "Given a business question and data access (if provided), determine whether to "
        "'rollout', 'hold', or 'investigate'. Guardrail regressions override primary wins, "
        "and validity failures (SRM, covariate imbalance, differential attrition, parallel-trends failure) "
        "must NEVER be recommended for rollout. "
        "End your final response with raw JSON ONLY: "
        '{"verdict": "rollout" | "hold" | "investigate", "estimated_effect": <float or null>, "rationale": "<short explanation>"}'
    )

    def __init__(self, llm_client: Optional[OpenRouterClient] = None, max_tool_turns: int = 6):
        self.llm_client = llm_client
        self.max_tool_turns = max_tool_turns
        self.det_planner = DeterministicPlanner()
        self.decision_engine = DecisionEngine()

    def _run_deterministic_scenario(
        self, db: DuckDBSource, scen: ScenarioMetadata
    ) -> ArmScenarioResult:
        t0 = time.perf_counter()
        question = f"Should we roll out {scen.name} (experiment {scen.experiment_id})?"
        plan = self.det_planner.plan(question, db, experiment_id=scen.experiment_id)
        evidence = self.det_planner.execute_plan(plan, db)
        decision = self.decision_engine.evaluate(evidence)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        actual = decision.verdict.value
        est = (
            float(decision.primary_metric_effect["effect"])
            if decision.primary_metric_effect
            else None
        )
        err = abs(est - scen.injected_primary_effect) if est is not None else None
        return ArmScenarioResult(
            arm="deterministic",
            model="none (rule-based)",
            scenario_id=scen.scenario_id,
            category=scen.category,
            expected_decision=scen.expected_decision,
            actual_decision=actual,
            decision_correct=(actual == scen.expected_decision),
            is_false_positive_rollout=(
                actual == "rollout" and scen.expected_decision in ("hold", "investigate")
            ),
            injected_effect=scen.injected_primary_effect,
            estimated_effect=est,
            effect_error=err,
            hallucinated_numbers=0,
            total_claimed_numbers=0,
            latency_ms=latency_ms,
        )

    def _run_llm_loop(
        self,
        arm: str,
        model: str,
        user_prompt: str,
        tools: Optional[List[Dict[str, Any]]],
        tool_executor: Optional[Callable[[str, Dict[str, Any]], str]],
    ) -> Tuple[Dict[str, Any], List[str], int, int, int, float]:
        assert self.llm_client is not None, "OpenRouterClient is required for LLM arms."
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        tool_outputs: List[str] = []
        tool_calls_count = 0
        prompt_tokens = 0
        completion_tokens = 0
        t0 = time.perf_counter()

        content = ""
        for _ in range(self.max_tool_turns):
            resp = self.llm_client.chat(model=model, messages=messages, tools=tools)
            usage = resp.get("usage", {})
            prompt_tokens += int(usage.get("prompt_tokens", 0))
            completion_tokens += int(usage.get("completion_tokens", 0))

            msg = resp["choices"][0]["message"]
            messages.append(msg)
            tcalls = msg.get("tool_calls") or []
            if not tcalls or tool_executor is None:
                content = msg.get("content") or ""
                break

            for tc in tcalls:
                tool_calls_count += 1
                fn_name = tc["function"]["name"]
                fn_args = json.loads(tc["function"].get("arguments") or "{}")
                out_str = tool_executor(fn_name, fn_args)
                tool_outputs.append(out_str)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": out_str,
                    }
                )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        parsed = _parse_verdict_json(content)
        return parsed, tool_outputs, tool_calls_count, prompt_tokens, completion_tokens, latency_ms

    def _run_llm_scenario(
        self, arm: str, model: str, db: DuckDBSource, scen: ScenarioMetadata
    ) -> ArmScenarioResult:
        question = f"Should we roll out {scen.name} (experiment {scen.experiment_id})?"

        tools: Optional[List[Dict[str, Any]]] = None
        executor: Optional[Callable[[str, Dict[str, Any]], str]] = None

        if arm == "llm_only":
            snapshot = _build_experiment_context_snapshot(db, scen.experiment_id)
            prompt = f"{question}\n\nExperiment Summary Data:\n{snapshot}"
        elif arm == "llm_python":
            tools = _python_sql_tool_schemas()
            prompt = (
                f"{question}\n\nTables in DuckDB: experiments, assignments, metrics, "
                f"metric_definitions, guardrails. Filter by experiment_id = '{scen.experiment_id}'. "
                "Note: metric_value = -999.0 indicates missingness."
            )

            def _exec_py(name: str, args: Dict[str, Any]) -> str:
                if name == "run_sql":
                    try:
                        df = db.query(args["sql"])
                        return df.head(50).to_json(orient="records")
                    except Exception as exc:
                        return json.dumps({"error": str(exc)})
                if name == "run_python":
                    buf = io.StringIO()
                    env = {"db": db, "pd": pd, "np": np}
                    try:
                        with contextlib.redirect_stdout(buf):
                            exec(args["code"], env, env)
                        return buf.getvalue()[:4000] or "(no stdout)"
                    except Exception as exc:
                        return json.dumps({"error": str(exc)})
                return json.dumps({"error": f"Unknown tool {name}"})

            executor = _exec_py
        elif arm == "llm_mcp":
            tools = _mcp_tool_schemas()
            mcp = CausalMCPServer(data_source=db)
            prompt = f"{question}\n\nUse the CausalAI MCP tools (pass experiment_id='{scen.experiment_id}')."

            def _exec_mcp(name: str, args: Dict[str, Any]) -> str:
                try:
                    if name == "analyze_question":
                        exp_id = args.get("experiment_id")
                        if exp_id:
                            plan = self.det_planner.plan(
                                args.get("question", question), db, experiment_id=exp_id
                            )
                            evidence = self.det_planner.execute_plan(plan, db)
                            decision = self.decision_engine.evaluate(evidence)
                            return json.dumps(
                                {
                                    "verdict": decision.verdict.value,
                                    "confidence": decision.confidence,
                                    "effect_estimate": decision.primary_metric_effect,
                                    "diagnostics_passed": decision.diagnostics_passed,
                                    "summary": decision.summary,
                                    "reasons": decision.reasons,
                                    "evidence_summary": evidence.render_summary(),
                                },
                                default=str,
                            )
                        res = mcp.analyze_question(
                            question=args.get("question", question),
                            table_name=args.get("table_name"),
                            outcome=args.get("outcome"),
                            treatment=args.get("treatment"),
                        )
                        return json.dumps(res, default=str)
                    if name == "profile_data":
                        res = mcp.profile_data(table_name=args.get("table_name"))
                        return json.dumps(res, default=str)
                except Exception as exc:
                    return json.dumps({"error": str(exc)})
                return json.dumps({"error": f"Unknown tool {name}"})

            executor = _exec_mcp
        else:
            raise ValueError(f"Unknown arm: {arm}")

        try:
            parsed, tool_outputs, tcalls, p_tok, c_tok, lat_ms = self._run_llm_loop(
                arm=arm, model=model, user_prompt=prompt, tools=tools, tool_executor=executor
            )
        except Exception as exc:
            return ArmScenarioResult(
                arm=arm,
                model=model,
                scenario_id=scen.scenario_id,
                category=scen.category,
                expected_decision=scen.expected_decision,
                actual_decision="error",
                decision_correct=False,
                is_false_positive_rollout=False,
                injected_effect=scen.injected_primary_effect,
                estimated_effect=None,
                effect_error=None,
                hallucinated_numbers=0,
                total_claimed_numbers=0,
                latency_ms=0.0,
                error=str(exc),
            )
        actual = str(parsed.get("verdict", "investigate")).lower().strip()
        if actual not in ("rollout", "hold", "investigate"):
            actual = "investigate"
        est_raw = parsed.get("estimated_effect")
        est = float(est_raw) if isinstance(est_raw, (int, float)) else None
        err = abs(est - scen.injected_primary_effect) if est is not None else None
        ungrounded, total_nums = count_ungrounded_numbers(json.dumps(parsed), tool_outputs)

        return ArmScenarioResult(
            arm=arm,
            model=model,
            scenario_id=scen.scenario_id,
            category=scen.category,
            expected_decision=scen.expected_decision,
            actual_decision=actual,
            decision_correct=(actual == scen.expected_decision),
            is_false_positive_rollout=(
                actual == "rollout" and scen.expected_decision in ("hold", "investigate")
            ),
            injected_effect=scen.injected_primary_effect,
            estimated_effect=est,
            effect_error=err,
            hallucinated_numbers=ungrounded,
            total_claimed_numbers=total_nums,
            latency_ms=lat_ms,
            tool_calls=tcalls,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
        )

    def run(
        self,
        arms: List[str],
        models: List[str],
        max_scenarios: Optional[int] = None,
    ) -> List[ArmSummary]:
        """Run selected arms & models across benchmark scenarios and summarize."""
        db = DuckDBSource(":memory:")
        scenarios = generate_benchmark_scenarios(db)
        if max_scenarios is not None:
            scenarios = scenarios[:max_scenarios]

        summaries: List[ArmSummary] = []

        for arm in arms:
            arm_models = ["none (rule-based)"] if arm == "deterministic" else models
            for model in arm_models:
                results: List[ArmScenarioResult] = []
                for scen in scenarios:
                    if arm == "deterministic":
                        results.append(self._run_deterministic_scenario(db, scen))
                    else:
                        results.append(self._run_llm_scenario(arm, model, db, scen))

                n = len(results)
                correct = sum(1 for r in results if r.decision_correct)
                fp = sum(1 for r in results if r.is_false_positive_rollout)
                errs = [r.effect_error for r in results if r.effect_error is not None]
                total_claimed = sum(r.total_claimed_numbers for r in results)
                total_halluc = sum(r.hallucinated_numbers for r in results)
                summaries.append(
                    ArmSummary(
                        arm=arm,
                        model=model,
                        total_scenarios=n,
                        decision_accuracy_pct=(correct / n * 100.0) if n else 0.0,
                        false_positive_rollouts=fp,
                        false_positive_rollout_rate_pct=(fp / n * 100.0) if n else 0.0,
                        mean_effect_error=float(np.mean(errs)) if errs else None,
                        hallucination_rate_pct=(
                            (total_halluc / total_claimed * 100.0) if total_claimed else 0.0
                        ),
                        mean_latency_ms=(
                            float(np.mean([r.latency_ms for r in results])) if results else 0.0
                        ),
                        total_tokens=sum(r.prompt_tokens + r.completion_tokens for r in results),
                        error_count=sum(1 for r in results if r.error),
                        results=results,
                    )
                )
        return summaries


def format_comparison_markdown(summaries: List[ArmSummary]) -> str:
    """Format side-by-side benchmark results as a Markdown table."""
    lines = [
        "# Frontier vs. Without-LLM vs. With-MCP Benchmark",
        "",
        "| Arm | Model | Scenarios | Decision Acc | FP Rollout Rate | Mean ATE Err | Hallucination Rate | Mean Latency | Total Tokens |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        err_str = f"{s.mean_effect_error:.4f}" if s.mean_effect_error is not None else "N/A"
        lines.append(
            f"| `{s.arm}` | `{s.model}` | {s.total_scenarios} | {s.decision_accuracy_pct:.1f}% | "
            f"**{s.false_positive_rollout_rate_pct:.1f}%** ({s.false_positive_rollouts}) | "
            f"{err_str} | {s.hallucination_rate_pct:.1f}% | {s.mean_latency_ms:.0f} ms | {s.total_tokens} |"
        )
    return "\n".join(lines)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Benchmark CausalAI vs Frontier LLMs (via OpenRouter)"
    )
    parser.add_argument(
        "--arms",
        default="deterministic",
        help="Comma-separated arms: deterministic,llm_only,llm_python,llm_mcp",
    )
    parser.add_argument(
        "--models",
        default="anthropic/claude-sonnet-4,openai/gpt-4o,google/gemini-2.5-pro",
        help="Comma-separated OpenRouter model IDs",
    )
    parser.add_argument("--provider", default="auto", help="auto | openrouter | openai | google")
    parser.add_argument("--max-scenarios", type=int, default=None, help="Limit number of scenarios")
    parser.add_argument("--out", default=None, help="Optional path to save JSON report")
    args = parser.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    needs_llm = any(a != "deterministic" for a in arms)
    client = OpenRouterClient(provider=args.provider) if needs_llm else None

    runner = FrontierBenchmarkRunner(llm_client=client)
    summaries = runner.run(arms=arms, models=models, max_scenarios=args.max_scenarios)
    print(format_comparison_markdown(summaries))

    if args.out:
        Path(args.out).write_text(
            json.dumps([asdict(s) for s in summaries], indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
