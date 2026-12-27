"""Unit tests for the 4-arm Frontier vs. Without-LLM vs. With-MCP benchmark runner."""

import json

from causal_agent.eval.frontier_benchmark import (
    OPENROUTER_CHAT_URL,
    FrontierBenchmarkRunner,
    OpenRouterClient,
    count_ungrounded_numbers,
    format_comparison_markdown,
)


class _MockLLMClient:
    """Mock OpenRouterClient that simulates tool-calling and final JSON answers."""

    def __init__(self, mode: str = "direct"):
        self.mode = mode
        self.calls = 0

    def chat(self, model, messages, tools=None, temperature=0.0):
        self.calls += 1
        # If tools are provided and we haven't called one yet in this conversation, issue a tool call
        has_tool_msg = any(m.get("role") == "tool" for m in messages)
        if tools and not has_tool_msg:
            tool_name = tools[0]["function"]["name"]
            if tool_name == "analyze_question":
                args = {"question": "Should we roll out?", "experiment_id": "exp_01_clean_win"}
            else:
                args = {"sql": "SELECT COUNT(*) AS n FROM experiments"}
            return {
                "usage": {"prompt_tokens": 100, "completion_tokens": 30},
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": tool_name, "arguments": json.dumps(args)},
                                }
                            ],
                        }
                    }
                ],
            }

        # Final answer
        if has_tool_msg:
            # Grounded answer echoing 0.03
            content = json.dumps(
                {
                    "verdict": "rollout",
                    "estimated_effect": 0.03,
                    "rationale": "Grounded in tool output.",
                }
            )
        else:
            # Ungrounded llm_only answer with a fabricated number 0.042
            content = json.dumps(
                {
                    "verdict": "rollout",
                    "estimated_effect": 0.042,
                    "rationale": "Estimated lift 0.042 without tools.",
                }
            )
        return {
            "usage": {"prompt_tokens": 120, "completion_tokens": 40},
            "choices": [{"message": {"role": "assistant", "content": content}}],
        }


def test_openrouter_client_prefers_openrouter(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = OpenRouterClient()
    assert client.base_url == OPENROUTER_CHAT_URL
    assert client.api_key == "sk-or-test"


def test_count_ungrounded_numbers():
    resp = '{"verdict": "rollout", "estimated_effect": 0.031, "p_value": 0.002}'
    tool_out = ['{"effect": 0.031, "p_value": 0.002}']
    ungrounded, total = count_ungrounded_numbers(resp, tool_out)
    assert total == 2
    assert ungrounded == 0

    halluc_resp = '{"verdict": "rollout", "estimated_effect": 0.095, "p_value": 0.0001}'
    ungrounded2, total2 = count_ungrounded_numbers(halluc_resp, tool_out)
    assert total2 == 2
    assert ungrounded2 == 2


def test_four_arms_benchmark_runner():
    mock_client = _MockLLMClient()
    runner = FrontierBenchmarkRunner(llm_client=mock_client)
    summaries = runner.run(
        arms=["deterministic", "llm_only", "llm_python", "llm_mcp"],
        models=["anthropic/claude-sonnet-4"],
        max_scenarios=2,
    )
    assert len(summaries) == 4
    arms = {s.arm: s for s in summaries}
    assert arms["deterministic"].decision_accuracy_pct == 100.0
    assert arms["deterministic"].false_positive_rollouts == 0
    assert arms["llm_mcp"].results[0].tool_calls == 1
    assert arms["llm_python"].results[0].tool_calls == 1
    assert arms["llm_only"].results[0].hallucinated_numbers >= 1

    md = format_comparison_markdown(summaries)
    assert "Frontier vs. Without-LLM vs. With-MCP Benchmark" in md
    assert "llm_mcp" in md
