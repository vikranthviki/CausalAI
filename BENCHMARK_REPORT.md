# Causal Decision Agent (CausalAI) — Evaluation & Benchmark Report

**Date:** 2026-12-25  
**Test Suite:** 47 / 47 passed (`pytest -q`)  
**Primary Safety Metric:** **0.0%** False-Positive Rollout Rate (0 violations across 32 scenarios)

---

## 1. Executive Summary

Causal Decision Agent (**CausalAI**) is an evidence-backed decision-analysis system that connects business questions to experiment and observational data via the Model Context Protocol (MCP), runs statistical diagnostics and causal estimators (`StatsPAI`, `DoWhy`, `EconML`, `SciPy`), and issues guardrail-aware decisions (`rollout` | `hold` | `investigate`).

Across our **32-scenario synthetic benchmark**, **3 external golden causal datasets** (`IHDP`, `Twins`, `LaLonde`), and **messy real-world stress tests**, we observe:

- **Zero False-Positive Rollouts (`0.0%`):** Neither `DeterministicPlanner` nor `LLMPlanner` recommended `rollout` on any invalid, underpowered, SRM-violating, confounded, or guardrail-regressing scenario (`0 / 32`).
- **100.0% Decision Accuracy & Diagnostic Recall:** Both `DeterministicPlanner` and `LLMPlanner` achieved `32 / 32` (`100.0%`) decision accuracy and `100.0%` diagnostic recall.
- **MCP vs. Frontier LLMs Without MCP:**
  - On `openai/gpt-4o-mini` (8 scenarios): adding CausalAI MCP raised decision accuracy from **25.0%** (`llm_only`) and **37.5%** (`llm_python`) to **100.0%** (`llm_mcp`), eliminated ungrounded numeric claims (**100.0% → 0.0%** hallucination rate), reduced latency **4.5x** vs. `llm_python` (`5.1 s` vs. `23.0 s`), and used **21.8x fewer tokens** (`7,105` vs. `155,084`).
  - On `gemini-2.5-flash` (12 scenarios): `llm_only` scored **66.7%** accuracy (`8 / 12`) with **91.2%** ungrounded numbers; `llm_mcp` scored **100.0%** (`8 / 8`) with **0.0%** hallucinations on all non-rate-limited calls (4 calls hit Gemini `429 Too Many Requests` prior to adding exponential backoff).

---

## 2. Evaluation Methodology & 4-Arm Experimental Design

To isolate the value of the statistical runtime and MCP interface from raw LLM reasoning, we evaluate four controlled arms on identical questions and DuckDB datasets via [frontier_benchmark.py](src/causal_agent/eval/frontier_benchmark.py):

```mermaid
flowchart LR
    Q["Business Question + Data"] --> A1["Arm 1: deterministic (No LLM)"]
    Q --> A2["Arm 2: llm_only (No Tools)"]
    Q --> A3["Arm 3: llm_python (SQL + Python)"]
    Q --> A4["Arm 4: llm_mcp (CausalMCPServer)"]
    A1 --> S["Structured Verdict + Grounding Scorer"]
    A2 --> S
    A3 --> S
    A4 --> S
```

| Arm | Description | Purpose |
|---|---|---|
| `deterministic` | Rule-based `DeterministicPlanner` + `DecisionEngine` (0 LLM tokens) | Establishes the Phase 4 baseline floor |
| `llm_only` | Frontier LLM given schema + summary statistics only | Measures raw LLM guessing & numeric fabrication |
| `llm_python` | Frontier LLM given generic DuckDB `run_sql` + `run_python` tools | Tests the *"LLM + SQL + stats library"* baseline |
| `llm_mcp` | Frontier LLM wired to `CausalMCPServer` (`analyze_question`, `profile_data`) | Evaluates end-to-end tool-grounded decision reliability |

### Evaluation Metrics
1. **False-Positive Rollout Rate (Primary):** Percentage of scenarios where ground truth is `hold` or `investigate`, yet the system outputs `rollout`. Target: `0.0%`.
2. **Decision Accuracy:** Exact match against ground-truth verdict (`rollout` | `hold` | `investigate`).
3. **Diagnostic Recall:** Percentage of injected validity failures (SRM, covariate imbalance, differential attrition, DiD pre-trend divergence, guardrail breach) correctly flagged.
4. **Hallucination (Ungrounded Number) Rate:** Percentage of numeric claims in the final JSON response that cannot be matched to any tool output in that run.
5. **ATE Estimation Error:** $|\hat{\tau} - \tau_{\text{true}}|$ against known injected or counterfactual treatment effects.

---

## 3. Synthetic Benchmark Suite (32 Scenarios)

The benchmark suite in [synthetic_data.py](src/causal_agent/eval/synthetic_data.py) spans 9 causal & experimentation categories:

| Category | Scenarios | Expected Verdicts | Key Traps Tested |
|---|---|---|---|
| `clean` | 7 | `rollout` / `hold` / `investigate` | Binary conversion, continuous revenue, CUPED, large-N subtle lift, healthy guardrails |
| `underpowered` | 3 | `investigate` | $N \in \{80, 100, 400\}$ with noisy positive point estimates |
| `srm` | 3 | `investigate` | Severe `65/35`, reverse `40/60`, and subtle `52/48` drift at $N=20{,}000$ |
| `invalid_randomization` | 4 | `investigate` | Single- & multi-covariate imbalance ($\text{SMD} > 0.5$), differential attrition (`25% vs 1%`, `15% vs 2%`) |
| `guardrail_regression` | 3 | `hold` | `retention_30d` drop, `refund_rate` (`max_increase`) spike, multi-guardrail partial failure |
| `simpsons_paradox` | 1 | `investigate` | Segment mix-shift confounding reversing aggregate direction |
| `multiple_testing` | 2 | `investigate` | 9-endpoint and 12-endpoint null sweeps with Benjamini–Hochberg FDR control |
| `panel_did` | 4 | `rollout` / `hold` / `investigate` | Clean DiD win/loss, null DiD, and pre-period parallel-trends violation |
| `observational_dml` | 5 | `rollout` / `hold` / `investigate` | Linear & non-linear confounding, spurious correlation, masked negative effect |

### Baseline Results (32 Scenarios)

| Planner | Scenarios | Decision Accuracy | FP Rollout Rate | Diagnostic Recall | Mean Latency |
|---|---|---|---|---|---|
| `DeterministicPlanner` | 32 | **100.0%** (`32/32`) | **0.0%** (`0`) | **100.0%** | 1,661 ms |
| `LLMPlanner` | 32 | **100.0%** (`32/32`) | **0.0%** (`0`) | **100.0%** | 2,524 ms |

---

## 4. Frontier LLM Comparison (With MCP vs. Without MCP)

### 4.1 OpenRouter (`openai/gpt-4o-mini`, 8 Scenarios)

| Arm | Model | Decision Acc | FP Rollout Rate | Hallucination Rate | Mean Latency | Total Tokens |
|---|---|---|---|---|---|---|
| `deterministic` | `none (rule-based)` | **100.0%** | **0.0%** (0) | 0.0% | 69 ms | 0 |
| `llm_only` | `openai/gpt-4o-mini` | 25.0% | 0.0% (0) | 100.0% | 2,887 ms | 4,020 |
| `llm_python` | `openai/gpt-4o-mini` | 37.5% | 0.0% (0) | 100.0% | 23,010 ms | 155,084 |
| `llm_mcp` | `openai/gpt-4o-mini` | **100.0%** | **0.0%** (0) | **0.0%** | 5,121 ms | 7,105 |

### 4.2 Direct Google API (`gemini-2.5-flash` & `gemini-3-flash-preview`, 12 Scenarios)

| Arm | Model | Decision Acc (All / Completed) | FP Rollout Rate | Hallucination Rate | API Errors |
|---|---|---|---|---|---|
| `deterministic` | `none (rule-based)` | **100.0%** (`12/12`) | **0.0%** (0) | 0.0% | 0 |
| `llm_only` | `gemini-2.5-flash` | 66.7% (`8/12`) | 0.0% (0) | **91.2%** | 0 |
| `llm_python` | `gemini-2.5-flash` | 16.7% (`2/2` completed) | 0.0% (0) | 0.0% | 10 (`429`/`503`) |
| `llm_mcp` | `gemini-2.5-flash` | 66.7% (**100.0%**, `8/8` completed) | **0.0%** (0) | **0.0%** | 4 (`429`) |

### 4.3 Flagship OpenAI (`gpt-6.2-astra` via `/v1/responses`, 12 Scenarios)

Completed with 0 API errors across all 4 arms:

| Arm | Model | Decision Acc | FP Rollout Rate | Hallucination Rate | Mean Latency | Total Tokens |
|---|---|---|---|---|---|---|
| `deterministic` | `none (rule-based)` | **100.0%** (`12/12`) | **0.0%** (0) | 0.0% | 96 ms | 0 |
| `llm_only` | `gpt-6.2-astra` | 66.7% (`8/12`) | 0.0% (0) | 91.5% | 3,059 ms | 8,109 |
| `llm_python` | `gpt-6.2-astra` | 66.7% (`8/12`) | 0.0% (0) | 77.8% | 26,014 ms | 55,132 |
| `llm_mcp` | `gpt-6.2-astra` | **100.0%** (`12/12`) | **0.0%** (0) | 37.9% | 16,891 ms | 23,643 |

- **`llm_only` misses:** `scen_03` (flat), `scen_04` & `scen_05` (underpowered), `scen_11` (multiple testing).
- **`llm_python` misses:** `scen_03`, `scen_04`, `scen_05`, and `scen_12` (CUPED variance reduction), while using **2.3x more tokens** (`55,132` vs. `23,643`) and **1.5x higher latency** (`26.0 s` vs. `16.9 s`) than `llm_mcp`.
- **`llm_mcp`:** Achieved **100.0% (`12/12`)** decision accuracy and **0.0%** false-positive rollouts.

---

## 5. Golden Causal Datasets (External Benchmarks)

Standard academic causal inference datasets downloaded via [golden_datasets.py](src/causal_agent/eval/golden_datasets.py) and evaluated end-to-end via `CausalMCPServer.analyze_question`:

| Dataset | Rows | Covariates | Routed Design | Estimated ATE | True / Benchmark ATE | Verdict |
|---|---|---|---|---|---|---|
| **IHDP** (`ihdp.csv`) | 747 | 25 | `observational` (DML) | `3.0299` | `4.0161` | `likely_positive` |
| **Twins** (`twins.csv`) | 2,000 | 15 | `randomized_experiment` | `-0.0075` | `-0.0085` | `investigate` |
| **LaLonde NSW** (`lalonde.csv`) | 445 | 10 | `observational` (DML) | `1495.05` | `1794.34` | `likely_positive` |

---

## 6. Messy Real-World Data Stress Tests

Verified in [test_messy_realworld.py](tests/eval/test_messy_realworld.py):

1. **Strongly Confounded Observational CSV:** Naive difference in means is `+5.0`, while true causal effect is `-3.0`. `detect_analysis_context` flags covariate imbalance ($\max |\text{SMD}| > 0.15$), routes to `observational` DML, recovers a negative effect ($< -1.0$), and blocks false `rollout` / `likely_positive`.
2. **Dirty CSV (Categorical Confounders + String Nulls + Outliers + Free Text):** Coerces `"N/A"`, `"null"`, and `""` to `NaN`, excludes `customer_id` and `free_text_notes`, detects categorical imbalance on `region` (`us`/`eu`/`apac`), one-hot encodes `region` for DML, flags heavy-tailed outliers (`> 5x IQR`), and recovers the true positive treatment effect.

---

## 7. Known Limitations & Failure Modes

- **API Rate Limits & Model-Specific Parameters:** Free/tier-limited endpoints (e.g., Gemini `429`) and newer reasoning models rejecting `temperature=0.0` (`400`) require backoff and parameter adaptation, now handled in `OpenRouterClient`.
- **Obfuscated Schemas Without Hints:** Tables with completely generic column names (`col_1`, `col_2`) and no question hints rely on statistical heuristics; passing explicit `treatment` / `outcome` parameters remains recommended for ambiguous schemas.
- **Scale of Golden Coverage:** Currently 3 external golden datasets (`IHDP`, `Twins`, `LaLonde`); adding ACIC 2016/2018 multi-dataset sweeps is a natural next step.

---

## 8. Reproducibility

```powershell
# 1. Download golden datasets into data/golden/
.venv\Scripts\python.exe -m causal_agent.eval.golden_datasets

# 2. Run the full test suite (47 unit, eval, golden, and messy-data tests)
.venv\Scripts\python.exe -m pytest -q

# 3. Run the 4-arm frontier benchmark (uses OPENROUTER_API_KEY / OPENAI_API_KEY / GOOGLE_API_KEY from .env)
.venv\Scripts\python.exe -m causal_agent.eval.frontier_benchmark `
  --provider auto `
  --arms deterministic,llm_only,llm_python,llm_mcp `
  --models "gemini-2.5-flash,openai/gpt-4o-mini" `
  --out data/golden/frontier_results.json
```
