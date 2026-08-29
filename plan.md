# Causal Decision Agent — System Design & Engineering Plan

**Audience:** coding agent implementing this project. Follow phases in order. Do not skip a phase's exit criteria.

---

## 0. Product Thesis (locked — do not renegotiate mid-build)

> An AI decision-analysis agent that takes a business question, connects it to an organization's metrics/experiment data, investigates the question using real statistical tools, and produces an evidence-backed **decision** (not just an estimated effect), with a reproducible trace of how it got there.

Example target interaction:

- Input: `"Should we roll out experiment 142?"`
- Output: `rollout | hold | investigate`, backed by primary-metric effect + CI, guardrail results, diagnostics, and a trace.

Not the thesis: "estimate the ATE of X on Y." That's a component, not the product.

---

## 1. Non-Goals for v1 (explicitly out of scope — do not build)

- No custom causal/econometric estimators. Use **StatsPAI** (primary) and **DoWhy/EconML** (fallback/cross-check) as the statistical backend. Reimplementing DiD/DML/uplift math is wasted effort — this layer is already commodity.
- No custom IDE/editor shell. Ship an MCP server that plugs into existing agentic tools (Claude Code, Cursor, Claude Desktop).
- No multi-hypothesis "research agent" with hypothesis scoring/evidence-ledger reasoning in v1. Start with a **deterministic** analysis planner. Only replace it with an LLM planner after the deterministic version is proven correct on the eval set (see Phase 4).
- No warehouse connector (Snowflake/BigQuery) in v1. Use DuckDB against a canonical local schema.
- No experiment-platform integration (Optimizely/LaunchDarkly/Statsig) in v1.
- No cross-experiment knowledge bank/memory in v1. Real, but a v2+ feature — do not build until v1's core decision quality is proven.
- No builder-hosted multi-tenant service. Self-hosted only (see §8).

---

## 2. Why This Scope (competitive context, for the agent's own calibration)

Confirmed via research during planning — do not re-litigate these, treat as settled inputs:

- **StatsPAI**: open-source, agent-native causal/econometrics library, MCP-ready, 900+ functions, validated against R/Stata. The estimation layer is solved. Use it, don't compete with it.
- **CausalAgent** (DMIRLAB-Group, arXiv 2026): academic multi-agent system proving the "profile data → structure learning → estimate → report" pipeline shape works. Research-context (healthcare/econ/social science), no warehouse/experiment-platform connectors, no business-metric framing. Validates pipeline shape, not a competing product.
- **CAIS / CATE-B / DoWhy RCA module**: single-treatment or single-query estimation tools, no decision layer, no guardrail logic, no persistent org memory.
- **Statsig**: already ships MCP + AI experiment summaries, but locked to Statsig's own platform and does NL search/summarization, not real causal estimation (DML/uplift/causal forests) or cross-warehouse connectivity.

**The remaining gap, and this project's actual bet:** nobody has assembled real data connectors + a real estimation backend + business-metric/decision framing + guardrail-aware recommendations + an evaluation-driven reliability story into one product. The moat is not the tech stack (MCP, agents, estimators are all commodity now) — it's the assembled workflow plus a demonstrated reliability track record (§7).

---

## 3. System Architecture

```
                         USER
                           │
                           ▼
                ┌────────────────────┐
                │  QUESTION AGENT    │  understand intent, identify decision + metrics
                └─────────┬──────────┘
                          ▼
                ┌────────────────────┐
                │ CONTEXT BUILDER    │  schema, metric definitions, experiment metadata
                └─────────┬──────────┘
                          ▼
                ┌────────────────────┐
                │ ANALYSIS PLANNER   │  choose design/estimator/diagnostics
                │ (deterministic v1, │
                │  LLM in Phase 4+)  │
                └─────────┬──────────┘
                          ▼
            ┌──────────────────────────────┐
            │      STATISTICAL RUNTIME     │  diagnostics, estimation, refutation
            │   (StatsPAI / DoWhy backend) │
            └──────────────┬───────────────┘
                           ▼
                 ┌──────────────────┐
                 │ EVIDENCE STATE   │  findings, warnings, unresolved, estimates, provenance
                 └────────┬─────────┘
                          ▼
                 ┌──────────────────┐
                 │ DECISION ENGINE  │  rollout / hold / investigate
                 └────────┬─────────┘
                          ▼
                 ┌──────────────────┐
                 │ EXPLANATION      │
                 │ + AUDIT TRACE    │
                 └──────────────────┘
```

MCP sits between the LLM and the statistical runtime as a tool-calling interface. **MCP is transport/protocol, not the product.**

---

## 4. Canonical Data Model (v1 — DuckDB)

```sql
experiments (
  experiment_id, name, start_date, end_date, treatment, control
)

assignments (
  user_id, experiment_id, variant, assigned_at
)

metrics (
  user_id, metric_name, metric_value, timestamp
)

metric_definitions (
  metric_name, definition, window, aggregation
)

guardrails (
  experiment_id, metric_name, direction, threshold
)
```

`DataSource` is an interface (`query()`, `schema()`, `sample()`) with a `DuckDBSource` implementation in v1. Do not implement `SnowflakeSource` until Phase 7.

---

## 5. Statistical Runtime (module layout)

```
stat_runtime/
    data/
        schema.py
        profiling.py          # data-type detection: cross-sectional / time-series / panel
    experiment/
        srm.py                 # sample ratio mismatch check
        balance.py
        ab_test.py
        cuped.py
    causal/
        did.py                 # thin wrapper over StatsPAI/DoWhy
        dml.py                 # thin wrapper over StatsPAI/EconML
        refutation.py          # placebo, sensitivity, bootstrap
    metrics/
        definitions.py
    provenance/
        artifact.py
```

**Hard rule:** every function in this module returns structured measurements, never verdicts.

Bad:
```json
{"result": "Experiment is valid"}
```

Correct:
```json
{
  "tool": "check_srm",
  "result": {"expected_ratio": [0.5, 0.5], "observed_ratio": [0.503, 0.497], "p_value": 0.71},
  "status": "informational"
}
```
```json
{
  "tool": "estimate_ate",
  "result": {"effect": 0.031, "ci_low": 0.012, "ci_high": 0.050, "p_value": 0.002}
}
```

The runtime produces numbers. The LLM interprets them. **The LLM never computes statistics itself, at any stage** — not in EDA, not in cleaning, not in estimation, not in explanation. This is the single most important invariant in the whole system.

**Data-profiling flag, not gate:** the profiling step should flag candidate confounders/mediators/colliders with supporting statistics, not silently decide the causal role of a variable. Feature-selection decisions are structural claims about the data — the same category of risk as inventing a causal graph. Route them through the same evidence-not-verdict discipline as everything else; do not let the planner (deterministic or LLM) accept a variable's causal role without a stated, checkable basis.

---

## 6. Evidence State (schema, not a scoring system)

Do **not** build a hypothesis-probability or multi-candidate scoring framework in v1. Use a plain object:

```python
class EvidenceState:
    question: str
    design: str                 # "randomized_experiment" | "panel" | "observational"
    findings: list
    warnings: list
    unresolved: list
    estimates: list
    rejected_methods: list
    provenance: list
```

Example rendering:
```
FINDINGS
✓ randomized assignment
✓ SRM absent
✓ treatment balance acceptable
✓ conversion +3.1pp

WARNINGS
⚠ retention declined 1.1pp
⚠ subgroup analysis exploratory

UNRESOLVED
? long-term retention effect
```

---

## 7. Decision Engine

Input: an `EvidenceState`. Output: one of `rollout | hold | investigate`, plus reasoning.

Guardrails take precedence over the primary metric. Example: conversion +3.1pp but retention -1.1pp on a guardrail → `HOLD`, not `ROLLOUT`, even though the primary metric is positive and significant. This guardrail-aware behavior — not the estimation math — is a core differentiator from a generic "LLM + SQL + stats library" baseline.

**The single business-relevant metric to optimize for in evaluation is false-positive rollout recommendations** — recommending `rollout` when the honest answer was `hold` or `investigate`. Optimize for minimizing this, not for maximizing questions answered.

---

## 8. Deployment Modes

- **Local/stdio (default for first trial):** package run as a subprocess via `npx`/`pip`, spawned directly by the client (Claude Code, Cursor, Claude Desktop). Runs against DuckDB + bundled synthetic data, or the user's own local files. Zero deployment steps. This is the onboarding path — optimize time-to-first-useful-answer here.
- **Self-hosted remote (production):** identical codebase, run as a container in the customer's own VPC over Streamable HTTP, wired to their real warehouse/experiment-platform credentials. Never builder-hosted — this tool touches revenue and experiment data a company will not route through a third party.

Same MCP tool definitions and protocol logic in both modes — only the transport and data source differ.

MCP tool surface exposed (business-level, not raw stats functions):

```
analyze_experiment(experiment_id)
check_experiment_health(experiment_id)      # SRM, balance, missingness, multiple testing
estimate_treatment_effect(experiment_id, metric)
evaluate_guardrails(experiment_id)
assess_rollout(experiment_id)               # calls the decision engine, returns rollout/hold/investigate
```

Do not expose `run_t_test`, `run_regression`, etc. directly — bundle them behind the business-level tools above so the agent reasons in decision terms, not statistics-101 terms, and so diagnostic calls can be batched server-side into one evidence package instead of one LLM turn per test.

---

## 9. Evaluation Harness — this is the actual moat, build it early

Generate synthetic experiments with known ground truth. Minimum set for v1:

```
3 clean experiments           → expected: rollout or hold, per injected effect
2 underpowered                → expected: investigate
2 invalid (bad randomization) → expected: investigate
1 SRM                         → expected: do NOT recommend rollout
1 guardrail regression        → expected: hold
1 Simpson's paradox           → expected: investigate / flagged warning
1 multiple-testing scenario   → expected: FDR-aware, no false "win"
```

Scale to 30-50 scenarios before calling v1 done. For each scenario, define expected decision + expected diagnostics + expected warnings up front, before building the agent that will be scored against them.

Metrics to track:
- decision accuracy (vs. ground truth)
- false-positive rollout rate (weight this heaviest)
- diagnostic recall
- numerical accuracy (estimates vs. known injected effect)
- hallucination rate (claims not backed by a tool result)
- latency

---

## 10. Build Phases (execute in order; do not start phase N+1 until phase N's exit criteria hold)

**Phase 0 — Problem lock**
- Write down the decision definition exactly as in §0 and §7.
- Exit: one-paragraph spec agreed, canonical schema (§4) finalized.

**Phase 1 — Canonical schema + synthetic data**
- Build the DuckDB schema from §4.
- Generate the 10 minimum synthetic experiments from §9.
- Exit: schema loads, synthetic data queryable, ground-truth labels attached to each scenario.

**Phase 2 — Deterministic statistical runtime**
- Implement `stat_runtime/` (§5) as thin wrappers over StatsPAI/DoWhy — no custom estimators.
- Every function returns structured evidence per the schema in §5.
- Exit: each synthetic scenario produces correct diagnostic output when run directly (no LLM involved yet).

**Phase 3 — Deterministic analysis planner + decision engine**
- Implement the planner as plain conditional logic:
  ```python
  if randomized: use_experiment_analysis()
  elif panel and intervention_time: use_did()
  else: use_observational_analysis()
  ```
- Implement the decision engine (§7) with guardrail precedence.
- Exit: full pipeline (schema → runtime → decision) runs end-to-end on all synthetic scenarios with **no LLM in the loop**, scored against the evaluation harness (§9).

**Phase 4 — Evaluation harness formalized**
- Score Phase 3's deterministic system against all scenarios. Record baseline accuracy/false-positive-rollout rate.
- Exit: baseline numbers documented. This baseline is what every later phase must beat or match — if a later phase (especially the LLM planner) doesn't improve on it, that's a real signal, not a bug to fix.

**Phase 5 — LLM planner (replaces the deterministic planner, not the runtime)**
- LLM receives context (schema, metric definitions, experiment metadata) and produces the same structured analysis-plan JSON the deterministic planner produced, e.g.:
  ```json
  {
    "question": "Should pricing model X be rolled out?",
    "decision": "rollout",
    "treatment": "pricing_model_x",
    "primary_metric": "conversion_7d",
    "guardrails": ["refund_rate", "retention_30d"],
    "design": "randomized_experiment",
    "estimand": "ATE",
    "diagnostics": ["srm", "balance", "missingness", "multiple_testing"]
  }
  ```
- The runtime executes the plan exactly as before. The LLM returns **after** the batched evidence package, not after each individual diagnostic call.
- Exit: re-run the evaluation harness. Compare LLM-planner accuracy/false-positive-rollout rate against the Phase 4 deterministic baseline. **If it doesn't beat the baseline, stop and investigate why before proceeding — do not add more agent complexity to compensate.**

**Phase 6 — MCP interface**
- Wrap the business-level tools from §8 as an MCP server, stdio transport first.
- Exit: an external MCP client (Claude Code/Cursor) can call `assess_rollout(experiment_id)` and get a correct, evidence-backed decision.

**Phase 7 — Real warehouse + self-hosted remote mode**
- Implement `SnowflakeSource`/`BigQuerySource` behind the same `DataSource` interface.
- Package the remote/self-hosted deployment mode (§8).
- Exit: same MCP tools work identically against a real warehouse in a self-hosted deployment.

**Phase 8+ (explicitly deferred, do not start early):** experiment-platform integration, cross-experiment knowledge bank with staleness scoring, multi-hypothesis evidence-ledger reasoning.

---

## 11. Engineering Principles (apply at every phase)

1. LLM never computes statistics — it calls tools and interprets structured results, always.
2. Tools return evidence (numbers, measurements), never verdicts ("valid"/"invalid").
3. Batch diagnostic calls into one evidence package per planner turn — do not make the agent call one tool per turn for a dozen checks.
4. Feature/confounder selection is a structural claim, same risk class as causal graph construction — require a stated, checkable basis, never silent LLM judgment.
5. Guardrails take precedence over the primary metric in the decision engine.
6. Optimize the evaluation harness for minimizing false-positive rollout recommendations, not for maximizing coverage.
7. Every new capability must beat the previous phase's evaluation-harness baseline before being kept. If it doesn't, that's a stop signal, not a reason to add more complexity on top.

---

## 12. Decision Gate After v1

Do not proceed to Phase 7+ automatically. Ask explicitly:

> Does this system produce meaningfully better, more reliable decisions than a baseline of "LLM + SQL + a stats library" on the same 30-50 scenarios?

Run the comparison. If yes — proceed to warehouse/experiment-platform integration. If no — stop and diagnose before adding scope.