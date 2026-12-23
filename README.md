<div align="center">

# Disruption Agentic Lab

**LLM-extracted, deterministically verified, simulation-evaluated disruption response — with a human interrupt where it matters**

[فارسی](README_FA.md) · [Workflow design](docs/workflow.md) · [What changed from v2](docs/migration-from-v2.md) · [Limitations](docs/limitations.md)

<br/>
<br/>

<a href="https://github.com/Parham24x/disruption-agentic-lab/actions/workflows/ci.yml"><img src="https://github.com/Parham24x/disruption-agentic-lab/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
<img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" />
<img src="https://img.shields.io/badge/LangGraph-agentic%20workflow-1C3C3C?style=flat-square" alt="LangGraph" />
<img src="https://img.shields.io/badge/OR--Tools-CPSAT-4285F4?style=flat-square&logo=google&logoColor=white" alt="OR-Tools" />
<img src="https://img.shields.io/badge/License-MIT-2EA043?style=flat-square" alt="MIT License" />

</div>

An operator message (Persian, English, or mixed) arrives: a blocked route, a
broken truck, a demand surge — possibly several at once. This system turns it
into a recovery plan through a **LangGraph agentic workflow with bounded
autonomy**: an LLM extracts structured disruptions, deterministic tools verify
them, an optimiser proposes plans, a stochastic simulator evaluates them, a
decision model advises, and a pre-registered policy gate — not the LLM —
decides what may execute. Anything uncertain pauses at a real human interrupt.

```mermaid
flowchart TD
    M([message FA/EN]) --> E[extract: LLM]
    E --> V{verify: quotes + catalog ids}
    V -- hard fail, retry<2 --> E
    V --> P[plan: templates + CP-SAT]
    P --> S[simulate: multi-label scenarios]
    S --> D[decide: advisory risk score]
    D --> G{policy gate}
    G -- human_review --> H[human interrupt]
    G -- pass/block --> X[explain + finish]
    H --> X
```

## What the LLM does — and never does

- **Does:** extract disruptions (multi-label, with verbatim evidence quotes,
  catalog ids, probabilities, suggested actions); optionally explain the
  final decision from structured facts.
- **Never:** invent ids (verifier drops/nulls them and forces a correction
  retry or human review), choose the executing plan, or override the gate.
  The decision model is likewise asymmetric: it can escalate, never approve.

Providers are configuration-only: any OpenAI-compatible endpoint (cloud API
or a local Ollama/vLLM server), a plain-HTTP adapter, or — with no model
configured — a transparent offline rule fallback. The decision score can be
the built-in local scorer or any HTTP decision service (`POST /decisions`).

## Quickstart

```bash
pip install -e ".[solver,llm,dev]"

# Fully offline demo (rule fallback + local scorer):
disruption-lab demo --message-file examples/message_en.txt \
  --policy examples/policy.json --provider rules --reps 300 --seed 42

# Interactive: pauses at the human-review interrupt when the gate escalates
disruption-lab demo --message "A truck broke down for 2 hours" \
  --policy examples/policy.json --provider rules --interactive

# With an LLM (local Ollama example; cloud works the same way):
export DISRUPTION_LAB_LLM_MODEL=llama3.1
export DISRUPTION_LAB_LLM_BASE_URL=http://localhost:11434/v1
disruption-lab demo --message-file examples/message_multi_en.txt --provider auto

disruption-lab doctor          # which providers/modes are configured?
disruption-lab benchmark --scenarios 40 --reps 200 --seed 123
python -m pytest -q
```

Docker: `docker build -t disruption-agentic-lab .` then
`docker run disruption-agentic-lab` (runs the EN demo).

## Demo result (offline rules provider, seed 42, 300 reps)

Message: *"The route to store B is blocked for about six hours due to heavy
traffic and the disruption is severe."* → verified extraction
`route_blockage @ B, 6h, p=0.90`, 9 plans evaluated, Pareto:
`reroute_V2_B, wait_V2_B, solver_ortools`; gate **auto-approved**
`solver_ortools`. The Persian demo message gives the same extraction and
decision. A truck-breakdown message with no identifiable location is
escalated to the human interrupt (regression-tested) — the v2
article-"A"-as-store-A false approval is fixed. The default demo output is
the readable summary card above; add `--format json` for the full
machine-readable payload (identical numbers, no recomputation).

```json
{
  "signal": {"disruptions": [{"kind": "route_blockage", "node_id": "B",
    "duration_hours": 6.0, "probability": 0.895, "evidence": "blocked"}],
    "provider": "rules_fallback"},
  "verification": {"ok": true, "extraction_confidence": 0.895},
  "plans_evaluated": 9,
  "pareto_plan_ids": ["reroute_V2_B", "wait_V2_B", "solver_ortools"],
  "gate": {"outcome": "auto_approve", "selected_plan_id": "solver_ortools"},
  "status": "auto_approved",
  "trace_steps": ["extract", "verify", "plan", "simulate", "decide", "gate", "explain", "finish"]
}
```

## Benchmark (synthetic, pre-registered policy)

Policy thresholds are committed in `examples/policy.json` **before** results
are generated (`max_shortfall_prob = 0.10`); the planner derives safety
quantities from that ε, so the chance constraint is satisfied by
construction rather than loosened afterwards. Cost comparisons use paired
bootstrap CIs; parser metrics report all splits. See
`docs/benchmark-protocol.md` and `results/benchmark.md` (regenerated by
`disruption-lab benchmark`).

Committed run: 40 episodes × 200 reps, seed 123, offline rules provider
(`results/benchmark.json`). Episode parser accuracy 0.875 on benchmark
templates; on the standalone parser datasets the rule fallback scores
0.683 overall (train 0.694 / validation 0.667 / test 0.667 / OOD 0.750) —
all splits reported, and an LLM provider is expected to do better.

| arm | mean cost | diff vs full [95% CI] | service | CVaR95 (h) | unsafe auto | escalation |
|---|---:|---|---:|---:|---:|---:|
| `static_heuristic` | 749.4 | +296.7 [178.6, 381.7] | 0.982 | 2.29 | 0.025 | 0.000 |
| `deterministic_opt_only` | 455.5 | +2.8 [0.1, 4.9] | 0.982 | 0.36 | 0.000 | 0.000 |
| `sim_no_gate` | 452.6 | 0.0 [0.0, 0.0] | 0.982 | 0.08 | 0.000 | 0.000 |
| **`full_system_gate`** | **452.6** | — | **0.982** | **0.08** | **0.000** | **0.325** |
| `oracle_upper_bound` | 453.8 | +1.1 [0.3, 1.9] | 0.982 | 0.05 | 0.000 | 0.000 |

Reading this honestly: on these easy synthetic episodes the gate mostly
escalates (32.5%) without changing the selected plan, so its cost equals
`sim_no_gate`; what it buys is that no plan is auto-executed while
extraction is uncertain or policy limits are approached. The oracle is a
score-selected reference plan, so tiny negative "regret" (−1.1) can occur.

## Repository map

```text
src/disruption_lab/
  models.py       domain types (multi-label Signal, network, plans, policy inputs)
  llm.py          extraction providers: LangChain / HTTP / fake / offline rules
  verification.py deterministic evidence + catalog-id verifier (the guardrail)
  agent.py        LangGraph workflow: extract→verify→plan→simulate→decide→gate→human→explain
  graph.py        path enumeration + the one shared blockage definition
  planner.py      templates + CP-SAT assignment with path choice (per-trip capacity)
  scenarios.py    multi-label correlated scenario sampler (edge lognormal from mean/SD)
  simulation.py   SimPy evaluator + shared deterministic timeline/cost + summarize_reps
  pareto.py       Pareto marking + policy-derived selection weights
  decision.py     advisory decision-model providers (local scorer / HTTP service)
  gate.py         pre-registered Policy + deterministic gate
  feedback.py     realised-outcome feedback (predictions never ingested as observations)
  replanning.py   event-driven replanning on the deterministic timeline
  benchmark.py    slim benchmark: paired CIs, all-split parser metrics, one sim pass per plan
  cli.py          demo / parse / benchmark / sensitivity / doctor
examples/         network (depot+supplier+hub+4 stores), EN/FA/multi messages, policy.json
docs/             workflow design, benchmark protocol, limitations, v2→v3 migration
tests/            offline tests incl. LangGraph retry + human interrupt/resume
data/             synthetic parser evaluation CSVs (all splits reported)
```

## Honest scope

Synthetic data and illustrative parameters throughout; no field validation.
The novelty claimed is the guarded agentic workflow itself — LLM extraction
with evidence verification and bounded self-correction, deterministic
optimisation/simulation, asymmetric decision-model escalation, and a real
human interrupt — not a new optimisation algorithm. See `docs/limitations.md`.
