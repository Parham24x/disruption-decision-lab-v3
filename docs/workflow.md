# Agentic Workflow Design (v3)

## Design principle: bounded autonomy

An LLM is good at reading messy bilingual operator messages and bad at
arithmetic, constraint satisfaction and knowing when it is wrong. This
system therefore gives the LLM exactly three jobs — **extract, suggest,
explain** — and gives every authority-bearing decision to deterministic
tools. The LangGraph graph enforces that authority order structurally:
there is no path from an LLM-produced value to execution that does not pass
through verification, simulation and the policy gate.

```mermaid
flowchart TD
    START([operator message FA/EN]) --> EXTRACT
    subgraph AGENT["LangGraph agent (bounded autonomy)"]
        EXTRACT["extract<br/>LLM structured extraction<br/>(evidence quote + ids + probability<br/>+ suggested action)"]
        VERIFY{"verify<br/>deterministic checks:<br/>quote verbatim? ids in catalog?"}
        EXTRACT --> VERIFY
        VERIFY -- hard fail & attempts&lt;2 --> EXTRACT
        VERIFY -- ok / review-only --> PLAN
        PLAN["plan<br/>templates per affected store<br/>+ CP-SAT assignment (path choice)"]
        SIM["simulate<br/>correlated scenarios (multi-label)<br/>SimPy evaluation + Pareto"]
        DECIDE["decide<br/>decision-model advisory score<br/>(local scorer or HTTP service)"]
        GATE{"gate<br/>pre-registered policy<br/>hard constraints + mandatory review"}
        PLAN --> SIM --> DECIDE --> GATE
        HUMAN["HUMAN interrupt<br/>approve / reject / override"]
        GATE -- human_review & interactive --> HUMAN
        GATE -- selected plan --> EXPLAIN
        HUMAN --> EXPLAIN
        EXPLAIN["explain<br/>facts-only explanation<br/>(LLM optional, template fallback)"]
        EXPLAIN --> FIN["finish: execute / escalate / block"]
        GATE -- block --> FIN
    end
    FIN --> FB(["realised-outcome feedback<br/>operator-entered observations only"])
    FB -.-> EXTRACT
```

## Node/tool contract

| Node | Implemented by | May the LLM influence it? | Failure behaviour |
|---|---|---|---|
| `extract` | LLM provider (`ChatOpenAI` against any OpenAI-compatible endpoint incl. local Ollama, plain HTTP adapter, or offline rule fallback) | **Yes — this is the LLM's job.** Multi-label output: several disruptions, each with verbatim evidence, catalog ids, presence probability, suggested action | Unparseable output → abstain signal → human review |
| `verify` | Deterministic code | No | Hallucinated evidence → dropped + self-correction retry (max 2 attempts, errors fed back to the LLM prompt). Invented ids → nulled, retry, then mandatory review. Bare single letters are never node ids |
| `plan` | Deterministic candidate templates + OR-Tools CP-SAT (greedy fallback, same cost function) | Only via the validated `suggested_action` field, which merely reorders candidates | Infeasible candidates dropped with printed reasons; never silently |
| `simulate` | Deterministic Monte Carlo + SimPy | No | Same scenario draws (CRN) for every plan |
| `decide` | Decision-model provider: local transparent scorer, or any HTTP decision service (`POST /decisions`, Jev-style contract) | Advisory only | Provider failure → local scorer, noted in trace. Score can only *escalate* to human review, never approve/reject against policy |
| `gate` | Deterministic pre-registered policy (`examples/policy.json`) | No | BLOCK when nothing is feasible/severely unsafe; HUMAN_REVIEW for unknown types, missing locations, low extraction confidence, or decision-model unsafe probability ≥ policy threshold |
| `human` | LangGraph `interrupt()` + `Command(resume=...)` | No (this is the human) | Graph state is checkpointed; CLI prompts and resumes the same thread |
| `explain` | Template by default; LLM optional over structured facts only | Wording only | If the LLM text does not mention the actual selected plan, template text is used |

## Why the chance constraint is now satisfiable (root-cause fix)

v2 loosened `P(service<0.95)` to `0.50` after seeing results because plans
were sized for nominal demand while scenarios drew demand above nominal.
v3 fixes the cause: the planner sizes each delivery at a lognormal
quantile of scenario demand,

```
planned_qty = demand * exp(mu + z_{1-ε} * σ),   σ² = ln(1 + CV²)
```

with `ε` taken from the committed policy (`max_shortfall_prob = 0.10`) and
`CV = network.demand_cv`. The policy file is committed **before** benchmark
results and is recorded verbatim in every benchmark output, so thresholds
cannot be quietly retuned to make a run look good.

## Capacity and cost semantics (one model everywhere)

- Per-trip limits: quantity ≤ vehicle capacity **and** ≤ edge capacity on
  every leg. A vehicle may run several trips sequentially; planner, checker,
  solver and simulator all use this meaning.
- Path choice is a solver decision (`x[vehicle, store, path]`), with
  multi-source options (every depot/supplier with inventory) over real
  graph paths — not a pre-chosen cheapest path.
- One estimated-cost function is shared by CP-SAT and the greedy fallback;
  the deterministic baseline and replanning use the simulator's own
  zero-variance timeline (`estimate_arrivals`), so there is no second
  divergent cost model. (PuLP was dropped: its fallback silently failed on
  current versions in v2.)
- Edge `travel_sd_hours` now drives lognormal travel-time draws in
  scenarios; `SUPPLIER_DELAY` applies at supplier sources, not only depots;
  a route blockage without an explicit edge closes the primary depot route,
  leaving hub/supplier reroutes open — one definition shared by planner
  and simulator.

## Providers and deployment modes

| Mode | Extraction | Decision score | Network needed? |
|---|---|---|---|
| Offline (default) | Rule fallback parser | Local transparent scorer | No |
| Local LLM | Ollama/vLLM via OpenAI-compatible base URL | Local scorer | No (loopback) |
| Cloud LLM | Any OpenAI-compatible API (`DISRUPTION_LAB_LLM_*`) | Local scorer | Yes, for the LLM call only |
| Decision service | as above | HTTP `POST /decisions` (Jev-style) | Yes, for the score only |

`disruption-lab doctor` reports which mode is configured. Switching
providers is configuration-only; no code path depends on a vendor SDK.

## State, checkpointing, trace

Providers and the policy live in graph-node closures, not in graph state,
because LangGraph checkpoints must be serialisable. Every run records a
step trace (`extract → verify → plan → simulate → decide → gate → …`) in
the result and optional JSONL audit log, so an auditor can replay *why* a
plan was selected or escalated.

## Feedback honesty

Only operator-entered **realised outcomes** (`observed_duration_hours`,
required by validation) update duration posteriors. Predictions are stored
in a separate field for parser scoring and can never enter the posterior —
the v2 self-confirming loop is closed by construction.
