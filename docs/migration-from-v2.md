# What changed from disruption-decision-lab-v2, and why

| v2 problem | v3 fix |
|---|---|
| Rule-only parser (57.5% on its own benchmark episodes; "surged"/"delayed" inflections missed) | LLM extraction as primary path (any OpenAI-compatible model, incl. local Ollama); improved offline rule fallback with inflection patterns |
| The article "A" was extracted as store A → false AUTO_APPROVE | No bare-letter fallback; evidence quotes + catalog-id verification; missing location forces human review. Regression test included |
| Single-label disruption distribution conflated uncertainty with simultaneity | Multi-label extraction; each disruption activates independently in scenarios |
| "VRPTW" that was really assignment; path pre-chosen; single source; hop≤2 | Multi-source options over real graph paths; path choice inside CP-SAT; hop≤4 enumeration (documented scope) |
| Three meanings of capacity (solver vs checker vs simulator); edge capacity ignored | One per-trip semantics everywhere; edge capacity enforced in checker and simulator (tests) |
| `travel_sd_hours` unused by simulator; supplier delay only at depot | Lognormal travel draws from edge mean/SD; supplier delay applies at supplier sources |
| Chance constraint loosened to 0.50 to pass; unsafe-auto defined by the gate's own thresholds | Pre-registered policy file; safety quantity derived from ε and demand CV; unsafe computed on held-out reps; paired bootstrap CIs |
| Temperature calibration fitted but never applied (and worsened held-out Brier) | Calibration claims removed; LLM probabilities are verified/abstain-gated instead of pretending to be calibrated. ECE-on-max-prob confusion removed with the policy-based gate |
| PuLP fallback broken on current PuLP, failures swallowed silently | PuLP dropped; CP-SAT → greedy share one cost function; backend reported honestly |
| Feedback recorded predictions as observations (self-confirming posterior) | Realised outcomes require operator-entered observed durations; predictions stored separately, never ingested as observations |
| Replanning arrival estimates ignored sequencing | Replanning uses the simulator's deterministic timeline (`estimate_arrivals`); zero remaining demand → `no_action_needed`, not BLOCK |
| 15 modules, ~54k-line benchmark, Streamlit UI | 15 focused modules (incl. graph/verifier/decision), slim benchmark, CLI-first, Docker entrypoint; LangGraph state graph replaces hand-wired pipeline |
| No agent/tool structure; LLM/Jev mentioned but absent | LangGraph workflow: extract→verify (self-correction loop)→plan→simulate→decision-score→gate→human interrupt→explain, with provider-agnostic LLM and decision-model adapters |
