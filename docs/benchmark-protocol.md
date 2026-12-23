# Benchmark protocol (pre-registered)

- **Policy first.** All risk thresholds live in `examples/policy.json`,
  committed before results. The benchmark prints the policy verbatim in
  `results/benchmark.json`. The planner derives safety quantities from
  `max_shortfall_prob`, so the chance constraint is met by construction
  rather than by loosening it afterwards.
- **Data.** Synthetic episodes (5 disruption kinds × FA/EN templates) on
  `examples/network.json`. Parser metrics are reported for **all** splits
  (train/validation/test/OOD) — never only the most favourable split.
- **Separation.** Decision scenarios and evaluation scenarios use distinct
  seeds; the oracle selects on its own draws and is re-evaluated on the
  held-out evaluation draws.
- **Arms.** Static parser-independent heuristic; deterministic optimiser
  (true parameters, shared deterministic cost incl. disruption effects);
  simulation without gate; full system with gate; oracle upper bound.
- **Statistics.** Arm costs are compared with *paired* bootstrap CIs of
  per-episode cost differences vs the full system. Unsafe-auto is computed
  on held-out evaluation replications (tail-risk or mean-service breach).
- **Human-review assumption.** On escalation, cost accounting uses the
  gate-selected plan; no real human improvement/delay is modelled.
- **Providers.** Default provider is the offline rule fallback; live LLM or
  decision-service runs must be reported separately with model names/dates.
