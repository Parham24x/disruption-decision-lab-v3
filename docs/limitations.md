# Limitations (v3, honest list)

- **Synthetic data only.** Networks, costs, deadlines and benchmark episodes
  are illustrative. Nothing is validated on a real carrier or warehouse.
  The benchmark uses the offline rule fallback by default; live-LLM accuracy
  must be measured separately per model (the benchmark harness accepts any
  provider, but CI/offline results say nothing about a specific LLM).
- **Rule fallback parser limits.** The offline fallback attaches one node
  context to all detected kinds and misses novel phrasing. Use an LLM
  provider for per-disruption extraction; the verifier still protects
  against hallucinated evidence/ids either way.
- **Planner scope.** Assignment optimisation with deadline-ordered trip
  sequencing (not full tour routing), hop-limited path enumeration
  (≤4 hops), small networks. A production VRPTW would use a routing solver
  (e.g. OR-Tools Routing) with multi-trip modelling.
- **Simulation simplifications.** Dock contention only while loading;
  deadhead via shortest path; backup vehicle abstracted to the largest
  fleet vehicle; disruption effects are documented rules, not physical
  traffic models. Correlated scenario coefficients (shared factor, surge
  boosts) are stated assumptions, not fitted to data.
- **Decision-model score is advisory and uncalibrated by default.** The
  local scorer is a transparent heuristic; a remote decision service must
  be calibrated/validated by its operator. It can only escalate.
- **Policy defaults are preferences, not measurements.** Thresholds in
  `examples/policy.json` are pre-registered for reproducibility; a real
  deployment must set them from SLA contracts and incident history.
- **Novelty position.** The contribution is the *guarded agentic workflow*
  (LLM extraction with evidence verification + self-correction, deterministic
  optimisation/simulation, asymmetric decision-model escalation, real
  human interrupt) — not a new optimisation algorithm. No world-first or
  deployment claim is made without field data.
