# Benchmark report (synthetic, pre-registered policy)

- Episodes: 40, reps: 200, seed: 123, provider: rules_fallback
- Episode parser accuracy (all templates): 0.875
- Policy: see protocol in benchmark.json (committed examples/policy.json).

| arm | mean cost | diff vs full [95% CI] | service | CVaR95 | regret | unsafe auto | escalation |
|---|---:|---|---:|---:|---:|---:|---:|
| static_heuristic | 749.4 | 296.7 [178.6, 381.7] | 0.982 | 2.29 | 295.6 | 0.025 | 0.000 |
| deterministic_opt_only | 455.5 | 2.8 [0.1, 4.9] | 0.982 | 0.36 | 1.7 | 0.000 | 0.000 |
| sim_no_gate | 452.6 | 0.0 [0.0, 0.0] | 0.982 | 0.08 | -1.1 | 0.000 | 0.000 |
| full_system_gate | 452.6 | 0.0 [0.0, 0.0] | 0.982 | 0.08 | -1.1 | 0.000 | 0.325 |
| oracle_upper_bound | 453.8 | 1.1 [0.3, 1.9] | 0.982 | 0.05 | 0.0 | 0.000 | 0.000 |

## Parser metrics (all splits reported)

- overall_all_splits: n=120, accuracy=0.683
- train: n=72, accuracy=0.694
- validation: n=24, accuracy=0.667
- test: n=24, accuracy=0.667
- all_fa: n=60, accuracy=0.667
- all_en: n=60, accuracy=0.700
- ood_overall: n=40, accuracy=0.750
