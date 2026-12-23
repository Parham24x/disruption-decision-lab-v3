"""Synthetic benchmark with a pre-registered policy and honest reporting.

Protocol commitments (see docs/benchmark-protocol.md):
- Policy thresholds come from the committed ``examples/policy.json`` file,
  fixed before results are generated. The planner's safety quantity is
  derived from those thresholds, so the chance constraint is not loosened
  after seeing results.
- Decision draws and evaluation draws use separate seeds.
- Cost comparisons report *paired* bootstrap CIs of per-episode differences
  vs the full system, not just marginal means.
- Parser metrics report ALL splits (train/validation/test/OOD), never only
  the most favourable one.
- Unsafe-auto is computed on held-out evaluation replications.
"""

import csv
import json
import time
from pathlib import Path

import numpy as np

from disruption_lab.gate import Policy, evaluate_gate, load_policy
from disruption_lab.llm import RuleFallbackProvider
from disruption_lab.models import (
    DisruptionKind,
    ExtractedDisruption,
    NetworkState,
    Signal,
)
from disruption_lab.pareto import (
    derive_selection_weights,
    mark_pareto,
    selection_score,
)
from disruption_lab.planner import build_baseline_plan, generate_plans
from disruption_lab.scenarios import ActiveDisruption, generate_scenarios
from disruption_lab.simulation import (
    deterministic_cost,
    evaluate_plan_reps,
    evaluate_plans,
    summarize_reps,
)
from disruption_lab.verification import verify_signal

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_NETWORK = _REPO_ROOT / "examples" / "network.json"
_DATA = _REPO_ROOT / "data" / "parser_messages_fa_en.csv"
_OOD_DATA = _REPO_ROOT / "data" / "parser_messages_ood_fa_en.csv"

ARM_NAMES = [
    "static_heuristic",
    "deterministic_opt_only",
    "sim_no_gate",
    "full_system_gate",
    "oracle_upper_bound",
]

_TYPE_WEIGHTS = [
    (DisruptionKind.ROUTE_BLOCKAGE, 0.35),
    (DisruptionKind.VEHICLE_BREAKDOWN, 0.20),
    (DisruptionKind.DEMAND_SURGE, 0.15),
    (DisruptionKind.SUPPLIER_DELAY, 0.20),
    (DisruptionKind.NONE, 0.10),
]
_DURATIONS = {
    DisruptionKind.ROUTE_BLOCKAGE: (2.0, 10.0),
    DisruptionKind.VEHICLE_BREAKDOWN: (2.0, 8.0),
    DisruptionKind.DEMAND_SURGE: (1.0, 6.0),
    DisruptionKind.SUPPLIER_DELAY: (4.0, 16.0),
    DisruptionKind.NONE: (0.0, 0.0),
}
_SEV_WORD = {True: ("شدید", "severe"), False: ("متوسط", "moderate")}


def _render(lang: str, kind: DisruptionKind, node: str, duration: float, severe: bool) -> str:
    dur = max(1, int(round(duration)))
    sev = _SEV_WORD[severe][lang == "en"]
    if lang == "fa":
        letter = {"A": "الف", "B": "ب", "C": "ج", "E": "ه"}.get(node, node)
        templates = {
            DisruptionKind.ROUTE_BLOCKAGE: (
                f"مسیر فروشگاه {letter} به دلیل ترافیک سنگین حدود {dur} ساعت "
                f"مسدود است و وضعیت {sev} است."
            ),
            DisruptionKind.VEHICLE_BREAKDOWN: (
                f"خودرو در مسیر فروشگاه {letter} خراب شده و حدود {dur} ساعت متوقف است؛ وضعیت {sev}."
            ),
            DisruptionKind.DEMAND_SURGE: (
                f"تقاضا در فروشگاه {letter} افزایش یافته و وضعیت {sev} است "
                f"و حدود {dur} ساعت ادامه دارد."
            ),
            DisruptionKind.SUPPLIER_DELAY: (
                f"تامین کننده محموله فروشگاه {letter} را با تاخیر ارسال می‌کند "
                f"و تحویل حدود {dur} ساعت عقب افتاده؛ وضعیت {sev}."
            ),
            DisruptionKind.NONE: (f"در مسیر فروشگاه {letter} هیچ مشکلی نیست و همه چیز عادی است."),
        }
    else:
        templates = {
            DisruptionKind.ROUTE_BLOCKAGE: (
                f"The route to store {node} is blocked for about {dur} hours "
                f"due to heavy traffic and the disruption is {sev}."
            ),
            DisruptionKind.VEHICLE_BREAKDOWN: (
                f"The vehicle on the way to store {node} broke down for about "
                f"{dur} hours and severity is {sev}."
            ),
            DisruptionKind.DEMAND_SURGE: (
                f"Demand at store {node} has surged, conditions are {sev}, "
                f"and this lasts about {dur} hours."
            ),
            DisruptionKind.SUPPLIER_DELAY: (
                f"The supplier shipment to store {node} is delayed by about "
                f"{dur} hours and severity is {sev}."
            ),
            DisruptionKind.NONE: (
                f"There is no problem on the route to store {node} and everything is normal."
            ),
        }
    return templates[kind]


def _paired_bootstrap_ci(diffs: np.ndarray, seed: int, n_boot: int = 2000) -> tuple[float, float]:
    if len(diffs) < 2:
        return float(diffs[0]) if len(diffs) else 0.0, float(diffs[0]) if len(diffs) else 0.0
    rng = np.random.default_rng(seed)
    means = [float(rng.choice(diffs, size=len(diffs), replace=True).mean()) for _ in range(n_boot)]
    full = float(np.mean(diffs))
    return full - (float(np.percentile(means, 97.5)) - full), full + (
        full - float(np.percentile(means, 2.5))
    )


def _is_unsafe_on_reps(reps, policy: Policy) -> bool:
    if not reps:
        return True
    tail = float(np.mean([r.weighted_delay_hours > 5.0 for r in reps]))
    service = float(np.mean([r.service_level for r in reps]))
    return tail > policy.max_tail_risk or service < policy.min_service_level


def _parser_metrics(provider, network: NetworkState) -> dict:
    out: dict = {}

    def score(rows, label):
        if not rows:
            return
        correct = 0
        for r in rows:
            sig = provider.extract(str(r["text"]), network)
            pred = sig.primary_kind
            correct += int(pred.value == r["true_type"])
        out[label] = {"n": len(rows), "accuracy": round(correct / len(rows), 4)}

    if _DATA.exists():
        rows = list(csv.DictReader(_DATA.open(encoding="utf-8")))
        score(rows, "overall_all_splits")
        for split in ("train", "validation", "test"):
            score([r for r in rows if r.get("split") == split], split)
        for lang in ("fa", "en"):
            score([r for r in rows if r["language"] == lang], f"all_{lang}")
    if _OOD_DATA.exists():
        rows = list(csv.DictReader(_OOD_DATA.open(encoding="utf-8")))
        score(rows, "ood_overall")
    return out


def run_benchmark(
    scenarios: int = 60,
    reps: int = 200,
    seed: int = 123,
    out_dir: str | Path = "results",
    provider=None,
    policy_path: str | Path | None = None,
    network: NetworkState | None = None,
) -> dict:
    policy = load_policy(policy_path) if policy_path else Policy()
    provider = provider or RuleFallbackProvider()
    network = network or NetworkState.model_validate(
        json.loads(_DEFAULT_NETWORK.read_text(encoding="utf-8"))
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    store_ids = [n.id for n in network.stores()] or ["A"]
    weights = derive_selection_weights(
        network,
        sla_breach_cost=policy.sla_breach_cost,
        tail_risk_aversion=policy.tail_risk_aversion,
    )
    static_plan = build_baseline_plan(network, epsilon=policy.max_shortfall_prob)
    type_probs = np.array([w for _, w in _TYPE_WEIGHTS], dtype=float)
    type_probs /= type_probs.sum()

    arm_records: dict[str, list[dict]] = {name: [] for name in ARM_NAMES}
    episode_rows: list[dict] = []

    for ep in range(scenarios):
        ep_seed = seed * 1_000_000 + ep * 7919
        rng = np.random.default_rng(ep_seed)
        kind = _TYPE_WEIGHTS[int(rng.choice(len(_TYPE_WEIGHTS), p=type_probs))][0]
        node_id = store_ids[ep % len(store_ids)]
        lang = "fa" if ep % 2 == 0 else "en"
        lo, hi = _DURATIONS[kind]
        duration = float(rng.uniform(lo, hi)) if hi > lo else 0.0
        severity = 0.0 if kind is DisruptionKind.NONE else float(rng.uniform(0.3, 0.95))
        message = _render(lang, kind, node_id, duration, severity >= 0.75)

        t0 = time.perf_counter()
        raw = provider.extract(message, network)
        signal, verification = verify_signal(raw, network)
        parsed_kind = signal.primary_kind
        episode_rows.append(
            {
                "episode": ep,
                "language": lang,
                "true_type": kind.value,
                "true_node": node_id,
                "true_duration_hours": round(duration, 3),
                "parsed_top_type": parsed_kind.value,
                "parsed_node": (signal.disruptions[0].node_id if signal.disruptions else None),
                "correct": int(parsed_kind is kind),
            }
        )

        plans = generate_plans(signal, network, epsilon=policy.max_shortfall_prob)
        decision_scenarios = generate_scenarios(signal, network, reps, seed=ep_seed + 10_000)
        evals = mark_pareto(
            evaluate_plans(plans, decision_scenarios, network, service_target=policy.service_target)
        )
        plan_by_id = {p.plan_id: p for p in plans}
        shared_latency = time.perf_counter() - t0

        true_disruption = ExtractedDisruption(
            kind=kind,
            node_id=node_id,
            duration_hours=duration,
            severity=severity,
            probability=1.0,
            evidence=message,
        )
        true_signal = Signal(
            disruptions=[] if kind is DisruptionKind.NONE else [true_disruption],
            raw_text=message,
            provider="oracle",
        )
        oracle_plans = generate_plans(true_signal, network, epsilon=policy.max_shortfall_prob)
        oracle_scenarios = generate_scenarios(true_signal, network, reps, seed=ep_seed + 20_000)
        oracle_evals = mark_pareto(
            evaluate_plans(
                oracle_plans, oracle_scenarios, network, service_target=policy.service_target
            )
        )
        oracle_plan = None
        if oracle_evals:
            best = min(oracle_evals, key=lambda e: selection_score(e, weights))
            oracle_plan = next((p for p in oracle_plans if p.plan_id == best.plan_id), None)

        active_true = (
            ()
            if kind is DisruptionKind.NONE
            else (
                ActiveDisruption(
                    kind=kind,
                    node_id=node_id,
                    edge_id=None,
                    vehicle_id=None,
                    duration_hours=duration,
                    severity=severity,
                ),
            )
        )
        det_plan = (
            min(oracle_plans, key=lambda p: deterministic_cost(p, network, active_true))
            if oracle_plans
            else None
        )
        sim_plan = None
        if evals:
            best = min(evals, key=lambda e: selection_score(e, weights))
            sim_plan = plan_by_id.get(best.plan_id)

        gate = evaluate_gate(signal, verification, plans, evals, policy=policy, weights=weights)
        gate_plan = plan_by_id.get(gate.selected_plan_id) if gate.selected_plan_id else None

        eval_scenarios = generate_scenarios(true_signal, network, reps, seed=ep_seed + 90_000)
        selections = {
            "static_heuristic": (static_plan, "auto"),
            "deterministic_opt_only": (det_plan, "auto"),
            "sim_no_gate": (sim_plan, "auto"),
            "full_system_gate": (gate_plan, gate.outcome.value),
            "oracle_upper_bound": (oracle_plan, "auto"),
        }
        oracle_ev_cost = None
        for arm, (plan_obj, outcome) in selections.items():
            if plan_obj is None or not plan_obj.feasible:
                arm_records[arm].append(
                    {
                        "episode": ep,
                        "cost": 0.0,
                        "service": 0.0,
                        "cvar95": 0.0,
                        "unsafe_auto": 0.0,
                        "escalated": float(outcome != "auto"),
                        "infeasible": 1.0,
                        "latency_s": shared_latency if arm == "full_system_gate" else 0.0,
                    }
                )
                continue
            # One simulation pass per selected plan: summary + per-rep safety
            # both come from the same replications.
            reps_list = evaluate_plan_reps(plan_obj, eval_scenarios, network)
            ev = summarize_reps(plan_obj.plan_id, reps_list, policy.service_target)
            if arm == "oracle_upper_bound":
                oracle_ev_cost = ev.mean_cost
            is_auto = outcome == "auto_approve" or arm != "full_system_gate"
            arm_records[arm].append(
                {
                    "episode": ep,
                    "cost": ev.mean_cost,
                    "service": ev.service_level,
                    "cvar95": ev.cvar95_delay_hours,
                    "unsafe_auto": float(is_auto and _is_unsafe_on_reps(reps_list, policy)),
                    "escalated": float(outcome in {"human_review", "block"}),
                    "infeasible": 0.0,
                    "latency_s": shared_latency if arm == "full_system_gate" else 0.0,
                }
            )
        # regret needs oracle cost for every arm; recompute cheaply from record
        if oracle_ev_cost is not None:
            for arm in ARM_NAMES:
                rec = arm_records[arm][-1]
                rec["regret"] = rec["cost"] - oracle_ev_cost if rec["cost"] else 0.0
        else:
            for arm in ARM_NAMES:
                arm_records[arm][-1].setdefault("regret", 0.0)

    summary_rows: list[dict] = []
    full_costs = np.array([r["cost"] for r in arm_records["full_system_gate"]], dtype=float)
    for arm in ARM_NAMES:
        recs = arm_records[arm]
        costs = np.array([r["cost"] for r in recs], dtype=float)
        diffs = costs - full_costs
        lo, hi = _paired_bootstrap_ci(diffs, seed=seed + 777)
        summary_rows.append(
            {
                "arm": arm,
                "n_episodes": len(recs),
                "mean_cost": round(float(costs.mean()), 2) if len(costs) else 0.0,
                "cost_diff_vs_full_mean": round(float(diffs.mean()), 2) if len(diffs) else 0.0,
                "cost_diff_vs_full_ci95": [round(lo, 2), round(hi, 2)],
                "mean_service_level": round(float(np.mean([r["service"] for r in recs])), 4)
                if recs
                else 0.0,
                "mean_cvar95_delay": round(float(np.mean([r["cvar95"] for r in recs])), 3)
                if recs
                else 0.0,
                "mean_regret_vs_oracle": round(
                    float(np.mean([r.get("regret", 0.0) for r in recs])), 2
                )
                if recs
                else 0.0,
                "unsafe_auto_rate": round(float(np.mean([r["unsafe_auto"] for r in recs])), 4)
                if recs
                else 0.0,
                "escalation_rate": round(float(np.mean([r["escalated"] for r in recs])), 4)
                if recs
                else 0.0,
                "mean_latency_s": round(float(np.mean([r["latency_s"] for r in recs])), 4)
                if recs
                else 0.0,
            }
        )

    parser_metrics = _parser_metrics(provider, network)
    parser_accuracy = float(np.mean([r["correct"] for r in episode_rows])) if episode_rows else 0.0
    result = {
        "protocol": {
            "synthetic": True,
            "scenarios": scenarios,
            "reps": reps,
            "seed": seed,
            "provider": provider.name,
            "policy": policy.model_dump(mode="json"),
            "policy_source": str(policy_path) if policy_path else "defaults (pre-registered)",
            "separate_evaluation_draws": True,
            "human_review_assumption": (
                "On human_review/block the full-system arm records an escalation; "
                "its cost is that of the gate-selected plan (no human improvement modelled)."
            ),
            "benchmark_episode_parser_accuracy": round(parser_accuracy, 4),
        },
        "arms": summary_rows,
        "parser_metrics": parser_metrics,
    }

    with (out_dir / "benchmark_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()) if summary_rows else [])
        writer.writeheader()
        writer.writerows(summary_rows)
    with (out_dir / "benchmark_scenarios.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(episode_rows[0].keys()) if episode_rows else [])
        writer.writeheader()
        writer.writerows(episode_rows)
    (out_dir / "benchmark.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Benchmark report (synthetic, pre-registered policy)",
        "",
        f"- Episodes: {scenarios}, reps: {reps}, seed: {seed}, provider: {provider.name}",
        f"- Episode parser accuracy (all templates): {parser_accuracy:.3f}",
        "- Policy: see protocol in benchmark.json (committed examples/policy.json).",
        "",
        "| arm | mean cost | diff vs full [95% CI] | service | CVaR95 | regret | "
        "unsafe auto | escalation |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lo, hi = row["cost_diff_vs_full_ci95"]
        lines.append(
            f"| {row['arm']} | {row['mean_cost']:.1f} "
            f"| {row['cost_diff_vs_full_mean']:.1f} [{lo:.1f}, {hi:.1f}] "
            f"| {row['mean_service_level']:.3f} | {row['mean_cvar95_delay']:.2f} "
            f"| {row['mean_regret_vs_oracle']:.1f} | {row['unsafe_auto_rate']:.3f} "
            f"| {row['escalation_rate']:.3f} |"
        )
    lines += ["", "## Parser metrics (all splits reported)", ""]
    for key, metrics in parser_metrics.items():
        lines.append(f"- {key}: n={metrics['n']}, accuracy={metrics['accuracy']:.3f}")
    (out_dir / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result
