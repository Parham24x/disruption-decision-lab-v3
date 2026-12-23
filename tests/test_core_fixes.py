import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from disruption_lab import planner
from disruption_lab.decision import (
    HttpDecisionProvider,
    score_with_fallback,
)
from disruption_lab.feedback import (
    FeedbackRecord,
    duration_observations_by_kind,
    update_duration_posterior,
)
from disruption_lab.gate import Policy, evaluate_gate
from disruption_lab.models import (
    DisruptionKind,
    ExtractedDisruption,
    NetworkState,
    PlanEvaluation,
    RecoveryPlan,
    ShipmentAssignment,
    Signal,
    VerificationResult,
)
from disruption_lab.replanning import replan
from disruption_lab.scenarios import ActiveDisruption, ScenarioDraw, generate_scenarios
from disruption_lab.simulation import (
    compute_cvar,
    deterministic_cost,
    simulate_plan_scenario,
)
from disruption_lab.verification import verify_signal

ROOT = Path(__file__).resolve().parents[1]
NETWORK = NetworkState.model_validate(
    json.loads((ROOT / "examples" / "network.json").read_text(encoding="utf-8"))
)


def _signal(kind=DisruptionKind.ROUTE_BLOCKAGE, node="B", prob=1.0, evidence="blocked"):
    return Signal(
        disruptions=[
            ExtractedDisruption(
                kind=kind,
                node_id=node,
                duration_hours=6.0,
                severity=0.85,
                probability=prob,
                evidence=evidence,
            )
        ],
        raw_text="the road is blocked",
        provider="fake",
    )


def test_verifier_drops_hallucinated_evidence():
    sig = _signal(evidence="invisible earthquake quote")
    cleaned, verification = verify_signal(sig, NETWORK)
    assert cleaned.disruptions == []
    assert verification.dropped_count == 1
    assert verification.hard_fail is True


def test_verifier_nulls_invented_ids():
    sig = _signal(node="Z9")
    cleaned, verification = verify_signal(sig, NETWORK)
    assert cleaned.disruptions[0].node_id is None
    assert verification.hard_fail is True
    assert any("Z9" in r for r in verification.reasons)


def test_multi_label_scenarios_activate_simultaneously():
    sig = Signal(
        disruptions=[
            ExtractedDisruption(
                kind=DisruptionKind.ROUTE_BLOCKAGE, node_id="B", probability=1.0, evidence="blocked"
            ),
            ExtractedDisruption(
                kind=DisruptionKind.DEMAND_SURGE, node_id="A", probability=1.0, evidence="surged"
            ),
        ],
        raw_text="blocked and surged",
        provider="fake",
    )
    draws = generate_scenarios(sig, NETWORK, reps=20, seed=1)
    assert all(len(d.active) == 2 for d in draws)


def test_travel_sd_drives_travel_variance():
    net = NETWORK.model_copy(deep=True)
    for e in net.edges:
        e.travel_sd_hours = 0.0
    for e in net.edges:
        if e.id == "D-B":
            e.travel_sd_hours = 1.25  # mean 2.5 -> CV 0.5
    draws = generate_scenarios(_signal(), net, reps=300, seed=2)
    var_db = float(np.var([d.travel_times["D-B"] for d in draws]))
    var_da = float(np.var([d.travel_times["D-A"] for d in draws]))
    assert var_db > 10 * max(var_da, 1e-9)


def test_edge_capacity_enforced_by_checker():
    net = NETWORK.model_copy(deep=True)
    for e in net.edges:
        if e.id == "D-B":
            e.capacity_units = 10
    assigns = [
        ShipmentAssignment(
            vehicle_id="V2",
            source_node_id="D",
            target_node_id="B",
            edge_id="D-B",
            quantity_units=50,
        )
    ]
    reasons = planner.check_plan(net, assigns, {"B": 60.0})
    assert any("edge D-B trip capacity" in r for r in reasons)


def test_safety_factor_sizes_planned_quantity():
    factor = planner.safety_factor(NETWORK, epsilon=0.10)
    assert factor > 1.15
    node_b = NETWORK.node_by_id("B")
    assert planner.planned_qty(node_b, NETWORK, 0.10) > node_b.demand_units


def test_multi_source_options_include_supplier():
    node_b = NETWORK.node_by_id("B")
    options = planner._store_options(NETWORK, node_b, set())
    assert any(src.id == "SUP" for src, _ in options)
    assert any(src.id == "D" for src, _ in options)


def test_greedy_and_solver_agree_on_per_trip_semantics():
    stores = NETWORK.stores()
    planned = {n.id: planner.planned_qty(n, NETWORK, 0.10) for n in stores}
    options = {s.id: planner._store_options(NETWORK, s, set()) for s in stores}
    greedy = planner._solve_greedy(NETWORK, stores, planned, options)
    assert greedy is not None
    for store_id, (vehicle_id, _source, path) in greedy.items():
        veh = NETWORK.vehicle_by_id(vehicle_id)
        assert planned[store_id] <= veh.capacity_units + 1e-9  # per-trip, not cumulative
        assert planned[store_id] <= min(e.capacity_units for e in path) + 1e-9


def test_supplier_delay_applies_from_supplier_source():
    plan = RecoveryPlan(
        plan_id="supplier_test",
        strategy="reroute",
        assignments=[
            ShipmentAssignment(
                vehicle_id="V1",
                source_node_id="SUP",
                target_node_id="B",
                edge_id="SUP-B",
                quantity_units=50,
            )
        ],
        fixed_cost=0.0,
    )
    travel = {e.id: e.travel_mean_hours for e in NETWORK.edges}
    base = ScenarioDraw(rep_index=0, active=(), travel_times=travel, demand_multipliers={})
    delayed = ScenarioDraw(
        rep_index=0,
        active=(
            ActiveDisruption(
                kind=DisruptionKind.SUPPLIER_DELAY,
                node_id="B",
                edge_id=None,
                vehicle_id=None,
                duration_hours=8.0,
                severity=1.0,
            ),
        ),
        travel_times=travel,
        demand_multipliers={},
    )
    assert (
        simulate_plan_scenario(plan, delayed, NETWORK).cost
        > simulate_plan_scenario(plan, base, NETWORK).cost
    )


def test_deterministic_cost_matches_zero_variance_simulation():
    plan = RecoveryPlan(
        plan_id="det_test",
        strategy="reroute",
        assignments=[
            ShipmentAssignment(
                vehicle_id="V1",
                source_node_id="D",
                target_node_id="A",
                edge_id="D-A",
                quantity_units=40,
                priority=1,
            ),
            ShipmentAssignment(
                vehicle_id="V1",
                source_node_id="D",
                target_node_id="B",
                edge_id="D-B",
                quantity_units=50,
                priority=2,
            ),
        ],
        fixed_cost=0.0,
    )
    travel = {e.id: e.travel_mean_hours for e in NETWORK.edges}
    scenario = ScenarioDraw(
        rep_index=0,
        active=(),
        travel_times=travel,
        demand_multipliers={n.id: 1.0 for n in NETWORK.nodes if n.kind == "store"},
        service_multiplier=1.0,
        backup_available=True,
        backup_delay_hours=0.0,
    )
    sim = simulate_plan_scenario(plan, scenario, NETWORK)
    det = deterministic_cost(plan, NETWORK, ())
    assert sim.cost == pytest.approx(det, rel=1e-6)


def test_cvar_fractional_tail():
    samples = np.array([float(i) for i in range(150)])
    cvar = compute_cvar(samples, alpha=0.95)
    top7 = float(np.mean(sorted(samples, reverse=True)[:7]))
    top8 = float(np.mean(sorted(samples, reverse=True)[:8]))
    assert top8 <= cvar <= top7
    assert compute_cvar(np.array([0.0] * 99 + [10.0])) == pytest.approx(2.0)


def test_feedback_separates_prediction_from_observation():
    with pytest.raises(ValidationError):
        FeedbackRecord(
            record_kind="realized_outcome", true_kind="route_blockage", predicted_duration_hours=6.0
        )
    records = [
        FeedbackRecord(record_kind="decision", predicted_duration_hours=6.0),
        FeedbackRecord(
            record_kind="realized_outcome",
            true_kind="route_blockage",
            observed_duration_hours=9.0,
            predicted_duration_hours=6.0,
        ),
    ]
    obs = duration_observations_by_kind(records)
    assert obs == {"route_blockage": [9.0]}  # prediction (6.0) never counted
    mean, _ = update_duration_posterior(3.0, 1.0, [9.0], obs_var=1.0)
    assert mean > 3.0


def test_decision_provider_failure_falls_back_locally():
    class Boom:
        name = "boom"

        def score(self, features):
            raise RuntimeError("service down")

    feats = {
        "mean_cost": 10.0,
        "tail_risk_probability": 0.1,
        "cvar95_delay_hours": 1.0,
        "service_level": 0.95,
        "shortfall_prob": 0.05,
        "unmet_demand_units": 0.0,
        "fixed_cost": 0.0,
        "extraction_confidence": 0.9,
    }
    result, note = score_with_fallback(Boom(), feats, Policy())
    assert result.provider == "local_scorer"
    assert note is not None


def test_http_decision_provider_parses_probability():
    import httpx

    def handler(request):
        return httpx.Response(200, json={"probability": 0.23, "rationale": "ok"})

    provider = HttpDecisionProvider(
        "http://decision.local", model="m", transport=httpx.MockTransport(handler)
    )
    result = provider.score({"tail_risk_probability": 0.1})
    assert result.unsafe_probability == pytest.approx(0.23)


def test_decision_model_cannot_override_block():
    plan = RecoveryPlan(
        plan_id="p1",
        strategy="wait",
        assignments=[
            ShipmentAssignment(
                vehicle_id="V1",
                source_node_id="D",
                target_node_id="B",
                edge_id="D-B",
                quantity_units=10,
            )
        ],
        fixed_cost=0.0,
    )
    ev = PlanEvaluation(
        plan_id="p1",
        reps=10,
        mean_cost=100,
        cost_ci_low=90,
        cost_ci_high=110,
        mean_weighted_delay_hours=9.0,
        p95_delay_hours=9.0,
        cvar95_delay_hours=9.0,
        service_level=0.4,
        service_level_shortfall_prob=1.0,
        tail_risk_probability=0.99,
        unmet_demand_units=50.0,
        decision_unsafe_probability=0.0,
    )
    gate = evaluate_gate(
        _signal(prob=0.9),
        VerificationResult(extraction_confidence=0.9),
        [plan],
        [ev],
        policy=Policy(),
    )
    assert gate.outcome.value == "block"


def test_replanning_no_action_needed_when_all_delivered():
    plan = planner.build_baseline_plan(NETWORK)
    assert plan is not None
    net = NETWORK.model_copy(deep=True)
    net.current_time_hours = 1000.0
    outcome = replan(
        plan.assignments,
        plan,
        "The route to store B is blocked for six hours",
        net,
        reps=20,
        seed=1,
    )
    assert outcome.status == "no_action_needed"
    assert outcome.gate is None


def test_benchmark_smoke(tmp_path):
    from disruption_lab.benchmark import run_benchmark
    from disruption_lab.llm import RuleFallbackProvider

    result = run_benchmark(
        scenarios=3,
        reps=30,
        seed=123,
        out_dir=tmp_path,
        provider=RuleFallbackProvider(),
        policy_path=ROOT / "examples" / "policy.json",
    )
    assert [a["arm"] for a in result["arms"]] == [
        "static_heuristic",
        "deterministic_opt_only",
        "sim_no_gate",
        "full_system_gate",
        "oracle_upper_bound",
    ]
    assert all("cost_diff_vs_full_ci95" in a for a in result["arms"])
    assert "overall_all_splits" in result["parser_metrics"]  # all splits, not cherry-picked
    assert (tmp_path / "benchmark.json").exists()
