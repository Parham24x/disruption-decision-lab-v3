"""Replanning after a new event, using the simulator's deterministic timeline
for arrival estimates (same estimator as the deterministic cost model)."""

from dataclasses import dataclass, field

from disruption_lab.agent import run_from_signal
from disruption_lab.gate import Policy
from disruption_lab.llm import provider_from_env
from disruption_lab.models import (
    NetworkState,
    ShipmentAssignment,
    Signal,
)
from disruption_lab.simulation import estimate_arrivals
from disruption_lab.verification import verify_signal


@dataclass
class ReplanOutcome:
    status: str
    signal: Signal
    remaining_demand: dict[str, float]
    plans: list
    evaluations: list
    gate: object | None
    changes: list[str] = field(default_factory=list)
    completed_assignments: list[ShipmentAssignment] = field(default_factory=list)
    in_transit_assignments: list[ShipmentAssignment] = field(default_factory=list)


def replan(
    executed_plan_assignments: list[ShipmentAssignment],
    plan_for_arrivals,  # RecoveryPlan carrying the executed assignments
    new_message: str,
    updated_network: NetworkState,
    reps: int = 200,
    seed: int = 42,
    current_time_hours: float | None = None,
    provider=None,
    policy: Policy | None = None,
) -> ReplanOutcome:

    changes: list[str] = []
    eval_time = (
        updated_network.current_time_hours if current_time_hours is None else current_time_hours
    )
    arrivals = estimate_arrivals(plan_for_arrivals, updated_network)
    arrival_by_id = {id(a): arr for a, arr, _, _ in arrivals}

    completed: list[ShipmentAssignment] = []
    in_transit: list[ShipmentAssignment] = []
    for a in executed_plan_assignments:
        if arrival_by_id.get(id(a), float("inf")) <= eval_time:
            completed.append(a)
        else:
            in_transit.append(a)

    temp = updated_network.model_copy(deep=True)
    delivered: dict[str, float] = {}
    transit_qty: dict[str, float] = {}
    drawn: dict[str, float] = {}
    veh_ready: dict[str, tuple[float, str]] = {}
    for a in completed:
        delivered[a.target_node_id] = delivered.get(a.target_node_id, 0.0) + a.quantity_units
        drawn[a.source_node_id] = drawn.get(a.source_node_id, 0.0) + a.quantity_units
    for a in in_transit:
        transit_qty[a.target_node_id] = transit_qty.get(a.target_node_id, 0.0) + a.quantity_units
        drawn[a.source_node_id] = drawn.get(a.source_node_id, 0.0) + a.quantity_units
    for a, arr, _, _ in arrivals:
        prev = veh_ready.get(a.vehicle_id)
        if prev is None or arr >= prev[0]:
            veh_ready[a.vehicle_id] = (arr, a.target_node_id)

    temp.current_time_hours = eval_time
    for veh in temp.vehicles:
        if veh.id in veh_ready:
            ready_at, loc = veh_ready[veh.id]
            veh.available_at_hours = max(veh.available_at_hours, ready_at)
            veh.home_node_id = loc
            changes.append(f"vehicle {veh.id}: location={loc}, available_at={ready_at:.2f}h")

    remaining: dict[str, float] = {}
    for node in temp.nodes:
        if node.kind == "store":
            left = max(
                0.0,
                node.demand_units - delivered.get(node.id, 0.0) - transit_qty.get(node.id, 0.0),
            )
            remaining[node.id] = left
            node.demand_units = left
            if delivered.get(node.id) or transit_qty.get(node.id):
                changes.append(
                    f"store {node.id}: delivered={delivered.get(node.id, 0.0):.1f}, "
                    f"in_transit={transit_qty.get(node.id, 0.0):.1f}, remaining={left:.1f}"
                )
        if node.id in drawn and node.kind in {"depot", "supplier"}:
            node.inventory_units = max(0.0, node.inventory_units - drawn[node.id])
            changes.append(f"inventory at {node.id} reduced by {drawn[node.id]:.1f}")

    provider = provider or provider_from_env()
    raw_signal = provider.extract(new_message, temp)
    signal, verification = verify_signal(raw_signal, temp)
    changes.append(
        f"classified {len(completed)} completed, {len(in_transit)} in transit at t={eval_time:.2f}h"
    )

    if all(v <= 0 for v in remaining.values()):
        changes.append("no remaining demand; no action needed")
        return ReplanOutcome(
            status="no_action_needed",
            signal=signal,
            remaining_demand=remaining,
            plans=[],
            evaluations=[],
            gate=None,
            changes=changes,
            completed_assignments=completed,
            in_transit_assignments=in_transit,
        )

    result = run_from_signal(signal, verification, temp, policy=policy, reps=reps, seed=seed)
    changes.append(
        f"generated {len(result.plans)} replans; gate="
        f"{result.gate.outcome.value if result.gate else None} "
        f"selected={result.gate.selected_plan_id if result.gate else None}"
    )
    return ReplanOutcome(
        status=result.status,
        signal=signal,
        remaining_demand=remaining,
        plans=result.plans,
        evaluations=result.evaluations,
        gate=result.gate,
        changes=changes,
        completed_assignments=completed,
        in_transit_assignments=in_transit,
    )
