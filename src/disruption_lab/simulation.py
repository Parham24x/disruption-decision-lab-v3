"""Stochastic plan evaluation (SimPy) + one shared deterministic cost model.

Cost per replication:
    fixed + split handling + trip costs + vehicle busy-time cost
    + delay_penalty * sum(qty_i * delay_i) + 10 * delay_penalty * unmet

Capacity semantics are identical in planner, checker and simulator:
*per-trip* limits (vehicle capacity and edge capacity); a vehicle may run
several trips sequentially. ``deterministic_cost`` is the zero-variance
evaluation of exactly the same timeline, used by the deterministic baseline
and by replanning arrival estimates — no second, divergent cost function.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import simpy

from disruption_lab.graph import blocked_edges_for_disruption, simple_paths
from disruption_lab.models import (
    BACKUP_VEHICLE_ID,
    DisruptionKind,
    NetworkState,
    PlanEvaluation,
    RecoveryPlan,
)
from disruption_lab.scenarios import ActiveDisruption, ScenarioDraw

UNMET_PENALTY_MULTIPLIER = 10.0
TAIL_DELAY_THRESHOLD_HOURS = 5.0
DEFAULT_SERVICE_TARGET = 0.95


@dataclass(frozen=True)
class RepResult:
    cost: float
    weighted_delay_hours: float
    service_level: float
    unmet_demand_units: float
    delivered_units: float


def vehicle_capacity(network: NetworkState, vehicle_id: str) -> float:
    if vehicle_id == BACKUP_VEHICLE_ID:
        return max((v.capacity_units for v in network.vehicles), default=1.0)
    return network.vehicle_by_id(vehicle_id).capacity_units


def vehicle_hourly_cost(network: NetworkState, vehicle_id: str) -> float:
    if vehicle_id == BACKUP_VEHICLE_ID:
        return max((v.cost_per_hour for v in network.vehicles), default=0.0)
    return network.vehicle_by_id(vehicle_id).cost_per_hour


def _deadhead_time(
    network: NetworkState,
    from_node: str,
    to_node: str,
    travel: dict[str, float],
) -> float:
    if from_node == to_node:
        return 0.0
    paths = simple_paths(network, from_node, to_node, limit=1)
    if not paths:
        return 1.0
    return sum(travel.get(e.id, e.travel_mean_hours) for e in paths[0])


def _blockage_clearance(
    scenario: ActiveDisruption | None, network: NetworkState
) -> dict[str, float]:
    """edge_id -> clearance duration (hours from t=network.current_time)."""
    clearance: dict[str, float] = {}
    if scenario is None:
        return clearance
    for a in scenario.active:
        if a.kind is not DisruptionKind.ROUTE_BLOCKAGE:
            continue
        for edge_id in blocked_edges_for_disruption(network, a.node_id, a.edge_id):
            clearance[edge_id] = a.duration_hours
    return clearance


def _supplier_affected(
    active: tuple[ActiveDisruption, ...], network: NetworkState, source_id: str
) -> ActiveDisruption | None:
    source = network.node_by_id(source_id)
    for a in active:
        if a.kind is DisruptionKind.SUPPLIER_DELAY and (
            source.kind == "supplier" or a.node_id == source_id
        ):
            return a
    return None


# --- shared leg effects: ONE definition used by the stochastic simulator
# --- and by estimate_arrivals (deterministic timeline). Keeping these in
# --- one place is what guarantees deterministic_cost == zero-variance sim.


def _supplier_wait(active, network, source_id: str, first: bool) -> float:
    if not first:
        return 0.0
    sup = _supplier_affected(active, network, source_id)
    return sup.duration_hours * sup.severity if sup is not None else 0.0


def _blockage_extra(clearance: dict[str, float], edge_id: str, now_abs: float, t0: float) -> float:
    if edge_id not in clearance:
        return 0.0
    return max(0.0, t0 + clearance[edge_id] - now_abs)


def _breakdown_extra(active, vehicle_id: str, first: bool) -> float:
    if not first:
        return 0.0
    return sum(
        a.duration_hours * a.severity * 0.5
        for a in active
        if a.kind is DisruptionKind.VEHICLE_BREAKDOWN and a.vehicle_id == vehicle_id
    )


def _effective_cap(network: NetworkState, vehicle_id: str, edge) -> float:
    return max(min(vehicle_capacity(network, vehicle_id), edge.capacity_units), 1e-9)


def simulate_plan_scenario(
    plan: RecoveryPlan, scenario: ScenarioDraw, network: NetworkState
) -> RepResult:
    env = simpy.Environment()
    docks = {n.id: simpy.Resource(env, capacity=max(1, n.dock_capacity)) for n in network.nodes}
    clearance = _blockage_clearance(scenario, network)
    by_vehicle: dict[str, list] = defaultdict(list)
    for a in plan.assignments:
        by_vehicle[a.vehicle_id].append(a)
    for assigns in by_vehicle.values():
        assigns.sort(key=lambda x: (x.priority, x.departure_offset_hours))

    arrival_records: list[tuple[str, float, float]] = []
    busy_time: dict[str, float] = defaultdict(float)
    transport_cost = 0.0

    def vehicle_process(vehicle_id: str, assigns: list):
        nonlocal transport_cost
        if vehicle_id == BACKUP_VEHICLE_ID:
            if not scenario.backup_available:
                return
            if scenario.backup_delay_hours > 0:
                yield env.timeout(scenario.backup_delay_hours)
                busy_time[vehicle_id] += scenario.backup_delay_hours
            current_loc = network.depot().id
        else:
            veh = network.vehicle_by_id(vehicle_id)
            if veh.available_at_hours > network.current_time_hours:
                yield env.timeout(veh.available_at_hours - network.current_time_hours)
            current_loc = veh.home_node_id

        first = True
        for a in assigns:
            edge = network.edge_by_id(a.edge_id)
            if current_loc != a.source_node_id:
                ret = _deadhead_time(network, current_loc, a.source_node_id, scenario.travel_times)
                if ret > 0:
                    yield env.timeout(ret)
                    busy_time[vehicle_id] += ret
                current_loc = a.source_node_id

            start_at = network.current_time_hours + a.departure_offset_hours
            now_abs = network.current_time_hours + env.now
            if now_abs < start_at:
                yield env.timeout(start_at - now_abs)

            wait = _supplier_wait(scenario.active, network, a.source_node_id, first)
            if wait > 0:
                yield env.timeout(wait)
                busy_time[vehicle_id] += wait

            cap = _effective_cap(network, vehicle_id, edge)
            effective_qty = min(a.quantity_units, cap)
            load_time = (0.25 + 0.5 * (effective_qty / cap)) * scenario.service_multiplier
            with docks[a.source_node_id].request() as req:
                yield req
                yield env.timeout(load_time)
            busy_time[vehicle_id] += load_time

            travel = scenario.travel_times.get(edge.id, edge.travel_mean_hours)
            travel += _blockage_extra(
                clearance,
                edge.id,
                network.current_time_hours + env.now,
                network.current_time_hours,
            )
            travel += _breakdown_extra(scenario.active, vehicle_id, first)
            if scenario.secondary_disruption:
                travel *= 1.25

            yield env.timeout(travel)
            busy_time[vehicle_id] += travel
            transport_cost += edge.cost_per_trip
            current_loc = a.target_node_id
            arrival_records.append(
                (a.target_node_id, effective_qty, network.current_time_hours + env.now)
            )
            first = False

    for vehicle_id, assigns in by_vehicle.items():
        env.process(vehicle_process(vehicle_id, assigns))
    env.run()

    scenario_demand = {
        n.id: n.demand_units * scenario.demand_multipliers.get(n.id, 1.0)
        for n in network.nodes
        if n.kind == "store"
    }
    delivered_by_target: dict[str, float] = defaultdict(float)
    weighted_delay_sum = 0.0
    delivered_total = 0.0
    for target_id, qty, arrival_abs in arrival_records:
        remaining = max(0.0, scenario_demand.get(target_id, 0.0) - delivered_by_target[target_id])
        eff = min(qty, remaining)
        delivered_by_target[target_id] += eff
        delivered_total += eff
        deadline = network.node_by_id(target_id).deadline_hours
        delay = max(0.0, arrival_abs - deadline) if deadline is not None else 0.0
        weighted_delay_sum += eff * delay

    total_demand = sum(scenario_demand.values())
    unmet = max(0.0, total_demand - delivered_total)
    if delivered_total > 0:
        weighted_delay = weighted_delay_sum / delivered_total
    elif total_demand > 0:
        # Zero-delivery sentinel: planning horizon (latest deadline), documented
        # instead of a magic constant. Tail risk then honestly reflects failure.
        horizon = max(
            (n.deadline_hours or 0.0 for n in network.nodes if n.kind == "store"),
            default=24.0,
        )
        weighted_delay = max(horizon, 24.0)
    else:
        weighted_delay = 0.0
    service = delivered_total / total_demand if total_demand > 0 else 1.0

    vehicle_time_cost = sum(
        vehicle_hourly_cost(network, vid) * hours for vid, hours in busy_time.items()
    )
    split_cost = network.split_handling_cost if plan.split_fraction is not None else 0.0
    total_cost = (
        plan.fixed_cost
        + split_cost
        + transport_cost
        + vehicle_time_cost
        + network.delay_penalty_per_unit_hour * weighted_delay_sum
        + UNMET_PENALTY_MULTIPLIER * network.delay_penalty_per_unit_hour * unmet
    )
    return RepResult(
        cost=float(total_cost),
        weighted_delay_hours=float(weighted_delay),
        service_level=float(service),
        unmet_demand_units=float(unmet),
        delivered_units=float(delivered_total),
    )


def compute_cvar(samples: np.ndarray, alpha: float = 0.95) -> float:
    """Empirical CVaR (Rockafellar-Uryasev discrete form, fractional tail)."""
    arr = np.asarray(samples, dtype=float)
    if len(arr) == 0:
        return 0.0
    ordered = np.sort(arr)[::-1]
    tail_mass = (1.0 - alpha) * len(ordered)
    if tail_mass <= 0:
        return float(ordered[0])
    remaining = tail_mass
    acc = 0.0
    for value in ordered:
        take = min(1.0, remaining)
        acc += take * float(value)
        remaining -= take
        if remaining <= 1e-12:
            break
    return float(acc / tail_mass)


def estimate_arrivals(
    plan: RecoveryPlan,
    network: NetworkState,
    active: tuple[ActiveDisruption, ...] = (),
) -> list[tuple]:
    """Deterministic (zero-variance) sequential timeline. Returns
    ``(assignment, arrival_abs, effective_qty, busy_hours)`` per leg, in
    vehicle order. Shared by ``deterministic_cost`` and replanning.
    """
    travel_mean = {e.id: e.travel_mean_hours for e in network.edges}
    fake = ScenarioDraw(rep_index=0, active=active, travel_times=travel_mean, demand_multipliers={})
    clearance = _blockage_clearance(fake, network)
    by_vehicle: dict[str, list] = defaultdict(list)
    for a in plan.assignments:
        by_vehicle[a.vehicle_id].append(a)
    out: list[tuple] = []
    for vehicle_id, assigns in by_vehicle.items():
        assigns = sorted(assigns, key=lambda x: (x.priority, x.departure_offset_hours))
        if vehicle_id == BACKUP_VEHICLE_ID:
            now = network.current_time_hours + network.backup_callout_delay_hours
            loc = network.depot().id
        else:
            veh = network.vehicle_by_id(vehicle_id)
            now = max(network.current_time_hours, veh.available_at_hours)
            loc = veh.home_node_id
        first = True
        for a in assigns:
            edge = network.edge_by_id(a.edge_id)
            leg_busy = 0.0
            if first and vehicle_id == BACKUP_VEHICLE_ID:
                leg_busy += network.backup_callout_delay_hours
            if loc != a.source_node_id:
                ret = _deadhead_time(network, loc, a.source_node_id, travel_mean)
                now += ret
                leg_busy += ret
                loc = a.source_node_id
            now = max(now, network.current_time_hours + a.departure_offset_hours)
            wait = _supplier_wait(active, network, a.source_node_id, first)
            now += wait
            leg_busy += wait
            cap = _effective_cap(network, vehicle_id, edge)
            eff = min(a.quantity_units, cap)
            load_t = 0.25 + 0.5 * (eff / cap)
            now += load_t
            leg_busy += load_t
            travel = edge.travel_mean_hours
            travel += _blockage_extra(clearance, edge.id, now, network.current_time_hours)
            travel += _breakdown_extra(active, vehicle_id, first)
            now += travel
            leg_busy += travel
            loc = a.target_node_id
            out.append((a, now, eff, leg_busy))
            first = False
    return out


def deterministic_cost(
    plan: RecoveryPlan,
    network: NetworkState,
    active: tuple[ActiveDisruption, ...] = (),
) -> float:
    """Zero-variance cost of a plan under the same timeline as the simulator."""
    entries = estimate_arrivals(plan, network, active)
    total = plan.fixed_cost
    if plan.split_fraction is not None:
        total += network.split_handling_cost
    busy: dict[str, float] = defaultdict(float)
    delivered_by_target: dict[str, float] = defaultdict(float)
    for a, arrival_abs, eff, leg_busy in entries:
        edge = network.edge_by_id(a.edge_id)
        total += edge.cost_per_trip
        busy[a.vehicle_id] += leg_busy
        deadline = network.node_by_id(a.target_node_id).deadline_hours
        remaining = max(
            0.0,
            network.node_by_id(a.target_node_id).demand_units
            - delivered_by_target[a.target_node_id],
        )
        qty = min(eff, remaining)
        delivered_by_target[a.target_node_id] += qty
        if deadline is not None and arrival_abs > deadline:
            total += network.delay_penalty_per_unit_hour * qty * (arrival_abs - deadline)
    total += sum(vehicle_hourly_cost(network, v) * h for v, h in busy.items())
    total_demand = sum(n.demand_units for n in network.nodes if n.kind == "store")
    unmet = max(0.0, total_demand - sum(delivered_by_target.values()))
    total += UNMET_PENALTY_MULTIPLIER * network.delay_penalty_per_unit_hour * unmet
    return float(total)


def evaluate_plan_reps(
    plan: RecoveryPlan, scenarios: list[ScenarioDraw], network: NetworkState
) -> list[RepResult]:
    return [simulate_plan_scenario(plan, s, network) for s in scenarios]


def _mean_ci95(values: np.ndarray) -> tuple[float, float, float]:
    mean = float(values.mean()) if len(values) else 0.0
    if len(values) < 2:
        return mean, mean, mean
    sem = float(values.std(ddof=1) / np.sqrt(len(values)))
    return mean, mean - 1.96 * sem, mean + 1.96 * sem


def summarize_reps(
    plan_id: str, reps: list[RepResult], service_target: float = DEFAULT_SERVICE_TARGET
) -> PlanEvaluation:
    """Aggregate replications into one PlanEvaluation.

    Single aggregation path used by ``evaluate_plans`` and by callers (the
    benchmark) that also need per-rep results — so a plan is never simulated
    twice just to get both its summary and its replications.
    """
    costs = np.array([r.cost for r in reps], dtype=float)
    delays = np.array([r.weighted_delay_hours for r in reps], dtype=float)
    services = np.array([r.service_level for r in reps], dtype=float)
    mean_cost, ci_low, ci_high = _mean_ci95(costs)
    return PlanEvaluation(
        plan_id=plan_id,
        reps=len(reps),
        mean_cost=mean_cost,
        cost_ci_low=ci_low,
        cost_ci_high=ci_high,
        mean_weighted_delay_hours=float(delays.mean()),
        p95_delay_hours=float(np.percentile(delays, 95)),
        cvar95_delay_hours=compute_cvar(delays, alpha=0.95),
        service_level=float(services.mean()),
        service_level_shortfall_prob=float(np.mean(services < service_target)),
        tail_risk_probability=float(np.mean(delays > TAIL_DELAY_THRESHOLD_HOURS)),
        unmet_demand_units=float(np.mean([r.unmet_demand_units for r in reps])),
    )


def evaluate_plans(
    plans: list[RecoveryPlan],
    scenarios: list[ScenarioDraw],
    network: NetworkState,
    service_target: float = DEFAULT_SERVICE_TARGET,
) -> list[PlanEvaluation]:
    """Evaluate every plan on the same scenario draws (common random numbers)."""
    if not scenarios:
        raise ValueError("scenarios must not be empty")
    return [
        summarize_reps(
            plan.plan_id,
            evaluate_plan_reps(plan, scenarios, network),
            service_target,
        )
        for plan in plans
        if plan.feasible
    ]
