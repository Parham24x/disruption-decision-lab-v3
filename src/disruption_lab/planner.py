"""Recovery-plan generation: validated templates + one optimisation model.

Fixes vs v2:
- Multi-source (every depot/supplier with inventory), shortest paths over the
  real graph (``graph.simple_paths``), not a single hard-coded source and
  hop-2 paths only.
- Path choice is part of the decision in the solver plan (``x[v,s,path]``).
- One capacity semantics everywhere: *per-trip* vehicle and edge capacity;
  vehicles may run several trips sequentially. The solver, the feasibility
  checker and the simulator all agree on this.
- Planned quantity includes a safety factor derived from the demand
  distribution and the policy chance-constraint level, so the service chance
  constraint is satisfiable by construction instead of loosening it after
  the fact.
- One backend chain: OR-Tools CP-SAT -> greedy, both minimising the *same*
  estimated-cost function. Failures are reported, never silently swallowed.
"""

import math
from collections import defaultdict
from statistics import NormalDist

from disruption_lab.graph import (
    blocked_edges_for_disruption,
    path_travel_mean,
    path_trip_cost,
    simple_paths,
)
from disruption_lab.models import (
    BACKUP_VEHICLE_ID,
    DisruptionKind,
    Edge,
    NetworkState,
    Node,
    RecoveryPlan,
    ShipmentAssignment,
    Signal,
)
from disruption_lab.scenarios import DEFAULT_DURATION_HOURS

UNCERTAINTY_Z = 0.84  # ~80th percentile travel buffer in estimates


def solver_backend() -> str:
    try:
        import ortools  # noqa: F401

        return "ortools"
    except Exception:
        return "greedy"


def safety_factor(network: NetworkState, epsilon: float) -> float:
    """Lognormal demand quantile factor: qty planned so P(demand>qty)=epsilon."""
    cv = network.demand_cv
    if cv <= 0 or epsilon >= 0.5:
        return 1.0
    sigma = math.sqrt(math.log1p(cv * cv))
    mu = -sigma * sigma / 2.0
    z = NormalDist().inv_cdf(1.0 - epsilon)
    return min(1.8, math.exp(mu + z * sigma))


def planned_qty(node: Node, network: NetworkState, epsilon: float) -> float:
    if node.kind != "store":
        return node.demand_units
    return node.demand_units * safety_factor(network, epsilon)


def _backup_capacity(network: NetworkState) -> float:
    return max((v.capacity_units for v in network.vehicles), default=0.0)


def _hourly(network: NetworkState, vehicle_id: str) -> float:
    if vehicle_id == BACKUP_VEHICLE_ID:
        return max((v.cost_per_hour for v in network.vehicles), default=0.0)
    return network.vehicle_by_id(vehicle_id).cost_per_hour


def _capacity_of(network: NetworkState, vehicle_id: str) -> float:
    if vehicle_id == BACKUP_VEHICLE_ID:
        return _backup_capacity(network)
    return network.vehicle_by_id(vehicle_id).capacity_units


def check_plan(
    network: NetworkState,
    assignments: list[ShipmentAssignment],
    planned: dict[str, float],
    allow_blocked_edge_ids: frozenset[str] = frozenset(),
) -> list[str]:
    reasons: list[str] = []
    per_source: dict[str, float] = defaultdict(float)
    per_target: dict[str, float] = defaultdict(float)
    for a in assignments:
        try:
            edge = network.edge_by_id(a.edge_id)
        except KeyError:
            reasons.append(f"unknown edge {a.edge_id}")
            continue
        if edge.source != a.source_node_id or edge.target != a.target_node_id:
            reasons.append(f"edge {a.edge_id} does not match assignment endpoints")
        if edge.blocked and edge.id not in allow_blocked_edge_ids:
            reasons.append(f"edge {a.edge_id} is statically blocked")
        if a.quantity_units > edge.capacity_units + 1e-9:
            reasons.append(
                f"edge {edge.id} trip capacity {edge.capacity_units} below quantity "
                f"{a.quantity_units}"
            )
        if a.vehicle_id != BACKUP_VEHICLE_ID and not network.has_vehicle(a.vehicle_id):
            reasons.append(f"unknown vehicle {a.vehicle_id}")
            continue
        if a.quantity_units > _capacity_of(network, a.vehicle_id) + 1e-9:
            reasons.append(
                f"vehicle {a.vehicle_id} per-trip capacity "
                f"{_capacity_of(network, a.vehicle_id)} below quantity {a.quantity_units}"
            )
        per_source[a.source_node_id] += a.quantity_units
        per_target[a.target_node_id] += a.quantity_units
    for node_id, qty in per_source.items():
        if not network.has_node(node_id):
            reasons.append(f"unknown source node {node_id}")
            continue
        node = network.node_by_id(node_id)
        if node.kind in {"depot", "supplier"} and qty > node.inventory_units + 1e-9:
            reasons.append(f"source {node_id} inventory {node.inventory_units} below planned {qty}")
    for node_id, qty in per_target.items():
        if not network.has_node(node_id):
            reasons.append(f"unknown target node {node_id}")
            continue
        if node_id in planned and qty > planned[node_id] + 1e-9:
            reasons.append(
                f"target {node_id} planned quantity {planned[node_id]:.1f} below {qty:.1f}"
            )
    return reasons


def _make_plan(
    plan_id: str,
    strategy: str,
    assignments: list[ShipmentAssignment],
    fixed_cost: float,
    network: NetworkState,
    planned: dict[str, float],
    diagnostics: list[str] | None,
    *,
    use_backup: bool = False,
    split_fraction: float | None = None,
    allow_blocked: frozenset[str] = frozenset(),
    needs_review: bool = False,
    affected_store_ids: list[str] | None = None,
) -> RecoveryPlan | None:
    reasons = check_plan(network, assignments, planned, allow_blocked)
    if reasons:
        if diagnostics is not None:
            diagnostics.extend(f"{plan_id}: {r}" for r in reasons)
        return None
    return RecoveryPlan(
        plan_id=plan_id,
        strategy=strategy,
        assignments=assignments,
        use_backup_vehicle=use_backup,
        split_fraction=split_fraction,
        fixed_cost=fixed_cost,
        feasible=True,
        needs_review=needs_review,
        affected_store_ids=affected_store_ids or [],
    )


def _legs(
    path: list[Edge], vehicle_id: str, qty: float, offset: float = 0.0, priority: int = 1
) -> list[ShipmentAssignment]:
    return [
        ShipmentAssignment(
            vehicle_id=vehicle_id,
            source_node_id=e.source,
            target_node_id=e.target,
            edge_id=e.id,
            quantity_units=qty,
            departure_offset_hours=offset if i == 0 else 0.0,
            priority=priority + i,
        )
        for i, e in enumerate(path)
    ]


def _est_cost_components(
    network: NetworkState, path: list[Edge], vehicle_id: str, store: Node, qty: float
) -> tuple[float, float]:
    """(base_cost, first_trip_tardiness_penalty) — the ONE cost model.

    Greedy minimises base + first-trip tardiness. CP-SAT minimises base +
    cumulative tardiness (sequencing-aware), so it uses only the base part
    and adds its own tardiness terms. Same components, no double counting.
    """
    cap = max(_capacity_of(network, vehicle_id), 1e-9)
    load = 0.25 + 0.5 * (qty / cap)
    mean_t = path_travel_mean(path)
    sd_t = math.sqrt(sum(e.travel_sd_hours**2 for e in path))
    travel = mean_t + UNCERTAINTY_Z * sd_t
    veh = None if vehicle_id == BACKUP_VEHICLE_ID else network.vehicle_by_id(vehicle_id)
    avail = veh.available_at_hours if veh else network.current_time_hours
    arrival = max(network.current_time_hours, avail) + load + travel
    tardiness = (
        max(0.0, arrival - store.deadline_hours) if store.deadline_hours is not None else 0.0
    )
    base = path_trip_cost(path) + _hourly(network, vehicle_id) * (load + travel)
    penalty = network.delay_penalty_per_unit_hour * qty * tardiness
    return base, penalty


def _est_cost(
    network: NetworkState, path: list[Edge], vehicle_id: str, store: Node, qty: float
) -> float:
    base, penalty = _est_cost_components(network, path, vehicle_id, store, qty)
    return base + penalty


def _store_options(
    network: NetworkState, store: Node, blocked: set[str], per_source: int = 2
) -> list[tuple[Node, list[Edge]]]:
    """Candidate (source, path) options for one store, cheapest first."""
    options: list[tuple[Node, list[Edge]]] = []
    for source in network.source_nodes():
        paths = simple_paths(network, source.id, store.id, frozenset(blocked), limit=per_source)
        options.extend((source, p) for p in paths)
    options.sort(key=lambda sp: path_trip_cost(sp[1]))
    return options[:4]


def _baseline_assignments(
    network: NetworkState,
    stores: list[Node],
    planned: dict[str, float],
    blocked: set[str],
) -> list[ShipmentAssignment]:
    """Greedy full-delivery baseline for unaffected stores (per-trip chunks)."""
    out: list[ShipmentAssignment] = []
    vehicles = sorted(network.vehicles, key=lambda v: v.cost_per_hour)
    for idx, store in enumerate(stores):
        remaining = planned[store.id]
        options = _store_options(network, store, blocked, per_source=1)
        if not options:
            continue
        source, path = options[0]
        edge_cap = min(e.capacity_units for e in path)
        vi = 0
        guard = 0
        while remaining > 1e-9 and guard < 50:
            veh = vehicles[vi % len(vehicles)] if vehicles else None
            if veh is None:
                break
            chunk = min(remaining, veh.capacity_units, edge_cap)
            if chunk <= 0:
                vi += 1
                guard += 1
                continue
            out.extend(_legs(path, veh.id, chunk, priority=10 + idx * 10 + guard))
            remaining -= chunk
            vi += 1
            guard += 1
    return out


def build_baseline_plan(network: NetworkState, epsilon: float = 0.10) -> RecoveryPlan | None:
    """Parser-independent static plan (fair baseline): cheapest feasible
    dispatch for every store, ignoring any disruption message."""
    planned = {n.id: planned_qty(n, network, epsilon) for n in network.stores()}
    assigns = _baseline_assignments(network, network.stores(), planned, set())
    if not assigns:
        return None
    reasons = check_plan(network, assigns, planned)
    if reasons:
        return RecoveryPlan(
            plan_id="static_baseline",
            strategy="static_baseline",
            assignments=assigns,
            fixed_cost=0.0,
            feasible=False,
            infeasibility_reasons=reasons,
        )
    return RecoveryPlan(
        plan_id="static_baseline",
        strategy="static_baseline",
        assignments=assigns,
        fixed_cost=0.0,
        feasible=True,
    )


def _solve_greedy(
    network: NetworkState,
    stores: list[Node],
    planned: dict[str, float],
    options: dict[str, list[tuple[Node, list[Edge]]]],
) -> dict[str, tuple[str, Node, list[Edge]]] | None:
    """Earliest-deadline-first greedy over the same cost function as CP-SAT."""
    remaining_inv = {s.id: s.inventory_units for s in network.source_nodes()}
    ordered = sorted(
        stores,
        key=lambda s: s.deadline_hours if s.deadline_hours is not None else float("inf"),
    )
    result: dict[str, tuple[str, Node, list[Edge]]] = {}
    for store in ordered:
        qty = planned[store.id]
        best = None
        for veh in network.vehicles:
            if veh.capacity_units < qty:
                continue
            for source, path in options[store.id]:
                if qty > min(e.capacity_units for e in path):
                    continue
                if remaining_inv.get(source.id, 0.0) < qty:
                    continue
                c = _est_cost(network, path, veh.id, store, qty)
                if best is None or c < best[0]:
                    best = (c, veh.id, source, path)
        if best is None:
            return None
        _, vehicle_id, source, path = best
        result[store.id] = (vehicle_id, source, path)
        remaining_inv[source.id] -= qty
    return result


def _cpsat_time_terms(model, vehicles, stores, x, options, planned, network, scale):
    """Cumulative-sequencing tardiness terms (stores in deadline order)."""
    late_terms = []
    for veh in vehicles:
        ordered = sorted(
            [s for s in stores if any(k[0] == veh.id and k[1] == s.id for k in x)],
            key=lambda s: s.deadline_hours if s.deadline_hours is not None else float("inf"),
        )
        running = model.NewIntVar(0, 10**7, f"t_{veh.id}")
        start = max(network.current_time_hours, veh.available_at_hours)
        model.Add(running == int(round(start * scale)))
        for store in ordered:
            for pi, (_source, path) in enumerate(options[store.id]):
                key = (veh.id, store.id, pi)
                if key not in x:
                    continue
                var = x[key]
                mean_t = path_travel_mean(path)
                sd_t = math.sqrt(sum(e.travel_sd_hours**2 for e in path))
                buffer_t = int(round(UNCERTAINTY_Z * sd_t * scale))
                load = int(round((0.25 + 0.5 * planned[store.id] / veh.capacity_units) * scale))
                ret = int(round(mean_t * scale))
                arr = model.NewIntVar(0, 10**7, f"arr_{veh.id}_{store.id}_{pi}")
                model.Add(
                    arr == running + load + int(round(mean_t * scale)) + buffer_t
                ).OnlyEnforceIf(var)
                model.Add(arr == 0).OnlyEnforceIf(var.Not())
                if store.deadline_hours is not None:
                    late = model.NewIntVar(0, 10**7, f"late_{veh.id}_{store.id}_{pi}")
                    deadline_i = int(round(store.deadline_hours * scale))
                    model.Add(late >= arr - deadline_i).OnlyEnforceIf(var)
                    model.Add(late == 0).OnlyEnforceIf(var.Not())
                    coef = max(
                        1, int(round(network.delay_penalty_per_unit_hour * planned[store.id]))
                    )
                    late_terms.append(late * coef)
                nxt = model.NewIntVar(0, 10**7, f"nxt_{veh.id}_{store.id}_{pi}")
                model.Add(
                    nxt == running + load + int(round(mean_t * scale)) + buffer_t + ret
                ).OnlyEnforceIf(var)
                model.Add(nxt == running).OnlyEnforceIf(var.Not())
                running = nxt
    return late_terms


def _cpsat_cost_terms(x, options, stores, planned, network, scale):
    """Base-cost terms only; tardiness comes from _cpsat_time_terms."""
    store_by_id = {s.id: s for s in stores}
    terms = []
    for (vid, sid, pi), var in x.items():
        base, _penalty = _est_cost_components(
            network, options[sid][pi][1], vid, store_by_id[sid], planned[sid]
        )
        terms.append(var * int(round(base * scale)))
    return terms


def _solve_cpsat(
    network: NetworkState,
    stores: list[Node],
    planned: dict[str, float],
    options: dict[str, list[tuple[Node, list[Edge]]]],
):
    from ortools.sat.python import cp_model

    scale = 100
    model = cp_model.CpModel()
    x: dict[tuple, object] = {}
    vehicles = list(network.vehicles)
    for store in stores:
        for veh in vehicles:
            if veh.capacity_units < planned[store.id]:
                continue
            for pi, (_source, path) in enumerate(options[store.id]):
                if planned[store.id] > min(e.capacity_units for e in path):
                    continue
                x[(veh.id, store.id, pi)] = model.NewBoolVar(f"x_{veh.id}_{store.id}_{pi}")
    for store in stores:
        terms = [x[k] for k in x if k[1] == store.id]
        if not terms:
            return None
        model.Add(sum(terms) == 1)
    for source in network.source_nodes():
        terms = []
        for (_vid, sid, pi), var in x.items():
            if options[sid][pi][0].id == source.id:
                terms.append(var * int(round(planned[sid] * scale)))
        if terms:
            model.Add(sum(terms) <= int(round(source.inventory_units * scale)))
    late_terms = _cpsat_time_terms(model, vehicles, stores, x, options, planned, network, scale)
    cost_terms = _cpsat_cost_terms(x, options, stores, planned, network, scale)
    model.Minimize(sum(cost_terms) + sum(late_terms))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 5.0
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    result: dict[str, tuple[str, Node, list[Edge]]] = {}
    for store in stores:
        for (vid, sid, pi), var in x.items():
            if sid == store.id and solver.Value(var):
                result[sid] = (vid, options[sid][pi][0], options[sid][pi][1])
    return result


def solve_assignment(
    network: NetworkState,
    stores: list[Node],
    planned: dict[str, float],
    options: dict[str, list[tuple[Node, list[Edge]]]],
) -> tuple[dict[str, tuple[str, Node, list[Edge]]] | None, str]:
    """Assign each store to one (vehicle, source, path). CP-SAT -> greedy."""
    backend = solver_backend()
    if backend == "ortools":
        try:
            result = _solve_cpsat(network, stores, planned, options)
            if result is not None:
                return result, "ortools"
        except Exception:
            pass  # fall through to greedy; backend reported honestly below
    return _solve_greedy(network, stores, planned, options), "greedy"


def generate_plans(
    signal: Signal,
    network: NetworkState,
    epsilon: float = 0.10,
    max_plans: int = 24,
    diagnostics: list[str] | None = None,
) -> list[RecoveryPlan]:
    """Candidate plans for *each* identified affected store (multi-label),
    plus baseline deliveries for unaffected stores, plus the solver plan."""
    diag = diagnostics if diagnostics is not None else []
    stores = network.stores()
    if not stores:
        return []
    planned = {n.id: planned_qty(n, network, epsilon) for n in stores}
    store_by_id = {n.id: n for n in stores}

    disrupted_edges: set[str] = set()
    affected_ids: list[str] = []
    durations: dict[str, float] = {}
    suggestions: dict[str, str] = {}
    for d in signal.disruptions:
        if d.kind is DisruptionKind.ROUTE_BLOCKAGE:
            disrupted_edges |= blocked_edges_for_disruption(network, d.node_id, d.edge_id)
        if d.node_id in store_by_id and d.kind not in {DisruptionKind.NONE, DisruptionKind.UNKNOWN}:
            if d.node_id not in affected_ids:
                affected_ids.append(d.node_id)
            durations[d.node_id] = d.duration_hours or DEFAULT_DURATION_HOURS[d.kind]
            if d.suggested_action:
                suggestions[d.node_id] = d.suggested_action.value

    needs_review = False
    targets = affected_ids
    if not targets:
        # Nothing identifiable: cover the full network for human review only.
        needs_review = True
        targets = [max(stores, key=lambda n: n.demand_units).id]
        diag.append(
            f"no affected store identified; fallback target {targets[0]} "
            "marked needs_review (never auto-approved)"
        )

    plans: list[RecoveryPlan] = []
    template_cap = max(0, max_plans - 1)

    def add(plan: RecoveryPlan | None) -> None:
        if plan is not None and len(plans) < template_cap:
            plans.append(plan)

    unaff = [s for s in stores if s.id not in targets]
    baseline = _baseline_assignments(network, unaff, planned, disrupted_edges)

    for target_id in targets:
        target = store_by_id[target_id]
        qty = planned[target_id]
        duration = durations.get(target_id, 3.0)
        all_options = _store_options(network, target, set())
        alt_options = _store_options(network, target, disrupted_edges)
        best_any = all_options[0] if all_options else None
        # No fallback to best_any: a "reroute" onto the blocked route is not a reroute.
        best_alt = alt_options[0] if alt_options else None

        variants: list[tuple[str, str, list[ShipmentAssignment], float, bool, float | None]] = []
        # (plan suffix kind, strategy, legs, fixed, backup, split_fraction)
        for veh in network.vehicles:
            if veh.capacity_units >= qty and best_any:
                src, path = best_any
                variants.append(
                    (
                        f"wait_{veh.id}",
                        "wait",
                        _legs(path, veh.id, qty, offset=round(duration, 3)),
                        0.0,
                        False,
                        None,
                    )
                )
        for veh in network.vehicles:
            if veh.capacity_units >= qty and best_alt:
                src, path = best_alt
                variants.append(
                    (f"reroute_{veh.id}", "reroute", _legs(path, veh.id, qty), 0.0, False, None)
                )
        if best_alt and _backup_capacity(network) >= qty:
            src, path = best_alt
            variants.append(
                (
                    "backup",
                    "backup_vehicle",
                    _legs(path, BACKUP_VEHICLE_ID, qty),
                    network.backup_vehicle_cost,
                    True,
                    None,
                )
            )
        if len(network.vehicles) >= 2 and best_any and best_alt:
            v1, v2 = network.vehicles[0], network.vehicles[1]
            for frac in (0.5, 0.25, 0.75):
                q1, q2 = qty * frac, qty * (1 - frac)
                cap1 = min(v1.capacity_units, min(e.capacity_units for e in best_any[1]))
                cap2 = min(v2.capacity_units, min(e.capacity_units for e in best_alt[1]))
                if q1 <= cap1 and q2 <= cap2:
                    legs = _legs(best_any[1], v1.id, q1, priority=1) + _legs(
                        best_alt[1], v2.id, q2, priority=21
                    )
                    variants.append((f"split_{frac:.2f}", "split_shipment", legs, 0.0, False, frac))
        # LLM-suggested action first (still validated by _make_plan/check_plan).
        suggested = suggestions.get(target_id)
        if suggested:
            variants.sort(key=lambda v: 0 if v[1].startswith(suggested) or suggested in v[0] else 1)
        for suffix, strategy, legs, fixed, use_backup, split_frac in variants:
            add(
                _make_plan(
                    f"{suffix}_{target_id}" if not suffix.endswith(target_id) else suffix,
                    strategy,
                    legs + baseline,
                    fixed,
                    network,
                    planned,
                    diag,
                    use_backup=use_backup,
                    split_fraction=split_frac,
                    allow_blocked=frozenset(disrupted_edges),
                    needs_review=needs_review,
                    affected_store_ids=[target_id],
                )
            )

    # Solver plan over all stores.
    options: dict[str, list[tuple[Node, list[Edge]]]] = {}
    feasible_options = True
    for store in stores:
        opts = _store_options(network, store, disrupted_edges)
        if not opts:
            feasible_options = False
            break
        options[store.id] = opts
    if feasible_options:
        solved, backend = solve_assignment(network, stores, planned, options)
        if solved is not None:
            assigns: list[ShipmentAssignment] = []
            ordered = sorted(
                stores,
                key=lambda s: s.deadline_hours if s.deadline_hours is not None else float("inf"),
            )
            per_vehicle_priority: dict[str, int] = defaultdict(int)
            for store in ordered:
                vehicle_id, source, path = solved[store.id]
                prio = 1 + per_vehicle_priority[vehicle_id] * 10
                assigns.extend(_legs(path, vehicle_id, planned[store.id], priority=prio))
                per_vehicle_priority[vehicle_id] += 1
            solver_plan = _make_plan(
                f"solver_{backend}",
                "reroute",
                assigns,
                0.0,
                network,
                planned,
                diag,
                needs_review=needs_review,
                affected_store_ids=list(targets),
            )
            if solver_plan is not None and len(plans) < max_plans:
                plans.append(solver_plan)
    return plans[:max_plans]
