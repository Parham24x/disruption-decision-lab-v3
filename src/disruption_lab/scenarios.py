"""Correlated stochastic scenario generation (multi-label).

Changes from v2:
- Each extracted disruption activates independently with its own probability,
  so *simultaneous* disruptions are modelled as co-occurring events, not as
  samples from a single-label distribution.
- Edge travel times are lognormal with the edge's own mean/SD (``travel_sd_hours``
  is finally used), plus a small shared-factor shift so bad draws co-occur.
- Store demand is lognormal with ``network.demand_cv``.
"""

from dataclasses import dataclass

import numpy as np

from disruption_lab.models import DisruptionKind, NetworkState, Signal

DEFAULT_DURATION_HOURS: dict[DisruptionKind, float] = {
    DisruptionKind.ROUTE_BLOCKAGE: 3.0,
    DisruptionKind.VEHICLE_BREAKDOWN: 4.0,
    DisruptionKind.DEMAND_SURGE: 2.0,
    DisruptionKind.SUPPLIER_DELAY: 8.0,
    DisruptionKind.UNKNOWN: 3.0,
    DisruptionKind.NONE: 0.0,
}


@dataclass(frozen=True)
class ActiveDisruption:
    kind: DisruptionKind
    node_id: str | None
    edge_id: str | None
    vehicle_id: str | None
    duration_hours: float
    severity: float


@dataclass(frozen=True)
class ScenarioDraw:
    rep_index: int
    active: tuple[ActiveDisruption, ...]
    travel_times: dict[str, float]
    demand_multipliers: dict[str, float]
    service_multiplier: float = 1.0
    secondary_disruption: bool = False
    backup_available: bool = True
    backup_delay_hours: float = 0.0

    def has_kind(self, kind: DisruptionKind) -> bool:
        return any(a.kind is kind for a in self.active)


def _lognormal(rng: np.random.Generator, mean: float, sd: float) -> float:
    if mean <= 0:
        return 0.0
    if sd <= 0:
        return float(mean)
    cv2 = (sd / mean) ** 2
    sigma2 = float(np.log1p(cv2))
    mu = float(np.log(mean) - sigma2 / 2.0)
    return float(rng.lognormal(mu, np.sqrt(sigma2)))


def generate_scenarios(
    signal: Signal, network: NetworkState, reps: int, seed: int = 42
) -> list[ScenarioDraw]:
    if reps < 1:
        raise ValueError("reps must be >= 1")
    rng = np.random.default_rng(seed)
    vehicle_ids = [v.id for v in network.vehicles]
    draws: list[ScenarioDraw] = []

    for rep in range(reps):
        shared = float(rng.standard_normal())
        active: list[ActiveDisruption] = []
        for d in signal.disruptions:
            if d.kind is DisruptionKind.NONE:
                continue
            if rng.random() >= d.probability:
                continue
            base_dur = (
                d.duration_hours if d.duration_hours is not None else DEFAULT_DURATION_HOURS[d.kind]
            )
            rel_sd = 0.5 if d.kind is DisruptionKind.UNKNOWN else 0.25
            duration = max(0.0, float(rng.normal(base_dur, rel_sd * base_dur))) if base_dur else 0.0
            severity = (
                float(np.clip(rng.normal(d.severity if d.severity is not None else 0.5, 0.1), 0, 1))
                if d.kind is not DisruptionKind.UNKNOWN
                else 0.5
            )
            vehicle_id = d.vehicle_id
            if d.kind is DisruptionKind.VEHICLE_BREAKDOWN and vehicle_id not in vehicle_ids:
                vehicle_id = str(rng.choice(vehicle_ids)) if vehicle_ids else None
            active.append(
                ActiveDisruption(
                    kind=d.kind,
                    node_id=d.node_id,
                    edge_id=d.edge_id,
                    vehicle_id=vehicle_id,
                    duration_hours=duration,
                    severity=severity,
                )
            )

        travel_times: dict[str, float] = {}
        shared_adj = float(np.exp(0.05 * shared))
        for edge in network.edges:
            t = _lognormal(rng, edge.travel_mean_hours, edge.travel_sd_hours) * shared_adj
            for a in active:
                if a.kind is DisruptionKind.ROUTE_BLOCKAGE and (
                    (a.edge_id and a.edge_id == edge.id) or (a.node_id and edge.target == a.node_id)
                ):
                    t *= 1.0 + 0.3 * a.severity
            travel_times[edge.id] = float(t)

        surge_sev = {a.node_id: a.severity for a in active if a.kind is DisruptionKind.DEMAND_SURGE}
        any_surge = any(a.kind is DisruptionKind.DEMAND_SURGE for a in active)
        demand: dict[str, float] = {}
        for node in network.nodes:
            if node.kind != "store":
                continue
            mult = _lognormal(rng, 1.0, network.demand_cv)
            if node.id in surge_sev:
                mult *= 1.0 + 0.6 * surge_sev[node.id]
            elif any_surge:
                mult *= 1.1
            demand[node.id] = float(mult)

        backup_delay = (
            max(
                0.0,
                float(
                    rng.normal(
                        network.backup_callout_delay_hours,
                        0.25 * network.backup_callout_delay_hours,
                    )
                ),
            )
            if network.backup_callout_delay_hours > 0
            else 0.0
        )
        draws.append(
            ScenarioDraw(
                rep_index=rep,
                active=tuple(active),
                travel_times=travel_times,
                demand_multipliers=demand,
                service_multiplier=float(
                    max(0.7, 1.0 + 0.08 * shared + 0.08 * rng.standard_normal())
                ),
                secondary_disruption=bool(rng.random() < 0.05),
                backup_available=bool(rng.random() >= network.backup_unavailability_prob),
                backup_delay_hours=backup_delay,
            )
        )
    return draws
