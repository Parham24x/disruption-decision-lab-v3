"""Pareto marking and the (policy-derived) selection score."""

from dataclasses import dataclass

from disruption_lab.models import NetworkState, PlanEvaluation


@dataclass(frozen=True)
class SelectionWeights:
    w_cvar: float = 25.0
    w_tail: float = 200.0
    w_shortfall: float = 0.0


def derive_selection_weights(
    network: NetworkState, *, sla_breach_cost: float = 200.0, tail_risk_aversion: float = 0.3
) -> SelectionWeights:
    """Derive weights from network economics.

    ``w_cvar = mean_store_demand * delay_penalty * tail_risk_aversion`` —
    the shadow cost of one hour of tail delay for an average store, scaled
    by a policy-chosen risk-aversion factor (a stated preference, recorded
    in the policy file, not presented as a measurement). ``w_tail`` is the
    policy's stated SLA-breach cost.
    """
    demands = [n.demand_units for n in network.nodes if n.kind == "store"]
    mean_demand = sum(demands) / len(demands) if demands else 0.0
    w_cvar = round(mean_demand * network.delay_penalty_per_unit_hour * tail_risk_aversion, 2)
    return SelectionWeights(w_cvar=w_cvar, w_tail=float(sla_breach_cost))


def selection_score(ev: PlanEvaluation, weights: SelectionWeights | None = None) -> float:
    w = weights or SelectionWeights()
    return (
        ev.mean_cost
        + w.w_cvar * ev.cvar95_delay_hours
        + w.w_tail * ev.tail_risk_probability
        + w.w_shortfall * ev.service_level_shortfall_prob
    )


def _dominates(a: PlanEvaluation, b: PlanEvaluation) -> bool:
    no_worse = (
        a.mean_cost <= b.mean_cost
        and a.cvar95_delay_hours <= b.cvar95_delay_hours
        and a.tail_risk_probability <= b.tail_risk_probability
        and a.unmet_demand_units <= b.unmet_demand_units
        and a.service_level >= b.service_level
    )
    strictly_better = (
        a.mean_cost < b.mean_cost
        or a.cvar95_delay_hours < b.cvar95_delay_hours
        or a.tail_risk_probability < b.tail_risk_probability
        or a.unmet_demand_units < b.unmet_demand_units
        or a.service_level > b.service_level
    )
    return no_worse and strictly_better


def mark_pareto(evaluations: list[PlanEvaluation]) -> list[PlanEvaluation]:
    marked: list[PlanEvaluation] = []
    for candidate in evaluations:
        dominated = any(
            _dominates(other, candidate) for other in evaluations if other is not candidate
        )
        marked.append(candidate.model_copy(update={"pareto_optimal": not dominated}))
    return marked
