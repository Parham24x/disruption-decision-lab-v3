"""Deterministic, pre-registered risk policy gate.

The policy is a committed configuration file (``examples/policy.json``),
chosen *before* benchmarking — not tuned to make a benchmark pass. The
chance constraint ``P(service < target) <= epsilon`` is satisfiable because
the planner sizes quantities with a safety factor derived from the same
epsilon and the demand distribution.

Authority order (never reversed):
1. Mandatory-review rules (unverifiable extraction, unknown disruption,
   missing affected node, low extraction confidence).
2. Hard policy constraints on simulated plan metrics.
3. Decision-model score: advisory only. It may *escalate* a passing plan to
   human review; it can never approve a failing plan or override BLOCK.
"""

import json
from pathlib import Path

from pydantic import BaseModel, Field

from disruption_lab.models import (
    DisruptionKind,
    GateDecision,
    GateOutcome,
    PlanEvaluation,
    RecoveryPlan,
    Signal,
    VerificationResult,
)
from disruption_lab.pareto import SelectionWeights, derive_selection_weights, selection_score


class Policy(BaseModel):
    # Pre-registered defaults with rationale in docs/workflow.md.
    min_extraction_confidence: float = Field(default=0.55, ge=0.0, le=1.0)
    max_tail_risk: float = Field(default=0.20, ge=0.0, le=1.0)
    min_service_level: float = Field(default=0.85, ge=0.0, le=1.0)
    service_target: float = Field(default=0.95, ge=0.0, le=1.0)
    max_shortfall_prob: float = Field(default=0.10, ge=0.0, le=1.0)
    max_cvar95_delay_hours: float = Field(default=4.0, ge=0.0)
    max_fixed_cost: float = Field(default=600.0, ge=0.0)
    max_unmet_demand_units: float | None = Field(default=None, ge=0.0)
    # Decision-model abstention: at/above this unsafe-probability a passing
    # plan is still escalated to a human.
    decision_abstain_probability: float = Field(default=0.70, ge=0.0, le=1.0)
    # Preference parameters for derived selection weights (stated, not fitted).
    tail_risk_aversion: float = Field(default=0.3, ge=0.0)
    sla_breach_cost: float = Field(default=200.0, ge=0.0)


DEFAULT_POLICY = Policy()


def load_policy(path: str | Path | None) -> Policy:
    if path is None:
        return Policy()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Policy.model_validate(data)


def _violations(plan: RecoveryPlan, ev: PlanEvaluation, policy: Policy) -> list[str]:
    out: list[str] = []
    if ev.tail_risk_probability > policy.max_tail_risk:
        out.append(
            f"tail risk {ev.tail_risk_probability:.2f} exceeds budget {policy.max_tail_risk:.2f}"
        )
    if ev.service_level < policy.min_service_level:
        out.append(
            f"service level {ev.service_level:.2f} below minimum {policy.min_service_level:.2f}"
        )
    if ev.service_level_shortfall_prob > policy.max_shortfall_prob:
        out.append(
            f"service shortfall prob {ev.service_level_shortfall_prob:.2f} exceeds "
            f"chance-constraint budget {policy.max_shortfall_prob:.2f}"
        )
    if ev.cvar95_delay_hours > policy.max_cvar95_delay_hours:
        out.append(
            f"CVaR95 delay {ev.cvar95_delay_hours:.2f}h exceeds budget "
            f"{policy.max_cvar95_delay_hours:.2f}h"
        )
    if plan.fixed_cost > policy.max_fixed_cost:
        out.append(f"fixed cost {plan.fixed_cost:.1f} exceeds budget {policy.max_fixed_cost:.1f}")
    if (
        policy.max_unmet_demand_units is not None
        and ev.unmet_demand_units > policy.max_unmet_demand_units
    ):
        out.append(
            f"unmet demand {ev.unmet_demand_units:.1f} units exceeds budget "
            f"{policy.max_unmet_demand_units:.1f}"
        )
    if plan.needs_review:
        out.append("plan targets a fallback store (affected node unidentified)")
    return out


def _is_severe(ev: PlanEvaluation) -> bool:
    return ev.service_level < 0.5 or ev.tail_risk_probability > 0.9


def evaluate_gate(
    signal: Signal,
    verification: VerificationResult,
    plans: list[RecoveryPlan],
    evaluations: list[PlanEvaluation],
    policy: Policy | None = None,
    weights: SelectionWeights | None = None,
) -> GateDecision:
    pol = policy or DEFAULT_POLICY
    budget_dict = {k: float(v) for k, v in pol.model_dump().items() if v is not None}

    feasible = [p for p in plans if p.feasible]
    if not feasible:
        return GateDecision(
            outcome=GateOutcome.BLOCK,
            selected_plan_id=None,
            reasons=["no feasible plan exists; execution is blocked"],
            risk_budget=budget_dict,
            evaluated_plan_ids=[],
        )
    eval_by_id = {e.plan_id: e for e in evaluations}
    scored = [
        (p, eval_by_id[p.plan_id], _violations(p, eval_by_id[p.plan_id], pol))
        for p in feasible
        if p.plan_id in eval_by_id
    ]
    if not scored:
        return GateDecision(
            outcome=GateOutcome.BLOCK,
            selected_plan_id=None,
            reasons=["no feasible plan has a simulation evaluation; execution is blocked"],
            risk_budget=budget_dict,
            evaluated_plan_ids=[],
        )
    evaluated_ids = [p.plan_id for p, _, _ in scored]

    mandatory: list[str] = []
    if signal.abstain:
        mandatory.append("extractor abstained; human review required")
    if verification.needs_review:
        mandatory.extend(verification.reasons or ["extraction failed verification"])
    for d in signal.disruptions:
        if d.kind is DisruptionKind.UNKNOWN and d.probability >= 0.40:
            mandatory.append("disruption type is unknown; human review required")
        if (
            d.kind not in {DisruptionKind.NONE, DisruptionKind.UNKNOWN}
            and d.node_id is None
            and d.edge_id is None
        ):
            mandatory.append(
                f"{d.kind.value} disruption has no identified node/edge; "
                "human must identify the affected location"
            )

    passing = [(p, e) for p, e, v in scored if not v]
    if passing:
        pareto_passing = [(p, e) for p, e in passing if e.pareto_optimal]
        candidates = pareto_passing or passing
        plan, ev = min(candidates, key=lambda pe: selection_score(pe[1], weights))
        reasons = [
            f"selected plan {plan.plan_id} passes all policy constraints "
            f"(tail risk {ev.tail_risk_probability:.2f} <= {pol.max_tail_risk:.2f}, "
            f"service {ev.service_level:.2f} >= {pol.min_service_level:.2f}, "
            f"shortfall {ev.service_level_shortfall_prob:.2f} <= {pol.max_shortfall_prob:.2f}, "
            f"CVaR95 {ev.cvar95_delay_hours:.2f}h <= {pol.max_cvar95_delay_hours:.2f}h)",
            f"selection score {selection_score(ev, weights):.1f} is lowest among passing "
            f"{'Pareto ' if pareto_passing else ''}plans",
        ]
        if ev.decision_unsafe_probability is not None:
            reasons.append(
                f"decision-model unsafe probability {ev.decision_unsafe_probability:.2f}"
            )
        escalate_reasons = list(mandatory)
        if verification.extraction_confidence < pol.min_extraction_confidence:
            escalate_reasons.append(
                f"extraction confidence {verification.extraction_confidence:.2f} "
                f"below threshold {pol.min_extraction_confidence:.2f}"
            )
        if (
            ev.decision_unsafe_probability is not None
            and ev.decision_unsafe_probability >= pol.decision_abstain_probability
        ):
            escalate_reasons.append(
                "decision model abstains (unsafe probability above policy threshold); "
                "human review required"
            )
        if escalate_reasons:
            return GateDecision(
                outcome=GateOutcome.HUMAN_REVIEW,
                selected_plan_id=plan.plan_id,
                reasons=reasons + escalate_reasons,
                risk_budget=budget_dict,
                evaluated_plan_ids=evaluated_ids,
            )
        reasons.append(
            f"extraction confidence {verification.extraction_confidence:.2f} "
            f">= threshold {pol.min_extraction_confidence:.2f}"
        )
        return GateDecision(
            outcome=GateOutcome.AUTO_APPROVE,
            selected_plan_id=plan.plan_id,
            reasons=reasons,
            risk_budget=budget_dict,
            evaluated_plan_ids=evaluated_ids,
        )

    non_severe = [(p, e, v) for p, e, v in scored if not _is_severe(e)]
    if not non_severe:
        return GateDecision(
            outcome=GateOutcome.BLOCK,
            selected_plan_id=None,
            reasons=[
                "every feasible plan violates a severe safety constraint "
                "(service level < 0.50 or tail risk > 0.90); execution is blocked",
                *mandatory,
            ],
            risk_budget=budget_dict,
            evaluated_plan_ids=evaluated_ids,
        )
    # Least-bad = fewest violated constraints first, then lowest score.
    plan, ev, violations = min(
        non_severe, key=lambda pev: (len(pev[2]), selection_score(pev[1], weights))
    )
    return GateDecision(
        outcome=GateOutcome.HUMAN_REVIEW,
        selected_plan_id=plan.plan_id,
        reasons=[
            "no plan passes all policy constraints",
            f"least-bad feasible plan is {plan.plan_id} (score {selection_score(ev, weights):.1f})",
            *violations,
            *mandatory,
            "human approval required before execution",
        ],
        risk_budget=budget_dict,
        evaluated_plan_ids=evaluated_ids,
    )


__all__ = [
    "DEFAULT_POLICY",
    "Policy",
    "derive_selection_weights",
    "evaluate_gate",
    "load_policy",
]
