"""Agentic disruption-response workflow built as a LangGraph state graph.

Graph (bounded autonomy by design):

    extract -> verify --(hard fail, attempts<2)--> extract   [self-correction]
                  |
                  +--> plan -> simulate -> decide -> gate
                                              |
                              gate --(block)--> finish
                              gate --(human & interactive)--> HUMAN interrupt
                              gate --(otherwise)--> explain -> finish

The LLM may extract and suggest actions and (optionally) explain. It can
never execute: candidates are generated/validated deterministically, plans
are evaluated by simulation, and the pre-registered policy gate decides.
Human review is a real LangGraph ``interrupt()``: the graph pauses, a human
decides through the CLI, and ``Command(resume=...)`` continues it.

Provider/decision/policy objects live in node closures, NOT in graph state:
LangGraph checkpoints must stay serialisable for interrupt/resume to work.
"""

import json
import uuid
from pathlib import Path
from typing import Any, TypedDict

from pydantic import BaseModel, Field

from disruption_lab.decision import (
    DecisionProvider,
    LocalDecisionScorer,
    plan_features,
    score_with_fallback,
)
from disruption_lab.feedback import (
    load_duration_observations,
    update_duration_posterior,
)
from disruption_lab.gate import Policy, evaluate_gate
from disruption_lab.llm import ExtractionProvider, provider_from_env
from disruption_lab.models import (
    GateDecision,
    GateOutcome,
    NetworkState,
    PlanEvaluation,
    RecoveryPlan,
    Signal,
    VerificationResult,
)
from disruption_lab.pareto import derive_selection_weights, mark_pareto
from disruption_lab.planner import generate_plans
from disruption_lab.scenarios import generate_scenarios
from disruption_lab.simulation import evaluate_plans
from disruption_lab.verification import verify_signal

try:
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "LangGraph is required for the agentic workflow. Install with: pip install -e ."
    ) from exc


class AgentState(TypedDict, total=False):
    message: str
    network: NetworkState
    reps: int
    seed: int
    interactive: bool
    use_llm_explanation: bool
    feedback_path: str | None
    attempts: int
    correction: str
    signal: Signal
    verification: VerificationResult
    plans: list[RecoveryPlan]
    evaluations: list[PlanEvaluation]
    gate: GateDecision
    explanation: str
    human_decision: str | None
    override_plan_id: str | None
    status: str
    executed_plan_id: str | None
    trace: list[dict]
    feedback_applied: bool


class AgentResult(BaseModel):
    signal: Signal
    verification: VerificationResult
    plans: list[RecoveryPlan] = Field(default_factory=list)
    evaluations: list[PlanEvaluation] = Field(default_factory=list)
    pareto_plan_ids: list[str] = Field(default_factory=list)
    gate: GateDecision | None = None
    status: str = ""
    executed_plan_id: str | None = None
    human_decision: str | None = None
    override_plan_id: str | None = None
    explanation: str = ""
    trace: list[dict] = Field(default_factory=list)
    provider_name: str = ""
    feedback_applied: bool = False
    interrupt_payload: dict | None = None
    reps: int = 0
    seed: int = 0

    def to_demo_dict(self) -> dict:
        return {
            "signal": self.signal.model_dump(mode="json"),
            "verification": self.verification.model_dump(mode="json"),
            "plans_evaluated": len(self.evaluations),
            "pareto_plan_ids": self.pareto_plan_ids,
            "evaluations": [e.model_dump(mode="json") for e in self.evaluations],
            "gate": self.gate.model_dump(mode="json") if self.gate else None,
            "status": self.status,
            "executed_plan_id": self.executed_plan_id,
            "explanation": self.explanation,
            "trace_steps": [t.get("step") for t in self.trace],
            "provider": self.provider_name,
            "feedback_applied": self.feedback_applied,
        }


def _trace(state: AgentState, step: str, **extra: Any) -> list[dict]:
    return list(state.get("trace", [])) + [
        {"step": step, "attempt": state.get("attempts", 0), **extra}
    ]


def _apply_feedback(signal: Signal, feedback_path: str | None) -> tuple[Signal, bool]:
    """Update durations from *realised* observations only (see feedback.py)."""
    if not feedback_path:
        return signal, False
    obs_by_kind = load_duration_observations(feedback_path)
    if not obs_by_kind:
        return signal, False
    changed = False
    new_disruptions = []
    for d in signal.disruptions:
        obs = obs_by_kind.get(d.kind.value)
        if obs and d.duration_hours:
            prior_var = (0.25 * d.duration_hours) ** 2 or 1.0
            post_mean, _ = update_duration_posterior(
                d.duration_hours, prior_var, obs, obs_var=max(1.0, prior_var)
            )
            d = d.model_copy(update={"duration_hours": max(0.0, post_mean)})
            changed = True
        new_disruptions.append(d)
    if changed:
        signal = signal.model_copy(update={"disruptions": new_disruptions})
    return signal, changed


def _route_after_verify(state: AgentState) -> str:
    verification = state.get("verification")
    if verification and verification.hard_fail and state.get("attempts", 0) < 2:
        return "extract"
    return "plan"


def _route_after_gate(state: AgentState) -> str:
    gate: GateDecision = state["gate"]
    if gate.selected_plan_id is None:
        return "finish"
    if gate.outcome is GateOutcome.HUMAN_REVIEW and state.get("interactive", False):
        return "human"
    return "explain"


def _template_explanation(state: AgentState) -> str:
    gate: GateDecision | None = state.get("gate")
    if gate is None:
        return "No gate decision was produced."
    lines = [f"Gate outcome: {gate.outcome.value}."]
    if gate.selected_plan_id:
        ev = next(
            (e for e in state.get("evaluations", []) if e.plan_id == gate.selected_plan_id),
            None,
        )
        lines.append(f"Selected plan: {gate.selected_plan_id}.")
        if ev is not None:
            lines.append(
                f"Its simulated mean cost is {ev.mean_cost:.1f}, "
                f"service level {ev.service_level:.3f}, "
                f"CVaR95 delay {ev.cvar95_delay_hours:.2f}h, "
                f"tail risk {ev.tail_risk_probability:.2f}."
            )
    lines.extend(f"- {r}" for r in gate.reasons)
    return "\n".join(lines)


def _resolve_status(state: AgentState) -> tuple[str, str | None]:
    gate: GateDecision | None = state.get("gate")
    human = state.get("human_decision")
    override_id = state.get("override_plan_id")
    feasible_ids = {p.plan_id for p in state.get("plans", []) if p.feasible}
    if human is not None and human not in {"approve", "reject", "override"}:
        raise ValueError("human decision must be approve|reject|override")
    if human == "override":
        if not override_id or override_id not in feasible_ids:
            raise ValueError("override requires a feasible override_plan_id")
        return "overridden_by_human", override_id
    if gate is None:
        return "awaiting_human_review", None
    if gate.outcome is GateOutcome.BLOCK:
        return "blocked", None
    if human == "reject":
        return "rejected_by_human", None
    if gate.outcome is GateOutcome.AUTO_APPROVE:
        return "auto_approved", gate.selected_plan_id
    if human == "approve":
        return "approved_by_human", gate.selected_plan_id
    return "awaiting_human_review", None


def build_graph(provider: ExtractionProvider, decision_provider: DecisionProvider, policy: Policy):
    """Compile the LangGraph workflow. Providers/policy live in closures."""

    def extract_node(state: AgentState) -> dict:
        signal = provider.extract(
            state["message"], state["network"], correction=state.get("correction", "")
        )
        attempts = state.get("attempts", 0) + 1
        traced = dict(state)
        traced["attempts"] = attempts
        return {
            "signal": signal,
            "attempts": attempts,
            "trace": _trace(
                traced,
                "extract",
                provider=signal.provider,
                abstain=signal.abstain,
                n_disruptions=len(signal.disruptions),
            ),
        }

    def verify_node(state: AgentState) -> dict:
        cleaned, verification = verify_signal(state["signal"], state["network"])
        cleaned, applied = _apply_feedback(cleaned, state.get("feedback_path"))
        return {
            "signal": cleaned,
            "verification": verification,
            "correction": "; ".join(verification.reasons) if verification.hard_fail else "",
            "feedback_applied": applied,
            "trace": _trace(
                state,
                "verify",
                ok=verification.ok,
                needs_review=verification.needs_review,
                hard_fail=verification.hard_fail,
                dropped=verification.dropped_count,
                confidence=round(verification.extraction_confidence, 3),
            ),
        }

    def plan_node(state: AgentState) -> dict:
        plans = generate_plans(state["signal"], state["network"], epsilon=policy.max_shortfall_prob)
        return {
            "plans": plans,
            "trace": _trace(state, "plan", n_plans=len(plans), plan_ids=[p.plan_id for p in plans]),
        }

    def simulate_node(state: AgentState) -> dict:
        scenarios = generate_scenarios(
            state["signal"], state["network"], state["reps"], state["seed"]
        )
        evaluations = mark_pareto(
            evaluate_plans(
                state["plans"], scenarios, state["network"], service_target=policy.service_target
            )
        )
        return {
            "evaluations": evaluations,
            "trace": _trace(state, "simulate", reps=state["reps"], n_evaluated=len(evaluations)),
        }

    def decide_node(state: AgentState) -> dict:
        verification: VerificationResult = state["verification"]
        plan_by_id = {p.plan_id: p for p in state["plans"]}
        new_evals: list[PlanEvaluation] = []
        notes: list[str] = []
        for ev in state["evaluations"]:
            feats = plan_features(
                ev,
                plan_by_id[ev.plan_id].fixed_cost if ev.plan_id in plan_by_id else 0.0,
                verification.extraction_confidence,
            )
            result, note = score_with_fallback(decision_provider, feats, policy)
            if note:
                notes.append(note)
            new_evals.append(
                ev.model_copy(update={"decision_unsafe_probability": result.unsafe_probability})
            )
        return {
            "evaluations": new_evals,
            "trace": _trace(state, "decide", provider=decision_provider.name, fallbacks=notes),
        }

    def gate_node(state: AgentState) -> dict:
        weights = derive_selection_weights(
            state["network"],
            sla_breach_cost=policy.sla_breach_cost,
            tail_risk_aversion=policy.tail_risk_aversion,
        )
        gate = evaluate_gate(
            state["signal"],
            state["verification"],
            state["plans"],
            state["evaluations"],
            policy=policy,
            weights=weights,
        )
        return {
            "gate": gate,
            "trace": _trace(
                state, "gate", outcome=gate.outcome.value, selected=gate.selected_plan_id
            ),
        }

    def human_node(state: AgentState) -> dict:
        gate: GateDecision = state["gate"]
        decision = interrupt(
            {
                "gate_outcome": gate.outcome.value,
                "selected_plan_id": gate.selected_plan_id,
                "reasons": gate.reasons,
            }
        )
        if not isinstance(decision, dict):
            decision = {"decision": str(decision)}
        return {
            "human_decision": decision.get("decision"),
            "override_plan_id": decision.get("override_plan_id"),
            "trace": _trace(state, "human", decision=decision.get("decision")),
        }

    def explain_node(state: AgentState) -> dict:
        text = _template_explanation(state)
        source = "template"
        if state.get("use_llm_explanation") and hasattr(provider, "complete"):
            gate = state.get("gate")
            try:
                facts = {
                    "gate": gate.model_dump(mode="json") if gate else None,
                    "evaluations": [
                        e.model_dump(mode="json") for e in state.get("evaluations", [])
                    ],
                }
                candidate = provider.complete(
                    "Explain this disruption-response decision using ONLY these facts. "
                    "Do not invent numbers.\n" + json.dumps(facts, ensure_ascii=False)
                )
                if (
                    gate is None
                    or gate.selected_plan_id is None
                    or gate.selected_plan_id in candidate
                ):
                    text, source = candidate, "llm"
            except Exception:
                pass
        return {"explanation": text, "trace": _trace(state, "explain", source=source)}

    def finish_node(state: AgentState) -> dict:
        status, executed = _resolve_status(state)
        return {
            "status": status,
            "executed_plan_id": executed,
            "trace": _trace(state, "finish", status=status, executed=executed),
        }

    graph = StateGraph(AgentState)
    graph.add_node("extract", extract_node)
    graph.add_node("verify", verify_node)
    graph.add_node("plan", plan_node)
    graph.add_node("simulate", simulate_node)
    graph.add_node("decide", decide_node)
    graph.add_node("gate", gate_node)
    graph.add_node("human", human_node)
    graph.add_node("explain", explain_node)
    graph.add_node("finish", finish_node)

    graph.add_edge(START, "extract")
    graph.add_edge("extract", "verify")
    graph.add_conditional_edges(
        "verify", _route_after_verify, {"extract": "extract", "plan": "plan"}
    )
    graph.add_edge("plan", "simulate")
    graph.add_edge("simulate", "decide")
    graph.add_edge("decide", "gate")
    graph.add_conditional_edges(
        "gate", _route_after_gate, {"finish": "finish", "human": "human", "explain": "explain"}
    )
    graph.add_edge("human", "explain")
    graph.add_edge("explain", "finish")
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=MemorySaver())


class DisruptionAgent:
    """Owns one compiled LangGraph graph; supports interrupt/resume."""

    def __init__(
        self,
        provider: ExtractionProvider | None = None,
        decision_provider: DecisionProvider | None = None,
        policy: Policy | None = None,
    ):
        self.provider = provider or provider_from_env()
        self.policy = policy or Policy()
        self.decision_provider = decision_provider or LocalDecisionScorer(self.policy)
        self.graph = build_graph(self.provider, self.decision_provider, self.policy)
        self._thread_id: str | None = None

    def _initial_state(
        self, message, network, reps, seed, interactive, use_llm_explanation, feedback_path
    ):
        return AgentState(
            message=message,
            network=network,
            reps=reps,
            seed=seed,
            interactive=interactive,
            use_llm_explanation=use_llm_explanation,
            feedback_path=str(feedback_path) if feedback_path else None,
            attempts=0,
            correction="",
            trace=[],
            feedback_applied=False,
        )

    def _to_result(self, state: dict) -> AgentResult:
        signal = state.get("signal") or Signal(abstain=True, provider=self.provider.name)
        verification = state.get("verification") or VerificationResult(
            needs_review=True,
            reasons=["graph ended before verification"],
            extraction_confidence=0.0,
        )
        evaluations = state.get("evaluations", [])
        payload = None
        interrupts = state.get("__interrupt__") or state.get("interrupts")
        if interrupts:
            first = interrupts[0]
            payload = getattr(first, "value", None) or (
                first.get("value") if isinstance(first, dict) else str(first)
            )
        return AgentResult(
            signal=signal,
            verification=verification,
            plans=state.get("plans", []),
            evaluations=evaluations,
            pareto_plan_ids=[e.plan_id for e in evaluations if e.pareto_optimal],
            gate=state.get("gate"),
            status=state.get("status", "awaiting_human_review" if payload else ""),
            executed_plan_id=state.get("executed_plan_id"),
            human_decision=state.get("human_decision"),
            override_plan_id=state.get("override_plan_id"),
            explanation=state.get("explanation", ""),
            trace=state.get("trace", []),
            provider_name=signal.provider,
            feedback_applied=bool(state.get("feedback_applied", False)),
            interrupt_payload=payload if isinstance(payload, dict) else None,
            reps=state.get("reps", 0),
            seed=state.get("seed", 0),
        )

    def run(
        self,
        message: str,
        network: NetworkState,
        reps: int = 300,
        seed: int = 42,
        *,
        interactive: bool = False,
        use_llm_explanation: bool = False,
        feedback_path: str | Path | None = None,
        audit_path: str | Path | None = None,
        thread_id: str | None = None,
    ) -> AgentResult:
        self._thread_id = thread_id or str(uuid.uuid4())
        config = {"configurable": {"thread_id": self._thread_id}}
        state = self.graph.invoke(
            self._initial_state(
                message, network, reps, seed, interactive, use_llm_explanation, feedback_path
            ),
            config=config,
        )
        result = self._to_result(state)
        self._write_audit(result, audit_path)
        return result

    def resume(self, decision: dict, audit_path: str | Path | None = None) -> AgentResult:
        if not self._thread_id:
            raise ValueError("run() must be called before resume()")
        config = {"configurable": {"thread_id": self._thread_id}}
        state = self.graph.invoke(Command(resume=decision), config=config)
        result = self._to_result(state)
        self._write_audit(result, audit_path)
        return result

    def _write_audit(self, result: AgentResult, audit_path) -> None:
        if audit_path is None:
            return
        path = Path(audit_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "status": result.status,
            "gate": result.gate.model_dump(mode="json") if result.gate else None,
            "executed_plan_id": result.executed_plan_id,
            "provider": result.provider_name,
            "trace_steps": [t.get("step") for t in result.trace],
        }
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_agent(
    message: str,
    network: NetworkState,
    provider: ExtractionProvider | None = None,
    decision_provider: DecisionProvider | None = None,
    policy: Policy | None = None,
    reps: int = 300,
    seed: int = 42,
    **kwargs,
) -> AgentResult:
    agent = DisruptionAgent(provider=provider, decision_provider=decision_provider, policy=policy)
    return agent.run(message, network, reps=reps, seed=seed, **kwargs)


def run_from_signal(
    signal: Signal,
    verification: VerificationResult,
    network: NetworkState,
    policy: Policy | None = None,
    decision_provider: DecisionProvider | None = None,
    reps: int = 300,
    seed: int = 42,
) -> AgentResult:
    """Deterministic tail (plan..gate) from an already-verified signal.
    Used by replanning; still goes through planner/simulator/gate."""
    pol = policy or Policy()
    provider = decision_provider or LocalDecisionScorer(pol)
    plans = generate_plans(signal, network, epsilon=pol.max_shortfall_prob)
    scenarios = generate_scenarios(signal, network, reps, seed)
    evaluations = mark_pareto(
        evaluate_plans(plans, scenarios, network, service_target=pol.service_target)
    )
    plan_by_id = {p.plan_id: p for p in plans}
    scored: list[PlanEvaluation] = []
    for ev in evaluations:
        feats = plan_features(
            ev,
            plan_by_id[ev.plan_id].fixed_cost if ev.plan_id in plan_by_id else 0.0,
            verification.extraction_confidence,
        )
        result, _ = score_with_fallback(provider, feats, pol)
        scored.append(
            ev.model_copy(update={"decision_unsafe_probability": result.unsafe_probability})
        )
    weights = derive_selection_weights(
        network, sla_breach_cost=pol.sla_breach_cost, tail_risk_aversion=pol.tail_risk_aversion
    )
    gate = evaluate_gate(signal, verification, plans, scored, policy=pol, weights=weights)
    return AgentResult(
        signal=signal,
        verification=verification,
        plans=plans,
        evaluations=scored,
        pareto_plan_ids=[e.plan_id for e in scored if e.pareto_optimal],
        gate=gate,
        status=(
            "auto_approved"
            if gate.outcome is GateOutcome.AUTO_APPROVE
            else "blocked"
            if gate.outcome is GateOutcome.BLOCK
            else "awaiting_human_review"
        ),
        executed_plan_id=gate.selected_plan_id
        if gate.outcome is GateOutcome.AUTO_APPROVE
        else None,
        provider_name=signal.provider,
        reps=reps,
        seed=seed,
    )
