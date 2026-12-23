"""Domain models for Disruption Agentic Lab (v3).

Key change from v2: a signal is a *list* of disruptions (multi-label), each
with its own presence probability and a verbatim evidence quote. The
extractor never guesses a node: unknown ids stay ``None`` and are escalated.
"""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, model_validator

BACKUP_VEHICLE_ID = "BACKUP"


class DisruptionKind(StrEnum):
    ROUTE_BLOCKAGE = "route_blockage"
    VEHICLE_BREAKDOWN = "vehicle_breakdown"
    DEMAND_SURGE = "demand_surge"
    SUPPLIER_DELAY = "supplier_delay"
    NONE = "none"
    UNKNOWN = "unknown"


class SuggestedAction(StrEnum):
    WAIT = "wait"
    REROUTE = "reroute"
    BACKUP = "backup"
    SPLIT = "split"


class ExtractedDisruption(BaseModel):
    """One disruption hypothesised to be present in the message."""

    kind: DisruptionKind
    node_id: str | None = None
    edge_id: str | None = None
    vehicle_id: str | None = None
    duration_hours: float | None = Field(default=None, ge=0.0)
    severity: float | None = Field(default=None, ge=0.0, le=1.0)
    # Probability that this disruption is actually present. Used by the
    # scenario sampler as an activation probability (multi-label), not as a
    # single-label distribution over kinds.
    probability: float = Field(default=0.8, ge=0.0, le=1.0)
    # Verbatim quote from the raw message supporting this extraction.
    # The deterministic verifier rejects extractions without supporting text.
    evidence: str = ""
    suggested_action: SuggestedAction | None = None


class Signal(BaseModel):
    """Structured extraction result. ``abstain`` means: do not act on this."""

    disruptions: list[ExtractedDisruption] = Field(default_factory=list)
    raw_text: str = ""
    provider: str = "unknown"
    abstain: bool = False

    @property
    def primary_kind(self) -> DisruptionKind:
        if self.abstain or not self.disruptions:
            return DisruptionKind.UNKNOWN
        return max(self.disruptions, key=lambda d: d.probability).kind

    def of_kind(self, kind: DisruptionKind) -> list[ExtractedDisruption]:
        return [d for d in self.disruptions if d.kind is kind]


class VerificationResult(BaseModel):
    """Output of the deterministic verifier that sits between LLM and planner."""

    ok: bool = True
    needs_review: bool = False
    # True when the extraction is objectively invalid (hallucinated evidence
    # quote or invented ids) and a correction retry may fix it.
    hard_fail: bool = False
    reasons: list[str] = Field(default_factory=list)
    dropped_count: int = 0
    extraction_confidence: float = 0.0


class Node(BaseModel):
    id: str
    kind: Literal["depot", "store", "supplier", "hub"]
    inventory_units: float = Field(default=0.0, ge=0.0)
    demand_units: float = Field(default=0.0, ge=0.0)
    deadline_hours: float | None = None
    dock_capacity: int = Field(default=1, ge=1)


class Edge(BaseModel):
    id: str
    source: str
    target: str
    travel_mean_hours: float = Field(ge=0.0)
    travel_sd_hours: float = Field(ge=0.0)
    cost_per_trip: float = Field(ge=0.0)
    capacity_units: float = Field(gt=0.0)
    blocked: bool = False


class Vehicle(BaseModel):
    id: str
    home_node_id: str
    capacity_units: float = Field(gt=0.0)
    available_at_hours: float = Field(default=0.0, ge=0.0)
    cost_per_hour: float = Field(ge=0.0)


class NetworkState(BaseModel):
    nodes: list[Node]
    edges: list[Edge]
    vehicles: list[Vehicle]
    current_time_hours: float = 0.0
    backup_vehicle_cost: float = Field(ge=0.0)
    backup_callout_delay_hours: float = Field(default=1.0, ge=0.0)
    backup_unavailability_prob: float = Field(default=0.10, ge=0.0, le=1.0)
    split_handling_cost: float = Field(ge=0.0)
    delay_penalty_per_unit_hour: float = Field(ge=0.0)
    # Coefficient of variation of store demand in scenarios. Used both by the
    # scenario sampler and to derive the planned safety quantity, so the
    # chance constraint is satisfiable by construction (see planner).
    demand_cv: float = Field(default=0.15, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_graph(self) -> "NetworkState":
        node_ids = [n.id for n in self.nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("node ids must be unique")
        edge_ids = [e.id for e in self.edges]
        if len(edge_ids) != len(set(edge_ids)):
            raise ValueError("edge ids must be unique")
        vehicle_ids = [v.id for v in self.vehicles]
        if len(vehicle_ids) != len(set(vehicle_ids)):
            raise ValueError("vehicle ids must be unique")
        node_set = set(node_ids)
        for edge in self.edges:
            if edge.source not in node_set or edge.target not in node_set:
                raise ValueError(f"edge {edge.id} references an unknown node")
        for vehicle in self.vehicles:
            if vehicle.home_node_id not in node_set:
                raise ValueError(f"vehicle {vehicle.id} has an unknown home node")
        if not [n for n in self.nodes if n.kind in {"depot", "supplier"} and n.inventory_units > 0]:
            raise ValueError("network needs at least one depot/supplier with inventory")
        return self

    def node_by_id(self, node_id: str) -> Node:
        for node in self.nodes:
            if node.id == node_id:
                return node
        raise KeyError(f"unknown node: {node_id}")

    def edge_by_id(self, edge_id: str) -> Edge:
        for edge in self.edges:
            if edge.id == edge_id:
                return edge
        raise KeyError(f"unknown edge: {edge_id}")

    def vehicle_by_id(self, vehicle_id: str) -> Vehicle:
        for vehicle in self.vehicles:
            if vehicle.id == vehicle_id:
                return vehicle
        raise KeyError(f"unknown vehicle: {vehicle_id}")

    def has_node(self, node_id: str) -> bool:
        return any(n.id == node_id for n in self.nodes)

    def has_edge(self, edge_id: str) -> bool:
        return any(e.id == edge_id for e in self.edges)

    def has_vehicle(self, vehicle_id: str) -> bool:
        return any(v.id == vehicle_id for v in self.vehicles)

    def stores(self) -> list[Node]:
        return [n for n in self.nodes if n.kind == "store" and n.demand_units > 0]

    def source_nodes(self) -> list[Node]:
        return [n for n in self.nodes if n.kind in {"depot", "supplier"} and n.inventory_units > 0]

    def depot(self) -> Node:
        for node in self.nodes:
            if node.kind == "depot":
                return node
        raise ValueError("no depot in network")


class ShipmentAssignment(BaseModel):
    vehicle_id: str
    source_node_id: str
    target_node_id: str
    edge_id: str
    quantity_units: float = Field(gt=0.0)
    departure_offset_hours: float = Field(default=0.0, ge=0.0)
    priority: int = 1


class RecoveryPlan(BaseModel):
    plan_id: str
    strategy: str
    assignments: list[ShipmentAssignment]
    use_backup_vehicle: bool = False
    split_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    fixed_cost: float = Field(ge=0.0)
    feasible: bool = True
    infeasibility_reasons: list[str] = Field(default_factory=list)
    # True when the affected store could not be identified and a fallback
    # target was used for human review only. Such plans must never auto-approve.
    needs_review: bool = False
    affected_store_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_plan(self) -> "RecoveryPlan":
        if not self.feasible and not self.infeasibility_reasons:
            raise ValueError("infeasible plans must carry infeasibility_reasons")
        return self


class PlanEvaluation(BaseModel):
    plan_id: str
    reps: int = Field(ge=1)
    mean_cost: float
    cost_ci_low: float
    cost_ci_high: float
    mean_weighted_delay_hours: float = Field(ge=0.0)
    p95_delay_hours: float = Field(ge=0.0)
    cvar95_delay_hours: float = Field(ge=0.0)
    service_level: float = Field(ge=0.0, le=1.0)
    service_level_shortfall_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    tail_risk_probability: float = Field(ge=0.0, le=1.0)
    unmet_demand_units: float = Field(ge=0.0)
    pareto_optimal: bool = False
    # Filled by the decision-model provider, if configured. Advisory only:
    # it can escalate a plan to human review, never override the hard gate.
    decision_unsafe_probability: float | None = Field(default=None, ge=0.0, le=1.0)


class GateOutcome(StrEnum):
    AUTO_APPROVE = "auto_approve"
    HUMAN_REVIEW = "human_review"
    BLOCK = "block"


class GateDecision(BaseModel):
    outcome: GateOutcome
    selected_plan_id: str | None = None
    reasons: list[str] = Field(default_factory=list)
    risk_budget: dict[str, float] = Field(default_factory=dict)
    evaluated_plan_ids: list[str] = Field(default_factory=list)
