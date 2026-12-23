"""Deterministic verification of an extracted signal.

This is the guardrail between any LLM and the planner. It knows nothing
about language models; it checks, mechanically:
- every non-trivial disruption carries an evidence quote that verbatim
  (after normalisation) appears in the raw message;
- every node/edge/vehicle id exists in the network (invented ids -> retry
  signal for the extractor, then null + human review);
- confidence summary for the gate.
"""

from disruption_lab.llm import normalize_text
from disruption_lab.models import (
    DisruptionKind,
    ExtractedDisruption,
    NetworkState,
    Signal,
    VerificationResult,
)


def verify_signal(signal: Signal, network: NetworkState) -> tuple[Signal, VerificationResult]:
    reasons: list[str] = []
    hard_fail = False
    needs_review = False
    kept: list[ExtractedDisruption] = []
    dropped = 0
    norm_msg = normalize_text(signal.raw_text)
    if signal.abstain:
        needs_review = True
        reasons.append("extractor abstained")

    for d in signal.disruptions:
        ev = normalize_text(d.evidence) if d.evidence else ""
        if d.kind not in {DisruptionKind.NONE, DisruptionKind.UNKNOWN}:
            if not ev or ev not in norm_msg:
                dropped += 1
                hard_fail = True
                reasons.append(
                    f"evidence quote for {d.kind.value} not found verbatim in message "
                    f"(hallucinated extraction dropped)"
                )
                continue
        updates: dict = {}
        if d.node_id is not None and not network.has_node(d.node_id):
            hard_fail = True
            needs_review = True
            reasons.append(f"node id '{d.node_id}' not in network catalog")
            updates["node_id"] = None
        if d.edge_id is not None and not network.has_edge(d.edge_id):
            hard_fail = True
            needs_review = True
            reasons.append(f"edge id '{d.edge_id}' not in network catalog")
            updates["edge_id"] = None
        if d.vehicle_id is not None and not network.has_vehicle(d.vehicle_id):
            hard_fail = True
            needs_review = True
            reasons.append(f"vehicle id '{d.vehicle_id}' not in network catalog")
            updates["vehicle_id"] = None
        kept.append(d.model_copy(update=updates) if updates else d)

    non_none = [d for d in kept if d.kind is not DisruptionKind.NONE]
    if non_none:
        confidence = min(d.probability for d in non_none)
    elif kept:
        confidence = max(d.probability for d in kept)
    else:
        confidence = 0.0
    if signal.abstain:
        confidence = 0.0

    cleaned = signal.model_copy(update={"disruptions": kept})
    verification = VerificationResult(
        ok=not hard_fail and not signal.abstain,
        needs_review=needs_review,
        hard_fail=hard_fail,
        reasons=reasons,
        dropped_count=dropped,
        extraction_confidence=float(confidence),
    )
    return cleaned, verification
