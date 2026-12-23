import json
from pathlib import Path

from disruption_lab.agent import DisruptionAgent, run_agent
from disruption_lab.llm import FakeProvider, LangChainChatProvider, RuleFallbackProvider
from disruption_lab.models import (
    DisruptionKind,
    ExtractedDisruption,
    NetworkState,
    Signal,
)

ROOT = Path(__file__).resolve().parents[1]
NETWORK = NetworkState.model_validate(
    json.loads((ROOT / "examples" / "network.json").read_text(encoding="utf-8"))
)
FA_MSG = (ROOT / "examples" / "message_fa.txt").read_text(encoding="utf-8").strip()
EN_MSG = (ROOT / "examples" / "message_en.txt").read_text(encoding="utf-8").strip()


def _route_signal(node="B", prob=0.9):
    return Signal(
        disruptions=[
            ExtractedDisruption(
                kind=DisruptionKind.ROUTE_BLOCKAGE,
                node_id=node,
                duration_hours=6.0,
                severity=0.85,
                probability=prob,
                evidence="مسدود" if node == "B" else "blocked",
                suggested_action="reroute",
            )
        ],
        provider="fake",
    )


def test_rules_parser_fa_and_en():
    provider = RuleFallbackProvider()
    fa = provider.extract(FA_MSG, NETWORK)
    assert fa.primary_kind is DisruptionKind.ROUTE_BLOCKAGE
    assert fa.disruptions[0].node_id == "B"
    assert fa.disruptions[0].duration_hours == 6.0
    en = provider.extract(EN_MSG, NETWORK)
    assert en.primary_kind is DisruptionKind.ROUTE_BLOCKAGE
    assert en.disruptions[0].node_id == "B"


def test_article_a_is_never_a_node_and_never_auto_approved():
    # v2 regression: the English article "A" was extracted as store A and the
    # resulting plan was AUTO_APPROVED. Now node must stay None -> human review.
    result = run_agent(
        "A truck broke down for 2 hours",
        NETWORK,
        provider=RuleFallbackProvider(),
        reps=60,
        seed=7,
    )
    assert result.signal.disruptions[0].node_id is None
    assert result.gate is not None
    assert result.gate.outcome.value == "human_review"
    assert result.status == "awaiting_human_review"


def test_surged_and_supplier_delayed_inflections():
    provider = RuleFallbackProvider()
    s = provider.extract("Demand at store B has surged for 3 hours", NETWORK)
    assert s.primary_kind is DisruptionKind.DEMAND_SURGE
    assert s.disruptions[0].node_id == "B"
    s = provider.extract("The supplier shipment to store B is delayed by about 4 hours", NETWORK)
    assert s.primary_kind is DisruptionKind.SUPPLIER_DELAY


def test_multi_disruption_message_rules():
    msg = (
        "The route to store B is blocked for six hours due to flooding, "
        "and vehicle V2 broke down for two hours."
    )
    s = RuleFallbackProvider().extract(msg, NETWORK)
    kinds = {d.kind for d in s.disruptions}
    assert DisruptionKind.ROUTE_BLOCKAGE in kinds
    assert DisruptionKind.VEHICLE_BREAKDOWN in kinds


def test_langgraph_self_correction_retry():
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    bad = json.dumps(
        {
            "disruptions": [
                {
                    "kind": "route_blockage",
                    "node_id": "B",
                    "edge_id": None,
                    "vehicle_id": None,
                    "duration_hours": 6,
                    "severity": 0.9,
                    "probability": 0.9,
                    "evidence": "earthquake in the area",
                    "suggested_action": "reroute",
                }
            ],
            "abstain": False,
        }
    )
    good = json.dumps(
        {
            "disruptions": [
                {
                    "kind": "route_blockage",
                    "node_id": "B",
                    "edge_id": None,
                    "vehicle_id": None,
                    "duration_hours": 6,
                    "severity": 0.85,
                    "probability": 0.9,
                    "evidence": "blocked",
                    "suggested_action": "reroute",
                }
            ],
            "abstain": False,
        }
    )
    provider = LangChainChatProvider(FakeListChatModel(responses=[bad, good]))
    result = run_agent(EN_MSG, NETWORK, provider=provider, reps=40, seed=3)
    extract_steps = [t for t in result.trace if t["step"] == "extract"]
    assert len(extract_steps) == 2  # verifier forced one correction retry
    assert result.verification.dropped_count == 0
    assert result.signal.disruptions[0].evidence == "blocked"
    assert result.gate is not None


def test_langgraph_human_interrupt_and_resume():
    agent = DisruptionAgent(provider=RuleFallbackProvider())
    first = agent.run("A truck broke down for 2 hours", NETWORK, reps=40, seed=5, interactive=True)
    assert first.interrupt_payload is not None
    assert first.interrupt_payload["gate_outcome"] == "human_review"
    assert first.status == "awaiting_human_review"
    resumed = agent.resume({"decision": "approve"})
    assert resumed.status == "approved_by_human"
    assert resumed.executed_plan_id is not None
    steps = [t["step"] for t in resumed.trace]
    assert "human" in steps and "extract" in steps and "finish" in steps


def test_end_to_end_fake_provider_trace_and_gate():
    result = run_agent(
        FA_MSG,
        NETWORK,
        provider=FakeProvider(lambda _m: _route_signal()),
        reps=120,
        seed=42,
    )
    steps = [t["step"] for t in result.trace]
    assert steps[:2] == ["extract", "verify"]
    for expected in ("plan", "simulate", "decide", "gate", "explain", "finish"):
        assert expected in steps
    assert result.gate is not None
    assert result.evaluations
    assert result.explanation  # template explanation always produced


def test_cli_summary_format_is_practical_and_faithful():
    # Default demo output is an operator-readable summary; it must carry the
    # same facts (gate outcome, selected plan, numbers) as the JSON payload.
    from disruption_lab.cli import format_summary

    result = run_agent(EN_MSG, NETWORK, provider=RuleFallbackProvider(), reps=60, seed=42)
    text = format_summary(result)
    assert "Disruption extracted" in text
    assert result.gate.selected_plan_id in text
    assert result.gate.outcome.value in text
    assert "Trace:" in text


def test_invalid_json_from_llm_abstains_not_crashes():
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    provider = LangChainChatProvider(FakeListChatModel(responses=["not json at all"]))
    signal = provider.extract(EN_MSG, NETWORK)
    assert signal.abstain is True
