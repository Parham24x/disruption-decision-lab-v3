"""CLI: demo (agentic run), parse, benchmark, sensitivity, doctor."""

import argparse
import json
from pathlib import Path

from disruption_lab.gate import load_policy
from disruption_lab.llm import FakeProvider, RuleFallbackProvider, provider_from_env
from disruption_lab.models import NetworkState, Signal

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_network(path: str) -> NetworkState:
    return NetworkState.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


def _make_provider(kind: str, fake_json: str | None):
    if kind == "rules":
        return RuleFallbackProvider()
    if kind == "fake":
        if not fake_json:
            raise SystemExit("--provider fake requires --fake-json PATH")
        signal = Signal.model_validate(json.loads(Path(fake_json).read_text(encoding="utf-8")))
        return FakeProvider(lambda _msg, s=signal: s.model_copy(deep=True))
    return provider_from_env()


def _cmd_demo(args: argparse.Namespace) -> int:
    from disruption_lab.agent import DisruptionAgent

    message = (
        Path(args.message_file).read_text(encoding="utf-8").strip()
        if args.message_file
        else args.message
    )
    if not message:
        raise SystemExit("demo requires --message-file or --message")
    network = _load_network(args.network)
    policy = load_policy(args.policy) if args.policy else None
    agent = DisruptionAgent(provider=_make_provider(args.provider, args.fake_json), policy=policy)
    result = agent.run(
        message,
        network,
        reps=args.reps,
        seed=args.seed,
        interactive=args.interactive,
        feedback_path=args.feedback_file,
        audit_path=args.audit_file,
    )
    if result.interrupt_payload is not None:
        print("HUMAN REVIEW REQUIRED:", json.dumps(result.interrupt_payload, ensure_ascii=False))
        print("Gate reasons:")
        for reason in result.interrupt_payload.get("reasons", []):
            print(f"  - {reason}")
        choice = input("Decision [approve|reject|override]: ").strip().lower()
        override_id = None
        if choice == "override":
            override_id = input("Override plan id: ").strip()
        result = agent.resume(
            {"decision": choice or "reject", "override_plan_id": override_id},
            audit_path=args.audit_file,
        )
    if args.format == "json":
        print(json.dumps(result.to_demo_dict(), ensure_ascii=False, indent=2))
    else:
        print(format_summary(result))
    return 0


def format_summary(result) -> str:
    """Operator-readable demo summary. Pure formatting over AgentResult —
    no recomputation, so numbers are identical to the JSON output."""
    from disruption_lab.pareto import selection_score

    lines: list[str] = []
    lines.append("== Disruption extracted ==")
    if result.signal.abstain or not result.signal.disruptions:
        lines.append("  (extractor abstained — human review required)")
    for d in result.signal.disruptions:
        where = d.edge_id or d.node_id or "location unknown"
        dur = f"{d.duration_hours:g}h" if d.duration_hours is not None else "duration?"
        lines.append(
            f"  - {d.kind.value} @ {where} (vehicle {d.vehicle_id or '-'}, "
            f"{dur}, p={d.probability:.2f})"
        )
    v = result.verification
    lines.append(
        f"Verification: {'OK' if v.ok else 'NEEDS REVIEW'} "
        f"(confidence {v.extraction_confidence:.2f}, dropped {v.dropped_count})"
    )
    for reason in v.reasons:
        lines.append(f"  ! {reason}")

    lines.append("")
    lines.append("== Best plans (by selection score) ==")
    lines.append("  plan              cost    CVaR95   service  shortfall  pareto")
    ranked = sorted(result.evaluations, key=selection_score)[:5]
    for ev in ranked:
        mark = "*" if ev.pareto_optimal else " "
        lines.append(
            f"  {ev.plan_id:<17} {ev.mean_cost:7.1f}  {ev.cvar95_delay_hours:5.2f}h"
            f"  {ev.service_level:.3f}   {ev.service_level_shortfall_prob:.3f}    {mark}"
        )

    lines.append("")
    if result.gate is not None:
        lines.append(
            f"Gate: {result.gate.outcome.value}"
            + (f"  ->  {result.gate.selected_plan_id}" if result.gate.selected_plan_id else "")
        )
        for reason in result.gate.reasons:
            lines.append(f"  - {reason}")
    lines.append(f"Status: {result.status}   Provider: {result.provider_name}")
    if result.explanation:
        lines.append("")
        lines.append("== Explanation ==")
        lines.append(result.explanation)
    lines.append("")
    lines.append("Trace: " + " -> ".join(str(t.get("step")) for t in result.trace))
    return "\n".join(lines)


def _cmd_parse(args: argparse.Namespace) -> int:
    from disruption_lab.verification import verify_signal

    message = (
        Path(args.message_file).read_text(encoding="utf-8").strip()
        if args.message_file
        else args.message
    )
    network = _load_network(args.network)
    provider = _make_provider(args.provider, args.fake_json)
    signal = provider.extract(message, network)
    cleaned, verification = verify_signal(signal, network)
    print(
        json.dumps(
            {
                "signal": cleaned.model_dump(mode="json"),
                "verification": verification.model_dump(mode="json"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from disruption_lab.benchmark import run_benchmark

    provider = _make_provider(args.provider, args.fake_json)
    summary = run_benchmark(
        scenarios=args.scenarios,
        reps=args.reps,
        seed=args.seed,
        out_dir=args.out_dir,
        provider=provider,
        policy_path=args.policy,
    )
    print(json.dumps(summary["arms"], ensure_ascii=False, indent=2))
    return 0


def _cmd_sensitivity(args: argparse.Namespace) -> int:
    from disruption_lab.agent import run_agent
    from disruption_lab.pareto import SelectionWeights, selection_score

    message = Path(args.message_file).read_text(encoding="utf-8").strip()
    network = _load_network(args.network)
    result = run_agent(
        message,
        network,
        provider=_make_provider(args.provider, args.fake_json),
        reps=args.reps,
        seed=args.seed,
    )
    rows = []
    for w_cvar in (0, 10, 25, 50, 100):
        for w_tail in (0, 100, 200, 400):
            w = SelectionWeights(w_cvar=float(w_cvar), w_tail=float(w_tail))
            best = min(result.evaluations, key=lambda e: selection_score(e, w))
            rows.append(
                {
                    "w_cvar": w_cvar,
                    "w_tail": w_tail,
                    "selected_plan": best.plan_id,
                    "score": round(selection_score(best, w), 2),
                }
            )
    print(
        json.dumps(
            {"gate_selected": result.gate.selected_plan_id if result.gate else None, "rows": rows},
            indent=2,
        )
    )
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    import importlib.util

    checks = {}
    for mod in ("langgraph", "langchain_core", "ortools", "httpx", "langchain_openai", "simpy"):
        checks[mod] = importlib.util.find_spec(mod) is not None
    from disruption_lab.planner import solver_backend

    provider = provider_from_env()
    report = {
        "modules": checks,
        "solver_backend": solver_backend(),
        "extraction_provider": provider.name,
        "llm_model_configured": bool(__import__("os").environ.get("DISRUPTION_LAB_LLM_MODEL")),
        "decision_provider": __import__(
            "disruption_lab.decision", fromlist=["decision_provider_from_env"]
        )
        .decision_provider_from_env()
        .name,
        "offline_ready": True,
        "note": "With no LLM env configured the rule fallback runs fully offline.",
    }
    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="disruption-lab")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p):
        p.add_argument("--network", default=str(_REPO_ROOT / "examples" / "network.json"))
        p.add_argument("--policy", default=None)
        p.add_argument("--provider", choices=["auto", "rules", "fake"], default="auto")
        p.add_argument("--fake-json", default=None)
        p.add_argument("--message")
        p.add_argument("--message-file")

    demo = sub.add_parser("demo", help="Run the agentic workflow on one message")
    add_common(demo)
    demo.add_argument("--reps", type=int, default=300)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument(
        "--interactive", action="store_true", help="pause at the human-review interrupt"
    )
    demo.add_argument("--feedback-file", default=None)
    demo.add_argument("--audit-file", default=None)
    demo.add_argument(
        "--format",
        choices=["summary", "json"],
        default="summary",
        help="summary = operator-readable card; json = full machine-readable payload",
    )
    demo.set_defaults(func=_cmd_demo)

    parse = sub.add_parser("parse", help="Extract + verify only")
    add_common(parse)
    parse.set_defaults(func=_cmd_parse)

    bench = sub.add_parser("benchmark", help="Run the synthetic benchmark (pre-registered policy)")
    bench.add_argument("--scenarios", type=int, default=60)
    bench.add_argument("--reps", type=int, default=200)
    bench.add_argument("--seed", type=int, default=123)
    bench.add_argument("--out-dir", default=str(_REPO_ROOT / "results"))
    bench.add_argument("--policy", default=str(_REPO_ROOT / "examples" / "policy.json"))
    bench.add_argument("--provider", choices=["auto", "rules", "fake"], default="rules")
    bench.add_argument("--fake-json", default=None)
    bench.set_defaults(func=_cmd_benchmark)

    sens = sub.add_parser("sensitivity", help="Selection-weight sensitivity on the demo")
    add_common(sens)
    sens.add_argument("--reps", type=int, default=300)
    sens.add_argument("--seed", type=int, default=42)
    sens.set_defaults(func=_cmd_sensitivity)

    doctor = sub.add_parser("doctor", help="Environment/provider readiness check")
    doctor.set_defaults(func=_cmd_doctor)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
