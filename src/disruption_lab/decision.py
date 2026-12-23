"""Decision-model providers (advisory risk scoring).

A decision model (e.g. a Jev-style ``/decisions`` classifier service, or any
OpenAI-compatible classifier endpoint) may score how unsafe a plan looks.
It is *advisory and asymmetric*: the deterministic gate can escalate based
on it, but it can never approve a plan the policy rejects, and any provider
failure falls back to the transparent local scorer.
"""

import math
import os
from dataclasses import dataclass
from typing import Protocol

from disruption_lab.gate import Policy


@dataclass(frozen=True)
class DecisionResult:
    unsafe_probability: float
    abstain: bool
    rationale: str
    provider: str


class DecisionProvider(Protocol):
    name: str

    def score(self, features: dict[str, float]) -> DecisionResult: ...


def plan_features(ev, plan_fixed_cost: float, extraction_confidence: float) -> dict[str, float]:
    return {
        "mean_cost": float(ev.mean_cost),
        "tail_risk_probability": float(ev.tail_risk_probability),
        "cvar95_delay_hours": float(ev.cvar95_delay_hours),
        "service_level": float(ev.service_level),
        "shortfall_prob": float(ev.service_level_shortfall_prob),
        "unmet_demand_units": float(ev.unmet_demand_units),
        "fixed_cost": float(plan_fixed_cost),
        "extraction_confidence": float(extraction_confidence),
    }


class LocalDecisionScorer:
    """Transparent heuristic fallback. Documented formula, not fitted:

    ``risk_index`` is a weighted mean of metric/policy-threshold ratios;
    probability is a logistic map centred at 0.8. Abstains near the boundary
    or when extraction itself is uncertain.
    """

    name = "local_scorer"

    def __init__(self, policy: Policy | None = None):
        self.policy = policy or Policy()

    def score(self, features: dict[str, float]) -> DecisionResult:
        p = self.policy
        idx = (
            0.35 * (features["tail_risk_probability"] / max(p.max_tail_risk, 1e-9))
            + 0.30 * (features["cvar95_delay_hours"] / max(p.max_cvar95_delay_hours, 1e-9))
            + 0.35 * (features["shortfall_prob"] / max(p.max_shortfall_prob, 1e-9))
        )
        prob = 1.0 / (1.0 + math.exp(-6.0 * (idx - 0.8)))
        abstain = (0.35 < prob < 0.70) or features[
            "extraction_confidence"
        ] < p.min_extraction_confidence
        return DecisionResult(
            unsafe_probability=float(prob),
            abstain=bool(abstain),
            rationale=f"local risk index {idx:.2f} (1.0 = at policy limits)",
            provider=self.name,
        )


class HttpDecisionProvider:
    """Adapter for any decision-classifier HTTP service.

    Expects ``POST {base_url}/decisions`` with
    ``{"model": ..., "features": {...}}`` and a JSON reply containing
    ``probability`` or ``unsafe_probability`` in [0, 1]. Jev-style services
    fit this contract; anything else needs a 10-line adapter subclass.
    """

    name = "http_decision"

    def __init__(
        self,
        base_url: str,
        model: str = "",
        *,
        api_key: str | None = None,
        timeout: float = 5.0,
        transport=None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self._transport = transport

    def score(self, features: dict[str, float]) -> DecisionResult:
        import httpx

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        with httpx.Client(
            timeout=self.timeout, headers=headers, transport=self._transport
        ) as client:
            resp = client.post(
                f"{self.base_url}/decisions",
                json={"model": self.model, "features": features},
            )
            resp.raise_for_status()
            data = resp.json()
        prob = data.get("probability", data.get("unsafe_probability"))
        if prob is None or not (0.0 <= float(prob) <= 1.0):
            raise ValueError(f"decision service returned invalid probability: {data!r}")
        return DecisionResult(
            unsafe_probability=float(prob),
            abstain=False,
            rationale=str(data.get("rationale", "remote decision service")),
            provider=self.name,
        )


def decision_provider_from_env(policy: Policy | None = None) -> DecisionProvider:
    base = os.environ.get("DISRUPTION_LAB_DECISION_BASE_URL", "").strip()
    if base and "example.invalid" not in base:
        return HttpDecisionProvider(
            base_url=base,
            model=os.environ.get("DISRUPTION_LAB_DECISION_MODEL", ""),
            api_key=os.environ.get("DISRUPTION_LAB_DECISION_API_KEY") or None,
        )
    return LocalDecisionScorer(policy)


def score_with_fallback(
    provider: DecisionProvider, features: dict[str, float], policy: Policy | None = None
) -> tuple[DecisionResult, str | None]:
    """Score with a provider; on any failure use the local scorer and report it."""
    try:
        return provider.score(features), None
    except Exception as exc:  # provider down/misconfigured must never block safety
        local = LocalDecisionScorer(policy)
        return local.score(features), f"{provider.name} failed ({exc!r}); local scorer used"
