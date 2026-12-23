"""LLM extraction providers (provider-agnostic) + offline rule fallback.

Providers return a :class:`Signal`. The agent graph treats every provider
the same: output is *never trusted* — a deterministic verifier checks
evidence quotes and id existence before anything reaches the planner.

Configuration (environment, never committed):
- ``DISRUPTION_LAB_LLM_MODEL``       e.g. a local Ollama model or a cloud model
- ``DISRUPTION_LAB_LLM_BASE_URL``    OpenAI-compatible base (default Ollama local)
- ``DISRUPTION_LAB_LLM_API_KEY``     if the endpoint needs one

With no model configured the pipeline falls back to the transparent rule
parser, so the whole system still runs fully offline.
"""

import json
import os
import re
import unicodedata
from typing import Protocol

from disruption_lab.models import (
    DisruptionKind,
    ExtractedDisruption,
    NetworkState,
    Signal,
    SuggestedAction,
)

# ---------------------------------------------------------------------------
# Text normalisation (shared by providers and the verifier)
# ---------------------------------------------------------------------------

_DIGITS = {}
for _i in range(10):
    _DIGITS[0x06F0 + _i] = str(_i)
    _DIGITS[0x0660 + _i] = str(_i)

_CHARS = {
    ord("\u064a"): "\u06cc",
    ord("\u0643"): "\u06a9",
    ord("\u0629"): "\u0647",
    ord("\u0623"): "\u0627",
    ord("\u0625"): "\u0627",
    ord("\u0622"): "\u0627",
    ord("\u0624"): "\u0648",
    ord("\u0626"): "\u06cc",
    ord("\u0649"): "\u06cc",
    ord("\u0621"): "",
    ord("\u0640"): "",
    ord("\u200c"): " ",
    ord("\u200f"): "",
    ord("\u200e"): "",
}


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_DIGITS).translate(_CHARS)
    return re.sub(r"\s+", " ", text).lower().strip()


def network_catalog(network: NetworkState) -> str:
    lines = [f"node {n.id} ({n.kind})" for n in network.nodes]
    lines += [f"edge {e.id}: {e.source}->{e.target}" for e in network.edges]
    lines += [f"vehicle {v.id}" for v in network.vehicles]
    return "\n".join(lines)


EXTRACTION_SYSTEM_PROMPT = """You extract logistics disruption reports into strict JSON.

Rules:
- Copy node/edge/vehicle ids EXACTLY from the catalog.
  If you are unsure, use null. Never invent ids.
- For every disruption, "evidence" MUST be a verbatim quote from the message.
- A message can contain several disruptions; list them all.
- "probability" is your confidence (0..1) that the disruption is really present.
- "suggested_action" is one of wait|reroute|backup|split|null.
- If nothing is specified, return {"disruptions": [], "abstain": true}.

Catalog:
{catalog}

Output ONLY JSON of the form:
{"disruptions": [{"kind":
"route_blockage|vehicle_breakdown|demand_surge|supplier_delay|none|unknown",
"node_id": null, "edge_id": null, "vehicle_id": null,
"duration_hours": null, "severity": null, "probability": 0.8,
"evidence": "verbatim quote", "suggested_action": null}], "abstain": false}"""


class ExtractionProvider(Protocol):
    name: str

    def extract(self, message: str, network: NetworkState, correction: str = "") -> Signal: ...


def _parse_signal_json(content: str, provider: str, message: str) -> Signal:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        data = json.loads(text)
        disruptions = [ExtractedDisruption.model_validate(d) for d in data.get("disruptions", [])]
        return Signal(
            disruptions=disruptions,
            raw_text=message,
            provider=provider,
            abstain=bool(data.get("abstain", False)) or not disruptions,
        )
    except Exception:
        return Signal(disruptions=[], raw_text=message, provider=provider, abstain=True)


def _content_to_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return str(content)


# ---------------------------------------------------------------------------
# LangChain chat-model provider (works with ChatOpenAI, Ollama via
# ChatOpenAI-compatible endpoint, FakeListChatModel in tests, ...)
# ---------------------------------------------------------------------------


class LangChainChatProvider:
    name = "langchain"

    def __init__(self, chat_model):
        self.chat_model = chat_model

    def _messages(self, message: str, network: NetworkState, correction: str):
        from langchain_core.messages import HumanMessage, SystemMessage

        user = message
        if correction:
            user += (
                "\n\nYour previous extraction FAILED verification for these reasons: "
                f"{correction}. Fix ALL of them: evidence must be a verbatim quote "
                "from the message and every id must exist in the catalog."
            )
        return [
            SystemMessage(
                content=EXTRACTION_SYSTEM_PROMPT.replace("{catalog}", network_catalog(network))
            ),
            HumanMessage(content=user),
        ]

    def extract(self, message: str, network: NetworkState, correction: str = "") -> Signal:
        resp = self.chat_model.invoke(self._messages(message, network, correction))
        return _parse_signal_json(_content_to_text(resp.content), self.name, message)

    def complete(self, prompt: str) -> str:
        from langchain_core.messages import HumanMessage

        resp = self.chat_model.invoke([HumanMessage(content=prompt)])
        return _content_to_text(resp.content)


# ---------------------------------------------------------------------------
# Plain HTTP OpenAI-compatible provider (no LangChain needed)
# ---------------------------------------------------------------------------


class HttpChatProvider:
    name = "http_openai_compatible"

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 30.0,
        transport=None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self._transport = transport

    def _complete(self, messages: list[dict]) -> str:
        import httpx

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        with httpx.Client(
            timeout=self.timeout, headers=headers, transport=self._transport
        ) as client:
            resp = client.post(
                f"{self.base_url}/chat/completions",
                json={"model": self.model, "temperature": 0, "messages": messages},
            )
            resp.raise_for_status()
            data = resp.json()
        return str(data["choices"][0]["message"]["content"])

    def extract(self, message: str, network: NetworkState, correction: str = "") -> Signal:
        user = message
        if correction:
            user += f"\n\nPrevious extraction failed verification: {correction}. Fix all issues."
        content = self._complete(
            [
                {
                    "role": "system",
                    "content": EXTRACTION_SYSTEM_PROMPT.replace(
                        "{catalog}", network_catalog(network)
                    ),
                },
                {"role": "user", "content": user},
            ]
        )
        return _parse_signal_json(content, self.name, message)

    def complete(self, prompt: str) -> str:
        return self._complete([{"role": "user", "content": prompt}])


class FakeProvider:
    """Deterministic provider for tests/demos: mapping or callable message->Signal."""

    name = "fake"

    def __init__(self, fn):
        self._fn = fn

    def extract(self, message: str, network: NetworkState, correction: str = "") -> Signal:
        result = self._fn(message) if callable(self._fn) else self._fn[message]
        signal = result.model_copy(deep=True)
        signal.raw_text = message
        signal.provider = self.name
        return signal


# ---------------------------------------------------------------------------
# Offline rule fallback (transparent; explicit patterns only)
# ---------------------------------------------------------------------------

_FA_LETTER = {"الف": "A", "ب": "B", "ج": "C", "د": "D", "ه": "H", "هاب": "H", "انبار": "D"}

_EN_NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}
_FA_NUMBER_WORDS = {
    "صفر": 0,
    "یک": 1,
    "دو": 2,
    "سه": 3,
    "چهار": 4,
    "پنج": 5,
    "شش": 6,
    "هفت": 7,
    "هشت": 8,
    "نه": 9,
    "ده": 10,
    "یازده": 11,
    "دوازده": 12,
}
_UNITS = {
    "minute": 1 / 60,
    "minutes": 1 / 60,
    "min": 1 / 60,
    "hour": 1.0,
    "hours": 1.0,
    "hr": 1.0,
    "hrs": 1.0,
    "day": 24.0,
    "days": 24.0,
    "دقیقه": 1 / 60,
    "ساعت": 1.0,
    "روز": 24.0,
}

# (kind, regex-or-phrase, weight) — regexes support inflections (surg\w*, delay\w*).
_EN_PATTERNS: list[tuple[DisruptionKind, str, float]] = [
    (DisruptionKind.ROUTE_BLOCKAGE, r"\bblocked\b", 1.5),
    (DisruptionKind.ROUTE_BLOCKAGE, r"\bblockage\b", 1.5),
    (DisruptionKind.ROUTE_BLOCKAGE, r"\broad closed\b", 1.6),
    (DisruptionKind.ROUTE_BLOCKAGE, r"\bflood\w*\b", 1.5),
    (DisruptionKind.ROUTE_BLOCKAGE, r"\bgridlock\b", 1.4),
    (DisruptionKind.ROUTE_BLOCKAGE, r"\bimpassable\b", 1.5),
    (DisruptionKind.ROUTE_BLOCKAGE, r"\blandslide\b", 1.5),
    (DisruptionKind.ROUTE_BLOCKAGE, r"\btraffic\b", 0.8),
    (DisruptionKind.VEHICLE_BREAKDOWN, r"\bbroke down\b", 1.6),
    (DisruptionKind.VEHICLE_BREAKDOWN, r"\bbreakdown\b", 1.5),
    (DisruptionKind.VEHICLE_BREAKDOWN, r"\bflat tire\b", 1.6),
    (DisruptionKind.VEHICLE_BREAKDOWN, r"\bpuncture\b", 1.5),
    (DisruptionKind.VEHICLE_BREAKDOWN, r"\bstalled\b", 1.2),
    (DisruptionKind.VEHICLE_BREAKDOWN, r"\bengine failure\b", 1.6),
    (DisruptionKind.VEHICLE_BREAKDOWN, r"\boverheated\b", 1.4),
    (DisruptionKind.DEMAND_SURGE, r"\bsurg\w*\b", 1.5),
    (DisruptionKind.DEMAND_SURGE, r"\bspike\b", 1.3),
    (DisruptionKind.DEMAND_SURGE, r"\bdemand (increased|surge|spike)\b", 1.5),
    (DisruptionKind.DEMAND_SURGE, r"\bpanic buying\b", 1.6),
    (DisruptionKind.DEMAND_SURGE, r"\bpeak demand\b", 1.5),
    (
        DisruptionKind.SUPPLIER_DELAY,
        r"\b(supplier|vendor|factory|customs)\b[^.]{0,40}\bdelay\w*",
        1.6,
    ),
    (
        DisruptionKind.SUPPLIER_DELAY,
        r"\bdelay\w*\b[^.]{0,40}\b(supplier|vendor|factory|customs)\b",
        1.4,
    ),
    (DisruptionKind.SUPPLIER_DELAY, r"\bsupplier is late\b", 1.6),
    (DisruptionKind.SUPPLIER_DELAY, r"\bbackorder\b", 1.4),
]
_FA_PHRASES: list[tuple[DisruptionKind, str, float]] = [
    (DisruptionKind.ROUTE_BLOCKAGE, "مسدود", 1.5),
    (DisruptionKind.ROUTE_BLOCKAGE, "بسته", 1.2),
    (DisruptionKind.ROUTE_BLOCKAGE, "انسداد", 1.5),
    (DisruptionKind.ROUTE_BLOCKAGE, "راهبندان", 1.5),
    (DisruptionKind.ROUTE_BLOCKAGE, "سیل", 1.5),
    (DisruptionKind.ROUTE_BLOCKAGE, "آبگرفتگی", 1.5),
    (DisruptionKind.ROUTE_BLOCKAGE, "ترافیک", 1.0),
    (DisruptionKind.VEHICLE_BREAKDOWN, "خراب", 1.2),
    (DisruptionKind.VEHICLE_BREAKDOWN, "پنچر", 1.6),
    (DisruptionKind.VEHICLE_BREAKDOWN, "از کار افتاده", 1.5),
    (DisruptionKind.VEHICLE_BREAKDOWN, "خاموش شده", 1.4),
    (DisruptionKind.VEHICLE_BREAKDOWN, "یدک کش", 1.3),
    (DisruptionKind.DEMAND_SURGE, "افزایش تقاضا", 1.8),
    (DisruptionKind.DEMAND_SURGE, "تقاضا زیاد", 1.5),
    (DisruptionKind.DEMAND_SURGE, "هجوم مشتری", 1.5),
    (DisruptionKind.DEMAND_SURGE, "صف طولانی", 1.3),
    (DisruptionKind.SUPPLIER_DELAY, "تاخیر تامین کننده", 1.8),
    (DisruptionKind.SUPPLIER_DELAY, "گمرک", 1.3),
    (DisruptionKind.SUPPLIER_DELAY, "دیر رسیدن محموله", 1.5),
]
_NEGATIONS = [
    "not blocked",
    "no longer blocked",
    "no blockage",
    "not closed",
    "no flooding",
    "not broken",
    "no breakdown",
    "no demand surge",
    "no supplier delay",
    "مسدود نیست",
    "بسته نیست",
    "خراب نیست",
    "پنچر نیست",
    "سیل نیست",
]
_NONE_PHRASES = [
    "no problem",
    "no disruption",
    "operating normally",
    "all clear",
    "is fine",
    "back to normal",
    "reopened",
    "resolved",
    "no longer closed",
    "مشکلی نیست",
    "اختلالی نیست",
    "همه چیز عادی",
    "وضعیت عادی",
    "باز شده",
    "رفع شده",
]
_SEVERITY_WORDS = [
    (["بحرانی", "critical", "catastrophic"], 0.95),
    (["شدید", "severe", "major", "serious"], 0.85),
    (["سنگین", "زیاد", "بالا", "heavy", "high", "significant"], 0.70),
    (["متوسط", "moderate", "medium"], 0.50),
    (["کم", "جزئی", "خفیف", "minor", "light", "low", "slight"], 0.25),
]
_SUGGESTED = {
    DisruptionKind.ROUTE_BLOCKAGE: SuggestedAction.REROUTE,
    DisruptionKind.VEHICLE_BREAKDOWN: SuggestedAction.BACKUP,
    DisruptionKind.DEMAND_SURGE: SuggestedAction.SPLIT,
    DisruptionKind.SUPPLIER_DELAY: SuggestedAction.WAIT,
}


def _spans(text: str, pattern: str, regex: bool = False) -> list[tuple[int, int]]:
    pat = pattern if regex else rf"(?<!\w){re.escape(pattern)}(?!\w)"
    return [m.span() for m in re.finditer(pat, text, flags=re.UNICODE)]


def _extract_duration(norm: str) -> float | None:
    tokens = re.findall(r"\w+(?:\.\w+)?", norm)
    words = {**_EN_NUMBER_WORDS, **_FA_NUMBER_WORDS}
    for i, tok in enumerate(tokens):
        if i + 1 >= len(tokens) or tokens[i + 1] not in _UNITS:
            continue
        try:
            value = float(tok)
        except ValueError:
            if tok in words:
                value = float(words[tok])
            else:
                continue
        return value * _UNITS[tokens[i + 1]]
    return None


def _extract_ids(norm: str, raw: str) -> tuple[str | None, str | None, str | None]:
    """Explicit patterns only. A bare single letter is NEVER a node id."""
    node = edge = vehicle = None
    m = re.search(r"\bstore\s+([A-Za-z]\d*)\b", norm) or re.search(
        r"\bnode\s+([A-Za-z]\d*)\b", norm
    )
    if m:
        node = m.group(1).upper()
    if node is None:
        m = re.search(r"(?:فروشگاه|انبار|مخزن)\s+(الف|ب|ج|د|ه|هاب)(?!\w)", norm)
        if m:
            node = _FA_LETTER.get(m.group(1))
    m = re.search(r"\b([A-Za-z]\d*)\s*[-–]\s*([A-Za-z]\d*)\b", raw)
    if m and m.group(1).upper() != m.group(2).upper():
        edge = f"{m.group(1).upper()}-{m.group(2).upper()}"
        if node is None:
            node = m.group(2).upper()
    if edge is None:
        m = re.search(r"\bfrom\s+([A-Za-z]\d*)\s+to\s+(?:store\s+)?([A-Za-z]\d*)\b", norm)
        if m:
            edge = f"{m.group(1).upper()}-{m.group(2).upper()}"
            if node is None:
                node = m.group(2).upper()
    m = re.search(r"\b(V\d+)\b", raw, flags=re.IGNORECASE)
    if m:
        vehicle = m.group(1).upper()
    if vehicle is None:
        m = re.search(r"\b(?:vehicle|truck|van)\s+(\d+)\b", norm) or re.search(
            r"(?:خودرو|ماشین|کامیون|وانت)\s+(?:شماره\s*)?(\d+)\b", norm
        )
        if m:
            vehicle = f"V{m.group(1)}"
    return node, edge, vehicle


class RuleFallbackProvider:
    """Transparent offline keyword parser. Used only when no LLM is configured."""

    name = "rules_fallback"

    def extract(self, message: str, network: NetworkState, correction: str = "") -> Signal:
        norm = normalize_text(message)
        neg_spans: list[tuple[int, int]] = []
        for phrase in _NEGATIONS:
            neg_spans.extend(_spans(norm, phrase))

        def overlaps_neg(span: tuple[int, int]) -> bool:
            return any(span[0] < n[1] and n[0] < span[1] for n in neg_spans)

        scores: dict[DisruptionKind, float] = {}
        evidence: dict[DisruptionKind, str] = {}

        def add(kind: DisruptionKind, weight: float, ev: str) -> None:
            scores[kind] = scores.get(kind, 0.0) + weight
            evidence.setdefault(kind, ev)

        for kind, pattern, weight in _EN_PATTERNS:
            for m in re.finditer(pattern, norm):
                if overlaps_neg(m.span()):
                    continue
                add(kind, weight, m.group(0))
                break
        for kind, phrase, weight in _FA_PHRASES:
            for span in _spans(norm, phrase):
                if overlaps_neg(span):
                    continue
                add(kind, weight, norm[span[0] : span[1]])
                break
        # Supplier context in Persian: supplier mentioned together with delay words.
        if "تامین کننده" in norm and ("تاخیر" in norm or "دیر" in norm):
            add(DisruptionKind.SUPPLIER_DELAY, 0.8, "تامین کننده")

        none_hit = any(_spans(norm, p) for p in _NONE_PHRASES)
        if none_hit and not scores:
            return Signal(
                disruptions=[
                    ExtractedDisruption(
                        kind=DisruptionKind.NONE,
                        probability=0.85,
                        evidence=next(p for p in _NONE_PHRASES if _spans(norm, p)),
                    )
                ],
                raw_text=message,
                provider=self.name,
            )
        if not scores:
            return Signal(disruptions=[], raw_text=message, provider=self.name, abstain=True)

        severity = 0.45
        for words, value in _SEVERITY_WORDS:
            if any(_spans(norm, w) for w in words):
                severity = max(severity, value)
        duration = _extract_duration(norm)
        node, edge, vehicle = _extract_ids(norm, message)

        disruptions: list[ExtractedDisruption] = []
        for kind, score in sorted(scores.items(), key=lambda kv: -kv[1])[:3]:
            if score < 0.8:
                continue
            prob = min(0.9, 0.55 + 0.15 * score)
            disruptions.append(
                ExtractedDisruption(
                    kind=kind,
                    node_id=node if kind is not DisruptionKind.VEHICLE_BREAKDOWN else node,
                    edge_id=edge if kind is DisruptionKind.ROUTE_BLOCKAGE else None,
                    vehicle_id=vehicle if kind is DisruptionKind.VEHICLE_BREAKDOWN else None,
                    duration_hours=duration,
                    severity=severity,
                    probability=prob,
                    evidence=evidence[kind],
                    suggested_action=_SUGGESTED.get(kind),
                )
            )
        if not disruptions:
            return Signal(disruptions=[], raw_text=message, provider=self.name, abstain=True)
        return Signal(disruptions=disruptions, raw_text=message, provider=self.name)


def provider_from_env() -> ExtractionProvider:
    model = os.environ.get("DISRUPTION_LAB_LLM_MODEL", "").strip()
    base = os.environ.get("DISRUPTION_LAB_LLM_BASE_URL", "").strip() or "http://localhost:11434/v1"
    key = os.environ.get("DISRUPTION_LAB_LLM_API_KEY", "").strip() or None
    if not model:
        return RuleFallbackProvider()
    try:
        from langchain_openai import ChatOpenAI

        chat = ChatOpenAI(model=model, base_url=base, api_key=key or "ollama", temperature=0)
        return LangChainChatProvider(chat)
    except Exception:
        return HttpChatProvider(base_url=base, model=model, api_key=key)
