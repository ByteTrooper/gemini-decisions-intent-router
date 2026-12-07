"""Intent router for a voice agent, backed by Google's Gemini Decisions API.

Why this exists
---------------
A voice agent needs to branch on every caller turn: which handler takes this,
do we escalate, is the caller about to churn? Doing that with a generative LLM
means token-by-token decoding plus brittle JSON parsing, both of which add
latency to a live phone call.

The Decisions API (`gemini-decision-1`, v1beta) evaluates typed questions
(yes/no, choice, score) over one shared input in a single prefill pass and
returns calibrated probabilities with zero output tokens. All routing policy
stays in plain code on top of those probabilities.

Docs: https://aistudio.google.com/docs/decisions-api
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import requests

API_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
MODEL = "gemini-decision-1"

# The closed set of handlers this voice agent can route to.
INTENTS = {
    "new_booking": "Caller wants to make a new booking or purchase.",
    "modify_booking": "Change, reschedule, or update an existing booking.",
    "cancel_booking": "Cancel an existing booking, or ask about cancellation fees.",
    "billing": "Payments, refunds, invoices, overcharges, or pricing disputes.",
    "technical_support": "A product or service is not working; troubleshooting.",
    "speak_to_human": "Caller explicitly asks for a human, agent, supervisor, or manager.",
    "other": "Anything that does not fit the categories above.",
}

FRUSTRATION_LEVELS = [
    "Calm: routine, polite request.",
    "Frustrated: complaints, repeated issues, visible irritation.",
    "Furious: angry, threatening to leave, demanding immediate escalation.",
]


@dataclass
class RoutingDecision:
    intent: str
    intent_confidence: float
    intent_probabilities: dict
    p_urgent: float
    frustration: float  # expected level, 0 (calm) to 2 (furious)
    action: str  # "route:<handler>", "escalate_human", or "clarify"
    reason: str
    latency_ms: float
    input_tokens: int
    output_tokens: int = 0


class IntentRouter:
    """Routes one caller turn to a handler, escalation, or clarification."""

    def __init__(
        self,
        api_key: str,
        confidence_threshold: float = 0.6,
        escalate_urgent_p: float = 0.8,
        escalate_frustration: float = 1.5,
        timeout_s: float = 10.0,
    ):
        self.api_key = api_key
        self.confidence_threshold = confidence_threshold
        self.escalate_urgent_p = escalate_urgent_p
        self.escalate_frustration = escalate_frustration
        self.timeout_s = timeout_s

    @staticmethod
    def _questions() -> dict:
        return {
            "intent": {
                "type": "choice",
                "instructions": "What is the caller's primary intent in their latest message?",
                "criteria": dict(INTENTS),
            },
            "is_urgent": {
                "type": "noul",
                "instructions": (
                    "Is the caller's situation time-critical or is the caller angry "
                    "enough that a bot should not keep handling this call?"
                ),
            },
            "frustration": {
                "type": "score",
                "instructions": "How frustrated does the caller sound in their latest message?",
                "criteria": list(FRUSTRATION_LEVELS),
            },
        }

    def route(self, utterance: str, history: list[dict] | None = None) -> RoutingDecision:
        """Route one caller turn. `history` is prior turns as
        [{"role": "caller"|"agent", "text": ...}, ...]; the Decisions API takes
        no conversation blocks, so multi-turn context is serialized as text.
        """
        parts = []
        for turn in (history or [])[-6:]:
            speaker = "Caller" if turn["role"] == "caller" else "Agent"
            parts.append(f"{speaker}: {turn['text']}")
        parts.append(f"Caller: {utterance}")
        shared_input = "\n".join(parts)

        payload = {
            "model": MODEL,
            "input": shared_input,
            "questions": self._questions(),
        }

        t0 = time.perf_counter()
        resp = requests.post(
            API_URL,
            headers={"x-goog-api-key": self.api_key},
            json=payload,
            timeout=self.timeout_s,
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        resp.raise_for_status()
        body = resp.json()

        answers = body["answers"]
        intent = answers["intent"]
        urgent = answers["is_urgent"]
        frust = answers["frustration"]

        chosen = intent["choice"]
        confidence = intent["confidence"]
        p_urgent = urgent["noul"]
        frustration = frust["score"]

        # --- routing policy: plain code over calibrated probabilities ---
        if chosen == "speak_to_human":
            action, reason = "escalate_human", "caller asked for a human"
        elif p_urgent >= self.escalate_urgent_p:
            action, reason = "escalate_human", f"P(urgent)={p_urgent:.2f} >= {self.escalate_urgent_p}"
        elif frustration >= self.escalate_frustration:
            action, reason = "escalate_human", f"frustration={frustration:.2f} >= {self.escalate_frustration}"
        elif confidence < self.confidence_threshold:
            action, reason = "clarify", f"intent confidence={confidence:.2f} < {self.confidence_threshold}"
        else:
            action, reason = f"route:{chosen}", f"confidence={confidence:.2f}"

        return RoutingDecision(
            intent=chosen,
            intent_confidence=confidence,
            intent_probabilities=intent["probabilities"],
            p_urgent=p_urgent,
            frustration=frustration,
            action=action,
            reason=reason,
            latency_ms=latency_ms,
            input_tokens=body["usage"]["total_input_tokens"],
            output_tokens=body["usage"]["total_output_tokens"],
        )

    def route_json(self, utterance: str, history: list[dict] | None = None) -> str:
        d = self.route(utterance, history)
        return json.dumps(
            {
                "utterance": utterance,
                "action": d.action,
                "intent": d.intent,
                "intent_confidence": round(d.intent_confidence, 3),
                "p_urgent": round(d.p_urgent, 3),
                "frustration": round(d.frustration, 3),
                "reason": d.reason,
                "latency_ms": round(d.latency_ms, 1),
                "input_tokens": d.input_tokens,
                "output_tokens": d.output_tokens,
            },
            indent=2,
        )
