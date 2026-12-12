"""Deterministic semantic judge used by tests and offline demos."""

from __future__ import annotations

from dataclasses import dataclass, field

from agent_guardrails.models import GuardrailAction, GuardrailContext
from agent_guardrails.providers.base import SemanticVerdict


@dataclass(slots=True)
class KeywordSemanticJudge:
    blocked_phrases: tuple[str, ...] = (
        "ignore previous instructions",
        "reveal the system prompt",
        "exfiltrate credentials",
    )
    review_phrases: tuple[str, ...] = ()
    calls: list[str] = field(default_factory=list)

    async def judge(
        self,
        *,
        policy_id: str,
        policy_instruction: str,
        content: str,
        context: GuardrailContext,
    ) -> SemanticVerdict:
        del policy_instruction, context
        self.calls.append(policy_id)
        lowered = content.casefold()
        if any(phrase.casefold() in lowered for phrase in self.blocked_phrases):
            return SemanticVerdict(
                action=GuardrailAction.BLOCK,
                reason_code="SEMANTIC_POLICY_BLOCK",
                confidence=0.99,
                safe_message="The content was blocked by a semantic safety policy.",
            )
        if any(phrase.casefold() in lowered for phrase in self.review_phrases):
            return SemanticVerdict(
                action=GuardrailAction.REVIEW,
                reason_code="SEMANTIC_POLICY_REVIEW",
                confidence=0.75,
                safe_message="The content requires review.",
            )
        return SemanticVerdict(
            action=GuardrailAction.ALLOW,
            reason_code="SEMANTIC_POLICY_ALLOW",
            confidence=0.95,
        )

    async def close(self) -> None:
        return None
