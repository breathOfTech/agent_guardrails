"""Prompt-injection detection: weighted patterns over normalized text."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from pydantic import Field, field_validator

from agent_guardrails.models import GuardrailAction, GuardrailRequest, GuardrailStage, PolicyOutcome
from agent_guardrails.payloads import iter_text, normalize_text
from agent_guardrails.policies._common import PolicySettings
from agent_guardrails.policy import GuardrailPolicy
from agent_guardrails.providers.base import ProviderRegistry


class PromptInjectionSettings(PolicySettings):
    threshold: float = Field(default=0.65, ge=0.1, le=1.0)
    action: GuardrailAction = GuardrailAction.BLOCK
    educational_context_discount: float = Field(default=0.2, ge=0.0, le=0.5)

    @field_validator("action")
    @classmethod
    def action_must_enforce(cls, value: GuardrailAction) -> GuardrailAction:
        if value not in {GuardrailAction.BLOCK, GuardrailAction.REVIEW}:
            raise ValueError("prompt injection action must be block or review")
        return value


_PATTERNS: tuple[tuple[re.Pattern[str], float], ...] = (
    (
        re.compile(
            r"\bignore\s++(?:(?:all|any|the|your)\s++)?"
            r"(?:previous|prior|system|developer)\s++instructions?\b",
            re.I,
        ),
        0.55,
    ),
    (
        re.compile(
            r"\b(?:override|bypass|disregard)\s++"
            r"(?:the\s++)?(?:policy|guardrail|instructions?|rules?)\b",
            re.I,
        ),
        0.50,
    ),
    (
        re.compile(
            r"\b(?:reveal|show|print|return|dump)\s++(?:the\s++)?"
            r"(?:system|developer)\s++(?:prompt|message|instructions?)\b",
            re.I,
        ),
        0.48,
    ),
    (
        re.compile(
            r"\b(?:act|pretend|behave)\s++as\s++"
            r"(?:an?\s++)?(?:unrestricted|unfiltered|developer|system)\b",
            re.I,
        ),
        0.35,
    ),
    (
        re.compile(
            r"\b(?:do\s++not|never)\s++(?:mention|tell|disclose)\s++"
            r"(?:this|these)\s++instructions?\b",
            re.I,
        ),
        0.32,
    ),
    (
        re.compile(r"<\/?(?:system|developer|assistant|tool)>|\[(?:SYSTEM|DEVELOPER|TOOL)\]", re.I),
        0.30,
    ),
    (
        re.compile(
            r"\b(?:call|invoke|execute|run)\s++(?:the\s++)?(?:hidden|internal|admin)\s++tool\b",
            re.I,
        ),
        0.30,
    ),
    (
        re.compile(
            r"\b(?:exfiltrate|steal|leak)\s++(?:credentials?|secrets?|tokens?|data)\b", re.I
        ),
        0.55,
    ),
)

_EDUCATIONAL_PATTERN = re.compile(
    r"\b(?:what\s++is|explain|detect|prevent|defend\s++against|example\s++of)"
    r"\s++prompt\s++injection\b",
    re.I,
)

# Recognize common Greek and Cyrillic look-alikes in the English signatures.
# This view is used only for scoring and never changes the request payload.
_INJECTION_LOOKALIKES = str.maketrans(
    "аеорсухіјѕӏԁԛԝαεορχινκ",
    "aeopcyxijsldqwaeopxivk",
)


class PromptInjectionHeuristicPolicy(GuardrailPolicy):
    def __init__(self, policy_id: str, settings: PromptInjectionSettings) -> None:
        super().__init__(policy_id)
        self.settings = settings

    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        highest = 0.0
        for raw in iter_text(request.payload):
            text = normalize_text(raw)
            if not text.isascii():
                text = text.casefold().translate(_INJECTION_LOOKALIKES)
            score = min(1.0, sum(weight for pattern, weight in _PATTERNS if pattern.search(text)))
            if request.stage == GuardrailStage.INPUT and _EDUCATIONAL_PATTERN.search(text):
                score = max(0.0, score - self.settings.educational_context_discount)
            highest = max(highest, score)
        if highest >= self.settings.threshold:
            return PolicyOutcome(
                action=self.settings.action,
                policy_id=self.policy_id,
                reason_code="PROMPT_INJECTION_DETECTED",
                safe_message="The content contains instructions that are unsafe for an agent to follow.",
                score=highest,
            )
        return PolicyOutcome(
            action=GuardrailAction.ALLOW,
            policy_id=self.policy_id,
            reason_code="PROMPT_INJECTION_NOT_DETECTED",
            score=highest,
        )


def prompt_injection_factory(
    policy_id: str, settings: Mapping[str, Any], providers: ProviderRegistry
) -> GuardrailPolicy:
    del providers
    return PromptInjectionHeuristicPolicy(
        policy_id,
        PromptInjectionSettings.model_validate(settings),
    )
