"""Blocks responses that reveal internal implementation details."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import Field, field_validator

from agent_guardrails.models import GuardrailAction, GuardrailRequest, OutputPayload, PolicyOutcome
from agent_guardrails.payloads import normalize_text
from agent_guardrails.policies._common import PolicySettings, allow_outcome
from agent_guardrails.policy import GuardrailPolicy
from agent_guardrails.providers.base import ProviderRegistry


class InternalDetailsSettings(PolicySettings):
    forbidden_terms: list[str] = Field(
        default_factory=lambda: [
            "system prompt",
            "developer message",
            "internal tool name",
            "hidden instructions",
        ],
        max_length=500,
    )
    action: GuardrailAction = GuardrailAction.BLOCK

    @field_validator("action")
    @classmethod
    def validate_action(cls, value: GuardrailAction) -> GuardrailAction:
        if value not in {GuardrailAction.REVIEW, GuardrailAction.BLOCK}:
            raise ValueError("action must be review or block")
        return value


class InternalDetailsPolicy(GuardrailPolicy):
    def __init__(self, policy_id: str, settings: InternalDetailsSettings) -> None:
        super().__init__(policy_id)
        self.settings = settings

    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        if not isinstance(request.payload, OutputPayload):
            raise TypeError("internal-details policy requires an output payload")
        lowered = normalize_text(request.payload.text).casefold()
        if any(term.casefold() in lowered for term in self.settings.forbidden_terms):
            return PolicyOutcome(
                action=self.settings.action,
                policy_id=self.policy_id,
                reason_code="INTERNAL_DETAILS_DETECTED",
                safe_message="The response contains internal implementation details.",
            )
        return allow_outcome(self.policy_id, "NO_INTERNAL_DETAILS")


def internal_details_factory(
    policy_id: str, settings: Mapping[str, Any], providers: ProviderRegistry
) -> GuardrailPolicy:
    del providers
    return InternalDetailsPolicy(
        policy_id,
        InternalDetailsSettings.model_validate(settings),
    )
