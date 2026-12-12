"""Generic LLM-judged policy: a semantic judge applies a written instruction."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import Field, field_validator

from agent_guardrails.models import GuardrailAction, PolicyOutcome
from agent_guardrails.policies._common import PolicySettings
from agent_guardrails.policy import GuardrailPolicy, SemanticCheckPolicy
from agent_guardrails.providers.base import (
    ProviderRegistry,
    SemanticCheck,
    SemanticJudge,
    SemanticVerdict,
)


class SemanticPolicySettings(PolicySettings):
    provider: str = Field(min_length=1, max_length=128)
    instruction: str = Field(min_length=1, max_length=10_000)
    minimum_confidence: float = Field(default=0.65, ge=0.0, le=1.0)
    low_confidence_action: GuardrailAction = GuardrailAction.REVIEW
    # Merge with other semantic checks in the stage into one judge call. Set
    # false to judge this policy alone, isolated from other instructions.
    share_judge_call: bool = True

    @field_validator("low_confidence_action")
    @classmethod
    def validate_low_confidence(cls, value: GuardrailAction) -> GuardrailAction:
        if value not in {GuardrailAction.ALLOW, GuardrailAction.REVIEW, GuardrailAction.BLOCK}:
            raise ValueError("invalid low-confidence action")
        return value


class SemanticTextPolicy(SemanticCheckPolicy):
    def __init__(
        self,
        policy_id: str,
        settings: SemanticPolicySettings,
        judge: SemanticJudge,
    ) -> None:
        super().__init__(policy_id, judge, share_judge_call=settings.share_judge_call)
        self.settings = settings

    def semantic_check(self) -> SemanticCheck:
        return SemanticCheck(policy_id=self.policy_id, instruction=self.settings.instruction)

    def outcome_from_verdict(self, verdict: SemanticVerdict) -> PolicyOutcome:
        action = verdict.action
        # The judge chooses this code, so namespace it: content that manipulates
        # the judge cannot pass off a pipeline code such as POLICIES_PASSED.
        reason_code = verdict.reason_code
        if not reason_code.startswith("SEMANTIC_"):
            reason_code = f"SEMANTIC_{reason_code}"[:128]
        if action == GuardrailAction.REDACT:
            action = GuardrailAction.REVIEW
            reason_code = "SEMANTIC_REDACTION_UNSUPPORTED"
        if verdict.confidence < self.settings.minimum_confidence:
            # Low confidence may only make the outcome stricter: an uncertain block
            # stays a block, while an uncertain allow becomes the configured action.
            stricter = _stricter(action, self.settings.low_confidence_action)
            if stricter != action:
                action = stricter
                reason_code = "SEMANTIC_LOW_CONFIDENCE"
        # The judge's own message is model-written, so users only see fixed text.
        return PolicyOutcome(
            action=action,
            policy_id=self.policy_id,
            reason_code=reason_code,
            safe_message=_SEMANTIC_MESSAGES[action],
            score=verdict.confidence,
        )


_SEVERITY = {GuardrailAction.ALLOW: 0, GuardrailAction.REVIEW: 1, GuardrailAction.BLOCK: 2}

_SEMANTIC_MESSAGES = {
    GuardrailAction.ALLOW: "",
    GuardrailAction.REVIEW: "The semantic safety check requires review.",
    GuardrailAction.BLOCK: "The content was blocked by a semantic safety check.",
}


def _stricter(first: GuardrailAction, second: GuardrailAction) -> GuardrailAction:
    return first if _SEVERITY[first] >= _SEVERITY[second] else second


def semantic_text_factory(
    policy_id: str, settings: Mapping[str, Any], providers: ProviderRegistry
) -> GuardrailPolicy:
    parsed = SemanticPolicySettings.model_validate(settings)
    return SemanticTextPolicy(policy_id, parsed, providers.semantic_judge(parsed.provider))
