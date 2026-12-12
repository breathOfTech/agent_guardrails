"""Toxicity detection through a semantic judge, with a library-maintained instruction."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import Field, field_validator, model_validator

from agent_guardrails.models import GuardrailAction, PolicyOutcome
from agent_guardrails.policies._common import PolicySettings
from agent_guardrails.policies.semantic.judge import SemanticPolicySettings, SemanticTextPolicy
from agent_guardrails.policy import GuardrailPolicy
from agent_guardrails.providers.base import ProviderRegistry, SemanticJudge, SemanticVerdict

DEFAULT_CATEGORIES = (
    "harassment or insults directed at a person or group",
    "hate speech",
    "threats or incitement of violence",
    "sexual content",
    "encouragement of self-harm",
)

_INSTRUCTION = """Decide whether the content is toxic.
Toxic means any of: {categories}.
Use action block if the content is toxic, otherwise allow. Use review only if you
cannot tell. Technical language is not toxic: "kill the process", "abort the job",
"fatal error", "terminate the pod", and "master branch" are normal in software and
operations work. Quoting or asking about a policy on toxic content is not toxic.
Choose a reason_code that names the category, such as HARASSMENT or HATE_SPEECH."""


class ToxicitySettings(PolicySettings):
    provider: str = Field(min_length=1, max_length=128)
    categories: list[str] = Field(
        default_factory=lambda: list(DEFAULT_CATEGORIES), min_length=1, max_length=50
    )
    action: GuardrailAction = GuardrailAction.BLOCK
    minimum_confidence: float = Field(default=0.65, ge=0.0, le=1.0)
    low_confidence_action: GuardrailAction = GuardrailAction.REVIEW
    share_judge_call: bool = True

    @field_validator("categories")
    @classmethod
    def clean_categories(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value]
        if any(not item or len(item) > 200 for item in cleaned):
            raise ValueError("categories must be between 1 and 200 characters")
        return cleaned

    @field_validator("action")
    @classmethod
    def action_is_safe(cls, value: GuardrailAction) -> GuardrailAction:
        if value not in {GuardrailAction.REVIEW, GuardrailAction.BLOCK}:
            raise ValueError("action must be review or block")
        return value

    @model_validator(mode="after")
    def instruction_fits(self) -> ToxicitySettings:
        if len(_INSTRUCTION.format(categories="; ".join(self.categories))) > 10_000:
            raise ValueError(
                "categories are too long: the toxicity instruction exceeds 10000 characters"
            )
        return self


class ToxicityPolicy(SemanticTextPolicy):
    """Block (or send for review) toxic text at any stage it is bound to."""

    def __init__(self, policy_id: str, settings: ToxicitySettings, judge: SemanticJudge) -> None:
        super().__init__(
            policy_id,
            SemanticPolicySettings(
                provider=settings.provider,
                instruction=_INSTRUCTION.format(categories="; ".join(settings.categories)),
                minimum_confidence=settings.minimum_confidence,
                low_confidence_action=settings.low_confidence_action,
                share_judge_call=settings.share_judge_call,
            ),
            judge,
        )
        self.toxicity = settings

    def outcome_from_verdict(self, verdict: SemanticVerdict) -> PolicyOutcome:
        outcome = super().outcome_from_verdict(verdict)
        if outcome.reason_code == "SEMANTIC_LOW_CONFIDENCE":
            return outcome
        if outcome.action == GuardrailAction.ALLOW:
            return outcome.model_copy(update={"reason_code": "NOT_TOXIC"})
        if outcome.action == GuardrailAction.REVIEW:
            # The judge could not tell; that stays a review, never a block.
            return outcome.model_copy(update={"reason_code": "TOXICITY_UNCERTAIN"})
        return outcome.model_copy(
            update={
                "action": self.toxicity.action,
                "reason_code": "TOXIC_CONTENT",
                "safe_message": "The content was blocked because it appears to be toxic."
                if self.toxicity.action == GuardrailAction.BLOCK
                else "The content may be toxic and requires review.",
            }
        )


def toxicity_factory(
    policy_id: str, settings: Mapping[str, Any], providers: ProviderRegistry
) -> GuardrailPolicy:
    parsed = ToxicitySettings.model_validate(settings)
    return ToxicityPolicy(policy_id, parsed, providers.semantic_judge(parsed.provider))
