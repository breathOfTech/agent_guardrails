"""Helpers shared by the built-in policies."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from agent_guardrails.models import GuardrailAction, PolicyOutcome


class PolicySettings(BaseModel):
    """Base for policy settings: unknown keys are rejected and values are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


def allow_outcome(policy_id: str, reason_code: str) -> PolicyOutcome:
    return PolicyOutcome(
        action=GuardrailAction.ALLOW,
        policy_id=policy_id,
        reason_code=reason_code,
    )


def block_outcome(policy_id: str, reason_code: str, message: str) -> PolicyOutcome:
    return PolicyOutcome(
        action=GuardrailAction.BLOCK,
        policy_id=policy_id,
        reason_code=reason_code,
        safe_message=message,
    )
