"""Register one application-specific policy without modifying the SDK."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from agent_guardrails import GuardrailAction
from agent_guardrails.models import GuardrailRequest, PolicyOutcome, TextPayload
from agent_guardrails.policy import GuardrailPolicy, PolicyRegistry
from agent_guardrails.providers import ProviderRegistry


class ChangeFreezePolicy(GuardrailPolicy):
    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        if (
            isinstance(request.payload, TextPayload)
            and "production change" in request.payload.text.casefold()
        ):
            return PolicyOutcome(
                action=GuardrailAction.REVIEW,
                policy_id=self.policy_id,
                reason_code="CHANGE_FREEZE_REVIEW",
                safe_message="Production changes require review during the change freeze.",
            )
        return PolicyOutcome(
            action=GuardrailAction.ALLOW,
            policy_id=self.policy_id,
            reason_code="CHANGE_FREEZE_NOT_APPLICABLE",
        )


def factory(
    policy_id: str,
    settings: Mapping[str, Any],
    providers: ProviderRegistry,
) -> GuardrailPolicy:
    del settings, providers
    return ChangeFreezePolicy(policy_id)


registry = PolicyRegistry()
registry.register("change_freeze", factory)
