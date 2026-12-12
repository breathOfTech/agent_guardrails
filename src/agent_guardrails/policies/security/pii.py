"""Personal-information redaction (email addresses and phone numbers)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import Field

from agent_guardrails.models import (
    GuardrailAction,
    GuardrailRequest,
    PolicyOutcome,
    ToolCallPayload,
)
from agent_guardrails.payloads import (
    iter_text,
    iter_tool_argument_fields,
    normalize_text,
    transform_text,
)
from agent_guardrails.policies._common import PolicySettings, allow_outcome, block_outcome
from agent_guardrails.policies.security._redaction import redact_preserving
from agent_guardrails.policy import GuardrailPolicy
from agent_guardrails.providers.base import ProviderRegistry


class PiiSettings(PolicySettings):
    redact_email: bool = True
    redact_phone: bool = True
    email_token: str = Field(default="[REDACTED_EMAIL]", min_length=1, max_length=64)
    phone_token: str = Field(default="[REDACTED_PHONE]", min_length=1, max_length=64)
    action: Literal["block", "redact"] = "redact"


_EMAIL_PATTERN = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]++@"
    r"(?P<domain>[A-Za-z0-9-]++(?:\.[A-Za-z0-9-]++)++)"
)

_PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}(?!\d)")


class PiiRedactionPolicy(GuardrailPolicy):
    def __init__(self, policy_id: str, settings: PiiSettings) -> None:
        super().__init__(policy_id)
        self.settings = settings

    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        count = 0

        def substitute(text: str) -> tuple[str, int]:
            total = 0

            def email_token(match: re.Match[str]) -> str:
                nonlocal total
                suffix = match.group("domain").rsplit(".", 1)[-1]
                if len(suffix) < 2 or not suffix.isalpha():
                    return match.group()
                total += 1
                return self.settings.email_token

            if self.settings.redact_email:
                text = _EMAIL_PATTERN.sub(email_token, text)
            if self.settings.redact_phone:
                text, matches = _PHONE_PATTERN.subn(lambda _: self.settings.phone_token, text)
                total += matches
            return text, total

        if self.settings.action == "block":
            texts = iter_text(request.payload)
            if isinstance(request.payload, ToolCallPayload):
                texts.extend(
                    field
                    for field, _ in iter_tool_argument_fields(request.payload)
                    if field is not None
                )
            if any(substitute(normalize_text(text))[1] for text in texts):
                return block_outcome(
                    self.policy_id,
                    "PII_DETECTED",
                    "The content contains personal information.",
                )
            return allow_outcome(self.policy_id, "NO_PII_DETECTED")

        def redact(text: str) -> str:
            nonlocal count
            result, matches = redact_preserving(text, substitute)
            count += matches
            return result

        replacement = transform_text(request.payload, redact)
        if count:
            return PolicyOutcome(
                action=GuardrailAction.REDACT,
                policy_id=self.policy_id,
                reason_code="PII_REDACTED",
                safe_message="Personal information was redacted.",
                replacement=replacement,
                metadata={"redacted_count": count},
            )
        return allow_outcome(self.policy_id, "NO_PII_DETECTED")


def pii_redaction_factory(
    policy_id: str, settings: Mapping[str, Any], providers: ProviderRegistry
) -> GuardrailPolicy:
    del providers
    return PiiRedactionPolicy(policy_id, PiiSettings.model_validate(settings))
