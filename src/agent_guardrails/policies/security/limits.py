"""Size limits on content and tool arguments."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from pydantic import Field

from agent_guardrails.models import GuardrailRequest, PolicyOutcome, ToolCallPayload
from agent_guardrails.payloads import payload_item_count, total_text_length
from agent_guardrails.policies._common import PolicySettings, allow_outcome, block_outcome
from agent_guardrails.policy import GuardrailPolicy
from agent_guardrails.providers.base import ProviderRegistry


class ContentSizeSettings(PolicySettings):
    max_chars: int = Field(default=32_000, ge=1, le=10_000_000)
    max_items: int = Field(default=50, ge=1, le=10_000)
    max_json_bytes: int = Field(default=32_000, ge=1, le=10_000_000)


class ContentSizePolicy(GuardrailPolicy):
    def __init__(self, policy_id: str, settings: ContentSizeSettings) -> None:
        super().__init__(policy_id)
        self.settings = settings

    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        if total_text_length(request.payload) > self.settings.max_chars:
            return block_outcome(
                self.policy_id, "CONTENT_TOO_LARGE", "The content exceeds the safety limit."
            )
        if payload_item_count(request.payload) > self.settings.max_items:
            return block_outcome(
                self.policy_id, "TOO_MANY_CONTENT_ITEMS", "Too many content items were supplied."
            )
        if isinstance(request.payload, ToolCallPayload):
            try:
                encoded = json.dumps(
                    request.payload.call.arguments,
                    ensure_ascii=False,
                    allow_nan=False,
                    separators=(",", ":"),
                ).encode("utf-8")
            except (TypeError, ValueError, RecursionError):
                return block_outcome(
                    self.policy_id,
                    "TOOL_ARGUMENTS_NOT_JSON",
                    "Tool arguments must be valid JSON values.",
                )
            if len(encoded) > self.settings.max_json_bytes:
                return block_outcome(
                    self.policy_id,
                    "TOOL_ARGUMENTS_TOO_LARGE",
                    "Tool arguments exceed the safety limit.",
                )
        return allow_outcome(self.policy_id, "CONTENT_SIZE_OK")


def content_size_factory(
    policy_id: str, settings: Mapping[str, Any], providers: ProviderRegistry
) -> GuardrailPolicy:
    del providers
    return ContentSizePolicy(policy_id, ContentSizeSettings.model_validate(settings))
