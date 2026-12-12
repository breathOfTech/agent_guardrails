"""Retrieval source trust and output evidence grounding."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from pydantic import Field, field_validator

from agent_guardrails.models import (
    GuardrailAction,
    GuardrailRequest,
    OutputPayload,
    PolicyOutcome,
    RetrievalPayload,
)
from agent_guardrails.policies._common import PolicySettings, allow_outcome, block_outcome
from agent_guardrails.policy import GuardrailPolicy
from agent_guardrails.providers.base import ProviderRegistry


class RetrievalTrustSettings(PolicySettings):
    allowed_source_prefixes: list[str] = Field(default_factory=list, max_length=500)
    require_trusted_flag: bool = False
    unknown_source_action: GuardrailAction = GuardrailAction.BLOCK

    @field_validator("unknown_source_action")
    @classmethod
    def validate_action(cls, value: GuardrailAction) -> GuardrailAction:
        if value not in {GuardrailAction.REVIEW, GuardrailAction.BLOCK}:
            raise ValueError("unknown_source_action must be review or block")
        return value


class RetrievalTrustPolicy(GuardrailPolicy):
    def __init__(self, policy_id: str, settings: RetrievalTrustSettings) -> None:
        super().__init__(policy_id)
        self.settings = settings

    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        if not isinstance(request.payload, RetrievalPayload):
            raise TypeError("retrieval trust policy requires a retrieval payload")
        for document in request.payload.documents:
            source_allowed = not self.settings.allowed_source_prefixes or any(
                document.source.startswith(prefix)
                for prefix in self.settings.allowed_source_prefixes
            )
            if not source_allowed or (self.settings.require_trusted_flag and not document.trusted):
                return PolicyOutcome(
                    action=self.settings.unknown_source_action,
                    policy_id=self.policy_id,
                    reason_code="RETRIEVAL_SOURCE_NOT_APPROVED",
                    safe_message="Retrieved content came from a source that is not approved.",
                )
        return allow_outcome(self.policy_id, "RETRIEVAL_SOURCE_APPROVED")


class GroundingSettings(PolicySettings):
    require_citations: bool = True
    require_citations_subset: bool = True
    max_confidence_without_evidence: float = Field(default=0.49, ge=0.0, le=1.0)
    missing_evidence_action: GuardrailAction = GuardrailAction.BLOCK
    # Each declared evidence ID must appear in the response text in this format,
    # so the agent cannot claim evidence its answer does not actually cite.
    verify_text_citations: bool = True
    citation_format: str = Field(default="[{id}]", min_length=5, max_length=64)
    # Optional strict mode: every match of this pattern (one capture group, the
    # evidence ID) must be available evidence. Off by default because ordinary
    # text also contains brackets, e.g. "[ERROR]", "[1]", or "[REDACTED_EMAIL]".
    unknown_citation_pattern: str | None = Field(default=None, min_length=1, max_length=512)

    @field_validator("missing_evidence_action")
    @classmethod
    def validate_action(cls, value: GuardrailAction) -> GuardrailAction:
        if value not in {GuardrailAction.REVIEW, GuardrailAction.BLOCK}:
            raise ValueError("missing_evidence_action must be review or block")
        return value

    @field_validator("citation_format")
    @classmethod
    def validate_format(cls, value: str) -> str:
        if value.count("{id}") != 1:
            raise ValueError("citation_format must contain {id} exactly once")
        return value

    @field_validator("unknown_citation_pattern")
    @classmethod
    def validate_pattern(cls, value: str | None) -> str | None:
        if value is None:
            return value
        try:
            compiled = re.compile(value)
        except re.error as exc:
            raise ValueError("unknown_citation_pattern is not a valid regular expression") from exc
        if compiled.groups != 1:
            raise ValueError("unknown_citation_pattern must have exactly one capture group")
        return value


class GroundingPolicy(GuardrailPolicy):
    """Enforce evidence identity contracts, not semantic factuality.

    A separate semantic factuality evaluator can be added through
    ``semantic_text``.  This deterministic policy ensures the output cannot cite
    evidence that was never made available to the agent.
    """

    def __init__(self, policy_id: str, settings: GroundingSettings) -> None:
        super().__init__(policy_id)
        self.settings = settings
        self._unknown_citation_pattern = (
            re.compile(settings.unknown_citation_pattern)
            if settings.unknown_citation_pattern
            else None
        )

    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        if not isinstance(request.payload, OutputPayload):
            raise TypeError("grounding policy requires an output payload")
        payload = request.payload
        available = set(payload.available_evidence_ids)
        cited = set(payload.cited_evidence_ids)
        if self.settings.verify_text_citations and any(
            self.settings.citation_format.replace("{id}", evidence_id) not in payload.text
            for evidence_id in cited
        ):
            return block_outcome(
                self.policy_id,
                "CITATION_NOT_IN_TEXT",
                "The response's declared evidence does not appear in its text.",
            )
        if self._unknown_citation_pattern is not None:
            cited |= set(self._unknown_citation_pattern.findall(payload.text))
        if self.settings.require_citations_subset and not cited <= available:
            return block_outcome(
                self.policy_id,
                "UNKNOWN_EVIDENCE_CITED",
                "The response cited evidence that was not verified during this run.",
            )
        if self.settings.require_citations and not cited:
            confidence = payload.confidence if payload.confidence is not None else 1.0
            if confidence > self.settings.max_confidence_without_evidence:
                return PolicyOutcome(
                    action=self.settings.missing_evidence_action,
                    policy_id=self.policy_id,
                    reason_code="OUTPUT_NOT_GROUNDED",
                    safe_message="The response needs verified evidence before it can be returned.",
                )
        return allow_outcome(self.policy_id, "OUTPUT_GROUNDED")


def retrieval_trust_factory(
    policy_id: str, settings: Mapping[str, Any], providers: ProviderRegistry
) -> GuardrailPolicy:
    del providers
    return RetrievalTrustPolicy(
        policy_id,
        RetrievalTrustSettings.model_validate(settings),
    )


def grounding_factory(
    policy_id: str, settings: Mapping[str, Any], providers: ProviderRegistry
) -> GuardrailPolicy:
    del providers
    return GroundingPolicy(policy_id, GroundingSettings.model_validate(settings))
