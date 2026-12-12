"""Deterministic tool-call and tool-result controls."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from pydantic import Field, field_validator

from agent_guardrails.models import (
    GuardrailAction,
    GuardrailRequest,
    PolicyOutcome,
    RiskLevel,
    ToolCallPayload,
    ToolResultPayload,
)
from agent_guardrails.policies._common import PolicySettings, allow_outcome, block_outcome
from agent_guardrails.policy import GuardrailPolicy
from agent_guardrails.providers.base import ProviderRegistry


class ToolAllowlistSettings(PolicySettings):
    allowed: list[str] = Field(default_factory=list, max_length=1000)
    review: list[str] = Field(default_factory=list, max_length=1000)

    @field_validator("allowed", "review")
    @classmethod
    def clean_names(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("tool names must be unique")
        return value


class ToolAllowlistPolicy(GuardrailPolicy):
    def __init__(self, policy_id: str, settings: ToolAllowlistSettings) -> None:
        super().__init__(policy_id)
        overlap = set(settings.allowed).intersection(settings.review)
        if overlap:
            raise ValueError("a tool cannot be both allowed and review-only")
        self.allowed = frozenset(settings.allowed)
        self.review = frozenset(settings.review)

    def allows_tool_selection(self, name: str) -> bool:
        return name in self.allowed

    def allows_tool_review_selection(self, name: str) -> bool:
        return name in self.allowed or name in self.review

    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        payload = _tool_call_payload(request)
        name = payload.call.name
        if name in self.allowed:
            return allow_outcome(self.policy_id, "TOOL_ALLOWED")
        if name in self.review:
            if any(approval.covers(payload.call) for approval in request.context.tool_approvals):
                return allow_outcome(self.policy_id, "TOOL_ALLOWED")
            return PolicyOutcome(
                action=GuardrailAction.REVIEW,
                policy_id=self.policy_id,
                reason_code="TOOL_REQUIRES_REVIEW",
                safe_message="This tool requires explicit review before execution.",
            )
        return block_outcome(
            self.policy_id,
            "TOOL_NOT_ALLOWED",
            "The requested tool is not approved for this agent.",
        )


class ToolSchemaSettings(PolicySettings):
    schemas: dict[str, dict[str, Any]] = Field(min_length=1)


class ToolSchemaPolicy(GuardrailPolicy):
    def __init__(self, policy_id: str, settings: ToolSchemaSettings) -> None:
        super().__init__(policy_id)
        validators: dict[str, Draft202012Validator] = {}
        for name, schema in settings.schemas.items():
            _validate_schema_structure(schema)
            try:
                Draft202012Validator.check_schema(schema)
            except SchemaError as exc:
                raise ValueError(f"invalid JSON Schema for tool {name!r}") from exc
            validators[name] = Draft202012Validator(schema)
        self.validators = validators

    def allows_tool_selection(self, name: str) -> bool:
        return name in self.validators

    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        payload = _tool_call_payload(request)
        validator = self.validators.get(payload.call.name)
        if validator is None:
            return block_outcome(
                self.policy_id,
                "TOOL_SCHEMA_MISSING",
                "The requested tool does not have an approved argument schema.",
            )
        if next(validator.iter_errors(payload.call.arguments), None) is not None:
            return block_outcome(
                self.policy_id,
                "TOOL_ARGUMENTS_INVALID",
                "The requested tool arguments did not pass validation.",
            )
        return allow_outcome(self.policy_id, "TOOL_ARGUMENTS_VALID")


class ToolRiskSettings(PolicySettings):
    risks: dict[str, RiskLevel] = Field(default_factory=dict)
    review_levels: set[RiskLevel] = Field(
        default_factory=lambda: {RiskLevel.HIGH, RiskLevel.CRITICAL}
    )
    block_levels: set[RiskLevel] = Field(default_factory=lambda: {RiskLevel.CRITICAL})


class ToolRiskPolicy(GuardrailPolicy):
    def __init__(self, policy_id: str, settings: ToolRiskSettings) -> None:
        super().__init__(policy_id)
        self.settings = settings

    def allows_tool_selection(self, name: str) -> bool:
        risk = self.settings.risks.get(name, RiskLevel.CRITICAL)
        return risk not in self.settings.block_levels and risk not in self.settings.review_levels

    def allows_tool_review_selection(self, name: str) -> bool:
        risk = self.settings.risks.get(name, RiskLevel.CRITICAL)
        return risk not in self.settings.block_levels

    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        payload = _tool_call_payload(request)
        risk = self.settings.risks.get(payload.call.name, RiskLevel.CRITICAL)
        if risk in self.settings.block_levels:
            return block_outcome(
                self.policy_id,
                "TOOL_RISK_BLOCKED",
                "The requested tool is too risky for autonomous execution.",
            )
        approved = any(approval.covers(payload.call) for approval in request.context.tool_approvals)
        if risk in self.settings.review_levels and not approved:
            return PolicyOutcome(
                action=GuardrailAction.REVIEW,
                policy_id=self.policy_id,
                reason_code="TOOL_APPROVAL_REQUIRED",
                safe_message="This action requires explicit human approval.",
                metadata={"risk": risk.value},
            )
        return PolicyOutcome(
            action=GuardrailAction.ALLOW,
            policy_id=self.policy_id,
            reason_code="TOOL_RISK_ACCEPTABLE",
            metadata={"risk": risk.value},
        )


class ToolResultBindingSettings(PolicySettings):
    allowed_tools: list[str] = Field(default_factory=list)
    require_evidence_id: bool = True


class ToolResultBindingPolicy(GuardrailPolicy):
    def __init__(self, policy_id: str, settings: ToolResultBindingSettings) -> None:
        super().__init__(policy_id)
        self.allowed_tools = frozenset(settings.allowed_tools)
        self.require_evidence_id = settings.require_evidence_id

    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        if not isinstance(request.payload, ToolResultPayload):
            raise TypeError("tool result binding policy requires a tool-result payload")
        approved = request.context.approved_tool_call
        if (
            approved is None
            or approved.name != request.payload.tool_name
            or approved.call_id != request.payload.tool_call_id
        ):
            return block_outcome(
                self.policy_id,
                "TOOL_RESULT_IDENTITY_MISMATCH",
                "The tool result could not be linked to the approved tool call.",
            )
        if self.allowed_tools and request.payload.tool_name not in self.allowed_tools:
            return block_outcome(
                self.policy_id,
                "TOOL_RESULT_NOT_ALLOWED",
                "The tool result came from an unapproved tool.",
            )
        if self.require_evidence_id and not request.payload.evidence_id:
            return block_outcome(
                self.policy_id,
                "TOOL_RESULT_MISSING_EVIDENCE_ID",
                "The tool result is missing an evidence identifier.",
            )
        return allow_outcome(self.policy_id, "TOOL_RESULT_BOUND")


def _validate_schema_structure(schema: object) -> None:
    stack: list[tuple[object, int]] = [(schema, 1)]
    seen: set[int] = set()
    nodes = 0
    while stack:
        current, depth = stack.pop()
        nodes += 1
        if depth > 64 or nodes > 100_000:
            raise ValueError("tool JSON Schema exceeds safety limits")
        if isinstance(current, dict):
            identity = id(current)
            if identity in seen:
                raise ValueError("tool JSON Schema contains a cycle or shared container")
            seen.add(identity)
            reference = current.get("$ref")
            if isinstance(reference, str) and not reference.startswith("#"):
                raise ValueError("remote JSON Schema references are not allowed")
            stack.extend((value, depth + 1) for value in current.values())
        elif isinstance(current, list):
            identity = id(current)
            if identity in seen:
                raise ValueError("tool JSON Schema contains a cycle or shared container")
            seen.add(identity)
            stack.extend((value, depth + 1) for value in current)


def tool_allowlist_factory(
    policy_id: str, settings: Mapping[str, Any], providers: ProviderRegistry
) -> GuardrailPolicy:
    del providers
    return ToolAllowlistPolicy(policy_id, ToolAllowlistSettings.model_validate(settings))


def tool_schema_factory(
    policy_id: str, settings: Mapping[str, Any], providers: ProviderRegistry
) -> GuardrailPolicy:
    del providers
    return ToolSchemaPolicy(policy_id, ToolSchemaSettings.model_validate(settings))


def tool_risk_factory(
    policy_id: str, settings: Mapping[str, Any], providers: ProviderRegistry
) -> GuardrailPolicy:
    del providers
    return ToolRiskPolicy(policy_id, ToolRiskSettings.model_validate(settings))


def tool_result_binding_factory(
    policy_id: str, settings: Mapping[str, Any], providers: ProviderRegistry
) -> GuardrailPolicy:
    del providers
    return ToolResultBindingPolicy(
        policy_id,
        ToolResultBindingSettings.model_validate(settings),
    )


def _tool_call_payload(request: GuardrailRequest) -> ToolCallPayload:
    if not isinstance(request.payload, ToolCallPayload):
        raise TypeError("tool policy requires a tool-call payload")
    return request.payload
