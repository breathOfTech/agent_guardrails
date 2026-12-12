"""Typed contracts shared by every guardrail integration.

The core package intentionally avoids depending on LangGraph, FastAPI, or a
specific model provider.  Agent frameworks exchange these contracts with the
engine and can therefore change independently of guardrail implementations.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Annotated, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class GuardrailAction(StrEnum):
    """Possible outcomes from a policy or pipeline."""

    ALLOW = "allow"
    REDACT = "redact"
    REVIEW = "review"
    BLOCK = "block"


class GuardrailStage(StrEnum):
    """Stable attachment points in an agent lifecycle."""

    INPUT = "input"
    RETRIEVAL = "retrieval"
    CONTEXT = "context"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    OUTPUT = "output"


class EnforcementMode(StrEnum):
    """Whether a policy is enforced or only observed."""

    ENFORCE = "enforce"
    AUDIT = "audit"
    DISABLED = "disabled"


class FailureMode(StrEnum):
    """What to do when a policy cannot produce a trusted decision."""

    CLOSED = "closed"
    OPEN = "open"
    REVIEW = "review"


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ContentDocument(StrictModel):
    """A text fragment with provenance from the host application."""

    document_id: str = Field(min_length=1, max_length=128)
    text: str
    source: str = Field(min_length=1, max_length=512)
    trusted: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


ToolName = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_.-]{0,127}$")]


class ToolCall(StrictModel):
    """A model-proposed tool call, before execution."""

    call_id: str = Field(min_length=1, max_length=128)
    name: ToolName
    arguments: dict[str, Any] = Field(default_factory=dict)

    def fingerprint(self) -> str:
        """SHA-256 over the tool name and canonical JSON arguments.

        Raises ``ValueError`` unless the arguments are plain JSON data: string
        keys, and str, int, float (finite), bool, None, list, or dict values.
        Stricter than ``json.dumps``, which would make ``{1: "a"}`` and
        ``{"1": "a"}`` (or a tuple and a list) share one fingerprint.
        """
        _require_plain_json(self.arguments)
        canonical = json.dumps(
            {"name": self.name, "arguments": self.arguments},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _require_plain_json(value: Any, depth: int = 0) -> None:
    if depth > 64:
        raise ValueError("tool arguments are nested too deeply to fingerprint")
    if value is None or isinstance(value, str | bool | int):
        return
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("tool arguments must not contain NaN or infinity")
        return
    if isinstance(value, list):
        for item in value:
            _require_plain_json(item, depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("tool argument keys must be strings")
            _require_plain_json(item, depth + 1)
        return
    raise ValueError(f"tool arguments must be JSON values, not {type(value).__name__}")


class ToolApproval(StrictModel):
    """A human approval bound to one exact tool call.

    The approval covers only the call with this ``call_id`` whose name and
    arguments hash to ``fingerprint``; changing any argument invalidates it.
    """

    call_id: str = Field(min_length=1, max_length=128)
    fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")

    @classmethod
    def for_call(cls, call: ToolCall) -> ToolApproval:
        """Raises ``ValueError`` if the call's arguments are not plain JSON data."""
        return cls(call_id=call.call_id, fingerprint=call.fingerprint())

    def covers(self, call: ToolCall) -> bool:
        if self.call_id != call.call_id:
            return False
        try:
            return self.fingerprint == call.fingerprint()
        except ValueError:
            return False  # arguments that cannot be fingerprinted are never approved


class TextPayload(StrictModel):
    kind: Literal["text"] = "text"
    text: str


class RetrievalPayload(StrictModel):
    """Text fragments checked on retrieval or before they enter the model."""

    kind: Literal["retrieval"] = "retrieval"
    documents: list[ContentDocument]


class ToolCallPayload(StrictModel):
    kind: Literal["tool_call"] = "tool_call"
    call: ToolCall


class ToolResultPayload(StrictModel):
    kind: Literal["tool_result"] = "tool_result"
    tool_call_id: str = Field(min_length=1, max_length=128)
    tool_name: ToolName
    content: str
    evidence_id: str | None = Field(default=None, max_length=128)
    metadata: dict[str, Any] = Field(default_factory=dict)


class OutputPayload(StrictModel):
    kind: Literal["output"] = "output"
    text: str
    cited_evidence_ids: list[str] = Field(default_factory=list)
    available_evidence_ids: list[str] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("cited_evidence_ids", "available_evidence_ids")
    @classmethod
    def unique_identifiers(cls, value: list[str]) -> list[str]:
        if any(not item or len(item) > 128 for item in value):
            raise ValueError("evidence identifiers must be between 1 and 128 characters")
        if len(set(value)) != len(value):
            raise ValueError("evidence identifiers must be unique")
        return value


GuardrailPayload = Annotated[
    TextPayload | RetrievalPayload | ToolCallPayload | ToolResultPayload | OutputPayload,
    Field(discriminator="kind"),
]


class GuardrailContext(StrictModel):
    """Non-content metadata used for policy and audit decisions.

    Raw user prompts, credentials, and tool results do not belong in metadata.
    """

    request_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1, max_length=128)
    agent_id: str = Field(min_length=1, max_length=128)
    profile: str = Field(default="default", min_length=1, max_length=128)
    user_id_hash: str | None = Field(default=None, max_length=128)
    tenant_id_hash: str | None = Field(default=None, max_length=128)
    tool_approvals: list[ToolApproval] = Field(default_factory=list, max_length=100)
    approved_tool_call: ToolCall | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class GuardrailRequest(StrictModel):
    stage: GuardrailStage
    payload: GuardrailPayload
    context: GuardrailContext

    @model_validator(mode="after")
    def payload_matches_stage(self) -> GuardrailRequest:
        expected: dict[GuardrailStage, tuple[str, ...]] = {
            GuardrailStage.INPUT: ("text",),
            GuardrailStage.RETRIEVAL: ("retrieval",),
            GuardrailStage.CONTEXT: ("retrieval",),
            GuardrailStage.TOOL_CALL: ("tool_call",),
            GuardrailStage.TOOL_RESULT: ("tool_result",),
            GuardrailStage.OUTPUT: ("output",),
        }
        if self.payload.kind not in expected[self.stage]:
            raise ValueError(
                f"payload kind {self.payload.kind!r} is invalid for stage {self.stage.value!r}"
            )
        return self


class PolicyOutcome(StrictModel):
    """One policy's normalized decision."""

    action: GuardrailAction
    policy_id: str = Field(min_length=1, max_length=128)
    reason_code: str = Field(min_length=1, max_length=128, pattern=r"^[A-Z0-9_]+$")
    safe_message: str = Field(default="", max_length=512)
    replacement: GuardrailPayload | None = None
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_replacement(self) -> PolicyOutcome:
        if self.action == GuardrailAction.REDACT and self.replacement is None:
            raise ValueError("a redaction decision requires a replacement payload")
        if self.action != GuardrailAction.REDACT and self.replacement is not None:
            raise ValueError("only a redaction decision may include a replacement payload")
        return self


class PolicyTrace(StrictModel):
    policy_id: str
    implementation: str
    category: str = "custom"
    action: GuardrailAction
    reason_code: str
    latency_ms: float = Field(ge=0.0)
    enforced: bool
    failure_mode: FailureMode
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    # Set only when the policy failed: "timeout" or the exception class name.
    error: str | None = Field(default=None, max_length=128)
    failure_class: str | None = Field(default=None, max_length=64, pattern=r"^[a-z_]+$")
    simulated: bool = False
    model_calls: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    # Semantic policies only: how many checks shared this policy's judge call.
    batch_size: int | None = Field(default=None, ge=1)


class GuardrailDecision(StrictModel):
    """Final pipeline decision returned to the host agent."""

    action: GuardrailAction
    stage: GuardrailStage
    request_id: str
    payload: GuardrailPayload
    reason_code: str
    safe_message: str
    traces: list[PolicyTrace] = Field(default_factory=list)
    baseline_enforced: bool = False
    # The policy release that made this decision (config ``policy_version``).
    policy_version: str | None = None
    base_policy_version: str | None = None
    library_version: str | None = None
    config_digest: str | None = None
    simulated: bool = False

    @property
    def allowed(self) -> bool:
        return self.action in {GuardrailAction.ALLOW, GuardrailAction.REDACT}

    @property
    def requires_review(self) -> bool:
        return self.action == GuardrailAction.REVIEW

    @property
    def required_check_failed(self) -> bool:
        """Whether a failed policy caused the final block or review."""
        if self.allowed:
            return False
        for trace in reversed(self.traces):
            if (
                trace.enforced
                and trace.action in {GuardrailAction.BLOCK, GuardrailAction.REVIEW}
                and trace.reason_code == self.reason_code
            ):
                return bool(trace.failure_class or trace.error)
        return False
