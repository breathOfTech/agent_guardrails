"""Public exceptions with customer-safe messages."""

from __future__ import annotations

from typing import TypedDict

from agent_guardrails.models import GuardrailDecision


class ModelUsage(TypedDict):
    model_calls: int
    input_tokens: int
    output_tokens: int


class GuardrailError(RuntimeError):
    """Base exception for the SDK."""


class GuardrailConfigurationError(GuardrailError):
    """The trusted deployment configuration is invalid."""


class GuardrailBackendError(GuardrailError):
    """A backend failed to make a decision, optionally after consuming model usage."""

    def __init__(
        self,
        failure_class: str,
        message: str = "A safety backend failed.",
        *,
        usage: ModelUsage | None = None,
    ) -> None:
        super().__init__(message)
        self.failure_class = failure_class
        self.usage = usage


class GuardrailBlockedError(GuardrailError):
    """A mandatory policy blocked the operation."""

    def __init__(self, decision: GuardrailDecision) -> None:
        super().__init__(decision.safe_message or "The request was blocked by a safety policy.")
        self.decision = decision


class GuardrailReviewRequiredError(GuardrailError):
    """A policy requires explicit review or approval."""

    def __init__(self, decision: GuardrailDecision) -> None:
        super().__init__(decision.safe_message or "The request requires review.")
        self.decision = decision
