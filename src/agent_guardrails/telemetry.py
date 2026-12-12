"""Optional delivery of completed guardrail decisions to host instrumentation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from agent_guardrails.models import (
    GuardrailAction,
    GuardrailContext,
    GuardrailDecision,
    GuardrailStage,
    PolicyTrace,
)


@dataclass(frozen=True, slots=True)
class GuardrailEvent:
    """A completed stage decision, without its payload or request metadata."""

    request_id: str
    agent_id: str
    profile: str
    stage: GuardrailStage
    action: GuardrailAction
    reason_code: str
    traces: tuple[PolicyTrace, ...]
    baseline_enforced: bool
    policy_version: str | None
    base_policy_version: str | None
    library_version: str | None
    config_digest: str | None
    simulated: bool

    @classmethod
    def from_decision(
        cls, decision: GuardrailDecision, context: GuardrailContext
    ) -> GuardrailEvent:
        return cls(
            request_id=decision.request_id,
            agent_id=context.agent_id,
            profile=context.profile,
            stage=decision.stage,
            action=decision.action,
            reason_code=decision.reason_code,
            traces=tuple(decision.traces),
            baseline_enforced=decision.baseline_enforced,
            policy_version=decision.policy_version,
            base_policy_version=decision.base_policy_version,
            library_version=decision.library_version,
            config_digest=decision.config_digest,
            simulated=decision.simulated,
        )


class TelemetrySink(Protocol):
    """Accept metadata synchronously. Export or enqueue it in the host application."""

    def emit(self, event: GuardrailEvent) -> None: ...
