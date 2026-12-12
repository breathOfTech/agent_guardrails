"""App-owned metrics and readiness for completed guardrail decisions."""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass, field

from agent_guardrails import GuardrailAction, GuardrailEvent

READINESS_AGENT_ID = "rca-readiness"

_READINESS_FAILURES = frozenset(
    {"auth", "config", "outage", "timeout", "circuit_open", "unavailable"}
)
_FAILURES = {
    "auth",
    "throttled",
    "timeout",
    "outage",
    "overloaded",
    "circuit_open",
    "invalid_request",
    "invalid_response",
    "truncated",
    "refusal",
    "config",
    "unavailable",
    "prompt_too_large",
    "rail_error",
    "execution",
    "startup",
    "other",
}


@dataclass(slots=True)
class Readiness:
    available: bool = False
    failure_generation: int = 0
    recheck_requested: asyncio.Event = field(default_factory=asyncio.Event)

    def backend_failed(self, kind: str) -> None:
        if kind in _READINESS_FAILURES:
            self.failure_generation += 1
            self.recheck_requested.set()


@dataclass(slots=True)
class DemoMetrics:
    decisions: Counter[tuple[str, str]] = field(default_factory=Counter)
    failures: Counter[str] = field(default_factory=Counter)
    latency_count: int = 0
    latency_sum: float = 0.0
    rail_model_calls: Counter[str] = field(default_factory=Counter)
    model_input_tokens: int = 0
    model_output_tokens: int = 0
    readiness: Readiness | None = None

    def failure(self, kind: str, *, verify_backend: bool = False) -> None:
        self.failures[kind if kind in _FAILURES else "other"] += 1
        if verify_backend and self.readiness is not None:
            self.readiness.backend_failed(kind)

    def emit(self, event: GuardrailEvent) -> None:
        """Record metadata from completed checks in traffic handled by the app."""
        if event.agent_id == READINESS_AGENT_ID:
            return
        self.decisions[event.stage.value, event.action.value] += 1
        for trace in event.traces:
            if trace.model_calls:
                self.rail_model_calls["offline" if trace.simulated else "live"] += trace.model_calls
            self.model_input_tokens += trace.input_tokens
            self.model_output_tokens += trace.output_tokens
            failure = trace.failure_class
            if failure or trace.error:
                self.failure(
                    failure or "other",
                    verify_backend=trace.enforced
                    and trace.implementation == "nemo_rail"
                    and not trace.simulated
                    and trace.action in {GuardrailAction.BLOCK, GuardrailAction.REVIEW},
                )

    def render(self) -> str:
        lines = [
            "# TYPE guardrail_decisions_total counter",
            *(
                f'guardrail_decisions_total{{stage="{stage}",action="{action}"}} {value}'
                for (stage, action), value in sorted(self.decisions.items())
            ),
            "# TYPE guardrail_failures_total counter",
            *(
                f'guardrail_failures_total{{class="{kind}"}} {value}'
                for kind, value in sorted(self.failures.items())
            ),
            "# TYPE guardrail_request_duration_seconds summary",
            f"guardrail_request_duration_seconds_count {self.latency_count}",
            f"guardrail_request_duration_seconds_sum {self.latency_sum:.6f}",
            "# TYPE guardrail_rail_model_calls_total counter",
            *(
                f'guardrail_rail_model_calls_total{{mode="{mode}"}} {value}'
                for mode, value in sorted(self.rail_model_calls.items())
            ),
            "# TYPE guardrail_model_tokens_total counter",
            f'guardrail_model_tokens_total{{direction="input"}} {self.model_input_tokens}',
            f'guardrail_model_tokens_total{{direction="output"}} {self.model_output_tokens}',
        ]
        return "\n".join(lines) + "\n"
