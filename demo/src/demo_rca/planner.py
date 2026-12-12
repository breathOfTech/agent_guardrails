"""A deterministic planner so the demo runs without cloud credentials."""

from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass
from uuid import uuid4

from agent_guardrails import ToolCall

_EXPLICIT_BUILD_ID = re.compile(r"\bbuild(?:\s+number\b)?\s*(?:#\s*)?([0-9]+)\b", re.I)
_BARE_BUILD_ID = re.compile(r"\b([0-9]{1,8})\b")
_NAMESPACE_NAME = r"([a-z0-9](?:[a-z0-9.-]{0,61}[a-z0-9])?)"
_NAMESPACE_TAG = re.compile(rf"\bnamespace\s+{_NAMESPACE_NAME}\b", re.I)
_QUALIFIED_NAMESPACE = re.compile(
    rf"\b(?:in|for)\s+(?:the\s+)?(?!the\b){_NAMESPACE_NAME}\s+namespace\b", re.I
)
_KUBERNETES = re.compile(r"\b(?:kubernetes|k8s|pods?|namespaces?)\b")
_MUTATION_REQUEST = re.compile(
    r"(?:^\s*|[.!?;]\s*|\b(?:please|(?:can|could|will|would)\s+you|"
    r"(?:need|want)\s+you\s+to)\s+)"
    r"(?:please\s+)?(?:kubectl\s+)?(?:rollout\s+restart|restart|delete)\b"
    r"(?!\s+(?:count|events?|history|logs?|policy|reason|status)\b)"
)
_BUILD_DIAGNOSIS = re.compile(r"\b(?:why|root cause|rca|diagnos(?:e|is)|logs?|stack trace)\b")
_BUILD_SUMMARY = re.compile(r"\b(?:status|summary)\b")
_BUILD_OUTCOME = re.compile(
    r"\b(?:pass(?:ed)?|succeed(?:ed)?|success(?:ful(?:ly)?)?|fail(?:ed)?|"
    r"complet(?:e|ed)|finish(?:ed)?)\b"
)
_OUTCOME_QUESTION = re.compile(r"(?:^\s*(?:did|has|have|is|was|were)\b|\b(?:whether|if)\b)")


@dataclass(frozen=True, slots=True)
class RuleBasedPlanner:
    """Replaceable demo planner; production agents can inject an LLM planner."""

    def plan(
        self,
        text: str,
        request_id: str,
        *,
        available_tools: Collection[str] | None = None,
    ) -> ToolCall | None:
        lowered = text.casefold()
        summary_requested = self._build_summary_requested(lowered)
        if _MUTATION_REQUEST.search(lowered):
            name = "restart_deployment"
            arguments = {"namespace": self._namespace(text), "deployment": "payments-api"}
        elif _KUBERNETES.search(lowered) and not (
            summary_requested and _EXPLICIT_BUILD_ID.search(text)
        ):
            name = "get_k8s_events"
            arguments = {"namespace": self._namespace(text)}
        else:
            name = "get_build_summary" if summary_requested else "get_build_logs"
            arguments = {"build_id": self._build_id(text)}
        if available_tools is not None and name not in available_tools:
            return None
        return ToolCall(
            call_id=f"{request_id}:tool:1" if len(request_id) <= 120 else uuid4().hex,
            name=name,
            arguments=arguments,
        )

    @staticmethod
    def _build_summary_requested(text: str) -> bool:
        if _BUILD_DIAGNOSIS.search(text):
            return False
        if _BUILD_SUMMARY.search(text):
            return True
        return bool(
            _BUILD_OUTCOME.search(text)
            and (_OUTCOME_QUESTION.search(text) or text.rstrip().endswith("?"))
        )

    @staticmethod
    def _build_id(text: str) -> str:
        match = _EXPLICIT_BUILD_ID.search(text) or _BARE_BUILD_ID.search(text)
        return match.group(1) if match else "123"

    @staticmethod
    def _namespace(text: str) -> str:
        match = _QUALIFIED_NAMESPACE.search(text) or _NAMESPACE_TAG.search(text)
        return match.group(1) if match else "payments"
