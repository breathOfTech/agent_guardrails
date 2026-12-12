"""Small LangGraph adapters that keep state-shape decisions in the host app."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from agent_guardrails.engine import GuardrailEngine
from agent_guardrails.models import GuardrailContext, TextPayload


def make_input_guardrail_node(
    engine: GuardrailEngine,
    *,
    input_key: str = "user_input",
    safe_input_key: str = "safe_input",
    decision_key: str = "input_guardrail",
    context_factory: Callable[[dict[str, Any]], GuardrailContext],
) -> Callable[[dict[str, Any]], Any]:
    """Create an async node suitable as the first LangGraph node.

    ``safe_input_key`` holds text only when the decision allows it. The entry
    under ``decision_key`` contains only the fields used for routing and audit.
    Apply input checks before graph invocation when checkpointing ingress.
    """

    async def node(state: dict[str, Any]) -> dict[str, Any]:
        raw = state.get(input_key)
        if not isinstance(raw, str):
            raise TypeError(f"state[{input_key!r}] must be a string")
        decision = await engine.check_input(raw, context_factory(state))
        # Blocked or review-pending text never reaches the safe key, even if the
        # host forgets to route on the decision.
        safe_input = ""
        if decision.allowed and isinstance(decision.payload, TextPayload):
            safe_input = decision.payload.text
        return {
            safe_input_key: safe_input,
            decision_key: {
                "action": decision.action.value,
                "reason_code": decision.reason_code,
                "policy_version": decision.policy_version,
                "baseline_enforced": decision.baseline_enforced,
            },
        }

    return node


def route_guardrail(
    state: dict[str, Any],
    *,
    decision_key: str,
    allowed_route: str,
    blocked_route: str,
    review_route: str | None = None,
) -> str:
    decision = state.get(decision_key)
    if not isinstance(decision, dict):
        return blocked_route
    action = decision.get("action")
    if action in {"allow", "redact"}:
        return allowed_route
    if action == "review" and review_route:
        return review_route
    return blocked_route
