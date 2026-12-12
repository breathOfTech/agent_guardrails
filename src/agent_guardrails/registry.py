"""Built-in policy registry."""

from __future__ import annotations

from agent_guardrails.policies import (
    content_size_factory,
    grounding_factory,
    internal_details_factory,
    nemo_rail_factory,
    pii_redaction_factory,
    prompt_injection_factory,
    retrieval_trust_factory,
    semantic_text_factory,
    sensitive_data_factory,
    tool_allowlist_factory,
    tool_result_binding_factory,
    tool_risk_factory,
    tool_schema_factory,
    topic_denylist_factory,
    topic_scope_factory,
    toxicity_factory,
)
from agent_guardrails.policy import PolicyFactory, PolicyRegistry


def builtin_policy_registry() -> PolicyRegistry:
    registry = PolicyRegistry()
    for category, implementations in _BUILTINS.items():
        for implementation, factory in implementations.items():
            registry.register(implementation, factory, category=category)
    return registry


_BUILTINS: dict[str, dict[str, PolicyFactory]] = {
    "security": {
        "prompt_injection_heuristic": prompt_injection_factory,
        "sensitive_data": sensitive_data_factory,
        "pii_redaction": pii_redaction_factory,
        "internal_details": internal_details_factory,
        "content_size": content_size_factory,
    },
    "topic": {
        "topic_scope": topic_scope_factory,
        "topic_denylist": topic_denylist_factory,
    },
    "behavior": {
        "tool_allowlist": tool_allowlist_factory,
        "tool_schema": tool_schema_factory,
        "tool_risk": tool_risk_factory,
        "tool_result_binding": tool_result_binding_factory,
    },
    "quality": {
        "grounding": grounding_factory,
        "retrieval_trust": retrieval_trust_factory,
    },
    "semantic": {
        "semantic_text": semantic_text_factory,
        "toxicity": toxicity_factory,
    },
    "adapters": {
        "nemo_rail": nemo_rail_factory,
    },
}
