"""Built-in policies, grouped by what they protect.

- ``security``: prompt injection, secrets, PII, internal-detail leakage, size limits
- ``topic``: per-agent scope and library-wide restricted topics
- ``behavior``: tool restrictions and action validation
- ``quality``: evidence grounding and retrieval source trust
- ``semantic``: LLM-judged checks, such as toxicity
- ``adapters``: third-party guardrail frameworks (NeMo)

Where a policy runs (input, tool call, output, ...) is decided by the profile
that binds it, not by its package.
"""

from agent_guardrails.policies.adapters.nemo import nemo_rail_factory
from agent_guardrails.policies.behavior.tools import (
    tool_allowlist_factory,
    tool_result_binding_factory,
    tool_risk_factory,
    tool_schema_factory,
)
from agent_guardrails.policies.quality.grounding import grounding_factory, retrieval_trust_factory
from agent_guardrails.policies.security.injection import prompt_injection_factory
from agent_guardrails.policies.security.leakage import internal_details_factory
from agent_guardrails.policies.security.limits import content_size_factory
from agent_guardrails.policies.security.pii import pii_redaction_factory
from agent_guardrails.policies.security.secrets import sensitive_data_factory
from agent_guardrails.policies.semantic.judge import semantic_text_factory
from agent_guardrails.policies.semantic.toxicity import toxicity_factory
from agent_guardrails.policies.topic.scope import topic_denylist_factory, topic_scope_factory

__all__ = [
    "content_size_factory",
    "grounding_factory",
    "internal_details_factory",
    "nemo_rail_factory",
    "pii_redaction_factory",
    "prompt_injection_factory",
    "retrieval_trust_factory",
    "semantic_text_factory",
    "sensitive_data_factory",
    "tool_allowlist_factory",
    "tool_result_binding_factory",
    "tool_risk_factory",
    "tool_schema_factory",
    "topic_denylist_factory",
    "topic_scope_factory",
    "toxicity_factory",
]
