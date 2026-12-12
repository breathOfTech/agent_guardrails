"""Illustrative LangGraph entry-node integration."""

from agent_guardrails import GuardrailContext, GuardrailEngine
from agent_guardrails.integrations.langgraph import make_input_guardrail_node

engine = GuardrailEngine.for_agent(
    "demo/src/demo_rca/guardrails.yaml",  # agent: topics, tools, evidence rules
    profile="rca-readonly",
)

input_guardrail_node = make_input_guardrail_node(
    engine,
    input_key="user_input",
    safe_input_key="safe_input",
    decision_key="input_guardrail",
    context_factory=lambda state: GuardrailContext(
        request_id=state["request_id"],
        agent_id="my-rca-agent",
        profile="rca-readonly",
    ),
)
