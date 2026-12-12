"""Use the SDK's own Claude judge as an alternative LLM backend to NeMo.

The library base always runs its NeMo checks; this agent adds semantic_text and
toxicity policies decided by a registered Bedrock judge (see judge_agent.yaml).
"""

from agent_guardrails import BedrockSemanticJudge, GuardrailEngine, ProviderRegistry

providers = ProviderRegistry()
providers.add_semantic_judge(
    "bedrock-safety",
    BedrockSemanticJudge(aws_region="us-east-1", aws_profile="bedrock_api"),
)

engine = GuardrailEngine.for_agent(
    "examples/judge_agent.yaml",  # agent: scope plus judge-backed checks
    profile="judge-agent",
    providers=providers,
)
