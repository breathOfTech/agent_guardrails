"""Apply one application-owned input policy using a local Ollama classifier."""

import argparse
import asyncio
from pathlib import Path

from agent_guardrails import (
    GuardrailContext,
    GuardrailEngine,
    OllamaSemanticJudge,
    ProviderRegistry,
)

providers = ProviderRegistry()
providers.add_semantic_judge(
    "local-safety",
    OllamaSemanticJudge(model="llama3.2:3b"),
)

engine = GuardrailEngine.from_trusted_yaml(
    Path(__file__).with_name("ollama_agent.yaml"),
    profile="local-agent",
    providers=providers,
)


async def check(text: str) -> None:
    async with engine:
        result = await engine.check_input(text, GuardrailContext(agent_id="local-ollama-example"))
        print(result.action.value, result.reason_code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", help="Evaluate text against the locally running Ollama model")
    args = parser.parse_args()
    if args.text is not None:
        asyncio.run(check(args.text))
