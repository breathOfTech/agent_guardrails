"""Explicit local simulation for the demo and its tests."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from typing import Any

from agent_guardrails.policies.adapters._nemo_runtime import simulated_model

BLOCK_MARKER = "UNSAFE-TEST-CONTENT"
logger = logging.getLogger(__name__)


@contextmanager
def use_stub_nemo_model(
    block_when: Callable[[str], bool | str] | None = None,
) -> Iterator[None]:
    """Use a marked simulation for engines created within the current context."""
    decide = block_when or (lambda prompt: BLOCK_MARKER in prompt)

    class DemoChatModel:
        def __init__(self, model: str) -> None:
            self.model_name = f"stub:{model}"
            self.provider_name = "stub"
            self.provider_url = None

        async def generate_async(self, prompt: Any, **kwargs: Any) -> Any:
            from nemoguardrails.types import LLMResponse

            text = (
                prompt
                if isinstance(prompt, str)
                else " ".join(str(message.content or "") for message in prompt)
            )
            result = decide(text)
            verdict = result if isinstance(result, str) else ("Yes" if result else "No")
            return LLMResponse(content=verdict, finish_reason="stop")

        async def stream_async(self, prompt: Any, **kwargs: Any) -> AsyncIterator[Any]:
            from nemoguardrails.types import LLMResponseChunk

            response = await self.generate_async(prompt, **kwargs)
            yield LLMResponseChunk(delta_content=response.content, finish_reason="stop")

    logger.info("The demo uses simulated safety judgments.")
    with simulated_model(DemoChatModel):
        yield
