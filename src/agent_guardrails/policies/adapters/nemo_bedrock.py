"""Claude on Amazon Bedrock as a NeMo Guardrails model provider.

NeMo's LLM-based rails (self check input/output and similar) need a model. This
provider lets a NeMo config use the same Bedrock access as this SDK's semantic
judge, without NeMo's LangChain integration:

    models:
      - type: main
        engine: amazon_bedrock
        model: anthropic.claude-opus-5-5
        parameters:                  # all optional; see BedrockChatModel
          aws_region: us-east-1
          aws_profile: bedrock_api

``register_bedrock_provider()`` makes the ``amazon_bedrock`` engine available; the
``nemo_rail`` policy calls it before loading a NeMo config.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any, Literal

from agent_guardrails.exceptions import GuardrailBackendError, ModelUsage
from agent_guardrails.providers._resilience import bedrock_calls, validate_bedrock_configuration

if TYPE_CHECKING:
    from anthropic import AsyncAnthropicBedrock, AsyncAnthropicBedrockMantle

ENGINE_NAME = "amazon_bedrock"
DEFAULT_TIMEOUT_SECONDS = 20.0

# Sampling settings are rejected by current Claude models; NeMo's rail
# templates often send them, so they are dropped rather than forwarded.
_DROPPED = frozenset({"temperature", "top_p", "top_k", "n", "mode", "streaming"})
# Thinking is always on and counts toward max_tokens, so very small NeMo
# budgets (a yes/no rail asks for 3-64 tokens) would truncate the answer.
_MIN_MAX_TOKENS = 1024


class BedrockChatModel:
    """NeMo ``LLMModel`` implementation backed by the Anthropic Bedrock client.

    Region and profile fall back to ``GUARDRAILS_BEDROCK_REGION`` /
    ``GUARDRAILS_BEDROCK_AWS_PROFILE``, then ``AWS_REGION`` and the default AWS
    credential chain, so a config shipped with the library need not hard-code
    where each deployment runs.
    """

    def __init__(
        self,
        *,
        model: str,
        aws_region: str | None = None,
        aws_profile: str | None = None,
        effort: Literal["low", "medium", "high", "xhigh", "max"] = "low",
        max_tokens: int = _MIN_MAX_TOKENS,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = 1,
        endpoint: Literal["mantle", "runtime"] | None = None,
        **ignored: Any,
    ) -> None:
        unknown = set(ignored) - _DROPPED
        if unknown:
            raise ValueError(f"unsupported amazon_bedrock parameters: {sorted(unknown)}")
        region = resolve_region(aws_region)
        if not model or not region:
            raise ValueError(
                "amazon_bedrock needs a model and a region (aws_region, "
                "GUARDRAILS_BEDROCK_REGION, AWS_REGION, or AWS_DEFAULT_REGION)"
            )
        self._model = model
        self._region = region
        self._profile = aws_profile or os.getenv("GUARDRAILS_BEDROCK_AWS_PROFILE") or None
        self._effort = effort
        self._max_tokens = max(max_tokens, _MIN_MAX_TOKENS)
        if not 0.05 <= timeout_seconds <= 120:
            raise ValueError("timeout_seconds must be between 0.05 and 120")
        if not 0 <= max_retries <= 5:
            raise ValueError("max_retries must be between 0 and 5")
        self._timeout = timeout_seconds
        self._max_retries = max_retries
        # Bedrock serves Claude through two endpoints. Inference-profile IDs
        # ("global.anthropic...", "us.anthropic...") use bedrock-runtime; plain
        # IDs ("anthropic.claude-...") use the Messages-API (Mantle) endpoint.
        if endpoint not in (None, "mantle", "runtime"):
            raise ValueError("endpoint must be 'mantle' or 'runtime'")
        self._endpoint = endpoint or (
            "runtime" if model.startswith("arn:") or ".anthropic." in model else "mantle"
        )
        validate_bedrock_configuration()
        self._client: AsyncAnthropicBedrock | AsyncAnthropicBedrockMantle | None = None

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def provider_name(self) -> str:
        return ENGINE_NAME

    @property
    def provider_url(self) -> str | None:
        return None

    async def generate_async(
        self, prompt: Any, *, stop: list[str] | None = None, **kwargs: Any
    ) -> Any:
        from nemoguardrails.types import LLMResponse, UsageInfo

        system, messages = _to_anthropic(prompt)
        request: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max(int(kwargs.get("max_tokens") or 0), self._max_tokens),
            "output_config": {"effort": self._effort},
            "messages": messages,
        }
        if system:
            request["system"] = system
        if stop:
            request["stop_sequences"] = stop
        response = await bedrock_calls.run(
            (self._region, self._profile, self._endpoint, self._model),
            lambda: self._client_instance().messages.create(**request),
            timeout_seconds=self._timeout,
            max_retries=self._max_retries,
        )
        usage = ModelUsage(
            model_calls=1,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
        if response.stop_reason == "refusal":
            raise GuardrailBackendError(
                "refusal", "Bedrock model declined the NeMo rail prompt", usage=usage
            )
        if response.stop_reason == "max_tokens":
            raise GuardrailBackendError(
                "truncated", "Bedrock truncated the NeMo rail verdict", usage=usage
            )
        if response.stop_reason not in {"end_turn", "stop_sequence"}:
            raise GuardrailBackendError(
                "invalid_response", "Bedrock returned an incomplete verdict", usage=usage
            )
        text = "".join(block.text for block in response.content if block.type == "text")
        if not text.strip():
            raise GuardrailBackendError(
                "invalid_response", "Bedrock returned an empty verdict", usage=usage
            )
        return LLMResponse(
            content=text,
            model=response.model,
            finish_reason=_FINISH_REASONS.get(response.stop_reason or "", "other"),
            stop_sequence=response.stop_sequence,
            request_id=getattr(response, "_request_id", None),
            usage=UsageInfo(
                input_tokens=usage["input_tokens"],
                output_tokens=usage["output_tokens"],
                total_tokens=usage["input_tokens"] + usage["output_tokens"],
            ),
        )

    async def stream_async(
        self, prompt: Any, *, stop: list[str] | None = None, **kwargs: Any
    ) -> AsyncIterator[Any]:
        # Rails need the whole verdict, so a single chunk is enough.
        from nemoguardrails.types import LLMResponseChunk

        response = await self.generate_async(prompt, stop=stop, **kwargs)
        yield LLMResponseChunk(
            delta_content=response.content,
            model=response.model,
            finish_reason=response.finish_reason,
            usage=response.usage,
        )

    def _client_instance(self) -> AsyncAnthropicBedrock | AsyncAnthropicBedrockMantle:
        if self._client is None:
            try:
                from anthropic import AsyncAnthropicBedrock, AsyncAnthropicBedrockMantle
            except ImportError as exc:
                raise GuardrailBackendError(
                    "config", "the amazon_bedrock NeMo engine requires the 'bedrock' extra"
                ) from exc
            client_class = (
                AsyncAnthropicBedrock
                if self._endpoint == "runtime"
                else AsyncAnthropicBedrockMantle
            )
            self._client = client_class(
                aws_region=self._region,
                aws_profile=self._profile,
                timeout=self._timeout,
                max_retries=0,
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None


def resolve_region(configured: str | None) -> str | None:
    return (
        configured
        or os.getenv("GUARDRAILS_BEDROCK_REGION")
        or os.getenv("AWS_REGION")
        or os.getenv("AWS_DEFAULT_REGION")
        or None
    )


def register_bedrock_provider() -> None:
    """Ensure the reserved Bedrock engine uses the SDK's real provider."""
    from nemoguardrails.llm.providers import register_provider

    register_provider(ENGINE_NAME, BedrockChatModel)


_FINISH_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}


def _to_anthropic(prompt: Any) -> tuple[str, list[dict[str, str]]]:
    """Convert a NeMo prompt (text or ChatMessage list) to Messages API input."""
    if isinstance(prompt, str):
        return "", [{"role": "user", "content": prompt}]
    system: list[str] = []
    messages: list[dict[str, str]] = []
    for message in prompt:
        role = getattr(message.role, "value", message.role)
        content = message.content
        if isinstance(content, list):
            if any(
                not isinstance(part, dict) or part.get("type", "text") != "text" for part in content
            ):
                raise ValueError("amazon_bedrock rails accept text content only")
            content = "".join(part.get("text", "") for part in content)
        text = content or ""
        if role == "system":
            system.append(text)
        elif role == "assistant":
            messages.append({"role": "assistant", "content": text})
        else:  # user and tool messages are both content for the model to read
            messages.append({"role": "user", "content": text})
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("a NeMo prompt must end with a user message")
    return "\n\n".join(system), messages
