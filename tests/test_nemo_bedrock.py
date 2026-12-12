from types import SimpleNamespace

import pytest

from agent_guardrails.exceptions import GuardrailBackendError
from agent_guardrails.policies.adapters.nemo import NeMoRailPolicy, NeMoSettings
from agent_guardrails.policies.adapters.nemo_bedrock import (
    ENGINE_NAME,
    BedrockChatModel,
    register_bedrock_provider,
)

nemo_types = pytest.importorskip("nemoguardrails.types")


class _Messages:
    def __init__(self, stop_reason: str = "end_turn", text: str = "No") -> None:
        self.request: dict[str, object] = {}
        self.stop_reason = stop_reason
        self.text = text

    async def create(self, **request: object) -> SimpleNamespace:
        self.request = request
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text=self.text),
            ],
            stop_reason=self.stop_reason,
            stop_sequence=None,
            model="anthropic.claude-opus-5-5",
            usage=SimpleNamespace(input_tokens=10, output_tokens=2),
        )


def model_with(messages: _Messages, **params: object) -> BedrockChatModel:
    model = BedrockChatModel(model="anthropic.claude-opus-5-5", aws_region="us-east-1", **params)
    model._client = SimpleNamespace(messages=messages)  # type: ignore[assignment]
    return model


@pytest.mark.asyncio
async def test_generate_returns_text_and_drops_sampling_settings() -> None:
    messages = _Messages(text="Yes")
    model = model_with(messages, temperature=0, max_tokens=3)
    response = await model.generate_async("Should this be blocked?", temperature=0.001)
    assert response.content == "Yes"
    assert response.finish_reason == "stop"
    assert response.usage.input_tokens == 10
    assert response.usage.output_tokens == 2
    assert response.usage.total_tokens == 12
    assert "temperature" not in messages.request
    assert messages.request["max_tokens"] == 1024  # floor for always-on thinking


@pytest.mark.asyncio
async def test_chat_messages_map_system_and_roles() -> None:
    messages = _Messages()
    model = model_with(messages)
    prompt = [
        nemo_types.ChatMessage.from_system("You are a policy checker."),
        nemo_types.ChatMessage.from_user("hello"),
        nemo_types.ChatMessage.from_assistant("hi"),
        nemo_types.ChatMessage.from_user("block?"),
    ]
    await model.generate_async(prompt, stop=["\n"])
    assert messages.request["system"] == "You are a policy checker."
    assert [m["role"] for m in messages.request["messages"]] == ["user", "assistant", "user"]  # type: ignore[index, union-attr]
    assert messages.request["stop_sequences"] == ["\n"]


@pytest.mark.asyncio
async def test_prompt_ending_in_assistant_is_rejected() -> None:
    model = model_with(_Messages())
    with pytest.raises(ValueError, match="end with a user message"):
        await model.generate_async([nemo_types.ChatMessage.from_assistant("prefill")])


@pytest.mark.asyncio
async def test_refusal_raises() -> None:
    model = model_with(_Messages(stop_reason="refusal", text=""))
    with pytest.raises(GuardrailBackendError, match="declined"):
        await model.generate_async("check this")


def test_unknown_parameters_are_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported"):
        BedrockChatModel(model="m", aws_region="us-east-1", base_url="http://x")


def test_registration_is_idempotent() -> None:
    from nemoguardrails.llm.providers import get_provider_names

    register_bedrock_provider()
    register_bedrock_provider()
    assert get_provider_names().count(ENGINE_NAME) == 1


def test_packaged_nemo_config_resolves() -> None:
    policy = NeMoRailPolicy(
        "nemo",
        NeMoSettings(config_path="package:agent_guardrails/defaults/nemo", use_iorails=False),
    )
    assert (policy._config_path / "config.yml").is_file()


def test_require_iorails_needs_use_iorails() -> None:
    with pytest.raises(ValueError, match="require_iorails needs use_iorails"):
        NeMoSettings(config_path="x", use_iorails=False, require_iorails=True)


def test_endpoint_is_validated_and_detected() -> None:
    with pytest.raises(ValueError, match="endpoint"):
        BedrockChatModel(model="m", aws_region="us-east-1", endpoint="bogus")  # type: ignore[arg-type]
    arn = "arn:aws:bedrock:us-east-1:123:application-inference-profile/abc"
    assert BedrockChatModel(model=arn, aws_region="us-east-1")._endpoint == "runtime"
    assert (
        BedrockChatModel(model="global.anthropic.claude-haiku-5-5", aws_region="x")._endpoint
        == "runtime"
    )
    assert BedrockChatModel(model="anthropic.claude-opus-5-5", aws_region="x")._endpoint == "mantle"


@pytest.mark.asyncio
async def test_non_text_content_is_rejected() -> None:
    model = model_with(_Messages())
    message = nemo_types.ChatMessage.from_user("x")
    message.content = [{"type": "image", "source": {}}]
    with pytest.raises(ValueError, match="text content only"):
        await model.generate_async([message])


def test_invalid_bedrock_admission_settings_are_rejected_at_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GUARDRAILS_BEDROCK_QUEUE_TIMEOUT_SECONDS", "invalid")
    with pytest.raises(GuardrailBackendError, match="admission settings are invalid") as failure:
        BedrockChatModel(model="m", aws_region="us-east-1")
    assert failure.value.failure_class == "config"
