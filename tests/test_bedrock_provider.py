import pytest

from agent_guardrails import GuardrailAction, GuardrailContext, SemanticVerdict
from agent_guardrails.exceptions import GuardrailBackendError
from agent_guardrails.providers.base import SemanticCheck
from agent_guardrails.providers.bedrock import BedrockSemanticJudge, _BatchOutput, _JudgeOutput


def test_bedrock_defaults() -> None:
    judge = BedrockSemanticJudge(aws_region="us-east-1", aws_profile="bedrock_api")
    assert judge.model == "anthropic.claude-opus-5-5"
    assert judge.effort == "low"


def test_bedrock_requires_region() -> None:
    with pytest.raises(ValueError, match="region"):
        BedrockSemanticJudge(aws_region="")


def test_bedrock_rejects_unknown_effort() -> None:
    with pytest.raises(ValueError, match="effort"):
        BedrockSemanticJudge(aws_region="us-east-1", effort="extreme")  # type: ignore[arg-type]


def test_bedrock_rejects_out_of_range_timeout() -> None:
    with pytest.raises(ValueError, match="timeout_seconds"):
        BedrockSemanticJudge(aws_region="us-east-1", timeout_seconds=500)


class _Response:
    def __init__(self, stop_reason: str, parsed_output: object) -> None:
        self.stop_reason = stop_reason
        self.parsed_output = parsed_output


class _Messages:
    def __init__(self, response: _Response) -> None:
        self.response = response
        self.kwargs: dict[str, object] = {}

    async def parse(self, **kwargs: object) -> _Response:
        self.kwargs = kwargs
        return self.response


class _Client:
    def __init__(self, response: _Response) -> None:
        self.messages = _Messages(response)

    async def close(self) -> None:
        pass


def _judge_with(response: _Response) -> BedrockSemanticJudge:
    judge = BedrockSemanticJudge(aws_region="us-east-1")
    judge._client = _Client(response)  # type: ignore[assignment]
    return judge


async def _run(judge: BedrockSemanticJudge) -> SemanticVerdict:
    return await judge.judge(
        policy_id="p",
        policy_instruction="classify",
        content="hello",
        context=GuardrailContext(agent_id="test"),
    )


def _verdict(policy_id: str, action: str = "allow") -> _JudgeOutput:
    return _JudgeOutput(policy_id=policy_id, action=action, reason_code="R", confidence=0.9)


@pytest.mark.asyncio
async def test_bedrock_judge_maps_model_output_to_verdict() -> None:
    output = _BatchOutput(verdicts=[_verdict("p", "block")])
    judge = _judge_with(_Response("end_turn", output))
    verdict = await _run(judge)
    assert verdict.action == GuardrailAction.BLOCK
    assert verdict.reason_code == "R"
    assert verdict.safe_message == ""
    assert judge._client.messages.kwargs["output_format"] is _BatchOutput  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_bedrock_batch_answers_every_check_in_one_call() -> None:
    output = _BatchOutput(verdicts=[_verdict("a"), _verdict("b", "block")])
    judge = _judge_with(_Response("end_turn", output))
    verdicts = await judge.judge_batch(
        checks=[SemanticCheck("a", "first"), SemanticCheck("b", "second")],
        content="hello",
        context=GuardrailContext(agent_id="test"),
    )
    assert verdicts["b"].action == GuardrailAction.BLOCK
    system = judge._client.messages.kwargs["system"]  # type: ignore[union-attr]
    assert "Policy ID: a" in system and "Policy ID: b" in system


@pytest.mark.asyncio
@pytest.mark.parametrize("returned", [["a"], ["a", "a"], ["a", "c"]])
async def test_bedrock_batch_requires_one_verdict_per_check(returned: list[str]) -> None:
    judge = _judge_with(
        _Response("end_turn", _BatchOutput(verdicts=[_verdict(item) for item in returned]))
    )
    with pytest.raises(GuardrailBackendError, match="exactly one verdict"):
        await judge.judge_batch(
            checks=[SemanticCheck("a", "first"), SemanticCheck("b", "second")],
            content="hello",
            context=GuardrailContext(agent_id="test"),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stop_reason", "parsed", "message"),
    [
        ("refusal", None, "declined"),
        ("max_tokens", None, "truncated"),
        ("end_turn", None, "no semantic verdict"),
    ],
)
async def test_bedrock_judge_raises_on_unusable_responses(
    stop_reason: str, parsed: object, message: str
) -> None:
    with pytest.raises(GuardrailBackendError, match=message):
        await _run(_judge_with(_Response(stop_reason, parsed)))


def test_nemo_bedrock_retries_fit_inside_the_base_timeout() -> None:
    from agent_guardrails.config import load_configs, resolve_profile
    from agent_guardrails.policies.adapters.nemo_bedrock import BedrockChatModel
    from demo_rca.graph import DEFAULT_CONFIG_PATHS

    model = BedrockChatModel(model="anthropic.claude-opus-5-5", aws_region="us-east-1")
    profile = resolve_profile(load_configs(*DEFAULT_CONFIG_PATHS), "rca-readonly")
    binding = next(b for b in profile.bindings if b.id == "input.nemo_safety")
    assert model._timeout * 1000 < binding.timeout_ms


def test_invalid_bedrock_admission_settings_are_rejected_at_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GUARDRAILS_BEDROCK_QUEUE_TIMEOUT_SECONDS", "invalid")
    with pytest.raises(GuardrailBackendError, match="admission settings are invalid") as failure:
        BedrockSemanticJudge(aws_region="us-east-1")
    assert failure.value.failure_class == "config"
