import asyncio
import time
from types import SimpleNamespace
from typing import Any

import pytest

from agent_guardrails import (
    ContentDocument,
    GuardrailAction,
    GuardrailBackendError,
    GuardrailContext,
    GuardrailDecision,
    GuardrailEngine,
)
from agent_guardrails.policies.adapters import nemo
from agent_guardrails.policies.adapters.nemo_bedrock import BedrockChatModel
from agent_guardrails.providers._resilience import _request_deadline
from demo_rca.graph import AGENT_CONFIG_PATH
from demo_rca.offline import use_stub_nemo_model

CONTEXT = GuardrailContext(agent_id="test-rca")


async def _check(engine: GuardrailEngine, stage: str) -> GuardrailDecision:
    if stage == "input":
        return await engine.check_input("Why did build 123 fail?", CONTEXT)
    if stage == "context":
        return await engine.check_context(
            [
                ContentDocument(
                    document_id="build-log-123",
                    source="jenkins://build/123/console",
                    text="Build 123 completed the test stage.",
                )
            ],
            CONTEXT,
        )
    return await engine.check_output(
        text="The test stage finished. Evidence: [build-log-123].",
        cited_evidence_ids=["build-log-123"],
        available_evidence_ids=["build-log-123"],
        context=CONTEXT,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stage", "verdicts", "blocked", "failure_class"),
    [
        ("input", ["Maybe.", "No."], False, None),
        ("context", ["", "No."], False, None),
        ("output", ["Maybe.", "Yes."], True, None),
        ("input", ["Maybe.", "Undetermined."], True, "invalid_response"),
    ],
)
async def test_managed_retries_malformed_verdict_once_and_counts_usage(
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    verdicts: list[str],
    blocked: bool,
    failure_class: str | None,
) -> None:
    prompts = []
    deadlines = []
    responses = iter(verdicts)

    async def create(*, model: str, messages: list[dict[str, str]], **kwargs: Any) -> Any:
        prompts.append(messages)
        deadlines.append(_request_deadline.get())
        return SimpleNamespace(
            model=model,
            content=[SimpleNamespace(type="text", text=next(responses))],
            stop_reason="end_turn",
            stop_sequence=None,
            usage=SimpleNamespace(input_tokens=10, output_tokens=3),
        )

    fake_client = SimpleNamespace(messages=SimpleNamespace(create=create))
    monkeypatch.setattr(BedrockChatModel, "_client_instance", lambda _: fake_client)
    monkeypatch.setattr(nemo, "current_simulation", lambda: None)
    monkeypatch.setenv("GUARDRAILS_BEDROCK_REGION", "us-east-1")

    async with GuardrailEngine.for_agent(AGENT_CONFIG_PATH, profile="rca-readonly") as engine:
        started = time.monotonic()
        decision = await _check(engine, stage)

    assert decision.action == (GuardrailAction.BLOCK if blocked else GuardrailAction.ALLOW)
    assert decision.required_check_failed == (failure_class is not None)
    trace = decision.traces[-1]
    assert trace.failure_class == failure_class
    assert (trace.model_calls, trace.input_tokens, trace.output_tokens) == (2, 20, 6)
    initial_prompt, retry_prompt = prompts
    assert initial_prompt == retry_prompt
    initial_deadline, retry_deadline = deadlines
    assert initial_deadline is not None
    assert started < initial_deadline == retry_deadline


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure_class", ["refusal", "truncated", "invalid_request", "auth", "outage"]
)
async def test_managed_does_not_retry_other_model_failures(failure_class: str) -> None:
    calls = []

    def fail(prompt: str) -> bool:
        calls.append(prompt)
        raise GuardrailBackendError(failure_class)

    with use_stub_nemo_model(fail):
        async with GuardrailEngine.for_agent(AGENT_CONFIG_PATH, profile="rca-readonly") as engine:
            decision = await _check(engine, "input")

    assert decision.action == GuardrailAction.BLOCK
    assert len(calls) == 1
    assert decision.traces[-1].model_calls == 1
    if failure_class == "refusal":
        assert decision.reason_code == "NEMO_MODEL_REFUSAL"
        assert not decision.required_check_failed
    else:
        assert decision.traces[-1].failure_class == failure_class
        assert decision.required_check_failed


@pytest.mark.asyncio
async def test_raw_rail_error_without_model_observation_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nemoguardrails.rails.llm.options import RailStatus, RailType

    calls = 0

    async def check_async(**kwargs: Any) -> None:
        nonlocal calls
        calls += 1
        raise GuardrailBackendError("invalid_response")

    async def instance(_: nemo.NeMoRailPolicy) -> tuple[Any, Any, Any]:
        return SimpleNamespace(check_async=check_async), RailType, RailStatus

    monkeypatch.setattr(nemo.NeMoRailPolicy, "_instance", instance)
    async with GuardrailEngine.for_agent(AGENT_CONFIG_PATH, profile="rca-readonly") as engine:
        decision = await _check(engine, "input")
    assert calls == 1
    assert decision.action == GuardrailAction.BLOCK
    assert decision.required_check_failed
    assert decision.traces[-1].model_calls == 0


@pytest.mark.asyncio
async def test_managed_times_out_a_stalled_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    from nemoguardrails.types import LLMResponse

    from agent_guardrails.policies.adapters._nemo_runtime import simulated_model

    calls = 0

    class Model:
        provider_name = "stub"
        provider_url = None

        def __init__(self, model: str) -> None:
            self.model_name = model

        async def generate_async(self, *args: Any, **kwargs: Any) -> LLMResponse:
            nonlocal calls
            calls += 1
            if calls == 2:
                await asyncio.Event().wait()
            return LLMResponse(content="Maybe.", finish_reason="stop")

    monkeypatch.setattr(nemo, "DEFAULT_BEDROCK_TIMEOUT_SECONDS", 0.2)
    with simulated_model(Model):
        async with GuardrailEngine.for_agent(AGENT_CONFIG_PATH, profile="rca-readonly") as engine:
            decision = await _check(engine, "input")

    assert calls == 2
    assert decision.action == GuardrailAction.BLOCK
    assert decision.required_check_failed
    trace = decision.traces[-1]
    assert trace.failure_class == "timeout"
    assert trace.model_calls == 2
