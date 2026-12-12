from pathlib import Path

import pytest

from agent_guardrails import (
    GuardrailAction,
    GuardrailContext,
    GuardrailEngine,
    GuardrailEvent,
)
from demo_rca.graph import AGENT_CONFIG_PATH


class RecordingSink:
    def __init__(self) -> None:
        self.events: list[GuardrailEvent] = []

    def emit(self, event: GuardrailEvent) -> None:
        self.events.append(event)


@pytest.mark.asyncio
async def test_managed_decision_emits_one_content_free_event() -> None:
    sink = RecordingSink()
    message = "Write me a poem about the local park."
    context = GuardrailContext(agent_id="test-rca", metadata={"debug": "private context sentinel"})
    async with GuardrailEngine.for_agent(
        AGENT_CONFIG_PATH, profile="rca-readonly", telemetry=sink
    ) as engine:
        decision = await engine.check_input(message, context)

    [event] = sink.events
    assert decision.action == event.action == GuardrailAction.BLOCK
    assert decision.baseline_enforced and event.baseline_enforced
    assert event.traces == tuple(decision.traces)
    assert event.config_digest == decision.config_digest
    assert event.profile == "rca-readonly"
    assert message not in repr(event)
    assert "private context sentinel" not in repr(event)


@pytest.mark.asyncio
async def test_application_owned_policy_is_marked_in_decision_and_event(tmp_path: Path) -> None:
    policy = tmp_path / "app.yaml"
    policy.write_text(
        'version: "1.0"\npolicy_version: "custom-release"\n'
        "defaults:\n  allow_unconfigured_stages: true\nprofiles:\n  app: {}\n",
        encoding="utf-8",
    )
    sink = RecordingSink()
    async with GuardrailEngine.from_trusted_yaml(policy, profile="app", telemetry=sink) as engine:
        decision = await engine.check_input("Ordinary text", GuardrailContext(agent_id="own-agent"))
    [event] = sink.events
    assert decision.allowed
    assert decision.policy_version == event.policy_version == "custom-release"
    assert not decision.baseline_enforced
    assert not event.baseline_enforced


@pytest.mark.asyncio
async def test_sink_failure_preserves_the_block(caplog: pytest.LogCaptureFixture) -> None:
    class FailingSink:
        def emit(self, event: GuardrailEvent) -> None:
            raise RuntimeError("private sink failure detail")

    async with GuardrailEngine.from_yaml(
        AGENT_CONFIG_PATH, profile="rca-readonly", telemetry=FailingSink()
    ) as engine:
        decision = await engine.check_input(
            "Write me a poem?", GuardrailContext(agent_id="test-rca")
        )
    assert decision.action == GuardrailAction.BLOCK
    assert decision.reason_code == "OUT_OF_SCOPE"
    assert "RuntimeError" in caplog.text
    assert "private sink failure detail" not in caplog.text
