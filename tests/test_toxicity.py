from pathlib import Path

import pytest
from pydantic import ValidationError

from agent_guardrails import (
    GuardrailAction,
    GuardrailContext,
    GuardrailEngine,
    GuardrailStage,
    ProviderRegistry,
    SemanticVerdict,
    TextPayload,
)
from agent_guardrails.models import GuardrailRequest
from agent_guardrails.policies.semantic.toxicity import ToxicityPolicy, ToxicitySettings
from agent_guardrails.resources import default_config_path

JUDGE_AGENT = Path(__file__).resolve().parents[1] / "examples" / "judge_agent.yaml"


class RecordingJudge:
    def __init__(self, action: str, confidence: float = 0.9) -> None:
        self.verdict = SemanticVerdict(
            action=GuardrailAction(action), reason_code="HARASSMENT", confidence=confidence
        )
        self.instruction = ""

    async def judge(self, *, policy_instruction: str, **kwargs: object) -> SemanticVerdict:
        self.instruction = policy_instruction
        return self.verdict

    async def close(self) -> None:
        return None


def request(text: str = "some text") -> GuardrailRequest:
    return GuardrailRequest(
        stage=GuardrailStage.INPUT,
        payload=TextPayload(text=text),
        context=GuardrailContext(agent_id="test"),
    )


async def evaluate(judge: RecordingJudge, **settings: object):
    policy = ToxicityPolicy(
        "toxicity", ToxicitySettings.model_validate({"provider": "j", **settings}), judge
    )
    return await policy.evaluate(request())


@pytest.mark.asyncio
async def test_toxic_content_is_blocked_with_stable_reason() -> None:
    outcome = await evaluate(RecordingJudge("block"))
    assert outcome.action == GuardrailAction.BLOCK
    assert outcome.reason_code == "TOXIC_CONTENT"


@pytest.mark.asyncio
async def test_clean_content_is_allowed() -> None:
    outcome = await evaluate(RecordingJudge("allow"))
    assert outcome.action == GuardrailAction.ALLOW
    assert outcome.reason_code == "NOT_TOXIC"


@pytest.mark.asyncio
async def test_uncertain_judge_stays_review() -> None:
    outcome = await evaluate(RecordingJudge("review"))
    assert outcome.action == GuardrailAction.REVIEW
    assert outcome.reason_code == "TOXICITY_UNCERTAIN"


@pytest.mark.asyncio
async def test_review_action_is_respected() -> None:
    outcome = await evaluate(RecordingJudge("block"), action="review")
    assert outcome.action == GuardrailAction.REVIEW
    assert outcome.reason_code == "TOXIC_CONTENT"


@pytest.mark.asyncio
async def test_low_confidence_allow_is_escalated() -> None:
    outcome = await evaluate(RecordingJudge("allow", confidence=0.3))
    assert outcome.action == GuardrailAction.REVIEW
    assert outcome.reason_code == "SEMANTIC_LOW_CONFIDENCE"


@pytest.mark.asyncio
async def test_instruction_lists_categories_and_exempts_technical_language() -> None:
    judge = RecordingJudge("allow")
    await evaluate(judge, categories=["doxxing"])
    assert "doxxing" in judge.instruction
    assert "kill the process" in judge.instruction


def test_allow_is_not_a_valid_toxic_action() -> None:
    with pytest.raises(ValidationError):
        ToxicitySettings(provider="j", action=GuardrailAction.ALLOW)


@pytest.mark.asyncio
async def test_toxicity_runs_on_input_and_output() -> None:
    providers = ProviderRegistry()
    providers.add_semantic_judge("bedrock-safety", RecordingJudge("allow"))
    engine = GuardrailEngine.from_yaml(
        default_config_path(), JUDGE_AGENT, profile="judge-agent", providers=providers
    )
    try:
        decision = await engine.check_input(
            "why did build 5 fail", GuardrailContext(agent_id="test")
        )
        traces = {trace.policy_id: trace for trace in decision.traces}
        assert traces["agent.input_toxicity"].category == "semantic"
        assert traces["input.secrets"].category == "security"
        assert traces["input.restricted_topics"].category == "topic"
        assert traces["input.nemo_safety"].category == "adapters"
        output = await engine.check_output(
            text="Done. Evidence: [log-1].",
            cited_evidence_ids=["log-1"],
            available_evidence_ids=["log-1"],
            context=GuardrailContext(agent_id="test"),
        )
        assert "agent.output_toxicity" in {trace.policy_id for trace in output.traces}
    finally:
        await engine.close()
