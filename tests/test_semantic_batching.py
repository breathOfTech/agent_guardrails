import asyncio
from collections.abc import Sequence
from pathlib import Path

import pytest

from agent_guardrails import (
    GuardrailAction,
    GuardrailContext,
    GuardrailEngine,
    ProviderRegistry,
    SemanticVerdict,
)
from agent_guardrails.config import ResolvedPolicyBinding
from agent_guardrails.models import (
    EnforcementMode,
    FailureMode,
    GuardrailRequest,
    GuardrailStage,
    PolicyOutcome,
    TextPayload,
)
from agent_guardrails.pipeline import CompiledPolicy, GuardrailPipeline
from agent_guardrails.policies.semantic.judge import SemanticPolicySettings, SemanticTextPolicy
from agent_guardrails.policy import GuardrailPolicy
from agent_guardrails.providers.base import SemanticCheck
from agent_guardrails.resources import default_config_path

JUDGE_AGENT = Path(__file__).resolve().parents[1] / "examples" / "judge_agent.yaml"


class BatchJudge:
    """Counts model calls; blocks the policy IDs it is told to."""

    def __init__(self, block: Sequence[str] = (), fail: bool = False) -> None:
        self.calls: list[list[str]] = []
        self.block = set(block)
        self.fail = fail

    async def judge(self, **kwargs: object) -> SemanticVerdict:
        raise AssertionError("batch-capable judges should be asked in batches")

    async def judge_batch(
        self, *, checks: Sequence[SemanticCheck], content: str, context: object
    ) -> dict[str, SemanticVerdict]:
        self.calls.append([check.policy_id for check in checks])
        if self.fail:
            raise RuntimeError("model unavailable")
        return {
            check.policy_id: SemanticVerdict(
                action=GuardrailAction.BLOCK
                if check.policy_id in self.block
                else GuardrailAction.ALLOW,
                reason_code="R",
                confidence=0.9,
            )
            for check in checks
        }

    async def close(self) -> None:
        return None


class SingleJudge:
    """No judge_batch: each check is its own call."""

    def __init__(self) -> None:
        self.calls = 0

    async def judge(self, **kwargs: object) -> SemanticVerdict:
        self.calls += 1
        return SemanticVerdict(action=GuardrailAction.ALLOW, reason_code="R", confidence=0.9)

    async def close(self) -> None:
        return None


class RedactAll(GuardrailPolicy):
    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        return PolicyOutcome(
            action=GuardrailAction.REDACT,
            policy_id=self.policy_id,
            reason_code="REDACTED",
            replacement=TextPayload(text="[redacted]"),
        )


def compiled(
    policy: GuardrailPolicy,
    priority: int,
    mode: EnforcementMode = EnforcementMode.ENFORCE,
    locked: bool = False,
) -> CompiledPolicy:
    binding = ResolvedPolicyBinding(
        stage=GuardrailStage.INPUT,
        id=policy.policy_id,
        implementation="test",
        mode=mode,
        failure_mode=FailureMode.CLOSED,
        timeout_ms=500,
        priority=priority,
        locked=locked,
        settings={},
    )
    return CompiledPolicy(binding=binding, policy=policy)


def semantic(
    policy_id: str,
    judge: object,
    priority: int,
    *,
    mode: EnforcementMode = EnforcementMode.ENFORCE,
    locked: bool = False,
    instruction: str | None = None,
    share: bool = True,
) -> CompiledPolicy:
    settings = SemanticPolicySettings(
        provider="j", instruction=instruction or f"check {policy_id}", share_judge_call=share
    )
    policy = SemanticTextPolicy(policy_id, settings, judge)  # type: ignore[arg-type]
    return compiled(policy, priority, mode, locked)


def request() -> GuardrailRequest:
    return GuardrailRequest(
        stage=GuardrailStage.INPUT,
        payload=TextPayload(text="why did build 5 fail"),
        context=GuardrailContext(agent_id="test"),
    )


@pytest.mark.asyncio
async def test_semantic_checks_in_a_stage_share_one_call() -> None:
    judge = BatchJudge()
    pipeline = GuardrailPipeline([semantic("a", judge, 10), semantic("b", judge, 20)])
    decision = await pipeline.evaluate(request())
    assert decision.action == GuardrailAction.ALLOW
    assert judge.calls == [["a", "b"]]
    assert [trace.batch_size for trace in decision.traces] == [2, 2]


@pytest.mark.asyncio
async def test_each_check_keeps_its_own_verdict() -> None:
    judge = BatchJudge(block=["b"])
    pipeline = GuardrailPipeline([semantic("a", judge, 10), semantic("b", judge, 20)])
    decision = await pipeline.evaluate(request())
    assert decision.action == GuardrailAction.BLOCK
    assert [trace.action for trace in decision.traces] == [
        GuardrailAction.ALLOW,
        GuardrailAction.BLOCK,
    ]
    assert len(judge.calls) == 1


@pytest.mark.asyncio
async def test_redaction_between_checks_triggers_a_fresh_call() -> None:
    judge = BatchJudge()
    pipeline = GuardrailPipeline(
        [semantic("a", judge, 10), compiled(RedactAll("redact"), 15), semantic("b", judge, 20)]
    )
    await pipeline.evaluate(request())
    assert judge.calls == [["a", "b"], ["b"]]


@pytest.mark.asyncio
async def test_failed_shared_call_fails_every_check_closed() -> None:
    judge = BatchJudge(fail=True)
    pipeline = GuardrailPipeline([semantic("a", judge, 10), semantic("b", judge, 20)])
    decision = await pipeline.evaluate(request())
    assert decision.action == GuardrailAction.BLOCK
    assert decision.reason_code == "POLICY_EXECUTION_FAILED"
    assert decision.traces[0].error == "RuntimeError"
    # A provider error is not retried per policy: both fail closed on one call.
    assert judge.calls == [["a", "b"]]


@pytest.mark.asyncio
async def test_judges_without_batching_are_asked_per_check() -> None:
    judge = SingleJudge()
    pipeline = GuardrailPipeline([semantic("a", judge, 10), semantic("b", judge, 20)])
    await pipeline.evaluate(request())
    assert judge.calls == 2


@pytest.mark.asyncio
async def test_pending_shared_call_is_cancelled_when_the_stage_ends() -> None:
    started = asyncio.Event()

    class SlowJudge(BatchJudge):
        async def judge_batch(self, **kwargs: object) -> dict[str, SemanticVerdict]:
            started.set()
            await asyncio.sleep(60)
            raise AssertionError("unreachable")

    judge = SlowJudge()
    first = semantic("a", judge, 10)
    first = CompiledPolicy(
        binding=first.binding.model_copy(update={"timeout_ms": 20}), policy=first.policy
    )
    pipeline = GuardrailPipeline([first, semantic("b", judge, 20)])
    decision = await asyncio.wait_for(pipeline.evaluate(request()), timeout=2)
    assert started.is_set()
    assert decision.traces[0].error == "timeout"


@pytest.mark.asyncio
async def test_agent_judge_checks_make_one_call_per_stage() -> None:
    judge = BatchJudge()
    providers = ProviderRegistry()
    providers.add_semantic_judge("bedrock-safety", judge)
    engine = GuardrailEngine.from_yaml(
        default_config_path(), JUDGE_AGENT, profile="judge-agent", providers=providers
    )
    try:
        await engine.check_input("why did build 5 fail", GuardrailContext(agent_id="t"))
        assert judge.calls == [["agent.input_toxicity", "agent.semantic_safety"]]
        await engine.check_output(
            text="Done. Evidence: [log-1].",
            cited_evidence_ids=["log-1"],
            available_evidence_ids=["log-1"],
            context=GuardrailContext(agent_id="t"),
        )
        assert judge.calls[1:] == [["agent.output_toxicity"]]
    finally:
        await engine.close()


class FailFor(BatchJudge):
    """Fails any call that includes the given policy."""

    def __init__(self, failing: str) -> None:
        super().__init__()
        self.failing = failing

    async def judge_batch(
        self, *, checks: Sequence[SemanticCheck], content: str, context: object
    ) -> dict[str, SemanticVerdict]:
        if any(check.policy_id == self.failing for check in checks):
            self.calls.append([check.policy_id for check in checks])
            raise ValueError("bad verdict for this check")
        return await super().judge_batch(checks=checks, content=content, context=context)


@pytest.mark.asyncio
async def test_audit_policies_never_share_a_call_with_enforced_ones() -> None:
    judge = FailFor("audit")
    pipeline = GuardrailPipeline(
        [
            semantic("enforced", judge, 10),
            semantic("audit", judge, 20, mode=EnforcementMode.AUDIT),
        ]
    )
    decision = await pipeline.evaluate(request())
    assert decision.action == GuardrailAction.ALLOW
    assert judge.calls == [["enforced"], ["audit"]]


@pytest.mark.asyncio
async def test_one_bad_check_does_not_fail_the_others() -> None:
    judge = FailFor("bad")
    pipeline = GuardrailPipeline(
        [
            semantic("good", judge, 10),
            semantic("bad", judge, 20),
        ]
    )
    decision = await pipeline.evaluate(request())
    assert decision.traces[0].action == GuardrailAction.ALLOW
    assert decision.traces[0].batch_size == 1
    assert decision.traces[1].error == "ValueError"


@pytest.mark.asyncio
async def test_locked_and_agent_policies_are_judged_separately() -> None:
    judge = BatchJudge()
    pipeline = GuardrailPipeline(
        [
            semantic("library", judge, 10, locked=True),
            semantic("agent", judge, 20),
        ]
    )
    await pipeline.evaluate(request())
    assert judge.calls == [["library"], ["agent"]]


@pytest.mark.asyncio
async def test_policy_can_opt_out_of_shared_calls() -> None:
    judge = BatchJudge()
    pipeline = GuardrailPipeline(
        [semantic("a", judge, 10), semantic("isolated", judge, 20, share=False)]
    )
    await pipeline.evaluate(request())
    assert judge.calls == [["a"], ["isolated"]]


@pytest.mark.asyncio
async def test_batches_are_split_to_fit_judge_limits() -> None:
    class LimitedJudge(BatchJudge):
        max_batch_instruction_chars = 20_000

    judge = LimitedJudge()
    big = "x" * 9_000
    pipeline = GuardrailPipeline(
        [semantic(name, judge, 10 + i, instruction=big) for i, name in enumerate("abcd")]
    )
    decision = await pipeline.evaluate(request())
    assert decision.action == GuardrailAction.ALLOW
    assert judge.calls == [["a", "b"], ["c", "d"]]


@pytest.mark.asyncio
async def test_per_check_fallback_cancels_sibling_calls() -> None:
    from agent_guardrails.providers.base import judge_all

    finished: list[str] = []

    class Mixed:
        async def judge(self, *, policy_id: str, **kwargs: object) -> SemanticVerdict:
            if policy_id == "fails":
                raise RuntimeError("bad")
            await asyncio.sleep(0.2)
            finished.append(policy_id)
            raise AssertionError("should have been cancelled")

        async def close(self) -> None:
            return None

    with pytest.raises(RuntimeError, match="bad"):
        await judge_all(
            Mixed(),  # type: ignore[arg-type]
            [SemanticCheck("slow", "x"), SemanticCheck("fails", "y")],
            "content",
            GuardrailContext(agent_id="t"),
        )
    await asyncio.sleep(0.3)
    assert finished == []
