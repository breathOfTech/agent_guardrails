import asyncio

import pytest

from agent_guardrails.config import ResolvedPolicyBinding
from agent_guardrails.models import (
    EnforcementMode,
    FailureMode,
    GuardrailAction,
    GuardrailContext,
    GuardrailRequest,
    GuardrailStage,
    PolicyOutcome,
    RiskLevel,
    TextPayload,
    ToolApproval,
    ToolCall,
    ToolCallPayload,
)
from agent_guardrails.pipeline import CompiledPolicy, GuardrailPipeline
from agent_guardrails.policies.behavior.tools import (
    ToolRiskPolicy,
    ToolRiskSettings,
    ToolSchemaPolicy,
    ToolSchemaSettings,
)
from agent_guardrails.policy import GuardrailPolicy


class ExplodingPolicy(GuardrailPolicy):
    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        del request
        raise RuntimeError("do not leak this detail")


class RedactPolicy(GuardrailPolicy):
    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        assert isinstance(request.payload, TextPayload)
        return PolicyOutcome(
            action=GuardrailAction.REDACT,
            policy_id=self.policy_id,
            reason_code="TEST_REDACTED",
            replacement=TextPayload(text=request.payload.text.replace("secret", "[redacted]")),
        )


class ObservePolicy(GuardrailPolicy):
    def __init__(self, policy_id: str) -> None:
        super().__init__(policy_id)
        self.seen = ""

    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        assert isinstance(request.payload, TextPayload)
        self.seen = request.payload.text
        return PolicyOutcome(
            action=GuardrailAction.ALLOW,
            policy_id=self.policy_id,
            reason_code="OBSERVED",
        )


def binding(
    policy_id: str,
    *,
    priority: int = 100,
    failure_mode: FailureMode = FailureMode.CLOSED,
    mode: EnforcementMode = EnforcementMode.ENFORCE,
    timeout_ms: int = 500,
    stage: GuardrailStage = GuardrailStage.INPUT,
) -> ResolvedPolicyBinding:
    return ResolvedPolicyBinding(
        stage=stage,
        id=policy_id,
        implementation="test",
        mode=mode,
        failure_mode=failure_mode,
        timeout_ms=timeout_ms,
        priority=priority,
        locked=False,
        settings={},
    )


def request() -> GuardrailRequest:
    return GuardrailRequest(
        stage=GuardrailStage.INPUT,
        payload=TextPayload(text="a secret value"),
        context=GuardrailContext(agent_id="test"),
    )


@pytest.mark.asyncio
async def test_pipeline_propagates_redaction() -> None:
    observer = ObservePolicy("observe")
    pipeline = GuardrailPipeline(
        [
            CompiledPolicy(binding("redact", priority=10), RedactPolicy("redact")),
            CompiledPolicy(binding("observe", priority=20), observer),
        ]
    )
    decision = await pipeline.evaluate(request())
    assert decision.action == GuardrailAction.REDACT
    assert isinstance(decision.payload, TextPayload)
    assert decision.payload.text == "a [redacted] value"
    assert observer.seen == "a [redacted] value"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("replacement", "risk", "reason"),
    [
        (3, RiskLevel.LOW, "CONTENT_REDACTED"),
        ("invalid", RiskLevel.LOW, "TOOL_ARGUMENTS_INVALID"),
        (3, RiskLevel.HIGH, "TOOL_APPROVAL_REQUIRED"),
    ],
)
async def test_tool_call_is_validated_after_late_redaction(
    replacement: int | str, risk: RiskLevel, reason: str
) -> None:
    class RewriteArgument(GuardrailPolicy):
        async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
            assert isinstance(request.payload, ToolCallPayload)
            updated = request.payload.call.model_copy(update={"arguments": {"limit": replacement}})
            return PolicyOutcome(
                action=GuardrailAction.REDACT,
                policy_id=self.policy_id,
                reason_code="TEST_REDACTED",
                replacement=ToolCallPayload(call=updated),
            )

    schema = ToolSchemaPolicy(
        "schema",
        ToolSchemaSettings(
            schemas={
                "lookup_record": {
                    "type": "object",
                    "properties": {"limit": {"type": "integer"}},
                    "required": ["limit"],
                }
            }
        ),
    )
    authorization = ToolRiskPolicy("risk", ToolRiskSettings(risks={"lookup_record": risk}))
    pipeline = GuardrailPipeline(
        [
            CompiledPolicy(binding("schema", priority=10, stage=GuardrailStage.TOOL_CALL), schema),
            CompiledPolicy(
                binding("risk", priority=20, stage=GuardrailStage.TOOL_CALL), authorization
            ),
            CompiledPolicy(
                binding("rewrite", stage=GuardrailStage.TOOL_CALL), RewriteArgument("rewrite")
            ),
        ],
        review_action="block",
    )
    proposed = ToolCall(call_id="1", name="lookup_record", arguments={"limit": 2})
    decision = await pipeline.evaluate(
        GuardrailRequest(
            stage=GuardrailStage.TOOL_CALL,
            payload=ToolCallPayload(call=proposed),
            context=GuardrailContext(
                agent_id="test",
                tool_approvals=[ToolApproval.for_call(proposed)],
            ),
        )
    )
    assert decision.reason_code == reason
    schema_traces = [trace for trace in decision.traces if trace.policy_id == "schema"]
    assert len(schema_traces) == 2
    assert schema_traces[0].action == GuardrailAction.ALLOW
    assert schema_traces[1].action == (
        GuardrailAction.BLOCK if reason == "TOOL_ARGUMENTS_INVALID" else GuardrailAction.ALLOW
    )
    if reason == "CONTENT_REDACTED":
        assert decision.action == GuardrailAction.REDACT
        assert isinstance(decision.payload, ToolCallPayload)
        assert decision.payload.call.arguments == {"limit": replacement}
    else:
        assert decision.action == GuardrailAction.BLOCK


@pytest.mark.asyncio
async def test_policy_exception_fails_closed_without_leaking_exception() -> None:
    pipeline = GuardrailPipeline(
        [CompiledPolicy(binding("explode"), ExplodingPolicy("explode"))],
    )
    decision = await pipeline.evaluate(request())
    assert decision.action == GuardrailAction.BLOCK
    assert decision.reason_code == "POLICY_EXECUTION_FAILED"
    assert "do not leak" not in decision.safe_message
    [trace] = decision.traces
    assert trace.reason_code == decision.reason_code
    assert trace.failure_class == "execution"
    assert trace.error == "RuntimeError"


@pytest.mark.asyncio
async def test_audit_mode_does_not_enforce_redaction() -> None:
    pipeline = GuardrailPipeline(
        [
            CompiledPolicy(
                binding("redact", mode=EnforcementMode.AUDIT),
                RedactPolicy("redact"),
            )
        ]
    )
    decision = await pipeline.evaluate(request())
    assert decision.action == GuardrailAction.ALLOW
    assert isinstance(decision.payload, TextPayload)
    assert decision.payload.text == "a secret value"
    assert decision.traces[0].enforced is False


@pytest.mark.asyncio
async def test_audit_mode_isolates_mutable_request_data() -> None:
    class MutatingAudit(GuardrailPolicy):
        async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
            assert isinstance(request.payload, TextPayload)
            request.payload.text = "changed"
            request.context.metadata["nested"]["value"] = "changed"
            return PolicyOutcome(
                action=GuardrailAction.ALLOW,
                policy_id=self.policy_id,
                reason_code="AUDITED",
            )

    incoming = request()
    incoming.context.metadata["nested"] = {"value": "original"}
    observer = ObservePolicy("observe")
    pipeline = GuardrailPipeline(
        [
            CompiledPolicy(
                binding("audit", priority=10, mode=EnforcementMode.AUDIT), MutatingAudit("audit")
            ),
            CompiledPolicy(binding("observe", priority=20), observer),
        ]
    )
    decision = await pipeline.evaluate(incoming)
    assert decision.allowed
    assert observer.seen == "a secret value"
    assert incoming.context.metadata == {"nested": {"value": "original"}}


@pytest.mark.asyncio
async def test_timeout_uses_configured_failure_mode() -> None:
    class SlowPolicy(GuardrailPolicy):
        async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
            del request
            await asyncio.sleep(0.05)
            return PolicyOutcome(
                action=GuardrailAction.ALLOW,
                policy_id=self.policy_id,
                reason_code="TOO_LATE",
            )

    pipeline = GuardrailPipeline(
        [
            CompiledPolicy(
                binding("slow", timeout_ms=1, failure_mode=FailureMode.REVIEW),
                SlowPolicy("slow"),
            )
        ]
    )
    decision = await pipeline.evaluate(request())
    assert decision.action == GuardrailAction.REVIEW
    assert decision.reason_code == "POLICY_EXECUTION_REVIEW"


class SlowPolicy(GuardrailPolicy):
    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        await asyncio.sleep(1)
        raise AssertionError("unreachable")


@pytest.mark.asyncio
async def test_policy_failure_is_logged_by_type_only(caplog: pytest.LogCaptureFixture) -> None:
    pipeline = GuardrailPipeline([CompiledPolicy(binding("explode"), ExplodingPolicy("explode"))])
    with caplog.at_level("WARNING", logger="agent_guardrails.pipeline"):
        decision = await pipeline.evaluate(request())
    assert decision.traces[0].error == "RuntimeError"
    assert "explode" in caplog.text
    assert "RuntimeError" in caplog.text
    assert "do not leak" not in caplog.text


@pytest.mark.asyncio
async def test_policy_timeout_is_reported_as_timeout() -> None:
    pipeline = GuardrailPipeline(
        [CompiledPolicy(binding("slow", timeout_ms=10), SlowPolicy("slow"))]
    )
    decision = await pipeline.evaluate(request())
    assert decision.action == GuardrailAction.BLOCK
    assert decision.traces[0].error == "timeout"


class LongNamedError(Exception):
    pass


LongNamedError.__name__ = "E" * 200


class LongNamePolicy(GuardrailPolicy):
    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        raise LongNamedError


class OwnTimeoutPolicy(GuardrailPolicy):
    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        raise TimeoutError


@pytest.mark.asyncio
async def test_long_exception_name_still_fails_closed() -> None:
    pipeline = GuardrailPipeline([CompiledPolicy(binding("long"), LongNamePolicy("long"))])
    decision = await pipeline.evaluate(request())
    assert decision.action == GuardrailAction.BLOCK
    assert decision.traces[0].error == "E" * 128


@pytest.mark.asyncio
async def test_policy_raising_timeout_error_is_not_reported_as_pipeline_timeout() -> None:
    pipeline = GuardrailPipeline([CompiledPolicy(binding("own"), OwnTimeoutPolicy("own"))])
    decision = await pipeline.evaluate(request())
    assert decision.traces[0].error == "TimeoutError"


class ReviewPolicy(GuardrailPolicy):
    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        return PolicyOutcome(
            action=GuardrailAction.REVIEW,
            policy_id=self.policy_id,
            reason_code="NEEDS_A_HUMAN",
            safe_message="This needs review.",
        )


@pytest.mark.asyncio
async def test_review_action_block_refuses_review_outcomes() -> None:
    pipeline = GuardrailPipeline(
        [CompiledPolicy(binding("review"), ReviewPolicy("review"))],
        review_action="block",
        policy_version="test-1",
    )
    decision = await pipeline.evaluate(request())
    assert decision.action == GuardrailAction.BLOCK
    assert decision.reason_code == "NEEDS_A_HUMAN"
    assert "review" not in decision.safe_message.casefold()
    assert decision.policy_version == "test-1"
