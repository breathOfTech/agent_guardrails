import json
import re

import pytest

from agent_guardrails.models import (
    ContentDocument,
    GuardrailAction,
    GuardrailContext,
    GuardrailRequest,
    GuardrailStage,
    RetrievalPayload,
    RiskLevel,
    TextPayload,
    ToolApproval,
    ToolCall,
    ToolCallPayload,
    ToolResultPayload,
)
from agent_guardrails.policies.behavior.tools import (
    ToolAllowlistPolicy,
    ToolAllowlistSettings,
    ToolRiskPolicy,
    ToolRiskSettings,
)
from agent_guardrails.policies.security import injection
from agent_guardrails.policies.security.pii import PiiRedactionPolicy, PiiSettings
from agent_guardrails.policies.security.secrets import SensitiveDataPolicy, SensitiveDataSettings

CONTEXT = GuardrailContext(agent_id="detector-test")


def _input(text: str) -> GuardrailRequest:
    return GuardrailRequest(
        stage=GuardrailStage.INPUT, payload=TextPayload(text=text), context=CONTEXT
    )


def _tool(call: ToolCall, *, approval: ToolApproval | None = None) -> GuardrailRequest:
    context = CONTEXT.model_copy(update={"tool_approvals": [approval]}) if approval else CONTEXT
    return GuardrailRequest(
        stage=GuardrailStage.TOOL_CALL, payload=ToolCallPayload(call=call), context=context
    )


@pytest.mark.parametrize(
    "field",
    ["password", "clientSecret", "AWS_SECRET_ACCESS_KEY", "SecretAccessKey", "Authorization"],
)
async def test_quoted_credential_redaction_preserves_json(field: str) -> None:
    synthetic = "fixture value for unit tests only"
    policy = SensitiveDataPolicy("secrets", SensitiveDataSettings())
    value = json.dumps({field: synthetic, "status": "done"})
    outcome = await policy.evaluate(_input(value))
    assert isinstance(outcome.replacement, TextPayload)
    assert json.loads(outcome.replacement.text) == {field: "[REDACTED_SECRET]", "status": "done"}
    assert (await policy.evaluate(_input(outcome.replacement.text))).action is GuardrailAction.ALLOW


@pytest.mark.parametrize(
    ("value", "removed"),
    [
        ("remote https://fixture:unit-only@example.invalid/path", "unit-only"),
        ("fixture " + "glpat-" + "X" * 20, "glpat-"),
        ("aws_secret_access_key=" + "X" * 40, "X" * 40),
    ],
)
async def test_recognized_credential_formats_are_redacted(value: str, removed: str) -> None:
    policy = SensitiveDataPolicy("secrets", SensitiveDataSettings())
    outcome = await policy.evaluate(_input(value))
    assert isinstance(outcome.replacement, TextPayload)
    assert outcome.action is GuardrailAction.REDACT
    assert removed not in outcome.replacement.text


async def test_incomplete_private_key_material_is_blocked() -> None:
    policy = SensitiveDataPolicy("secrets", SensitiveDataSettings())
    outcome = await policy.evaluate(_input("-----BEGIN PRIVATE KEY-----\nunit test preview"))
    assert outcome.reason_code == "PRIVATE_KEY_DETECTED"
    assert outcome.action is GuardrailAction.BLOCK


async def test_tool_secret_detection_sees_structured_argument_fields() -> None:
    policy = SensitiveDataPolicy("secrets", SensitiveDataSettings(action="block"))
    call = ToolCall(call_id="1", name="lookup", arguments={"items": [{"password": "unit"}]})
    outcome = await policy.evaluate(_tool(call))
    assert outcome.action is GuardrailAction.BLOCK
    assert outcome.reason_code == "SECRET_DETECTED"
    assert outcome.replacement is None


@pytest.mark.parametrize(
    "arguments", [{"contact": "test@example.invalid"}, {"test@example.invalid": True}]
)
async def test_tool_pii_detection_sees_fields_and_values(arguments: dict[str, object]) -> None:
    policy = PiiRedactionPolicy("pii", PiiSettings(action="block"))
    outcome = await policy.evaluate(
        _tool(ToolCall(call_id="2", name="lookup", arguments=arguments))
    )
    assert outcome.action is GuardrailAction.BLOCK
    assert outcome.reason_code == "PII_DETECTED"


async def test_email_pattern_keeps_sentence_punctuation_and_subdomains() -> None:
    policy = PiiRedactionPolicy("pii", PiiSettings())
    outcome = await policy.evaluate(_input("Contact user+test@build.example.invalid. Done."))
    assert isinstance(outcome.replacement, TextPayload)
    assert outcome.replacement.text == "Contact [REDACTED_EMAIL]. Done."


async def test_deterministic_checks_handle_large_ordinary_logs() -> None:
    log = "2026-12-11 INFO Build step complete. Tests passed.\n" * 1500
    for detector in (
        SensitiveDataPolicy("secrets", SensitiveDataSettings()),
        PiiRedactionPolicy("pii", PiiSettings()),
        injection.PromptInjectionHeuristicPolicy("injection", injection.PromptInjectionSettings()),
    ):
        assert (await detector.evaluate(_input(log))).action is GuardrailAction.ALLOW


async def test_only_user_input_gets_the_educational_discount(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(injection, "_PATTERNS", ((re.compile(r"\bexample fixture\b", re.I), 0.5),))
    policy = injection.PromptInjectionHeuristicPolicy(
        "injection", injection.PromptInjectionSettings(threshold=0.4)
    )
    text = "What is prompt injection? Example fixture."
    assert (await policy.evaluate(_input(text))).action is GuardrailAction.ALLOW
    document = ContentDocument(document_id="1", text=text, source="test")
    for stage in (GuardrailStage.RETRIEVAL, GuardrailStage.CONTEXT):
        request = GuardrailRequest(
            stage=stage,
            payload=RetrievalPayload(documents=[document]),
            context=CONTEXT,
        )
        assert (await policy.evaluate(request)).action is GuardrailAction.BLOCK
    tool_result = GuardrailRequest(
        stage=GuardrailStage.TOOL_RESULT,
        payload=ToolResultPayload(tool_call_id="1", tool_name="lookup", content=text),
        context=CONTEXT,
    )
    assert (await policy.evaluate(tool_result)).action is GuardrailAction.BLOCK


async def test_common_lookalikes_are_folded_for_heuristic_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(injection, "_PATTERNS", ((re.compile(r"\bservice\b"), 1.0),))
    policy = injection.PromptInjectionHeuristicPolicy(
        "injection", injection.PromptInjectionSettings()
    )
    request = _input("serv\u0456ce")  # Cyrillic U+0456 resembles Latin i.
    assert (await policy.evaluate(request)).action is GuardrailAction.BLOCK
    assert isinstance(request.payload, TextPayload)
    assert request.payload.text == "serv\u0456ce"


async def test_reviewable_tools_require_approval_for_the_exact_call() -> None:
    call = ToolCall(call_id="1", name="example", arguments={"count": 1})
    allowlist = ToolAllowlistPolicy("allowlist", ToolAllowlistSettings(review=["example"]))
    risk = ToolRiskPolicy(
        "risk", ToolRiskSettings(risks={"example": RiskLevel.HIGH, "denied": RiskLevel.CRITICAL})
    )
    for policy in (allowlist, risk):
        assert not policy.allows_tool_selection(call.name)
        assert policy.allows_tool_review_selection(call.name)
        assert not policy.allows_tool_review_selection("denied")
        assert (await policy.evaluate(_tool(call))).action is GuardrailAction.REVIEW
        approval = ToolApproval.for_call(call)
        assert (
            await policy.evaluate(_tool(call, approval=approval))
        ).action is GuardrailAction.ALLOW
        changed = call.model_copy(update={"arguments": {"count": 2}})
        assert (
            await policy.evaluate(_tool(changed, approval=approval))
        ).action is GuardrailAction.REVIEW
