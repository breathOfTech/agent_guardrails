from typing import Literal

import pytest

pytest.importorskip("fastapi")
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_guardrails import (
    GuardrailAction,
    GuardrailBackendError,
    GuardrailContext,
    GuardrailEngine,
    GuardrailStage,
    TextPayload,
)
from agent_guardrails.config import ResolvedPolicyBinding
from agent_guardrails.integrations.fastapi import install_guardrail_exception_handlers
from agent_guardrails.models import EnforcementMode, FailureMode, GuardrailRequest, PolicyOutcome
from agent_guardrails.pipeline import CompiledPolicy, GuardrailPipeline
from agent_guardrails.policy import GuardrailPolicy


class _UnavailablePolicy(GuardrailPolicy):
    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        del request
        raise GuardrailBackendError("outage", "private provider response")


class _ContentPolicy(GuardrailPolicy):
    def __init__(self, action: GuardrailAction) -> None:
        super().__init__("content")
        self.action = action

    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        del request
        return PolicyOutcome(
            action=self.action,
            policy_id=self.policy_id,
            reason_code="CONTENT_POLICY",
            safe_message="The submitted content needs attention.",
        )


def _binding(
    policy: GuardrailPolicy,
    *,
    priority: int,
    failure_mode: FailureMode = FailureMode.CLOSED,
    mode: EnforcementMode = EnforcementMode.ENFORCE,
) -> CompiledPolicy:
    return CompiledPolicy(
        ResolvedPolicyBinding(
            id=policy.policy_id,
            implementation="test_policy",
            stage=GuardrailStage.INPUT,
            priority=priority,
            failure_mode=failure_mode,
            mode=mode,
            timeout_ms=500,
            locked=False,
            settings={},
        ),
        policy,
    )


@pytest.mark.parametrize(
    ("failure_mode", "mode", "review_action", "content_action", "http_status", "reason_code"),
    [
        (FailureMode.CLOSED, EnforcementMode.ENFORCE, "review", None, 503, "GUARDRAIL_UNAVAILABLE"),
        (FailureMode.REVIEW, EnforcementMode.ENFORCE, "review", None, 503, "GUARDRAIL_UNAVAILABLE"),
        (FailureMode.REVIEW, EnforcementMode.ENFORCE, "block", None, 503, "GUARDRAIL_UNAVAILABLE"),
        (FailureMode.OPEN, EnforcementMode.ENFORCE, "review", None, 200, "PASSED"),
        (
            FailureMode.OPEN,
            EnforcementMode.ENFORCE,
            "review",
            GuardrailAction.BLOCK,
            422,
            "CONTENT_POLICY",
        ),
        (
            FailureMode.CLOSED,
            EnforcementMode.AUDIT,
            "review",
            GuardrailAction.BLOCK,
            422,
            "CONTENT_POLICY",
        ),
        (
            FailureMode.REVIEW,
            EnforcementMode.ENFORCE,
            "review",
            GuardrailAction.BLOCK,
            422,
            "CONTENT_POLICY",
        ),
        (
            FailureMode.OPEN,
            EnforcementMode.ENFORCE,
            "review",
            GuardrailAction.REVIEW,
            409,
            "CONTENT_POLICY",
        ),
    ],
)
def test_fastapi_reports_the_effective_guardrail_decision(
    failure_mode: FailureMode,
    mode: EnforcementMode,
    review_action: Literal["review", "block"],
    content_action: GuardrailAction | None,
    http_status: int,
    reason_code: str,
) -> None:
    app = FastAPI()
    install_guardrail_exception_handlers(app)
    bindings = [
        _binding(_UnavailablePolicy("backend"), priority=10, failure_mode=failure_mode, mode=mode)
    ]
    if content_action is not None:
        bindings.append(_binding(_ContentPolicy(content_action), priority=20))
    pipeline = GuardrailPipeline(bindings, review_action=review_action)

    @app.get("/")
    async def check() -> dict[str, str]:
        decision = await pipeline.evaluate(
            GuardrailRequest(
                stage=GuardrailStage.INPUT,
                payload=TextPayload(text="ordinary text"),
                context=GuardrailContext(request_id="request-1", agent_id="test"),
            )
        )
        GuardrailEngine.enforce(decision)
        return {"reason_code": "PASSED"}

    with TestClient(app) as client:
        response = client.get("/")
    assert response.status_code == http_status
    assert response.json()["reason_code"] == reason_code
    assert "private provider response" not in response.text
    if http_status != 200:
        assert response.headers["Cache-Control"] == "no-store"
        assert response.json()["request_id"] == "request-1"


def test_fastapi_hides_details_from_direct_backend_failure() -> None:
    app = FastAPI()
    install_guardrail_exception_handlers(app)

    @app.get("/")
    async def check() -> None:
        raise GuardrailBackendError("outage", "private provider response")

    with TestClient(app) as client:
        response = client.get("/")
    assert response.status_code == 503
    assert response.json() == {
        "status": "unavailable",
        "reason_code": "GUARDRAIL_UNAVAILABLE",
        "message": "A required guardrail is temporarily unavailable.",
    }
    assert response.headers["Cache-Control"] == "no-store"
