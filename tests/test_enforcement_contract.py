import pytest

from agent_guardrails import (
    GuardrailAction,
    GuardrailBlockedError,
    GuardrailDecision,
    GuardrailEngine,
    GuardrailReviewRequiredError,
    GuardrailStage,
    TextPayload,
)


def _decision(action: GuardrailAction) -> GuardrailDecision:
    return GuardrailDecision(
        action=action,
        stage=GuardrailStage.INPUT,
        request_id="synthetic-request",
        payload=TextPayload(text="checked text"),
        reason_code="TEST_DECISION",
        safe_message="This is a safe decision message.",
    )


@pytest.mark.parametrize("action", [GuardrailAction.ALLOW, GuardrailAction.REDACT])
def test_enforce_returns_checked_payload(action: GuardrailAction) -> None:
    decision = _decision(action)
    assert GuardrailEngine.enforce(decision) is decision.payload


@pytest.mark.parametrize(
    ("action", "error_type"),
    [
        (GuardrailAction.BLOCK, GuardrailBlockedError),
        (GuardrailAction.REVIEW, GuardrailReviewRequiredError),
    ],
)
def test_enforce_stops_on_block_or_review(
    action: GuardrailAction, error_type: type[GuardrailBlockedError | GuardrailReviewRequiredError]
) -> None:
    decision = _decision(action)
    with pytest.raises(error_type) as error:
        GuardrailEngine.enforce(decision)
    assert error.value.decision is decision
    assert str(error.value) == decision.safe_message
