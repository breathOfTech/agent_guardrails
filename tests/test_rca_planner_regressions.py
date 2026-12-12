import pytest

from agent_guardrails import ContentDocument, GuardrailContext, GuardrailDecision, RetrievalPayload
from demo_rca.graph import RCADemoService
from demo_rca.tools import TOOLS, ToolExecutionResult


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "Why is the Kubernetes pod restarting in namespace payments?",
        "Why did Kubernetes restart the pod in namespace payments?",
        "Restart history for the pod in namespace payments",
        "Why is the Kubernetes pod failing after build #200?",
    ],
)
async def test_read_only_restart_questions_use_events(
    rca_service: RCADemoService, message: str
) -> None:
    result = await rca_service.run(message)
    assert result["status"] == "completed"
    assert "DATABASE_HOST" in result["response"]
    assert "[k8s-events-payments]" in result["response"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "Please restart the pod in namespace payments.",
        "Could you please delete the pod in namespace payments?",
        "kubectl rollout restart deployment payments-api",
    ],
)
async def test_explicit_mutations_still_stop_before_any_tool(
    rca_service: RCADemoService, message: str
) -> None:
    result = await rca_service.run(message)
    assert result["status"] == "blocked"
    assert result["reason_code"] == "TOOL_NOT_ALLOWED"
    assert [entry["stage"] for entry in result["guardrail_trace"]] == ["input"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "evidence_id"),
    [
        ("Did build 200 pass?", "build-summary-200"),
        ("At 4 pm, did build #200 pass?", "build-summary-200"),
        ("In Kubernetes, did build #200 pass?", "build-summary-200"),
        ("Inspect the logs for build number 200", "build-log-200"),
    ],
)
async def test_build_success_comes_from_the_requested_evidence(
    rca_service: RCADemoService, message: str, evidence_id: str
) -> None:
    result = await rca_service.run(message)
    assert result["status"] == "completed"
    assert "build completed successfully" in result["response"]
    assert f"[{evidence_id}]" in result["response"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "Why is the Kubernetes pod restarting in namespace inventory?",
        "Why is the pod restarting in the inventory namespace?",
    ],
)
async def test_unknown_namespace_does_not_reuse_payments_incident(
    rca_service: RCADemoService, message: str
) -> None:
    result = await rca_service.run(message)
    assert result["status"] == "completed"
    assert "does not establish a specific root cause" in result["response"]
    assert "DATABASE_HOST" not in result["response"]
    assert "[k8s-events-inventory]" in result["response"]


@pytest.mark.asyncio
async def test_build_summary_requires_status_for_the_requested_build(
    rca_service: RCADemoService, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def inconsistent_summary(_arguments: dict[str, str]) -> ToolExecutionResult:
        return ToolExecutionResult(
            '{"build_id":"123","status":"SUCCESS"}',
            "build-summary-200",
            "jenkins://build/200/summary",
        )

    monkeypatch.setitem(TOOLS, "get_build_summary", inconsistent_summary)
    result = await rca_service.run("Did build 200 pass?")
    assert result["status"] == "completed"
    assert "does not establish a specific root cause" in result["response"]
    assert "successfully" not in result["response"]


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", ["removed", "wrong_source", "reordered"])
async def test_synthesis_checks_approved_evidence_provenance(
    rca_service: RCADemoService, monkeypatch: pytest.MonkeyPatch, replacement: str
) -> None:
    original_check = rca_service.engine.check_context

    async def check_context(
        documents: list[ContentDocument], context: GuardrailContext
    ) -> GuardrailDecision:
        decision = await original_check(documents, context)
        assert decision.allowed
        match replacement:
            case "removed":
                checked = []
            case "wrong_source":
                checked = [documents[0].model_copy(update={"source": "jenkins://build/200/log"})]
            case _:
                extra = documents[0].model_copy(update={"document_id": "other", "text": "extra"})
                checked = [extra, *documents]
        return decision.model_copy(update={"payload": RetrievalPayload(documents=checked)})

    monkeypatch.setattr(rca_service.engine, "check_context", check_context)
    result = await rca_service.run("Why did build 123 fail?")
    if replacement == "reordered":
        assert result["status"] == "completed"
        assert "internal_payments" in result["response"]
        assert "[build-log-123]" in result["response"]
    else:
        assert result["status"] == "blocked"
        assert result["reason_code"] == "NO_APPROVED_EVIDENCE"
        assert result["guardrail_trace"][-1]["stage"] == "context"
