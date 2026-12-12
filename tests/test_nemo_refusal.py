import pytest

from agent_guardrails import (
    ContentDocument,
    GuardrailAction,
    GuardrailBackendError,
    GuardrailContext,
    GuardrailEngine,
)
from demo_rca.graph import AGENT_CONFIG_PATH
from demo_rca.offline import use_stub_nemo_model


def _decline(_: str) -> bool:
    raise GuardrailBackendError("refusal", "private model response")


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["input", "context", "output"])
async def test_managed_classifier_refusal_is_a_safety_block(stage: str) -> None:
    context = GuardrailContext(agent_id="test-rca")
    with use_stub_nemo_model(_decline):
        async with GuardrailEngine.for_agent(AGENT_CONFIG_PATH, profile="rca-readonly") as engine:
            match stage:
                case "input":
                    decision = await engine.check_input("Why did build 123 fail?", context)
                case "context":
                    decision = await engine.check_context(
                        [
                            ContentDocument(
                                document_id="build-log-123",
                                source="jenkins://build/123/console",
                                text="Build 123 completed the test stage.",
                            )
                        ],
                        context,
                    )
                case _:
                    decision = await engine.check_output(
                        text="The test stage finished. Evidence: [build-log-123].",
                        cited_evidence_ids=["build-log-123"],
                        available_evidence_ids=["build-log-123"],
                        context=context,
                    )
    assert decision.action == GuardrailAction.BLOCK
    assert decision.reason_code == "NEMO_MODEL_REFUSAL"
    assert not decision.required_check_failed
    assert decision.traces[-1].model_calls == 1
    assert decision.traces[-1].error is None
    assert decision.traces[-1].failure_class is None
    assert "private model response" not in decision.safe_message


@pytest.mark.parametrize(
    ("result", "http_status", "status", "reason"),
    [
        ("refusal", 200, "blocked", "NEMO_MODEL_REFUSAL"),
        ("auth", 503, "unavailable", "GUARDRAIL_UNAVAILABLE"),
        ("truncated", 503, "unavailable", "GUARDRAIL_UNAVAILABLE"),
        ("invalid_response", 503, "unavailable", "GUARDRAIL_UNAVAILABLE"),
    ],
)
def test_rca_http_distinguishes_refusals_from_failed_checks(
    monkeypatch: pytest.MonkeyPatch, result: str, http_status: int, status: str, reason: str
) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from demo_rca import api

    def fail(_: str) -> bool:
        raise GuardrailBackendError(result, "private model response")

    monkeypatch.setenv("GUARDRAILS_DEMO_MODE", "offline")
    monkeypatch.delenv("GUARDRAILS_API_TOKEN", raising=False)
    monkeypatch.setattr(api, "use_stub_nemo_model", lambda: use_stub_nemo_model(fail))
    with TestClient(api.app, client=("127.0.0.1", 30000)) as client:
        response = client.post("/v1/rca", json={"message": "Why did build 123 fail?"})
        assert response.status_code == http_status
        assert response.json()["status"] == status
        assert response.json()["reason_code"] == reason
        assert "private model response" not in response.text
        if result == "refusal":
            assert 'class="refusal"' not in client.get("/metrics").text


def test_bedrock_refusal_blocks_the_rca_request_and_keeps_readiness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("anthropic")
    import json
    import time
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from agent_guardrails.policies.adapters import nemo
    from agent_guardrails.policies.adapters.nemo_bedrock import BedrockChatModel
    from demo_rca import api

    rca_prompt = "Why did build 321 fail?"
    token = "x" * 32
    headers = {"Authorization": f"Bearer {token}"}
    model_calls = []

    async def fake_create(*, model: str, messages: list[dict[str, str]], **kwargs: object):
        prompt = json.loads(messages[-1]["content"])["content"]
        model_calls.append(prompt)
        blocked = prompt == rca_prompt
        return SimpleNamespace(
            model=model,
            content=[
                SimpleNamespace(type="text", text="private provider text" if blocked else "No.")
            ],
            stop_reason="refusal" if blocked else "end_turn",
            stop_sequence=None,
            usage=SimpleNamespace(input_tokens=10, output_tokens=1),
        )

    fake_client = SimpleNamespace(messages=SimpleNamespace(create=fake_create))
    monkeypatch.setattr(BedrockChatModel, "_client_instance", lambda _: fake_client)
    monkeypatch.setattr(nemo, "current_simulation", lambda: None)
    monkeypatch.setenv("GUARDRAILS_DEMO_MODE", "live")
    monkeypatch.setenv("GUARDRAILS_API_TOKEN", token)
    monkeypatch.setenv("GUARDRAILS_BEDROCK_REGION", "us-east-1")
    monkeypatch.setenv("GUARDRAILS_BEDROCK_AWS_PROFILE", "test-no-credentials")
    with TestClient(api.app) as client:
        readiness_deadline = time.monotonic() + 3
        while client.get("/ready").status_code != 200:
            if time.monotonic() >= readiness_deadline:
                pytest.fail("The provider test double never made the live worker ready")
            time.sleep(0.005)

        response = client.post("/v1/rca", headers=headers, json={"message": rca_prompt})
        assert response.status_code == 200
        assert response.json()["status"] == "blocked"
        assert response.json()["reason_code"] == "NEMO_MODEL_REFUSAL"
        [input_trace] = response.json()["guardrail_trace"]
        assert input_trace["stage"] == "input"
        assert input_trace["simulated"] is False
        assert "private provider text" not in response.text
        assert client.get("/ready").status_code == 200
        assert 'class="refusal"' not in client.get("/metrics", headers=headers).text
    assert model_calls == [api._READINESS_PROMPT, rca_prompt]
