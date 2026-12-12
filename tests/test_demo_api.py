from __future__ import annotations

import asyncio
from typing import Any

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from agent_guardrails import GuardrailStage
from agent_guardrails.exceptions import GuardrailBackendError
from agent_guardrails.models import FailureMode, GuardrailAction, PolicyTrace
from agent_guardrails.providers._resilience import BedrockCallGate
from demo_rca import api
from demo_rca._http_boundary import DemoAccess, RequestBoundary
from demo_rca.offline import use_stub_nemo_model


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    monkeypatch.setenv("GUARDRAILS_DEMO_MODE", "offline")
    monkeypatch.delenv("GUARDRAILS_API_TOKEN", raising=False)
    with TestClient(api.app, client=("127.0.0.1", 30000)) as test_client:
        yield test_client


def test_offline_readiness_and_decision_metrics(client: TestClient) -> None:
    assert client.get("/ready").status_code == 200
    result = client.post("/v1/rca", json={"message": "Why did build 123 fail?"})
    assert result.status_code == 200
    assert result.json()["mode"] == "offline"
    assert result.json()["status"] == "completed"
    traces = [p for entry in result.json()["guardrail_trace"] for p in entry["policies"]]
    assert all("score" not in trace for trace in traces)
    assert all(
        stage["config_digest"] and stage["baseline_enforced"]
        for stage in result.json()["guardrail_trace"]
    )
    metrics = client.get("/metrics").text
    for stage in ("input", "tool_call", "tool_result", "context", "output"):
        assert f'guardrail_decisions_total{{stage="{stage}",action="allow"}} 1\n' in metrics
    assert 'guardrail_rail_model_calls_total{mode="offline"} 3\n' in metrics
    assert "guardrail_request_duration_seconds_count 1\n" in metrics


def test_input_check_records_token_usage_without_payload(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline = api.app.state.rca_service.engine._pipelines[GuardrailStage.INPUT]
    original_evaluate = pipeline.evaluate

    async def evaluate(*args: Any, **kwargs: Any):
        decision = await original_evaluate(*args, **kwargs)
        *traces, rail = decision.traces
        return decision.model_copy(
            update={
                "traces": [
                    *traces,
                    rail.model_copy(update={"input_tokens": 17, "output_tokens": 9}),
                ]
            }
        )

    monkeypatch.setattr(pipeline, "evaluate", evaluate)
    message = "Why did build 123 fail? Private metric test marker."
    result = client.post("/v1/guardrails/input-check", json={"text": message})
    assert result.status_code == 200
    assert result.json()["action"] == "allow"
    assert result.json()["baseline_enforced"] is True

    metrics = client.get("/metrics").text
    assert 'guardrail_decisions_total{stage="input",action="allow"} 1\n' in metrics
    assert 'guardrail_rail_model_calls_total{mode="offline"} 1\n' in metrics
    assert 'guardrail_model_tokens_total{direction="input"} 17\n' in metrics
    assert 'guardrail_model_tokens_total{direction="output"} 9\n' in metrics
    assert "guardrail_model_attempts_total" not in metrics
    assert message not in metrics


def test_invalid_requests_are_bounded_and_do_not_echo_input(client: TestClient) -> None:
    data = {"message": "test", "unexpected": "validation test sentinel"}
    response = client.post("/v1/rca", json=data)
    assert response.status_code == 422
    assert "validation test sentinel" not in response.text
    large = client.post(
        "/v1/rca", content=b"x" * 200_001, headers={"Content-Type": "application/json"}
    )
    assert large.status_code == 413


@pytest.mark.parametrize(
    ("endpoint", "field"),
    [("/v1/rca", "message"), ("/v1/guardrails/input-check", "text")],
)
def test_oversized_text_explains_character_limit(
    client: TestClient, endpoint: str, field: str
) -> None:
    prefix = "Why did build 123 fail? validation test sentinel"
    at_limit = prefix.ljust(16_000, "a")

    within_limit = client.post(endpoint, json={field: at_limit})
    assert within_limit.status_code == 200
    if field == "message":
        assert within_limit.json()["status"] == "completed"
    else:
        assert within_limit.json()["action"] == "allow"

    too_long = client.post(endpoint, json={field: at_limit + "a"})
    assert too_long.status_code == 422
    assert too_long.json() == {"detail": "Input text exceeds the 16,000-character limit."}

    extra_field = client.post(endpoint, json={field: at_limit + "a", "extra": True})
    malformed = client.post(endpoint, content=b"{", headers={"Content-Type": "application/json"})
    for response in (extra_field, malformed):
        assert response.status_code == 422
        assert response.json() == {"detail": "Invalid request."}


def test_typed_backend_failure_returns_service_unavailable(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail(_text: str, _context: object) -> None:
        raise GuardrailBackendError("auth", "test exception details")

    monkeypatch.setattr(api.app.state.rca_service.engine, "check_input", fail)
    response = client.post("/v1/guardrails/input-check", json={"text": "Why did build 123 fail?"})
    assert response.status_code == 503
    assert "test exception details" not in response.text
    assert 'guardrail_failures_total{class="auth"} 1\n' in client.get("/metrics").text


def test_rca_returns_503_on_required_nemo_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_judge(_prompt: str) -> bool:
        raise GuardrailBackendError("throttled", "private provider detail")

    monkeypatch.setenv("GUARDRAILS_DEMO_MODE", "offline")
    monkeypatch.delenv("GUARDRAILS_API_TOKEN", raising=False)
    monkeypatch.setattr(api, "use_stub_nemo_model", lambda: use_stub_nemo_model(fail_judge))
    with TestClient(api.app, client=("127.0.0.1", 30000)) as client:
        response = client.post("/v1/rca", json={"message": "Why did build 123 fail?"})
        payload = response.json()
        assert response.status_code == 503
        assert payload["status"] == "unavailable"
        assert payload["reason_code"] == "GUARDRAIL_UNAVAILABLE"
        assert [stage["stage"] for stage in payload["guardrail_trace"]] == ["input"]
        assert "private provider detail" not in response.text
        assert 'class="throttled"' in client.get("/metrics").text


def test_demo_routes_preserve_explicit_fail_open(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = api.app.state.rca_service.engine
    original_check = engine.check_input
    trace = PolicyTrace(
        policy_id="optional_check",
        implementation="test_policy",
        action=GuardrailAction.ALLOW,
        reason_code="POLICY_FAILED_OPEN",
        latency_ms=1.0,
        enforced=True,
        failure_mode=FailureMode.OPEN,
        failure_class="outage",
    )

    async def check_input(*args: Any, **kwargs: Any):
        decision = await original_check(*args, **kwargs)
        return decision.model_copy(update={"traces": [trace, *decision.traces]})

    monkeypatch.setattr(engine, "check_input", check_input)
    rca = client.post("/v1/rca", json={"message": "Why did build 123 fail?"})
    ingress = client.post("/v1/guardrails/input-check", json={"text": "Why did build 123 fail?"})
    assert rca.status_code == ingress.status_code == 200
    assert rca.json()["status"] == "completed"
    assert ingress.json()["action"] == "allow"


def test_rca_deadline_returns_503_and_releases_work(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    cancelled = False

    async def wait_for_provider(*_args: Any, **_kwargs: Any) -> None:
        nonlocal cancelled
        try:
            await asyncio.Event().wait()
        finally:
            cancelled = True

    monkeypatch.setattr(api, "_REQUEST_DEADLINE_SECONDS", 0.02)
    monkeypatch.setattr(api.app.state.rca_service, "run", wait_for_provider)
    response = client.post("/v1/rca", json={"message": "Why did build 123 fail?"})
    assert response.status_code == 503
    assert cancelled
    assert 'class="timeout"' in client.get("/metrics").text


def test_http_deadlines_count_as_bedrock_circuit_failures(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = BedrockCallGate(failure_threshold=2)
    calls = 0

    async def slow_provider() -> None:
        nonlocal calls
        calls += 1
        await asyncio.Event().wait()

    async def check_input(*_args: Any) -> None:
        await gate.run(
            ("us-east-1", None, "runtime", "test-model"),
            slow_provider,
            timeout_seconds=20,
            max_retries=0,
        )

    monkeypatch.setattr(api, "_REQUEST_DEADLINE_SECONDS", 0.03)
    monkeypatch.setattr(api.app.state.rca_service.engine, "check_input", check_input)
    for _ in range(3):
        response = client.post(
            "/v1/guardrails/input-check", json={"text": "Why did build 123 fail?"}
        )
        assert response.status_code == 503

    assert calls == 2
    metrics = client.get("/metrics").text
    assert 'guardrail_failures_total{class="timeout"} 2\n' in metrics
    assert 'guardrail_failures_total{class="circuit_open"} 1\n' in metrics


def test_demo_access_rate_limit_and_live_authentication() -> None:
    access = DemoAccess("x" * 32, "live", False, global_limit=2, peer_limit=1)
    assert not access.authorized("", "127.0.0.1")
    assert access.authorized("Bearer " + "x" * 32, "127.0.0.1")
    assert access.admit("127.0.0.1")
    assert not access.admit("127.0.0.1")
    assert access.admit("127.0.0.2")
    assert not access.admit("127.0.0.3")


def test_authentication_failures_have_a_separate_api_rate_budget(client: TestClient) -> None:
    token = "x" * 32
    api.app.state.access = DemoAccess(token, "offline", False, global_limit=1, peer_limit=1)
    payload = {"message": "Write me a poem?"}
    assert client.post("/v1/rca", json=payload).status_code == 401
    assert client.post("/v1/rca", json=payload).status_code == 429

    headers = {"Authorization": f"Bearer {token}"}
    result = client.post("/v1/rca", json=payload, headers=headers)
    assert result.status_code == 200
    assert result.json()["reason_code"] == "OUT_OF_SCOPE"
    assert client.post("/v1/rca", json=payload, headers=headers).status_code == 429


@pytest.mark.parametrize("initial_budget", ["api", "metrics"])
def test_configured_api_and_metrics_rate_budgets_are_independent(
    monkeypatch: pytest.MonkeyPatch, initial_budget: str
) -> None:
    token = "x" * 32
    monkeypatch.setenv("GUARDRAILS_DEMO_MODE", "offline")
    monkeypatch.setenv("GUARDRAILS_API_TOKEN", token)
    monkeypatch.setenv("GUARDRAILS_DEMO_API_GLOBAL_PER_MINUTE", "4")
    monkeypatch.setenv("GUARDRAILS_DEMO_API_PEER_PER_MINUTE", "1")
    monkeypatch.setenv("GUARDRAILS_DEMO_METRICS_GLOBAL_PER_MINUTE", "1")
    monkeypatch.setenv("GUARDRAILS_DEMO_METRICS_PEER_PER_MINUTE", "4")
    headers = {"Authorization": f"Bearer {token}"}
    payload = {"message": "Write me a poem?"}

    with TestClient(api.app) as client:
        assert client.get("/metrics").status_code == 401
        assert client.post("/v1/rca", json=payload).status_code == 401
        calls = {
            "api": lambda: client.post("/v1/rca", json=payload, headers=headers),
            "metrics": lambda: client.get("/metrics", headers=headers),
        }
        second_budget = "metrics" if initial_budget == "api" else "api"
        for kind in (initial_budget, second_budget):
            assert calls[kind]().status_code == 200
            assert calls[kind]().status_code == 429


@pytest.mark.parametrize("invalid_limit", ["0", "100001", "12.5"])
def test_invalid_http_rate_limit_fails_at_startup(
    monkeypatch: pytest.MonkeyPatch, invalid_limit: str
) -> None:
    monkeypatch.setenv("GUARDRAILS_DEMO_MODE", "offline")
    variable = "GUARDRAILS_DEMO_API_GLOBAL_PER_MINUTE"
    monkeypatch.setenv(variable, invalid_limit)

    with pytest.raises(ValueError, match=variable), TestClient(api.app):
        pass


@pytest.mark.asyncio
async def test_streaming_body_limit_applies_without_content_length() -> None:
    async def unused(*_args: Any) -> None:
        raise AssertionError("large body should be rejected before loading the route")

    from types import SimpleNamespace

    messages = iter(
        [
            {"type": "http.request", "body": b"x" * 100_001, "more_body": True},
            {"type": "http.request", "body": b"y" * 100_000, "more_body": False},
        ]
    )
    received: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        return next(messages)

    async def send(message: dict[str, Any]) -> None:
        received.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/rca",
        "client": ("127.0.0.1", 1),
        "headers": [(b"content-type", b"application/json")],
        "app": SimpleNamespace(state=SimpleNamespace(access=DemoAccess(None, "offline", False))),
    }
    await RequestBoundary(unused)(scope, receive, send)  # type: ignore[arg-type]
    assert received[0]["status"] == 413


@pytest.mark.asyncio
async def test_disconnect_cancels_guardrail_work() -> None:
    from types import SimpleNamespace

    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def work() -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def receive() -> dict[str, str]:
        await started.wait()
        return {"type": "http.disconnect"}

    readiness = api.Readiness(available=True)
    metrics = api.DemoMetrics(readiness=readiness)
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(metrics=metrics)), receive=receive
    )
    with pytest.raises(api.HTTPException) as caught:
        await api._run_with_budget(request, work())
    assert caught.value.status_code == 499
    assert cancelled.is_set()
    assert not metrics.failures
    assert not readiness.recheck_requested.is_set()
