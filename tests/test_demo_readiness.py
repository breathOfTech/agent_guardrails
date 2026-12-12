from __future__ import annotations

import asyncio
import time
from threading import Event
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent_guardrails import (
    GuardrailAction,
    GuardrailContext,
    GuardrailDecision,
    GuardrailEvent,
    GuardrailStage,
    TextPayload,
)
from agent_guardrails.exceptions import GuardrailBackendError
from agent_guardrails.models import FailureMode, PolicyTrace
from demo_rca import api

_TOKEN = "x" * 32


class _FakeService:
    def __init__(self, *, profile, providers, telemetry=None):
        self.engine = self
        self.telemetry = telemetry
        self.profile = profile
        self.model_state = "auth"
        self.requests = "allowed"
        self.probes = 0
        self.started = Event()
        self.closed = False
        self.wait_for_probe = False
        self.wait_for_request = False
        self.cancelled = False

    async def warmup(self):
        pass

    async def close(self):
        self.closed = True

    async def check_input(self, text: str, context: GuardrailContext) -> GuardrailDecision:
        is_probe = context.agent_id == api.READINESS_AGENT_ID
        if is_probe:
            self.probes += 1
            self.started.set()
            if self.wait_for_probe:
                try:
                    await asyncio.Event().wait()
                finally:
                    self.cancelled = True
        elif self.wait_for_request:
            await asyncio.Event().wait()
        state = self.model_state if is_probe else self.requests
        action = (
            GuardrailAction.ALLOW
            if state in {"allowed", "simulated", "unreached"}
            else GuardrailAction.BLOCK
        )
        reason = {
            "auth": "POLICY_EXECUTION_FAILED",
            "timeout": "POLICY_EXECUTION_FAILED",
            "invalid_request": "POLICY_EXECUTION_FAILED",
            "overloaded": "POLICY_EXECUTION_FAILED",
            "refusal": "NEMO_MODEL_REFUSAL",
            "unreached": "POLICIES_PASSED",
        }.get(state, "NEMO_RAIL_PASSED")
        trace = PolicyTrace(
            policy_id="input.nemo_safety",
            implementation="input_validation" if state == "unreached" else "nemo_rail",
            action=action,
            reason_code=reason,
            latency_ms=1.0,
            enforced=True,
            failure_mode=FailureMode.CLOSED,
            failure_class=state
            if state in {"auth", "timeout", "invalid_request", "overloaded"}
            else None,
            model_calls=int(state != "unreached"),
            simulated=state == "simulated",
        )
        decision = GuardrailDecision(
            action=action,
            stage=GuardrailStage.INPUT,
            request_id=context.request_id,
            payload=TextPayload(text=text),
            reason_code=reason,
            safe_message="",
            traces=[trace],
        )
        if self.telemetry is not None:
            self.telemetry.emit(GuardrailEvent.from_decision(decision, context))
        return decision


@pytest.fixture
def fake_live(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GUARDRAILS_DEMO_MODE", "live")
    monkeypatch.setenv("GUARDRAILS_API_TOKEN", _TOKEN)
    monkeypatch.setattr(api, "resolve_region", lambda _: None)
    monkeypatch.setattr(api, "RCADemoService", _FakeService)
    monkeypatch.setattr(api, "_READINESS_RETRY_INTERVAL_SECONDS", 0.02)
    monkeypatch.setattr(api, "_READINESS_PROBE_INTERVAL_SECONDS", 5.0)
    monkeypatch.setattr(api, "_READINESS_RECHECK_DEBOUNCE_SECONDS", 0.02)


def _wait_ready(client: TestClient, status: int = 200) -> None:
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if client.get("/ready").status_code == status:
            return
        time.sleep(0.005)
    pytest.fail(f"readiness never reached {status}")


@pytest.mark.parametrize("probe_state", ["auth", "refusal", "simulated", "unreached"])
def test_live_readiness_requires_a_successful_real_ne_mo_probe(
    fake_live, monkeypatch: pytest.MonkeyPatch, probe_state: str
) -> None:
    service = _FakeService(profile="rca-readonly", providers=None)
    service.model_state = probe_state
    monkeypatch.setattr(api, "RCADemoService", lambda **_: service)
    with TestClient(api.app) as client:
        assert service.started.wait(timeout=2)
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.get("/ready").json() == {"status": "unavailable"}

        service.model_state = "allowed"
        _wait_ready(client)
        assert client.get("/ready").json() == {"status": "ready"}


@pytest.mark.parametrize("failure", ["auth", "timeout"])
def test_live_user_refusal_stays_ready_and_backend_failure_degrades(fake_live, failure) -> None:
    headers = {"Authorization": f"Bearer {_TOKEN}"}
    with TestClient(api.app) as client:
        service = api.app.state.rca_service
        service.model_state = "allowed"
        _wait_ready(client)
        probe_metrics = client.get("/metrics", headers=headers).text
        assert 'guardrail_failures_total{class="auth"}' not in probe_metrics
        assert 'guardrail_decisions_total{stage="input"' not in probe_metrics
        assert 'guardrail_rail_model_calls_total{mode="live"}' not in probe_metrics

        service.requests = "refusal"
        refusal = client.post(
            "/v1/guardrails/input-check", json={"text": "example"}, headers=headers
        )
        assert refusal.status_code == 200
        assert refusal.json()["reason_code"] == "NEMO_MODEL_REFUSAL"
        assert client.get("/ready").status_code == 200

        service.requests = failure
        service.model_state = failure
        unavailable = client.post(
            "/v1/guardrails/input-check", json={"text": "example"}, headers=headers
        )
        assert unavailable.status_code == 503
        assert unavailable.json()["reason_code"] == "GUARDRAIL_UNAVAILABLE"
        _wait_ready(client, 503)
        assert client.get("/health").status_code == 200
        metrics = client.get("/metrics", headers=headers).text
        assert 'guardrail_decisions_total{stage="input",action="block"} 2\n' in metrics
        assert f'guardrail_failures_total{{class="{failure}"}} 1\n' in metrics


@pytest.mark.parametrize("failure", ["auth", "timeout", "invalid_request"])
def test_failed_user_request_does_not_evict_healthy_worker(fake_live, failure) -> None:
    headers = {"Authorization": f"Bearer {_TOKEN}"}
    with TestClient(api.app) as client:
        service = api.app.state.rca_service
        service.model_state = "allowed"
        _wait_ready(client)
        initial_probes = service.probes
        readiness = api.app.state.readiness

        service.requests = failure
        unavailable = client.post(
            "/v1/guardrails/input-check", json={"text": "example"}, headers=headers
        )
        assert unavailable.status_code == 503
        assert client.get("/ready").status_code == 200

        if failure == "invalid_request":
            assert readiness.failure_generation == 0
            assert service.probes == initial_probes
            return
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and service.probes == initial_probes:
            time.sleep(0.005)
        assert service.probes == initial_probes + 1
        assert client.get("/ready").status_code == 200


def test_http_deadline_requests_readiness_probe_without_a_policy_decision(
    fake_live, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api, "_REQUEST_DEADLINE_SECONDS", 0.03)
    headers = {"Authorization": f"Bearer {_TOKEN}"}
    with TestClient(api.app) as client:
        service = api.app.state.rca_service
        service.model_state = "allowed"
        _wait_ready(client)
        service.wait_for_request = True
        service.model_state = "timeout"

        unavailable = client.post(
            "/v1/guardrails/input-check", json={"text": "example"}, headers=headers
        )

        assert unavailable.status_code == 503
        assert "temporarily unavailable" in unavailable.json()["detail"]
        _wait_ready(client, 503)
        metrics = client.get("/metrics", headers=headers).text
        assert 'guardrail_failures_total{class="timeout"} 1\n' in metrics
        assert 'guardrail_decisions_total{stage="input"' not in metrics


def test_readiness_endpoint_uses_cached_state_and_shutdown_cancels_probe(
    fake_live, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _FakeService(profile="rca-readonly", providers=None)
    service.wait_for_probe = True
    monkeypatch.setattr(api, "RCADemoService", lambda **_: service)
    with TestClient(api.app) as client:
        assert service.started.wait(timeout=2)
        for _ in range(4):
            assert client.get("/ready").status_code == 503
        assert service.probes == 1
    assert service.cancelled
    assert service.closed


def test_timed_out_readiness_probe_releases_work_and_recovers(
    fake_live, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _FakeService(profile="rca-readonly", providers=None)
    service.wait_for_probe = True
    monkeypatch.setattr(api, "RCADemoService", lambda **_: service)
    monkeypatch.setattr(api, "_READINESS_PROBE_DEADLINE_SECONDS", 0.03)
    with TestClient(api.app) as client:
        assert service.started.wait(timeout=2)
        assert client.get("/ready").status_code == 503
        deadline = time.monotonic() + 2
        while not service.cancelled and time.monotonic() < deadline:
            time.sleep(0.005)
        assert service.cancelled

        service.model_state = "allowed"
        service.wait_for_probe = False
        _wait_ready(client)


@pytest.mark.asyncio
@pytest.mark.parametrize("raise_backend_error", [False, True])
async def test_readiness_probe_distinguishes_admission_overload(
    monkeypatch: pytest.MonkeyPatch, raise_backend_error: bool
) -> None:
    service = _FakeService(profile="rca-readonly", providers=None)
    readiness = api.Readiness()
    started: asyncio.Queue[None] = asyncio.Queue()
    results: asyncio.Queue[str] = asyncio.Queue()
    clock = 0.0
    check_input = service.check_input

    async def controlled_probe(text: str, context: GuardrailContext) -> GuardrailDecision:
        started.put_nowait(None)
        service.model_state = await results.get()
        if raise_backend_error and service.model_state == "overloaded":
            raise GuardrailBackendError("overloaded", "Bedrock admission queue is full")
        return await check_input(text, context)

    async def finish_probe(result: str, expected_ready: bool) -> None:
        results.put_nowait(result)
        await started.get()
        assert readiness.available is expected_ready

    monkeypatch.setattr(service, "check_input", controlled_probe)
    monkeypatch.setattr(api, "time", SimpleNamespace(monotonic=lambda: clock))
    monkeypatch.setattr(api, "_READINESS_PROBE_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr(api, "_READINESS_RETRY_INTERVAL_SECONDS", 0)
    monitor = asyncio.create_task(api._monitor_backend(service, readiness))
    try:
        async with asyncio.timeout(2):
            await started.get()
            await finish_probe("overloaded", False)
            await finish_probe("allowed", True)
            await finish_probe("overloaded", True)
            clock += 1
            await finish_probe("overloaded", False)
            await finish_probe("allowed", True)
            await finish_probe("auth", False)
    finally:
        monitor.cancel()
        with pytest.raises(asyncio.CancelledError):
            await monitor


@pytest.mark.asyncio
async def test_older_success_cannot_override_newer_backend_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _FakeService(profile="rca-readonly", providers=None)
    service.model_state = "allowed"
    started, release, evaluated = (asyncio.Event() for _ in range(3))
    check_input = service.check_input

    async def gated_probe(text: str, context: GuardrailContext) -> GuardrailDecision:
        started.set()
        await release.wait()
        result = await check_input(text, context)
        evaluated.set()
        return result

    monkeypatch.setattr(service, "check_input", gated_probe)
    readiness = api.Readiness()
    monitor = asyncio.create_task(api._monitor_backend(service, readiness))
    try:
        async with asyncio.timeout(2):
            await started.wait()
            readiness.backend_failed("auth")
            release.set()
            await evaluated.wait()
        assert not readiness.available
    finally:
        monitor.cancel()
        with pytest.raises(asyncio.CancelledError):
            await monitor
