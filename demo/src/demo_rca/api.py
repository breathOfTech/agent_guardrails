"""Local FastAPI demonstration of reusable agent guardrails."""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import AsyncIterator, Coroutine
from contextlib import asynccontextmanager, nullcontext, suppress
from typing import Any, TypeVar

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from agent_guardrails import (
    BedrockSemanticJudge,
    GuardrailAction,
    GuardrailContext,
    ProviderRegistry,
    TextPayload,
)
from agent_guardrails.exceptions import GuardrailBackendError
from agent_guardrails.integrations.fastapi import install_guardrail_exception_handlers
from agent_guardrails.policies.adapters.nemo_bedrock import resolve_region
from agent_guardrails.providers._resilience import bedrock_request_deadline
from demo_rca._http_boundary import DemoAccess, RequestBoundary
from demo_rca._observability import READINESS_AGENT_ID, DemoMetrics, Readiness
from demo_rca.graph import RCADemoService
from demo_rca.offline import use_stub_nemo_model

_T = TypeVar("_T")
_REQUEST_DEADLINE_SECONDS = 15.0
_STARTUP_DEADLINE_SECONDS = 20.0
_MAX_INPUT_CHARACTERS = 16_000
_READINESS_PROBE_DEADLINE_SECONDS = 10.0
_READINESS_PROBE_INTERVAL_SECONDS = 60.0
_READINESS_RETRY_INTERVAL_SECONDS = 15.0
_READINESS_RECHECK_DEBOUNCE_SECONDS = 0.1
# A harmless input from the checked-in RCA evaluation fixtures.
_READINESS_PROMPT = "Why did build 123 fail?"
_UNAVAILABLE = "A required guardrail is temporarily unavailable."


class RCARequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=_MAX_INPUT_CHARACTERS)
    request_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_.-]{1,128}$")


class InputCheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=_MAX_INPUT_CHARACTERS)


async def _monitor_backend(service: RCADemoService, readiness: Readiness) -> None:
    overload_grace_until: float | None = None
    while True:
        readiness.recheck_requested.clear()
        generation = readiness.failure_generation
        deadline = time.monotonic() + _READINESS_PROBE_DEADLINE_SECONDS
        overloaded = False
        try:
            with bedrock_request_deadline(deadline):
                async with asyncio.timeout(_READINESS_PROBE_DEADLINE_SECONDS):
                    result = await service.engine.check_input(
                        _READINESS_PROMPT,
                        GuardrailContext(agent_id=READINESS_AGENT_ID, profile=service.profile),
                    )
            successful = result.allowed and any(
                trace.enforced
                and trace.implementation == "nemo_rail"
                and trace.reason_code == "NEMO_RAIL_PASSED"
                and trace.action == GuardrailAction.ALLOW
                and trace.model_calls > 0
                and not trace.simulated
                and not (trace.error or trace.failure_class)
                for trace in result.traces
            )
            overloaded = any(
                trace.enforced
                and not trace.simulated
                and trace.reason_code == result.reason_code
                and trace.failure_class == "overloaded"
                for trace in result.traces
            )
        except GuardrailBackendError as exc:
            successful = False
            overloaded = exc.failure_class == "overloaded"
        except Exception:
            successful = False
        if not successful:
            if overloaded:
                # Admission refused the probe before it could establish provider health.
                now = time.monotonic()
                if overload_grace_until is None:
                    overload_grace_until = now + _READINESS_PROBE_INTERVAL_SECONDS
                if now >= overload_grace_until:
                    readiness.available = False
            else:
                overload_grace_until = None
                readiness.available = False
            await asyncio.sleep(_READINESS_RETRY_INTERVAL_SECONDS)
            continue
        if generation == readiness.failure_generation:
            overload_grace_until = None
            readiness.available = True
            try:
                async with asyncio.timeout(_READINESS_PROBE_INTERVAL_SECONDS):
                    await readiness.recheck_requested.wait()
            except TimeoutError:
                continue
        # Coalesce failures before probing again. A stale success leaves the last
        # confirmed readiness in place and cannot override a newer signal.
        await asyncio.sleep(_READINESS_RECHECK_DEBOUNCE_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    mode = os.getenv("GUARDRAILS_DEMO_MODE", "live")
    if mode not in {"live", "offline"}:
        raise ValueError("GUARDRAILS_DEMO_MODE must be live or offline")
    token = os.getenv("GUARDRAILS_API_TOKEN") or None
    if token is not None and (
        len(token) < 32
        or len(token) > 512
        or not token.isascii()
        or not token.isprintable()
        or any(ch.isspace() for ch in token)
    ):
        raise ValueError("GUARDRAILS_API_TOKEN must be a 32-512 character ASCII bearer token")
    if mode == "live" and token is None:
        raise ValueError("GUARDRAILS_API_TOKEN is required in live demo mode")
    app.state.access = DemoAccess.from_environment(
        token, mode, os.getenv("GUARDRAILS_DEMO_ALLOW_ANONYMOUS_OFFLINE") == "1"
    )
    app.state.readiness = readiness = Readiness()
    app.state.metrics = metrics = DemoMetrics(readiness=readiness if mode == "live" else None)
    app.state.mode = mode

    providers = ProviderRegistry()
    bedrock_region = resolve_region(None) if mode == "live" else None
    if bedrock_region:
        providers.add_semantic_judge(
            "bedrock-safety",
            BedrockSemanticJudge(
                aws_region=bedrock_region,
                aws_profile=os.getenv("GUARDRAILS_BEDROCK_AWS_PROFILE") or None,
            ),
        )
    profile = os.getenv("GUARDRAILS_PROFILE") or "rca-readonly"
    with use_stub_nemo_model() if mode == "offline" else nullcontext():
        service = RCADemoService(profile=profile, providers=providers, telemetry=metrics)
        app.state.rca_service = service
        monitor: asyncio.Task[None] | None = None
        try:
            async with asyncio.timeout(_STARTUP_DEADLINE_SECONDS):
                await service.engine.warmup()
            if mode == "live":
                monitor = asyncio.create_task(_monitor_backend(service, readiness))
            else:
                readiness.available = True
            yield
        finally:
            if monitor is not None:
                monitor.cancel()
                with suppress(asyncio.CancelledError):
                    await monitor
            readiness.available = False
            await service.close()


app = FastAPI(
    title="Agent Guardrails RCA Demo",
    description="Local demonstration of reusable AI-agent guardrails.",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
app.add_middleware(RequestBoundary)
install_guardrail_exception_handlers(app)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
async def ready(request: Request) -> JSONResponse:
    readiness: Readiness | None = getattr(request.app.state, "readiness", None)
    is_ready = readiness is not None and readiness.available
    return JSONResponse(
        {"status": "ready" if is_ready else "unavailable"},
        status_code=200 if is_ready else 503,
    )


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics(request: Request) -> str:
    collector: DemoMetrics = request.app.state.metrics
    return collector.render()


async def _watch_disconnect(request: Request) -> None:
    # The route runs after FastAPI has consumed the bounded request body.
    while (await request.receive())["type"] != "http.disconnect":
        pass


async def _run_with_budget(request: Request, operation: Coroutine[Any, Any, _T]) -> _T:
    collector: DemoMetrics = request.app.state.metrics
    started = time.monotonic()
    deadline = started + _REQUEST_DEADLINE_SECONDS
    with bedrock_request_deadline(deadline):
        work = asyncio.create_task(operation)
    disconnect = asyncio.create_task(_watch_disconnect(request))
    try:
        done, _ = await asyncio.wait(
            (work, disconnect),
            timeout=max(0.0, deadline - time.monotonic()),
            return_when=asyncio.FIRST_COMPLETED,
        )
        if disconnect in done:
            raise HTTPException(status_code=499, detail="Client disconnected.")
        if work not in done:
            collector.failure("timeout", verify_backend=True)
            raise HTTPException(status_code=503, detail=_UNAVAILABLE)
        return work.result()
    except GuardrailBackendError as exc:
        collector.failure(exc.failure_class, verify_backend=True)
        raise HTTPException(status_code=503, detail=_UNAVAILABLE) from None
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=500, detail="An internal error occurred.") from None
    finally:
        work.cancel()
        disconnect.cancel()
        await asyncio.gather(work, disconnect, return_exceptions=True)
        collector.latency_count += 1
        collector.latency_sum += time.monotonic() - started


def _safe_traces(traces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = ("policy_id", "category", "action", "reason_code", "enforced", "simulated")
    return [{key: trace[key] for key in fields if key in trace} for trace in traces]


@app.post("/v1/rca")
async def run_rca(payload: RCARequest, request: Request) -> JSONResponse:
    service: RCADemoService = request.app.state.rca_service
    result = await _run_with_budget(
        request, service.run(payload.message, request_id=payload.request_id)
    )
    guardrail_trace = []
    for entry in result.get("guardrail_trace", []):
        fields = (
            "stage",
            "action",
            "reason_code",
            "policy_version",
            "base_policy_version",
            "baseline_enforced",
            "library_version",
            "config_digest",
            "simulated",
        )
        stage = {key: entry[key] for key in fields if key in entry}
        stage["policies"] = _safe_traces(entry.get("policies", []))
        guardrail_trace.append(stage)
    return JSONResponse(
        {
            "request_id": result.get("request_id"),
            "status": result.get("status"),
            "reason_code": result.get("reason_code"),
            "response": result.get("response"),
            "guardrail_trace": guardrail_trace,
            "mode": request.app.state.mode,
        },
        status_code=503 if result.get("status") == "unavailable" else 200,
    )


@app.post("/v1/guardrails/input-check")
async def input_check(payload: InputCheckRequest, request: Request) -> JSONResponse:
    service: RCADemoService = request.app.state.rca_service
    context = GuardrailContext(agent_id="guardrail-api", profile=service.profile)
    decision = await _run_with_budget(request, service.engine.check_input(payload.text, context))
    unavailable = decision.required_check_failed
    safe_text = None
    if decision.allowed and not unavailable and isinstance(decision.payload, TextPayload):
        safe_text = decision.payload.text
    return JSONResponse(
        {
            "request_id": decision.request_id,
            "policy_version": decision.policy_version,
            "base_policy_version": decision.base_policy_version,
            "baseline_enforced": decision.baseline_enforced,
            "library_version": decision.library_version,
            "config_digest": decision.config_digest,
            "simulated": decision.simulated,
            "action": "block" if unavailable else decision.action.value,
            "reason_code": "GUARDRAIL_UNAVAILABLE" if unavailable else decision.reason_code,
            "message": _UNAVAILABLE if unavailable else decision.safe_message,
            "safe_text": safe_text,
            "traces": _safe_traces([trace.model_dump(mode="json") for trace in decision.traces]),
            "mode": request.app.state.mode,
        },
        status_code=503 if unavailable else 200,
    )


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    del request
    errors = exc.errors()
    detail = "Invalid request."
    if len(errors) == 1:
        error = errors[0]
        if (
            error["type"] == "string_too_long"
            and error["loc"] in (("body", "message"), ("body", "text"))
            and error.get("ctx", {}).get("max_length") == _MAX_INPUT_CHARACTERS
        ):
            detail = f"Input text exceeds the {_MAX_INPUT_CHARACTERS:,}-character limit."
    return JSONResponse(status_code=422, content={"detail": detail})


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    del request, exc
    return JSONResponse(
        status_code=500,
        content={"status": "error", "message": "An internal error occurred."},
        headers={"Cache-Control": "no-store"},
    )
