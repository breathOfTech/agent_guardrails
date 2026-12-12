"""Optional FastAPI exception handlers."""

from __future__ import annotations

from typing import Any


def install_guardrail_exception_handlers(app: Any) -> None:
    """Install customer-safe handlers without making FastAPI a core dependency."""

    from fastapi import Request
    from fastapi.responses import JSONResponse

    from agent_guardrails.exceptions import (
        GuardrailBackendError,
        GuardrailBlockedError,
        GuardrailReviewRequiredError,
    )

    def unavailable(request_id: str | None = None) -> JSONResponse:
        content = {
            "status": "unavailable",
            "reason_code": "GUARDRAIL_UNAVAILABLE",
            "message": "A required guardrail is temporarily unavailable.",
        }
        if request_id is not None:
            content["request_id"] = request_id
        return JSONResponse(
            status_code=503,
            content=content,
            headers={"Cache-Control": "no-store"},
        )

    @app.exception_handler(GuardrailBackendError)
    async def backend_handler(request: Request, exc: GuardrailBackendError) -> JSONResponse:
        del request, exc
        return unavailable()

    @app.exception_handler(GuardrailBlockedError)
    async def blocked_handler(request: Request, exc: GuardrailBlockedError) -> JSONResponse:
        del request
        if exc.decision.required_check_failed:
            return unavailable(exc.decision.request_id)
        return JSONResponse(
            status_code=422,
            content={
                "status": "blocked",
                "reason_code": exc.decision.reason_code,
                "message": str(exc),
                "request_id": exc.decision.request_id,
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.exception_handler(GuardrailReviewRequiredError)
    async def review_handler(request: Request, exc: GuardrailReviewRequiredError) -> JSONResponse:
        del request
        if exc.decision.required_check_failed:
            return unavailable(exc.decision.request_id)
        return JSONResponse(
            status_code=409,
            content={
                "status": "review",
                "reason_code": exc.decision.reason_code,
                "message": str(exc),
                "request_id": exc.decision.request_id,
            },
            headers={"Cache-Control": "no-store"},
        )
