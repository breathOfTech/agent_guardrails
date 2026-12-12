"""HTTP limits and local-demo access control."""

from __future__ import annotations

import asyncio
import hmac
import ipaddress
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

from fastapi.responses import JSONResponse
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# 16,000 JSON characters can occupy up to 192,000 escaped bytes.
_MAX_BODY_BYTES = 200_000
_BODY_DEADLINE_SECONDS = 5.0
_Budget = Literal["api", "metrics"]


def _rate_limit(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        limit = int(value)
    except ValueError:
        raise ValueError(f"{name} must be an integer from 1 to 100000") from None
    if not 1 <= limit <= 100_000:
        raise ValueError(f"{name} must be an integer from 1 to 100000")
    return limit


@dataclass(slots=True)
class DemoAccess:
    token: str | None
    mode: str
    allow_anonymous_offline: bool
    global_limit: int = 120
    peer_limit: int = 60
    metrics_global_limit: int = 120
    metrics_peer_limit: int = 60
    _window: int = -1
    _attempts: Counter[tuple[_Budget, bool]] = field(default_factory=Counter)
    _peers: Counter[tuple[_Budget, bool, str]] = field(default_factory=Counter)

    @classmethod
    def from_environment(
        cls, token: str | None, mode: str, allow_anonymous_offline: bool
    ) -> DemoAccess:
        return cls(
            token,
            mode,
            allow_anonymous_offline,
            global_limit=_rate_limit("GUARDRAILS_DEMO_API_GLOBAL_PER_MINUTE", 120),
            peer_limit=_rate_limit("GUARDRAILS_DEMO_API_PEER_PER_MINUTE", 60),
            metrics_global_limit=_rate_limit("GUARDRAILS_DEMO_METRICS_GLOBAL_PER_MINUTE", 120),
            metrics_peer_limit=_rate_limit("GUARDRAILS_DEMO_METRICS_PEER_PER_MINUTE", 60),
        )

    def admit(self, peer: str, *, authorized: bool = True, budget: _Budget = "api") -> bool:
        """Keep API, metrics, and rejected-authentication rate budgets separate."""
        window = int(time.monotonic() // 60)
        if window != self._window:
            self._window = window
            self._attempts.clear()
            self._peers.clear()
        global_limit, peer_limit = (
            (self.metrics_global_limit, self.metrics_peer_limit)
            if budget == "metrics"
            else (self.global_limit, self.peer_limit)
        )
        total_key = (budget, authorized)
        peer_key = (budget, authorized, peer)
        if self._attempts[total_key] >= global_limit or self._peers[peer_key] >= peer_limit:
            return False
        self._peers[peer_key] += 1
        self._attempts[total_key] += 1
        return True

    def authorized(self, authorization: str, peer: str) -> bool:
        if self.token is not None:
            scheme, _, value = authorization.partition(" ")
            return (
                scheme.lower() == "bearer"
                and len(value) <= 512
                and hmac.compare_digest(value.encode("utf-8"), self.token.encode("ascii"))
            )
        if self.mode != "offline":
            return False
        if self.allow_anonymous_offline:
            return True
        try:
            return ipaddress.ip_address(peer).is_loopback
        except ValueError:
            return False


class _BodyError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


async def _read_body(headers: Headers, receive: Receive) -> bytes | None:
    content_type = headers.get("content-type", "").split(";", 1)[0].strip().casefold()
    if content_type != "application/json":
        raise _BodyError(415, "Expected an application/json request.")
    lengths = headers.getlist("content-length")
    if lengths:
        length = lengths[0]
        if len(lengths) != 1 or not length.isascii() or not length.isdigit():
            raise _BodyError(400, "Invalid request body length.")
        significant = length.lstrip("0") or "0"
        if len(significant) > len(str(_MAX_BODY_BYTES)) or int(significant) > _MAX_BODY_BYTES:
            raise _BodyError(413, "Request body exceeds the size limit.")

    data = bytearray()
    try:
        async with asyncio.timeout(_BODY_DEADLINE_SECONDS):
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return None
                body: bytes = message.get("body", b"")
                if len(body) > _MAX_BODY_BYTES - len(data):
                    raise _BodyError(413, "Request body exceeds the size limit.")
                data.extend(body)
                if not message.get("more_body", False):
                    return bytes(data)
    except TimeoutError:
        raise _BodyError(408, "Request body deadline exceeded.") from None


class RequestBoundary:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["Cache-Control"] = "no-store"
                headers["X-Content-Type-Options"] = "nosniff"
            await send(message)

        path: str = scope["path"]
        if path == "/metrics" or path.startswith("/v1/"):
            access: DemoAccess = scope["app"].state.access
            headers = Headers(scope=scope)
            client = scope.get("client")
            peer = client[0] if client else ""
            authorized = access.authorized(headers.get("authorization", ""), peer)
            budget: _Budget = "metrics" if path == "/metrics" else "api"
            if not access.admit(peer, authorized=authorized, budget=budget):
                response = JSONResponse({"detail": "Request limit reached."}, status_code=429)
                await response(scope, receive, send_headers)
                return
            if not authorized:
                response = JSONResponse(
                    {"detail": "Authentication required."},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
                await response(scope, receive, send_headers)
                return
            if path.startswith("/v1/") and scope["method"] == "POST":
                try:
                    body = await _read_body(headers, receive)
                except _BodyError as exc:
                    response = JSONResponse({"detail": exc.detail}, status_code=exc.status)
                    await response(scope, receive, send_headers)
                    return
                if body is None:
                    return

                delivered = False

                async def replay_body() -> Message:
                    nonlocal delivered
                    if delivered:
                        return await receive()
                    delivered = True
                    return {"type": "http.request", "body": body, "more_body": False}

                await self.app(scope, replay_body, send_headers)
                return
        await self.app(scope, receive, send_headers)
