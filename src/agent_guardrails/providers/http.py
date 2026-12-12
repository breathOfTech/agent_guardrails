"""Hardened adapter for an internal or third-party semantic decision API."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from urllib.parse import urlparse

import httpx
from pydantic import ValidationError

from agent_guardrails.models import GuardrailContext
from agent_guardrails.providers._http import is_loopback_host, post_json_limited
from agent_guardrails.providers.base import SemanticVerdict


@dataclass(slots=True)
class HttpDecisionJudge:
    """Call a reviewed structured-decision endpoint.

    This is intentionally a small, generic contract rather than an assumption
    about any vendor's API. The remote endpoint must return a JSON object that
    validates as :class:`SemanticVerdict`.
    """

    endpoint: str
    allowed_hosts: frozenset[str]
    auth_token_env: str | None = None
    timeout_seconds: float = 5.0
    max_request_chars: int = 100_000
    max_response_bytes: int = 64 * 1024
    _client: httpx.AsyncClient | None = field(init=False, default=None, repr=False)
    _path: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not 0.05 <= self.timeout_seconds <= 120:
            raise ValueError("timeout_seconds must be between 0.05 and 120")
        if not 1 <= self.max_request_chars <= 10_000_000:
            raise ValueError("max_request_chars is invalid")
        if not 128 <= self.max_response_bytes <= 10_000_000:
            raise ValueError("max_response_bytes is invalid")
        parsed = urlparse(self.endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("decision endpoint must be an absolute HTTP(S) URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("decision endpoint cannot contain credentials, query, or fragment")
        base_path = parsed.path or "/"
        if len(base_path) > 2048 or base_path.startswith("//") or "\\" in base_path:
            raise ValueError("decision endpoint path is invalid")
        normalized_hosts = frozenset(host.casefold() for host in self.allowed_hosts)
        if any(not host or len(host) > 253 for host in normalized_hosts):
            raise ValueError("allowed_hosts contains an invalid host")
        self.allowed_hosts = normalized_hosts
        hostname = parsed.hostname.casefold()
        local = is_loopback_host(hostname)
        if not local and parsed.scheme != "https":
            raise ValueError("remote decision endpoints must use HTTPS")
        if not local and hostname not in self.allowed_hosts:
            raise ValueError("remote decision endpoint is not in the host allowlist")
        if self.auth_token_env is not None and (
            not self.auth_token_env or len(self.auth_token_env) > 128
        ):
            raise ValueError("auth_token_env is invalid")
        self._path = base_path
        authority = f"{parsed.scheme}://{hostname}"
        if parsed.port is not None:
            authority += f":{parsed.port}"
        self.endpoint = authority

    async def judge(
        self,
        *,
        policy_id: str,
        policy_instruction: str,
        content: str,
        context: GuardrailContext,
    ) -> SemanticVerdict:
        if len(content) > self.max_request_chars:
            raise ValueError("decision request exceeds the safety limit")
        if len(policy_instruction) > 16_000:
            raise ValueError("decision policy instruction exceeds the safety limit")
        headers: dict[str, str] = {}
        if self.auth_token_env is not None:
            token = os.getenv(self.auth_token_env)
            if not token:
                raise RuntimeError("decision-service authentication is not configured")
            headers["Authorization"] = f"Bearer {token}"
        data = await post_json_limited(
            self._client_instance(),
            self._path,
            headers=headers,
            payload={
                "policy_id": policy_id,
                "instruction": policy_instruction,
                "content": content,
                "context": {
                    "request_id": context.request_id,
                    "agent_id": context.agent_id,
                    "profile": context.profile,
                },
            },
            max_response_bytes=self.max_response_bytes,
        )
        try:
            return SemanticVerdict.model_validate(data)
        except (ValueError, ValidationError) as exc:
            raise ValueError("decision service returned an invalid verdict") from exc

    def _client_instance(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.endpoint,
                timeout=httpx.Timeout(self.timeout_seconds),
                follow_redirects=False,
                trust_env=False,
                headers={"Accept": "application/json", "Content-Type": "application/json"},
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
