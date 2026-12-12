"""Small hardened HTTP helpers shared by semantic providers."""

from __future__ import annotations

import ipaddress
import json
from collections.abc import Mapping
from typing import Any

import httpx


async def post_json_limited(
    client: httpx.AsyncClient,
    path: str,
    *,
    payload: Mapping[str, Any],
    headers: Mapping[str, str] | None = None,
    max_response_bytes: int,
) -> Any:
    """POST JSON and parse a bounded JSON response.

    The response is streamed and capped after content decoding so a compromised
    classifier cannot return an unbounded compressed or plain-text body.
    """
    if max_response_bytes < 1:
        raise ValueError("max_response_bytes must be positive")
    chunks: list[bytes] = []
    size = 0
    async with client.stream("POST", path, headers=headers, json=dict(payload)) as response:
        response.raise_for_status()
        content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json" and not content_type.endswith("+json"):
            raise ValueError("decision service must return JSON")
        declared_length = response.headers.get("content-length")
        if declared_length is not None:
            try:
                parsed_length = int(declared_length)
            except ValueError as exc:
                raise ValueError("decision service returned an invalid content length") from exc
            if parsed_length < 0:
                raise ValueError("decision service returned an invalid content length")
            if parsed_length > max_response_bytes:
                raise ValueError("decision service response exceeds the safety limit")
        async for chunk in response.aiter_bytes():
            size += len(chunk)
            if size > max_response_bytes:
                raise ValueError("decision service response exceeds the safety limit")
            chunks.append(chunk)
    try:
        return json.loads(b"".join(chunks))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("decision service returned invalid JSON") from exc


def is_loopback_host(hostname: str) -> bool:
    """True for ``localhost`` and loopback IP addresses (127.0.0.0/8, ::1)."""
    if hostname.casefold() == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False
