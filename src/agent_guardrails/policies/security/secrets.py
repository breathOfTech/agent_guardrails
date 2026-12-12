"""Credential and private-key detection and redaction."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import Field

from agent_guardrails.models import (
    GuardrailAction,
    GuardrailRequest,
    PolicyOutcome,
    ToolCallPayload,
)
from agent_guardrails.payloads import (
    iter_text,
    iter_tool_argument_fields,
    normalize_text,
    transform_text,
)
from agent_guardrails.policies._common import PolicySettings, allow_outcome, block_outcome
from agent_guardrails.policies.security._redaction import redact_preserving
from agent_guardrails.policy import GuardrailPolicy
from agent_guardrails.providers.base import ProviderRegistry


class SensitiveDataSettings(PolicySettings):
    redact_token: str = Field(default="[REDACTED_SECRET]", min_length=1, max_length=64)
    block_private_keys: bool = True
    action: Literal["block", "redact"] = "redact"


_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("AWS_ACCESS_KEY", re.compile(r"\b(?:AKIA|ASIA|ABIA|ACCA)[A-Z0-9]{16}\b")),
    ("GITHUB_TOKEN", re.compile(r"\bgh[opsur]_[A-Za-z0-9]{20,255}\b")),
    ("GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("OPENAI_STYLE_KEY", re.compile(r"\bsk-[A-Za-z0-9_-]{20,255}\b")),
    ("SLACK_TOKEN", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,255}\b")),
    (
        "GITLAB_TOKEN",
        re.compile(
            r"\b(?:glpat|gloas|gldt|glrtr?|glcbt|gljsrt|glptt|glft|glimt|glagent|glwt|glsoat)"
            r"-[A-Za-z0-9_-]{16,}+"
        ),
    ),
    (
        "JWT",
        re.compile(
            r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{5,}+\."
            r"[A-Za-z0-9_-]{5,}+\.[A-Za-z0-9_-]{5,}+"
        ),
    ),
    (
        "AUTHORIZATION_HEADER",
        re.compile(
            r"(?i)\b(?:Proxy-)?Authorization\s*+:\s*+(?:Basic|Bearer)\s++[A-Za-z0-9._~+/=-]{8,}+"
        ),
    ),
)

_KEY_KIND = r"(?:(?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY|PGP PRIVATE KEY BLOCK)"
_PRIVATE_KEY_START = re.compile(rf"-----BEGIN {_KEY_KIND}-----")
_PRIVATE_KEY_MARKER = re.compile(rf"-----(BEGIN|END) ({_KEY_KIND})-----")

_CREDENTIAL_FIELD = (
    r"(?:password|passwd|api[_-]?key|access[_-]?token|refresh[_-]?token"
    r"|client[_-]?secret|(?:aws[_-]?)?secret[_-]?access[_-]?key|(?:aws[_-]?)?session[_-]?token"
    r"|(?:proxy[_-]?)?authorization)"
)
_SECRET_NAME = re.compile(_CREDENTIAL_FIELD, re.IGNORECASE)
_NAMED_SECRET_PATTERN = re.compile(
    rf"""(?<![\w-])['"]?{_CREDENTIAL_FIELD}(?![\w-])['"]?\s*+[:=]\s*+"""
    r"""(?P<value>"(?:[^"\\\r\n]|\\[^\r\n])++"?|'(?:[^'\\\r\n]|\\[^\r\n])++'?"""
    r"""|[A-Za-z0-9._~+/=-]{8,}+)""",
    re.IGNORECASE,
)
_URL_AUTHORITY = re.compile(r"""(?i)\b[a-z][a-z0-9+.-]{0,31}://(?P<authority>[^/\s?#<>"']++)""")


def _redact_private_keys(text: str, token: str) -> tuple[str, int]:
    # Scan delimiters once, including incomplete or repeated opening markers.
    parts: list[str] = []
    start = 0
    kind: str | None = None
    cursor = 0
    count = 0
    for match in _PRIVATE_KEY_MARKER.finditer(text):
        boundary, category = match.groups()
        if boundary == "BEGIN" and kind is None:
            start, kind = match.start(), category
        elif boundary == "END" and kind == category:
            parts.extend((text[cursor:start], token))
            cursor, kind = match.end(), None
            count += 1
    if kind is not None:
        parts.extend((text[cursor:start], token))
        return "".join(parts), count + 1
    return "".join(parts) + text[cursor:], count


def _redact_credentials(text: str, token: str) -> tuple[str, int]:
    count = 0
    double_quoted_token = json.dumps(token, ensure_ascii=False)
    single_quoted_token = "'" + token.replace("\\", "\\\\").replace("'", "\\'") + "'"

    def named_field(match: re.Match[str]) -> str:
        nonlocal count
        value = match.group("value")
        if value in {token, double_quoted_token, single_quoted_token}:
            return match.group()
        count += 1
        replacement = {
            '"': double_quoted_token,
            "'": single_quoted_token,
        }.get(value[0], token)
        return match.group()[: match.start("value") - match.start()] + replacement

    def url_authority(match: re.Match[str]) -> str:
        nonlocal count
        credentials, separator, host = match.group("authority").rpartition("@")
        if separator and host and ":" in credentials:
            count += 1
            return match.group()[: match.start("authority") - match.start()] + token + "@" + host
        return match.group()

    result, private_keys = _redact_private_keys(text, token)
    result = _NAMED_SECRET_PATTERN.sub(named_field, result)
    result = _URL_AUTHORITY.sub(url_authority, result)
    count += private_keys
    for _, pattern in _SECRET_PATTERNS:
        result, matches = pattern.subn(lambda _: token, result)
        count += matches
    return result, count


class SensitiveDataPolicy(GuardrailPolicy):
    def __init__(self, policy_id: str, settings: SensitiveDataSettings) -> None:
        super().__init__(policy_id)
        self.settings = settings

    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        texts = [normalize_text(text) for text in iter_text(request.payload)]
        if self.settings.action == "block" and isinstance(request.payload, ToolCallPayload):
            for field, value in iter_tool_argument_fields(request.payload):
                if field is None:
                    continue
                normalized = normalize_text(field)
                if _SECRET_NAME.fullmatch(normalized) and (
                    (isinstance(value, str) and bool(value.strip()))
                    or (isinstance(value, dict | list) and bool(value))
                    or type(value) in {int, float}
                ):
                    return self._blocked_secret()
                texts.append(normalized)
        if self.settings.block_private_keys and any(
            _PRIVATE_KEY_START.search(text) for text in texts
        ):
            return block_outcome(
                self.policy_id,
                "PRIVATE_KEY_DETECTED",
                "Private key material cannot be processed.",
            )

        token = self.settings.redact_token
        if self.settings.action == "block":
            if any(_redact_credentials(text, token)[1] for text in texts):
                return self._blocked_secret()
            return allow_outcome(self.policy_id, "NO_SECRET_DETECTED")

        count = 0

        def redact(text: str) -> str:
            nonlocal count
            result, matches = redact_preserving(text, lambda text: _redact_credentials(text, token))
            count += matches
            return result

        replacement = transform_text(request.payload, redact)
        if count:
            return PolicyOutcome(
                action=GuardrailAction.REDACT,
                policy_id=self.policy_id,
                reason_code="SECRET_REDACTED",
                safe_message="Credential-like content was redacted.",
                replacement=replacement,
                metadata={"redacted_count": count},
            )
        return allow_outcome(self.policy_id, "NO_SECRET_DETECTED")

    def _blocked_secret(self) -> PolicyOutcome:
        return block_outcome(
            self.policy_id,
            "SECRET_DETECTED",
            "The content contains credential-like data.",
        )


def sensitive_data_factory(
    policy_id: str, settings: Mapping[str, Any], providers: ProviderRegistry
) -> GuardrailPolicy:
    del providers
    return SensitiveDataPolicy(policy_id, SensitiveDataSettings.model_validate(settings))
