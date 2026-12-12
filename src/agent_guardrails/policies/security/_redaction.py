"""Redaction helper shared by the secret and PII policies."""

from __future__ import annotations

from collections.abc import Callable

from agent_guardrails.payloads import normalize_text


def redact_preserving(text: str, substitute: Callable[[str], tuple[str, int]]) -> tuple[str, int]:
    """Redact on the original text; normalize only to expose hidden matches.

    Normalization (NFKC, invisible characters removed) can alter unrelated text,
    such as emoji sequences and scripts that use joiners. It is applied only to
    a string that still contains a match after the plain substitution.
    """
    result, plain = substitute(text)
    normalized = normalize_text(result)
    if normalized == result:
        return result, plain
    hidden_result, hidden = substitute(normalized)
    if hidden:
        return hidden_result, plain + hidden
    return result, plain
