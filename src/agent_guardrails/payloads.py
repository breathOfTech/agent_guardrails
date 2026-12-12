"""Safe transformations over typed guardrail payloads."""

from __future__ import annotations

import contextvars
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cache
from typing import Any

from agent_guardrails.models import (
    GuardrailPayload,
    OutputPayload,
    RetrievalPayload,
    TextPayload,
    ToolCallPayload,
    ToolResultPayload,
)

# Default_Ignorable_Code_Point characters outside category Cf: they render as
# nothing, so they can split a pattern just like a zero-width space.
_IGNORABLE_RANGES: tuple[tuple[int, int], ...] = (
    (0x034F, 0x034F),  # combining grapheme joiner
    (0x17B4, 0x17B5),  # Khmer inherent vowels
    (0x180B, 0x180F),  # Mongolian free variation selectors
    (0xFE00, 0xFE0F),  # variation selectors
    (0xE0000, 0xE0FFF),  # tags and variation selectors supplement
)


# Hangul fillers render as a blank gap, so they stand in for spaces.
_BLANK_FILLERS = frozenset(map(ord, "\u115f\u1160\u3164\uffa0"))


@cache
def _cleanup_table() -> dict[int, str | None]:
    """``str.translate`` table: invisible characters deleted, fillers to spaces.

    Built once, on the first non-ASCII text, from a scan of every code point
    (about 4,300 entries). Characters not in the table pass through unchanged.
    """
    table: dict[int, str | None] = {
        code: None for code in range(0x110000) if unicodedata.category(chr(code)) == "Cf"
    }
    for low, high in _IGNORABLE_RANGES:
        table.update(dict.fromkeys(range(low, high + 1)))
    table.update(dict.fromkeys(_BLANK_FILLERS, " "))
    return table


# Per-request memo: several policies normalize the same text in one stage. It
# lives only for one pipeline evaluation, so raw content is not retained.
_normalized: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "normalized_text", default=None
)


@contextmanager
def normalization_cache() -> Iterator[None]:
    """Reuse normalized text within the enclosed block (one pipeline evaluation)."""
    token = _normalized.set({})
    try:
        yield
    finally:
        _normalized.reset(token)


def prepare_normalization() -> None:
    """Build the lookup table now rather than on the first non-ASCII request."""
    _cleanup_table()


def normalize_text(text: str) -> str:
    """Canonicalize text before pattern matching.

    NFKC folds compatibility characters (full-width letters, ligatures) to their
    plain forms, and dropping invisible characters (zero-width spaces and
    joiners, soft hyphens, bidi controls, variation selectors) stops them from
    splitting a pattern. Blank Hangul fillers become ordinary spaces.

    ASCII text is returned unchanged: none of these characters are ASCII.
    Inside ``normalization_cache()`` results are reused for repeated text.
    """
    if text.isascii():
        return text
    memo = _normalized.get()
    if memo is not None and (hit := memo.get(text)) is not None:
        return hit
    result = unicodedata.normalize("NFKC", text).translate(_cleanup_table())
    if memo is not None:
        memo[text] = result
    return result


def iter_text(payload: GuardrailPayload) -> list[str]:
    if isinstance(payload, TextPayload):
        return [payload.text]
    if isinstance(payload, RetrievalPayload):
        return [document.text for document in payload.documents]
    if isinstance(payload, ToolResultPayload):
        return [payload.content]
    if isinstance(payload, OutputPayload):
        return [payload.text]
    if isinstance(payload, ToolCallPayload):
        return [value for _, value in iter_tool_argument_fields(payload) if isinstance(value, str)]
    return []


def total_text_length(payload: GuardrailPayload) -> int:
    return sum(len(item) for item in iter_text(payload))


def transform_text(payload: GuardrailPayload, transform: Callable[[str], str]) -> GuardrailPayload:
    if isinstance(payload, TextPayload):
        return payload.model_copy(update={"text": transform(payload.text)})
    if isinstance(payload, RetrievalPayload):
        documents = [
            document.model_copy(update={"text": transform(document.text)})
            for document in payload.documents
        ]
        return payload.model_copy(update={"documents": documents})
    if isinstance(payload, ToolResultPayload):
        return payload.model_copy(update={"content": transform(payload.content)})
    if isinstance(payload, OutputPayload):
        return payload.model_copy(update={"text": transform(payload.text)})
    if isinstance(payload, ToolCallPayload):
        arguments = _transform_json_strings(payload.call.arguments, transform)
        return payload.model_copy(
            update={"call": payload.call.model_copy(update={"arguments": arguments})}
        )
    return payload


def payload_item_count(payload: GuardrailPayload) -> int:
    if isinstance(payload, RetrievalPayload):
        return len(payload.documents)
    return 1


def iter_tool_argument_fields(payload: ToolCallPayload) -> Iterator[tuple[str | None, Any]]:
    """Walk tool arguments with their structured field names."""
    stack: list[tuple[str | None, Any]] = [(None, payload.call.arguments)]
    seen_containers: set[int] = set()
    node_count = 0
    while stack:
        key, current = stack.pop()
        node_count += 1
        if node_count > 100_000:
            raise ValueError("tool argument structure is too large")
        yield key, current
        if isinstance(current, dict | list):
            identity = id(current)
            if identity in seen_containers:
                raise ValueError("tool argument structure contains a cycle or shared container")
            seen_containers.add(identity)
            if node_count + len(stack) + len(current) > 100_000:
                raise ValueError("tool argument structure is too large")
        if isinstance(current, dict):
            stack.extend(
                (name if isinstance(name, str) else None, item) for name, item in current.items()
            )
        elif isinstance(current, list):
            stack.extend((None, item) for item in current)


def _transform_json_strings(value: Any, transform: Callable[[str], str]) -> Any:
    seen_containers: set[int] = set()
    node_count = [0]

    def visit(current: Any, depth: int) -> Any:
        node_count[0] += 1
        if depth > 64 or node_count[0] > 100_000:
            raise ValueError("tool argument structure exceeds safety limits")
        if isinstance(current, str):
            return transform(current)
        if isinstance(current, dict):
            identity = id(current)
            if identity in seen_containers:
                raise ValueError("tool argument structure contains a cycle or shared container")
            seen_containers.add(identity)
            return {key: visit(item, depth + 1) for key, item in current.items()}
        if isinstance(current, list):
            identity = id(current)
            if identity in seen_containers:
                raise ValueError("tool argument structure contains a cycle or shared container")
            seen_containers.add(identity)
            return [visit(item, depth + 1) for item in current]
        return current

    return visit(value, 1)
