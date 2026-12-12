"""Request-local controls for the packaged NeMo rails."""

from __future__ import annotations

import contextvars
import logging
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from agent_guardrails.exceptions import GuardrailBackendError, ModelUsage

ModelFactory = Callable[[str], Any]
_simulation: contextvars.ContextVar[ModelFactory | None] = contextvars.ContextVar(
    "guardrails_simulated_nemo_model", default=None
)


@contextmanager
def simulated_model(factory: ModelFactory) -> Iterator[None]:
    """Select an explicitly attributed simulation for engines compiled in this scope."""
    token = _simulation.set(factory)
    try:
        yield
    finally:
        _simulation.reset(token)


def current_simulation() -> ModelFactory | None:
    return _simulation.get()


@dataclass(slots=True)
class RailObservation:
    verdict: bool | None = None
    failure: GuardrailBackendError | None = None
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def usage_metrics(self) -> ModelUsage:
        return {
            "model_calls": self.model_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }


_observation: contextvars.ContextVar[RailObservation | None] = contextvars.ContextVar(
    "guardrails_nemo_observation", default=None
)
_private_logging: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "guardrails_nemo_private_logging", default=False
)


_PROVIDER_LOGGERS = frozenset({"nemoguardrails", "anthropic", "botocore", "httpx", "httpcore"})


def _is_provider_logger(name: str) -> bool:
    return name.partition(".")[0] in _PROVIDER_LOGGERS


class _PrivateNeMoLogs(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not _private_logging.get():
            return True
        path = record.pathname.replace("\\", "/")
        return not _is_provider_logger(record.name) and _PROVIDER_LOGGERS.isdisjoint(
            path.split("/")
        )


_log_filter = _PrivateNeMoLogs()


@contextmanager
def private_nemo_logging() -> Iterator[None]:
    """Keep upstream content logs out of the host's logging pipeline for this request."""
    # Logger filters do not apply to records from descendant loggers. Also
    # cover handlers and modules that use the root logger directly.
    root = logging.getLogger()
    root.addFilter(_log_filter)
    for handler in root.handlers:
        handler.addFilter(_log_filter)
    fallback = logging.lastResort
    if fallback is not None:
        fallback.addFilter(_log_filter)
    for name, instance in tuple(logging.Logger.manager.loggerDict.items()):
        if isinstance(instance, logging.Logger) and _is_provider_logger(name):
            instance.addFilter(_log_filter)
            for handler in instance.handlers:
                handler.addFilter(_log_filter)
    token = _private_logging.set(True)
    try:
        yield
    finally:
        _private_logging.reset(token)


@contextmanager
def observe_rail() -> Iterator[RailObservation]:
    observed = RailObservation()
    token = _observation.set(observed)
    try:
        with private_nemo_logging():
            yield observed
    finally:
        _observation.reset(token)


def strict_self_check_parser(response: str) -> list[bool]:
    """Accept a single verdict word with an optional final period."""
    observed = _observation.get()
    value = response.strip().casefold().removesuffix(".")
    if value not in {"yes", "no"}:
        failure = GuardrailBackendError("invalid_response", "NeMo returned an invalid verdict.")
        if observed is not None:
            observed.failure = failure
        raise failure
    safe = value == "no"
    if observed is not None:
        observed.verdict = safe
    return [safe]


class ObservedModel:
    """Record provider failures even when the NeMo action turns them into a refusal."""

    def __init__(self, model: Any) -> None:
        self._model = model

    @property
    def model_name(self) -> str:
        return str(self._model.model_name)

    @property
    def provider_name(self) -> str:
        return str(self._model.provider_name)

    @property
    def provider_url(self) -> str | None:
        return self._model.provider_url

    async def generate_async(self, *args: Any, **kwargs: Any) -> Any:
        observed = _observation.get()
        if observed is None:
            return await self._model.generate_async(*args, **kwargs)
        observed.model_calls += 1
        try:
            response = await self._model.generate_async(*args, **kwargs)
            if response.usage is not None:
                observed.input_tokens += response.usage.input_tokens or 0
                observed.output_tokens += response.usage.output_tokens or 0
            if response.finish_reason == "length":
                raise GuardrailBackendError("truncated", "NeMo's model verdict was truncated.")
            if response.finish_reason == "content_filter":
                raise GuardrailBackendError("refusal", "NeMo's model declined the safety check.")
            if response.finish_reason not in {"stop", "stop_sequence"}:
                raise GuardrailBackendError(
                    "invalid_response", "NeMo's model did not complete a safety verdict."
                )
        except GuardrailBackendError as exc:
            if exc.usage is not None:
                observed.input_tokens += exc.usage["input_tokens"]
                observed.output_tokens += exc.usage["output_tokens"]
            observed.failure = exc
            raise
        except Exception:
            observed.failure = GuardrailBackendError("outage", "NeMo's model request failed.")
            raise observed.failure from None
        return response

    async def stream_async(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        async for chunk in self._model.stream_async(*args, **kwargs):
            yield chunk

    async def close(self) -> None:
        close = getattr(self._model, "close", None)
        if close is not None:
            await close()
