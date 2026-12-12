"""Shared admission and resilience for Bedrock calls."""

from __future__ import annotations

import asyncio
import os
import random
import time
from collections import deque
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Lock
from typing import TypeVar

import httpx
from pydantic import ValidationError

from agent_guardrails.exceptions import GuardrailBackendError

_T = TypeVar("_T")
BedrockTarget = tuple[str, str | None, str, str]
_RETRYABLE = frozenset({"throttled", "timeout", "outage"})
_DEFAULT_MAX_CONCURRENT = 12
_DEFAULT_MAX_QUEUED = 16
_DEFAULT_QUEUE_SECONDS = 2.0
_STALE_ADMISSION_CHECK_SECONDS = 0.1
_request_deadline: ContextVar[float | None] = ContextVar("bedrock_request_deadline", default=None)


@contextmanager
def bedrock_request_deadline(deadline: float) -> Iterator[None]:
    """Apply an absolute monotonic deadline to Bedrock calls in this request."""
    previous = _request_deadline.get()
    token = _request_deadline.set(deadline if previous is None else min(previous, deadline))
    try:
        yield
    finally:
        _request_deadline.reset(token)


@dataclass(slots=True)
class _Circuit:
    failures: int = 0
    open_until: float = 0
    probing: bool = False
    generation: int = 0


@dataclass(frozen=True, slots=True)
class _AdmissionLimits:
    max_concurrent: int = _DEFAULT_MAX_CONCURRENT
    max_queued: int = _DEFAULT_MAX_QUEUED
    queue_timeout_seconds: float = _DEFAULT_QUEUE_SECONDS

    def __post_init__(self) -> None:
        if not 1 <= self.max_concurrent <= 256:
            raise ValueError("max_concurrent must be between 1 and 256")
        if not 0 <= self.max_queued <= 1024:
            raise ValueError("max_queued must be between 0 and 1024")
        if not 0 <= self.queue_timeout_seconds <= 5:
            raise ValueError("queue_timeout_seconds must be between 0 and 5")

    @classmethod
    def from_environment(cls) -> _AdmissionLimits:
        try:
            return cls(
                max_concurrent=int(
                    os.getenv("GUARDRAILS_BEDROCK_MAX_CONCURRENT", str(_DEFAULT_MAX_CONCURRENT))
                ),
                max_queued=int(
                    os.getenv("GUARDRAILS_BEDROCK_MAX_QUEUED", str(_DEFAULT_MAX_QUEUED))
                ),
                queue_timeout_seconds=float(
                    os.getenv(
                        "GUARDRAILS_BEDROCK_QUEUE_TIMEOUT_SECONDS", str(_DEFAULT_QUEUE_SECONDS)
                    )
                ),
            )
        except ValueError:
            raise GuardrailBackendError(
                "config", "Bedrock admission settings are invalid"
            ) from None


def validate_bedrock_configuration() -> None:
    """Validate deployment settings without opening a provider connection."""
    _AdmissionLimits.from_environment()


@dataclass(eq=False, slots=True)
class _Waiter:
    loop: asyncio.AbstractEventLoop
    ready: asyncio.Event
    deadline: float


@dataclass(eq=False, frozen=True, slots=True)
class _Lease:
    loop: asyncio.AbstractEventLoop
    deadline: float
    circuit: _Circuit
    generation: int
    probe: bool


class BedrockCallGate:
    """Bound in-flight calls and their waiting queue, retries, and circuit probes."""

    def __init__(
        self,
        *,
        max_concurrent: int = _DEFAULT_MAX_CONCURRENT,
        max_queued: int = _DEFAULT_MAX_QUEUED,
        queue_timeout_seconds: float = _DEFAULT_QUEUE_SECONDS,
        failure_threshold: int = 3,
        cooldown_seconds: float = 15.0,
        configure_from_environment: bool = False,
    ) -> None:
        self._limits = _AdmissionLimits(max_concurrent, max_queued, queue_timeout_seconds)
        self._configure_from_environment = configure_from_environment
        self._failure_threshold = failure_threshold
        self._cooldown = cooldown_seconds
        self._lock = Lock()
        self._active: set[_Lease] = set()
        self._waiters: deque[_Waiter] = deque()
        self._circuits: dict[BedrockTarget, _Circuit] = {}

    def _available_circuit(self, target: BedrockTarget, now: float) -> _Circuit:
        circuit = self._circuits.setdefault(target, _Circuit())
        if circuit.open_until > now or circuit.probing:
            raise GuardrailBackendError("circuit_open", "Bedrock is temporarily unavailable")
        return circuit

    def _reserve(
        self, circuit: _Circuit, loop: asyncio.AbstractEventLoop, deadline: float
    ) -> _Lease:
        probe = bool(circuit.open_until)
        circuit.probing = probe
        lease = _Lease(loop, deadline, circuit, circuit.generation, probe)
        self._active.add(lease)
        return lease

    def _complete(self, lease: _Lease, failure: str | None, now: float) -> None:
        if lease not in self._active:
            return
        self._active.remove(lease)
        circuit = lease.circuit
        if lease.generation != circuit.generation:
            return
        if lease.probe:
            circuit.probing = False
        if failure is None:
            circuit.failures = 0
            circuit.open_until = 0
        elif failure in _RETRYABLE:
            circuit.failures += 1
            if lease.probe or circuit.failures >= self._failure_threshold:
                circuit.generation += 1
                circuit.open_until = now + self._cooldown

    def _reap(self, now: float) -> None:
        # A stopped loop may never run its task's finally block. Reap closed
        # loops immediately and give stopped loops until their original deadlines.
        for lease in tuple(self._active):
            if now >= lease.deadline:
                self._complete(lease, "timeout", now)
            elif lease.loop.is_closed():
                self._complete(lease, "cancelled", now)
        if self._waiters:
            self._waiters = deque(
                item for item in self._waiters if item.deadline > now and not item.loop.is_closed()
            )

    def _wake_waiter(self) -> None:
        while self._waiters and len(self._active) < self._limits.max_concurrent:
            waiter = self._waiters[0]
            try:
                waiter.loop.call_soon_threadsafe(waiter.ready.set)
            except RuntimeError:
                # The loop may close between a stale check and this wakeup.
                self._waiters.popleft()
            else:
                return

    async def _enter(self, target: BedrockTarget, deadline: float) -> _Lease:
        loop = asyncio.get_running_loop()
        with self._lock:
            if self._configure_from_environment:
                self._limits = _AdmissionLimits.from_environment()
                self._configure_from_environment = False
            now = time.monotonic()
            self._reap(now)
            self._wake_waiter()
            if now >= deadline:
                raise GuardrailBackendError("overloaded", "Bedrock admission wait expired")
            circuit = self._available_circuit(target, now)
            active = len(self._active)
            if active < self._limits.max_concurrent and not self._waiters:
                return self._reserve(circuit, loop, deadline)
            # Free slots are available to queued callers while their wakeups run.
            capacity = self._limits.max_concurrent + self._limits.max_queued
            if active + len(self._waiters) >= capacity or self._limits.queue_timeout_seconds == 0:
                raise GuardrailBackendError("overloaded", "Bedrock admission queue is full")
            waiter = _Waiter(
                loop, asyncio.Event(), min(deadline, now + self._limits.queue_timeout_seconds)
            )
            self._waiters.append(waiter)

        try:
            while True:
                with self._lock:
                    now = time.monotonic()
                    self._reap(now)
                    remaining = waiter.deadline - now
                    if remaining <= 0:
                        raise GuardrailBackendError("overloaded", "Bedrock admission wait expired")
                    if (
                        self._waiters[0] is waiter
                        and len(self._active) < self._limits.max_concurrent
                    ):
                        circuit = self._available_circuit(target, now)
                        self._waiters.popleft()
                        return self._reserve(circuit, loop, deadline)
                    waiter.ready.clear()
                    if self._waiters[0] is not waiter:
                        self._wake_waiter()
                try:
                    # Poll only while queued so a closed owner loop is noticed
                    # even if it never sends a release notification.
                    async with asyncio.timeout(min(remaining, _STALE_ADMISSION_CHECK_SECONDS)):
                        await waiter.ready.wait()
                except TimeoutError:
                    continue
        finally:
            with self._lock:
                with suppress(ValueError):
                    self._waiters.remove(waiter)
                self._wake_waiter()

    def _leave(self, lease: _Lease, failure: str | None) -> None:
        with self._lock:
            now = time.monotonic()
            self._complete(lease, failure, now)
            self._reap(now)
            self._wake_waiter()

    async def run(
        self,
        target: BedrockTarget,
        operation: Callable[[], Awaitable[_T]],
        *,
        timeout_seconds: float,
        max_retries: int,
    ) -> _T:
        now = time.monotonic()
        deadline = now + timeout_seconds
        host_deadline = _request_deadline.get()
        if host_deadline is not None:
            deadline = min(deadline, host_deadline)
        admission: _Lease | None = None
        failure: str | None = None
        try:
            async with asyncio.timeout(max(0.0, deadline - now)):
                admission = await self._enter(target, deadline)
                retries = 0 if admission.probe else max_retries
                for attempt in range(retries + 1):
                    try:
                        result = await operation()
                    except Exception as exc:
                        error = classify_bedrock_failure(exc)
                        if attempt >= retries or error.failure_class not in _RETRYABLE:
                            raise error from None
                    else:
                        if time.monotonic() >= deadline:
                            raise TimeoutError
                        return result
                    # Local backoff is bounded independently of upstream retry headers.
                    await asyncio.sleep(min(0.5, 0.1 * 2**attempt) * random.uniform(0.5, 1.0))  # noqa: S311
        except TimeoutError:
            if admission is None:
                raise GuardrailBackendError(
                    "overloaded", "Bedrock admission wait expired"
                ) from None
            failure = "timeout"
            raise GuardrailBackendError(failure, "Bedrock request exceeded its deadline") from None
        except GuardrailBackendError as exc:
            failure = exc.failure_class
            raise
        except asyncio.CancelledError:
            failure = "timeout" if time.monotonic() >= deadline else "cancelled"
            raise
        finally:
            if admission is not None:
                self._leave(admission, failure)
        raise AssertionError("Bedrock call completed without a reply")


def classify_bedrock_failure(exc: Exception) -> GuardrailBackendError:
    """Classify provider errors without carrying response bodies or credentials."""
    if isinstance(exc, GuardrailBackendError):
        return exc
    cause: BaseException | None = exc
    # Anthropic can wrap AWS credential or transport errors in an APIConnectionError.
    for _ in range(4):
        if cause is None:
            break
        name = type(cause).__name__
        status = getattr(cause, "status_code", None)
        response = getattr(cause, "response", None)
        if isinstance(response, httpx.Response):
            status = status if status is not None else response.status_code
        elif isinstance(response, dict):  # Botocore ClientError
            metadata = response.get("ResponseMetadata")
            if status is None and isinstance(metadata, dict):
                status = metadata.get("HTTPStatusCode")
            error = response.get("Error")
            if isinstance(error, dict) and isinstance(error.get("Code"), str):
                name = error["Code"]
        if status in (401, 403) or name in {
            "NoCredentialsError",
            "PartialCredentialsError",
            "CredentialRetrievalError",
            "ProfileNotFound",
            "UnknownCredentialError",
        }:
            return GuardrailBackendError("auth", "Bedrock authentication or authorization failed")
        if status == 429 or name in {"ThrottlingException", "TooManyRequestsException"}:
            return GuardrailBackendError("throttled", "Bedrock throttled the request")
        if (
            status == 408
            or isinstance(cause, TimeoutError | httpx.TimeoutException)
            or name
            in {
                "APITimeoutError",
                "ReadTimeoutError",
                "ConnectTimeoutError",
            }
        ):
            return GuardrailBackendError("timeout", "Bedrock did not reply before the deadline")
        if isinstance(status, int) and 400 <= status < 500:
            return GuardrailBackendError("invalid_request", "Bedrock rejected the request")
        if (isinstance(status, int) and status >= 500) or isinstance(cause, httpx.NetworkError):
            return GuardrailBackendError("outage", "Bedrock could not be reached")
        cause = cause.__cause__
    if type(exc).__name__ in {"APIConnectionError", "EndpointConnectionError"}:
        return GuardrailBackendError("outage", "Bedrock could not be reached")
    if isinstance(exc, ValidationError) or type(exc).__name__ == "APIResponseValidationError":
        return GuardrailBackendError("invalid_response", "Bedrock returned an invalid response")
    if isinstance(exc, ImportError | ValueError):
        return GuardrailBackendError("config", "Bedrock rejected the SDK configuration or request")
    return GuardrailBackendError("outage", "Bedrock could not serve the request")


bedrock_calls = BedrockCallGate(configure_from_environment=True)
