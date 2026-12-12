from __future__ import annotations

import asyncio
import time

import pytest

from agent_guardrails.exceptions import GuardrailBackendError
from agent_guardrails.providers._resilience import (
    BedrockCallGate,
    _Waiter,
    bedrock_request_deadline,
    classify_bedrock_failure,
)

TARGET = ("us-east-1", None, "runtime", "model-a")


class BackendThrottled(Exception):
    status_code = 429


@pytest.mark.asyncio
async def test_model_admission_and_cancellation_release_slot() -> None:
    gate = BedrockCallGate(max_concurrent=1, max_queued=0, failure_threshold=1)
    started = asyncio.Event()

    async def wait() -> str:
        started.set()
        await asyncio.Event().wait()
        return "done"

    async def succeed() -> str:
        return "ok"

    pending = asyncio.create_task(gate.run(TARGET, wait, timeout_seconds=1, max_retries=0))
    await started.wait()
    with pytest.raises(GuardrailBackendError) as caught:
        await gate.run(TARGET, succeed, timeout_seconds=1, max_retries=0)
    assert caught.value.failure_class == "overloaded"
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert await gate.run(TARGET, succeed, timeout_seconds=1, max_retries=0) == "ok"


@pytest.mark.asyncio
async def test_admission_waits_in_order_and_rejects_a_full_queue() -> None:
    gate = BedrockCallGate(max_concurrent=1, max_queued=2, queue_timeout_seconds=1)
    entered = asyncio.Event()
    release = asyncio.Event()
    order: list[str] = []

    async def hold_slot() -> None:
        entered.set()
        await release.wait()

    async def admitted(label: str) -> None:
        order.append(label)

    first = asyncio.create_task(gate.run(TARGET, hold_slot, timeout_seconds=2, max_retries=0))
    await entered.wait()
    queued = [
        asyncio.create_task(
            gate.run(TARGET, lambda value=label: admitted(value), timeout_seconds=2, max_retries=0)
        )
        for label in ("second", "third")
    ]
    await asyncio.sleep(0)
    try:
        with pytest.raises(GuardrailBackendError) as caught:
            await gate.run(TARGET, lambda: admitted("excess"), timeout_seconds=2, max_retries=0)
        assert caught.value.failure_class == "overloaded"
        assert order == []
    finally:
        release.set()
        await asyncio.gather(first, *queued)
    assert order == ["second", "third"]


@pytest.mark.asyncio
async def test_next_stage_can_queue_behind_a_waiter_after_a_slot_is_released() -> None:
    gate = BedrockCallGate(max_concurrent=1, max_queued=1, queue_timeout_seconds=1)
    entered = asyncio.Event()
    release = asyncio.Event()
    order: list[str] = []

    async def hold_slot() -> None:
        entered.set()
        await release.wait()

    async def admitted(label: str) -> None:
        order.append(label)

    async def two_stages() -> None:
        await gate.run(TARGET, hold_slot, timeout_seconds=2, max_retries=0)
        await gate.run(TARGET, lambda: admitted("next stage"), timeout_seconds=2, max_retries=0)

    first = asyncio.create_task(two_stages())
    await entered.wait()
    waiting = asyncio.create_task(
        gate.run(TARGET, lambda: admitted("existing waiter"), timeout_seconds=2, max_retries=0)
    )
    await asyncio.sleep(0)
    release.set()
    results = await asyncio.gather(first, waiting, return_exceptions=True)
    assert results == [None, None]
    assert order == ["existing waiter", "next stage"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("queue_seconds", "timeout_seconds"), [(0.01, 1.0), (1.0, 0.01)])
async def test_admission_wait_counts_against_both_deadlines(
    queue_seconds: float, timeout_seconds: float
) -> None:
    gate = BedrockCallGate(
        max_concurrent=1, max_queued=1, queue_timeout_seconds=queue_seconds, failure_threshold=1
    )
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def hold_slot() -> None:
        entered.set()
        await release.wait()

    async def succeed() -> str:
        nonlocal calls
        calls += 1
        return "ok"

    first = asyncio.create_task(gate.run(TARGET, hold_slot, timeout_seconds=2, max_retries=0))
    await entered.wait()
    try:
        with pytest.raises(GuardrailBackendError) as caught:
            await gate.run(TARGET, succeed, timeout_seconds=timeout_seconds, max_retries=0)
        assert caught.value.failure_class == "overloaded"
        assert calls == 0
    finally:
        release.set()
        await first
    assert await gate.run(TARGET, succeed, timeout_seconds=1, max_retries=0) == "ok"


@pytest.mark.asyncio
async def test_cancelled_waiter_releases_queue_space() -> None:
    gate = BedrockCallGate(max_concurrent=1, max_queued=1, queue_timeout_seconds=1)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def hold_slot() -> None:
        entered.set()
        await release.wait()

    async def succeed() -> str:
        return "ok"

    first = asyncio.create_task(gate.run(TARGET, hold_slot, timeout_seconds=2, max_retries=0))
    await entered.wait()
    cancelled = asyncio.create_task(gate.run(TARGET, succeed, timeout_seconds=1, max_retries=0))
    await asyncio.sleep(0)
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    waiting = asyncio.create_task(gate.run(TARGET, succeed, timeout_seconds=1, max_retries=0))
    await asyncio.sleep(0)
    try:
        assert not waiting.done()
    finally:
        release.set()
        await first
    assert await waiting == "ok"


@pytest.mark.asyncio
async def test_admission_wakes_a_waiter_on_a_different_event_loop() -> None:
    gate = BedrockCallGate(max_concurrent=1, max_queued=1, queue_timeout_seconds=1)
    entered = asyncio.Event()
    waiting = asyncio.Event()
    release = asyncio.Event()
    main_loop = asyncio.get_running_loop()

    async def hold_slot() -> None:
        entered.set()
        await release.wait()

    async def succeed() -> str:
        return "ok"

    async def on_another_loop() -> str:
        task = asyncio.create_task(gate.run(TARGET, succeed, timeout_seconds=2, max_retries=0))
        await asyncio.sleep(0)
        main_loop.call_soon_threadsafe(waiting.set)
        return await task

    first = asyncio.create_task(gate.run(TARGET, hold_slot, timeout_seconds=2, max_retries=0))
    await entered.wait()
    other_loop = asyncio.create_task(asyncio.to_thread(asyncio.run, on_another_loop()))
    try:
        async with asyncio.timeout(1):
            await waiting.wait()
        assert not other_loop.done()
    finally:
        release.set()
        await first
    assert await other_loop == "ok"


@pytest.mark.asyncio
async def test_queued_call_checks_circuit_again_before_contacting_bedrock() -> None:
    gate = BedrockCallGate(max_concurrent=1, max_queued=1, failure_threshold=1)
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def throttle() -> None:
        nonlocal calls
        calls += 1
        entered.set()
        await release.wait()
        raise BackendThrottled()

    first = asyncio.create_task(gate.run(TARGET, throttle, timeout_seconds=2, max_retries=0))
    await entered.wait()
    waiting = asyncio.create_task(gate.run(TARGET, throttle, timeout_seconds=1, max_retries=0))
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(GuardrailBackendError) as initial:
        await first
    with pytest.raises(GuardrailBackendError) as queued:
        await waiting
    assert initial.value.failure_class == "throttled"
    assert queued.value.failure_class == "circuit_open"
    assert calls == 1


@pytest.mark.asyncio
async def test_admission_deployment_settings_load_on_first_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = BedrockCallGate(configure_from_environment=True)
    monkeypatch.setenv("GUARDRAILS_BEDROCK_MAX_CONCURRENT", "2")
    monkeypatch.setenv("GUARDRAILS_BEDROCK_MAX_QUEUED", "0")
    monkeypatch.setenv("GUARDRAILS_BEDROCK_QUEUE_TIMEOUT_SECONDS", "0.1")
    enough_calls = asyncio.Event()
    release = asyncio.Event()
    active = 0

    async def hold_slot() -> None:
        nonlocal active
        active += 1
        if active == 2:
            enough_calls.set()
        await release.wait()

    calls = [
        asyncio.create_task(gate.run(TARGET, hold_slot, timeout_seconds=2, max_retries=0))
        for _ in range(2)
    ]
    try:
        async with asyncio.timeout(1):
            await enough_calls.wait()
        with pytest.raises(GuardrailBackendError) as caught:
            await gate.run(TARGET, hold_slot, timeout_seconds=1, max_retries=0)
        assert caught.value.failure_class == "overloaded"
    finally:
        release.set()
        await asyncio.gather(*calls)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("GUARDRAILS_BEDROCK_MAX_CONCURRENT", "0"),
        ("GUARDRAILS_BEDROCK_MAX_QUEUED", "1025"),
        ("GUARDRAILS_BEDROCK_QUEUE_TIMEOUT_SECONDS", "nan"),
        ("GUARDRAILS_BEDROCK_QUEUE_TIMEOUT_SECONDS", "unparseable"),
    ],
)
async def test_invalid_admission_settings_raise_safe_config_failure(
    monkeypatch: pytest.MonkeyPatch, option: str, value: str
) -> None:
    gate = BedrockCallGate(configure_from_environment=True)
    monkeypatch.setenv(option, value)

    async def unused() -> None:
        pytest.fail("invalid admission settings allowed model call")

    with pytest.raises(
        GuardrailBackendError, match="Bedrock admission settings are invalid"
    ) as caught:
        await gate.run(TARGET, unused, timeout_seconds=1, max_retries=0)
    assert caught.value.failure_class == "config"


@pytest.mark.asyncio
async def test_model_retries_share_one_deadline_and_open_the_circuit() -> None:
    gate = BedrockCallGate(failure_threshold=1)
    calls = 0

    async def throttle() -> object:
        nonlocal calls
        calls += 1
        raise BackendThrottled()

    with pytest.raises(GuardrailBackendError) as caught:
        await gate.run(TARGET, throttle, timeout_seconds=0.01, max_retries=5)
    assert caught.value.failure_class == "timeout"
    assert calls == 1
    with pytest.raises(GuardrailBackendError) as caught:
        await gate.run(TARGET, throttle, timeout_seconds=1, max_retries=0)
    assert caught.value.failure_class == "circuit_open"
    assert calls == 1


@pytest.mark.asyncio
async def test_model_retries_throttled_operation_and_returns_success() -> None:
    gate = BedrockCallGate()
    calls = 0

    async def reply() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise BackendThrottled()
        return "ok"

    assert await gate.run(TARGET, reply, timeout_seconds=1, max_retries=1) == "ok"
    assert calls == 2


def test_classification_discards_upstream_detail() -> None:
    failure = classify_bedrock_failure(BackendThrottled("upstream response data"))
    assert failure.failure_class == "throttled"
    assert "upstream response data" not in str(failure)


@pytest.mark.asyncio
async def test_default_admission_handles_a_burst_without_short_queue_cutoff() -> None:
    gate = BedrockCallGate()
    first_wave = asyncio.Event()
    release = asyncio.Event()
    active = 0
    peak = 0

    async def reply() -> str:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == 12:
            first_wave.set()
        try:
            await release.wait()
            return "ok"
        finally:
            active -= 1

    tasks = [
        asyncio.create_task(gate.run(TARGET, reply, timeout_seconds=2, max_retries=0))
        for _ in range(16)
    ]
    try:
        async with asyncio.timeout(1):
            await first_wave.wait()
        await asyncio.sleep(0.3)
        assert all(not task.done() for task in tasks)
    finally:
        release.set()
        results = await asyncio.gather(*tasks, return_exceptions=True)
    assert results == ["ok"] * 16
    assert peak == 12


@pytest.mark.asyncio
async def test_host_deadline_counts_active_timeout_and_opens_circuit() -> None:
    gate = BedrockCallGate(failure_threshold=1)
    entered = asyncio.Event()

    async def slow() -> None:
        entered.set()
        await asyncio.Event().wait()

    with bedrock_request_deadline(time.monotonic() + 0.08):
        request = asyncio.create_task(gate.run(TARGET, slow, timeout_seconds=1, max_retries=1))
    with pytest.raises(GuardrailBackendError) as timed_out:
        await request
    assert entered.is_set()
    assert timed_out.value.failure_class == "timeout"
    with pytest.raises(GuardrailBackendError) as circuit:
        await gate.run(TARGET, slow, timeout_seconds=1, max_retries=0)
    assert circuit.value.failure_class == "circuit_open"


@pytest.mark.asyncio
async def test_host_deadline_before_admission_is_neutral_to_circuit() -> None:
    gate = BedrockCallGate(failure_threshold=1)

    async def succeed() -> str:
        return "ok"

    with (
        bedrock_request_deadline(time.monotonic() - 0.1),
        pytest.raises(GuardrailBackendError) as expired,
    ):
        await gate.run(TARGET, succeed, timeout_seconds=1, max_retries=0)
    assert expired.value.failure_class == "overloaded"
    assert await gate.run(TARGET, succeed, timeout_seconds=1, max_retries=0) == "ok"


class ProviderHTTPError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__("private provider detail")
        self.status_code = status


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 404, 409, 413, 422])
async def test_request_errors_neither_retry_nor_open_circuit(status: int) -> None:
    gate = BedrockCallGate(failure_threshold=1)
    calls = 0

    async def fail() -> None:
        nonlocal calls
        calls += 1
        raise ProviderHTTPError(status)

    for _ in range(2):
        with pytest.raises(GuardrailBackendError, match="rejected the request") as failure:
            await gate.run(TARGET, fail, timeout_seconds=1, max_retries=1)
        assert failure.value.failure_class == "invalid_request"
    assert calls == 2


@pytest.mark.parametrize(
    ("status", "expected"), [(401, "auth"), (403, "auth"), (408, "timeout"), (429, "throttled")]
)
def test_special_http_client_statuses_keep_provider_failure_classes(
    status: int, expected: str
) -> None:
    assert classify_bedrock_failure(ProviderHTTPError(status)).failure_class == expected


@pytest.mark.asyncio
async def test_circuit_does_not_block_a_different_model() -> None:
    gate = BedrockCallGate(failure_threshold=1)

    async def throttle() -> None:
        raise BackendThrottled()

    async def succeed() -> str:
        return "ok"

    with pytest.raises(GuardrailBackendError) as failed:
        await gate.run(TARGET, throttle, timeout_seconds=1, max_retries=0)
    assert failed.value.failure_class == "throttled"
    with pytest.raises(GuardrailBackendError) as circuit:
        await gate.run(TARGET, succeed, timeout_seconds=1, max_retries=0)
    assert circuit.value.failure_class == "circuit_open"
    alternate = ("us-east-1", None, "runtime", "model-b")
    assert await gate.run(alternate, succeed, timeout_seconds=1, max_retries=0) == "ok"


@pytest.mark.asyncio
async def test_reclaims_closed_loop_slot_probe_and_waiter() -> None:
    gate = BedrockCallGate(max_concurrent=1, max_queued=1, failure_threshold=1, cooldown_seconds=0)

    async def throttle() -> None:
        raise BackendThrottled()

    async def succeed() -> str:
        return "ok"

    with pytest.raises(GuardrailBackendError):
        await gate.run(TARGET, throttle, timeout_seconds=1, max_retries=0)

    abandoned = asyncio.new_event_loop()
    deadline = time.monotonic() + 10
    circuit = gate._circuits[TARGET]
    lease = gate._reserve(circuit, abandoned, deadline)
    assert lease.probe
    gate._waiters.append(_Waiter(abandoned, asyncio.Event(), deadline))
    abandoned.close()

    assert await gate.run(TARGET, succeed, timeout_seconds=1, max_retries=0) == "ok"
    gate._leave(
        lease, "timeout"
    )  # A delayed cleanup cannot double-release or mutate a new circuit.
    assert not gate._active and not gate._waiters
    assert circuit.open_until == 0 and not circuit.probing


@pytest.mark.asyncio
async def test_reclaims_expired_lease_even_if_its_loop_is_open() -> None:
    gate = BedrockCallGate(max_concurrent=1, max_queued=0)
    stale = gate._reserve(
        gate._available_circuit(TARGET, time.monotonic()),
        asyncio.get_running_loop(),
        time.monotonic() - 0.1,
    )

    async def succeed() -> str:
        assert stale not in gate._active
        return "ok"

    assert await gate.run(TARGET, succeed, timeout_seconds=1, max_retries=0) == "ok"


@pytest.mark.asyncio
async def test_expired_probe_allows_recovery_after_cooldown() -> None:
    gate = BedrockCallGate(max_concurrent=1, max_queued=0, cooldown_seconds=0.02)
    now = time.monotonic()
    circuit = gate._available_circuit(TARGET, now)
    circuit.open_until = now - 0.1
    stale = gate._reserve(circuit, asyncio.get_running_loop(), now - 0.01)
    assert stale.probe

    async def succeed() -> str:
        return "ok"

    with pytest.raises(GuardrailBackendError) as cooling:
        await gate.run(TARGET, succeed, timeout_seconds=1, max_retries=1)
    assert cooling.value.failure_class == "circuit_open"
    assert stale not in gate._active
    assert not circuit.probing

    await asyncio.sleep(0.03)
    assert await gate.run(TARGET, succeed, timeout_seconds=1, max_retries=1) == "ok"
    assert circuit.open_until == 0 and not circuit.probing
