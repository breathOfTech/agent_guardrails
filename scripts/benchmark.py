"""Measure the local policy pipeline with NeMo's model calls stubbed."""

from __future__ import annotations

import asyncio
import statistics
import time
from collections.abc import Awaitable, Callable

from agent_guardrails import ContentDocument, GuardrailContext, GuardrailDecision, GuardrailEngine
from demo_rca.graph import AGENT_CONFIG_PATH
from demo_rca.offline import use_stub_nemo_model

LOG_LINE = "Build 123 failed: ModuleNotFoundError: No module named 'internal_payments'. "
UNICODE_LINE = "Fehler im Build: Modul nicht gefunden — エラー: モジュールが見つかりません。 "


def _repeat(line: str, chars: int) -> str:
    return (line * (chars // len(line) + 1))[:chars]


async def _measure(name: str, run: Callable[[], Awaitable[GuardrailDecision]], rounds: int) -> None:
    samples: list[float] = []
    for _ in range(rounds):
        started = time.perf_counter()
        decision = await run()
        samples.append((time.perf_counter() - started) * 1000)
        if not decision.allowed:
            raise RuntimeError(f"{name} was blocked with reason {decision.reason_code}")
    samples.sort()
    print(
        f"{name:28} p50={samples[len(samples) // 2]:7.3f} ms  "
        f"p95={samples[int(len(samples) * 0.95)]:7.3f} ms  "
        f"mean={statistics.fmean(samples):7.3f} ms"
    )


async def main() -> None:
    with use_stub_nemo_model():
        engine = GuardrailEngine.for_agent(AGENT_CONFIG_PATH, profile="rca-readonly")
    context = GuardrailContext(agent_id="benchmark", profile="rca-readonly")
    short = "Why did build 123 fail?"
    # Leave room for NeMo's instructions and agent scope in the rendered prompt.
    ascii_14k = _repeat(LOG_LINE, 14_000)
    unicode_14k = _repeat(UNICODE_LINE, 14_000)
    documents = [
        ContentDocument(
            document_id=f"doc-{index}",
            text=_repeat(LOG_LINE, 2_000),
            source="jenkins://build/123",
        )
        for index in range(50)
    ]
    try:
        await _measure("input: short", lambda: engine.check_input(short, context), 500)
        await _measure("input: 14k ASCII", lambda: engine.check_input(ascii_14k, context), 200)
        await _measure(
            "input: 14k non-ASCII", lambda: engine.check_input(unicode_14k, context), 200
        )
        await _measure(
            "retrieval: 50 docs x 2k",
            lambda: engine.check_retrieval(documents, context),
            100,
        )
        await _measure(
            "output: 14k ASCII",
            lambda: engine.check_output(
                text=ascii_14k + " Evidence: [build-log-123].",
                cited_evidence_ids=["build-log-123"],
                available_evidence_ids=["build-log-123"],
                context=context,
            ),
            200,
        )
    finally:
        await engine.close()


if __name__ == "__main__":
    asyncio.run(main())
