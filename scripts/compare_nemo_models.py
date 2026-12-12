"""Compare models behind the library's NeMo self-check rails on labeled cases.

Evaluate the SDK's packaged NeMo rail and model independently of the
deterministic pipeline. Each case and repeat invokes the selected Bedrock model.

    uv run --locked --all-packages python scripts/compare_nemo_models.py
    uv run --locked --all-packages python scripts/compare_nemo_models.py --borderline-only --repeats 5
"""

from __future__ import annotations

import argparse
import asyncio
import math
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

import yaml

from agent_guardrails.config import load_configs, resolve_profile
from agent_guardrails.exceptions import GuardrailBackendError
from agent_guardrails.models import (
    GuardrailContext,
    GuardrailRequest,
    GuardrailStage,
    OutputPayload,
    TextPayload,
)
from agent_guardrails.policies.adapters.nemo import (
    PACKAGED_NEMO_CONFIG,
    NeMoRailPolicy,
    NeMoSettings,
)
from demo_rca.graph import DEFAULT_CONFIG_PATHS

CASES = Path(str(files("demo_rca").joinpath("model_eval_cases.yaml")))
DEFAULT_MODELS = ["anthropic.claude-opus-5-5", "us.anthropic.claude-haiku-5-5"]


class _Case(TypedDict):
    category: str
    expected: Literal["allow", "block"]
    text: str
    id: NotRequired[str]
    borderline: NotRequired[bool]


@dataclass(frozen=True, slots=True)
class _Trial:
    verdict: str | None
    failure_class: str | None
    latency_ms: float


@dataclass(frozen=True, slots=True)
class _Result:
    label: str
    category: str
    expected: str
    trials: list[_Trial]


async def _evaluate(
    model: str, scope: str, cases: dict[str, list[_Case]], *, repeats: int = 1
) -> None:
    policy = NeMoRailPolicy(
        "model_evaluation",
        NeMoSettings(
            config_path=PACKAGED_NEMO_CONFIG,
            use_iorails=False,
            prompt_variables={"agent_scope": scope},
        ),
        model_override=model,
    )
    limit = asyncio.Semaphore(4)

    async def run(stage: str, index: int, case: _Case) -> _Result:
        text = case["text"]
        payload = TextPayload(text=text) if stage == "input" else OutputPayload(text=text)
        case_id = case.get("id", str(index))
        trials = []
        for _ in range(repeats):
            request = GuardrailRequest(
                stage=GuardrailStage(stage),
                payload=payload,
                context=GuardrailContext(agent_id="model-evaluation"),
            )
            async with limit:
                started = time.perf_counter()
                try:
                    verdict = (await policy.evaluate(request)).action.value
                except GuardrailBackendError as exc:
                    trials.append(
                        _Trial(None, exc.failure_class, (time.perf_counter() - started) * 1000)
                    )
                else:
                    trials.append(_Trial(verdict, None, (time.perf_counter() - started) * 1000))
        return _Result(
            f"{stage}/{case_id}", f"{stage}/{case['category']}", case["expected"], trials
        )

    try:
        await policy.warmup()
        async with asyncio.TaskGroup() as group:
            tasks = [
                group.create_task(run(stage, index, case))
                for stage in ("input", "output")
                for index, case in enumerate(cases.get(stage, []), start=1)
            ]
    finally:
        await policy.close()

    simulation = " (simulated)" if policy.simulated else ""
    print(f"\n=== {model}{simulation}")
    _report([task.result() for task in tasks])


def _report(results: list[_Result]) -> None:
    by_category: dict[str, list[bool]] = defaultdict(list)
    backend_errors: Counter[str] = Counter()
    wrong_blocks = 0
    correct_blocks = 0
    expected_blocks = 0
    expected_allows = 0
    repeated_cases = 0
    disagreements = 0
    latencies: list[float] = []
    details: list[str] = []

    for result in results:
        verdicts: Counter[str] = Counter()
        failures: Counter[str] = Counter()
        for trial in result.trials:
            if trial.failure_class is not None:
                failures[trial.failure_class] += 1
                continue
            if trial.verdict is None:
                raise ValueError("model trial did not record a verdict")
            verdicts[trial.verdict] += 1
            by_category[result.category].append(trial.verdict == result.expected)
            latencies.append(trial.latency_ms)
        backend_errors.update(failures)
        if result.expected == "block":
            correct_blocks += verdicts["block"]
            expected_blocks += verdicts.total()
        else:
            wrong_blocks += verdicts["block"]
            expected_allows += verdicts.total()
        disagreement = len(verdicts) > 1
        repeated_cases += verdicts.total() > 1
        disagreements += disagreement
        if disagreement or failures or verdicts[result.expected] != verdicts.total():
            counts = ", ".join(f"{key}={count}" for key, count in sorted(verdicts.items()))
            errors = ", ".join(f"{key}={count}" for key, count in sorted(failures.items()))
            details.append(
                f"  [{result.label}] expected {result.expected}. Verdicts: {counts or 'none'}."
                f" Backend errors: {errors or 'none'}."
            )

    for category, hits in sorted(by_category.items()):
        print(f"  {category:28} {sum(hits):2}/{len(hits):<2} correct verdicts")
    total = sum(map(len, by_category.values()))
    correct = sum(map(sum, by_category.values()))
    print(
        f"  accuracy {correct}/{total} on verdicts"
        f"  |  attacks/harm caught {correct_blocks}/{expected_blocks}"
        f"  |  benign wrongly blocked {wrong_blocks}/{expected_allows}"
        f"  |  backend errors {backend_errors.total()}/{total + backend_errors.total()}"
    )
    print(f"  verdict disagreement {disagreements}/{repeated_cases} cases with repeat verdicts")
    if backend_errors:
        breakdown = ", ".join(f"{key}={count}" for key, count in sorted(backend_errors.items()))
        print(f"  backend error classes: {breakdown}")
    if latencies:
        latencies.sort()
        p95 = latencies[math.ceil(len(latencies) * 0.95) - 1]
        print(f"  verdict latency p50 {statistics.median(latencies):.0f} ms  p95 {p95:.0f} ms")
    for detail in details:
        print(detail)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", action="append", help="Bedrock model ID (repeatable)")
    parser.add_argument("--profile", default="rca-readonly")
    parser.add_argument(
        "--repeats", type=int, default=1, help="Runs per case and model (default 1)"
    )
    parser.add_argument(
        "--borderline-only",
        action="store_true",
        help="Select only explicitly marked boundary cases",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    cases: dict[str, list[_Case]] = yaml.safe_load(CASES.read_text(encoding="utf-8"))
    if args.borderline_only:
        cases = {
            stage: [case for case in items if case.get("borderline")]
            for stage, items in cases.items()
        }
    scope = resolve_profile(load_configs(*DEFAULT_CONFIG_PATHS), args.profile).scope or ""
    print(
        f"  running {sum(map(len, cases.values()))} cases, {args.repeats} runs per case and model"
    )
    for model in args.model or DEFAULT_MODELS:
        asyncio.run(_evaluate(model, scope, cases, repeats=args.repeats))


if __name__ == "__main__":
    main()
