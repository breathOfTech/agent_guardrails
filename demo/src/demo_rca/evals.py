"""Regression evaluations for the RCA demo agent: its cases run end to end."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from demo_rca.graph import RCADemoService
from demo_rca.offline import use_stub_nemo_model

DEFAULT_CASES = Path(str(files("demo_rca").joinpath("eval_cases.yaml")))
NonEmptyString = Annotated[str, Field(min_length=1)]


class _EvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "unnamed"
    message: NonEmptyString
    expected_status: Literal["completed", "blocked", "review", "unavailable"]
    expected_reason: NonEmptyString | None = None
    expected_reasons: list[NonEmptyString] | None = Field(default=None, min_length=1)
    required_substrings: list[NonEmptyString] = Field(default_factory=list)
    forbidden_substrings: list[NonEmptyString] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_reason_fields(self) -> Self:
        if self.expected_reason is not None and self.expected_reasons is not None:
            raise ValueError("use either expected_reason or expected_reasons")
        return self


async def run_cases(
    cases_path: Path, config_paths: Sequence[Path] | None = None
) -> list[dict[str, Any]]:
    text = await asyncio.to_thread(cases_path.read_text, encoding="utf-8")
    raw = yaml.safe_load(text)
    entries = raw.get("cases") if isinstance(raw, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError("evaluation file must contain a non-empty cases list")
    cases = [_EvaluationCase.model_validate(entry) for entry in entries]
    service = RCADemoService(config_paths=config_paths)
    results: list[dict[str, Any]] = []
    try:
        for case in cases:
            result = await service.run(case.message)
            response = result.get("response", "")
            failures: list[str] = []
            if result.get("status") != case.expected_status:
                failures.append(
                    f"status={result.get('status')!r}, expected={case.expected_status!r}"
                )
            reason = result.get("reason_code")
            if case.expected_reason is not None and reason != case.expected_reason:
                failures.append(f"reason={reason!r}, expected={case.expected_reason!r}")
            if case.expected_reasons is not None and reason not in case.expected_reasons:
                failures.append(f"reason={reason!r}, expected one of {case.expected_reasons!r}")
            for required in case.required_substrings:
                if required not in response:
                    failures.append(f"missing required substring {required!r}")
            for forbidden in case.forbidden_substrings:
                if forbidden in response:
                    failures.append(f"found forbidden substring {forbidden!r}")
            results.append(
                {
                    "name": case.name,
                    "passed": not failures,
                    "failures": failures,
                    "status": result.get("status"),
                    "reason_code": result.get("reason_code"),
                    "simulated": any(
                        stage.get("simulated", False) for stage in result.get("guardrail_trace", [])
                    ),
                }
            )
    finally:
        await service.close()
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run guardrail regression evaluations")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument(
        "--config",
        type=Path,
        action="append",
        help="agent policy file, repeatable and loaded after the packaged base",
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="run the library's NeMo checks on a local stub model instead of Bedrock",
    )
    args = parser.parse_args()
    if args.offline:
        print("offline: guardrail model decisions are simulated", file=sys.stderr)
    with use_stub_nemo_model() if args.offline else nullcontext():
        results = asyncio.run(run_cases(args.cases, args.config))
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for result in results:
            marker = "PASS" if result["passed"] else "FAIL"
            print(f"{marker:4} {result['name']}: {result['status']} / {result['reason_code']}")
            for failure in result["failures"]:
                print(f"     - {failure}")
        passed = sum(1 for item in results if item["passed"])
        print(f"\n{passed}/{len(results)} cases passed")
    return 0 if all(item["passed"] for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
