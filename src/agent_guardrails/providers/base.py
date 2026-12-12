"""Provider-neutral semantic decision interfaces."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from agent_guardrails.exceptions import GuardrailConfigurationError
from agent_guardrails.models import GuardrailAction, GuardrailContext


class SemanticVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action: GuardrailAction
    reason_code: str = Field(pattern=r"^[A-Z0-9_]+$", min_length=1, max_length=128)
    confidence: float = Field(ge=0.0, le=1.0)
    safe_message: str = Field(default="", max_length=512)


class SemanticJudge(Protocol):
    async def judge(
        self,
        *,
        policy_id: str,
        policy_instruction: str,
        content: str,
        context: GuardrailContext,
    ) -> SemanticVerdict: ...

    async def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class SemanticCheck:
    """One policy's question for a semantic judge."""

    policy_id: str
    instruction: str


class BatchSemanticJudge(SemanticJudge, Protocol):
    """A judge that answers several checks about the same content in one call."""

    async def judge_batch(
        self,
        *,
        checks: Sequence[SemanticCheck],
        content: str,
        context: GuardrailContext,
    ) -> Mapping[str, SemanticVerdict]: ...


async def judge_all(
    judge: SemanticJudge,
    checks: Sequence[SemanticCheck],
    content: str,
    context: GuardrailContext,
) -> dict[str, SemanticVerdict]:
    """Ask ``judge`` every check, in one call when it supports batching.

    Judges without ``judge_batch`` are asked each check concurrently. Raises
    ``ValueError`` unless there is exactly one verdict per check.
    """
    batch = getattr(judge, "judge_batch", None)
    if batch is not None:
        verdicts = dict(await batch(checks=checks, content=content, context=context))
    else:
        tasks = [
            asyncio.ensure_future(
                judge.judge(
                    policy_id=check.policy_id,
                    policy_instruction=check.instruction,
                    content=content,
                    context=context,
                )
            )
            for check in checks
        ]
        try:
            # Unlike gather, this stops the other calls as soon as one fails.
            await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        finally:
            for task in tasks:
                task.cancel()
        for task in tasks:
            # Unfinished tasks were just cancelled; report the call that failed.
            if task.done() and not task.cancelled() and task.exception() is not None:
                raise task.exception()  # type: ignore[misc]
        verdicts = {
            check.policy_id: task.result() for check, task in zip(checks, tasks, strict=True)
        }
    if set(verdicts) != {check.policy_id for check in checks}:
        raise ValueError("semantic judge did not return exactly one verdict per check")
    return verdicts


@dataclass(slots=True)
class ProviderRegistry:
    semantic_judges: dict[str, SemanticJudge] = field(default_factory=dict)

    def add_semantic_judge(self, name: str, judge: SemanticJudge) -> None:
        if not name or name in self.semantic_judges:
            raise GuardrailConfigurationError(
                f"semantic judge {name!r} is empty or already registered"
            )
        self.semantic_judges[name] = judge

    def semantic_judge(self, name: str) -> SemanticJudge:
        try:
            return self.semantic_judges[name]
        except KeyError as exc:
            raise GuardrailConfigurationError(f"semantic judge {name!r} is not configured") from exc

    async def close(self) -> None:
        seen: set[int] = set()
        for judge in self.semantic_judges.values():
            if id(judge) in seen:
                continue
            seen.add(id(judge))
            await judge.close()
