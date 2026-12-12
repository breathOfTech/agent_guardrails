"""Fail-closed, ordered policy execution."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Literal

from agent_guardrails.config import ResolvedPolicyBinding
from agent_guardrails.exceptions import GuardrailBackendError
from agent_guardrails.models import (
    EnforcementMode,
    FailureMode,
    GuardrailAction,
    GuardrailDecision,
    GuardrailRequest,
    PolicyOutcome,
    PolicyTrace,
    ToolCallPayload,
)
from agent_guardrails.payloads import normalization_cache
from agent_guardrails.policy import GuardrailPolicy, SemanticCheckPolicy
from agent_guardrails.providers.base import SemanticCheck, SemanticVerdict, judge_all

logger = logging.getLogger(__name__)

_MAX_ERROR_CHARS = 128  # PolicyTrace.error max_length


@dataclass(eq=False, slots=True)
class _JudgeBatch:
    task: asyncio.Future[dict[str, SemanticVerdict]]
    content: str
    size: int


def _check_if_shareable(
    policy: SemanticCheckPolicy, request: GuardrailRequest, content: str
) -> SemanticCheck | None:
    """The policy's check, or None if it cannot join: a policy whose check fails
    to build is left to fail on its own turn, under its own failure mode."""
    try:
        if policy.semantic_content(request) != content:
            return None
        check = policy.semantic_check()
    except Exception:
        return None
    return check if check.policy_id == policy.policy_id else None


def _fit_judge_limits(judge: object, checks: list[SemanticCheck]) -> list[SemanticCheck]:
    """Keep the leading checks that fit the judge's batch limits, if it has any.

    The first check is always kept; the rest start their own batch when reached.
    """
    max_checks = getattr(judge, "max_batch_checks", None)
    max_chars = getattr(judge, "max_batch_instruction_chars", None)
    kept = checks[:1]
    total = len(checks[0].instruction)
    for check in checks[1:]:
        if max_checks is not None and len(kept) >= max_checks:
            break
        if max_chars is not None and total + len(check.instruction) > max_chars:
            break
        kept.append(check)
        total += len(check.instruction)
    return kept


@dataclass(frozen=True, slots=True)
class CompiledPolicy:
    binding: ResolvedPolicyBinding
    policy: GuardrailPolicy
    category: str = "custom"


class GuardrailPipeline:
    """Evaluate policies in deterministic order, propagating safe redactions."""

    def __init__(
        self,
        policies: list[CompiledPolicy],
        *,
        allow_empty: bool = False,
        baseline_enforced: bool = False,
        review_action: Literal["review", "block"] = "review",
        policy_version: str | None = None,
        base_policy_version: str | None = None,
        library_version: str | None = None,
        config_digest: str | None = None,
        simulated: bool = False,
    ) -> None:
        self._policies = sorted(
            policies,
            key=lambda item: (item.binding.priority, item.binding.id),
        )
        self._allow_empty = allow_empty
        self._baseline_enforced = baseline_enforced
        self._review_action = review_action
        self._policy_version = policy_version
        self._base_policy_version = base_policy_version
        self._library_version = library_version
        self._config_digest = config_digest
        self._simulated = simulated

    async def evaluate(self, request: GuardrailRequest) -> GuardrailDecision:
        with normalization_cache():
            decision = await self._evaluate_once(request)
            if decision.action == GuardrailAction.REDACT and isinstance(
                decision.payload, ToolCallPayload
            ):
                return await self._recheck_tool_call(request, decision, decision.payload)
            return decision

    async def _evaluate_once(self, request: GuardrailRequest) -> GuardrailDecision:
        batches: dict[str, _JudgeBatch] = {}
        try:
            return await self._evaluate(request, batches)
        finally:
            for batch in set(batches.values()):
                batch.task.cancel()

    async def _recheck_tool_call(
        self,
        request: GuardrailRequest,
        decision: GuardrailDecision,
        payload: ToolCallPayload,
    ) -> GuardrailDecision:
        # Validate the final arguments against every policy, including checks
        # that ran before the rewrite. A second rewrite must leave them stable.
        try:
            fingerprint = payload.call.fingerprint()
        except (TypeError, ValueError):
            return self._decision(
                request,
                GuardrailAction.BLOCK,
                "INVALID_REDACTION_RESULT",
                "A safety policy returned invalid tool arguments.",
                decision.traces,
            )

        checked = await self._evaluate_once(request.model_copy(update={"payload": payload}))
        traces = [*decision.traces, *checked.traces]
        if not checked.allowed:
            return checked.model_copy(update={"traces": traces})
        try:
            stable = (
                isinstance(checked.payload, ToolCallPayload)
                and checked.payload.call.call_id == payload.call.call_id
                and checked.payload.call.fingerprint() == fingerprint
            )
        except (TypeError, ValueError):
            stable = False
        if not stable:
            return self._decision(
                request,
                GuardrailAction.BLOCK,
                "TOOL_CALL_REDACTION_UNSTABLE",
                "The tool arguments changed during safety revalidation.",
                traces,
            )
        return decision.model_copy(update={"payload": checked.payload, "traces": traces})

    async def _evaluate(
        self, request: GuardrailRequest, batches: dict[str, _JudgeBatch]
    ) -> GuardrailDecision:
        current = request
        traces: list[PolicyTrace] = []
        saw_redaction = False
        saw_review = False
        review_reason = "REVIEW_REQUIRED"
        review_message = "The request requires review before it can proceed."

        if not self._policies:
            if self._allow_empty:
                return self._decision(
                    current,
                    GuardrailAction.ALLOW,
                    "NO_POLICIES_CONFIGURED_ALLOW",
                    "",
                    traces,
                )
            return self._decision(
                current,
                GuardrailAction.BLOCK,
                "NO_POLICIES_CONFIGURED",
                "No guardrail policies are configured for this operation.",
                traces,
            )

        for index, compiled in enumerate(self._policies):
            binding = compiled.binding
            enforced = binding.mode == EnforcementMode.ENFORCE
            started = time.perf_counter()
            error: str | None = None
            failure_class: str | None = None
            batch_size: int | None = None
            deadline = asyncio.timeout(binding.timeout_ms / 1000.0)
            try:
                async with deadline:
                    policy_request = current if enforced else current.model_copy(deep=True)
                    if isinstance(compiled.policy, SemanticCheckPolicy):
                        outcome, batch_size = await self._semantic_outcome(
                            index, compiled, compiled.policy, policy_request, batches
                        )
                    else:
                        outcome = await compiled.policy.evaluate(policy_request)
                if outcome.policy_id != binding.id:
                    raise ValueError("policy returned a mismatched policy_id")
            except Exception as exc:
                outcome = self._failure_outcome(binding)
                if isinstance(exc, TimeoutError) and deadline.expired():
                    failure_class = "timeout"
                    error = "timeout"
                    logger.warning(
                        "guardrail policy %s (%s) timed out after %d ms; applying failure_mode=%s",
                        binding.id,
                        binding.implementation,
                        binding.timeout_ms,
                        binding.failure_mode.value,
                    )
                else:
                    error = type(exc).__name__[:_MAX_ERROR_CHARS]
                    if isinstance(exc, GuardrailBackendError):
                        if exc.usage is not None:
                            outcome.metadata.update(exc.usage)
                        kind = exc.failure_class
                        if kind.isascii() and kind.islower() and kind.replace("_", "").isalpha():
                            failure_class = kind[:64]
                    failure_class = failure_class or "execution"
                    logger.warning(
                        "guardrail policy %s (%s) failed with %s; applying failure_mode=%s",
                        binding.id,
                        binding.implementation,
                        error,
                        binding.failure_mode.value,
                    )
            latency_ms = (time.perf_counter() - started) * 1000.0
            trace = PolicyTrace(
                policy_id=binding.id,
                implementation=binding.implementation,
                category=compiled.category,
                action=outcome.action,
                reason_code=outcome.reason_code,
                latency_ms=latency_ms,
                enforced=enforced,
                failure_mode=binding.failure_mode,
                score=outcome.score,
                error=error,
                failure_class=failure_class,
                simulated=self._simulated or compiled.policy.simulated,
                model_calls=_metric(outcome, "model_calls"),
                input_tokens=_metric(outcome, "input_tokens"),
                output_tokens=_metric(outcome, "output_tokens"),
                batch_size=batch_size,
            )
            traces.append(trace)

            if not enforced:
                continue
            if outcome.action == GuardrailAction.BLOCK:
                return self._decision(
                    current,
                    GuardrailAction.BLOCK,
                    outcome.reason_code,
                    outcome.safe_message or "The operation was blocked by a safety policy.",
                    traces,
                )
            if outcome.action == GuardrailAction.REVIEW:
                saw_review = True
                review_reason = outcome.reason_code
                review_message = outcome.safe_message or review_message
                continue
            if outcome.action == GuardrailAction.REDACT:
                replacement = outcome.replacement
                if replacement is None or replacement.kind != current.payload.kind:
                    return self._decision(
                        current,
                        GuardrailAction.BLOCK,
                        "INVALID_REDACTION_RESULT",
                        "A safety policy returned an invalid redaction.",
                        traces,
                    )
                if isinstance(current.payload, ToolCallPayload) and (
                    not isinstance(replacement, ToolCallPayload)
                    or replacement.call.name != current.payload.call.name
                    or replacement.call.call_id != current.payload.call.call_id
                ):
                    return self._decision(
                        current,
                        GuardrailAction.BLOCK,
                        "TOOL_CALL_IDENTITY_CHANGED",
                        "A safety policy changed the identity of the proposed tool call.",
                        traces,
                    )
                current = current.model_copy(update={"payload": replacement})
                saw_redaction = True

        if saw_review:
            if self._review_action == "block":
                # No review process: refuse, keeping the reason that asked for review.
                return self._decision(
                    current,
                    GuardrailAction.BLOCK,
                    review_reason,
                    "The request was blocked because a safety check could not approve it.",
                    traces,
                )
            return self._decision(
                current,
                GuardrailAction.REVIEW,
                review_reason,
                review_message,
                traces,
            )
        if saw_redaction:
            return self._decision(
                current,
                GuardrailAction.REDACT,
                "CONTENT_REDACTED",
                "Sensitive content was safely redacted.",
                traces,
            )
        return self._decision(current, GuardrailAction.ALLOW, "POLICIES_PASSED", "", traces)

    async def _semantic_outcome(
        self,
        index: int,
        compiled: CompiledPolicy,
        policy: SemanticCheckPolicy,
        request: GuardrailRequest,
        batches: dict[str, _JudgeBatch],
    ) -> tuple[PolicyOutcome, int]:
        """Answer a semantic policy from its shared judge call.

        If the shared call fails because of the request itself (``ValueError``:
        a malformed verdict, or a batch over the judge's limits), the policy asks
        the judge on its own, so it is decided by its own call and failure mode.
        Provider errors (network, throttling) are not retried per policy, which
        would only multiply load during an outage.
        """
        batch = self._judge_batch(index, compiled, policy, request, batches)
        try:
            verdicts = await asyncio.shield(batch.task)
        except ValueError:
            if batch.size == 1:
                raise
            logger.warning(
                "shared judge call for %d policies failed; %s asks on its own",
                batch.size,
                policy.policy_id,
            )
            return await policy.evaluate(request), 1
        return policy.outcome_from_verdict(verdicts[policy.policy_id]), batch.size

    def _judge_batch(
        self,
        index: int,
        compiled: CompiledPolicy,
        policy: SemanticCheckPolicy,
        request: GuardrailRequest,
        batches: dict[str, _JudgeBatch],
    ) -> _JudgeBatch:
        """Return the shared judge call that answers this policy.

        The first semantic policy to need a verdict starts one call covering the
        semantic policies left in the stage that can share it: same judge and
        content, same enforcement mode, same lock level, and not opted out. A
        batch is split to fit the judge's limits, and a redaction changes the
        content, so policies after it get a fresh call.
        """
        content = policy.semantic_content(request)
        batch = batches.get(policy.policy_id)
        if batch is not None and batch.content == content:
            return batch
        check = policy.semantic_check()
        if check.policy_id != policy.policy_id:
            raise ValueError("semantic check policy_id does not match its policy")
        checks = [check]
        if policy.share_judge_call:
            checks.extend(self._shareable_checks(index, compiled, policy, request, content))
        checks = _fit_judge_limits(policy.judge, checks)
        task = asyncio.ensure_future(judge_all(policy.judge, checks, content, request.context))
        batch = _JudgeBatch(task=task, content=content, size=len(checks))
        for item in checks:
            batches[item.policy_id] = batch
        return batch

    def _shareable_checks(
        self,
        index: int,
        starter: CompiledPolicy,
        policy: SemanticCheckPolicy,
        request: GuardrailRequest,
        content: str,
    ) -> list[SemanticCheck]:
        found: list[SemanticCheck] = []
        for item in self._policies[index + 1 :]:
            other = item.policy
            if not (
                isinstance(other, SemanticCheckPolicy)
                and other.share_judge_call
                and other.judge is policy.judge
                and item.binding.mode == starter.binding.mode
                and item.binding.locked == starter.binding.locked
            ):
                continue
            check = _check_if_shareable(other, request, content)
            if check is not None:
                found.append(check)
        return found

    def _failure_outcome(self, binding: ResolvedPolicyBinding) -> PolicyOutcome:
        if binding.failure_mode == FailureMode.OPEN:
            return PolicyOutcome(
                action=GuardrailAction.ALLOW,
                policy_id=binding.id,
                reason_code="POLICY_FAILED_OPEN",
                safe_message="",
            )
        if binding.failure_mode == FailureMode.REVIEW:
            return PolicyOutcome(
                action=GuardrailAction.REVIEW,
                policy_id=binding.id,
                reason_code="POLICY_EXECUTION_REVIEW",
                safe_message="A required safety check was unavailable and needs review.",
            )
        return PolicyOutcome(
            action=GuardrailAction.BLOCK,
            policy_id=binding.id,
            reason_code="POLICY_EXECUTION_FAILED",
            safe_message="A required safety check was unavailable.",
        )

    def _decision(
        self,
        request: GuardrailRequest,
        action: GuardrailAction,
        reason_code: str,
        safe_message: str,
        traces: list[PolicyTrace],
    ) -> GuardrailDecision:
        return GuardrailDecision(
            action=action,
            stage=request.stage,
            request_id=request.context.request_id,
            payload=request.payload,
            reason_code=reason_code,
            safe_message=safe_message,
            traces=list(traces),
            baseline_enforced=self._baseline_enforced,
            policy_version=self._policy_version,
            base_policy_version=self._base_policy_version,
            library_version=self._library_version,
            config_digest=self._config_digest,
            simulated=self._simulated,
        )


def _metric(outcome: PolicyOutcome, key: str) -> int:
    value = outcome.metadata.get(key)
    return value if type(value) is int and value >= 0 else 0
