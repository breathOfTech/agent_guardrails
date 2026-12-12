"""High-level framework-independent guardrail engine."""

from __future__ import annotations

import hashlib
import json
import logging
from collections import defaultdict
from collections.abc import Iterable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from agent_guardrails.config import ResolvedProfile, load_configs, resolve_profile
from agent_guardrails.exceptions import (
    GuardrailBlockedError,
    GuardrailConfigurationError,
    GuardrailReviewRequiredError,
)
from agent_guardrails.models import (
    ContentDocument,
    EnforcementMode,
    FailureMode,
    GuardrailAction,
    GuardrailContext,
    GuardrailDecision,
    GuardrailPayload,
    GuardrailRequest,
    GuardrailStage,
    OutputPayload,
    RetrievalPayload,
    TextPayload,
    ToolCall,
    ToolCallPayload,
    ToolResultPayload,
)
from agent_guardrails.payloads import prepare_normalization
from agent_guardrails.pipeline import CompiledPolicy, GuardrailPipeline
from agent_guardrails.policies.behavior.tools import ToolRiskPolicy, ToolSchemaPolicy
from agent_guardrails.policy import GuardrailPolicy, PolicyRegistry
from agent_guardrails.providers.base import ProviderRegistry
from agent_guardrails.registry import builtin_policy_registry
from agent_guardrails.resources import with_packaged_base
from agent_guardrails.telemetry import GuardrailEvent, TelemetrySink

logger = logging.getLogger(__name__)

try:
    _LIBRARY_VERSION = version("agent-guardrails-lab")
except PackageNotFoundError:
    _LIBRARY_VERSION = "0+uninstalled"


class GuardrailEngine:
    def __init__(
        self,
        *,
        profile_name: str,
        pipelines: dict[GuardrailStage, GuardrailPipeline],
        policies: list[GuardrailPolicy],
        providers: ProviderRegistry,
        selectable_tools: frozenset[str] = frozenset(),
        reviewable_tools: frozenset[str] = frozenset(),
        telemetry: TelemetrySink | None = None,
    ) -> None:
        self.profile_name = profile_name
        self._pipelines = pipelines
        self._policies = policies
        self._providers = providers
        self._selectable_tools = selectable_tools
        self._reviewable_tools = reviewable_tools
        self._telemetry = telemetry

    @classmethod
    def for_agent(
        cls,
        agent_file: str | Path,
        *additional_agent_files: str | Path,
        profile: str,
        policy_registry: PolicyRegistry | None = None,
        providers: ProviderRegistry | None = None,
        telemetry: TelemetrySink | None = None,
    ) -> GuardrailEngine:
        """Create an agent engine that always loads the packaged policy first."""
        return cls.from_yaml(
            agent_file,
            *additional_agent_files,
            profile=profile,
            policy_registry=policy_registry,
            providers=providers,
            telemetry=telemetry,
        )

    @classmethod
    def from_yaml(
        cls,
        *paths: str | Path,
        profile: str,
        policy_registry: PolicyRegistry | None = None,
        providers: ProviderRegistry | None = None,
        telemetry: TelemetrySink | None = None,
    ) -> GuardrailEngine:
        """Compile agent policy files on top of the packaged baseline."""
        resolved = resolve_profile(load_configs(*with_packaged_base(*paths)), profile)
        return cls._from_profile(
            resolved,
            baseline_enforced=True,
            policy_registry=policy_registry,
            providers=providers,
            telemetry=telemetry,
        )

    @classmethod
    def from_trusted_yaml(
        cls,
        *paths: str | Path,
        profile: str,
        policy_registry: PolicyRegistry | None = None,
        providers: ProviderRegistry | None = None,
        telemetry: TelemetrySink | None = None,
    ) -> GuardrailEngine:
        """Build a standalone policy stack from application-owned deployment files."""
        resolved = resolve_profile(load_configs(*paths), profile)
        return cls._from_profile(
            resolved,
            baseline_enforced=False,
            policy_registry=policy_registry,
            providers=providers,
            telemetry=telemetry,
        )

    @classmethod
    def _from_profile(
        cls,
        resolved: ResolvedProfile,
        *,
        baseline_enforced: bool,
        policy_registry: PolicyRegistry | None = None,
        providers: ProviderRegistry | None = None,
        telemetry: TelemetrySink | None = None,
    ) -> GuardrailEngine:
        prepare_normalization()
        registry = builtin_policy_registry()
        if policy_registry is not None:
            registry.extend(policy_registry)
        provider_registry = providers or ProviderRegistry()
        by_stage: dict[GuardrailStage, list[CompiledPolicy]] = defaultdict(list)
        policies: list[GuardrailPolicy] = []
        for binding in resolved.bindings:
            policy = registry.create(
                binding.implementation,
                binding.id,
                binding.settings,
                provider_registry,
            )
            if not policy.supports_stage(binding.stage):
                raise GuardrailConfigurationError(
                    f"{binding.id} cannot run at the {binding.stage.value} stage"
                )
            policies.append(policy)
            by_stage[binding.stage].append(
                CompiledPolicy(
                    binding=binding,
                    policy=policy,
                    category=registry.category(binding.implementation),
                )
            )
        enforced_tools = [
            item
            for item in by_stage[GuardrailStage.TOOL_CALL]
            if item.binding.mode == EnforcementMode.ENFORCE
        ]
        _require_tool_controls(
            resolved.tools,
            (
                item.policy
                for item in enforced_tools
                if item.binding.failure_mode == FailureMode.CLOSED
            ),
        )
        tool_policies = [item.policy for item in enforced_tools]
        config_json = json.dumps(resolved.model_dump(mode="json"), sort_keys=True)
        digest = hashlib.sha256(config_json.encode()).hexdigest()
        simulated = any(policy.simulated for policy in policies)
        pipelines = {
            stage: GuardrailPipeline(
                by_stage.get(stage, []),
                allow_empty=resolved.allow_unconfigured_stages,
                baseline_enforced=baseline_enforced,
                review_action=resolved.review_action,
                policy_version=resolved.policy_version,
                base_policy_version=resolved.base_policy_version,
                library_version=_LIBRARY_VERSION,
                config_digest=digest,
                simulated=simulated,
            )
            for stage in GuardrailStage
        }
        return cls(
            profile_name=resolved.name,
            pipelines=pipelines,
            policies=policies,
            providers=provider_registry,
            telemetry=telemetry,
            selectable_tools=frozenset(
                name
                for name in resolved.tools
                if all(policy.allows_tool_selection(name) for policy in tool_policies)
            ),
            reviewable_tools=frozenset(
                name
                for name in resolved.tools
                if all(policy.allows_tool_review_selection(name) for policy in tool_policies)
            ),
        )

    async def evaluate(
        self,
        stage: GuardrailStage,
        payload: GuardrailPayload,
        context: GuardrailContext,
    ) -> GuardrailDecision:
        if context.profile != self.profile_name:
            context = context.model_copy(update={"profile": self.profile_name})
        request = GuardrailRequest(stage=stage, payload=payload, context=context)
        decision = await self._pipelines[stage].evaluate(request)
        if self._telemetry is not None:
            try:
                self._telemetry.emit(GuardrailEvent.from_decision(decision, context))
            except Exception as exc:
                logger.warning("guardrail telemetry sink failed with %s", type(exc).__name__)
        return decision

    async def check_input(self, text: str, context: GuardrailContext) -> GuardrailDecision:
        return await self.evaluate(GuardrailStage.INPUT, TextPayload(text=text), context)

    async def check_retrieval(
        self,
        documents: list[ContentDocument],
        context: GuardrailContext,
    ) -> GuardrailDecision:
        return await self.evaluate(
            GuardrailStage.RETRIEVAL,
            RetrievalPayload(documents=documents),
            context,
        )

    async def check_context(
        self,
        documents: list[ContentDocument],
        context: GuardrailContext,
    ) -> GuardrailDecision:
        """Check the untrusted text fragments about to enter the model."""
        return await self.evaluate(
            GuardrailStage.CONTEXT, RetrievalPayload(documents=documents), context
        )

    def select_tools(
        self, available_tools: Iterable[str], *, include_review: bool = False
    ) -> list[str]:
        """Filter tools before planning. Review candidates still need per-call approval."""
        candidates = self._reviewable_tools if include_review else self._selectable_tools
        return [name for name in available_tools if name in candidates]

    async def check_tool_call(
        self,
        call: ToolCall,
        context: GuardrailContext,
    ) -> GuardrailDecision:
        return await self.evaluate(
            GuardrailStage.TOOL_CALL,
            ToolCallPayload(call=call),
            context,
        )

    async def check_tool_result(
        self,
        *,
        tool_call_id: str,
        tool_name: str,
        content: str,
        context: GuardrailContext,
        evidence_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> GuardrailDecision:
        return await self.evaluate(
            GuardrailStage.TOOL_RESULT,
            ToolResultPayload(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                content=content,
                evidence_id=evidence_id,
                metadata=metadata or {},
            ),
            context,
        )

    async def check_output(
        self,
        *,
        text: str,
        context: GuardrailContext,
        cited_evidence_ids: list[str] | None = None,
        available_evidence_ids: list[str] | None = None,
        confidence: float | None = None,
    ) -> GuardrailDecision:
        return await self.evaluate(
            GuardrailStage.OUTPUT,
            OutputPayload(
                text=text,
                cited_evidence_ids=cited_evidence_ids or [],
                available_evidence_ids=available_evidence_ids or [],
                confidence=confidence,
            ),
            context,
        )

    @staticmethod
    def enforce(decision: GuardrailDecision) -> GuardrailPayload:
        if decision.action == GuardrailAction.BLOCK:
            raise GuardrailBlockedError(decision)
        if decision.action == GuardrailAction.REVIEW:
            raise GuardrailReviewRequiredError(decision)
        return decision.payload

    async def warmup(self) -> None:
        """Load configured guardrail backends before accepting work."""
        for policy in self._policies:
            await policy.warmup()

    async def close(self) -> None:
        seen: set[int] = set()
        for policy in self._policies:
            if id(policy) in seen:
                continue
            seen.add(id(policy))
            await policy.close()
        await self._providers.close()

    async def __aenter__(self) -> GuardrailEngine:
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        await self.close()


def _require_tool_controls(tools: Iterable[str], policies: Iterable[GuardrailPolicy]) -> None:
    schemas: set[str] = set()
    risks: set[str] = set()
    for policy in policies:
        if isinstance(policy, ToolSchemaPolicy):
            schemas.update(policy.validators)
        if isinstance(policy, ToolRiskPolicy):
            risks.update(policy.settings.risks)
    missing = sorted(set(tools) - schemas.intersection(risks))
    if missing:
        raise GuardrailConfigurationError(
            f"declared tools require an enforced schema and risk rating: {', '.join(missing)}"
        )
