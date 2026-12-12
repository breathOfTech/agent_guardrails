"""Policy interfaces and registration."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Any

from agent_guardrails.exceptions import GuardrailConfigurationError
from agent_guardrails.models import GuardrailRequest, GuardrailStage, PolicyOutcome
from agent_guardrails.payloads import iter_text
from agent_guardrails.providers.base import (
    ProviderRegistry,
    SemanticCheck,
    SemanticJudge,
    SemanticVerdict,
    judge_all,
)


class GuardrailPolicy(ABC):
    """One independently testable policy."""

    def __init__(self, policy_id: str) -> None:
        self.policy_id = policy_id

    @abstractmethod
    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        raise NotImplementedError

    def allows_tool_selection(self, name: str) -> bool:
        """Narrow the tool catalog using rules that can be evaluated by name."""
        return True

    def supports_stage(self, stage: GuardrailStage) -> bool:
        """Validate stage compatibility while compiling a profile."""
        return True

    def allows_tool_review_selection(self, name: str) -> bool:
        """Allow an application with a review workflow to show eligible tools."""
        return self.allows_tool_selection(name)

    @property
    def simulated(self) -> bool:
        return False

    async def warmup(self) -> None:  # noqa: B027 - optional hook
        """Load required resources without evaluating user content."""

    async def close(self) -> None:  # noqa: B027 - optional hook, a no-op by default
        """Release provider resources when present."""


class SemanticCheckPolicy(GuardrailPolicy):
    """A policy decided by a semantic judge.

    The pipeline asks one judge call for every such policy in a stage that
    shares the judge and content, then hands each policy its own verdict
    through ``outcome_from_verdict``. ``evaluate`` asks on its own when the
    policy runs outside a pipeline.
    """

    def __init__(
        self, policy_id: str, judge: SemanticJudge, *, share_judge_call: bool = True
    ) -> None:
        super().__init__(policy_id)
        self.judge = judge
        # False keeps this policy's instruction out of merged prompts.
        self.share_judge_call = share_judge_call

    @abstractmethod
    def semantic_check(self) -> SemanticCheck:
        raise NotImplementedError

    @abstractmethod
    def outcome_from_verdict(self, verdict: SemanticVerdict) -> PolicyOutcome:
        raise NotImplementedError

    @staticmethod
    def semantic_content(request: GuardrailRequest) -> str:
        return "\n\n--- CONTENT BOUNDARY ---\n\n".join(iter_text(request.payload))

    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        check = self.semantic_check()
        verdicts = await judge_all(
            self.judge, [check], self.semantic_content(request), request.context
        )
        return self.outcome_from_verdict(verdicts[check.policy_id])


PolicyFactory = Callable[
    [str, Mapping[str, Any], ProviderRegistry],
    GuardrailPolicy,
]


@dataclass(slots=True)
class PolicyRegistry:
    _factories: dict[str, PolicyFactory] = field(default_factory=dict)
    _categories: dict[str, str] = field(default_factory=dict)

    def register(
        self, implementation: str, factory: PolicyFactory, *, category: str = "custom"
    ) -> None:
        """Register a factory; ``category`` labels the policy in decision traces."""
        if not implementation or implementation in self._factories:
            raise GuardrailConfigurationError(
                f"policy implementation {implementation!r} is empty or already registered"
            )
        if not category or len(category) > 64:
            raise GuardrailConfigurationError("policy category must be 1-64 characters")
        self._factories[implementation] = factory
        self._categories[implementation] = category

    def category(self, implementation: str) -> str:
        return self._categories.get(implementation, "custom")

    def create(
        self,
        implementation: str,
        policy_id: str,
        settings: Mapping[str, Any],
        providers: ProviderRegistry,
    ) -> GuardrailPolicy:
        try:
            factory = self._factories[implementation]
        except KeyError as exc:
            raise GuardrailConfigurationError(
                f"unknown policy implementation {implementation!r}"
            ) from exc
        return factory(policy_id, settings, providers)

    def extend(self, extensions: PolicyRegistry) -> None:
        """Add extension factories while retaining the implementation of reserved names."""
        for name, factory in extensions._factories.items():
            if self._factories.get(name) is factory and self.category(name) == extensions.category(
                name
            ):
                continue
            self.register(name, factory, category=extensions.category(name))

    def load_entry_points(self, group: str = "agent_guardrails.policies") -> None:
        """Load policy factories from explicitly installed, trusted packages.

        Entry-point loading executes package code and is therefore opt-in. Only
        approved and provenance-verified distributions should be installed in a
        production agent environment.
        """
        for entry_point in entry_points(group=group):
            factory = entry_point.load()
            if not callable(factory):
                raise GuardrailConfigurationError(
                    f"policy entry point {entry_point.name!r} is not callable"
                )
            # A plugin labels its policy by giving the factory a ``category``.
            category = getattr(factory, "category", "custom")
            if not isinstance(category, str):
                raise GuardrailConfigurationError(
                    f"policy entry point {entry_point.name!r} has a non-string category"
                )
            self.register(entry_point.name, factory, category=category)

    @property
    def implementations(self) -> frozenset[str]:
        return frozenset(self._factories)
