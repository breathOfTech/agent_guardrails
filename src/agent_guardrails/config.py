"""Strict YAML configuration with profile inheritance and locked policies."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from agent_guardrails.exceptions import GuardrailConfigurationError
from agent_guardrails.models import EnforcementMode, FailureMode, GuardrailStage, ToolName

# Jinja delimiters; forbidden in any text spliced into a NeMo prompt template.
TEMPLATE_TOKENS = ("{{", "}}", "{%", "%}", "{#", "#}")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DefaultsConfig(_StrictModel):
    timeout_ms: int = Field(default=1500, ge=1, le=120_000)
    failure_mode: FailureMode = FailureMode.CLOSED
    mode: EnforcementMode = EnforcementMode.ENFORCE
    allow_unconfigured_stages: bool = False
    # "block" turns every review outcome into a block (keeping its reason code),
    # for deployments with no human review process.
    review_action: Literal["review", "block"] = "review"


class PolicyBindingConfig(_StrictModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_.-]{0,127}$")
    implementation: str = Field(pattern=r"^[a-z][a-z0-9_.-]{0,127}$")
    enabled: bool = True
    mode: EnforcementMode | None = None
    failure_mode: FailureMode | None = None
    timeout_ms: int | None = Field(default=None, ge=1, le=120_000)
    priority: int = Field(default=100, ge=-10_000, le=10_000)
    locked: bool = False
    settings: dict[str, Any] = Field(default_factory=dict)


class ProfileConfig(_StrictModel):
    extends: list[str] = Field(default_factory=list)
    description: str = Field(default="", max_length=1000)
    # What the agent is for, in a sentence or two. Settings written exactly as
    # "${profile.scope}" receive it, so a locked library check can judge scope
    # per agent. Inherited from the nearest profile that declares one.
    scope: str | None = Field(default=None, min_length=1, max_length=1000)
    policy_version: str | None = Field(default=None, min_length=1, max_length=64)
    # The nearest declaration replaces its parent's list. An empty list clears it.
    tools: tuple[ToolName, ...] | None = Field(default=None, max_length=1000)
    stages: dict[GuardrailStage, list[PolicyBindingConfig]] = Field(default_factory=dict)

    @field_validator("scope")
    @classmethod
    def plain_scope(cls, value: str | None) -> str | None:
        if value is None:
            return value
        value = value.strip()
        if not value:
            raise ValueError("scope must not be blank")
        # The scope is placed inside a locked check's prompt, which NeMo renders
        # as a Jinja template: template syntax would let agent text rewrite it.
        if any(token in value for token in TEMPLATE_TOKENS):
            raise ValueError("scope must be plain text, without template syntax")
        return value

    @field_validator("extends")
    @classmethod
    def unique_parents(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("profile parents must be unique")
        return value

    @field_validator("tools")
    @classmethod
    def unique_tools(cls, value: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if value is not None and len(set(value)) != len(value):
            raise ValueError("profile tools must be unique")
        return value


class GuardrailConfig(_StrictModel):
    version: str = Field(pattern=r"^1(?:\.\d+)?$")
    # Release identifier of the policy set, reported in guardrail decisions.
    policy_version: str | None = Field(default=None, min_length=1, max_length=64)
    defaults: DefaultsConfig = Field(default_factory=DefaultsConfig)
    profiles: dict[str, ProfileConfig]

    @field_validator("profiles")
    @classmethod
    def validate_profile_names(cls, value: dict[str, ProfileConfig]) -> dict[str, ProfileConfig]:
        if not value:
            raise ValueError("at least one profile is required")
        for name in value:
            if not name or len(name) > 128:
                raise ValueError("profile names must be between 1 and 128 characters")
        return value


class ResolvedPolicyBinding(_StrictModel):
    stage: GuardrailStage
    id: str
    implementation: str
    mode: EnforcementMode
    failure_mode: FailureMode
    timeout_ms: int
    priority: int
    locked: bool
    settings: dict[str, Any]


class ResolvedProfile(_StrictModel):
    name: str
    description: str
    scope: str | None
    tools: tuple[ToolName, ...] = ()
    policy_version: str | None
    base_policy_version: str | None = None
    allow_unconfigured_stages: bool
    review_action: Literal["review", "block"]
    bindings: list[ResolvedPolicyBinding]


def load_config(path: str | Path) -> GuardrailConfig:
    return load_configs(path)


def load_configs(*paths: str | Path) -> GuardrailConfig:
    """Load and merge configuration files, earliest first.

    The usual pair is the library's general controls followed by an agent's own
    file, whose profiles ``extends: [base]``. Only the first file may set
    ``defaults``, so a later file cannot change the failure mode or enforcement
    mode of policies it inherits, and no file may redefine a profile name that
    an earlier file declared. Every profile in a later file must extend each
    first-file profile that holds locked policies, so it cannot skip them.
    """
    if not paths:
        raise GuardrailConfigurationError("at least one guardrail configuration is required")
    merged, _ = _load_one(paths[0])
    locked_roots = {
        name
        for name, profile in merged.profiles.items()
        if any(binding.locked for bindings in profile.stages.values() for binding in bindings)
    }
    later_profiles: list[tuple[str, str]] = []
    for path in paths[1:]:
        config, raw = _load_one(path)
        if "defaults" in raw:
            raise GuardrailConfigurationError(
                f"{Path(path).name}: only the first configuration file may set defaults"
            )
        duplicates = sorted(set(merged.profiles) & set(config.profiles))
        if duplicates:
            raise GuardrailConfigurationError(
                f"{Path(path).name}: redefines profile(s) {', '.join(duplicates)}"
            )
        profiles = {
            name: profile.model_copy(
                update={"policy_version": profile.policy_version or config.policy_version}
            )
            for name, profile in config.profiles.items()
        }
        merged = merged.model_copy(update={"profiles": {**merged.profiles, **profiles}})
        later_profiles.extend((Path(path).name, name) for name in config.profiles)
    # A later file's profile that skipped these would drop every locked control.
    for file_name, name in later_profiles:
        missing = sorted(locked_roots - _ancestors(merged, name))
        if missing:
            raise GuardrailConfigurationError(
                f"{file_name}: profile {name!r} must extend {', '.join(missing)}, "
                "which holds locked policies"
            )
    return merged


def _ancestors(config: GuardrailConfig, name: str) -> set[str]:
    found: set[str] = set()
    stack = list(config.profiles[name].extends)
    while stack:
        parent = stack.pop()
        if parent in found or parent not in config.profiles:
            continue  # unknown parents are reported by resolve_profile
        found.add(parent)
        stack.extend(config.profiles[parent].extends)
    return found


def _load_one(path: str | Path) -> tuple[GuardrailConfig, Mapping[str, Any]]:
    raw = _read_mapping(path)
    try:
        return GuardrailConfig.model_validate(raw), raw
    except ValidationError as exc:
        raise GuardrailConfigurationError(f"invalid guardrail configuration: {exc}") from exc


def _read_mapping(path: str | Path) -> Mapping[str, Any]:
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise GuardrailConfigurationError(f"guardrail configuration not found: {config_path}")
    if config_path.stat().st_size > 2 * 1024 * 1024:
        raise GuardrailConfigurationError("guardrail configuration exceeds 2 MiB")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise GuardrailConfigurationError("guardrail configuration could not be read") from exc
    if not isinstance(raw, Mapping):
        raise GuardrailConfigurationError("guardrail configuration must be a mapping")
    return raw


def resolve_profile(config: GuardrailConfig, name: str) -> ResolvedProfile:
    if name not in config.profiles:
        raise GuardrailConfigurationError(f"unknown guardrail profile {name!r}")

    ordered: dict[tuple[GuardrailStage, str], PolicyBindingConfig] = {}
    source_locked: dict[tuple[GuardrailStage, str], PolicyBindingConfig] = {}
    description = ""
    scope: str | None = None
    policy_version = config.policy_version
    tools: tuple[str, ...] = ()
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(profile_name: str) -> None:
        nonlocal description, policy_version, scope, tools
        if profile_name in visited:
            return
        if profile_name in visiting:
            chain = " -> ".join([*sorted(visiting), profile_name])
            raise GuardrailConfigurationError(f"profile inheritance cycle detected: {chain}")
        try:
            profile = config.profiles[profile_name]
        except KeyError as exc:
            raise GuardrailConfigurationError(
                f"profile {profile_name!r} extends an unknown profile"
            ) from exc
        visiting.add(profile_name)
        for parent in profile.extends:
            visit(parent)
        if profile_name == name and profile.description:
            description = profile.description
        if profile.scope is not None:
            scope = profile.scope  # parents are visited first, so the nearest wins
        if profile.policy_version is not None:
            policy_version = profile.policy_version
        if profile.tools is not None:
            tools = profile.tools
        for stage, bindings in profile.stages.items():
            seen_ids: set[str] = set()
            for binding in bindings:
                if binding.id in seen_ids:
                    raise GuardrailConfigurationError(
                        f"profile {profile_name!r} repeats policy {binding.id!r} in {stage.value}"
                    )
                seen_ids.add(binding.id)
                key = (stage, binding.id)
                previous_locked = source_locked.get(key)
                if previous_locked is not None:
                    if binding != previous_locked:
                        raise GuardrailConfigurationError(
                            f"profile {profile_name!r} cannot override locked policy "
                            f"{binding.id!r} in stage {stage.value!r}"
                        )
                    continue
                ordered[key] = binding
                if binding.locked:
                    source_locked[key] = binding
        visiting.remove(profile_name)
        visited.add(profile_name)

    visit(name)

    variables = {"${profile.scope}": scope, "${profile.tools}": list(tools)}
    resolved: list[ResolvedPolicyBinding] = []
    for (stage, _), binding in ordered.items():
        if not binding.enabled or binding.mode == EnforcementMode.DISABLED:
            continue
        settings = _substitute_profile_variables(dict(binding.settings), variables)
        if settings is None:
            raise GuardrailConfigurationError(
                f"profile {name!r} must declare a scope: policy {binding.id!r} uses "
                "${profile.scope}"
            )
        resolved.append(
            ResolvedPolicyBinding(
                stage=stage,
                id=binding.id,
                implementation=binding.implementation,
                mode=binding.mode or config.defaults.mode,
                failure_mode=binding.failure_mode or config.defaults.failure_mode,
                timeout_ms=binding.timeout_ms or config.defaults.timeout_ms,
                priority=binding.priority,
                locked=binding.locked,
                settings=settings,
            )
        )
    resolved.sort(key=lambda item: (item.stage.value, item.priority, item.id))
    return ResolvedProfile(
        name=name,
        description=description,
        scope=scope,
        tools=tools,
        policy_version=policy_version,
        base_policy_version=config.policy_version,
        allow_unconfigured_stages=config.defaults.allow_unconfigured_stages,
        review_action=config.defaults.review_action,
        bindings=resolved,
    )


def _substitute_profile_variables(value: Any, variables: Mapping[str, Any]) -> Any:
    """Replace whole settings values and return None for missing required scope."""
    if isinstance(value, str):
        return variables.get(value, value)
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            replaced = _substitute_profile_variables(item, variables)
            if replaced is None and item is not None:
                return None
            out[key] = replaced
        return out
    if isinstance(value, list):
        items = [_substitute_profile_variables(item, variables) for item in value]
        if any(new is None and old is not None for new, old in zip(items, value, strict=True)):
            return None
        return items
    return value
