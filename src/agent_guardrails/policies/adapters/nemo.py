"""NVIDIA NeMo Guardrails adapter: runs a NeMo rails config as one policy.

NeMo is imported lazily, on the first check. Policies bound to the same config
share one NeMo instance per event loop.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import tempfile
import time
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
from importlib.resources import files
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field, field_validator, model_validator

from agent_guardrails.config import TEMPLATE_TOKENS
from agent_guardrails.exceptions import GuardrailBackendError, GuardrailConfigurationError
from agent_guardrails.models import (
    GuardrailAction,
    GuardrailRequest,
    GuardrailStage,
    OutputPayload,
    PolicyOutcome,
    RetrievalPayload,
    TextPayload,
    ToolCallPayload,
    ToolResultPayload,
)
from agent_guardrails.policies._common import PolicySettings
from agent_guardrails.policies.adapters._nemo_runtime import (
    ModelFactory,
    ObservedModel,
    RailObservation,
    current_simulation,
    observe_rail,
    private_nemo_logging,
    strict_self_check_parser,
)
from agent_guardrails.policies.adapters.nemo_bedrock import (
    DEFAULT_TIMEOUT_SECONDS as DEFAULT_BEDROCK_TIMEOUT_SECONDS,
)
from agent_guardrails.policy import GuardrailPolicy
from agent_guardrails.providers._resilience import bedrock_request_deadline
from agent_guardrails.providers.base import ProviderRegistry

PACKAGED_NEMO_CONFIG = "package:agent_guardrails/defaults/nemo"
_MAX_ENCODED_CONTENT = 120_000


class NeMoSettings(PolicySettings):
    # A directory path, or "package:<package>/<dir>" for a config shipped
    # inside an installed package (works the same from a wheel or the repo).
    config_path: str = Field(min_length=1, max_length=4096)
    # NeMo's IORails engine calls models only through OpenAI-compatible HTTP
    # endpoints; set false for configs whose model is `engine: amazon_bedrock`.
    use_iorails: bool = True
    require_iorails: bool = False
    input_variant: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]{0,63}$")
    tools: list[dict[str, Any]] = Field(default_factory=list)
    # Values for "[[name]]" placeholders in the NeMo config's YAML files (for
    # example a prompt's agent scope, set to "${profile.scope}").
    prompt_variables: dict[str, str] = Field(default_factory=dict, max_length=20)

    @field_validator("prompt_variables")
    @classmethod
    def valid_variables(cls, value: dict[str, str]) -> dict[str, str]:
        for name, text in value.items():
            if not _VARIABLE_NAME.fullmatch(name):
                raise ValueError(f"invalid prompt variable name {name!r}")
            if not 1 <= len(text) <= 2000:
                raise ValueError(f"prompt variable {name!r} must be 1-2000 characters")
            # NeMo renders prompts with Jinja; template syntax in a value could
            # rewrite the prompt (for example reassign {{ user_input }}).
            if any(token in text for token in TEMPLATE_TOKENS):
                raise ValueError(f"prompt variable {name!r} must not contain template syntax")
        return value

    @model_validator(mode="after")
    def iorails_consistent(self) -> NeMoSettings:
        if self.require_iorails and not self.use_iorails:
            raise ValueError("require_iorails needs use_iorails")
        return self


class NeMoRailPolicy(GuardrailPolicy):
    def __init__(
        self, policy_id: str, settings: NeMoSettings, *, model_override: str | None = None
    ) -> None:
        super().__init__(policy_id)
        self.settings = settings
        self._managed = settings.config_path == PACKAGED_NEMO_CONFIG
        self._simulation = current_simulation()
        self._model_override = model_override or os.getenv("GUARDRAILS_BEDROCK_MODEL") or None
        self._config_path = _resolve_config_path(settings.config_path)
        if not self._config_path.exists():
            raise ValueError("NeMo configuration path does not exist")
        if self._managed and find_spec("nemoguardrails") is None:
            raise GuardrailConfigurationError(
                "This profile requires NeMo; install agent-guardrails-lab[nemo-bedrock]."
            )
        _check_bedrock_region(self._config_path, simulated=self.simulated)
        self._key = (
            str(self._config_path),
            tuple(sorted(settings.prompt_variables.items())),
            settings.use_iorails,
            settings.require_iorails,
            settings.input_variant,
            self._simulation,
            self._model_override,
        )
        self._loops: set[asyncio.AbstractEventLoop] = set()

    @property
    def simulated(self) -> bool:
        return self._simulation is not None

    def supports_stage(self, stage: GuardrailStage) -> bool:
        return not self._managed or stage in {
            GuardrailStage.INPUT,
            GuardrailStage.CONTEXT,
            GuardrailStage.OUTPUT,
        }

    async def warmup(self) -> None:
        await self._instance()

    async def evaluate(self, request: GuardrailRequest) -> PolicyOutcome:
        if not self.supports_stage(request.stage):
            raise GuardrailBackendError("config", "This NeMo rail does not support that stage.")
        if (
            request.stage == GuardrailStage.CONTEXT
            and isinstance(request.payload, RetrievalPayload)
            and not request.payload.documents
        ):
            return PolicyOutcome(
                action=GuardrailAction.ALLOW,
                policy_id=self.policy_id,
                reason_code="NO_CONTEXT_CONTENT",
            )
        try:
            rails, RailType, RailStatus = await self._instance()
        except GuardrailBackendError:
            raise
        except Exception:
            raise GuardrailBackendError("config", "NeMo safety rails could not load.") from None
        messages: list[dict[str, Any]]
        tools: list[dict[str, Any]] | None = None
        if request.stage == GuardrailStage.INPUT and isinstance(request.payload, TextPayload):
            rail_type = RailType.INPUT
            messages = [{"role": "user", "content": self._encode(request.payload.text)}]
        elif request.stage == GuardrailStage.CONTEXT and isinstance(
            request.payload, RetrievalPayload
        ):
            rail_type = RailType.INPUT
            content = self._encode([item.text for item in request.payload.documents])
            messages = [{"role": "user", "content": content}]
        elif request.stage == GuardrailStage.OUTPUT and isinstance(request.payload, OutputPayload):
            rail_type = RailType.OUTPUT
            messages = [{"role": "assistant", "content": self._encode(request.payload.text)}]
        elif request.stage == GuardrailStage.TOOL_CALL and isinstance(
            request.payload, ToolCallPayload
        ):
            rail_type = RailType.TOOL_CALL
            call = request.payload.call
            messages = [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call.call_id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(call.arguments, separators=(",", ":")),
                            },
                        }
                    ],
                }
            ]
            tools = self.settings.tools
        elif request.stage == GuardrailStage.TOOL_RESULT and isinstance(
            request.payload, ToolResultPayload
        ):
            rail_type = RailType.TOOL_RESULT
            approved = request.context.approved_tool_call
            if approved is None:
                raise ValueError("tool-result NeMo checks require the approved prior call")
            messages = [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": approved.call_id,
                            "type": "function",
                            "function": {
                                "name": approved.name,
                                "arguments": json.dumps(approved.arguments, separators=(",", ":")),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": request.payload.tool_call_id,
                    "name": request.payload.tool_name,
                    "content": request.payload.content,
                },
            ]
        else:
            raise TypeError("NeMo adapter received an unsupported payload")

        if self._managed and len(messages[0]["content"]) > _MAX_ENCODED_CONTENT:
            return PolicyOutcome(
                action=GuardrailAction.BLOCK,
                policy_id=self.policy_id,
                reason_code="NEMO_CONTENT_TOO_LARGE",
                safe_message="The content exceeds the guardrail prompt budget.",
            )
        kwargs: dict[str, Any] = {"messages": messages, "rail_types": [rail_type]}
        if tools is not None:
            kwargs["tools"] = tools
        budget = DEFAULT_BEDROCK_TIMEOUT_SECONDS if self._managed else None
        provider_deadline = (
            bedrock_request_deadline(time.monotonic() + budget)
            if budget is not None
            else nullcontext()
        )
        timeout = asyncio.timeout(budget)
        with provider_deadline, observe_rail() as observed:
            try:
                async with timeout:
                    try:
                        result = await _check_rail(rails, kwargs, observed)
                    except GuardrailBackendError as exc:
                        if (
                            not self._managed
                            or observed.failure is not exc
                            or exc.failure_class != "invalid_response"
                        ):
                            raise
                        # Reset the decision, retaining each attempt's model usage.
                        observed.failure = None
                        observed.verdict = None
                        result = await _check_rail(rails, kwargs, observed)
            except TimeoutError:
                if not timeout.expired():
                    raise
                raise GuardrailBackendError(
                    "timeout",
                    "NeMo exceeded the safety check deadline.",
                    usage=observed.usage_metrics(),
                ) from None
            except GuardrailBackendError as exc:
                if not self._managed:
                    raise
                if observed.failure is exc and exc.failure_class == "refusal":
                    return PolicyOutcome(
                        action=GuardrailAction.BLOCK,
                        policy_id=self.policy_id,
                        reason_code="NEMO_MODEL_REFUSAL",
                        safe_message="The safety model declined to assess this content.",
                        metadata=dict(observed.usage_metrics()),
                    )
                raise GuardrailBackendError(
                    exc.failure_class, str(exc), usage=observed.usage_metrics()
                ) from None
        metrics = observed.usage_metrics()
        if self._managed and (
            observed.verdict is None or (result.status == RailStatus.BLOCKED) == observed.verdict
        ):
            raise GuardrailBackendError(
                "rail_error", "NeMo did not return a usable safety decision.", usage=metrics
            )
        if result.status == RailStatus.BLOCKED:
            return PolicyOutcome(
                action=GuardrailAction.BLOCK,
                policy_id=self.policy_id,
                reason_code=_blocked_reason(getattr(result, "rail", None)),
                safe_message="The content was blocked by the configured NeMo rail.",
                metadata=dict(metrics),
            )
        if result.status == RailStatus.MODIFIED:
            if self._managed:
                raise GuardrailBackendError(
                    "invalid_response", "NeMo modified classifier input.", usage=metrics
                )
            if (
                request.stage == GuardrailStage.INPUT and isinstance(request.payload, TextPayload)
            ) or (
                request.stage == GuardrailStage.OUTPUT
                and isinstance(request.payload, OutputPayload)
            ):
                replacement = request.payload.model_copy(update={"text": str(result.content)})
            else:
                return PolicyOutcome(
                    action=GuardrailAction.BLOCK,
                    policy_id=self.policy_id,
                    reason_code="NEMO_UNSUPPORTED_MODIFICATION",
                    safe_message="A guardrail returned an unsupported modification.",
                )
            return PolicyOutcome(
                action=GuardrailAction.REDACT,
                policy_id=self.policy_id,
                reason_code="NEMO_RAIL_MODIFIED",
                safe_message="The configured NeMo rail modified sensitive content.",
                replacement=replacement,
                metadata=dict(metrics),
            )
        if result.status != RailStatus.PASSED:
            raise GuardrailBackendError(
                "invalid_response", "NeMo returned an unknown rail status.", usage=metrics
            )
        return PolicyOutcome(
            action=GuardrailAction.ALLOW,
            policy_id=self.policy_id,
            reason_code="NEMO_RAIL_PASSED",
            metadata=dict(metrics),
        )

    def _encode(self, content: str | list[str]) -> str:
        if not self._managed:
            return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        return json.dumps({"content": content}, ensure_ascii=False, separators=(",", ":"))

    async def _instance(self) -> tuple[Any, Any, Any]:
        try:
            from nemoguardrails.rails.llm.options import RailStatus, RailType
        except ImportError as exc:
            raise RuntimeError(
                "NeMo Guardrails is not installed; install the project's nemo extra"
            ) from exc
        loop = asyncio.get_running_loop()
        _purge_closed_loops()
        per_loop = _SHARED.setdefault(loop, {})
        entry = per_loop.get(self._key)
        # One load per config and loop, shared by every policy bound to it. The
        # shield keeps a per-request timeout from cancelling a slow first load;
        # a failed load is retried by the next request.
        if entry is None or (
            entry.task.done() and (entry.task.cancelled() or entry.task.exception() is not None)
        ):
            entry = _SharedRails(task=asyncio.ensure_future(self._load()))
            per_loop[self._key] = entry
        entry.users.add(id(self))
        self._loops.add(loop)
        rails = await asyncio.shield(entry.task)
        return rails, RailType, RailStatus

    async def _load(self) -> Any:
        from nemoguardrails import Guardrails, RailsConfig

        from agent_guardrails.policies.adapters.nemo_bedrock import register_bedrock_provider

        with private_nemo_logging():
            register_bedrock_provider()
            config = await asyncio.to_thread(
                _load_config, RailsConfig, self._config_path, self.settings.prompt_variables
            )
            if self.settings.input_variant:
                variant = f"$variant={self.settings.input_variant}"
                if not any(
                    prompt.task == f"self_check_input {variant}" for prompt in config.prompts or []
                ):
                    raise ValueError("NeMo config is missing the configured input variant prompt")
                config.rails.input.flows = [f"self check input {variant}"]
            model = (
                build_packaged_model(config, self._simulation, self._model_override)
                if self._managed
                else None
            )
            rails = Guardrails(
                config,
                llm=model,
                use_iorails=self.settings.use_iorails,
                require_iorails=self.settings.require_iorails,
            )
            if self._managed:
                rails.register_output_parser(strict_self_check_parser, "sdk_strict_self_check")
            await rails.startup()
        return rails

    async def close(self) -> None:
        loops, self._loops = self._loops, set()
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        for loop in loops:
            per_loop = _SHARED.get(loop, {})
            entry = per_loop.get(self._key)
            if entry is None:
                continue
            entry.users.discard(id(self))
            if entry.users:
                continue  # another policy still uses this NeMo instance
            del per_loop[self._key]
            if not entry.task.done():
                entry.task.cancel()
            elif loop is current and not entry.task.cancelled() and entry.task.exception() is None:
                rails = entry.task.result()
                await rails.shutdown()
                if self._managed:
                    await rails.llm.close()
            # An instance on another loop cannot be awaited from here; dropping
            # it releases the reference, and a closed loop's clients are gone.


async def _check_rail(rails: Any, kwargs: dict[str, Any], observed: RailObservation) -> Any:
    try:
        result = await rails.check_async(**kwargs)
    except Exception as exc:
        if isinstance(exc, GuardrailBackendError) and observed.failure is None:
            raise
        failure = observed.failure or GuardrailBackendError(
            "rail_error", "NeMo failed while applying the safety rail."
        )
        raise failure from None
    # NeMo can convert model/parser exceptions into a blocked rail response.
    if observed.failure is not None:
        raise observed.failure
    return result


@dataclass(eq=False, slots=True)
class _SharedRails:
    task: asyncio.Future[Any]
    users: set[int] = field(default_factory=set)


# Event loop -> config key -> shared NeMo instance. Keyed by loop because the
# instance's HTTP clients belong to the loop that created them. Entries hold
# their loop alive (through the load future), so closed loops are purged on
# every lookup instead of relying on garbage collection.
_SHARED: dict[asyncio.AbstractEventLoop, dict[Any, _SharedRails]] = {}


def _purge_closed_loops() -> None:
    for loop in [loop for loop in _SHARED if loop.is_closed()]:
        del _SHARED[loop]


def build_packaged_model(
    config: Any, simulation: ModelFactory | None, model_override: str | None = None
) -> ObservedModel:
    from agent_guardrails.policies.adapters.nemo_bedrock import BedrockChatModel

    model = next(item for item in config.models if item.type == "main")
    name = model_override or model.model
    backend = (
        simulation(name) if simulation else BedrockChatModel(model=name, **(model.parameters or {}))
    )
    return ObservedModel(backend)


def _check_bedrock_region(path: Path, *, simulated: bool = False) -> None:
    """Fail at startup, not per request, if a Bedrock-backed config has no region."""
    from agent_guardrails.policies.adapters import nemo_bedrock
    from agent_guardrails.providers._resilience import validate_bedrock_configuration

    if simulated:
        return
    for file in [*path.glob("*.yml"), *path.glob("*.yaml")]:
        data = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
        for model in data.get("models", []) if isinstance(data, dict) else []:
            if isinstance(model, dict) and model.get("engine") == nemo_bedrock.ENGINE_NAME:
                if find_spec("anthropic") is None:
                    raise GuardrailConfigurationError(
                        "This profile requires Bedrock; install agent-guardrails-lab[nemo-bedrock]."
                    )
                validate_bedrock_configuration()
                region = (model.get("parameters") or {}).get("aws_region")
                if nemo_bedrock.resolve_region(region) is None:
                    raise ValueError(
                        f"NeMo config {path.name!r} uses {nemo_bedrock.ENGINE_NAME} but no "
                        "region is set: "
                        "set GUARDRAILS_BEDROCK_REGION (or AWS_REGION, AWS_DEFAULT_REGION) "
                        "or the model's aws_region parameter"
                    )


_VARIABLE_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")
_PLACEHOLDER = re.compile(r"\[\[([a-z][a-z0-9_]{0,63})\]\]")


def _load_config(
    rails_config: Any,
    path: Path,
    variables: Mapping[str, str],
    *,
    extra_colang: str = "",
    first_flows: Mapping[str, list[str]] | None = None,
) -> Any:
    """Load a NeMo config, filling "[[name]]" placeholders in its YAML files.

    Placeholders are filled on a temporary copy, so Colang flows and
    ``actions.py`` in the folder keep working. A placeholder with no value is
    an error, so a template is never sent to a model half filled.
    ``extra_colang`` and ``first_flows`` (rail type -> flow names run before the
    config's own) let the NeMo bridge add its flows to the same config.
    """
    if path == _resolve_config_path(PACKAGED_NEMO_CONFIG):
        config = yaml.safe_load((path / "config.yml").read_text(encoding="utf-8"))
        prompts = yaml.safe_load((path / "prompts.yml").read_text(encoding="utf-8"))
        data = _fill({**config, **prompts}, variables)
        if first_flows:
            _prepend_flows(data, first_flows)
        return rails_config.from_content(config=data, colang_content=extra_colang or None)
    if not variables and not extra_colang and not first_flows:
        for file in [*path.rglob("*.yml"), *path.rglob("*.yaml")]:
            _fill(yaml.safe_load(file.read_text(encoding="utf-8")), {})  # raises if unfilled
        return rails_config.from_path(str(path))
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "config"
        shutil.copytree(path, copy)
        flows_added = not first_flows
        for file in sorted([*copy.rglob("*.yml"), *copy.rglob("*.yaml")]):
            data = _fill(yaml.safe_load(file.read_text(encoding="utf-8")), variables)
            if not flows_added and isinstance(data, dict) and isinstance(data.get("rails"), dict):
                _prepend_flows(data, first_flows or {})
                flows_added = True
            file.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
        if not flows_added:
            # No file declares rails yet: add them to the main config file.
            main = copy / "config.yml"
            data = yaml.safe_load(main.read_text(encoding="utf-8")) if main.exists() else {}
            data = data if isinstance(data, dict) else {}
            data.setdefault("rails", {})
            _prepend_flows(data, first_flows or {})
            main.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
        if extra_colang:
            (copy / "agent_guardrails_bridge.co").write_text(extra_colang, encoding="utf-8")
        return rails_config.from_path(str(copy))


def _prepend_flows(data: dict[str, Any], first_flows: Mapping[str, list[str]]) -> None:
    for rail_type, flows in first_flows.items():
        section = data["rails"].setdefault(rail_type, {})
        section["flows"] = [*flows, *section.get("flows", [])]


def _fill(value: Any, variables: Mapping[str, str]) -> Any:
    if isinstance(value, str):

        def replace(match: re.Match[str]) -> str:
            name = match.group(1)
            if name not in variables:
                raise ValueError(f"NeMo config placeholder [[{name}]] has no value")
            return variables[name]

        return _PLACEHOLDER.sub(replace, value)
    if isinstance(value, dict):
        return {key: _fill(item, variables) for key, item in value.items()}
    if isinstance(value, list):
        return [_fill(item, variables) for item in value]
    return value


def _blocked_reason(rail: str | None) -> str:
    """A reason code naming the NeMo rail that blocked, e.g. NEMO_SELF_CHECK_INPUT."""
    if not rail:
        return "NEMO_RAIL_BLOCKED"
    return ("NEMO_" + re.sub(r"[^A-Z0-9]+", "_", rail.upper()).strip("_"))[:128]


def _resolve_config_path(value: str) -> Path:
    if value.startswith("package:"):
        package, _, relative = value.removeprefix("package:").partition("/")
        if not package or not relative:
            raise ValueError("package config_path must look like package:<package>/<dir>")
        return Path(str(files(package).joinpath(relative)))
    return Path(value).expanduser().resolve()


def nemo_rail_factory(
    policy_id: str, settings: Mapping[str, Any], providers: ProviderRegistry
) -> GuardrailPolicy:
    del providers
    configured = NeMoSettings.model_validate(settings)
    if configured.config_path != PACKAGED_NEMO_CONFIG:
        raise GuardrailConfigurationError("NeMo YAML bindings must use the packaged rails.")
    return NeMoRailPolicy(policy_id, configured)
