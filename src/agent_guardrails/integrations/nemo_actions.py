"""Bridge for agents built on NeMo Guardrails (NeMo drives the conversation).

``build_nemo_bridge`` returns the agent's NeMo config and the actions to
register on it, so a NeMo-native agent enforces the same central policy as
agents that call ``GuardrailEngine`` directly:

- The NeMo config is the library's own rails config, with the agent profile's
  scope filled in, so the agent cannot end up with different rails.
- An action-backed flow in each direction delegates the full stage to the
  SDK once. The flow refuses blocked content and carries redactions forward.
- Only input and output are bridged. Tools that NeMo invokes are not checked
  by these flows; call ``bridge.engine.check_tool_call()`` in the tool code.

    bridge = await build_nemo_bridge(
        "my_agent/guardrails.yaml",
        profile="my-agent", agent_id="my-agent",
    )
    rails = bridge.create_rails()
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Never

from agent_guardrails.config import load_configs, resolve_profile
from agent_guardrails.engine import GuardrailEngine
from agent_guardrails.exceptions import GuardrailConfigurationError
from agent_guardrails.models import GuardrailContext, GuardrailDecision
from agent_guardrails.policies.adapters._nemo_runtime import (
    ModelFactory,
    current_simulation,
    private_nemo_logging,
)
from agent_guardrails.providers.base import ProviderRegistry
from agent_guardrails.resources import with_packaged_base
from agent_guardrails.telemetry import TelemetrySink

INPUT_ACTION = "agent_guardrails_check_input"
OUTPUT_ACTION = "agent_guardrails_check_output"
INPUT_FLOW = "agent guardrails input"
OUTPUT_FLOW = "agent guardrails output"

COLANG = f"""
define bot inform guardrails refusal
  "I can't help with that request."

define flow {INPUT_FLOW}
  $guardrails = execute {INPUT_ACTION}
  if not $guardrails.allowed
    bot inform guardrails refusal
    stop
  $user_message = $guardrails.text

define flow {OUTPUT_FLOW}
  $guardrails = execute {OUTPUT_ACTION}
  if not $guardrails.allowed
    bot inform guardrails refusal
    stop
  $bot_message = $guardrails.text
"""


@dataclass(slots=True)
class NeMoBridge:
    config: Any  # nemoguardrails.RailsConfig
    engine: GuardrailEngine
    agent_id: str
    profile: str
    _simulation: ModelFactory | None = None
    _model_override: str | None = None

    def create_rails(self, *, llm: Any = None) -> Any:
        """Build native NeMo rails with the SDK's input and output checks."""
        from nemoguardrails import Guardrails

        from agent_guardrails.policies.adapters.nemo import build_packaged_model

        owned_model = (
            build_packaged_model(self.config, self._simulation, self._model_override)
            if llm is None
            else None
        )

        class _PrivateRails(Guardrails):
            def check(self, *args: Any, **kwargs: Any) -> Any:
                with private_nemo_logging():
                    return super().check(*args, **kwargs)

            def generate(self, *args: Any, **kwargs: Any) -> Any:
                with private_nemo_logging():
                    return super().generate(*args, **kwargs)

            async def check_async(self, *args: Any, **kwargs: Any) -> Any:
                with private_nemo_logging():
                    return await super().check_async(*args, **kwargs)

            async def generate_async(self, *args: Any, **kwargs: Any) -> Any:
                with private_nemo_logging():
                    return await super().generate_async(*args, **kwargs)

            def stream_async(self, *args: Any, **kwargs: Any) -> Never:
                raise GuardrailConfigurationError(
                    "The SDK bridge checks complete output. Use generate_async for responses."
                )

            async def shutdown(self) -> None:
                try:
                    await super().shutdown()
                finally:
                    if owned_model is not None:
                        await owned_model.close()

        with private_nemo_logging():
            rails = _PrivateRails(self.config, llm=owned_model or llm, use_iorails=False)
        self.register(rails)
        return rails

    def register(self, rails: Any) -> None:
        """Register the bridge's actions on a ``Guardrails`` or ``LLMRails``."""
        rails.register_action(self.check_input, name=INPUT_ACTION)
        rails.register_action(self.check_output, name=OUTPUT_ACTION)

    async def check_input(self, context: dict[str, Any] | None = None) -> dict[str, Any]:
        text = str((context or {}).get("user_message") or "")
        decision = await self.engine.check_input(text, self._context())
        return _result(decision)

    async def check_output(self, context: dict[str, Any] | None = None) -> dict[str, Any]:
        """Check the bot message. Profiles that require citations need the app
        to pass ``cited_evidence_ids`` and ``available_evidence_ids`` as NeMo
        context variables; without them the grounding check blocks."""
        context = context or {}
        text = str(context.get("bot_message") or "")
        decision = await self.engine.check_output(
            text=text,
            cited_evidence_ids=_id_list(context.get("cited_evidence_ids")),
            available_evidence_ids=_id_list(context.get("available_evidence_ids")),
            context=self._context(),
        )
        return _result(decision)

    async def close(self) -> None:
        await self.engine.close()

    def _context(self) -> GuardrailContext:
        return GuardrailContext(agent_id=self.agent_id, profile=self.profile)


async def build_nemo_bridge(
    *paths: str | Path,
    profile: str,
    agent_id: str,
    providers: ProviderRegistry | None = None,
    telemetry: TelemetrySink | None = None,
) -> NeMoBridge:
    """Build the NeMo config and actions for a NeMo-native agent."""
    from nemoguardrails import RailsConfig

    from agent_guardrails.policies.adapters.nemo import (
        PACKAGED_NEMO_CONFIG,
        _load_config,
        _resolve_config_path,
    )
    from agent_guardrails.policies.adapters.nemo_bedrock import register_bedrock_provider

    paths = await asyncio.to_thread(with_packaged_base, *paths)
    resolved = resolve_profile(await asyncio.to_thread(load_configs, *paths), profile)
    if resolved.scope is None:
        raise GuardrailConfigurationError("The NeMo bridge requires an agent scope.")
    engine = GuardrailEngine._from_profile(
        resolved, baseline_enforced=True, providers=providers, telemetry=telemetry
    )
    register_bedrock_provider()
    config = await asyncio.to_thread(
        _load_config,
        RailsConfig,
        _resolve_config_path(PACKAGED_NEMO_CONFIG),
        {"agent_scope": resolved.scope},
        extra_colang=COLANG,
        first_flows={"input": [INPUT_FLOW], "output": [OUTPUT_FLOW]},
    )
    config.rails.input.flows = [INPUT_FLOW]
    config.rails.output.flows = [OUTPUT_FLOW]
    return NeMoBridge(
        config=config,
        engine=engine,
        agent_id=agent_id,
        profile=profile,
        _simulation=current_simulation(),
        _model_override=os.getenv("GUARDRAILS_BEDROCK_MODEL") or None,
    )


def _id_list(value: Any) -> list[str]:
    if isinstance(value, list | tuple) and all(isinstance(item, str) for item in value):
        return list(dict.fromkeys(value))
    return []


def _result(decision: GuardrailDecision) -> dict[str, Any]:
    return {
        "allowed": decision.allowed,
        "action": decision.action.value,
        "baseline_enforced": decision.baseline_enforced,
        "reason_code": decision.reason_code,
        "message": decision.safe_message,
        "text": getattr(decision.payload, "text", "") if decision.allowed else "",
    }
