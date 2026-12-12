import logging
from pathlib import Path

import pytest

from agent_guardrails import (
    GuardrailAction,
    GuardrailBackendError,
    GuardrailConfigurationError,
    GuardrailContext,
    GuardrailEngine,
    ToolApproval,
    ToolCall,
)
from agent_guardrails.policies.adapters import nemo
from agent_guardrails.policies.adapters._nemo_runtime import private_nemo_logging
from agent_guardrails.policy import PolicyRegistry
from demo_rca.graph import AGENT_CONFIG_PATH
from demo_rca.offline import use_stub_nemo_model

CONTEXT = GuardrailContext(agent_id="test")


def _profile(path: Path, body: str) -> Path:
    file = path / "agent.yaml"
    file.write_text(
        'version: "1.0"\nprofiles:\n  agent:\n    extends: [base]\n'
        "    scope: Read-only project support.\n" + body,
        encoding="utf-8",
    )
    return file


def test_standard_constructor_rejects_standalone_policy(tmp_path: Path) -> None:
    path = tmp_path / "standalone.yaml"
    path.write_text('version: "1.0"\nprofiles:\n  standalone: {}\n', encoding="utf-8")
    with pytest.raises(GuardrailConfigurationError, match="must extend base"):
        GuardrailEngine.from_yaml(path, profile="standalone")


def test_custom_registries_cannot_replace_builtin_factories() -> None:
    registry = PolicyRegistry()

    def invalid_factory(*args):
        pytest.fail("the reserved factory was invoked")

    registry.register("nemo_rail", invalid_factory)
    with pytest.raises(GuardrailConfigurationError, match="already registered"):
        GuardrailEngine.for_agent(
            AGENT_CONFIG_PATH, profile="rca-readonly", policy_registry=registry
        )


def test_agent_yaml_cannot_select_a_nemo_config_directory(tmp_path: Path) -> None:
    path = _profile(
        tmp_path,
        "    stages:\n"
        "      input:\n"
        "        - id: added_rail\n"
        "          implementation: nemo_rail\n"
        f"          settings: {{config_path: {tmp_path / 'other'}}}\n",
    )
    with pytest.raises(GuardrailConfigurationError, match="must use the packaged rails"):
        GuardrailEngine.for_agent(path, profile="agent")


def test_engine_checks_required_dependencies_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nemo, "find_spec", lambda _: None)
    with pytest.raises(GuardrailConfigurationError, match="nemo-bedrock"):
        GuardrailEngine.for_agent(AGENT_CONFIG_PATH, profile="rca-readonly")


def test_invalid_bedrock_limits_are_detected_on_engine_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nemo, "current_simulation", lambda: None)
    monkeypatch.setenv("GUARDRAILS_BEDROCK_REGION", "us-east-1")
    monkeypatch.setenv("GUARDRAILS_BEDROCK_MAX_CONCURRENT", "0")
    with pytest.raises(GuardrailBackendError, match="admission settings are invalid") as error:
        GuardrailEngine.for_agent(AGENT_CONFIG_PATH, profile="rca-readonly")
    assert error.value.failure_class == "config"


def test_declared_tools_need_enforced_schema_and_risk(tmp_path: Path) -> None:
    config = _profile(tmp_path, "    tools: [lookup]\n")
    with pytest.raises(GuardrailConfigurationError, match="enforced schema and risk"):
        GuardrailEngine.for_agent(config, profile="agent")


@pytest.mark.asyncio
async def test_backend_error_survives_nemo_action_handling() -> None:
    def unavailable(_prompt: str) -> bool:
        raise GuardrailBackendError("throttled")

    with use_stub_nemo_model(unavailable):
        async with GuardrailEngine.for_agent(AGENT_CONFIG_PATH, profile="rca-readonly") as engine:
            decision = await engine.check_input("Why did build 123 fail?", CONTEXT)
    assert decision.action == GuardrailAction.BLOCK
    assert decision.reason_code == "POLICY_EXECUTION_FAILED"
    assert decision.traces[-1].failure_class == "throttled"


@pytest.mark.asyncio
async def test_decision_records_agent_policy_version_and_digest(tmp_path: Path) -> None:
    path = _profile(tmp_path, '    policy_version: "agent-v1"\n')
    async with GuardrailEngine.for_agent(path, profile="agent") as engine:
        first = await engine.check_input("Project status", CONTEXT)
    path.write_text(path.read_text().replace("agent-v1", "agent-v2"), encoding="utf-8")
    async with GuardrailEngine.for_agent(path, profile="agent") as engine:
        second = await engine.check_input("Project status", CONTEXT)
    assert first.policy_version == "agent-v1"
    assert second.policy_version == "agent-v2"
    assert first.base_policy_version == second.base_policy_version
    assert first.library_version
    assert first.config_digest and first.config_digest != second.config_digest


@pytest.mark.asyncio
async def test_ne_mo_content_is_excluded_from_host_logs(caplog: pytest.LogCaptureFixture) -> None:
    async with GuardrailEngine.for_agent(AGENT_CONFIG_PATH, profile="rca-readonly") as engine:
        with caplog.at_level("INFO"):
            decision = await engine.check_input(
                "Why did build 123 fail? Internal maintenance note alpha.", CONTEXT
            )
    assert decision.allowed
    assert "Internal maintenance note alpha." not in caplog.text


@pytest.mark.asyncio
async def test_review_tools_can_be_selected_and_approved_for_one_exact_call(tmp_path: Path) -> None:
    config = _profile(
        tmp_path,
        """    tools: [look_up, request_change]
    stages:
      tool_call:
        - id: schema
          implementation: tool_schema
          settings:
            schemas:
              look_up: &namespace_schema
                type: object
                additionalProperties: false
                properties:
                  namespace: {type: string}
                required: [namespace]
              request_change: *namespace_schema
        - id: risk
          implementation: tool_risk
          settings:
            risks: {look_up: low, request_change: high}
""",
    )
    candidates = ["look_up", "request_change", "unknown"]
    call = ToolCall(call_id="call-1", name="request_change", arguments={"namespace": "one"})
    approval = ToolApproval.for_call(call)
    approved_context = CONTEXT.model_copy(update={"tool_approvals": [approval]})
    async with GuardrailEngine.for_agent(config, profile="agent") as engine:
        assert engine.select_tools(candidates) == ["look_up"]
        assert engine.select_tools(candidates, include_review=True) == ["look_up", "request_change"]
        pending = await engine.check_tool_call(call, CONTEXT)
        assert pending.action == GuardrailAction.BLOCK
        assert pending.reason_code == "TOOL_APPROVAL_REQUIRED"
        assert (await engine.check_tool_call(call, approved_context)).allowed
        changed = call.model_copy(update={"arguments": {"namespace": "two"}})
        assert (
            await engine.check_tool_call(changed, approved_context)
        ).action == GuardrailAction.BLOCK


def test_upstream_log_filter_is_scoped_to_guardrail_requests(
    caplog: pytest.LogCaptureFixture,
) -> None:
    logger = logging.getLogger("anthropic._base_client")
    with caplog.at_level(logging.DEBUG):
        with private_nemo_logging():
            logger.debug("private transport payload")
            logging.getLogger("agent_guardrails").debug("safe SDK diagnostic")
        logger.debug("transport log outside protected scope")
    assert "private transport payload" not in caplog.text
    assert "safe SDK diagnostic" in caplog.text
    assert "transport log outside protected scope" in caplog.text
