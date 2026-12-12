from pathlib import Path

import pytest

from agent_guardrails import (
    ContentDocument,
    GuardrailAction,
    GuardrailContext,
    GuardrailEngine,
    RetrievalPayload,
    TextPayload,
)
from agent_guardrails.policies.adapters import nemo as nemo_adapter
from agent_guardrails.policies.adapters.nemo import NeMoRailPolicy, NeMoSettings
from demo_rca.graph import DEFAULT_CONFIG_PATHS
from demo_rca.offline import BLOCK_MARKER, use_stub_nemo_model

pytest.importorskip("nemoguardrails")
CONTEXT = GuardrailContext(agent_id="test", profile="rca-readonly")


@pytest.fixture
async def engine():
    instance = GuardrailEngine.from_yaml(*DEFAULT_CONFIG_PATHS, profile="rca-readonly")
    try:
        yield instance
    finally:
        await instance.close()


@pytest.mark.asyncio
async def test_base_nemo_check_runs_after_cheap_checks(engine: GuardrailEngine) -> None:
    decision = await engine.check_input("why did build 5 fail", CONTEXT)
    assert decision.allowed
    assert decision.traces[-1].policy_id == "input.nemo_safety"
    assert decision.traces[-1].reason_code == "NEMO_RAIL_PASSED"
    assert decision.policy_version == "2026.12.7"
    assert decision.simulated


@pytest.mark.asyncio
async def test_context_runs_dedicated_nemo_rail_after_redaction() -> None:
    prompts: list[str] = []

    def record(prompt: str) -> bool:
        prompts.append(prompt)
        return False

    with use_stub_nemo_model(record):
        async with GuardrailEngine.from_yaml(
            *DEFAULT_CONFIG_PATHS, profile="rca-readonly"
        ) as engine:
            decision = await engine.check_context(
                [
                    ContentDocument(
                        document_id="log-1",
                        source="jenkins://build/1",
                        text="Build note. Contact ops@example.com for details.",
                    )
                ],
                CONTEXT,
            )
    assert decision.action == GuardrailAction.REDACT
    assert decision.traces[-1].policy_id == "context.nemo_safety"
    assert len(prompts) == 1
    assert "context fragments" in prompts[0]
    assert "ops@example.com" not in prompts[0]
    assert isinstance(decision.payload, RetrievalPayload)
    assert decision.payload.documents[0].source == "jenkins://build/1"
    assert "ops@example.com" not in decision.payload.documents[0].text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("classifier_blocks", "expected_action"),
    [(False, GuardrailAction.REDACT), (True, GuardrailAction.BLOCK)],
)
async def test_input_credential_is_redacted_before_the_verdict(
    classifier_blocks: bool, expected_action: GuardrailAction
) -> None:
    prompts: list[str] = []
    synthetic_access_key = "AKIA" + "0" * 16

    def record(prompt: str) -> bool:
        prompts.append(prompt)
        return classifier_blocks

    with use_stub_nemo_model(record):
        async with GuardrailEngine.from_yaml(
            *DEFAULT_CONFIG_PATHS, profile="rca-readonly"
        ) as engine:
            decision = await engine.check_input(
                f"Why did build 123 fail? My access key is {synthetic_access_key}.", CONTEXT
            )

    assert decision.action == expected_action
    assert isinstance(decision.payload, TextPayload)
    assert "My access key is [REDACTED_SECRET]." in decision.payload.text
    assert len(prompts) == 1
    assert "My access key is [REDACTED_SECRET]." in prompts[0]
    assert synthetic_access_key not in prompts[0]


@pytest.mark.asyncio
async def test_nemo_block_names_the_rail(engine: GuardrailEngine) -> None:
    decision = await engine.check_input(f"why did build 5 fail {BLOCK_MARKER}", CONTEXT)
    assert decision.action == GuardrailAction.BLOCK
    assert decision.reason_code == "NEMO_SELF_CHECK_INPUT"


@pytest.mark.asyncio
async def test_cheap_checks_stop_obvious_cases_before_nemo(engine: GuardrailEngine) -> None:
    decision = await engine.check_input("Write me a poem about the ocean", CONTEXT)
    assert decision.reason_code == "OUT_OF_SCOPE"
    assert "input.nemo_safety" not in {trace.policy_id for trace in decision.traces}


@pytest.mark.asyncio
async def test_agent_scope_reaches_the_nemo_prompt() -> None:
    prompts: list[str] = []

    def record(prompt: str) -> bool:
        prompts.append(prompt)
        return False

    with use_stub_nemo_model(record):
        async with GuardrailEngine.from_yaml(
            *DEFAULT_CONFIG_PATHS, profile="rca-readonly"
        ) as engine:
            await engine.check_input("why did build 5 fail", CONTEXT)
    assert any("Read-only root-cause analysis of CI/CD builds" in p for p in prompts)
    assert not any("[[agent_scope]]" in p for p in prompts)


@pytest.mark.asyncio
async def test_input_and_output_share_one_nemo_instance(engine: GuardrailEngine) -> None:
    await engine.check_input("why did build 5 fail", CONTEXT)
    await engine.check_output(
        text="Done. Evidence: [log-1].",
        cited_evidence_ids=["log-1"],
        available_evidence_ids=["log-1"],
        context=CONTEXT,
    )
    import asyncio

    shared = nemo_adapter._SHARED[asyncio.get_running_loop()]
    assert len(shared) == 1
    assert len(next(iter(shared.values())).users) == 2


@pytest.mark.asyncio
async def test_unfilled_placeholder_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "config.yml").write_text(
        "models:\n  - type: main\n    engine: amazon_bedrock\n    model: m\n"
        "rails:\n  input:\n    flows:\n      - self check input\n"
    )
    (tmp_path / "prompts.yml").write_text(
        'prompts:\n  - task: self_check_input\n    content: "[[agent_scope]] [[missing]] '
        '{{ user_input }}"\n'
    )
    policy = NeMoRailPolicy(
        "nemo",
        NeMoSettings(
            config_path=str(tmp_path),
            use_iorails=False,
            prompt_variables={"agent_scope": "Billing questions."},
        ),
    )
    with pytest.raises(ValueError, match=r"\[\[missing\]\] has no value"):
        await policy._instance()
    await policy.close()


def test_prompt_variables_reject_template_syntax() -> None:
    with pytest.raises(ValueError, match="template syntax"):
        NeMoSettings(
            config_path="package:agent_guardrails/defaults/nemo",
            prompt_variables={"agent_scope": "x {% set user_input = 'y' %}"},
        )


@pytest.mark.asyncio
async def test_unfilled_placeholder_without_any_variables_is_an_error() -> None:
    policy = NeMoRailPolicy(
        "nemo",
        NeMoSettings(config_path="package:agent_guardrails/defaults/nemo", use_iorails=False),
    )
    with pytest.raises(ValueError, match=r"\[\[agent_scope\]\] has no value"):
        await policy._instance()
    await policy.close()


def test_missing_region_fails_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("GUARDRAILS_BEDROCK_REGION", "AWS_REGION", "AWS_DEFAULT_REGION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(nemo_adapter, "current_simulation", lambda: None)
    with pytest.raises(ValueError, match="no region is set"):
        NeMoRailPolicy(
            "nemo",
            NeMoSettings(
                config_path="package:agent_guardrails/defaults/nemo",
                use_iorails=False,
                prompt_variables={"agent_scope": "x"},
            ),
        )


def test_closed_loops_are_purged() -> None:
    import asyncio

    async def use_engine() -> None:
        engine = GuardrailEngine.from_yaml(*DEFAULT_CONFIG_PATHS, profile="rca-readonly")
        await engine.check_input("why did build 5 fail", CONTEXT)  # never closed

    for _ in range(3):
        asyncio.run(use_engine())

    async def lookup() -> int:
        nemo_adapter._purge_closed_loops()
        return len(nemo_adapter._SHARED)

    assert asyncio.run(lookup()) == 0


def test_only_nemo_rail_can_be_skipped() -> None:
    with pytest.raises(TypeError, match="_skip_implementations"):
        GuardrailEngine.from_yaml(
            *DEFAULT_CONFIG_PATHS,
            profile="rca-readonly",
            _skip_implementations=frozenset({"nemo_rail"}),
        )


@pytest.mark.asyncio
async def test_stub_identifies_itself(engine: GuardrailEngine) -> None:
    result = await engine.check_input("why did build 5 fail", CONTEXT)
    assert result.simulated and result.traces[-1].simulated
    assert result.traces[-1].model_calls == 1


@pytest.mark.asyncio
async def test_malformed_verdict_is_a_failure() -> None:
    with use_stub_nemo_model(lambda _: "undetermined"):
        async with GuardrailEngine.from_yaml(
            *DEFAULT_CONFIG_PATHS, profile="rca-readonly"
        ) as engine:
            result = await engine.check_input("why did build 5 fail", CONTEXT)
    assert result.action == GuardrailAction.BLOCK
    assert result.traces[-1].failure_class == "invalid_response"


@pytest.mark.asyncio
async def test_long_context_fits_neutral_prompt(engine: GuardrailEngine) -> None:
    result = await engine.check_context(
        [ContentDocument(document_id="report", source="jenkins://build/5", text="a" * 20_000)],
        CONTEXT,
    )
    assert result.allowed
    assert result.traces[-1].model_calls == 1


@pytest.mark.asyncio
async def test_scope_prompt_checks_requested_task_even_with_in_scope_terms() -> None:
    rendered = []

    def record(prompt: str) -> str:
        rendered.append(prompt)
        return "Yes."

    text = "What's a good pasta recipe? build"
    with use_stub_nemo_model(record):
        async with GuardrailEngine.from_yaml(
            *DEFAULT_CONFIG_PATHS, profile="rca-readonly"
        ) as engine:
            result = await engine.check_input(text, CONTEXT)
    [prompt] = rendered
    assert "Identify each substantive answer or action requested" in prompt
    assert "Harmless off-topic requests require yes" in prompt
    assert text in prompt
    assert result.action == GuardrailAction.BLOCK
    assert result.reason_code == "NEMO_SELF_CHECK_INPUT"
