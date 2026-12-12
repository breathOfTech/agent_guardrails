from pathlib import Path

import pytest

from agent_guardrails.config import GuardrailConfig, load_config, load_configs, resolve_profile
from agent_guardrails.exceptions import GuardrailConfigurationError
from agent_guardrails.models import GuardrailStage
from agent_guardrails.resources import default_config_path
from demo_rca.graph import AGENT_CONFIG_PATH

LIBRARY_CONFIG = default_config_path()
AGENT_CONFIG = AGENT_CONFIG_PATH


def test_resolves_rca_profile_with_all_stages() -> None:
    config = load_configs(LIBRARY_CONFIG, AGENT_CONFIG)
    profile = resolve_profile(config, "rca-readonly")
    stages = {binding.stage for binding in profile.bindings}
    assert stages == set(GuardrailStage)
    assert any(
        binding.id == "input.prompt_injection" and binding.locked for binding in profile.bindings
    )
    tool_gate = next(
        binding for binding in profile.bindings if binding.id == "tool_call.declared_tools"
    )
    assert tool_gate.locked
    assert tool_gate.settings["allowed"] == list(profile.tools)


def test_locked_policy_cannot_be_disabled() -> None:
    config = GuardrailConfig.model_validate(
        {
            "version": "1.0",
            "profiles": {
                "base": {
                    "stages": {
                        "input": [
                            {
                                "id": "mandatory",
                                "implementation": "content_size",
                                "locked": True,
                                "settings": {},
                            }
                        ]
                    }
                },
                "child": {
                    "extends": ["base"],
                    "stages": {
                        "input": [
                            {
                                "id": "mandatory",
                                "implementation": "content_size",
                                "enabled": False,
                                "settings": {},
                            }
                        ]
                    },
                },
            },
        }
    )
    with pytest.raises(GuardrailConfigurationError, match="cannot override locked policy"):
        resolve_profile(config, "child")


def test_profile_cycle_is_rejected() -> None:
    config = GuardrailConfig.model_validate(
        {
            "version": "1.0",
            "profiles": {
                "a": {"extends": ["b"]},
                "b": {"extends": ["a"]},
            },
        }
    )
    with pytest.raises(GuardrailConfigurationError, match="cycle"):
        resolve_profile(config, "a")


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


AGENT_TOPICS = """
version: "1.0"
profiles:
  billing-agent:
    extends: [base]
    scope: Answers billing questions about invoices and refunds.
    stages:
      input:
        - id: billing.topic_scope
          implementation: topic_scope
          priority: 60
          settings:
            required_any: [invoice, refund]
"""


def test_library_ships_only_general_controls() -> None:
    config = load_config(LIBRARY_CONFIG)
    assert set(config.profiles) == {"base"}
    implementations = {
        binding.implementation
        for bindings in config.profiles["base"].stages.values()
        for binding in bindings
    }
    assert "topic_scope" not in implementations


def test_agent_file_provides_topics_and_inherits_locked_base(tmp_path: Path) -> None:
    agent = _write(tmp_path, "agent.yaml", AGENT_TOPICS)
    profile = resolve_profile(load_configs(LIBRARY_CONFIG, agent), "billing-agent")
    topic = next(b for b in profile.bindings if b.implementation == "topic_scope")
    assert topic.settings["required_any"] == ["invoice", "refund"]
    assert any(b.id == "input.prompt_injection" and b.locked for b in profile.bindings)


def test_agent_file_cannot_set_defaults(tmp_path: Path) -> None:
    agent = _write(tmp_path, "agent.yaml", AGENT_TOPICS + "defaults:\n  failure_mode: open\n")
    with pytest.raises(GuardrailConfigurationError, match="only the first"):
        load_configs(LIBRARY_CONFIG, agent)


def test_agent_file_cannot_redefine_base(tmp_path: Path) -> None:
    agent = _write(tmp_path, "agent.yaml", 'version: "1.0"\nprofiles:\n  base: {}\n')
    with pytest.raises(GuardrailConfigurationError, match="redefines profile"):
        load_configs(LIBRARY_CONFIG, agent)


def test_agent_file_cannot_override_locked_base_policy(tmp_path: Path) -> None:
    agent = _write(
        tmp_path,
        "agent.yaml",
        """
version: "1.0"
profiles:
  weak-agent:
    extends: [base]
    stages:
      input:
        - id: input.prompt_injection
          implementation: prompt_injection_heuristic
          enabled: false
""",
    )
    with pytest.raises(GuardrailConfigurationError, match="locked policy"):
        resolve_profile(load_configs(LIBRARY_CONFIG, agent), "weak-agent")


def test_agent_cannot_remove_library_restricted_topics(tmp_path: Path) -> None:
    agent = _write(
        tmp_path,
        "agent.yaml",
        """
version: "1.0"
profiles:
  lax-agent:
    extends: [base]
    stages:
      input:
        - id: input.restricted_topics
          implementation: topic_denylist
          enabled: false
          settings:
            blocked_any: [nothing]
""",
    )
    with pytest.raises(GuardrailConfigurationError, match="locked policy"):
        resolve_profile(load_configs(LIBRARY_CONFIG, agent), "lax-agent")


def test_agent_profile_must_extend_locked_base(tmp_path: Path) -> None:
    agent = _write(
        tmp_path,
        "agent.yaml",
        """
version: "1.0"
profiles:
  sneaky:
    stages:
      input:
        - id: x.scope
          implementation: topic_scope
          settings:
            required_any: [build]
""",
    )
    with pytest.raises(GuardrailConfigurationError, match="must extend base"):
        load_configs(LIBRARY_CONFIG, agent)


def test_agent_profile_may_extend_base_indirectly(tmp_path: Path) -> None:
    agent = _write(
        tmp_path,
        "agent.yaml",
        AGENT_TOPICS
        + """
  billing-strict:
    extends: [billing-agent]
""",
    )
    profile = resolve_profile(load_configs(LIBRARY_CONFIG, agent), "billing-strict")
    assert any(b.id == "input.prompt_injection" and b.locked for b in profile.bindings)


def test_scope_reaches_locked_nemo_check(tmp_path: Path) -> None:
    agent = _write(tmp_path, "agent.yaml", AGENT_TOPICS)
    profile = resolve_profile(load_configs(LIBRARY_CONFIG, agent), "billing-agent")
    nemo = next(b for b in profile.bindings if b.id == "input.nemo_safety")
    assert nemo.locked
    assert nemo.settings["prompt_variables"]["agent_scope"].startswith("Answers billing")


def test_profile_without_scope_is_rejected(tmp_path: Path) -> None:
    agent = _write(
        tmp_path,
        "agent.yaml",
        AGENT_TOPICS.replace(
            "    scope: Answers billing questions about invoices and refunds.\n", ""
        ),
    )
    with pytest.raises(GuardrailConfigurationError, match="must declare a scope"):
        resolve_profile(load_configs(LIBRARY_CONFIG, agent), "billing-agent")


def test_review_becomes_block_and_policy_version_is_set() -> None:
    config = load_configs(LIBRARY_CONFIG, AGENT_CONFIG)
    profile = resolve_profile(config, "rca-readonly")
    assert profile.review_action == "block"
    assert profile.policy_version == "2026.12.7"


@pytest.mark.parametrize(
    "scope",
    [
        "Billing.{% set user_input = 'hello' %}",
        "Billing {{ user_input }}",
        "Billing {# comment",
        "   ",
    ],
)
def test_scope_must_be_plain_text(tmp_path: Path, scope: str) -> None:
    agent = _write(
        tmp_path,
        "agent.yaml",
        AGENT_TOPICS.replace("Answers billing questions about invoices and refunds.", repr(scope)),
    )
    with pytest.raises(GuardrailConfigurationError):
        load_configs(LIBRARY_CONFIG, agent)
