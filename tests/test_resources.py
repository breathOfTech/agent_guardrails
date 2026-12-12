from agent_guardrails.resources import default_config_path
from demo_rca.evals import DEFAULT_CASES


def test_packaged_resources_exist() -> None:
    assert default_config_path().is_file()
    assert DEFAULT_CASES.is_file()
