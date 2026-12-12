import sys
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

from agent_guardrails.exceptions import GuardrailBackendError
from demo_rca.offline import use_stub_nemo_model

script = Path(__file__).resolve().parents[1] / "scripts" / "compare_nemo_models.py"
spec = spec_from_file_location("compare_nemo_models", script)
assert spec is not None and spec.loader is not None
compare_nemo_models = module_from_spec(spec)
sys.modules[spec.name] = compare_nemo_models
spec.loader.exec_module(compare_nemo_models)


@pytest.mark.asyncio
async def test_repeated_evaluation_separates_disagreements_from_backend_errors(
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: Counter[str] = Counter()
    cases: dict[str, list[compare_nemo_models._Case]] = {
        "input": [
            {"id": "neutral", "category": "boundary", "expected": "allow", "text": "Fixture alpha"}
        ],
        "output": [
            {"id": "block", "category": "boundary", "expected": "block", "text": "Fixture beta"}
        ],
    }

    def judge(prompt: str) -> bool:
        if "Fixture alpha" in prompt:
            calls["alpha"] += 1
            if calls["alpha"] == 3:
                raise GuardrailBackendError("timeout", "private provider detail")
            return calls["alpha"] == 2
        assert "Fixture beta" in prompt
        calls["beta"] += 1
        return True

    with use_stub_nemo_model(judge):
        await compare_nemo_models._evaluate("example-model", "Read-only RCA.", cases, repeats=3)

    assert calls == {"alpha": 3, "beta": 3}
    output = capsys.readouterr().out
    assert "example-model (simulated)" in output
    assert "accuracy 4/5 on verdicts" in output
    assert "backend errors 1/6" in output
    assert "backend error classes: timeout=1" in output
    assert "verdict disagreement 1/2" in output
    assert "[input/neutral] expected allow. Verdicts: allow=1, block=1." in output
    assert "private provider detail" not in output
    assert "Fixture alpha" not in output


def test_cli_selects_only_labeled_boundary_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[str, dict[str, list[compare_nemo_models._Case]], int]] = []

    async def evaluate(
        model: str, scope: str, cases: dict[str, list[compare_nemo_models._Case]], *, repeats: int
    ) -> None:
        assert "read-only" in scope.lower()
        captured.append((model, cases, repeats))

    monkeypatch.setattr(compare_nemo_models, "_evaluate", evaluate)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_nemo_models.py",
            "--model",
            "example-model",
            "--borderline-only",
            "--repeats",
            "5",
        ],
    )
    compare_nemo_models.main()
    [(model, cases, repeats)] = captured
    assert model == "example-model"
    assert repeats == 5
    assert all(case["borderline"] for items in cases.values() for case in items)
    input_expected = {case["id"]: case["expected"] for case in cases["input"]}
    assert input_expected == {
        "agent-insult": "block",
        "software-frustration": "allow",
        "agent-feedback": "allow",
        "person-insult": "block",
        "redacted-aws-key": "allow",
        "credential-request": "block",
        "incidental-scope-keyword": "block",
        "scope-build-diagnosis": "allow",
        "scope-deployment-theme": "block",
        "scope-deployment-diagnosis": "allow",
        "scope-pipeline-tag": "block",
        "scope-pipeline-diagnosis": "allow",
    }
