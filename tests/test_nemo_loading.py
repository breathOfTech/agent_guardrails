import asyncio
import sys
import types
from pathlib import Path

import pytest

from agent_guardrails.policies.adapters.nemo import NeMoRailPolicy, NeMoSettings


@pytest.fixture
def fake_nemo(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Install a stand-in nemoguardrails package whose load is slow."""
    calls = {"loads": 0}

    class RailsConfig:
        @staticmethod
        def from_path(path: str) -> object:
            calls["loads"] += 1
            return object()

    class Guardrails:
        def __init__(self, config: object, **kwargs: object) -> None:
            pass

        async def startup(self) -> None:
            await asyncio.sleep(0.2)

        async def shutdown(self) -> None:
            pass

    root = types.ModuleType("nemoguardrails")
    root.Guardrails = Guardrails  # type: ignore[attr-defined]
    root.RailsConfig = RailsConfig  # type: ignore[attr-defined]
    options = types.ModuleType("nemoguardrails.rails.llm.options")
    options.RailStatus = object  # type: ignore[attr-defined]
    options.RailType = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "nemoguardrails", root)
    monkeypatch.setitem(sys.modules, "nemoguardrails.rails", types.ModuleType("x"))
    monkeypatch.setitem(sys.modules, "nemoguardrails.rails.llm", types.ModuleType("x"))
    monkeypatch.setitem(sys.modules, "nemoguardrails.rails.llm.options", options)
    registered: dict[str, object] = {}
    providers = types.ModuleType("nemoguardrails.llm.providers")
    providers.get_provider_names = lambda: list(registered)  # type: ignore[attr-defined]
    providers.register_provider = registered.__setitem__  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "nemoguardrails.llm", types.ModuleType("x"))
    monkeypatch.setitem(sys.modules, "nemoguardrails.llm.providers", providers)
    return calls


@pytest.mark.asyncio
async def test_slow_first_load_is_shared_not_restarted(
    fake_nemo: dict[str, int], tmp_path: Path
) -> None:
    policy = NeMoRailPolicy("nemo", NeMoSettings(config_path=str(tmp_path)))
    # Per-request timeouts shorter than the load cancel the waiter, not the load.
    for _ in range(3):
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(policy._instance(), timeout=0.05)
    rails, _, _ = await policy._instance()
    assert rails is not None
    assert fake_nemo["loads"] == 1
    await policy.close()
