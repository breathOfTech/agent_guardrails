import pytest

from agent_guardrails.providers.ollama import OllamaSemanticJudge


def test_ollama_defaults_to_loopback() -> None:
    judge = OllamaSemanticJudge(model="llama3.2:3b")
    assert judge.base_url == "http://127.0.0.1:11434"


def test_remote_http_endpoint_is_rejected() -> None:
    with pytest.raises(ValueError, match="allow_remote"):
        OllamaSemanticJudge(model="demo", base_url="http://example.com:11434")


def test_remote_https_requires_explicit_opt_in() -> None:
    judge = OllamaSemanticJudge(
        model="demo",
        base_url="https://models.example.com",
        allow_remote=True,
        allowed_hosts=frozenset({"models.example.com"}),
    )
    assert judge.allow_remote is True


def test_ollama_rejects_base_url_path() -> None:
    with pytest.raises(ValueError, match="must not contain a path"):
        OllamaSemanticJudge(
            model="demo",
            base_url="https://models.example.com/ollama",
            allow_remote=True,
            allowed_hosts=frozenset({"models.example.com"}),
        )
