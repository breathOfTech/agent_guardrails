import pytest

from agent_guardrails.providers.http import HttpDecisionJudge


def test_http_decision_service_allows_loopback() -> None:
    judge = HttpDecisionJudge(
        endpoint="http://127.0.0.1:9090/v1/decide",
        allowed_hosts=frozenset(),
    )
    assert judge.endpoint == "http://127.0.0.1:9090"


def test_remote_decision_service_requires_https() -> None:
    with pytest.raises(ValueError, match="HTTPS"):
        HttpDecisionJudge(
            endpoint="http://judge.example.com/v1/decide",
            allowed_hosts=frozenset({"judge.example.com"}),
        )


def test_remote_decision_service_requires_allowlist() -> None:
    with pytest.raises(ValueError, match="allowlist"):
        HttpDecisionJudge(
            endpoint="https://judge.example.com/v1/decide",
            allowed_hosts=frozenset(),
        )


def test_decision_service_rejects_network_path_reference() -> None:
    with pytest.raises(ValueError, match="path"):
        HttpDecisionJudge(
            endpoint="https://judge.example.com//other.example/path",
            allowed_hosts=frozenset({"judge.example.com"}),
        )


@pytest.mark.asyncio
async def test_decision_service_caps_response_size() -> None:
    import httpx

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "application/json"},
            content=b"{" + b'"padding":"' + (b"x" * 512) + b'"}',
            request=request,
        )

    judge = HttpDecisionJudge(
        endpoint="http://127.0.0.1:9090/v1/decide",
        allowed_hosts=frozenset(),
        max_response_bytes=128,
    )
    judge._client = httpx.AsyncClient(
        base_url=judge.endpoint,
        transport=httpx.MockTransport(handler),
        trust_env=False,
    )
    from agent_guardrails import GuardrailContext

    with pytest.raises(ValueError, match="exceeds"):
        await judge.judge(
            policy_id="test.policy",
            policy_instruction="Classify safely.",
            content="hello",
            context=GuardrailContext(agent_id="test"),
        )
    await judge.close()
