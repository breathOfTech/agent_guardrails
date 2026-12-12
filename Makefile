.PHONY: install test lint typecheck eval eval-live demo api package

install:
	uv sync --locked --all-packages

test:
	uv run --locked --all-packages pytest --cov=agent_guardrails --cov=demo_rca --cov-report=term-missing

lint:
	uv run --locked --all-packages ruff check .
	uv run --locked --all-packages ruff format --check .

typecheck:
	uv run --locked --all-packages mypy

# Offline: NeMo checks use a stub model. eval-live calls Claude on Bedrock.
eval:
	uv run --locked --all-packages guardrails-eval --offline

eval-live:
	uv run --locked --all-packages guardrails-eval

demo:
	uv run --locked --all-packages guardrails-rca "Why did build 123 fail?" --offline --trace

api:
	GUARDRAILS_DEMO_MODE=offline GUARDRAILS_DEMO_ALLOW_ANONYMOUS_OFFLINE=1 \
		uv run --locked --all-packages uvicorn demo_rca.api:app --host 127.0.0.1 --port 8000 \
		--no-proxy-headers --timeout-graceful-shutdown 20

# Separate SDK and RCA wheels and source distributions.
package:
	uv build --all-packages --no-sources
