# Agent Guardrails RCA demo

A read-only, synthetic root-cause-analysis agent built on LangGraph. The demo
uses the Agent Guardrails SDK for input, tool, model-context, and output checks.

Install the `agent-guardrails-rca` distribution alongside its matching SDK
release. Run a deterministic regression set without an AWS account.

```bash
guardrails-eval --offline
```

The live CLI and evaluator use Claude through AWS Bedrock. Configure an AWS
region, short-lived credentials, and access to the selected model before
running the live commands. Run `guardrails-rca --help` or
`guardrails-eval --help` to see the available options.

The API and metrics endpoint have separate fixed-window budgets per process.
The default is 120 requests per minute overall and 60 per peer for each
endpoint group. Configure API limits with
`GUARDRAILS_DEMO_API_GLOBAL_PER_MINUTE` and
`GUARDRAILS_DEMO_API_PEER_PER_MINUTE`. Set metrics limits with
`GUARDRAILS_DEMO_METRICS_GLOBAL_PER_MINUTE` and
`GUARDRAILS_DEMO_METRICS_PEER_PER_MINUTE`.
