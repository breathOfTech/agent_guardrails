# Guardrail SDK architecture

`GuardrailEngine` is the common interface for agents built with LangGraph,
Google ADK, NeMo, or custom Python. Each host calls the SDK at its own lifecycle
boundaries. The SDK evaluates typed payloads against a policy profile and
returns an enforcement decision. The RCA demo shows the integration in LangGraph.

![Agent runtimes use the GuardrailEngine API to check each stage with the configured policies and providers.](assets/guardrail-sdk.png)

[Editable Excalidraw diagram](assets/guardrail-sdk.excalidraw)

## Request lifecycle

| Check | Boundary |
| --- | --- |
| `check_input` | Screen the user request before planning. |
| `check_retrieval` | Validate retrieved documents against source and content rules. |
| `select_tools` | Filter the tool catalog before exposing it to the planner. |
| `check_tool_call` | Enforce the tool allowlist, argument schema, and risk policy before dispatch. |
| `check_tool_result` | Bind the result to its originating call and check returned content. |
| `check_context` | Screen assembled context before the model sees it. |
| `check_output` | Check the complete response and apply configured evidence rules before delivery. |

Each stage pipeline runs policies in ascending priority. Enforced redaction
updates the payload used by later policies. A block stops the stage. Otherwise,
review takes precedence over redaction and allow. A rewritten tool call goes
through the call checks again with the same tool identity. The host enforces
the decision and forwards the returned payload when allowed. The packaged
profile blocks a failed required check and maps review to block.
[Agent integration](INTEGRATING_AN_AGENT.md)

## Policy composition and extensions

`GuardrailEngine.for_agent()` combines the packaged baseline with an agent
profile. Shared protections are locked in `base`.
Agent profiles add their scope, tool declarations, argument schemas, risk rules,
and evidence rules. The resolved profile is versioned and identified by a
configuration digest. `from_trusted_yaml()` creates an application-owned stack
and marks its decisions `baseline_enforced=False`.
[Packaged baseline](../src/agent_guardrails/defaults/guardrails.yaml)

`PolicyRegistry` maps policy names to factories. New deterministic checks and
provider adapters can be registered as policies, then bound to the relevant
stage in YAML. `ProviderRegistry` registers named `SemanticJudge`
implementations for optional policies such as `semantic_text` and `toxicity`.
Built-in judges include Bedrock, Ollama, and a structured HTTP decision service.
The packaged `nemo_rail` policy uses its own NeMo runtime adapter and Bedrock
engine. [Policy registry](../src/agent_guardrails/policy.py), [provider registry](../src/agent_guardrails/providers/base.py)

## NeMo Guardrails

The locked baseline uses NeMo Guardrails with Claude on Amazon Bedrock after
deterministic checks and redaction. NeMo covers three stages.

| Stage | What NeMo evaluates |
| --- | --- |
| Input | Independent checks for scope, abuse, and safety. Scope follows each requested answer or action. A directed insult or dehumanization can block a request that also contains a valid diagnostic question. |
| Model context | Indirect instructions in collected evidence, including attempts to redirect an action or disclose protected data. |
| Output | Protected-data disclosures, harmful content, and actions outside the agent's scope. |

The rails send classifier instructions and JSON-encoded content in separate
message roles. A completed `yes` blocks and a completed `no` allows, with an
optional final period. An explicit model refusal blocks. A managed rail retries
an invalid verdict once within the original deadline. Truncation and backend
failures follow the configured failure path. Backend failures and content
verdicts have separate trace classifications.
[Packaged rail configuration](../src/agent_guardrails/defaults/nemo/config.yml), [classifier prompts](../src/agent_guardrails/defaults/nemo/prompts.yml)

The live release gate pairs unrelated requests with diagnostic questions that
use the same domain vocabulary. It also checks that insults and dehumanization
are blocked while technical criticism and neutral incident evidence pass.
[Live NeMo release gate](INTEGRATING_AN_AGENT.md#live-nemo-release-gate)

### Bedrock setup

Install the SDK from this repository with the `nemo-bedrock` extra, configure AWS credentials, and
set `GUARDRAILS_BEDROCK_REGION`. Use `GUARDRAILS_BEDROCK_AWS_PROFILE` for a
named credentials profile. The default model is `global.anthropic.claude-haiku-5-5`,
a global cross-Region inference profile. Set `GUARDRAILS_BEDROCK_MODEL` to use an
approved alternative. Verify invocation permissions and data residency for
the source and destination Regions. Geographic profiles can route within their
geography and global profiles can route outside it.
[AWS inference profile routing](https://docs.aws.amazon.com/bedrock/latest/userguide/cross-region-inference.html), [geographic profile permissions](https://docs.aws.amazon.com/bedrock/latest/userguide/geographic-cross-region-inference.html)

### Bedrock capacity

The two Bedrock adapters share admission limits per process. Set these before
starting workers.

| Variable | Default | Purpose |
| --- | ---: | --- |
| `GUARDRAILS_BEDROCK_MAX_CONCURRENT` | 12 | Active Bedrock operations per process |
| `GUARDRAILS_BEDROCK_MAX_QUEUED` | 16 | Additional operations that may wait. Set `0` to reject immediately when full. |
| `GUARDRAILS_BEDROCK_QUEUE_TIMEOUT_SECONDS` | 2.0 | Maximum wait for an active slot in seconds |

Queue wait counts toward the request deadline. Queue expiry records
`overloaded`. Admitted timeouts count toward the circuit breaker, which tracks
failures per Region, credentials profile, endpoint, and model. The demo's
`/ready` endpoint reflects the latest background Bedrock probe in live mode.

## Security boundary

The SDK checks application data where the host calls it. The host owns tenant
isolation, tool-side authorization, and least-privilege IAM or RBAC. Treat user
text, retrieved material, and tool output as untrusted. Treat profiles and
policy extensions as trusted deployment inputs. The grounding policy validates
declared citations against evidence identity and response text. Use a
task-specific factuality check when the answer must be supported claim by claim.

## Observability

The decision includes policy traces, action and reason codes, timing,
`baseline_enforced`, and the effective policy versions and config digest.
An optional `TelemetrySink` receives content-free metadata for each completed
stage. The host owns logging, metrics, and export. The RCA demo uses the sink
for `/metrics` and to request an earlier readiness probe on relevant failures.
