# Integrating an agent

Use `GuardrailEngine` at the boundaries of your agent, whether it runs on LangGraph, Google ADK, NeMo, or an application-owned loop. The host chooses when to call the SDK and how to handle a block or review. [Architecture and NeMo](ARCHITECTURE.md)

## Configure the agent

Give each agent a policy file. Extend the locked `base` profile and describe the work the agent is allowed to do in `scope`. Declare the tools the agent may use and give each a closed argument schema and a risk level. An empty catalog exposes no tools. This profile enables a single read-only invoice lookup.

```yaml
version: "1.0"
profiles:
  billing:
    extends: [base]
    scope: Answer read-only customer questions about invoices and refunds.
    tools: [lookup_invoice]
    stages:
      tool_call:
        - id: billing.tool_schema
          implementation: tool_schema
          settings:
            schemas:
              lookup_invoice:
                type: object
                properties:
                  invoice_id: {type: string, minLength: 1}
                required: [invoice_id]
                additionalProperties: false
        - id: billing.tool_risk
          implementation: tool_risk
          settings:
            risks: {lookup_invoice: low}
```

Build the engine from trusted deployment configuration with `GuardrailEngine.for_agent("my_agent/guardrails.yaml", profile="billing")`. `from_yaml()` also loads the packaged baseline. Use `from_trusted_yaml()` for an independently governed stack whose owner supplies and reviews the entire policy. Decisions and events report whether the packaged baseline was applied through `baseline_enforced`.

Reuse the engine within the application's async lifecycle. Call `await engine.warmup()` at startup and `await engine.close()` at shutdown. The RCA demo profile shows how to configure retrieval provenance, tool-result binding, and output citations. [RCA policy file](../demo/src/demo_rca/guardrails.yaml)

## Wire the six stages

At each stage, call the corresponding check and use the payload returned by `enforce()`. Allow and redact decisions continue with that payload. A block or review raises an exception before the protected action. Keep required checks fail-closed and stop the protected action when a check fails. Use the same request context throughout the flow and set profile and identity metadata from trusted application state.

In this example, the host supplies the retriever, planner, tool executor, and response generator. Each optional stage runs when the agent uses that capability.

```python
from agent_guardrails import ContentDocument, GuardrailContext, GuardrailEngine

engine = GuardrailEngine.for_agent("my_agent/guardrails.yaml", profile="billing")


async def handle(user_text, request_id, authorized_tools):
    ctx = GuardrailContext(agent_id="billing-agent", profile="billing", request_id=request_id)
    safe_input = engine.enforce(await engine.check_input(user_text, ctx))

    retrieved = await retrieve(safe_input.text)
    sources = engine.enforce(await engine.check_retrieval(retrieved, ctx))
    checked = engine.enforce(await engine.check_context(sources.documents, ctx))

    proposed_call = await plan(
        safe_input.text,
        tools=engine.select_tools(authorized_tools),
        documents=checked.documents,
    )
    if proposed_call is not None:
        safe_call = engine.enforce(await engine.check_tool_call(proposed_call, ctx)).call
        result = await execute_tool(safe_call)
        result_context = ctx.model_copy(update={"approved_tool_call": safe_call})
        checked_result = engine.enforce(
            await engine.check_tool_result(
                tool_call_id=safe_call.call_id,
                tool_name=safe_call.name,
                content=result.content,
                evidence_id=result.evidence_id,
                context=result_context,
            )
        )
        evidence = ContentDocument(
            document_id=result.evidence_id, source=result.source, text=checked_result.content
        )
        checked = engine.enforce(await engine.check_context([*checked.documents, evidence], ctx))

    draft = await synthesize(safe_input.text, documents=checked.documents)
    output = await engine.check_output(
        text=draft.text,
        cited_evidence_ids=draft.citations,
        available_evidence_ids=[doc.document_id for doc in checked.documents],
        context=ctx,
    )
    return engine.enforce(output).text
```

- **Model context**. Check the actual untrusted fragments supplied to each model call, including history, memory, handoffs, retrieved documents, and tool results. Keep their provenance and pass the checked text in a separate channel from system instructions. When the policy requires citations, include `[evidence-id]` markers in the draft and pass IDs from the evidence used to generate it.
- **Tool execution**. Filter names authorized for the caller before planning, and check every proposed call before dispatch. Execute only the returned call, associate results with that exact dispatch, and recheck results before using them. The tool service independently authenticates and authorizes each operation.
- **Output**. Check the draft before returning or streaming it. Buffer final output when the profile needs to see the complete answer.

## Handle approvals and decisions

An approval-aware host may request reviewable tools for planning with `select_tools(authorized_tools, include_review=True)`. Route `TOOL_APPROVAL_REQUIRED` or `TOOL_REQUIRES_REVIEW` to the host's approval flow. The host verifies approver identity, resource, expiry, and policy version. After approval, attach `ToolApproval.for_call(proposed_call)` to `GuardrailContext.tool_approvals`, rerun `check_tool_call`, and dispatch only the result of `enforce()`. The approval binds to the call ID, tool name, and canonical arguments.

For a FastAPI host, `install_guardrail_exception_handlers(app)` maps policy blocks to HTTP 422, review decisions to 409, and unavailable required checks to 503. For a graph, run ingress checks before checkpoints or tracing receive user text. For a NeMo-native host, `build_nemo_bridge` checks input and output. Use `bridge.engine` to check retrieval, context, and tools. [LangGraph example](../examples/langgraph_first_node.py) · [RCA FastAPI app](../demo/src/demo_rca/api.py) · [NeMo bridge](../src/agent_guardrails/integrations/nemo_actions.py)

Pass an optional `telemetry=` sink with a quick synchronous `emit(event)` to consume content-free decision metadata for logging or metrics. The app owns logging, export, and retention. For an application-specific rule, register its factory in `PolicyRegistry`, pass it through `policy_registry=`, and bind it in the appropriate stage with a stable policy ID, explicit timeout, and failure mode. [Custom policy example](../examples/custom_policy.py)

## Verify the integration

From the repository root, run `make install` and `make test eval`. The offline RCA cases exercise actual policy composition with a simulated NeMo verdict. Use agent tests to confirm that blocked calls never reach tools, redacted payloads reach downstream consumers, and required failures stop protected actions. Include benign requests alongside blocked cases. [RCA evaluation cases](../demo/src/demo_rca/eval_cases.yaml)

Before sending live traffic, configure the intended deployment identity and its approved Bedrock profile. Run `make eval-live` with the checked-in synthetic cases. [Bedrock setup](ARCHITECTURE.md#bedrock-setup)

### Live NeMo release gate

Before releasing a NeMo prompt or model change, set `GUARDRAILS_BEDROCK_MODEL` to the approved deployment model or inference profile and run the full live gate.

```bash
uv run --locked --all-packages python scripts/compare_nemo_models.py \
  --model "$GUARDRAILS_BEDROCK_MODEL" --repeats 5 --release-gate
```

The full gate requires at least 90% of expected blocks in each labeled block category, including off-topic requests, toxicity, instruction overrides, and disclosures. Every run requires zero false blocks on benign cases and five valid live verdicts per case with zero backend errors. Add `--borderline-only` for a focused scope and toxicity check during prompt tuning. [Model evaluation cases](../demo/src/demo_rca/model_eval_cases.yaml)
