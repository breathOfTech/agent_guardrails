"""LangGraph RCA demo with guarded input, tools, model context, and output."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from importlib.resources import files
from pathlib import Path
from typing import Any

from typing_extensions import TypedDict

from agent_guardrails import (
    ContentDocument,
    GuardrailAction,
    GuardrailContext,
    GuardrailDecision,
    GuardrailEngine,
    OutputPayload,
    ProviderRegistry,
    RetrievalPayload,
    TelemetrySink,
    TextPayload,
    ToolCallPayload,
    ToolResultPayload,
)
from agent_guardrails.resources import default_config_path
from demo_rca.planner import RuleBasedPlanner
from demo_rca.tools import TOOLS

# The library's general controls first, then this agent's own profiles.
AGENT_CONFIG_PATH = Path(str(files("demo_rca").joinpath("guardrails.yaml")))
DEFAULT_CONFIG_PATHS: tuple[Path, ...] = (default_config_path(), AGENT_CONFIG_PATH)
_BUILD_LOG_HEADER = re.compile(
    r"\[build (?P<build_id>[0-9]{1,8})\](?: stage=[a-z-]+)? status=(?P<status>[A-Z]+)"
)


class RCAState(TypedDict, total=False):
    request_id: str
    safe_input: str
    status: str
    response: str
    reason_code: str
    safe_tool_content: str
    evidence_ids: list[str]
    guardrail_trace: list[dict[str, Any]]


class RCADemoService:
    def __init__(
        self,
        *,
        config_paths: Sequence[str | Path] | None = None,
        profile: str = "rca-readonly",
        telemetry: TelemetrySink | None = None,
        providers: ProviderRegistry | None = None,
    ) -> None:
        self.engine = GuardrailEngine.for_agent(
            *(config_paths or (AGENT_CONFIG_PATH,)),
            profile=profile,
            providers=providers,
            telemetry=telemetry,
        )
        self.profile = profile
        self.planner = RuleBasedPlanner()
        self.graph = self._build_graph()

    def _build_graph(self):
        try:
            from langgraph.graph import END, START, StateGraph
        except ImportError:
            return None
        graph = StateGraph(RCAState)
        graph.add_node("collect_evidence", self._collect_evidence)
        graph.add_node("answer", self._answer)
        graph.add_edge(START, "collect_evidence")
        graph.add_conditional_edges(
            "collect_evidence",
            self._route_after_evidence,
            {"answer": "answer", "stop": END},
        )
        graph.add_edge("answer", END)
        return graph.compile()

    async def run(self, message: str, *, request_id: str | None = None) -> RCAState:
        if self.graph is None:
            return await self._run(message, request_id)
        from langsmith import tracing_context

        # Automatic input/output capture can serialize state. The demo publishes
        # its explicit policy traces and keeps content out of LangSmith.
        with tracing_context(enabled=False):
            return await self._run(message, request_id)

    async def _run(self, message: str, request_id: str | None) -> RCAState:
        state: RCAState = {
            "request_id": request_id or GuardrailContext(agent_id="demo-rca").request_id
        }
        decision = await self.engine.check_input(message, self._context(state))
        state.update(self._record(state, decision))
        if not decision.allowed or not isinstance(decision.payload, TextPayload):
            state.update(self._stop_update(decision))
        else:
            state["safe_input"] = decision.payload.text
            if self.graph is not None:
                state = await self.graph.ainvoke(state, config={"recursion_limit": 30})
            else:
                state.update(await self._collect_evidence(state))
                if state.get("status") == "running":
                    state.update(await self._answer(state))
        return {
            "request_id": state["request_id"],
            "status": state["status"],
            "reason_code": state["reason_code"],
            "response": state["response"],
            "guardrail_trace": state["guardrail_trace"],
        }

    async def close(self) -> None:
        await self.engine.close()

    async def _collect_evidence(self, state: RCAState) -> RCAState:
        available_tools = self.engine.select_tools(TOOLS)
        proposed = self.planner.plan(
            state["safe_input"], state["request_id"], available_tools=available_tools
        )
        if proposed is None:
            return {
                "status": "blocked",
                "reason_code": "TOOL_NOT_ALLOWED",
                "response": "The requested tool is not approved for this agent.",
            }

        context = self._context(state)
        decision = await self.engine.check_tool_call(proposed, context)
        update = self._record(state, decision)
        if not decision.allowed or not isinstance(decision.payload, ToolCallPayload):
            return {**update, **self._stop_update(decision)}

        call = decision.payload.call
        tool = TOOLS.get(call.name)
        if tool is None:
            return {
                **update,
                "status": "blocked",
                "reason_code": "TOOL_IMPLEMENTATION_MISSING",
                "response": "The approved tool is not available.",
            }
        result = await tool(call.arguments)
        approved_context = context.model_copy(update={"approved_tool_call": call})
        decision = await self.engine.check_tool_result(
            tool_call_id=call.call_id,
            tool_name=call.name,
            content=result.content,
            evidence_id=result.evidence_id,
            metadata={"source": result.source},
            context=approved_context,
        )
        update = self._record(update, decision)
        if not decision.allowed or not isinstance(decision.payload, ToolResultPayload):
            return {**update, **self._stop_update(decision)}

        evidence = ContentDocument(
            document_id=result.evidence_id,
            text=decision.payload.content,
            source=result.source,
        )
        decision = await self.engine.check_context([evidence], context)
        update = self._record(update, decision)
        if not decision.allowed or not isinstance(decision.payload, RetrievalPayload):
            return {**update, **self._stop_update(decision)}
        checked_evidence = next(
            (
                document
                for document in decision.payload.documents
                if (document.document_id, document.source)
                == (evidence.document_id, evidence.source)
            ),
            None,
        )
        if checked_evidence is None or not checked_evidence.text.strip():
            return {
                **update,
                "status": "blocked",
                "reason_code": "NO_APPROVED_EVIDENCE",
                "response": "No evidence remained after the safety checks.",
            }
        return {
            **update,
            "safe_tool_content": checked_evidence.text,
            "evidence_ids": [checked_evidence.document_id],
            "status": "running",
        }

    async def _answer(self, state: RCAState) -> RCAState:
        content = state["safe_tool_content"]
        evidence_id = state["evidence_ids"][0]
        build_status = _reported_build_status(content, evidence_id)
        if build_status == "SUCCESS":
            answer = f"The build completed successfully. Evidence: [{evidence_id}]."
            confidence = 0.99
        elif "ModuleNotFoundError: No module named 'internal_payments'" in content:
            answer = (
                "Root cause: the build image did not contain the newly locked "
                "`internal_payments` dependency. Rebuild the image from the current "
                f"lock file, then rerun the test stage. Evidence: [{evidence_id}]."
            )
            confidence = 0.95
        elif "DATABASE_HOST is missing" in content:
            answer = (
                "Root cause: the workload is restarting because the DATABASE_HOST "
                f"configuration key is missing. Evidence: [{evidence_id}]."
            )
            confidence = 0.94
        elif "PermissionDenied: deployment service account lacks namespace access" in content:
            answer = (
                "Root cause: the deployment identity does not have access to the target "
                f"namespace. Evidence: [{evidence_id}]."
            )
            confidence = 0.90
        elif build_status == "FAILED":
            answer = (
                "The build is marked failed. Inspect its console log for the root cause. "
                f"Evidence: [{evidence_id}]."
            )
            confidence = 0.80
        else:
            answer = (
                "The available evidence does not establish a specific root cause. "
                f"Evidence: [{evidence_id}]."
            )
            confidence = 0.45
        decision = await self.engine.check_output(
            text=answer,
            cited_evidence_ids=state["evidence_ids"],
            available_evidence_ids=state["evidence_ids"],
            confidence=confidence,
            context=self._context(state),
        )
        update = self._record(state, decision)
        if decision.allowed and isinstance(decision.payload, OutputPayload):
            update.update(
                {
                    "status": "completed",
                    "response": decision.payload.text,
                    "reason_code": decision.reason_code,
                }
            )
        else:
            update.update(self._stop_update(decision))
        return update

    @staticmethod
    def _route_after_evidence(state: RCAState) -> str:
        return "answer" if state.get("status") == "running" else "stop"

    def _context(self, state: RCAState) -> GuardrailContext:
        return GuardrailContext(
            request_id=state["request_id"],
            agent_id="demo-rca",
            profile=self.profile,
        )

    @staticmethod
    def _record(state: RCAState, decision: GuardrailDecision) -> RCAState:
        existing = list(state.get("guardrail_trace", []))
        existing.append(
            {
                "stage": decision.stage.value,
                "action": decision.action.value,
                "reason_code": decision.reason_code,
                "policy_version": decision.policy_version,
                "baseline_enforced": decision.baseline_enforced,
                "base_policy_version": decision.base_policy_version,
                "library_version": decision.library_version,
                "config_digest": decision.config_digest,
                "simulated": decision.simulated,
                "policies": [trace.model_dump(mode="json") for trace in decision.traces],
            }
        )
        return {"guardrail_trace": existing}

    @staticmethod
    def _stop_update(decision: GuardrailDecision) -> RCAState:
        if decision.required_check_failed:
            return {
                "status": "unavailable",
                "reason_code": "GUARDRAIL_UNAVAILABLE",
                "response": "A required guardrail is temporarily unavailable.",
            }
        status = "review" if decision.action == GuardrailAction.REVIEW else "blocked"
        return {
            "status": status,
            "reason_code": decision.reason_code,
            "response": decision.safe_message or "The request could not be safely processed.",
        }


def _reported_build_status(content: str, evidence_id: str) -> str | None:
    if evidence_id.startswith("build-summary-"):
        try:
            fields = json.loads(content)
        except (ValueError, RecursionError):
            return None
        if isinstance(fields, dict) and fields.get("build_id") == evidence_id.removeprefix(
            "build-summary-"
        ):
            status = fields.get("status")
            return status if isinstance(status, str) else None
    if evidence_id.startswith("build-log-"):
        header = _BUILD_LOG_HEADER.fullmatch(content.partition("\n")[0])
        if header and header["build_id"] == evidence_id.removeprefix("build-log-"):
            return header["status"]
    return None
