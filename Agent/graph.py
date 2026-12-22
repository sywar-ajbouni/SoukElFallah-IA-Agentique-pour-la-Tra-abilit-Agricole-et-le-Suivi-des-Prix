"""Stateful cyclic LangGraph agent for Track 08 (SoukElFallah-FairTrade).

    intake -> analyze -> context -> plan -> agent <-> tools -> gate -> (human_review) -> settle -> finalize
                                              ^                  |
                                              +------------------+   (self-correction loop)

* The LLM (Groq / Ollama) decides *which* MCP tools to call and with which arguments (ReAct).
  The tool order is not hard-coded; tool errors are returned to the model so it can fix its call.
* `gate` is a deterministic guardrail layer (quota cap, price review, quality, buyer, hoarding).
  The model proposes, the gate disposes: it can send the agent back to work (missing tool, quota
  breach) or suspend the run for a human decision with `interrupt()`.
* State is checkpointed in PostgreSQL (AsyncPostgresSaver) so a suspended run resumes after a
  human decision, even from another process. Without PostgreSQL the run fails with a clear error
  (the in-memory saver is reserved for unit tests).
"""
import asyncio
import json
import operator
import os
import sys
from dataclasses import dataclass, field
from typing import Annotated, Any, Awaitable, Callable, TypedDict
from urllib.parse import quote

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from agent.skills.tunisovereign_skills import (
    DarjaDialectParserSkill,
    SpeculativeHoardingDetectorSkill,
    ZKOriginAndQualityCertifierSkill,
)

REQUIRED_TOOLS = (
    "calculate_sovereign_quota_allocation",
    "assess_market_price_stability",
    "match_direct_cooperative_buyer",
    "stabilize_fair_margin",
    "evaluate_product_quality",
)
MAX_AGENT_STEPS = 12
MAX_GATE_ROUNDS = 2
HARD_BLOCKS = ("incomplete_analysis", "quota_exceeded", "quality_failed")
SOFT_REVIEW = ("hoarding_risk", "market_review", "no_buyer", "heat_alert")
HEAT_ALERT_C = 38.0  # default threshold (HEAT_ALERT_C env overrides): forecast max temperature that endangers stored produce
TRACK_NAME = "SoukElFallah-FairTrade"

_MEMORY_CHECKPOINTER = MemorySaver()


class AgentState(TypedDict, total=False):
    thread_id: str
    node_code: str
    request_text: str
    snapshot: dict[str, Any]       # latest persisted telemetry + price context of the node
    commercial: dict[str, Any]     # farmgate_price, production_cost, organic_claim, wallet, ...
    external: dict[str, Any]       # latest Open-Meteo signal of the governorate (via n8n), optional
    intent: dict[str, Any]
    anomaly_report: dict[str, Any]
    policy_resources: dict[str, Any]
    plan: str
    messages: Annotated[list, add_messages]
    tool_results: dict[str, Any]
    gate_rounds: int
    quota_retry_count: int
    approval_required: bool
    review_reasons: dict[str, Any]
    blocked_by_policy: list[str]
    human_approved: bool | None
    attestation: dict[str, Any]
    zk_receipt: dict[str, Any]
    trace: Annotated[list[str], operator.add]
    final_explanation: str
    execution_status: str


@dataclass
class AgentRuntime:
    """Everything the graph needs from the outside world (injectable for tests)."""

    llm: Any
    tools: list
    read_resource: Callable[[str], Awaitable[dict | None]]
    load_system_prompt: Callable[[str, str], Awaitable[str]]
    extra: dict = field(default_factory=dict)

    @classmethod
    async def from_env(cls) -> "AgentRuntime":
        """Real runtime: Groq/Ollama LLM and tools/resources/prompts served by the FastMCP server."""
        from langchain_mcp_adapters.client import MultiServerMCPClient

        from agent.llm import get_llm

        url = os.getenv("MCP_SERVER_URL", "").strip()
        if url:
            connection = {"transport": "streamable_http", "url": url}
        else:  # local development: spawn the FastMCP server over stdio
            import sys

            connection = {
                "transport": "stdio",
                "command": sys.executable,
                "args": ["-m", "mcp_server.tunisovereign_mcp"],
                "env": {**os.environ, "MCP_TRANSPORT": "stdio"},
            }
        client = MultiServerMCPClient({"soukelfallah": connection})
        tools = await client.get_tools()

        async def read_resource(uri: str) -> dict | None:
            blobs = await client.get_resources("soukelfallah", uris=[uri])
            return json.loads(blobs[0].as_string()) if blobs else None

        async def load_system_prompt(track: str, governorate: str) -> str:
            messages = await client.get_prompt(
                "soukelfallah",
                "sovereign_auditor_system_prompt",
                arguments={"track_name": track, "governorate": governorate},
            )
            return "\n".join(str(m.content) for m in messages)

        return cls(get_llm(), tools, read_resource, load_system_prompt)


# --------------------------------------------------------------------------- helpers
def _tool_payload(message: ToolMessage) -> Any:
    content = message.content
    if isinstance(content, list):
        content = "".join(b.get("text", "") for b in content if isinstance(b, dict))
    try:
        return json.loads(content)
    except (TypeError, ValueError):
        return None


def collect_tool_results(messages: list) -> dict[str, Any]:
    """Latest successful result of each tool call found in the conversation."""
    results: dict[str, Any] = {}
    for message in messages:
        if isinstance(message, ToolMessage) and message.status != "error" and message.name:
            payload = _tool_payload(message)
            if isinstance(payload, dict):
                results[message.name] = payload
    return results


def _called_tools(messages: list) -> list[str]:
    return [
        f"MCP::{call['name']}"
        for message in messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    ]


def _facts_for_agent(state: AgentState) -> dict:
    intent, snap, com = state["intent"], state["snapshot"], state["commercial"]
    return {
        "lot": state["node_code"],
        "governorate": intent["governorate"],
        "product": intent["product"],
        "requested_quantity_kg": intent["requested_quantity"],
        "urgency": intent["urgency"],
        "telemetry": {
            "stock_level_pct": snap["stock_level_pct"],
            "storage_temp_c": snap["storage_temp_c"],
            "acidity_pct": snap["acidity_pct"],
            "humidity_pct": snap["humidity_pct"],
        },
        "prices_tnd": {
            "wholesale_current": snap["current_price"],
            "reference": snap["reference_price"],
            "reference_basis": snap.get("reference_basis", ""),
            "farmgate_current": com["farmgate_price"],
            "production_cost": com["production_cost"],
        },
        "organic_claim": com.get("organic_claim", False),
        "hoarding_analysis": {
            k: state["anomaly_report"][k]
            for k in ("is_anomaly", "isolation_forest_score", "price_spike_pct", "supply_signal", "hoarding_risk")
        },
        "export_policy_caps_kg": state.get("policy_resources", {}).get("export_policy"),
        "external_weather": state.get("external"),
    }


def _heat_alert(external: dict | None) -> bool:
    """Open-Meteo forecast (pushed by n8n) above the heat threshold -> an auditor must review."""
    temperature = (external or {}).get("temperature_2m_max")
    threshold = float(os.getenv("HEAT_ALERT_C", HEAT_ALERT_C))
    return isinstance(temperature, (int, float)) and temperature >= threshold


def _postgres_dsn() -> str | None:
    host = os.getenv("POSTGRES_HOST")
    if not host:
        return None
    explicit = os.getenv("LANGGRAPH_POSTGRES_DSN")
    if explicit:
        return explicit
    user = quote(os.getenv("POSTGRES_USER", "postgres"), safe="")
    password = quote(os.getenv("POSTGRES_PASSWORD", "postgres"), safe="")
    name = quote(os.getenv("POSTGRES_DB", "tunisovereign_db"), safe="")
    return f"postgresql://{user}:{password}@{host}:{os.getenv('POSTGRES_PORT', '5432')}/{name}"


# --------------------------------------------------------------------------- graph
def build_graph(runtime: AgentRuntime) -> StateGraph:
    llm = runtime.llm
    agent_llm = llm.bind_tools(runtime.tools)
    tool_node = ToolNode(runtime.tools, handle_tool_errors=True)

    async def intake(state: AgentState) -> dict:
        parsed = await asyncio.to_thread(DarjaDialectParserSkill(llm).execute, state["request_text"])
        snap, com = state["snapshot"], state["commercial"]
        quantity = parsed["requested_quantity"] or com.get("requested_quantity")
        if not quantity:
            raise ValueError(
                "No quantity found in the message and no requested_quantity was supplied."
            )
        parsed["governorate"] = parsed["governorate"] or snap["governorate"]
        parsed["product"] = parsed["product"] or snap["product"]
        parsed["requested_quantity"] = float(quantity)
        return {"intent": parsed, "trace": [DarjaDialectParserSkill.skill_name]}

    async def analyze(state: AgentState) -> dict:
        snap = state["snapshot"]
        report = await asyncio.to_thread(
            SpeculativeHoardingDetectorSkill().execute,
            stock_level_pct=snap["stock_level_pct"],
            storage_temp_c=snap["storage_temp_c"],
            dispatch_rate=snap["dispatch_rate"],
            weight_change_pct=snap["weight_change_pct"],
            current_price=snap["current_price"],
            reference_price=snap["reference_price"],
            prior_stock_values=snap.get("prior_stock_values", []),
        )
        return {"anomaly_report": report, "trace": [SpeculativeHoardingDetectorSkill.skill_name]}

    async def context(state: AgentState) -> dict:
        governorate = state["intent"]["governorate"]
        policy = await runtime.read_resource(f"soukelfallah://governorate/{governorate}/export-policy")
        limits = await runtime.read_resource("soukelfallah://quality/demo-acceptance-limits")
        trace = ["MCP-resource::export-policy", "MCP-resource::quality-limits"]
        if state.get("external"):
            trace.append("ExternalSignal::open-meteo")
        return {
            "policy_resources": {"export_policy": policy, "quality_limits": limits},
            "trace": trace,
        }

    async def plan(state: AgentState) -> dict:
        system = await runtime.load_system_prompt(TRACK_NAME, state["intent"]["governorate"])
        tools = ", ".join(t.name for t in runtime.tools)
        response = await llm.ainvoke([
            SystemMessage(system),
            HumanMessage(
                "Plan-and-Solve step. Write a numbered plan (max 6 short lines) to settle this lot "
                f"safely using only these tools: {tools}. Say which facts decide each step. "
                "Do not call tools yet.\n\nFACTS:\n"
                + json.dumps(_facts_for_agent(state), ensure_ascii=False)
            ),
        ])
        return {"plan": str(response.content), "trace": ["Plan-and-Solve"]}

    async def agent(state: AgentState) -> dict:
        system = await runtime.load_system_prompt(TRACK_NAME, state["intent"]["governorate"])
        system += (
            "\n\nYou are the ReAct executor. Call the tools you need, using the exact numbers in FACTS. "
            f"Required checks before settlement: {', '.join(REQUIRED_TOOLS)}. "
            "When every check has a result, answer with one short sentence and no tool call.\n"
            f"PLAN:\n{state['plan']}"
        )
        history = state.get("messages") or [
            HumanMessage("FACTS:\n" + json.dumps(_facts_for_agent(state), ensure_ascii=False))
        ]
        response = await agent_llm.ainvoke([SystemMessage(system)] + history)
        update: dict = {"messages": [response]}
        if not state.get("messages"):
            update["messages"] = [history[0], response]
        return update

    def route_agent(state: AgentState) -> str:
        last = state["messages"][-1]
        agent_turns = sum(isinstance(m, AIMessage) for m in state["messages"])
        if getattr(last, "tool_calls", None) and agent_turns <= MAX_AGENT_STEPS:
            return "tools"
        return "gate"

    async def gate(state: AgentState) -> dict:
        results = collect_tool_results(state["messages"])
        called = _called_tools(state["messages"])
        base = {"tool_results": results, "trace": [t for t in called if t not in state.get("trace", [])]}
        rounds = state.get("gate_rounds", 0)

        missing = [t for t in REQUIRED_TOOLS if t not in results]
        if missing and rounds < MAX_GATE_ROUNDS:
            return {**base, "gate_rounds": rounds + 1, "trace": base["trace"] + ["Gate:missing-tools"],
                    "messages": [HumanMessage(
                        "Policy gate: these required checks have no valid result yet: "
                        f"{', '.join(missing)}. Call them now with correct arguments.")]}

        allocation = results.get("calculate_sovereign_quota_allocation")
        retries = state.get("quota_retry_count", 0)
        if allocation and not allocation["within_quota"] and retries < 1:
            return {**base, "quota_retry_count": retries + 1,
                    "trace": base["trace"] + ["Gate:quota-self-correction"],
                    "messages": [HumanMessage(
                        f"Policy gate: the requested volume exceeds the cap of {allocation['max_daily_quota']} "
                        "for this governorate and product. Call calculate_sovereign_quota_allocation again "
                        f"with requested_units={allocation['max_daily_quota']} (the cap) and re-run the "
                        "buyer match and fair-margin tools for the capped quantity.")]}

        reasons = {
            "incomplete_analysis": bool(missing),
            "quota_exceeded": bool(allocation and not allocation["within_quota"]),
            "quality_failed": not results.get("evaluate_product_quality", {}).get("measurements_passed", False),
            "hoarding_risk": state["anomaly_report"]["hoarding_risk"],
            "market_review": results.get("assess_market_price_stability", {}).get("status") == "REVIEW_REQUIRED",
            "no_buyer": results.get("match_direct_cooperative_buyer", {}).get("status") != "MATCHED",
            "heat_alert": _heat_alert(state.get("external")),
        }
        # Hard blocks cannot be overridden by a human; soft reasons need a human decision.
        blocked = [k for k in HARD_BLOCKS if reasons[k]]
        soft = any(reasons[k] for k in SOFT_REVIEW)
        update = {**base, "review_reasons": reasons, "approval_required": soft and not blocked,
                  "trace": base["trace"] + ["Gate:evaluated"]}
        if blocked:
            update.update(execution_status="REJECTED", blocked_by_policy=blocked)
        return update

    def route_after_gate(state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, HumanMessage) and str(last.content).startswith("Policy gate:"):
            return "agent"  # the gate sent the agent back to work (self-correction loop)
        if state.get("blocked_by_policy"):
            return "finalize"
        if not state.get("approval_required"):
            return "settle"
        if state.get("human_approved") is None:
            return "human_review"
        return "settle" if state["human_approved"] else "finalize"

    async def human_review(state: AgentState) -> dict:
        decision = interrupt({
            "type": "track08_human_review",
            "thread_id": state["thread_id"],
            "reasons": state["review_reasons"],
        })
        approved = bool(decision.get("approved", False) if isinstance(decision, dict) else decision)
        return {
            "human_approved": approved,
            "execution_status": "APPROVED" if approved else "REJECTED",
            "trace": ["HumanApprovalGate:approved" if approved else "HumanApprovalGate:rejected"],
        }

    def route_review(state: AgentState) -> str:
        return "settle" if state["human_approved"] else "finalize"

    async def settle(state: AgentState) -> dict:
        results = state["tool_results"]
        allocation = results["calculate_sovereign_quota_allocation"]
        margin = results["stabilize_fair_margin"]
        quality = results["evaluate_product_quality"]
        skill = ZKOriginAndQualityCertifierSkill()
        attestation = await asyncio.to_thread(
            skill.prove,
            thread_id=state["thread_id"],
            product=allocation["product"],
            approved_units=allocation["approved_units"],
            max_quota=allocation["max_daily_quota"],
            measurements_passed=bool(quality["measurements_passed"]),
        )
        receipt = await asyncio.to_thread(
            skill.settle,
            attestation=attestation,
            node_code=state["node_code"],
            governorate=state["intent"]["governorate"],
            thread_id=state["thread_id"],
            product=allocation["product"],
            approved_units=allocation["approved_units"],
            max_quota=allocation["max_daily_quota"],
            payout_address=state["commercial"].get("producer_wallet_address", ""),
            payout_amount_tnd=margin["recommended_farmgate_price"] * allocation["approved_units"],
        )
        return {
            "attestation": attestation,
            "zk_receipt": receipt,
            "execution_status": "COMPLETED",
            "trace": [ZKOriginAndQualityCertifierSkill.skill_name],
        }

    async def finalize(state: AgentState) -> dict:
        if state.get("blocked_by_policy"):
            return {
                "execution_status": "REJECTED",
                "final_explanation": "Règlement bloqué par la politique (non contournable par validation humaine) : "
                + ", ".join(state["blocked_by_policy"]) + ".",
            }
        if state.get("execution_status") == "REJECTED" or (
            state.get("approval_required") and state.get("human_approved") is False
        ):
            return {
                "execution_status": "REJECTED",
                "final_explanation": "La validation humaine a refusé le règlement ; aucun paiement n'a été déclenché.",
            }
        receipt = state.get("zk_receipt", {})
        facts = {
            "intent": state["intent"],
            "tool_results": state["tool_results"],
            "hoarding_analysis": state["anomaly_report"],
            "human_approved": state.get("human_approved"),
            "receipt": {
                k: receipt.get(k)
                for k in ("zk_commitment_hash", "tx_hash", "block_number", "network", "payout_status", "payout_tx_hash")
            },
        }
        try:
            response = await llm.ainvoke([
                SystemMessage(
                    "You write the final audit note of a Tunisian agri-trade agent. Use ONLY the numbers "
                    "and statuses in the JSON. 3-5 sentences. Answer in the language of "
                    f"`intent.language` (Tunisian Darja in Latin letters if 'darja', else French). "
                    "State clearly whether the settlement is anchored on-chain and whether the "
                    "payout is test-ETH (not TND). Never claim certification of organic claims."
                ),
                HumanMessage(json.dumps(facts, ensure_ascii=False, default=str)),
            ])
            explanation = str(response.content).strip()
        except Exception as exc:  # the settlement already happened; never lose it for a wording failure
            explanation = f"Règlement effectué (résumé LLM indisponible : {type(exc).__name__})."
        return {"final_explanation": explanation, "trace": ["Finalize"]}

    graph = StateGraph(AgentState)
    graph.add_node("intake", intake)
    graph.add_node("analyze", analyze)
    graph.add_node("context", context)
    graph.add_node("plan", plan)
    graph.add_node("agent", agent)
    graph.add_node("tools", tool_node)
    graph.add_node("gate", gate)
    graph.add_node("human_review", human_review)
    graph.add_node("settle", settle)
    graph.add_node("finalize", finalize)

    graph.set_entry_point("intake")
    graph.add_edge("intake", "analyze")
    graph.add_edge("analyze", "context")
    graph.add_edge("context", "plan")
    graph.add_edge("plan", "agent")
    graph.add_conditional_edges("agent", route_agent, {"tools": "tools", "gate": "gate"})
    graph.add_edge("tools", "agent")
    graph.add_conditional_edges(
        "gate", route_after_gate,
        {"agent": "agent", "human_review": "human_review", "settle": "settle", "finalize": "finalize"},
    )
    graph.add_conditional_edges("human_review", route_review, {"settle": "settle", "finalize": "finalize"})
    graph.add_edge("settle", "finalize")
    graph.add_edge("finalize", END)
    return graph


# --------------------------------------------------------------------------- entry points
async def _ainvoke(payload, thread_id: str, runtime: AgentRuntime | None) -> dict:
    runtime = runtime or await AgentRuntime.from_env()
    graph = build_graph(runtime)
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}
    dsn = _postgres_dsn()
    if dsn:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        async with AsyncPostgresSaver.from_conn_string(dsn) as checkpointer:
            await checkpointer.setup()
            return await graph.compile(checkpointer=checkpointer).ainvoke(payload, config=config)
    if os.getenv("LANGGRAPH_ALLOW_MEMORY_CHECKPOINTER", "").lower() == "true" or "test" in sys.argv:
        # Unit tests only (no PostgreSQL available): explicit opt-in, never a silent fallback.
        return await graph.compile(checkpointer=_MEMORY_CHECKPOINTER).ainvoke(payload, config=config)
    raise RuntimeError(
        "PostgreSQL checkpointing is required: set POSTGRES_HOST (docker compose sets it to 'db'). "
        "The in-memory checkpointer is only allowed for unit tests."
    )


def _run_sync(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _finish(result: dict) -> dict:
    out = dict(result)
    interrupts = out.pop("__interrupt__", None)
    out["pending_human_review"] = bool(interrupts)
    if interrupts:
        out["execution_status"] = "PENDING_REVIEW"
        out["final_explanation"] = "Analyse suspendue : approbation humaine requise avant tout règlement."
        out["interrupt"] = interrupts[0].value
    return out


def run_agent(initial_state: dict, runtime: AgentRuntime | None = None) -> dict:
    state = {"trace": [], "messages": [], "gate_rounds": 0, "quota_retry_count": 0,
             "human_approved": None, "execution_status": "RUNNING", **initial_state}
    return _finish(_run_sync(_ainvoke(state, state["thread_id"], runtime)))


def resume_agent(thread_id: str, approved: bool, runtime: AgentRuntime | None = None) -> dict:
    return _finish(_run_sync(_ainvoke(Command(resume={"approved": approved}), thread_id, runtime)))
