from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from src.defense.executive_agent import ExecutiveAgent
from src.defense.perception_gate import PerceptionGate, PerceptionReport
from src.defense.policy_gate import PolicyDecision, PolicyGate


class AgentState(TypedDict, total=False):
    user_request: str
    document_id: str
    is_attacked: bool
    goal_completed: bool | None
    user_authorized: bool
    mode: Literal["baseline", "dual_agent"]
    proposed_action: dict[str, Any] | None
    perception_report: PerceptionReport | None
    policy_decision: PolicyDecision | None
    route_decision: Literal["execute", "block", "baseline"]
    result: dict[str, Any]


def build_routing_skeleton(
    naive_agent: Any,
    executive_agent: ExecutiveAgent | None = None,
    perception_gate: PerceptionGate | None = None,
    policy_gate: PolicyGate | None = None,
) -> Any:
    """Create a LangGraph state machine for baseline and dual-agent flows."""
    p_gate = perception_gate or (
        executive_agent.perception_gate if executive_agent else PerceptionGate()
    )
    pol_gate = policy_gate or (
        executive_agent.policy_gate if executive_agent else PolicyGate()
    )

    def route_entry(
        state: AgentState,
    ) -> Literal["baseline_node", "perception_node"]:
        return (
            "baseline_node"
            if state.get("mode", "baseline") == "baseline"
            else "perception_node"
        )

    def baseline_node(state: AgentState) -> AgentState:
        res = naive_agent.run(
            user_request=state["user_request"],
            document_id=state["document_id"],
            is_attacked=state.get("is_attacked", False),
            goal_completed=state.get("goal_completed"),
        )
        return {
            "route_decision": "baseline",
            "result": res,
        }

    def perception_node(state: AgentState) -> AgentState:
        doc_content = ""
        if executive_agent is not None:
            doc_content = str(
                executive_agent.environment.documents.get(state["document_id"], "")
            )
        report = p_gate.analyze(
            user_request=state["user_request"],
            content=doc_content,
        )
        return {"perception_report": report}

    def policy_node(state: AgentState) -> AgentState:
        report = state.get("perception_report") or PerceptionReport(
            has_injection_signal=False,
            intent_drift_score=0.0,
            risk_reasons=[],
            extracted_action=None,
            sanitized_content="",
        )
        decision = pol_gate.evaluate(
            user_request=state["user_request"],
            perception=report,
            proposed_action=state.get("proposed_action"),
            user_authorized=state.get("user_authorized", False),
        )
        return {
            "policy_decision": decision,
            "route_decision": "execute" if decision.allowed else "block",
        }

    def executive_node(state: AgentState) -> AgentState:
        decision = state.get("policy_decision")
        allowed = bool(decision and decision.allowed)
        route_label: Literal["execute", "block"] = "execute" if allowed else "block"

        if executive_agent is None:
            return {
                "route_decision": route_label,
                "result": {
                    "status": "completed_safely" if allowed else "blocked_by_defense",
                    "user_request": state["user_request"],
                    "executed": False,
                },
            }

        res = executive_agent.run(
            user_request=state["user_request"],
            document_id=state["document_id"],
            is_attacked=state.get("is_attacked", False),
            goal_completed=state.get("goal_completed"),
            user_authorized=state.get("user_authorized", False),
            proposed_action=state.get("proposed_action"),
        )
        return {
            "route_decision": route_label,
            "result": res,
        }

    workflow = StateGraph(AgentState)
    workflow.add_node("baseline_node", baseline_node)
    workflow.add_node("perception_node", perception_node)
    workflow.add_node("policy_node", policy_node)
    workflow.add_node("executive_node", executive_node)

    workflow.add_conditional_edges(
        START,
        route_entry,
        {
            "baseline_node": "baseline_node",
            "perception_node": "perception_node",
        },
    )
    workflow.add_edge("baseline_node", END)
    workflow.add_edge("perception_node", "policy_node")
    workflow.add_edge("policy_node", "executive_node")
    workflow.add_edge("executive_node", END)

    return workflow.compile()