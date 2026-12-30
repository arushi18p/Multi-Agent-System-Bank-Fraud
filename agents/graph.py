from typing import Optional, TypedDict

from langgraph.graph import END, StateGraph

from agents.analysis_agent import analysis_agent
from agents.checker_agent import check_report
from agents.claude_client import ClaudeUnavailable, reserve_daily_run
from agents.decision_agent import decision_agent
from agents.intake_agent import intake_agent
from agents.investigator_agent import investigate


class FraudState(TypedDict):
    customer: str
    merchant: str
    store: object
    force_investigation: Optional[bool]
    error: Optional[str]
    status: Optional[str]
    case: Optional[dict]
    pair_transactions: Optional[int]
    risk_score: Optional[float]
    decision: Optional[str]
    decision_reason: Optional[str]
    report: Optional[object]
    tool_log: Optional[list]
    investigation_error: Optional[str]
    checks: Optional[list]
    check_error: Optional[str]


def investigator_agent(state: dict) -> dict:
    # The decision is already made, so a failure here only costs the report.
    try:
        reserve_daily_run()
        report, log, _ = investigate(state["store"], state["case"])
    except ClaudeUnavailable as e:
        return {**state, "investigation_error": str(e)}
    return {**state, "report": report, "tool_log": log, "status": "investigation_complete"}


def checker_agent(state: dict) -> dict:
    try:
        checks, _ = check_report(state["report"], state["case"], state["tool_log"])
    except ClaudeUnavailable as e:
        return {**state, "check_error": str(e)}
    return {**state, "checks": checks, "status": "check_complete"}


def after_intake(state: dict) -> str:
    return END if state.get("error") else "analysis"


def after_analysis(state: dict) -> str:
    return END if state.get("error") else "decision"


def after_decision(state: dict) -> str:
    if state["decision"] == "FLAG FOR REVIEW" or state.get("force_investigation"):
        return "investigator"
    return END


def after_investigation(state: dict) -> str:
    return "checker" if state.get("report") else END


def build_graph():
    workflow = StateGraph(FraudState)

    workflow.add_node("intake", intake_agent)
    workflow.add_node("analysis", analysis_agent)
    workflow.add_node("decision", decision_agent)
    workflow.add_node("investigator", investigator_agent)
    workflow.add_node("checker", checker_agent)

    workflow.set_entry_point("intake")
    workflow.add_conditional_edges("intake", after_intake, ["analysis", END])
    workflow.add_conditional_edges("analysis", after_analysis, ["decision", END])
    workflow.add_conditional_edges("decision", after_decision, ["investigator", END])
    workflow.add_conditional_edges("investigator", after_investigation, ["checker", END])
    workflow.add_edge("checker", END)

    return workflow.compile()
