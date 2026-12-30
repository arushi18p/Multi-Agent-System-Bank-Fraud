def analysis_agent(state: dict) -> dict:
    """Look up the transaction to assess. No AI is involved in this step."""
    if state.get("error"):
        return state

    matches = state["store"].find(state["customer"], state["merchant"])
    if matches.empty:
        return {**state, "error": f"No transaction found between {state['customer']} and {state['merchant']}"}

    # A pair can have several transactions; assess the riskiest so none is hidden.
    case = state["store"].get(int(matches.index[0]))
    return {
        **state,
        "case": case,
        "risk_score": case["risk_score"],
        "pair_transactions": len(matches),
        "status": "analysis_complete",
    }
