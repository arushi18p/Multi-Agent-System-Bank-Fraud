"""Read-only transaction lookups, and the tools that expose them to Claude.

The dataset's `fraud` label is dropped on load, so no agent can see the answer.
"""
import json

import pandas as pd
from anthropic import beta_tool

RISKY = 0.5
PUBLIC_COLS = ["transaction_id", "step", "customer", "merchant", "category", "amount", "risk_score"]


class TransactionStore:
    def __init__(self, df: pd.DataFrame):
        data = df[["step", "customer", "merchant", "category", "amount"]].copy()
        data["risk_score"] = df["risk_score_scaled"].round(4)
        data.insert(0, "transaction_id", df.index)
        self.data = data

    def find(self, customer: str, merchant: str) -> pd.DataFrame:
        """All transactions between the pair, riskiest first."""
        d = self.data
        hits = d[(d["customer"] == customer) & (d["merchant"] == merchant)]
        return hits.sort_values(["risk_score", "step"], ascending=False)

    def get(self, transaction_id: int) -> dict:
        return _records(self.data.loc[[transaction_id]])[0]


def _records(rows: pd.DataFrame) -> list[dict]:
    return json.loads(rows[PUBLIC_COLS].to_json(orient="records"))


def _summary(rows: pd.DataFrame) -> dict:
    return {
        "transactions": int(len(rows)),
        "median_amount": round(float(rows["amount"].median()), 2),
        "mean_amount": round(float(rows["amount"].mean()), 2),
        "max_amount": round(float(rows["amount"].max()), 2),
        "transactions_with_risk_over_0.5": int((rows["risk_score"] > RISKY).sum()),
    }


def build_tools(store: TransactionStore, case: dict | None = None, log: list | None = None):
    """Make the tools for one run. Each call is appended to `log`.

    With a case, tools see only other transactions up to that day (`step`), so an
    investigation cannot use information from the future.
    """
    data = store.data
    if case:
        data = data[(data["step"] <= case["step"]) & (data.index != case["transaction_id"])]
    log = [] if log is None else log

    def finish(tool: str, inputs: dict, result: dict) -> str:
        log.append({"tool": tool, "input": inputs, "result": result})
        return json.dumps(result)

    @beta_tool
    def get_customer_history(customer: str) -> str:
        """Get a customer's transaction summary, categories used and 15 latest transactions.

        Args:
            customer: Customer ID, starting with C.
        """
        rows = data[data["customer"] == customer]
        if rows.empty:
            result = {"found": False, "note": "No other transactions on record for this customer."}
        else:
            result = {"found": True, **_summary(rows),
                      "categories": {k: int(v) for k, v in rows["category"].value_counts().items()},
                      "latest": _records(rows.sort_values("step", ascending=False).head(15))}
        return finish("get_customer_history", {"customer": customer}, result)

    @beta_tool
    def get_merchant_stats(merchant: str) -> str:
        """Get a merchant's transaction summary, customer count and share of risky transactions.

        Args:
            merchant: Merchant ID, starting with M.
        """
        rows = data[data["merchant"] == merchant]
        if rows.empty:
            result = {"found": False, "note": "No other transactions on record for this merchant."}
        else:
            result = {"found": True, **_summary(rows),
                      "unique_customers": int(rows["customer"].nunique()),
                      "share_with_risk_over_0.5": round(float((rows["risk_score"] > RISKY).mean()), 4),
                      "categories": sorted(rows["category"].unique().tolist())}
        return finish("get_merchant_stats", {"merchant": merchant}, result)

    @beta_tool
    def compare_to_category(category: str, amount: float) -> str:
        """Compare an amount with other transactions in the same category.

        Args:
            category: Category name exactly as it appears in the data, e.g. es_travel.
            amount: Amount to compare.
        """
        rows = data[data["category"] == category]
        if rows.empty:
            result = {"found": False, "note": "No other transactions in this category."}
        else:
            result = {"found": True, **_summary(rows),
                      "percent_of_transactions_below_amount":
                          round(float((rows["amount"] < amount).mean() * 100), 1),
                      "times_median": round(float(amount / max(rows["amount"].median(), 0.01)), 2)}
        return finish("compare_to_category", {"category": category, "amount": amount}, result)

    @beta_tool
    def find_risky_neighbors(customer: str) -> str:
        """Find risky activity linked to a customer in the transaction graph: risky
        transactions by other customers at the merchants this customer has used.

        Args:
            customer: Customer ID, starting with C.
        """
        merchants = set(data.loc[data["customer"] == customer, "merchant"])
        if case and case["customer"] == customer:
            merchants.add(case["merchant"])
        risky = data[data["merchant"].isin(merchants) & (data["customer"] != customer)
                     & (data["risk_score"] > RISKY)]
        result = {"merchants_used": sorted(merchants),
                  "risky_transactions_by_others": int(len(risky)),
                  "other_customers_with_risky_transactions": int(risky["customer"].nunique()),
                  "riskiest": _records(risky.sort_values("risk_score", ascending=False).head(10))}
        return finish("find_risky_neighbors", {"customer": customer}, result)

    return [get_customer_history, get_merchant_stats, compare_to_category, find_risky_neighbors]
