"""Score the investigator and checker on saved held-out cases.

    python -m evals.run_eval --build        # recreate cases.json (free)
    python -m evals.run_eval --limit 5      # quick paid check
    python -m evals.run_eval --limit 50     # full paid run

Labels are used only here, for scoring. They are never sent to Claude.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from agents.checker_agent import check_report, unmatched_numbers
from agents.claude_client import ClaudeUnavailable
from agents.decision_agent import decision_agent
from agents.investigator_agent import investigate
from agents.transaction_store import TransactionStore

HERE = Path(__file__).parent
CASES = HERE / "cases.json"
RESULTS = HERE / "results.json"
# (decision, fraud label): number of cases. Weighted towards the hard ones.
MIX = {("FLAG FOR REVIEW", 1): 4, ("FLAG FOR REVIEW", 0): 4, ("BLOCK", 0): 4,
       ("APPROVE", 1): 16, ("BLOCK", 1): 10, ("APPROVE", 0): 12}


def load():
    return pd.read_csv(HERE.parent / "data/processed/banksim_risk_scored.csv")


def build_cases():
    from sklearn.model_selection import train_test_split
    df = load()
    # Same split as src/model.py, so the risk model never trained on these rows.
    _, held_out = train_test_split(df, test_size=0.2, random_state=42)
    decisions = held_out["risk_score_scaled"].map(lambda r: decision_agent({"risk_score": r})["decision"])
    cases = []
    for (decision, label), n in MIX.items():
        pool = held_out[(decisions == decision) & (held_out["fraud"] == label)]
        for i in pool.sample(min(n, len(pool)), random_state=42).index:
            cases.append({"transaction_id": int(i), "decision": decision, "fraud": label})
    # Shuffle so that --limit gives a mixed sample.
    cases = pd.DataFrame(cases).sample(frac=1, random_state=42).to_dict("records")
    CASES.write_text(json.dumps(cases, indent=1) + "\n")
    print(f"Wrote {len(cases)} cases to {CASES}")


def run_case(store, item):
    case = store.get(item["transaction_id"])
    try:
        report, log, cost = investigate(store, case)
    except ClaudeUnavailable as e:
        return {**item, "error": str(e)}
    result = {**item, "report": report.model_dump(), "tools": [t["tool"] for t in log], "cost": cost,
              "unmatched_numbers": unmatched_numbers(report, case, log)}
    try:
        result["checks"], check_cost = check_report(report, case, log)
        result["cost"] += check_cost
    except ClaudeUnavailable as e:
        result["check_error"] = str(e)
    return result


def summarize(results):
    done = [r for r in results if "report" in r]
    print(f"\nReports completed: {len(done)}/{len(results)}")
    for r in results:
        if "error" in r or "check_error" in r:
            print(f"  case {r['transaction_id']}: {r.get('error') or r['check_error']}")
    if not done:
        return
    checks = [c for r in done for c in r.get("checks", [])]
    bad = [c for c in checks if c["verdict"] != "supported"]
    print(f"Claims supported by the data: {len(checks) - len(bad)}/{len(checks)}")
    for c in bad:
        print(f"  {c['verdict']}: {c['claim']} ({c['reason']})")
    print(f"Reports quoting a number not in the data: {sum(bool(r['unmatched_numbers']) for r in done)}/{len(done)}")
    print("\nRecommendation vs actual label:")
    table = pd.DataFrame([{"actual": "fraud" if r["fraud"] else "not fraud", "rules": r["decision"],
                           "claude": r["report"]["recommended_action"]} for r in done])
    print(pd.crosstab([table["actual"], table["rules"]], table["claude"]))
    print(f"\nApproximate cost: ${sum(r['cost'] for r in done):.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true", help="recreate cases.json and exit")
    p.add_argument("--limit", type=int, default=5, help="number of cases to run")
    args = p.parse_args()
    if args.build:
        build_cases()
    else:
        store = TransactionStore(load())
        cases = json.loads(CASES.read_text())[:args.limit]
        with ThreadPoolExecutor(max_workers=5) as pool:
            results = list(pool.map(lambda c: run_case(store, c), cases))
        RESULTS.write_text(json.dumps(results, indent=1))
        summarize(results)
        print(f"Details: {RESULTS}")
