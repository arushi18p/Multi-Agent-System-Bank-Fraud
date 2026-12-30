# Fraud Analysis App

A multi-agent fraud-review app built on synthetic bank transactions. Fixed rules make each decision, then Claude investigates flagged cases and a second check verifies its report.

**[Live demo](https://multiagentsystem3000.streamlit.app)** · Python, Streamlit, LangGraph, Claude API, scikit-learn, NetworkX, AWS EC2

## How It Works

| Step | What it does |
|---|---|
| 1. Intake | Validates the customer and merchant IDs |
| 2. Analysis | Finds the riskiest transaction between them |
| 3. Decision | Applies fixed rules: APPROVE, FLAG FOR REVIEW or BLOCK |
| 4. Investigator | For flagged cases, Claude gathers evidence and writes a report |
| 5. Checker | A second Claude call checks each claim against the data |

The app also includes:
- **Analyst Chat:** answers questions about a case using the same data tools.
- **Graph search:** compares BFS (fewest hops) with A* (drawn toward risky transactions).
- **Sensitivity tests:** show how both searches respond to noise, node removal and threshold changes.

## Run Locally

```bash
git clone https://github.com/arushi18p/Multi-Agent-System-Bank-Fraud
cd Multi-Agent-System-Bank-Fraud
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Decisions, graph search and sensitivity tests work without an API key. For AI reports and chat, add a [Claude API key](https://platform.claude.com) to a `.env` file:

```
ANTHROPIC_API_KEY=your_key_here
CLAUDE_DAILY_LIMIT=10
```

## Results

A Random Forest scores each transaction's risk. On 4,000 held-out transactions, 53 of them fraud:

| | Blocked or flagged | Approved |
|---|---|---|
| Fraud | 37 | 16 |
| Legitimate | 8 | 3,939 |

## Security

- **AI can't change decisions.** Rules run first, and a Claude outage only costs the report.
- **Read-only tools.** Claude can look up transactions and nothing else.
- **No label leakage.** The dataset's fraud label is removed before any agent sees the data.
- **Input validation.** IDs are length-limited, cleaned and checked for common injection phrases.
- **Usage limits.** Runs and chat questions are capped per minute, and Claude use is capped per day.
- **Secrets stay out of the code.** Keys live in a gitignored `.env` or Streamlit secrets.

## Deployment

| | AWS EC2 | Streamlit Cloud |
|---|---|---|
| Purpose | Self-managed hosting | Public demo |
| Setup | t2.micro, Ubuntu, `nohup` | Auto-deploys from this repo |
| Secrets | `.env` on the server | Streamlit secrets manager |

The EC2 instance is stopped when not in use.

## Tests

```bash
python -m unittest                    # offline and free
python -m evals.run_eval --limit 5    # calls Claude and is billed
```

The evaluation set has 50 held-out transactions, weighted toward hard cases.

## Limitations and Next Steps

- The model still misses 16 of 53 frauds; adding transaction category as a feature is the next step.
- Usage limits are shared by all visitors and reset on restart.
- On EC2, restrict SSH to one IP address and add HTTPS.
- Move Claude access to Amazon Bedrock with an IAM role.

Data: [BankSim](https://www.kaggle.com/datasets/ealaxi/banksim1), a synthetic dataset with no real customer information.
