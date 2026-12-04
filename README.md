# NeuroRoute: Self-Optimizing AI Inference Architecture

Most AI apps send every request through the same fixed pipeline (`Input → Model → Output`). Easy questions then waste a large model, while hard ones get no extra checking. NeuroRoute decides **for each query** how much model, retrieval, tool use and verification it needs, and escalates only when its confidence is low.

## How it works

```
Input → Complexity Estimator → simple   : small model + quick check
                             → moderate : retrieval (ChromaDB) + medium model + check
                             → hard     : retrieval + large model + verifier (+ one revision)
                                   ↓
                          Confidence Check
             confident → answer        low → escalate one level
                                       (stops at "hard" or when the cost budget is used up)
```

| Component | File | What it does |
|---|---|---|
| Complexity estimator | `neuroroute/estimator.py` | Scores the query (length, "why/compare/step by step", calculations, several questions) and checks if it matches the knowledge base with a local embedding search. Picks the starting level and explains why. |
| Calculator tool | `neuroroute/tools.py` | Finds arithmetic in the question and evaluates it safely (AST, no `eval`). The result is given to the model. |
| Retrieval | `neuroroute/retriever.py` | ChromaDB with local embeddings over `data/docs/`. Used only when the query is about the documents. |
| Routes | `neuroroute/router.py` | LangGraph state graph with `simple`, `moderate`, `hard` and `check` nodes. |
| Confidence check | `neuroroute/confidence.py` | Combines a verifier model's score, the model's own confidence, hedging detection ("I don't know") and retrieval similarity. A hedging answer is capped so it always escalates. |
| Cost & latency tracking | `neuroroute/llm.py`, `neuroroute/logger.py` | Every call records tokens, latency and estimated cost. Every request is logged to SQLite. |
| Baseline | `neuroroute/baseline.py` | Fixed pipeline for comparison: always retrieval + the large model. |
| Evaluation | `neuroroute/evaluate.py` | Runs the test set through both and compares accuracy, latency and cost. |
| Dashboard | `app.py` | Streamlit UI: ask a question, see the route taken, compare with the baseline, view evaluation results and history. |

### Models (Groq)

| Level | Default model |
|---|---|
| Small | `openai/gpt-oss-20b` |
| Medium | `qwen/qwen3.8-27b` |
| Large | `openai/gpt-oss-120b` |

Models and prices can be changed in `.env` without touching code. Prices are per-token estimates. Check [Groq's model list](https://console.groq.com/docs/models) and pricing page before running.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then put your GROQ_API_KEY in .env
```

## Usage

Ask one question in the terminal (add `--baseline` to compare):

```bash
python -m neuroroute.cli "What is the Quillon Cloud API rate limit for the Team plan?" --baseline
```

Run the dashboard:

```bash
streamlit run app.py
```

Run the evaluation. Use `dev` questions while tuning, and keep `test` questions for the final numbers:

```bash
python -m neuroroute.evaluate --split dev
python -m neuroroute.evaluate --split test
```

Results are saved in `results/` as a CSV (each question) and a JSON summary. The dashboard's Evaluation tab shows them.

Run the offline tests, which need no API key:

```bash
pytest
```

## Test data

- `data/docs/`: documentation for **Quillon Cloud**, a fictional company created for this project (plans, refunds, SLA, support, security).
- `data/testset.jsonl`: 46 questions in three groups: general knowledge (16), document lookups (16) and multi-step reasoning (14). They are split into `dev` (tuning) and `test` (final results). Answers are graded by required keywords, with alternatives separated by `|`.

## Results

_Fill in after running `python -m neuroroute.evaluate --split test`._

| Metric | NeuroRoute | Baseline (always large) |
|---|---|---|
| Accuracy | | |
| Avg latency | | |
| p95 latency | | |
| Total est. cost | | |
| Escalation rate | | n/a |

## Limitations

- The complexity estimator uses rules. A trained classifier would route better.
- The verifier is another LLM, so it can also be wrong.
- Costs are estimates from configured per-token prices, not billing data.
- Keyword grading can miss correct answers phrased differently. Check the per-question CSV.

## Third-party tools and models

Groq API (Llama 3.1 8B, Llama 4 Scout, Llama 3.3 70B), LangGraph, ChromaDB (with its default all-MiniLM-L6-v2 ONNX embedding model), Streamlit, pandas, python-dotenv, pytest. AI coding assistance was used during development.
