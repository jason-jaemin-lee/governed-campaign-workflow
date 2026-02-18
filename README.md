# Governed Campaign Workflow

**Turn complexity into confidence — from a naive LLM call to a production-grade pipeline with eval gates, human review, and LangSmith evaluation.**

---

Most LangChain tutorials stop at "call the LLM." This one keeps going — through the messy middle where you need to trust the output before it hits your CRM.

You'll build a contact classification pipeline that evolves across five sections, each adding a governance mechanism that makes the system more trustworthy:

```
Section 1: Raw LLM call           → "It works on my laptop"
Section 2: StateGraph + Pydantic  → Structured, typed, extensible
Section 3: LangSmith Evaluation   → Data-driven threshold calibration
Section 4: Human-in-the-Loop      → interrupt() / Command(resume=...)
Section 5: LangSmith Tracing      → Full observability across every node
```

By the end, misclassifications are caught by an eval gate calibrated on real evaluation data, edge cases are routed to a human reviewer, and every decision is traceable in LangSmith.

## The Problem

You have 10 sales contacts. An LLM classifies each one into tiers: Enterprise, Mid-Market, SMB, or Nurture. The naive approach gets ~70% right. The other 30% — overconfident wrong answers, missing data, stalled deals — silently flow into your pipeline.

This tutorial builds the mechanisms to catch them.

## Quick Start

```bash
git clone https://github.com/jason-jaemin-lee/governed-campaign-workflow.git
cd governed-campaign-workflow
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your OPENAI_API_KEY (required) and LANGCHAIN_API_KEY (optional)
```

### Run the full pipeline

```bash
python governed_campaign_workflow.py
```

This runs all five sections combined: classifies 10 contacts, routes low-confidence results to simulated human review, and prints a results table with accuracy metrics.

### Run the LangSmith evaluation

```bash
# Requires LANGCHAIN_API_KEY
python governed_campaign_workflow.py --eval
```

Creates a labeled dataset in LangSmith, runs the classifier through `evaluate()` with custom evaluators, and sweeps thresholds to find the optimal confidence gate.

## What Each Section Builds

| Section | Script | What It Adds |
|---------|--------|-------------|
| 1. Naive Classifier | `sections/section_1_naive.py` | Single LLM call. No structure, no confidence, no safety net. |
| 2. StateGraph Refactor | `sections/section_2_graph.py` | LangGraph `StateGraph`, Pydantic structured output, typed state. |
| 3. Eval Gate + Evaluation | `sections/section_3_eval.py` | LangSmith dataset, custom evaluators, threshold sweep, eval gate. |
| 4. Human-in-the-Loop | `sections/section_4_hitl.py` | `interrupt()` pauses for review. `Command(resume=...)` continues. |
| 5. LangSmith Tracing | `sections/section_5_traced.py` | Metadata-enriched traces, named runs, observability annotations. |

Every script is standalone — run any section independently.

## Architecture

```
START → classify → eval_gate ─── confidence ≥ threshold ──→ finalize → END
                       │
                       └── confidence < threshold ──→ human_review ──→ finalize → END
                                                         │
                                                    (interrupt / resume)
```

**Three governance mechanisms work together:**
- **Eval gate** (Section 3): Routes low-confidence classifications to review. Threshold is calibrated from LangSmith evaluation data, not hardcoded.
- **Human review** (Section 4): `interrupt()` surfaces the proposed tier, confidence, and reasoning. The reviewer confirms or overrides. `Command(resume=...)` continues the graph.
- **Tracing** (Section 5): Every classification, routing decision, and reviewer action is captured in LangSmith. Audit any decision. Detect confidence drift over time.

### Auto-approved trace (C003 — high confidence)

![LangSmith trace for C003 showing classify, eval_gate, route_after_eval, and finalize nodes](tutorial/assets/traces.png)

### Interrupted trace (C006 — flagged for human review)

![LangSmith trace for C006 showing classify, eval_gate, route_after_eval, and human_review nodes with interrupt boundary](tutorial/assets/trace2.png)

## LangSmith Evaluation (Section 3)

Section 3 replaces guesswork with data. Instead of hardcoding a confidence threshold, you:

1. **Create a labeled dataset** — 10 contacts with human-verified expected tiers
2. **Define custom evaluators** — `tier_accuracy` (did it get the right tier?) and `confidence_calibration` (does confidence track correctness?)
3. **Run an experiment** — `langsmith.evaluation.evaluate()` scores every prediction
4. **Sweep thresholds** — find the one that catches the most misclassifications with the fewest unnecessary flags

### Labeled dataset in LangSmith

![LangSmith dataset showing 10 contact examples with reference output tiers](tutorial/assets/examples.png)

### Experiment results with custom evaluators

![LangSmith experiment results showing tier_accuracy and confidence_calibration scores per contact, with color-coded pass/fail](tutorial/assets/dataset.png)

```
| Threshold | Auto-approved | Flagged | Misclass. caught | Misclass. leaked |
|-----------|---------------|---------|------------------|------------------|
| 0.70      | 10            | 0       | 0                | 2                |
| 0.85      | 10            | 0       | 0                | 2                |
| 0.90      | 4             | 6       | 2                | 0                |
```

## Sample Data

[`contacts.csv`](contacts.csv) contains 10 records designed to exercise different failure modes:

| Contact | Challenge |
|---------|-----------|
| C001 Sarah Chen | Clean enterprise signal |
| C005 Elena Rodriguez | Tiny company but VC-backed founder — traps revenue-fixated classifiers |
| C007 Rachel Foster | $28M revenue but VP of Sales has no technical authority |
| C008 Tom Bradley | Deal stalled 30 days — the LLM ignores deal momentum |
| C009 Aisha Patel | $95M company but procurement role is not a decision-maker |
| C010 (empty) | Completely missing record |

## Tech Stack

| Package | Version | Role |
|---------|---------|------|
| `langchain` | 1.2.10 | Core LLM orchestration |
| `langgraph` | 1.0.8 | StateGraph, conditional routing, interrupt/resume |
| `langchain-openai` | 1.1.10 | ChatOpenAI with structured output |
| `langsmith` | 0.7.3 | Evaluation, tracing, datasets |
| `pydantic` | 2.12.5 | Structured output schema with validation |

## Tutorial

The full prose tutorial with explanations, code walkthrough, and extension challenges is in [`tutorial/governed-campaign-workflow.mdx`](tutorial/governed-campaign-workflow.mdx).

## Environment Setup

```bash
cp .env.example .env
```

```env
# Required
OPENAI_API_KEY=sk-your-openai-api-key-here

# Optional — enables LangSmith tracing + evaluation
LANGCHAIN_API_KEY=lsv2-your-langsmith-api-key-here
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=governed-campaign-workflow
```

> `.env` is gitignored. Never commit real keys.

## License

MIT
