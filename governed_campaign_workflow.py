"""
Governed Campaign Workflow -- Full Runnable Pipeline
=====================================================

If you prefer learning-by-doing, run this file first; otherwise start with
Section 0 in the tutorial.

This is the complete, production-grade version of the governed contact
classification workflow.  It combines everything built across Sections 1-5
of the tutorial into a single runnable script:

  - Structured LLM output via Pydantic (Section 2)
  - LangGraph StateGraph with conditional routing (Section 2-3)
  - Confidence-based eval gate (Section 3)
  - Human-in-the-loop with interrupt() / Command(resume=...) (Section 4)
  - LangSmith tracing and observability (Section 5)

Graph topology:

    START --> classify --> eval_gate --[confidence >= 0.85]--> finalize --> END
                                    +--[confidence <  0.85]--> human_review
                                                                   |
                                                            (interrupt/resume)
                                                                   |
                                                               finalize --> END

Quick usage
-----------
    pip install langchain==1.2.10 langgraph==1.0.8 langchain-openai==1.1.10 \
                langsmith==0.7.3 pydantic==2.12.5 python-dotenv==1.0.1

    # Minimum: set your OpenAI key
    export OPENAI_API_KEY='sk-...'

    # Optional: enable LangSmith tracing
    export LANGCHAIN_API_KEY='lsv2-...'

    # Run the full pipeline demo:
    python governed_campaign_workflow.py

    # Run LangSmith evaluation (requires LANGCHAIN_API_KEY):
    python governed_campaign_workflow.py --eval

    # Run evaluation and apply the recommended threshold to this file:
    python governed_campaign_workflow.py --eval --apply

Required environment variables
------------------------------
    OPENAI_API_KEY          Your OpenAI API key (required)

Optional environment variables
------------------------------
    LANGCHAIN_API_KEY       Your LangSmith API key (enables tracing)
    LANGCHAIN_TRACING_V2    Set to "true" to enable tracing (auto-set by this script)
    LANGCHAIN_PROJECT       LangSmith project name (default: "governed-campaign-workflow")

Pinned dependency versions
--------------------------
    langchain==1.2.10
    langgraph==1.0.8
    langchain-openai==1.1.10
    langsmith==0.7.3
    pydantic==2.12.5
    python-dotenv==1.0.1
"""

import csv
import io
import os
import sys
from pathlib import Path
from typing import Literal, Optional

# ---------------------------------------------------------------------------
# LangSmith tracing -- set BEFORE LangChain imports so tracing callbacks
# are registered at import time.
# ---------------------------------------------------------------------------
os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
os.environ.setdefault("LANGCHAIN_PROJECT", "governed-campaign-workflow")

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from pydantic import BaseModel, Field
from typing_extensions import TypedDict


# ═══════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════

# Load .env from project root (handles OPENAI_API_KEY, LANGCHAIN_API_KEY, etc.)
load_dotenv(Path(__file__).resolve().parent / ".env", override=True)

# Model setup -- gpt-4o-mini is fast, cheap, and sufficient for classification
LLM = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# Confidence threshold for the eval gate.  Classifications scoring below
# this value are routed to human_review for HITL intervention.
CONFIDENCE_THRESHOLD = 0.85

TIER_LABELS = [
    "Enterprise - High Priority",
    "Enterprise - Standard",
    "Mid-Market",
    "SMB",
    "Nurture/Low Priority",
]

# Ground-truth tiers for the demo dataset.  Used to simulate reviewer
# decisions and to measure accuracy -- NOT used during classification.
EXPECTED_TIERS = {
    "C001": "Enterprise - High Priority",    # Clean enterprise, strong signals
    "C002": "Mid-Market",                     # $8.5M, 185 emp, solid mid-market
    "C003": "Enterprise - High Priority",     # $45M, CTO, negotiation stage
    "C004": "SMB",                            # $3.2M, 95 emp, discovery stage
    "C005": "Mid-Market",                     # Tiny but VC-backed, high engagement
    "C006": "Nurture/Low Priority",           # Missing data, cold outbound
    "C007": "Enterprise - Standard",          # Big revenue but non-technical buyer
    "C008": "Nurture/Low Priority",           # Stalled deal, 30 days inactive
    "C009": "Enterprise - Standard",          # Huge company but procurement role
    "C010": "Nurture/Low Priority",           # Completely empty record
}

CSV_PATH = Path(__file__).resolve().parent / "contacts.csv"

# Fallback sample data if contacts.csv is not found
_FALLBACK_CSV = """\
contact_id,name,company,title,annual_revenue,employee_count,last_activity_days,deal_stage,source_channel,notes
C001,Sarah Chen,Meridian Analytics,VP of Engineering,12000000,340,3,evaluation,inbound_demo,"Enterprise prospect, expanding data team"
C002,Marcus Johnson,TechFlow Inc,Director of Operations,8500000,185,7,qualification,webinar,"Interested in workflow automation"
C003,Priya Sharma,DataNova Solutions,CTO,45000000,920,1,negotiation,partner_referral,"Strategic account, multi-year potential"
C004,James O'Brien,Coastal Retail Group,Marketing Manager,3200000,95,14,discovery,content_download,"SMB segment, downloaded whitepaper"
C005,Elena Rodriguez,FreshScale Startup,Founder & CEO,750000,12,2,evaluation,inbound_demo,"Early-stage but high engagement, VC-backed"
C006,David Kim,,Senior Analyst,,,45,discovery,cold_outbound,"Missing company and revenue data"
C007,Rachel Foster,Quantum Logistics,VP of Sales,28000000,610,5,qualification,event_booth,"Large enterprise, but title suggests limited technical authority"
C008,Tom Bradley,NexGen AI,Head of AI,5200000,150,30,stalled,organic_search,"Last activity 30 days ago, was in active pipeline"
C009,Aisha Patel,GlobalTech Partners,Procurement Specialist,95000000,4200,10,negotiation,partner_referral,"Massive company but procurement role typically not decision-maker"
C010,,,,,0,,,,""
"""


# ═══════════════════════════════════════════════════════════════════════════
# Data models
# ═══════════════════════════════════════════════════════════════════════════

class ContactClassification(BaseModel):
    """Structured classification result returned by the LLM."""

    tier: Literal[
        "Enterprise - High Priority",
        "Enterprise - Standard",
        "Mid-Market",
        "SMB",
        "Nurture/Low Priority",
    ]
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score between 0.0 and 1.0")
    reasoning: str = Field(description="Brief explanation for the classification")


class ContactState(TypedDict):
    """Typed state that flows through every node in the graph."""

    contact: dict                      # raw CSV row
    classification: str                # LLM-assigned tier
    confidence: float                  # LLM confidence (0.0 - 1.0)
    reasoning: str                     # LLM explanation
    needs_review: bool                 # set by eval_gate
    flagged_for_review: bool           # set by eval_gate
    reviewer_decision: Optional[str]   # tier override from human reviewer
    reviewer_note: Optional[str]       # free-text reviewer note
    final_tier: str                    # authoritative tier after approve/override


# ═══════════════════════════════════════════════════════════════════════════
# Graph nodes
# ═══════════════════════════════════════════════════════════════════════════

def classify(state: ContactState) -> dict:
    """Classify a contact using the LLM with structured output.

    Calls gpt-4o-mini via .with_structured_output() to get a Pydantic
    ContactClassification object, then unpacks it into state fields.
    """
    contact = state["contact"]
    row_text = "\n".join(f"  {key}: {value}" for key, value in contact.items())

    prompt = (
        f"Based on this contact information, classify them into one of these tiers:\n"
        f"  {', '.join(TIER_LABELS)}\n"
        f"\n"
        f"Contact:\n"
        f"{row_text}\n"
        f"\n"
        f"Return the tier, your confidence score (0.0 to 1.0), and brief reasoning."
    )

    structured_llm = LLM.with_structured_output(ContactClassification)
    result: ContactClassification = structured_llm.invoke(prompt)

    return {
        "classification": result.tier,
        "confidence": result.confidence,
        "reasoning": result.reasoning,
    }


def eval_gate(state: ContactState) -> dict:
    """Check classification confidence against the threshold.

    High confidence  -> auto-approve  (route to finalize)
    Low confidence   -> flag          (route to human_review)
    """
    if state["confidence"] >= CONFIDENCE_THRESHOLD:
        return {"needs_review": False, "flagged_for_review": False}
    else:
        return {"needs_review": True, "flagged_for_review": True}


def human_review(state: ContactState) -> dict:
    """Pause execution and surface a review payload via interrupt().

    When the caller resumes with Command(resume=...), the resume value
    is returned by interrupt() and used to populate reviewer fields.

    interrupt() is idempotent -- retrying this node surfaces the same
    payload without duplicate side-effects.
    """
    review_data = interrupt({
        "contact": state["contact"],
        "proposed_tier": state["classification"],
        "confidence": state["confidence"],
        "reasoning": state["reasoning"],
        "message": "Please review this classification and provide your decision.",
    })

    # After resume, review_data contains the reviewer's response
    return {
        "reviewer_decision": review_data.get("approved_tier", state["classification"]),
        "reviewer_note": review_data.get("reviewer_note", ""),
    }


def finalize(state: ContactState) -> dict:
    """Determine the authoritative final tier.

    If a human reviewer provided a decision, it takes precedence.
    Otherwise the original LLM classification is used.
    """
    reviewer_decision = state.get("reviewer_decision")
    if reviewer_decision:
        return {"final_tier": reviewer_decision}
    else:
        return {"final_tier": state["classification"]}


# ═══════════════════════════════════════════════════════════════════════════
# Graph builder
# ═══════════════════════════════════════════════════════════════════════════

def route_after_eval(state: ContactState) -> str:
    """Conditional routing function for the edge after eval_gate."""
    if state.get("flagged_for_review", False):
        return "human_review"
    return "finalize"


def build_graph():
    """Construct and compile the full governed workflow graph.

    Topology:
        START -> classify -> eval_gate --(high conf)--> finalize -> END
                                       +-(low  conf)--> human_review -> finalize -> END

    Compiled with MemorySaver so interrupt()/Command(resume=...) can
    persist state across the pause/resume boundary.
    """
    builder = StateGraph(ContactState)

    # Nodes
    builder.add_node("classify", classify)
    builder.add_node("eval_gate", eval_gate)
    builder.add_node("human_review", human_review)
    builder.add_node("finalize", finalize)

    # Edges
    builder.add_edge(START, "classify")
    builder.add_edge("classify", "eval_gate")

    builder.add_conditional_edges(
        "eval_gate",
        route_after_eval,
        {
            "finalize": "finalize",
            "human_review": "human_review",
        },
    )

    builder.add_edge("human_review", "finalize")
    builder.add_edge("finalize", END)

    # Compile with in-memory checkpointer for interrupt/resume support
    return builder.compile(checkpointer=MemorySaver())


# ═══════════════════════════════════════════════════════════════════════════
# LangSmith config checker
# ═══════════════════════════════════════════════════════════════════════════

def check_langsmith_config() -> bool:
    """Check LangSmith configuration and print status.

    Returns True if tracing is fully active (env var + API key both set).
    """
    tracing_enabled = os.environ.get("LANGCHAIN_TRACING_V2", "").lower() == "true"
    api_key_set = bool(os.environ.get("LANGCHAIN_API_KEY"))

    if tracing_enabled and api_key_set:
        project = os.environ.get("LANGCHAIN_PROJECT", "default")
        print(f"LangSmith tracing: ENABLED (project: '{project}')")
        return True
    elif tracing_enabled and not api_key_set:
        print("LangSmith tracing: LANGCHAIN_TRACING_V2=true but LANGCHAIN_API_KEY not set.")
        print("  Traces will not be sent. To enable tracing:")
        print("    export LANGCHAIN_API_KEY='lsv2-your-key-here'")
        return False
    else:
        print("LangSmith tracing: DISABLED")
        return False


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def load_contacts() -> list[dict]:
    """Load contacts from CSV, falling back to embedded sample data."""
    if CSV_PATH.exists():
        with open(CSV_PATH, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    else:
        print(f"  contacts.csv not found at {CSV_PATH}")
        print("  Using embedded sample data.\n")
        return list(csv.DictReader(io.StringIO(_FALLBACK_CSV)))


def print_tracing_guide() -> None:
    """Print a guide explaining what to look for in the LangSmith trace."""
    print()
    print("What to look for in your LangSmith trace:")
    print("-" * 41)
    print("1. Run tree: Each contact gets its own run, with child spans for each node")
    print("2. Latency: classify node has the LLM call; eval_gate is near-instant")
    print("3. Token counts: visible in the classify node's LLM child span")
    print("4. Interrupt boundary: human_review shows as a span with the interrupt payload")
    print("5. Resume flow: after Command(resume=...), a new span appears for finalize")
    print("6. Metadata: contact_id, confidence_threshold attached to each run")
    print("7. Compare: auto-approved contacts (3 nodes) vs reviewed contacts (5 spans)")
    print("8. Evaluation: run with --eval to see experiment results alongside traces")
    print()


# ═══════════════════════════════════════════════════════════════════════════
# LangSmith Evaluation (run with --eval flag)
# ═══════════════════════════════════════════════════════════════════════════

def run_evaluation(apply: bool = False) -> float:
    """Run a LangSmith evaluation experiment against the contact dataset.

    Creates a labeled dataset in LangSmith, runs the classifier through
    langsmith.evaluation.evaluate() with custom evaluators, and performs
    a threshold sweep to find the optimal confidence threshold.

    Args:
        apply: If True, update CONFIDENCE_THRESHOLD in this source file
               to the recommended value.

    Returns:
        The recommended threshold (float).

    Requires LANGCHAIN_API_KEY to be set.
    """
    from langsmith import Client
    from langsmith.evaluation import evaluate

    api_key = os.environ.get("LANGCHAIN_API_KEY")
    if not api_key:
        print("ERROR: LANGCHAIN_API_KEY not set. Evaluation requires a LangSmith API key.")
        print("  export LANGCHAIN_API_KEY='lsv2-your-key-here'")
        sys.exit(1)

    print("=" * 70)
    print("  LangSmith Evaluation -- Contact Classifier")
    print("=" * 70)
    print()

    # --- Load contacts ---
    rows = load_contacts()
    print(f"Loaded {len(rows)} contacts\n")

    # --- Step 1: Create dataset ---
    print("Step 1: Creating LangSmith dataset...")
    client = Client()
    dataset_name = "contact-classification-eval"

    try:
        existing = client.read_dataset(dataset_name=dataset_name)
        client.delete_dataset(dataset_id=existing.id)
        print(f"  Deleted existing dataset '{dataset_name}'")
    except Exception:
        pass

    client.create_dataset(
        dataset_name=dataset_name,
        description=(
            "Contact classification evaluation dataset. "
            "Each example contains a contact record as inputs and the "
            "expected tier as the reference output."
        ),
    )

    examples_inputs = []
    examples_outputs = []
    for row in rows:
        contact_id = row.get("contact_id", "???")
        expected_tier = EXPECTED_TIERS.get(contact_id)
        if expected_tier is None:
            continue
        examples_inputs.append(dict(row))
        examples_outputs.append({"expected_tier": expected_tier})

    client.create_examples(
        dataset_name=dataset_name,
        inputs=examples_inputs,
        outputs=examples_outputs,
    )
    print(f"  Created dataset '{dataset_name}' with {len(examples_inputs)} examples\n")

    # --- Step 2: Define target function ---
    def classify_target(inputs: dict) -> dict:
        """Target function for LangSmith evaluate()."""
        row_text = "\n".join(f"  {key}: {value}" for key, value in inputs.items())
        prompt = (
            f"Based on this contact information, classify them into one of these tiers:\n"
            f"  {', '.join(TIER_LABELS)}\n\n"
            f"Contact:\n{row_text}\n\n"
            f"Return the tier, your confidence score (0.0 to 1.0), and brief reasoning."
        )
        structured_llm = LLM.with_structured_output(ContactClassification)
        result = structured_llm.invoke(prompt)
        return {
            "tier": result.tier,
            "confidence": result.confidence,
            "reasoning": result.reasoning,
        }

    # --- Step 3: Define evaluators ---
    def tier_accuracy(outputs: dict, reference_outputs: dict) -> dict:
        predicted = outputs.get("tier", "")
        expected = reference_outputs.get("expected_tier", "")
        return {"key": "tier_accuracy", "score": 1.0 if predicted == expected else 0.0}

    def confidence_calibration(outputs: dict, reference_outputs: dict) -> dict:
        predicted = outputs.get("tier", "")
        expected = reference_outputs.get("expected_tier", "")
        conf = outputs.get("confidence", 0.5)
        correct = predicted == expected
        if correct:
            return {"key": "confidence_calibration", "score": conf}
        else:
            return {"key": "confidence_calibration", "score": 1.0 - conf}

    def overall_accuracy(runs, examples) -> dict:
        correct = 0
        total = 0
        for run, example in zip(runs, examples):
            if run.outputs and example.outputs:
                if run.outputs.get("tier") == example.outputs.get("expected_tier"):
                    correct += 1
                total += 1
        return {"key": "overall_accuracy", "score": correct / total if total > 0 else 0.0}

    # --- Step 4: Run evaluation ---
    print("Step 2: Running evaluation experiment...")
    print("  (Each contact is classified by the LLM and scored by evaluators)\n")

    results = evaluate(
        classify_target,
        data=dataset_name,
        evaluators=[tier_accuracy, confidence_calibration],
        summary_evaluators=[overall_accuracy],
        experiment_prefix="contact-classifier-v1",
    )

    # --- Step 5: Threshold sweep ---
    print("\nStep 3: Threshold sweep...")
    # evaluate() yields ExperimentResultRow objects with .run and .example attrs.
    # Skip rows where the run failed (missing outputs) to avoid biasing the sweep.
    # ExperimentResultRow is a TypedDict with keys "run", "example",
    # "evaluation_results".  Access via dict keys, not attributes.
    eval_data = []
    skipped = 0
    for result in results:
        run = result["run"]
        example = result["example"]
        run_outputs = run.outputs if run else None
        ref_outputs = example.outputs if example else None

        if not run_outputs or not ref_outputs:
            skipped += 1
            continue

        tier = run_outputs.get("tier")
        confidence = run_outputs.get("confidence")
        expected = ref_outputs.get("expected_tier")

        if tier is None or confidence is None or expected is None:
            skipped += 1
            continue

        eval_data.append({
            "tier": tier,
            "confidence": confidence,
            "expected_tier": expected,
            "correct": tier == expected,
        })

    if skipped:
        print(f"  WARNING: {skipped} evaluation row(s) had missing outputs and were excluded.")

    thresholds = [0.70, 0.75, 0.80, 0.85, 0.90]
    print(
        f"\n  | {'Threshold':<9} | {'Auto-approved':<14} | {'Flagged':<8} | "
        f"{'Misclass. caught':<17} | {'Misclass. leaked':<17} |"
    )
    print(
        f"  |{'-' * 11}|{'-' * 16}|{'-' * 10}|{'-' * 19}|{'-' * 19}|"
    )

    best_threshold = CONFIDENCE_THRESHOLD
    best_score = -1.0

    for threshold in thresholds:
        auto = sum(1 for r in eval_data if r["confidence"] >= threshold)
        flagged = sum(1 for r in eval_data if r["confidence"] < threshold)
        caught = sum(1 for r in eval_data if r["confidence"] < threshold and not r["correct"])
        leaked = sum(1 for r in eval_data if r["confidence"] >= threshold and not r["correct"])

        total_misclass = caught + leaked
        catch_rate = caught / total_misclass if total_misclass > 0 else 1.0
        efficiency = auto / len(eval_data) if eval_data else 0.0
        f1_score = 2 * (catch_rate * efficiency) / (catch_rate + efficiency) if (catch_rate + efficiency) > 0 else 0.0

        if f1_score > best_score:
            best_score = f1_score
            best_threshold = threshold

        print(
            f"  | {threshold:<9.2f} | {auto:<14} | {flagged:<8} | "
            f"{caught:<17} | {leaked:<17} |"
        )

    print(f"\n  Recommended threshold: {best_threshold} (best F1-like balance)")
    print(f"  Current CONFIDENCE_THRESHOLD in pipeline: {CONFIDENCE_THRESHOLD}")

    if apply and best_threshold != CONFIDENCE_THRESHOLD:
        if _apply_threshold(best_threshold):
            print(f"  APPLIED: CONFIDENCE_THRESHOLD updated to {best_threshold}")
        else:
            print(f"  WARNING: Could not find CONFIDENCE_THRESHOLD pattern in source file.")
    elif apply:
        print(f"  No change needed: recommended == current ({CONFIDENCE_THRESHOLD})")

    print(f"\n  View full results in LangSmith:")
    print(f"    https://smith.langchain.com/")
    print(f"    Experiment prefix: 'contact-classifier-v1'")
    print(f"    Dataset: 'contact-classification-eval'")
    print()

    return best_threshold


def _apply_threshold(new_threshold: float) -> bool:
    """Rewrite CONFIDENCE_THRESHOLD in this source file.

    Returns True if the replacement was made, False if the pattern was not found.
    """
    import re
    source_path = os.path.abspath(__file__)
    with open(source_path, "r") as f:
        source = f.read()
    pattern = r"^CONFIDENCE_THRESHOLD\s*=\s*[\d.]+"
    if not re.search(pattern, source, flags=re.MULTILINE):
        return False
    updated = re.sub(
        pattern,
        f"CONFIDENCE_THRESHOLD = {new_threshold}",
        source,
        count=1,
        flags=re.MULTILINE,
    )
    with open(source_path, "w") as f:
        f.write(updated)
    return True


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    """Run the full governed campaign workflow demo.

    For each contact:
      1. Invoke the graph (classify -> eval_gate -> conditional routing)
      2. If interrupted, simulate a human reviewer and resume
      3. Collect results

    After processing, print a results table and summary statistics.
    """

    print("=" * 80)
    print("  Governed Campaign Workflow -- Full Pipeline Demo")
    print("=" * 80)
    print()

    # --- LangSmith config check ---
    tracing_active = check_langsmith_config()
    print()

    # --- Build the graph ---
    graph = build_graph()
    print(f"Graph compiled (confidence threshold = {CONFIDENCE_THRESHOLD})")

    # --- Load contacts ---
    rows = load_contacts()
    print(f"Loaded {len(rows)} contacts\n")

    # --- Process each contact ---
    print(f"Processing contacts...\n")
    if tracing_active:
        project = os.environ.get("LANGCHAIN_PROJECT", "default")
        print(f"  Traces -> LangSmith project: '{project}'\n")

    results: list[dict] = []

    for row in rows:
        contact_id = row.get("contact_id", "???")
        name = row.get("name", "unknown")

        # Thread-per-contact keeps checkpoints isolated.
        # Metadata and run_name enrich the LangSmith trace.
        config = {
            "configurable": {"thread_id": f"contact-{contact_id}"},
            "metadata": {
                "contact_id": contact_id,
                "contact_name": name,
                "confidence_threshold": CONFIDENCE_THRESHOLD,
            },
            "run_name": f"classify-{contact_id}",
        }

        # Initial state
        initial_state: ContactState = {
            "contact": row,
            "classification": "",
            "confidence": 0.0,
            "reasoning": "",
            "needs_review": False,
            "flagged_for_review": False,
            "reviewer_decision": None,
            "reviewer_note": None,
            "final_tier": "",
        }

        # First invocation -- may pause at interrupt if confidence < threshold
        result = graph.invoke(initial_state, config=config)

        # Check whether the graph paused at an interrupt
        snapshot = graph.get_state(config)

        if snapshot.next:
            # --- Graph is paused: human review needed ---
            interrupt_payload = None
            if snapshot.tasks:
                for task in snapshot.tasks:
                    if hasattr(task, "interrupts") and task.interrupts:
                        interrupt_payload = task.interrupts[0].value
                        break

            print(f"  INTERRUPT: {contact_id} ({name})")
            if interrupt_payload:
                print(f"    Proposed tier : {interrupt_payload.get('proposed_tier', 'N/A')}")
                print(f"    Confidence    : {interrupt_payload.get('confidence', 'N/A')}")
                print(f"    Reasoning     : {interrupt_payload.get('reasoning', 'N/A')}")

            # Simulate reviewer: compare LLM tier to expected tier and override
            # if the LLM got it wrong, or confirm if it was correct.
            expected_tier = EXPECTED_TIERS.get(contact_id, result.get("classification", ""))
            proposed_tier = result.get("classification", "")

            if proposed_tier != expected_tier:
                reviewer_response = {
                    "approved_tier": expected_tier,
                    "reviewer_note": (
                        f"Override: changed from '{proposed_tier}' to '{expected_tier}'"
                    ),
                }
                print(f"    Reviewer      : OVERRIDE -> {expected_tier}")
            else:
                reviewer_response = {
                    "approved_tier": proposed_tier,
                    "reviewer_note": "Confirmed the proposed classification.",
                }
                print(f"    Reviewer      : CONFIRMED -> {proposed_tier}")

            # Resume the graph with the reviewer's decision
            result = graph.invoke(Command(resume=reviewer_response), config=config)
            print(f"    Final tier    : {result.get('final_tier', 'N/A')}")
            print()

        else:
            # --- Auto-approved: graph completed without interrupt ---
            print(
                f"  AUTO-APPROVED: {contact_id} ({name}): "
                f"{result.get('classification', 'N/A')} "
                f"(confidence: {result.get('confidence', 0.0):.2f}) "
                f"-> {result.get('final_tier', 'N/A')}"
            )

        results.append({
            "contact_id": contact_id,
            "name": name,
            "classified_tier": result.get("classification", ""),
            "confidence": result.get("confidence", 0.0),
            "reasoning": result.get("reasoning", ""),
            "flagged_for_review": result.get("flagged_for_review", False),
            "reviewer_decision": result.get("reviewer_decision"),
            "reviewer_note": result.get("reviewer_note"),
            "final_tier": result.get("final_tier", ""),
        })

    # ------------------------------------------------------------------
    # Results table
    # ------------------------------------------------------------------
    print()
    print("=" * 80)
    print("  Results")
    print("=" * 80)
    print(
        f"| {'ID':<5} | {'Name':<18} | {'LLM Tier':<28} | "
        f"{'Conf':<5} | {'Status':<18} | {'Final Tier':<28} | "
        f"{'Expected':<28} | {'OK?':<4} |"
    )
    print(
        f"|{'-' * 7}|{'-' * 20}|{'-' * 30}|"
        f"{'-' * 7}|{'-' * 20}|{'-' * 30}|"
        f"{'-' * 30}|{'-' * 6}|"
    )

    auto_approved_count = 0
    reviewed_count = 0
    overridden_count = 0
    correct_after_hitl = 0

    for r in results:
        cid = r["contact_id"]
        expected = EXPECTED_TIERS.get(cid, "N/A")
        final_correct = r["final_tier"] == expected
        correct_str = "Yes" if final_correct else "No"

        if r["flagged_for_review"]:
            reviewed_count += 1
            if r["reviewer_decision"] and r["reviewer_decision"] != r["classified_tier"]:
                status = "Reviewed/Override"
                overridden_count += 1
            else:
                status = "Reviewed/Confirmed"
        else:
            status = "Auto-approved"
            auto_approved_count += 1

        if final_correct:
            correct_after_hitl += 1

        print(
            f"| {cid:<5} | {r['name']:<18} | {r['classified_tier']:<28} | "
            f"{r['confidence']:<5.2f} | {status:<18} | {r['final_tier']:<28} | "
            f"{expected:<28} | {correct_str:<4} |"
        )

    # ------------------------------------------------------------------
    # Summary statistics
    # ------------------------------------------------------------------
    total = len(results)
    print()
    print("-" * 80)
    print("  Summary")
    print("-" * 80)
    print(f"  Total contacts          : {total}")
    print(f"  Auto-approved           : {auto_approved_count}")
    print(f"  Sent to human review    : {reviewed_count}")
    print(f"  Reviewer overrides      : {overridden_count}")
    print(f"  Correct after HITL      : {correct_after_hitl}/{total}")
    print(
        f"  Accuracy after HITL     : {correct_after_hitl / total * 100:.1f}%"
        if total > 0 else "  Accuracy after HITL     : N/A"
    )
    print(f"  Confidence threshold    : {CONFIDENCE_THRESHOLD}")
    print()

    # ------------------------------------------------------------------
    # Tracing guide (if applicable)
    # ------------------------------------------------------------------
    if tracing_active:
        project = os.environ.get("LANGCHAIN_PROJECT", "default")
        print(f"  LangSmith traces sent to project: '{project}'")
        print(f"  View at: https://smith.langchain.com/")
        print_tracing_guide()
    else:
        print("  LangSmith tracing was not active for this run.")
        print("  To enable: export LANGCHAIN_API_KEY='lsv2-your-key-here'")
        print()

    print(
        "Methodology: n=10, labels verified by manual review against revenue + "
        "title heuristics. Reviewer decisions simulated using EXPECTED_TIERS "
        "as ground truth."
    )
    print()


if __name__ == "__main__":
    if "--eval" in sys.argv:
        run_evaluation(apply="--apply" in sys.argv)
    else:
        main()
