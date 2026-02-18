"""
Milestone 1.3 -- Evaluation Gate with LangSmith Evaluation
==========================================================

This script builds on the LangGraph StateGraph from Milestone 1.2 by adding a
real evaluation pipeline powered by LangSmith's `evaluate()` API.

Instead of hardcoding a confidence threshold, this section:

  1. Creates a **labeled dataset** in LangSmith from contacts.csv with expected
     tiers as reference outputs.
  2. Defines a **target function** that classifies each contact through the LLM.
  3. Runs **custom evaluators** (tier_accuracy, confidence_calibration) and a
     **summary evaluator** (overall_accuracy) via `langsmith.evaluation.evaluate()`.
  4. Performs a **threshold sweep** against the evaluation results to find the
     optimal confidence threshold that balances auto-approvals vs caught
     misclassifications.
  5. Builds the same **StateGraph with eval_gate** -- but the threshold is now
     data-driven, derived from the evaluation experiment.

Graph structure (unchanged from the original Section 3):

    START --> classify --> eval_gate --[confidence >= THRESHOLD]--> auto_output --> END
                                    +--[confidence <  THRESHOLD]--> flagged_output --> END

Key improvements over the original Section 3:
  - Threshold is calibrated from evaluation data, not hardcoded
  - Custom evaluators measure tier accuracy and confidence calibration
  - LangSmith dataset provides a reusable labeled benchmark
  - Evaluation experiment is viewable in the LangSmith UI

What this version does NOT yet have (coming in later milestones):
  - No human-in-the-loop interrupt (Section 4)
  - No advanced prompt engineering for edge cases

Usage
-----
    # Run evaluation + threshold sweep + graph demo:
    python sections/section_3_eval.py

    # Requires LANGCHAIN_API_KEY for LangSmith evaluation:
    export LANGCHAIN_API_KEY='lsv2-...'
"""

import csv
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Load API key from .env at project root
load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

CSV_PATH = Path(__file__).resolve().parent.parent / "contacts.csv"
GRAPH_PNG_PATH = (
    Path(__file__).resolve().parent.parent / "tutorial" / "assets" / "graph_eval.png"
)

TIER_LABELS = [
    "Enterprise - High Priority",
    "Enterprise - Standard",
    "Mid-Market",
    "SMB",
    "Nurture/Low Priority",
]

LLM = ChatOpenAI(model="gpt-4o-mini", temperature=0)


# ---------------------------------------------------------------------------
# Pydantic model for structured LLM output
# ---------------------------------------------------------------------------

class ContactClassification(BaseModel):
    """Structured classification result from the LLM."""

    tier: Literal[
        "Enterprise - High Priority",
        "Enterprise - Standard",
        "Mid-Market",
        "SMB",
        "Nurture/Low Priority",
    ]
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score between 0.0 and 1.0")
    reasoning: str = Field(description="Brief explanation for the classification")


# ---------------------------------------------------------------------------
# State definition
# ---------------------------------------------------------------------------

class ContactState(TypedDict):
    """Typed state that flows through the graph."""

    contact: dict
    classification: str
    confidence: float
    reasoning: str
    needs_review: bool
    flagged_for_review: bool  # set by eval_gate


# ---------------------------------------------------------------------------
# Expected tiers (ground truth for evaluation)
# ---------------------------------------------------------------------------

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


# ═══════════════════════════════════════════════════════════════════════════
# LangSmith Evaluation
# ═══════════════════════════════════════════════════════════════════════════

def create_dataset(rows: list[dict]) -> str:
    """Create (or reuse) a LangSmith dataset from contacts.csv rows.

    Each example has the full contact row as inputs and the expected tier
    as the reference output.

    Returns the dataset name.
    """
    from langsmith import Client

    client = Client()
    dataset_name = "contact-classification-eval"

    # Delete existing dataset if present so we get a clean slate
    try:
        existing = client.read_dataset(dataset_name=dataset_name)
        client.delete_dataset(dataset_id=existing.id)
        print(f"  Deleted existing dataset '{dataset_name}'")
    except Exception:
        pass  # Dataset doesn't exist yet

    dataset = client.create_dataset(
        dataset_name=dataset_name,
        description=(
            "Contact classification evaluation dataset. "
            "Each example contains a contact record as inputs and the "
            "expected tier as the reference output."
        ),
    )

    examples = []
    for row in rows:
        contact_id = row.get("contact_id", "???")
        expected_tier = EXPECTED_TIERS.get(contact_id)
        if expected_tier is None:
            continue
        examples.append({
            "inputs": dict(row),  # full contact record
            "outputs": {"expected_tier": expected_tier},
        })

    client.create_examples(
        dataset_name=dataset_name,
        inputs=[e["inputs"] for e in examples],
        outputs=[e["outputs"] for e in examples],
    )

    print(f"  Created dataset '{dataset_name}' with {len(examples)} examples")
    return dataset_name


def classify_target(inputs: dict) -> dict:
    """Target function for LangSmith evaluate().

    Takes a contact record (the inputs from the dataset) and returns
    the classification result.
    """
    row_text = "\n".join(f"  {key}: {value}" for key, value in inputs.items())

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
        "tier": result.tier,
        "confidence": result.confidence,
        "reasoning": result.reasoning,
    }


# ---------------------------------------------------------------------------
# Custom evaluators
# ---------------------------------------------------------------------------

def tier_accuracy(outputs: dict, reference_outputs: dict) -> dict:
    """Compare predicted tier to expected tier (binary score).

    Returns 1.0 if the predicted tier matches the expected tier, 0.0 otherwise.
    """
    predicted = outputs.get("tier", "")
    expected = reference_outputs.get("expected_tier", "")
    return {
        "key": "tier_accuracy",
        "score": 1.0 if predicted == expected else 0.0,
    }


def confidence_calibration(outputs: dict, reference_outputs: dict) -> dict:
    """Check if confidence aligns with correctness.

    - Correct + high confidence = good (score = confidence)
    - Wrong + high confidence = bad (score = 1.0 - confidence, penalizes
      overconfident wrong answers)
    """
    predicted = outputs.get("tier", "")
    expected = reference_outputs.get("expected_tier", "")
    conf = outputs.get("confidence", 0.5)
    correct = predicted == expected

    if correct:
        return {"key": "confidence_calibration", "score": conf}
    else:
        return {"key": "confidence_calibration", "score": 1.0 - conf}


# ---------------------------------------------------------------------------
# Summary evaluator
# ---------------------------------------------------------------------------

def overall_accuracy(runs, examples) -> dict:
    """Compute overall tier accuracy across all examples."""
    correct = 0
    total = 0
    for run, example in zip(runs, examples):
        if run.outputs and example.outputs:
            predicted = run.outputs.get("tier", "")
            expected = example.outputs.get("expected_tier", "")
            if predicted == expected:
                correct += 1
            total += 1

    return {
        "key": "overall_accuracy",
        "score": correct / total if total > 0 else 0.0,
    }


def run_evaluation(dataset_name: str) -> list[dict]:
    """Run the LangSmith evaluation experiment.

    Returns a list of result dicts with tier, confidence, and correctness
    for use in the threshold sweep.
    """
    from langsmith.evaluation import evaluate

    print("\n  Running LangSmith evaluation experiment...")
    print("  (Each contact is classified by the LLM and scored by evaluators)\n")

    results = evaluate(
        classify_target,
        data=dataset_name,
        evaluators=[tier_accuracy, confidence_calibration],
        summary_evaluators=[overall_accuracy],
        experiment_prefix="contact-classifier-v1",
    )

    # Collect results for threshold sweep
    # evaluate() yields ExperimentResultRow objects with .run and .example attrs.
    # Skip rows where the run failed (missing outputs) to avoid biasing the sweep.
    # ExperimentResultRow is a TypedDict with keys "run", "example",
    # "evaluation_results".  Access via dict keys, not attributes.
    eval_results = []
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

        eval_results.append({
            "tier": tier,
            "confidence": confidence,
            "expected_tier": expected,
            "correct": tier == expected,
        })

    if skipped:
        print(f"  WARNING: {skipped} evaluation row(s) had missing outputs and were excluded.")

    return eval_results


def threshold_sweep(eval_results: list[dict]) -> float:
    """Sweep thresholds against evaluation results to find the optimal one.

    Prints a table showing, for each threshold:
      - How many contacts would be auto-approved
      - How many would be flagged for review
      - How many misclassifications would be caught by flagging
      - How many misclassifications would slip through (auto-approved but wrong)

    Returns the recommended threshold.
    """
    thresholds = [0.70, 0.75, 0.80, 0.85, 0.90]

    print("\n  Threshold Sweep Results")
    print(
        f"  | {'Threshold':<9} | {'Auto-approved':<14} | {'Flagged':<8} | "
        f"{'Misclass. caught':<17} | {'Misclass. leaked':<17} | {'F1-like':<8} |"
    )
    print(
        f"  |{'-' * 11}|{'-' * 16}|{'-' * 10}|"
        f"{'-' * 19}|{'-' * 19}|{'-' * 10}|"
    )

    best_threshold = 0.85
    best_score = -1.0

    for threshold in thresholds:
        auto_approved = 0
        flagged = 0
        misclass_caught = 0
        misclass_leaked = 0

        for r in eval_results:
            if r["confidence"] >= threshold:
                auto_approved += 1
                if not r["correct"]:
                    misclass_leaked += 1
            else:
                flagged += 1
                if not r["correct"]:
                    misclass_caught += 1

        # Score: maximize caught misclassifications while minimizing unnecessary flags
        total_misclass = misclass_caught + misclass_leaked
        catch_rate = misclass_caught / total_misclass if total_misclass > 0 else 1.0
        efficiency = auto_approved / len(eval_results) if eval_results else 0.0
        # F1-like balance between catch rate and efficiency
        if catch_rate + efficiency > 0:
            f1_score = 2 * (catch_rate * efficiency) / (catch_rate + efficiency)
        else:
            f1_score = 0.0

        if f1_score > best_score:
            best_score = f1_score
            best_threshold = threshold

        print(
            f"  | {threshold:<9.2f} | {auto_approved:<14} | {flagged:<8} | "
            f"{misclass_caught:<17} | {misclass_leaked:<17} | {f1_score:<8.3f} |"
        )

    print(f"\n  Recommended threshold: {best_threshold} (best F1-like balance)")
    return best_threshold


# ═══════════════════════════════════════════════════════════════════════════
# Graph nodes (same eval_gate logic, but threshold is now data-driven)
# ═══════════════════════════════════════════════════════════════════════════

def classify(state: ContactState) -> dict:
    """Classify a contact using the LLM with structured output."""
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


def make_eval_gate(threshold: float):
    """Create an eval_gate node with the given (data-driven) threshold."""

    def eval_gate(state: ContactState) -> dict:
        """Evaluate classification confidence against the calibrated threshold."""
        if state["confidence"] >= threshold:
            return {"needs_review": False, "flagged_for_review": False}
        else:
            return {"needs_review": True, "flagged_for_review": True}

    return eval_gate


def auto_output(state: ContactState) -> dict:
    """Print result for an auto-approved contact."""
    contact = state["contact"]
    contact_id = contact.get("contact_id", "???")
    name = contact.get("name", "unknown")

    print(
        f"  AUTO-APPROVED: {contact_id} ({name}): "
        f"{state['classification']} "
        f"(confidence: {state['confidence']:.2f}) "
        f"-- {state['reasoning']}"
    )
    return {}


def flagged_output(state: ContactState) -> dict:
    """Print result for a contact flagged for human review."""
    contact = state["contact"]
    contact_id = contact.get("contact_id", "???")
    name = contact.get("name", "unknown")

    print(
        f"  FLAGGED FOR REVIEW: {contact_id} ({name}): "
        f"{state['classification']} "
        f"(confidence: {state['confidence']:.2f}) "
        f"-- {state['reasoning']}"
    )
    return {}


# ---------------------------------------------------------------------------
# Conditional routing function
# ---------------------------------------------------------------------------

def route_after_eval(state: ContactState) -> str:
    """Return the next node name based on the eval_gate decision."""
    if state.get("flagged_for_review", False):
        return "flagged_output"
    else:
        return "auto_output"


# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------

def build_graph(threshold: float) -> StateGraph:
    """Construct and compile the eval-gated StateGraph with the given threshold.

    Graph topology:
        START -> classify -> eval_gate --(conditional)--> auto_output -> END
                                       +-(conditional)--> flagged_output -> END
    """
    graph_builder = StateGraph(ContactState)

    # Add nodes -- eval_gate uses the calibrated threshold
    graph_builder.add_node("classify", classify)
    graph_builder.add_node("eval_gate", make_eval_gate(threshold))
    graph_builder.add_node("auto_output", auto_output)
    graph_builder.add_node("flagged_output", flagged_output)

    # Wire edges
    graph_builder.add_edge(START, "classify")
    graph_builder.add_edge("classify", "eval_gate")

    graph_builder.add_conditional_edges(
        "eval_gate",
        route_after_eval,
        {
            "auto_output": "auto_output",
            "flagged_output": "flagged_output",
        },
    )

    graph_builder.add_edge("auto_output", END)
    graph_builder.add_edge("flagged_output", END)

    return graph_builder.compile()


# ---------------------------------------------------------------------------
# Graph visualization
# ---------------------------------------------------------------------------

def save_graph_visualization(graph) -> None:
    """Save the graph as a Mermaid PNG to tutorial/assets/graph_eval.png."""
    output_path = GRAPH_PNG_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)

    png_data = graph.get_graph().draw_mermaid_png()
    with open(output_path, "wb") as f:
        f.write(png_data)

    print(f"Graph visualization saved to: {output_path}")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def main() -> None:
    """Run LangSmith evaluation, calibrate threshold, then demo the graph."""

    # ------------------------------------------------------------------
    # Step 1: Load contacts
    # ------------------------------------------------------------------
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"Loaded {len(rows)} contacts from {CSV_PATH}\n")

    # ------------------------------------------------------------------
    # Step 2: Check for LangSmith API key
    # ------------------------------------------------------------------
    api_key = os.environ.get("LANGCHAIN_API_KEY")
    if not api_key:
        print("WARNING: LANGCHAIN_API_KEY not set.")
        print("LangSmith evaluation requires an API key.")
        print("  export LANGCHAIN_API_KEY='lsv2-your-key-here'\n")
        print("Falling back to default threshold of 0.85.\n")
        calibrated_threshold = 0.85
    else:
        # --------------------------------------------------------------
        # Step 3: Create LangSmith dataset
        # --------------------------------------------------------------
        print("Step 1: Creating LangSmith dataset...")
        dataset_name = create_dataset(rows)

        # --------------------------------------------------------------
        # Step 4: Run evaluation experiment
        # --------------------------------------------------------------
        print("\nStep 2: Running evaluation experiment...")
        eval_results = run_evaluation(dataset_name)

        # --------------------------------------------------------------
        # Step 5: Threshold sweep
        # --------------------------------------------------------------
        print("\nStep 3: Threshold sweep (finding optimal threshold)...")
        calibrated_threshold = threshold_sweep(eval_results)

    # ------------------------------------------------------------------
    # Step 6: Build and run the graph with calibrated threshold
    # ------------------------------------------------------------------
    print(f"\n{'=' * 70}")
    print(f"  Running graph demo with calibrated threshold = {calibrated_threshold}")
    print(f"{'=' * 70}\n")

    graph = build_graph(calibrated_threshold)
    save_graph_visualization(graph)

    print(f"\nClassifying contacts through StateGraph (threshold = {calibrated_threshold})...\n")

    results: list[dict] = []
    for row in rows:
        contact_id = row.get("contact_id", "???")
        name = row.get("name", "")

        initial_state: ContactState = {
            "contact": row,
            "classification": "",
            "confidence": 0.0,
            "reasoning": "",
            "needs_review": False,
            "flagged_for_review": False,
        }

        final_state = graph.invoke(initial_state)

        results.append({
            "contact_id": contact_id,
            "name": name,
            "classified_tier": final_state["classification"],
            "confidence": final_state["confidence"],
            "reasoning": final_state["reasoning"],
            "needs_review": final_state["needs_review"],
            "flagged_for_review": final_state["flagged_for_review"],
        })

    # ------------------------------------------------------------------
    # Print comparison table
    # ------------------------------------------------------------------
    print(f"\n\nThreshold Analysis (calibrated threshold = {calibrated_threshold})")
    print(
        f"| {'Contact ID':<10} | {'Name':<18} | {'Tier':<28} | "
        f"{'Confidence':<10} | {'Status':<18} | {'Expected Tier':<28} | {'Correct?':<8} |"
    )
    print(
        f"|{'-' * 12}|{'-' * 20}|{'-' * 30}|"
        f"{'-' * 12}|{'-' * 20}|{'-' * 30}|{'-' * 10}|"
    )

    auto_approved_count = 0
    flagged_count = 0
    misclassifications_caught = 0
    total_mismatches = 0

    for r in results:
        cid = r["contact_id"]
        expected = EXPECTED_TIERS.get(cid, "N/A")
        correct = r["classified_tier"] == expected
        correct_str = "Yes" if correct else "No"
        status = "Flagged" if r["flagged_for_review"] else "Auto-approved"

        if r["flagged_for_review"]:
            flagged_count += 1
            if not correct:
                misclassifications_caught += 1
        else:
            auto_approved_count += 1

        if not correct:
            total_mismatches += 1

        print(
            f"| {cid:<10} | {r['name']:<18} | {r['classified_tier']:<28} | "
            f"{r['confidence']:<10.2f} | {status:<18} | {expected:<28} | {correct_str:<8} |"
        )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print(f"\n\nSummary")
    print(f"  Calibrated threshold    : {calibrated_threshold}")
    print(f"  Total contacts          : {len(results)}")
    print(f"  Auto-approved           : {auto_approved_count}")
    print(f"  Flagged for review      : {flagged_count}")
    print(f"  Total mismatches        : {total_mismatches}")
    print(f"  Misclassifications caught: {misclassifications_caught}")

    if api_key:
        print(f"\n  View evaluation experiment in LangSmith:")
        print(f"    https://smith.langchain.com/")
        print(f"    Look for experiment prefix: 'contact-classifier-v1'")
        print(f"    Dataset: 'contact-classification-eval'")

    print(
        "\nMethodology: n=10, labels verified by manual review against revenue + "
        "title heuristics. Threshold calibrated via LangSmith evaluation experiment "
        "with custom evaluators (tier_accuracy, confidence_calibration) and a "
        "summary evaluator (overall_accuracy)."
    )
    print()


if __name__ == "__main__":
    main()
