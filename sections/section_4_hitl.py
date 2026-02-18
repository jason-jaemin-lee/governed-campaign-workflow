"""
Milestone 1.4 -- Human-in-the-Loop with LangGraph interrupt() and Command(resume=...)
=====================================================================================

This script builds on the evaluation-gate workflow from Milestone 1.3 by adding
real Human-in-the-Loop (HITL) support using LangGraph's `interrupt()` primitive.
When a classification falls below the confidence threshold, the graph *pauses*
execution and surfaces a structured review payload to the caller.  The caller
(or a real human via a UI) can inspect the payload and resume the graph with a
`Command(resume=...)` containing the reviewer's decision.

Graph structure:

    START --> classify --> eval_gate --[confidence >= THRESHOLD]--> finalize --> END
                                    +--[confidence <  THRESHOLD]--> human_review --(interrupt / resume)--> finalize --> END

Key concepts introduced in this milestone:
  - `interrupt()` from `langgraph.types` pauses graph execution
  - `Command(resume=...)` from `langgraph.types` resumes a paused graph
  - `MemorySaver` checkpointer enables graph persistence across pause/resume
  - Thread-based config (`thread_id`) keeps each contact's state isolated
  - `graph.get_state(config).next` detects whether the graph is paused
  - `reviewer_decision` and `reviewer_note` capture the human's feedback
  - `final_tier` reflects the authoritative tier after auto-approve or override

What this version does NOT yet have (coming in later milestones):
  - No advanced prompt engineering for edge cases
  - No batch reviewer UI -- reviewer decisions are simulated in the demo

Usage
-----
    python sections/section_4_hitl.py
"""

import csv
import os
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Load API key from .env at project root
load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

CSV_PATH = Path(__file__).resolve().parent.parent / "contacts.csv"
GRAPH_PNG_PATH = (
    Path(__file__).resolve().parent.parent / "tutorial" / "assets" / "graph_hitl.png"
)

# Confidence threshold for the eval gate.  Contacts with confidence below
# this value are routed to the human_review node for HITL intervention.
CONFIDENCE_THRESHOLD = 0.85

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
    """Typed state that flows through the graph.

    New fields compared to Section 3:
      - reviewer_decision: tier override from the human reviewer (or None)
      - reviewer_note:     free-text note from the reviewer (or None)
      - final_tier:        the authoritative tier after auto-approve or override
    """

    contact: dict
    classification: str
    confidence: float
    reasoning: str
    needs_review: bool
    flagged_for_review: bool
    reviewer_decision: Optional[str]   # tier override from reviewer
    reviewer_note: Optional[str]       # reviewer's note
    final_tier: str                    # the final determined tier


# ---------------------------------------------------------------------------
# Expected tiers (for comparison -- NOT used in classification)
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


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

def classify(state: ContactState) -> dict:
    """Classify a contact using the LLM with structured output.

    Calls ChatOpenAI with .with_structured_output() to get a
    ContactClassification Pydantic object back, then unpacks it
    into the graph state fields.
    """
    contact = state["contact"]

    # Build a flat text representation of the contact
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
    """Evaluate the classification confidence against the threshold.

    If confidence >= CONFIDENCE_THRESHOLD the contact is auto-approved and
    routes directly to the finalize node.  Otherwise it is flagged and routes
    to the human_review node for HITL intervention.
    """
    confidence = state["confidence"]

    if confidence >= CONFIDENCE_THRESHOLD:
        return {
            "needs_review": False,
            "flagged_for_review": False,
        }
    else:
        return {
            "needs_review": True,
            "flagged_for_review": True,
        }


def human_review(state: ContactState) -> dict:
    """Pause the graph for human review using interrupt().

    This node presents a structured payload to the caller and suspends
    execution.  When the caller resumes with Command(resume=...), the
    resume value is returned by interrupt() and used to update state.

    # Note: interrupt() is idempotent -- if this node is retried, the same interrupt
    # payload is presented again. No duplicate side effects occur on resume.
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
    """Determine the final tier based on whether the contact was auto-approved
    or overridden by a human reviewer.

    If `reviewer_decision` is set (non-None, non-empty), the reviewer's
    decision takes precedence.  Otherwise, the original LLM classification
    is used as the final tier.
    """
    reviewer_decision = state.get("reviewer_decision")

    if reviewer_decision:
        # Human reviewer provided an override
        final_tier = reviewer_decision
    else:
        # Auto-approved -- use the original classification
        final_tier = state["classification"]

    return {
        "final_tier": final_tier,
    }


# ---------------------------------------------------------------------------
# Conditional routing function
# ---------------------------------------------------------------------------

def route_after_eval(state: ContactState) -> str:
    """Return the next node name based on the eval_gate decision.

    Used as the condition function for the conditional edge after eval_gate.
    """
    if state.get("flagged_for_review", False):
        return "human_review"
    else:
        return "finalize"


# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    """Construct and compile the HITL-enabled StateGraph with MemorySaver.

    Graph topology:
        START -> classify -> eval_gate --(conditional)--> finalize -> END
                                       +-(conditional)--> human_review -> finalize -> END

    The graph is compiled with a MemorySaver checkpointer so that
    interrupt() / Command(resume=...) can persist state across pause/resume.
    """
    graph_builder = StateGraph(ContactState)

    # Add nodes
    graph_builder.add_node("classify", classify)
    graph_builder.add_node("eval_gate", eval_gate)
    graph_builder.add_node("human_review", human_review)
    graph_builder.add_node("finalize", finalize)

    # Wire edges
    graph_builder.add_edge(START, "classify")
    graph_builder.add_edge("classify", "eval_gate")

    # Conditional edge from eval_gate
    graph_builder.add_conditional_edges(
        "eval_gate",
        route_after_eval,
        {
            "finalize": "finalize",
            "human_review": "human_review",
        },
    )

    # human_review flows into finalize after resume
    graph_builder.add_edge("human_review", "finalize")

    # finalize terminates the graph
    graph_builder.add_edge("finalize", END)

    # Compile with MemorySaver so interrupt()/resume work across invocations
    checkpointer = MemorySaver()
    return graph_builder.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Graph visualization
# ---------------------------------------------------------------------------

def save_graph_visualization(graph) -> None:
    """Save the graph as a Mermaid PNG to tutorial/assets/graph_hitl.png."""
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
    """Load contacts.csv, run each contact through the HITL graph, and print results.

    For contacts that hit the interrupt (confidence < threshold), the demo
    simulates a human reviewer who consults EXPECTED_TIERS and overrides the
    classification when the LLM got it wrong.
    """

    # Build and compile the graph
    graph = build_graph()

    # Save the graph visualization
    save_graph_visualization(graph)

    # Read CSV
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # Run each contact through the graph
    print(
        f"\nClassifying contacts through HITL StateGraph "
        f"(threshold = {CONFIDENCE_THRESHOLD})...\n"
    )

    results: list[dict] = []

    for i, row in enumerate(rows):
        contact_id = row.get("contact_id", "???")
        name = row.get("name", "unknown")

        # Each contact gets its own thread so checkpoints are isolated
        config = {"configurable": {"thread_id": f"contact-{contact_id}"}}

        # Initial state for this contact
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

        # First invocation -- may hit interrupt if confidence < threshold
        result = graph.invoke(initial_state, config=config)

        # Check if the graph is paused at an interrupt
        snapshot = graph.get_state(config)

        if snapshot.next:
            # The graph is paused -- an interrupt was raised in human_review
            # Extract the interrupt payload from the snapshot
            interrupt_payload = None
            if snapshot.tasks:
                for task in snapshot.tasks:
                    if hasattr(task, "interrupts") and task.interrupts:
                        interrupt_payload = task.interrupts[0].value
                        break

            print(f"  INTERRUPT: Review needed for {contact_id} ({name})")
            if interrupt_payload:
                print(f"    Proposed tier : {interrupt_payload.get('proposed_tier', 'N/A')}")
                print(f"    Confidence    : {interrupt_payload.get('confidence', 'N/A')}")
                print(f"    Reasoning     : {interrupt_payload.get('reasoning', 'N/A')}")
                print(f"    Message       : {interrupt_payload.get('message', 'N/A')}")

            # Simulate reviewer decision:
            # The reviewer checks the expected tier and overrides if the LLM
            # got it wrong, or approves the LLM's tier if it was correct.
            expected_tier = EXPECTED_TIERS.get(contact_id, result.get("classification", ""))
            proposed_tier = result.get("classification", "")

            if proposed_tier != expected_tier:
                reviewer_response = {
                    "approved_tier": expected_tier,
                    "reviewer_note": (
                        f"Reviewer override: changed from '{proposed_tier}' "
                        f"to '{expected_tier}'"
                    ),
                }
                print(f"    Reviewer      : OVERRIDE -> {expected_tier}")
            else:
                reviewer_response = {
                    "approved_tier": proposed_tier,
                    "reviewer_note": "Reviewer confirmed the proposed classification.",
                }
                print(f"    Reviewer      : CONFIRMED -> {proposed_tier}")

            # Resume the graph with the reviewer's decision
            result = graph.invoke(Command(resume=reviewer_response), config=config)
            print(f"    Resumed       : final_tier = {result.get('final_tier', 'N/A')}")
            print()
        else:
            # Auto-approved -- graph completed without interrupt
            print(
                f"  AUTO-APPROVED: {contact_id} ({name}): "
                f"{result.get('classification', 'N/A')} "
                f"(confidence: {result.get('confidence', 0.0):.2f}) "
                f"-> final_tier = {result.get('final_tier', 'N/A')}"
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
    # Print comparison table
    # ------------------------------------------------------------------
    print(f"\n\nHITL Results (threshold = {CONFIDENCE_THRESHOLD})")
    print(
        f"| {'ID':<5} | {'Name':<18} | {'LLM Tier':<28} | "
        f"{'Conf':<5} | {'Status':<18} | {'Final Tier':<28} | "
        f"{'Expected':<28} | {'Correct?':<8} |"
    )
    print(
        f"|{'-' * 7}|{'-' * 20}|{'-' * 30}|"
        f"{'-' * 7}|{'-' * 20}|{'-' * 30}|"
        f"{'-' * 30}|{'-' * 10}|"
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
            f"{expected:<28} | {correct_str:<8} |"
        )

    # ------------------------------------------------------------------
    # Print summary
    # ------------------------------------------------------------------
    total = len(results)
    print(f"\n\nSummary")
    print(f"  Total contacts          : {total}")
    print(f"  Auto-approved           : {auto_approved_count}")
    print(f"  Sent to human review    : {reviewed_count}")
    print(f"  Reviewer overrides      : {overridden_count}")
    print(f"  Correct after HITL      : {correct_after_hitl}/{total}")
    print(
        f"  Accuracy after HITL     : {correct_after_hitl / total * 100:.1f}%"
        if total > 0 else "  Accuracy after HITL     : N/A"
    )

    # ------------------------------------------------------------------
    # Methodology annotation
    # ------------------------------------------------------------------
    print(
        "\nMethodology: n=10, labels verified by manual review against revenue + "
        "title heuristics. Reviewer decisions simulated using EXPECTED_TIERS "
        "as ground truth. In production, a real reviewer UI would surface the "
        "interrupt payload and collect the human decision."
    )
    print()


if __name__ == "__main__":
    main()
