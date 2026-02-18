"""
Milestone 1.5 -- LangSmith Tracing and Observability
=====================================================

This script builds on the HITL workflow from Milestone 1.4 by adding LangSmith
tracing and observability.  The graph structure is *identical* to section_4 --
the only additions are:

  1. Tracing environment configuration (LANGCHAIN_TRACING_V2, LANGCHAIN_API_KEY,
     LANGCHAIN_PROJECT)
  2. Metadata enrichment on every graph invocation for richer trace context
  3. Named runs (`run_name`) so each contact is easy to find in the LangSmith UI
  4. Observability annotations explaining what to look for in the trace

Graph structure (unchanged from section_4):

    START --> classify --> eval_gate --[confidence >= THRESHOLD]--> finalize --> END
                                    +--[confidence <  THRESHOLD]--> human_review --(interrupt / resume)--> finalize --> END

Key concepts introduced in this milestone:
  - LANGCHAIN_TRACING_V2 environment variable enables automatic trace capture
  - LANGCHAIN_PROJECT groups traces into a named project in the LangSmith UI
  - `metadata` in the config attaches custom key-value pairs to each trace
  - `run_name` in the config gives each graph invocation a human-readable name
  - Graceful degradation when no API key is set (warning printed, still runs)

Usage
-----
    # Without tracing (runs fine, just prints a warning):
    python sections/section_5_traced.py

    # With tracing enabled:
    export LANGCHAIN_API_KEY='your-langsmith-api-key'
    python sections/section_5_traced.py
"""

import csv
import os
from pathlib import Path
from typing import Literal, Optional

# ---------------------------------------------------------------------------
# LangSmith tracing configuration -- set BEFORE any LangChain imports so
# that the tracing callbacks are registered at import time.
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
# LangSmith configuration check
# ---------------------------------------------------------------------------

def check_langsmith_config():
    """Check LangSmith configuration and print status."""
    tracing_enabled = os.environ.get("LANGCHAIN_TRACING_V2", "").lower() == "true"
    api_key_set = bool(os.environ.get("LANGCHAIN_API_KEY"))

    if tracing_enabled and api_key_set:
        project = os.environ.get("LANGCHAIN_PROJECT", "default")
        print(f"LangSmith tracing: ENABLED (project: {project})")
    elif tracing_enabled and not api_key_set:
        print("WARNING: LANGCHAIN_TRACING_V2=true but LANGCHAIN_API_KEY not set.")
        print("Traces will not be sent. Set your API key to enable tracing:")
        print("  export LANGCHAIN_API_KEY='your-key'")
    else:
        print("LangSmith tracing: DISABLED")
    return tracing_enabled and api_key_set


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

    Identical to section_4 -- the tracing layer is transparent to the state.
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

    # TRACE NOTE: This node contains the LLM call. In LangSmith you will see:
    #   - Latency: dominated by the OpenAI API round-trip
    #   - Token counts: prompt tokens + completion tokens in the LLM child span
    #   - Model parameters: gpt-4o-mini, temperature=0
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

    # TRACE NOTE: This node is pure Python logic -- no LLM call.
    #   - Latency: near-instant (sub-millisecond)
    #   - In the trace, the confidence threshold decision is visible in the
    #     output state (needs_review / flagged_for_review fields)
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

    # TRACE NOTE: This is the interrupt boundary.
    #   - In LangSmith, this node shows as a separate span with the interrupt
    #     payload (proposed_tier, confidence, reasoning, message).
    #   - The span ends when interrupt() is called -- execution is suspended.
    #   - After Command(resume=...), a *new* span appears for the resumed
    #     execution continuing from this node into finalize.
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

    # TRACE NOTE: In the trace, compare this node's input state:
    #   - Auto-approved contacts: reviewer_decision is None
    #   - Reviewed contacts: reviewer_decision is set by the human reviewer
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
    """Return the next node name based on the eval_gate decision."""
    if state.get("flagged_for_review", False):
        return "human_review"
    else:
        return "finalize"


# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    """Construct and compile the HITL-enabled StateGraph with MemorySaver.

    Graph topology is identical to section_4.  Tracing is handled
    transparently by the LangSmith callbacks registered via environment
    variables -- no changes to the graph definition are needed.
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
# Observability guide
# ---------------------------------------------------------------------------

def print_tracing_guide() -> None:
    """Print a guide explaining what to look for in the LangSmith trace."""
    print()
    print("What to look for in your LangSmith trace:")
    print("\u2500" * 41)
    print("1. Run tree: Each contact gets its own run, with child spans for each node")
    print("2. Latency per node: classify node has the LLM call latency; eval_gate is near-instant")
    print("3. Token counts: visible in the classify node's LLM span")
    print("4. Interrupt boundary: human_review node shows as a separate span with the interrupt payload")
    print("5. Confidence in metadata: the eval_gate span shows the confidence threshold decision")
    print("6. Resume flow: after Command(resume=...), a new span appears for the finalize node")
    print("7. Overall pipeline: compare auto-approved contacts (3 spans) vs reviewed (5 spans)")
    print("8. Evaluation experiments: If you ran Section 3's evaluation (section_3_eval.py),")
    print("   the experiment results appear in the same LangSmith project under Datasets &")
    print("   Experiments. Compare per-contact evaluation scores (tier_accuracy,")
    print("   confidence_calibration) with individual trace latency and token usage to")
    print("   correlate classification quality with runtime behavior.")
    print()
    print("Screenshot: Save a trace screenshot to tutorial/assets/trace_screenshot.png")
    print("           or see the tutorial for an annotated example.")
    print()


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def main() -> None:
    """Load contacts.csv, run each contact through the HITL graph with
    LangSmith tracing enabled, and print results.

    For contacts that hit the interrupt (confidence < threshold), the demo
    simulates a human reviewer who consults EXPECTED_TIERS and overrides the
    classification when the LLM got it wrong.
    """

    # Check LangSmith configuration
    tracing_active = check_langsmith_config()
    print()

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
    if tracing_active:
        project = os.environ.get("LANGCHAIN_PROJECT", "default")
        print(f"Traces are being sent to LangSmith project: '{project}'\n")

    results: list[dict] = []

    for i, row in enumerate(rows):
        contact_id = row.get("contact_id", "???")
        name = row.get("name", "unknown")

        # Each contact gets its own thread so checkpoints are isolated.
        # Metadata and run_name enrich the LangSmith trace for this contact.
        config = {
            "configurable": {"thread_id": f"contact-{contact_id}"},
            "metadata": {
                "contact_id": contact_id,
                "contact_name": name,
                "section": "section_5_traced",
                "confidence_threshold": CONFIDENCE_THRESHOLD,
            },
            "run_name": f"classify-{contact_id}",
        }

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
        # TRACE NOTE: This creates a top-level run in LangSmith named
        #   "classify-{contact_id}" with child spans for each node visited.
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
            # TRACE NOTE: This creates a continuation span in LangSmith.
            #   The resume flow picks up from the human_review node and
            #   continues into finalize.  In the trace UI, you will see
            #   the interrupt boundary as a gap between the two invocations.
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
    print(f"\n\nHITL Results with Tracing (threshold = {CONFIDENCE_THRESHOLD})")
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
    # Tracing status recap
    # ------------------------------------------------------------------
    if tracing_active:
        project = os.environ.get("LANGCHAIN_PROJECT", "default")
        print(f"\n  LangSmith traces sent to project: '{project}'")
        print(f"  View traces at: https://smith.langchain.com/")
    else:
        print("\n  LangSmith tracing was not active for this run.")
        print("  To enable tracing, set LANGCHAIN_API_KEY and re-run.")

    # ------------------------------------------------------------------
    # Methodology annotation
    # ------------------------------------------------------------------
    print(
        "\nMethodology: n=10, labels verified by manual review against revenue + "
        "title heuristics. Reviewer decisions simulated using EXPECTED_TIERS "
        "as ground truth. In production, a real reviewer UI would surface the "
        "interrupt payload and collect the human decision."
    )

    # ------------------------------------------------------------------
    # Observability guide
    # ------------------------------------------------------------------
    print_tracing_guide()


if __name__ == "__main__":
    main()
