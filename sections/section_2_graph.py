"""
Milestone 1.2 -- LangGraph StateGraph Contact Classifier
=========================================================

This script refactors the naive single-function classifier from Milestone 1.1
into a LangGraph StateGraph with three distinct nodes:

    classify --> route --> output

Key improvements over Section 1:
  - Structured output via Pydantic model (tier + confidence + reasoning)
  - Explicit graph-based workflow instead of a monolithic function
  - Typed state flowing between nodes (ContactState TypedDict)
  - Graph visualization saved as a Mermaid PNG

What this version does NOT yet have (coming in later milestones):
  - No evaluation gate (Section 3)
  - No human-in-the-loop interrupt (Section 4)
  - No advanced prompt engineering for edge cases

The `route` node is a placeholder that always sets needs_review = False.
Later milestones will add conditional routing based on confidence thresholds.

Usage
-----
    python sections/section_2_graph.py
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
GRAPH_PNG_PATH = Path(__file__).resolve().parent.parent / "tutorial" / "assets" / "graph_basic.png"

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


def route(state: ContactState) -> dict:
    """Placeholder routing node.

    In later milestones this will check the confidence score and flag
    low-confidence classifications for human review.  For now it simply
    sets needs_review = False for every contact.
    """
    return {"needs_review": False}


def output(state: ContactState) -> dict:
    """Print the classification result for a single contact."""
    contact = state["contact"]
    contact_id = contact.get("contact_id", "???")
    name = contact.get("name", "unknown")

    print(
        f"  {contact_id} ({name}): "
        f"{state['classification']} "
        f"(confidence: {state['confidence']:.2f}) "
        f"-- {state['reasoning']}"
    )

    # No state mutations needed; return empty dict
    return {}


# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    """Construct and compile the classify -> route -> output StateGraph."""
    graph_builder = StateGraph(ContactState)

    # Add nodes
    graph_builder.add_node("classify", classify)
    graph_builder.add_node("route", route)
    graph_builder.add_node("output", output)

    # Wire edges: START -> classify -> route -> output -> END
    graph_builder.add_edge(START, "classify")
    graph_builder.add_edge("classify", "route")
    graph_builder.add_edge("route", "output")
    graph_builder.add_edge("output", END)

    return graph_builder.compile()


# ---------------------------------------------------------------------------
# Graph visualization
# ---------------------------------------------------------------------------

def save_graph_visualization(graph) -> None:
    """Save the graph as a Mermaid PNG to tutorial/assets/graph_basic.png."""
    output_path = GRAPH_PNG_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)

    png_data = graph.get_graph().draw_mermaid_png()
    with open(output_path, "wb") as f:
        f.write(png_data)

    print(f"Graph visualization saved to: {output_path}")


# ---------------------------------------------------------------------------
# Expected tiers (for visual comparison -- NOT used in classification)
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
# Runner
# ---------------------------------------------------------------------------

def main() -> None:
    """Load contacts.csv, run each contact through the graph, and print results."""

    # Build and compile the graph
    graph = build_graph()

    # Save the graph visualization
    save_graph_visualization(graph)

    # Read CSV
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # Run each contact through the graph
    print("\nClassifying contacts through StateGraph...\n")

    results: list[dict] = []
    for row in rows:
        contact_id = row.get("contact_id", "???")
        name = row.get("name", "")
        company = row.get("company", "")

        # Invoke the graph with the contact as initial state
        initial_state: ContactState = {
            "contact": row,
            "classification": "",
            "confidence": 0.0,
            "reasoning": "",
            "needs_review": False,
        }

        final_state = graph.invoke(initial_state)

        results.append({
            "contact_id": contact_id,
            "name": name,
            "company": company,
            "classified_tier": final_state["classification"],
            "confidence": final_state["confidence"],
            "reasoning": final_state["reasoning"],
            "needs_review": final_state["needs_review"],
        })

    # ------------------------------------------------------------------
    # Print formatted table
    # ------------------------------------------------------------------
    col_widths = {
        "contact_id": 12,
        "name": 22,
        "company": 22,
        "classified_tier": 30,
        "confidence": 12,
        "expected_tier": 30,
        "match": 5,
    }

    header = (
        f"{'Contact ID':<{col_widths['contact_id']}}"
        f"{'Name':<{col_widths['name']}}"
        f"{'Company':<{col_widths['company']}}"
        f"{'Classified Tier':<{col_widths['classified_tier']}}"
        f"{'Confidence':<{col_widths['confidence']}}"
        f"{'Expected Tier':<{col_widths['expected_tier']}}"
        f"{'Match':<{col_widths['match']}}"
    )
    separator = "-" * len(header)

    print("\n")
    print("=" * len(header))
    print("  MILESTONE 1.2 -- LangGraph StateGraph Classification Results")
    print("=" * len(header))
    print(header)
    print(separator)

    mismatches = 0
    for r in results:
        cid = r["contact_id"]
        expected = EXPECTED_TIERS.get(cid, "N/A")
        match = "OK" if r["classified_tier"] == expected else "MISS"
        if match == "MISS":
            mismatches += 1

        confidence_str = f"{r['confidence']:.2f}"

        print(
            f"{cid:<{col_widths['contact_id']}}"
            f"{r['name']:<{col_widths['name']}}"
            f"{r['company']:<{col_widths['company']}}"
            f"{r['classified_tier']:<{col_widths['classified_tier']}}"
            f"{confidence_str:<{col_widths['confidence']}}"
            f"{expected:<{col_widths['expected_tier']}}"
            f"{match:<{col_widths['match']}}"
        )

    print(separator)
    print(f"\nTotal contacts: {len(results)}   Mismatches: {mismatches}")
    print(
        "\nNote: 'MISS' means the graph-based classifier disagrees with the "
        "human-curated expected tier."
    )
    print(
        "The prompt is still relatively simple (same concept as Section 1), "
        "so similar mis-classifications are expected."
    )
    print(
        "The key improvement is structured output (tier + confidence + reasoning) "
        "and an explicit graph workflow."
    )
    print()


if __name__ == "__main__":
    main()
