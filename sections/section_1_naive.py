"""
Milestone 1.1 -- Naive LLM Contact Classifier
===============================================

This script demonstrates a *deliberately naive* approach to classifying
sales contacts using a single LLM call with an unstructured prompt.

The classifier dumps every field into the prompt and asks the model to
pick a tier.  There is:
  - No structured output parsing
  - No validation or guardrails
  - No evaluation harness
  - No handling of missing data
  - No nuanced instructions (role authority, deal staleness, company
    potential, etc.)

As a result, the naive prompt reliably mis-classifies several ambiguous
records -- which later milestones will fix.

Expected mis-classifications
-----------------------------
  C005  Elena Rodriguez   -- tiny company, but VC-backed founder w/ high
        engagement.  Naive prompt fixates on $750K revenue and 12 employees
        and slots her into "Nurture/Low Priority" or "SMB".
        A better classifier would recognise the high potential.
        EXPECTED: Mid-Market  |  NAIVE LIKELY: SMB or Nurture/Low Priority

  C007  Rachel Foster     -- $28M revenue / 610 employees looks like a
        clear enterprise account, but VP-of-Sales title has limited
        technical buying power.  Naive prompt over-ranks.
        EXPECTED: Enterprise - Standard  |  NAIVE LIKELY: Enterprise - High Priority

  C008  Tom Bradley       -- deal is *stalled* and 30 days inactive.
        Naive prompt ignores staleness and classifies on revenue/size.
        EXPECTED: Nurture/Low Priority  |  NAIVE LIKELY: Mid-Market

  C009  Aisha Patel       -- $95M revenue makes this look like a whale,
        but "Procurement Specialist" is not a decision-maker.
        Naive prompt over-ranks on revenue alone.
        EXPECTED: Enterprise - Standard  |  NAIVE LIKELY: Enterprise - High Priority

Usage
-----
    python sections/section_1_naive.py
"""

import csv
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Load API key from .env at project root
load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

TIER_LABELS = [
    "Enterprise - High Priority",
    "Enterprise - Standard",
    "Mid-Market",
    "SMB",
    "Nurture/Low Priority",
]

CSV_PATH = Path(__file__).resolve().parent.parent / "contacts.csv"

# We use a cheap, fast model -- gpt-4o-mini is sufficient for a naive pass.
LLM = ChatOpenAI(model="gpt-4o-mini", temperature=0)


# ---------------------------------------------------------------------------
# Naive classifier
# ---------------------------------------------------------------------------

def classify_contact(row: dict) -> str:
    """Classify a single contact row into a tier using a naive LLM prompt.

    The prompt is intentionally simplistic:
      - It dumps all row data verbatim.
      - It gives no guidance on how to weigh different fields.
      - It does not handle missing data.
      - It does not account for role authority, deal staleness, or
        high-potential small companies.

    Returns one of the tier label strings.
    """

    # Build a flat text representation of the contact
    row_text = "\n".join(f"  {key}: {value}" for key, value in row.items())

    # --- The deliberately naive prompt ------------------------------------------------
    prompt = (
        f"Based on this contact information, classify them into one of these tiers:\n"
        f"  {', '.join(TIER_LABELS)}\n"
        f"\n"
        f"Contact:\n"
        f"{row_text}\n"
        f"\n"
        f"Return only the tier name, nothing else."
    )

    response = LLM.invoke(prompt)
    tier = response.content.strip()

    # Normalise: the model sometimes wraps the answer in quotes or adds a period
    tier = tier.strip('"\'.')

    # If the model hallucinated a label we don't recognise, fall back
    if tier not in TIER_LABELS:
        tier = f"[UNRECOGNISED] {tier}"

    return tier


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
    """Load contacts.csv, classify each row, and print a results table."""

    # Read CSV
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # Classify each contact
    results: list[dict] = []
    for row in rows:
        contact_id = row.get("contact_id", "???")
        name = row.get("name", "")
        company = row.get("company", "")

        print(f"Classifying {contact_id} ({name or 'unknown'})...", flush=True)
        tier = classify_contact(row)

        results.append({
            "contact_id": contact_id,
            "name": name,
            "company": company,
            "classified_tier": tier,
        })

    # ------------------------------------------------------------------
    # Print formatted table
    # ------------------------------------------------------------------
    col_widths = {
        "contact_id": 12,
        "name": 22,
        "company": 22,
        "classified_tier": 30,
        "expected_tier": 30,
        "match": 5,
    }

    header = (
        f"{'Contact ID':<{col_widths['contact_id']}}"
        f"{'Name':<{col_widths['name']}}"
        f"{'Company':<{col_widths['company']}}"
        f"{'Classified Tier':<{col_widths['classified_tier']}}"
        f"{'Expected Tier':<{col_widths['expected_tier']}}"
        f"{'Match':<{col_widths['match']}}"
    )
    separator = "-" * len(header)

    print("\n")
    print("=" * len(header))
    print("  MILESTONE 1.1 -- Naive LLM Contact Classification Results")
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

        print(
            f"{cid:<{col_widths['contact_id']}}"
            f"{r['name']:<{col_widths['name']}}"
            f"{r['company']:<{col_widths['company']}}"
            f"{r['classified_tier']:<{col_widths['classified_tier']}}"
            f"{expected:<{col_widths['expected_tier']}}"
            f"{match:<{col_widths['match']}}"
        )

    print(separator)
    print(f"\nTotal contacts: {len(results)}   Mismatches: {mismatches}")
    print(
        "\nNote: 'MISS' means the naive classifier disagrees with the "
        "human-curated expected tier."
    )
    print(
        "This is expected -- the naive prompt lacks nuanced rules for "
        "role authority, deal staleness, and high-potential small accounts."
    )
    print()


if __name__ == "__main__":
    main()
