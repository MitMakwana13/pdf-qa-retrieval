"""Run a small hand-labelled question set against the demo PDF and print the results.

    python scripts/make_sample_pdf.py && python scripts/evaluate.py

This is a sanity check on one tiny document, not a benchmark. It exists so the
behaviour described in the README can be reproduced, including the misses.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pdfqa import Retriever, answer_question, chunk_pages, extract_pages  # noqa: E402
from pdfqa.retriever import load_model  # noqa: E402

# (question, phrase the top evidence sentence must contain, expected page)
ANSWERABLE = [
    ("What time do Saturday rides start?", "8:00 AM", 1),
    ("Where do group rides leave from?", "Old Mill", 1),
    ("Are helmets required?", "Helmets are mandatory", 1),
    ("When are rides cancelled?", "lightning", 1),
    ("Do I need lights on a ride?", "Rear lights", 1),
    ("When was the club founded?", "2011", 1),
    ("Can I get a refund after joining?", "14 days", 2),
    ("When does the membership year start?", "1 April", 2),
    ("Can I transfer my membership to someone else?", "transferred", 2),
    ("How long can I borrow tools?", "seven days", 4),
    ("What is the late fee for tools?", "2 euros per day", 4),
    ("What happens if I lose a borrowed tool?", "Lost tools", 4),
    ("Who handles disputes?", "welfare officer", 4),
    ("Is there a no-drop policy?", "no-drop", 4),
    # Answers that live only in the fee table (the documented failure case).
    ("How many guest passes does the Family tier get?", "Family 90 euros 6", 3),
    ("How much is the Adult membership fee?", "Adult 45 euros", 3),
]

UNANSWERABLE = [
    "Who won the 2019 Tour de France?",
    "What is the capital of Japan?",
    "How do I reset my password?",
    "Is there a swimming pool?",
    "How much does a new bike cost?",
    "Who is the club president?",
    "What is the club website address?",
    "Does the club offer insurance?",
]


def main() -> None:
    pdf = ROOT / "docs" / "sample_handbook.pdf"
    if not pdf.exists():
        sys.exit("Run `python scripts/make_sample_pdf.py` first.")
    retriever = Retriever(load_model(), chunk_pages(extract_pages(pdf.read_bytes())))

    print("Answerable questions")
    correct = 0
    for question, phrase, page in ANSWERABLE:
        r = answer_question(retriever, question)
        top = r.evidence[0] if r.evidence else None
        ok = bool(top and phrase in top.sentence and top.page == page)
        correct += ok
        status = "correct" if ok else ("NOT FOUND" if not r.found else "WRONG")
        if r.found and r.weak:
            status += " (weak)"
        shown = top.sentence if top else r.text
        print(f"  [{status:>17}] {question}\n{'':22}-> {shown[:90]}")

    print("\nQuestions the PDF cannot answer")
    refused = flagged = 0
    for question in UNANSWERABLE:
        r = answer_question(retriever, question)
        if not r.found:
            refused += 1
            status = "not found"
        elif r.weak:
            flagged += 1
            status = "weak match"
        else:
            status = "ANSWERED"
        print(f"  [{status:>10}] {question}")

    print(
        f"\nAnswerable: {correct}/{len(ANSWERABLE)} correct top sentence. "
        f"Unanswerable: {refused}/{len(UNANSWERABLE)} not found, "
        f"{flagged}/{len(UNANSWERABLE)} shown with a weak-match warning, "
        f"{len(UNANSWERABLE) - refused - flagged} answered with confidence."
    )


if __name__ == "__main__":
    main()
