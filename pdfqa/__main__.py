"""Command-line interface.

python -m pdfqa docs/sample_handbook.pdf "Are helmets required?"
python -m pdfqa docs/sample_handbook.pdf          # interactive: one question per line
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pdfqa import PDFError, Retriever, answer_question, chunk_pages, extract_pages
from pdfqa.retriever import load_model


def _print_answer(retriever: Retriever, question: str) -> None:
    result = answer_question(retriever, question)
    if not result.found:
        print(result.text)
        return
    if result.weak:
        print("(weak match: may not answer the question)")
    for ev in result.evidence:
        print(f"- {ev.sentence}  [page {ev.page}]")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pdfqa", description="Ask questions about a PDF.")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("question", nargs="?", help="omit to ask questions interactively")
    args = parser.parse_args(argv)

    try:
        pages = extract_pages(args.pdf.read_bytes())
    except (OSError, PDFError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    retriever = Retriever(load_model(), chunk_pages(pages))
    if args.question:
        _print_answer(retriever, args.question)
        return 0

    print(f"Indexed {len(pages)} pages. Ask a question (empty line to quit).")
    while question := input("? ").strip():
        _print_answer(retriever, question)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
