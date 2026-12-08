"""Grounded, extractive answers: only sentences copied from the PDF, each with its page."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pdfqa.retriever import Hit, Retriever, embed

TOP_K = 4
# Cosine-similarity thresholds for all-MiniLM-L6-v2, chosen by hand on the demo PDF.
# They measure topical similarity, not whether a sentence truly answers the question.
MIN_ANSWER_SCORE = 0.40  # below this: "not found"
STRONG_SCORE = 0.55  # below this: shown, but flagged as a weak match
SUPPORT_MARGIN = 0.15  # extra sentences must score within this of the best one
MAX_SENTENCES = 3
MIN_SENTENCE_WORDS = 4  # skip headings, table cells and other fragments

NOT_FOUND = "I could not find an answer to this question in the PDF."


@dataclass(frozen=True)
class Evidence:
    sentence: str
    page: int
    score: float


@dataclass
class Answer:
    found: bool
    text: str
    weak: bool = False
    evidence: list[Evidence] = field(default_factory=list)
    sources: list[Hit] = field(default_factory=list)

    @property
    def pages(self) -> list[int]:
        return sorted({e.page for e in self.evidence})


def answer_question(retriever: Retriever, question: str, k: int = TOP_K) -> Answer:
    question = question.strip()
    if not question:
        return Answer(found=False, text="Please enter a question.")

    # 1. Retrieve the k passages closest to the question.
    hits = retriever.search(question, k=k)

    # 2. Collect their sentences, remembering each sentence's page.
    candidates: list[tuple[str, int]] = []
    seen: set[str] = set()
    for hit in hits:
        for sentence in hit.chunk.sentences:
            if len(sentence.split()) >= MIN_SENTENCE_WORDS and sentence not in seen:
                seen.add(sentence)  # overlapping chunks repeat sentences
                candidates.append((sentence, hit.chunk.page))
    if not candidates:
        return Answer(found=False, text=NOT_FOUND, sources=hits)

    # 3. Rank sentences by similarity to the question and keep the close ones.
    question_vec = embed(retriever.model, [question])[0]
    scores = embed(retriever.model, [s for s, _ in candidates]) @ question_vec
    best = float(scores.max())
    if best < MIN_ANSWER_SCORE:
        return Answer(found=False, text=NOT_FOUND, sources=hits)

    cutoff = max(MIN_ANSWER_SCORE, best - SUPPORT_MARGIN)
    evidence = [
        Evidence(candidates[i][0], candidates[i][1], float(scores[i]))
        for i in np.argsort(-scores)[:MAX_SENTENCES]
        if scores[i] >= cutoff
    ]
    text = " ".join(f"{e.sentence} [p. {e.page}]" for e in evidence)
    return Answer(found=True, text=text, weak=best < STRONG_SCORE, evidence=evidence, sources=hits)
