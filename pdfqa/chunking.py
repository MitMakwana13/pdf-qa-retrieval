"""Split pages into overlapping chunks of whole sentences, each tagged with its page."""

from __future__ import annotations

import re
from dataclasses import dataclass

from pdfqa.extract import PageText

# ~180 words is roughly 240 MiniLM tokens, under the model's 256-token limit,
# so a chunk is embedded whole instead of being silently truncated.
CHUNK_WORDS = 180
OVERLAP_WORDS = 40

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")


@dataclass(frozen=True)
class Chunk:
    id: int
    page: int
    sentences: tuple[str, ...]

    @property
    def text(self) -> str:
        return " ".join(self.sentences)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def _units(page: PageText, max_words: int) -> list[str]:
    """Sentences of every block. A heading or table cell is its own unit,
    so it never gets glued onto the next sentence."""
    units: list[str] = []
    for block in page.blocks:
        for sentence in split_sentences(block):
            words = sentence.split()
            # Very long "sentences" (e.g. unpunctuated text) are cut to fit a chunk.
            for start in range(0, len(words), max_words):
                units.append(" ".join(words[start : start + max_words]))
    return units


def chunk_pages(
    pages: list[PageText],
    chunk_words: int = CHUNK_WORDS,
    overlap_words: int = OVERLAP_WORDS,
) -> list[Chunk]:
    """Chunk each page separately so every chunk has exactly one page number.

    Chunks hold whole sentences up to about `chunk_words` words; consecutive
    chunks share trailing sentences worth up to `overlap_words` words.
    """
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive")
    if not 0 <= overlap_words < chunk_words:
        raise ValueError("overlap_words must be >= 0 and smaller than chunk_words")

    chunks: list[Chunk] = []
    for page in pages:
        units = _units(page, chunk_words)
        start = 0
        while start < len(units):
            end, words = start, 0
            while end < len(units) and (end == start or words + len(units[end].split()) <= chunk_words):
                words += len(units[end].split())
                end += 1
            chunks.append(Chunk(id=len(chunks), page=page.page, sentences=tuple(units[start:end])))
            if end >= len(units):
                break
            # Step back over trailing sentences to create the overlap,
            # but always move forward by at least one sentence.
            next_start, overlap = end, 0
            while next_start - 1 > start and overlap + len(units[next_start - 1].split()) <= overlap_words:
                next_start -= 1
                overlap += len(units[next_start].split())
            start = next_start
    return chunks
