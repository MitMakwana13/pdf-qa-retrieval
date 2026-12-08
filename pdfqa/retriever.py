"""Local embeddings (all-MiniLM-L6-v2) and a FAISS index over chunks."""

from __future__ import annotations

from dataclasses import dataclass

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from pdfqa.chunking import Chunk

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_model(name: str = MODEL_NAME) -> SentenceTransformer:
    """Downloads the model on first use (~90 MB), then loads it from the local cache."""
    return SentenceTransformer(name)


def embed(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    # Unit-length vectors, so inner product == cosine similarity.
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vectors, dtype="float32")


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # cosine similarity in [-1, 1]


class Retriever:
    def __init__(self, model: SentenceTransformer, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("Cannot build an index with no chunks.")
        self.model = model
        self.chunks = chunks
        vectors = embed(model, [c.text for c in chunks])
        # Exact search: a single PDF has at most a few thousand chunks,
        # so an approximate index would add complexity for no speed gain.
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, question: str, k: int = 4) -> list[Hit]:
        k = min(k, len(self.chunks))
        query = embed(self.model, [question])
        scores, ids = self.index.search(query, k)
        return [
            Hit(chunk=self.chunks[i], score=float(s))
            for s, i in zip(scores[0], ids[0], strict=True)
            if i != -1
        ]
