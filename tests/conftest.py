"""Shared fixtures: tiny PDFs built in memory and a fake embedding model."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pymupdf
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def make_pdf(pages: list[list[str]]) -> bytes:
    """One list of paragraphs per page; each paragraph becomes its own text block."""
    doc = pymupdf.open()
    for paragraphs in pages:
        page = doc.new_page()
        y = 72
        for para in paragraphs:
            page.insert_textbox(pymupdf.Rect(72, y, 523, y + 100), para, fontsize=11)
            y += 110
    return doc.tobytes()


def make_image_only_pdf() -> bytes:
    """A 'scanned' page: an image with no text layer."""
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), False)
    pix.set_rect(pix.irect, (200, 200, 200))
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_image(page.rect, pixmap=pix)
    return doc.tobytes()


class FakeModel:
    """Hashed bag-of-words embeddings: deterministic, offline, and enough to
    test ranking logic (sentences sharing words with the question score higher)."""

    dim = 256

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                out[row, hash(word) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


@pytest.fixture
def fake_model() -> FakeModel:
    return FakeModel()
