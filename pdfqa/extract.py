"""PDF text extraction with PyMuPDF, plus checks for PDFs we cannot read."""

from __future__ import annotations

from dataclasses import dataclass

import pymupdf

# A page with fewer characters than this is treated as having no usable text.
MIN_PAGE_CHARS = 20


class PDFError(ValueError):
    """Raised when a PDF cannot be used. The message is safe to show to users."""


@dataclass(frozen=True)
class PageText:
    page: int  # 1-based page number, as a reader would cite it
    blocks: tuple[str, ...]  # text blocks (paragraphs, headings, table cells) in reading order

    @property
    def text(self) -> str:
        return " ".join(self.blocks)


def _clean(text: str) -> str:
    # Re-join words hyphenated across line breaks, then collapse whitespace.
    text = text.replace("-\n", "")
    return " ".join(text.split())


def extract_pages(data: bytes) -> list[PageText]:
    """Return the text of every page that has some, or raise PDFError."""
    if not data:
        raise PDFError("The uploaded file is empty.")
    if not data.lstrip()[:5].startswith(b"%PDF"):
        raise PDFError("This file is not a PDF.")

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # PyMuPDF raises several types for broken files
        raise PDFError("The PDF could not be opened; it may be corrupted.") from exc

    with doc:
        if doc.needs_pass:
            raise PDFError("The PDF is password-protected. Remove the password and try again.")
        if doc.page_count == 0:
            raise PDFError("The PDF has no pages.")

        pages: list[PageText] = []
        pages_with_images = 0
        for index, page in enumerate(doc):
            # Block tuples: (x0, y0, x1, y1, text, block_no, block_type); type 0 is text.
            blocks = tuple(
                cleaned for b in page.get_text("blocks", sort=True) if b[6] == 0 and (cleaned := _clean(b[4]))
            )
            if sum(len(b) for b in blocks) >= MIN_PAGE_CHARS:
                pages.append(PageText(page=index + 1, blocks=blocks))
            elif page.get_images(full=False):
                pages_with_images += 1

    if not pages:
        if pages_with_images:
            raise PDFError(
                "No text layer was found. This looks like a scanned or image-only PDF; "
                "run it through OCR first (for example `ocrmypdf in.pdf out.pdf`)."
            )
        raise PDFError("The PDF contains no extractable text.")
    return pages
