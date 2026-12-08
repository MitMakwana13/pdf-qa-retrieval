"""Small local PDF question answering via retrieval."""

from pdfqa.answer import Answer, answer_question
from pdfqa.chunking import Chunk, chunk_pages
from pdfqa.extract import PageText, PDFError, extract_pages
from pdfqa.retriever import Retriever

__all__ = [
    "PDFError",
    "PageText",
    "extract_pages",
    "Chunk",
    "chunk_pages",
    "Retriever",
    "Answer",
    "answer_question",
]
