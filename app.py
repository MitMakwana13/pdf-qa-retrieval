"""Streamlit UI: upload a PDF, ask a question, get an extractive answer with page citations."""

from __future__ import annotations

import hashlib
from pathlib import Path

import streamlit as st

from pdfqa import PDFError, Retriever, answer_question, chunk_pages, extract_pages
from pdfqa.retriever import load_model

DEMO_PDF = Path(__file__).resolve().parent / "docs" / "sample_handbook.pdf"

st.set_page_config(page_title="PDF Q&A", page_icon="📄", layout="centered")


@st.cache_resource(show_spinner="Loading the embedding model (first run downloads ~90 MB)...")
def get_model():
    return load_model()


@st.cache_resource(show_spinner="Reading and indexing the PDF...", max_entries=3)
def build_retriever(file_hash: str, data: bytes) -> tuple[Retriever, int, int]:
    # file_hash is only the cache key; the same PDF is indexed once.
    pages = extract_pages(data)
    chunks = chunk_pages(pages)
    return Retriever(get_model(), chunks), len(pages), len(chunks)


def _escape(text: str) -> str:
    """Stop PDF text from being read as Markdown (e.g. '*', '$', '[')."""
    for ch in "\\`*_{}[]()#+-.!$|~<>":
        text = text.replace(ch, "\\" + ch)
    return text


st.title("PDF Q&A")
st.caption(
    "Ask questions about a PDF. Answers are sentences copied from the document, "
    "with page numbers. Everything runs locally."
)

# Optional URL parameters, e.g. /?demo=1&q=Are+helmets+required%3F
link_question = st.query_params.get("q", "")
if st.query_params.get("demo") == "1":
    st.session_state["demo"] = True

uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
if uploaded is not None:
    st.session_state.pop("demo", None)
    name, data = uploaded.name, uploaded.getvalue()
elif st.session_state.get("demo"):
    name, data = DEMO_PDF.name, DEMO_PDF.read_bytes()
else:
    st.info("Upload a text-based PDF to begin.")
    if DEMO_PDF.exists() and st.button("Or try the demo PDF (a 4-page club handbook)"):
        st.session_state["demo"] = True
        st.rerun()
    st.stop()

try:
    retriever, n_pages, n_chunks = build_retriever(hashlib.sha256(data).hexdigest(), data)
except PDFError as err:
    st.error(str(err))
    st.stop()

st.success(f"Indexed **{name}**: {n_pages} pages with text, {n_chunks} passages.")

with st.form("ask"):
    question = st.text_input(
        "Your question", value=link_question, placeholder="e.g. What is the refund policy?"
    )
    asked = st.form_submit_button("Ask", type="primary") or bool(link_question)

if asked:
    if not question.strip():
        st.warning("Please enter a question.")
        st.stop()

    result = answer_question(retriever, question)

    st.subheader("Answer")
    if result.found:
        if result.weak:
            st.warning(
                "Weak match: these are the closest sentences in the PDF, "
                "but they may not actually answer your question."
            )
        for ev in result.evidence:
            st.markdown(f"> {_escape(ev.sentence)}  \n> — *page {ev.page}*")
        st.caption("Cited pages: " + ", ".join(str(p) for p in result.pages))
    else:
        st.warning(result.text)

    if result.sources:
        if result.found:
            st.subheader("Retrieved passages")
            st.caption("Passages the answer was drawn from; sentences used in the answer are highlighted.")
        else:
            st.subheader("Closest passages")
            st.caption("None of these was similar enough to the question to count as an answer.")
        used = {ev.sentence for ev in result.evidence}
        for hit in result.sources:
            label = f"Page {hit.chunk.page} · similarity {hit.score:.2f}"
            with st.expander(label, expanded=any(s in used for s in hit.chunk.sentences)):
                st.markdown(
                    " ".join(
                        f":blue-background[{_escape(s)}]" if s in used else _escape(s)
                        for s in hit.chunk.sentences
                    )
                )
