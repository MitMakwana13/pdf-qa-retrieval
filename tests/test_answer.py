import pytest

from conftest import make_pdf
from pdfqa import Retriever, answer_question, chunk_pages, extract_pages
from pdfqa.answer import NOT_FOUND

PAGES = [
    ["Group rides leave from the Old Mill car park every Saturday at 8:00 AM."],
    ["Members may cancel within 14 days of joining and receive a full refund."],
    ["Helmets are mandatory on every club ride."],
]


def _retriever(model):
    return Retriever(model, chunk_pages(extract_pages(make_pdf(PAGES))))


def test_answer_is_copied_from_the_pdf_with_its_page(fake_model):
    result = answer_question(_retriever(fake_model), "Are helmets mandatory on every club ride?")
    assert result.found
    assert result.evidence[0].sentence == "Helmets are mandatory on every club ride."
    assert result.evidence[0].page == 3
    assert "[p. 3]" in result.text


def test_every_evidence_sentence_exists_in_the_pdf(fake_model):
    all_text = " ".join(p for page in PAGES for p in page)
    result = answer_question(_retriever(fake_model), "When do Saturday group rides leave?")
    assert result.found
    assert all(e.sentence in all_text for e in result.evidence)


def test_unrelated_question_is_not_answered(fake_model):
    result = answer_question(_retriever(fake_model), "Quantum chromodynamics lattice gauge?")
    assert not result.found
    assert result.text == NOT_FOUND
    assert result.evidence == []


def test_blank_question(fake_model):
    result = answer_question(_retriever(fake_model), "   ")
    assert not result.found
    assert result.sources == []


def test_retrieval_returns_at_most_k_passages(fake_model):
    result = answer_question(_retriever(fake_model), "refund", k=2)
    assert len(result.sources) <= 2


@pytest.mark.integration
def test_real_model_end_to_end():
    """Uses all-MiniLM-L6-v2 (downloads ~90 MB on first run)."""
    from pdfqa.retriever import load_model

    try:
        model = load_model()
    except Exception as exc:  # offline with no cached model
        pytest.skip(f"embedding model unavailable: {exc}")
    retriever = _retriever(model)

    found = answer_question(retriever, "Is a helmet required?")
    assert found.found and found.evidence[0].page == 3

    missing = answer_question(retriever, "What is the capital of Japan?")
    assert not missing.found
