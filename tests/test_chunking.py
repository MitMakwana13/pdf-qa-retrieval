import pytest

from pdfqa.chunking import chunk_pages, split_sentences
from pdfqa.extract import PageText


def _sentences(n: int) -> str:
    return " ".join(f"This is sentence number {i} of the page." for i in range(n))


def test_split_sentences():
    assert split_sentences("Rides start at 8:00. Helmets are required! Why? Safety.") == [
        "Rides start at 8:00.",
        "Helmets are required!",
        "Why?",
        "Safety.",
    ]


def test_headings_stay_separate_from_the_next_sentence():
    page = PageText(page=1, blocks=("Refund Policy", "Members can cancel within 14 days."))
    (chunk,) = chunk_pages([page])
    assert chunk.sentences == ("Refund Policy", "Members can cancel within 14 days.")


def test_chunks_keep_their_page_and_respect_the_size_limit():
    pages = [PageText(page=1, blocks=(_sentences(40),)), PageText(page=2, blocks=(_sentences(3),))]
    chunks = chunk_pages(pages, chunk_words=50, overlap_words=10)
    assert {c.page for c in chunks} == {1, 2}
    assert all(len(c.text.split()) <= 50 for c in chunks)
    assert [c.id for c in chunks] == list(range(len(chunks)))


def test_consecutive_chunks_overlap():
    chunks = chunk_pages([PageText(page=1, blocks=(_sentences(30),))], chunk_words=50, overlap_words=10)
    assert len(chunks) > 1
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert a.sentences[-1] == b.sentences[0]


def test_every_sentence_is_kept():
    text = _sentences(30)
    chunks = chunk_pages([PageText(page=1, blocks=(text,))], chunk_words=50, overlap_words=10)
    kept = {s for c in chunks for s in c.sentences}
    assert kept == set(split_sentences(text))


def test_overlong_sentence_is_cut_to_fit():
    long_sentence = " ".join(["word"] * 120)
    chunks = chunk_pages([PageText(page=1, blocks=(long_sentence,))], chunk_words=50, overlap_words=10)
    assert sum(len(c.text.split()) for c in chunks) >= 120
    assert all(len(c.text.split()) <= 50 for c in chunks)


@pytest.mark.parametrize("size,overlap", [(0, 0), (50, 50), (50, -1)])
def test_invalid_parameters(size, overlap):
    with pytest.raises(ValueError):
        chunk_pages([], chunk_words=size, overlap_words=overlap)
