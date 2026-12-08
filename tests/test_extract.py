import pymupdf
import pytest

from conftest import make_image_only_pdf, make_pdf
from pdfqa.extract import PDFError, extract_pages


def test_extracts_text_with_one_based_page_numbers():
    data = make_pdf([["The first page talks about bicycles."], ["The second page talks about helmets."]])
    pages = extract_pages(data)
    assert [p.page for p in pages] == [1, 2]
    assert "helmets" in pages[1].text


def test_skips_blank_pages_but_keeps_numbering():
    data = make_pdf([["Some real text on page one."], [], ["More real text on page three."]])
    assert [p.page for p in extract_pages(data)] == [1, 3]


def test_empty_upload():
    with pytest.raises(PDFError, match="empty"):
        extract_pages(b"")


def test_not_a_pdf():
    with pytest.raises(PDFError, match="not a PDF"):
        extract_pages(b"hello, I am a text file")


def test_corrupted_pdf():
    with pytest.raises(PDFError, match="could not be opened"):
        extract_pages(b"%PDF-1.7\n this is not really a pdf")


def test_pdf_with_no_text():
    with pytest.raises(PDFError, match="no extractable text"):
        extract_pages(make_pdf([[]]))


def test_scanned_pdf_suggests_ocr():
    with pytest.raises(PDFError, match="OCR"):
        extract_pages(make_image_only_pdf())


def test_password_protected_pdf():
    doc = pymupdf.open(stream=make_pdf([["Secret text on this page."]]), filetype="pdf")
    data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")
    with pytest.raises(PDFError, match="password"):
        extract_pages(data)
