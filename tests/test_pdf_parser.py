from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace

import pytest
from pypdf import PdfWriter

import job_agent.pdf_parser as pdf_parser


class FakePdfPage:
    def __init__(self, text: str) -> None:
        self.text = text
        self.extracted = False

    def extract_text(self) -> str:
        self.extracted = True
        return self.text


def test_pdf_document_checks_page_and_extracted_text_limits(monkeypatch) -> None:
    pages = [FakePdfPage("first"), FakePdfPage("second")]
    reader = SimpleNamespace(is_encrypted=False, pages=pages)
    monkeypatch.setattr(pdf_parser, "PdfReader", lambda _: reader)

    with pytest.raises(pdf_parser.PdfPageLimitError):
        pdf_parser.parse_pdf_document(b"fixture", max_pages=1, max_text_chars=100)
    assert not any(page.extracted for page in pages)

    with pytest.raises(pdf_parser.PdfTextLimitError):
        pdf_parser.parse_pdf_document(b"fixture", max_pages=2, max_text_chars=8)
    assert all(page.extracted for page in pages)


def test_pdf_document_rejects_encrypted_files(monkeypatch) -> None:
    reader = SimpleNamespace(is_encrypted=True, pages=[])
    monkeypatch.setattr(pdf_parser, "PdfReader", lambda _: reader)

    with pytest.raises(pdf_parser.EncryptedPdfError):
        pdf_parser.parse_pdf_document(b"fixture", max_pages=60, max_text_chars=120_000)


def test_isolated_parser_returns_only_bounded_page_text() -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    content = BytesIO()
    writer.write(content)

    result = pdf_parser.parse_pdf_in_isolated_process(
        content.getvalue(),
        max_pages=60,
        max_text_chars=120_000,
    )

    assert result == [""]


def test_isolated_parser_reports_encrypted_pdf_without_details() -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.encrypt("synthetic-test-password")
    content = BytesIO()
    writer.write(content)

    with pytest.raises(pdf_parser.EncryptedPdfError):
        pdf_parser.parse_pdf_in_isolated_process(
            content.getvalue(),
            max_pages=60,
            max_text_chars=120_000,
        )


def test_isolated_parser_enforces_a_wall_clock_timeout(monkeypatch) -> None:
    monkeypatch.setattr(pdf_parser, "PDF_PARSE_TIMEOUT_SECONDS", 0)

    with pytest.raises(pdf_parser.PdfParseTimeoutError):
        pdf_parser.parse_pdf_in_isolated_process(
            b"fixture",
            max_pages=60,
            max_text_chars=120_000,
        )
