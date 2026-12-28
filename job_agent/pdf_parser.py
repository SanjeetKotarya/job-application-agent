from __future__ import annotations

import os
from io import BytesIO
from multiprocessing import get_context
from multiprocessing.connection import Connection

from pypdf import PdfReader

PDF_PARSE_TIMEOUT_SECONDS = 15
PDF_PARSE_CPU_SECONDS = 10
PDF_PARSE_ADDRESS_SPACE_BYTES = 512 * 1024 * 1024


class PdfParserError(Exception):
    pass


class EncryptedPdfError(PdfParserError):
    pass


class PdfPageLimitError(PdfParserError):
    pass


class PdfTextLimitError(PdfParserError):
    pass


class PdfParseTimeoutError(PdfParserError):
    pass


class PdfParserUnavailableError(PdfParserError):
    pass


def parse_pdf_document(
    content: bytes,
    *,
    max_pages: int,
    max_text_chars: int,
) -> list[str]:
    reader = PdfReader(BytesIO(content))
    if reader.is_encrypted:
        raise EncryptedPdfError
    if len(reader.pages) > max_pages:
        raise PdfPageLimitError

    page_text: list[str] = []
    extracted_chars = 0
    for page in reader.pages:
        text = page.extract_text() or ""
        extracted_chars += len(text)
        if extracted_chars > max_text_chars:
            raise PdfTextLimitError
        page_text.append(text)
    return page_text


def _set_worker_limits() -> None:
    if os.name == "posix":
        import resource

        resource.setrlimit(
            resource.RLIMIT_CPU,
            (PDF_PARSE_CPU_SECONDS, PDF_PARSE_CPU_SECONDS + 1),
        )
        resource.setrlimit(
            resource.RLIMIT_AS,
            (PDF_PARSE_ADDRESS_SPACE_BYTES, PDF_PARSE_ADDRESS_SPACE_BYTES),
        )
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _parse_pdf_worker(
    connection: Connection,
    content: bytes,
    max_pages: int,
    max_text_chars: int,
) -> None:
    try:
        _set_worker_limits()
    except Exception:
        connection.send(("unavailable", None))
        connection.close()
        return

    try:
        page_text = parse_pdf_document(
            content,
            max_pages=max_pages,
            max_text_chars=max_text_chars,
        )
        connection.send(("ok", page_text))
    except EncryptedPdfError:
        connection.send(("encrypted", None))
    except PdfPageLimitError:
        connection.send(("page_limit", None))
    except PdfTextLimitError:
        connection.send(("text_limit", None))
    except Exception:
        connection.send(("invalid", None))
    finally:
        connection.close()


def parse_pdf_in_isolated_process(
    content: bytes,
    *,
    max_pages: int,
    max_text_chars: int,
) -> list[str]:
    context = get_context("spawn")
    receive_connection, send_connection = context.Pipe(duplex=False)
    process = context.Process(
        target=_parse_pdf_worker,
        args=(send_connection, content, max_pages, max_text_chars),
        daemon=True,
    )
    try:
        process.start()
    except Exception:
        receive_connection.close()
        send_connection.close()
        raise
    send_connection.close()
    try:
        if not receive_connection.poll(PDF_PARSE_TIMEOUT_SECONDS):
            raise PdfParseTimeoutError
        try:
            status, result = receive_connection.recv()
        except EOFError:
            raise PdfParserError from None

        if status == "encrypted":
            raise EncryptedPdfError
        if status == "page_limit":
            raise PdfPageLimitError
        if status == "text_limit":
            raise PdfTextLimitError
        if status == "unavailable":
            raise PdfParserUnavailableError
        if status != "ok" or not isinstance(result, list) or not all(
            isinstance(text, str) for text in result
        ):
            raise PdfParserError
        return result
    finally:
        receive_connection.close()
        if process.is_alive():
            process.terminate()
            process.join(timeout=1)
        if process.is_alive():
            process.kill()
        process.join()
        process.close()
