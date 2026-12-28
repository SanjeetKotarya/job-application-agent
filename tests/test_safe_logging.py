from __future__ import annotations

import logging

from google.genai.errors import ServerError

from job_agent.safe_logging import log_sanitized_exception


def test_sanitized_exception_log_excludes_message_and_traceback(caplog) -> None:
    logger = logging.getLogger("test.safe_logging")

    with caplog.at_level(logging.ERROR, logger=logger.name):
        try:
            raise RuntimeError("PRIVATE_RESUME_CONTENT")
        except RuntimeError as exc:
            log_sanitized_exception(logger, "Provider call failed", exc)

    assert "Provider call failed" in caplog.text
    assert "RuntimeError" in caplog.text
    assert "PRIVATE_RESUME_CONTENT" not in caplog.text
    assert caplog.records[0].exc_info is None


def test_sanitized_provider_error_log_includes_status_without_response_body(caplog) -> None:
    logger = logging.getLogger("test.safe_logging.provider")
    error = ServerError(
        500,
        {"error": {"status": "INTERNAL", "message": "PRIVATE_PROVIDER_RESPONSE"}},
    )

    with caplog.at_level(logging.ERROR, logger=logger.name):
        log_sanitized_exception(logger, "Gemini request failed", error)

    assert "Gemini request failed" in caplog.text
    assert "exception_type=ServerError" in caplog.text
    assert "status_code=500" in caplog.text
    assert "PRIVATE_PROVIDER_RESPONSE" not in caplog.text
    assert caplog.records[0].exc_info is None
