from __future__ import annotations

import logging


def log_sanitized_exception(
    logger: logging.Logger,
    event: str,
    error: Exception,
) -> None:
    status_code = getattr(error, "code", None)
    if isinstance(status_code, int):
        logger.error(
            "%s (exception_type=%s, status_code=%d)",
            event,
            type(error).__name__,
            status_code,
        )
        return
    logger.error("%s (exception_type=%s)", event, type(error).__name__)
