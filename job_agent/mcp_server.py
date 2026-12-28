from __future__ import annotations

import asyncio
from pathlib import Path

from dotenv import load_dotenv
from google.genai.errors import APIError
from httpx import HTTPError
from mcp.server.fastmcp import FastMCP

from .resume_matching import (
    MAX_JOB_DESCRIPTION_CHARS,
    MAX_RESUME_PAGES,
    ResumeMatchInputError,
    ResumeMatcher,
)
from .request_limits import (
    PROVIDER_REQUEST_LIMIT,
    PROVIDER_REQUEST_WINDOW_SECONDS,
    RateLimitExceeded,
    SlidingWindowRateLimiter,
)
from .tools import analyse_job_description as _analyse_job_description

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAX_RESUME_TEXT_CHARS = 200_000
MATCH_TIMEOUT_SECONDS = 75
_provider_request_rate_limiter = SlidingWindowRateLimiter(
    PROVIDER_REQUEST_LIMIT,
    PROVIDER_REQUEST_WINDOW_SECONDS,
)

load_dotenv(PROJECT_ROOT / "job_agent" / ".env")

mcp = FastMCP("AI Job Application Agent")
_resume_matcher: ResumeMatcher | None = None


def _get_resume_matcher() -> ResumeMatcher:
    global _resume_matcher
    if _resume_matcher is None:
        _resume_matcher = ResumeMatcher()
    return _resume_matcher


def _validate_job_description(job_description: str) -> dict[str, str] | None:
    if not job_description.strip():
        return {
            "status": "needs_input",
            "error_code": "JOB_DESCRIPTION_REQUIRED",
            "message": "Provide a non-empty job description.",
        }
    if len(job_description) > MAX_JOB_DESCRIPTION_CHARS:
        return {
            "status": "needs_input",
            "error_code": "JOB_DESCRIPTION_TOO_LONG",
            "message": (
                f"The job description must be {MAX_JOB_DESCRIPTION_CHARS} "
                "characters or shorter."
            ),
        }
    return None


@mcp.tool()
def analyze_job_description(job_description: str) -> dict[str, object]:
    """Analyze job-description text locally; this tool does not call an AI provider."""
    invalid = _validate_job_description(job_description)
    if invalid is not None:
        return invalid
    return {
        "status": "complete",
        "analysis": _analyse_job_description(job_description),
    }


@mcp.tool()
async def match_resume_to_job(
    resume_pages: list[str],
    job_description: str,
    consent_to_send_resume: bool,
) -> dict[str, object]:
    """Compare resume pages with a job description; true consent sends selected text to Gemini."""
    if consent_to_send_resume is not True:
        return {
            "status": "needs_input",
            "error_code": "RESUME_CONSENT_REQUIRED",
            "message": (
                "Obtain explicit user consent before calling this tool with "
                "consent_to_send_resume=true. Without consent, no resume content "
                "is sent to Gemini."
            ),
        }

    invalid_job_description = _validate_job_description(job_description)
    if invalid_job_description is not None:
        return invalid_job_description
    if not resume_pages or any(not page.strip() for page in resume_pages):
        return {
            "status": "needs_input",
            "error_code": "RESUME_REQUIRED",
            "message": "Provide non-empty text for at least one resume page.",
        }
    if len(resume_pages) > MAX_RESUME_PAGES:
        return {
            "status": "needs_input",
            "error_code": "TOO_MANY_RESUME_PAGES",
            "message": f"Provide no more than {MAX_RESUME_PAGES} resume pages.",
        }
    if sum(map(len, resume_pages)) > MAX_RESUME_TEXT_CHARS:
        return {
            "status": "needs_input",
            "error_code": "RESUME_TEXT_TOO_LONG",
            "message": (
                f"Resume text must total {MAX_RESUME_TEXT_CHARS} characters or less."
            ),
        }

    try:
        _provider_request_rate_limiter.check("stdio")
    except RateLimitExceeded as exc:
        return {
            "status": "rate_limited",
            "error_code": "PROVIDER_RATE_LIMITED",
            "message": "Too many provider requests. Please wait before trying again.",
            "retry_after_seconds": exc.retry_after_seconds,
        }

    try:
        result = await asyncio.wait_for(
            _get_resume_matcher().match(resume_pages, job_description),
            timeout=MATCH_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        return {
            "status": "failed",
            "error_code": "MATCH_TIMEOUT",
            "message": "Resume matching took too long. Please try again.",
        }
    except ResumeMatchInputError as exc:
        return {
            "status": "needs_input",
            "error_code": "INVALID_MATCH_INPUT",
            "message": str(exc),
        }
    except (APIError, HTTPError, OSError, RuntimeError, ValueError):
        return {
            "status": "failed",
            "error_code": "MATCH_FAILED",
            "message": "Resume matching failed. Please try again.",
        }

    return {"status": "complete", "match": result}


if __name__ == "__main__":
    mcp.run(transport="stdio")
