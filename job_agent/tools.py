
import asyncio
import logging
import re

from google.adk.tools import ToolContext
from google.genai.errors import APIError

from .resume_matching import ResumeMatchInputError, ResumeMatcher
from .safe_logging import log_sanitized_exception

logger = logging.getLogger(__name__)
MATCH_TOOL_TIMEOUT_SECONDS = 75
_resume_matcher: ResumeMatcher | None = None


def configure_resume_matcher(matcher: ResumeMatcher) -> None:
    global _resume_matcher
    _resume_matcher = matcher


async def match_resume_to_job(
    job_description: str,
    tool_context: ToolContext,
) -> dict[str, object]:
    if tool_context.state.get("temp:resume_provider_consent") is not True:
        return {
            "status": "needs_input",
            "error_code": "RESUME_CONSENT_REQUIRED",
            "message": (
                "Ask the user to attach a resume and explicitly consent before "
                "sending selected resume evidence and the job description to Gemini."
            ),
        }
    if tool_context.state.get("temp:resume_match_invoked") is True:
        return {
            "status": "failed",
            "error_code": "MATCH_CALL_LIMIT_REACHED",
            "message": "Resume matching can run only once per request.",
        }

    resume_pages = tool_context.state.get("temp:resume_pages")
    if (
        not isinstance(resume_pages, list)
        or not resume_pages
        or any(not isinstance(page, str) or not page.strip() for page in resume_pages)
    ):
        return {
            "status": "needs_input",
            "error_code": "RESUME_REQUIRED",
            "message": "Ask the user to attach a readable PDF resume.",
        }
    if not job_description.strip():
        return {
            "status": "needs_input",
            "error_code": "JOB_DESCRIPTION_REQUIRED",
            "message": "Ask the user to provide a job description.",
        }
    if _resume_matcher is None:
        logger.error("Resume matching tool has not been configured.")
        return {
            "status": "failed",
            "error_code": "MATCHER_UNAVAILABLE",
            "message": "Resume matching is unavailable. Please try again later.",
        }

    tool_context.state["temp:resume_match_invoked"] = True
    try:
        result = await asyncio.wait_for(
            _resume_matcher.match(resume_pages, job_description),
            timeout=MATCH_TOOL_TIMEOUT_SECONDS,
        )
    except ResumeMatchInputError as exc:
        return {
            "status": "needs_input",
            "error_code": "INVALID_MATCH_INPUT",
            "message": str(exc),
        }
    except asyncio.TimeoutError:
        logger.warning("Resume matching tool exceeded its time limit.")
        return {
            "status": "failed",
            "error_code": "MATCH_TIMEOUT",
            "message": "Resume matching took too long. Please try again.",
        }
    except (APIError, RuntimeError, ValueError) as exc:
        log_sanitized_exception(logger, "Resume matching tool failed", exc)
        return {
            "status": "failed",
            "error_code": "MATCH_FAILED",
            "message": "Resume matching failed. Please try again.",
        }

    return {"status": "complete", "match": result}


def analyse_job_description(job_description: str) -> dict:
    
    """
    Analyse a job description and extract technical skills
    and experience requirements.

    Args:
        job_description: The complete text of a job description.

    Returns:
        A dictionary containing extracted skills,
        experience requirements and word count.
    """

    # List of technical skills we want to identify
    skills = [
        "python",
        "sql",
        "javascript",
        "typescript",
        "react",
        "node.js",
        "html",
        "css",
        "java",
        "c++",
        "machine learning",
        "deep learning",
        "generative ai",
        "llm",
        "git",
        "docker",
        "aws",
        "google cloud",
        "data analysis",
        "rest api"
    ]

    # Convert text to lowercase for easier matching
    text = job_description.lower()

    # Find skills mentioned in the description
    found_skills = []

    for skill in skills:
        if skill in text:
            found_skills.append(skill)

    # Find experience requirements
    experience = re.findall(
        r'\b\d+\+?\s*(?:years?|yrs?)\b',
        text
    )

    # Count words
    word_count = len(job_description.split())

    # Return the results
    return {
        "skills_found": found_skills,
        "experience_requirements": experience,
        "word_count": word_count
    }
