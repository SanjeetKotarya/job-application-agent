from __future__ import annotations

from .evaluation_schema import EvaluationProfile

PROFILE_GUIDANCE: dict[str, str] = {
    "job_description": (
        "Check skill and experience extraction, job responsibility interpretation, "
        "mandatory versus preferred requirements, and invented requirements."
    ),
    "resume_analysis": (
        "Check whether resume claims are supported, skills are identified accurately, "
        "gaps are recognised, recommendations are relevant, and experience is not invented."
    ),
    "resume_job_match": (
        "Check skill, experience, and qualification alignment, gaps, fairness, and "
        "unsupported assumptions. Do not infer protected traits."
    ),
    "interview": (
        "Check question relevance, technical accuracy, appropriate difficulty, "
        "explanations, and alignment with any supplied job description."
    ),
    "general_guidance": (
        "Check practical usefulness, relevance, completeness, and whether advice is actionable."
    ),
}


def select_profile(query: str, configured: EvaluationProfile = "auto") -> str:
    if configured != "auto":
        return configured
    text = query.casefold()
    if any(term in text for term in ("interview", "interview question", "mock interview")):
        return "interview"
    if any(term in text for term in ("match my resume", "fit this job", "match against")):
        return "resume_job_match"
    if any(term in text for term in ("resume", "cv", "curriculum vitae")):
        return "resume_analysis"
    if any(term in text for term in ("job description", "job posting", "job ad", "requirements")):
        return "job_description"
    return "general_guidance"


def profile_guidance(profile: str) -> str:
    return PROFILE_GUIDANCE.get(profile, PROFILE_GUIDANCE["general_guidance"])
