from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass

from .config import CacheConfig

PROMPT_VERSION = "job-agent-prompt-v1"
GENERAL_CONTEXT_HASH = hashlib.sha256(b"general-context-v1").hexdigest()
MAX_QUERY_CHARS = 800

_PRIVATE_OR_CONTEXTUAL = re.compile(
    r"\b(?:my|mine|i am|i have|i'm|me|myself|we|our|us|resume|curriculum vitae|"
    r"\bcv\b|cover letter|attached|uploaded|job description|job posting|job ad|"
    r"the posting|above|previous|earlier|latest|today|currently|current)\b",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d ().-]{7,}\d)(?!\w)")


@dataclass(frozen=True)
class Eligibility:
    eligible: bool
    reason: str | None
    normalized_query: str
    query_id: str
    context_hash: str = GENERAL_CONTEXT_HASH


def normalize_query(query: str) -> str:
    normalized = unicodedata.normalize("NFKC", query).casefold()
    return " ".join(normalized.split())


def query_identifier(normalized_query: str) -> str:
    return hashlib.sha256(normalized_query.encode("utf-8")).hexdigest()[:16]


def cache_eligibility(
    query: str,
    *,
    has_uploaded_document: bool,
    session_is_fresh: bool,
    config: CacheConfig,
) -> Eligibility:
    normalized = normalize_query(query)
    query_id = query_identifier(normalized)
    reason: str | None = None

    if not config.enabled:
        reason = "cache_disabled"
    elif has_uploaded_document:
        reason = "uploaded_document"
    elif not session_is_fresh:
        reason = "conversation_context"
    elif len(normalized) < config.min_query_chars:
        reason = "query_too_short"
    elif len(normalized) > MAX_QUERY_CHARS:
        reason = "query_too_long"
    elif _EMAIL.search(query) or _PHONE.search(query):
        reason = "possible_personal_information"
    elif _PRIVATE_OR_CONTEXTUAL.search(query):
        reason = "personal_or_contextual_query"

    return Eligibility(
        eligible=reason is None,
        reason=reason,
        normalized_query=normalized,
        query_id=query_id,
    )
