from __future__ import annotations

import logging
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from job_agent.cache import CacheConfig, SemanticCache
from job_agent.cache.eligibility import cache_eligibility, normalize_query


class DeterministicEmbedder:
    def encode(self, text: str) -> list[float]:
        normalized = normalize_query(text)
        if "python" in normalized:
            return [1.0, 0.0, 0.0]
        if "database" in normalized:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]


@pytest.fixture
def cache(tmp_path: Path) -> SemanticCache:
    return SemanticCache(
        tmp_path / "cache.sqlite3",
        tmp_path / "cache.faiss",
        embedder=DeterministicEmbedder(),
    )


def store_python_answer(cache: SemanticCache) -> str:
    config = cache.get_config()
    vector = DeterministicEmbedder().encode("What is Python?")
    entry_id, inserted = cache.store(
        "What is Python?",
        "what is python?",
        "Python is a programming language.",
        vector,
        user_scope="local-user",
        context_hash="general",
        config=config,
    )
    assert inserted
    return entry_id


def test_semantic_hit_requires_matching_user_and_context(cache: SemanticCache) -> None:
    config = cache.get_config()
    store_python_answer(cache)

    hit = cache.lookup(
        "explain Python",
        user_scope="local-user",
        context_hash="general",
        config=config,
    )
    other_user = cache.lookup(
        "What is Python?",
        user_scope="another-user",
        context_hash="general",
        config=config,
    )
    other_context = cache.lookup(
        "What is Python?",
        user_scope="local-user",
        context_hash="private-context",
        config=config,
    )

    assert hit.hit
    assert hit.response == "Python is a programming language."
    assert hit.similarity == pytest.approx(1.0)
    assert not other_user.hit
    assert not other_context.hit


def test_persisted_entries_rebuild_index_and_expire(tmp_path: Path) -> None:
    database = tmp_path / "cache.sqlite3"
    index = tmp_path / "cache.faiss"
    first = SemanticCache(database, index, embedder=DeterministicEmbedder())
    store_python_answer(first)

    reopened = SemanticCache(database, index, embedder=DeterministicEmbedder())
    assert reopened.health()["vector_index"]["indexed_entries"] == 1
    assert reopened.lookup(
        "What is Python?",
        user_scope="local-user",
        context_hash="general",
        config=reopened.get_config(),
    ).hit

    reopened.storage.expire_entries(now=time.time() + 25 * 60 * 60)
    reopened.rebuild_after_storage_change()
    assert reopened.lookup(
        "What is Python?",
        user_scope="local-user",
        context_hash="general",
        config=reopened.get_config(),
    ).hit is False


def test_concurrent_duplicate_stores_keep_one_entry(cache: SemanticCache) -> None:
    config = cache.get_config()

    def insert() -> tuple[str, bool]:
        vector = DeterministicEmbedder().encode("What is Python?")
        return cache.store(
            "What is Python?",
            "what is python?",
            "Python is a programming language.",
            vector,
            user_scope="local-user",
            context_hash="general",
            config=config,
        )

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda _: insert(), range(4)))

    assert sum(inserted for _, inserted in results) == 1
    entries, total = cache.list_entries(status="active")
    assert total == 1
    assert entries[0]["id"] in {entry_id for entry_id, _ in results}


@pytest.mark.parametrize(
    ("query", "uploaded", "fresh", "expected_reason"),
    [
        ("What is Python?", False, True, None),
        ("What can my resume improve?", False, True, "personal_or_contextual_query"),
        ("Explain Python", True, True, "uploaded_document"),
        ("Explain Python", False, False, "conversation_context"),
    ],
)
def test_cache_eligibility_bypasses_personal_or_contextual_queries(
    cache: SemanticCache,
    query: str,
    uploaded: bool,
    fresh: bool,
    expected_reason: str | None,
) -> None:
    result = cache_eligibility(
        query,
        has_uploaded_document=uploaded,
        session_is_fresh=fresh,
        config=cache.get_config(),
    )

    assert result.eligible is (expected_reason is None)
    assert result.reason == expected_reason


def test_response_with_personal_information_is_rejected(cache: SemanticCache) -> None:
    with pytest.raises(ValueError, match="safety checks"):
        cache.store(
            "What is Python?",
            "what is python?",
            "Contact me at person@example.com",
            DeterministicEmbedder().encode("What is Python?"),
            user_scope="local-user",
            context_hash="general",
            config=cache.get_config(),
        )


def test_invalid_persisted_configuration_disables_cache(
    cache: SemanticCache, caplog: pytest.LogCaptureFixture
) -> None:
    with sqlite3.connect(cache.storage.path) as connection:
        connection.execute(
            """
            INSERT INTO cache_settings(key, value) VALUES('cache_config', ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            ("not valid JSON",),
        )

    with caplog.at_level(logging.ERROR):
        config = cache.get_config()

    assert config.enabled is False
    assert "configuration is invalid" in caplog.text
