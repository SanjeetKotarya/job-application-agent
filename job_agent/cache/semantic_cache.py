from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .config import CacheConfig
from .eligibility import PROMPT_VERSION, normalize_query
from .embeddings import Embedder, SentenceTransformerEmbedder, VectorIndex
from .metrics import CacheMetrics
from .storage import CacheStorage
from ..safe_logging import log_sanitized_exception

logger = logging.getLogger(__name__)
MODEL_ID = "gemini-3.5-flash-lite"
_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d ().-]{7,}\d)(?!\w)")


@dataclass(frozen=True)
class CacheLookup:
    hit: bool
    embedding: list[float]
    entry_id: str | None
    response: str | None
    similarity: float | None
    lookup_ms: float
    input_tokens_est: int
    output_tokens_est: int


class SemanticCache:
    """Persistent semantic response cache; SQLite is authoritative."""

    def __init__(
        self,
        database_path: Path,
        index_path: Path,
        *,
        embedder: Embedder | None = None,
    ) -> None:
        self.storage = CacheStorage(database_path)
        self.embedder = embedder or SentenceTransformerEmbedder()
        self.index = VectorIndex(index_path)
        self.metrics = CacheMetrics(self.storage)
        self._lock = threading.RLock()
        self._index_dirty = True
        with self._lock:
            self._rebuild_index_locked()

    @staticmethod
    def estimate_tokens(text: str) -> int:
        return (len(text) + 3) // 4

    @staticmethod
    def safe_to_store_response(response: str) -> bool:
        return bool(response.strip()) and len(response) <= 50_000 and not (
            _EMAIL.search(response) or _PHONE.search(response)
        ) and "<resume>" not in response.casefold()

    def get_config(self) -> CacheConfig:
        return self.storage.get_config()

    def save_config(self, config: CacheConfig) -> None:
        self.storage.save_config(config)
        self.storage.trim_entries(config.max_entries)
        if not config.enabled:
            with self._lock:
                self._index_dirty = True
                self._rebuild_index_locked()
            return
        with self._lock:
            self._index_dirty = True
            self._rebuild_index_locked()

    def _rebuild_index_locked(self) -> None:
        self.storage.expire_entries()
        try:
            self.index.rebuild(self.storage.active_vectors())
            self._index_dirty = False
        except Exception as exc:
            self._index_dirty = True
            log_sanitized_exception(logger, "Could not rebuild semantic vector index", exc)

    def lookup(
        self,
        normalized_query: str,
        *,
        user_scope: str,
        context_hash: str,
        config: CacheConfig,
        model_id: str = MODEL_ID,
        prompt_version: str = PROMPT_VERSION,
    ) -> CacheLookup:
        started = time.perf_counter()
        vector = self.embedder.encode(normalized_query)
        with self._lock:
            if self._index_dirty:
                self._rebuild_index_locked()
            if self._index_dirty:
                raise RuntimeError("The semantic vector index is unavailable.")
            candidates = self.index.search(vector)
            rows = self.storage.entries_for_candidates(
                [entry_id for entry_id, _ in candidates],
                user_scope=user_scope,
                context_hash=context_hash,
                model_id=model_id,
                prompt_version=prompt_version,
            )
            by_id = {row["id"]: row for row in rows}
            match: dict[str, Any] | None = None
            match_score: float | None = None
            for entry_id, score in candidates:
                if score >= config.similarity_threshold and entry_id in by_id:
                    match = by_id[entry_id]
                    match_score = score
                    break

            elapsed_ms = (time.perf_counter() - started) * 1000
            input_tokens = self.estimate_tokens(normalized_query)
            if match is None:
                return CacheLookup(
                    hit=False,
                    embedding=vector,
                    entry_id=None,
                    response=None,
                    similarity=candidates[0][1] if candidates else None,
                    lookup_ms=elapsed_ms,
                    input_tokens_est=input_tokens,
                    output_tokens_est=0,
                )

            self.storage.touch_entry(match["id"], match_score or 0.0)
            return CacheLookup(
                hit=True,
                embedding=vector,
                entry_id=match["id"],
                response=match["response"],
                similarity=match_score,
                lookup_ms=elapsed_ms,
                input_tokens_est=input_tokens,
                output_tokens_est=self.estimate_tokens(match["response"]),
            )

    def store(
        self,
        query: str,
        normalized_query: str,
        response: str,
        embedding: Sequence[float],
        *,
        user_scope: str,
        context_hash: str,
        config: CacheConfig,
        model_id: str = MODEL_ID,
        prompt_version: str = PROMPT_VERSION,
    ) -> tuple[str, bool]:
        if not self.safe_to_store_response(response):
            raise ValueError("The response did not pass cache safety checks.")
        if not config.enabled:
            raise ValueError("Cannot store a response while semantic caching is disabled.")

        now = time.time()
        with self._lock:
            self.storage.expire_entries(now)
            entry_id, inserted = self.storage.insert_entry(
                {
                    "original_query": query,
                    "normalized_query": normalize_query(normalized_query),
                    "embedding": [float(value) for value in embedding],
                    "response": response,
                    "created_at": now,
                    "similarity_threshold": config.similarity_threshold,
                    "model_id": model_id,
                    "prompt_version": prompt_version,
                    "user_scope": user_scope,
                    "context_hash": context_hash,
                    "expires_at": now + config.ttl_hours * 3600,
                    "input_tokens_est": self.estimate_tokens(query),
                    "output_tokens_est": self.estimate_tokens(response),
                },
                max_entries=config.max_entries,
            )
            self._index_dirty = True
            self._rebuild_index_locked()
        return entry_id, inserted

    def append_log(
        self,
        *,
        query_id: str,
        outcome: str,
        total_ms: float,
        lookup_ms: float = 0,
        generation_ms: float | None = None,
        similarity: float | None = None,
        bypass_reason: str | None = None,
        cache_entry_id: str | None = None,
        input_tokens_est: int = 0,
        output_tokens_est: int = 0,
        latency_saved_ms: float = 0,
    ) -> None:
        config = self.get_config()
        cost: float | None = None
        if (
            outcome == "hit"
            and config.input_price_usd_per_million is not None
            and config.output_price_usd_per_million is not None
        ):
            cost = (
                input_tokens_est * config.input_price_usd_per_million
                + output_tokens_est * config.output_price_usd_per_million
            ) / 1_000_000
        self.storage.add_request_log(
            {
                "created_at": time.time(),
                "query_id": query_id,
                "outcome": outcome,
                "similarity": similarity,
                "lookup_ms": lookup_ms,
                "generation_ms": generation_ms,
                "total_ms": total_ms,
                "latency_saved_ms": latency_saved_ms,
                "bypass_reason": bypass_reason,
                "cache_entry_id": cache_entry_id,
                "input_tokens_est": input_tokens_est,
                "output_tokens_est": output_tokens_est,
                "estimated_cost_usd": cost,
            }
        )

    def overview(self, period: str = "24h") -> dict[str, Any]:
        expired = self.storage.expire_entries()
        if expired:
            with self._lock:
                self._index_dirty = True
                self._rebuild_index_locked()
        return self.metrics.overview(period)

    def performance(self, period: str = "24h") -> dict[str, Any]:
        return self.metrics.performance(period)

    def list_entries(
        self,
        *,
        search: str = "",
        status: str = "active",
        sort_by: str = "created_at",
        descending: bool = True,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        return self.storage.list_entries(
            search=search,
            status=status,
            sort_by=sort_by,
            descending=descending,
            limit=limit,
            offset=offset,
        )

    def get_entry(self, entry_id: str) -> dict[str, Any] | None:
        return self.storage.get_entry(entry_id)

    def delete_entry(self, entry_id: str) -> bool:
        deleted = self.storage.delete_entry(entry_id)
        if deleted:
            with self._lock:
                self._index_dirty = True
                self._rebuild_index_locked()
        return deleted

    def clear_all(self) -> int:
        with self._lock:
            count = self.storage.clear_all()
            self._index_dirty = True
            self._rebuild_index_locked()
        return count

    def clear_expired(self) -> int:
        with self._lock:
            count = self.storage.clear_expired()
            self._index_dirty = True
            self._rebuild_index_locked()
        return count

    def rebuild_index(self) -> dict[str, object]:
        with self._lock:
            self._index_dirty = True
            self._rebuild_index_locked()
            if self._index_dirty:
                raise RuntimeError("The semantic vector index could not be rebuilt.")
            return self.index.health()

    def recent_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.metrics.recent_logs(limit)

    def health(self) -> dict[str, Any]:
        config = self.get_config()
        embedder_health = (
            self.embedder.health()
            if hasattr(self.embedder, "health")
            else {"model": "injected", "package_available": True, "loaded": True}
        )
        try:
            storage = self.storage.storage_info()
            database_ok = True
            database_error = None
        except Exception as exc:
            storage = {}
            database_ok = False
            database_error = str(exc)
        vector_health = self.index.health()
        dependencies_ready = bool(embedder_health.get("package_available")) and (
            vector_health["engine"] != "unavailable"
        )
        return {
            "status": (
                "disabled" if not config.enabled else (
                    "healthy" if database_ok and dependencies_ready else "degraded"
                )
            ),
            "database_ok": database_ok,
            "database_error": database_error,
            "embedding": embedder_health,
            "vector_index": vector_health,
            "storage": storage,
            "cache_enabled": config.enabled,
        }

    def rebuild_after_storage_change(self) -> None:
        with self._lock:
            self._index_dirty = True
            self._rebuild_index_locked()
