from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Sequence

from pydantic import ValidationError

from .config import CacheConfig
from ..safe_logging import log_sanitized_exception

logger = logging.getLogger(__name__)


class CacheStorage:
    """SQLite source of truth for cache entries, configuration, and metrics."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 10000")
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self) -> None:
        with self._lock, self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS cache_entries (
                    id TEXT PRIMARY KEY,
                    original_query TEXT NOT NULL,
                    normalized_query TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    response TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    last_accessed REAL NOT NULL,
                    access_count INTEGER NOT NULL DEFAULT 0,
                    similarity_threshold REAL NOT NULL,
                    last_similarity REAL NOT NULL DEFAULT 1.0,
                    model_id TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    user_scope TEXT NOT NULL,
                    context_hash TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    input_tokens_est INTEGER NOT NULL,
                    output_tokens_est INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_cache_active
                    ON cache_entries(status, expires_at);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_cache_dedupe
                    ON cache_entries(
                        normalized_query, model_id, prompt_version, user_scope, context_hash
                    ) WHERE status = 'active';
                CREATE INDEX IF NOT EXISTS idx_cache_scope
                    ON cache_entries(user_scope, context_hash, model_id, prompt_version);
                CREATE TABLE IF NOT EXISTS request_logs (
                    id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    query_id TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    similarity REAL,
                    lookup_ms REAL NOT NULL,
                    generation_ms REAL,
                    total_ms REAL NOT NULL,
                    latency_saved_ms REAL NOT NULL DEFAULT 0,
                    bypass_reason TEXT,
                    cache_entry_id TEXT,
                    input_tokens_est INTEGER NOT NULL DEFAULT 0,
                    output_tokens_est INTEGER NOT NULL DEFAULT 0,
                    estimated_cost_usd REAL
                );
                CREATE INDEX IF NOT EXISTS idx_request_logs_time
                    ON request_logs(created_at);
                CREATE TABLE IF NOT EXISTS cache_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS cache_counters (
                    key TEXT PRIMARY KEY,
                    value INTEGER NOT NULL DEFAULT 0
                );
                INSERT OR IGNORE INTO cache_counters(key, value)
                    VALUES ('expired_entries', 0), ('invalidated_entries', 0);
                """
            )

    def get_config(self) -> CacheConfig:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT value FROM cache_settings WHERE key = 'cache_config'"
            ).fetchone()
        if row is None:
            return CacheConfig()
        try:
            return CacheConfig.model_validate_json(row["value"])
        except ValidationError as exc:
            log_sanitized_exception(
                logger,
                "Stored semantic cache configuration is invalid; disabling caching",
                exc,
            )
            return CacheConfig(enabled=False)

    def save_config(self, config: CacheConfig) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO cache_settings(key, value) VALUES('cache_config', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (config.model_dump_json(),),
            )

    def expire_entries(self, now: float | None = None) -> int:
        timestamp = time.time() if now is None else now
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE cache_entries SET status = 'expired'
                WHERE status = 'active' AND expires_at <= ?
                """,
                (timestamp,),
            )
            expired = cursor.rowcount
            if expired:
                connection.execute(
                    "UPDATE cache_counters SET value = value + ? WHERE key = 'expired_entries'",
                    (expired,),
                )
            return expired

    def active_vectors(self, now: float | None = None) -> list[dict[str, Any]]:
        timestamp = time.time() if now is None else now
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, embedding_json FROM cache_entries
                WHERE status = 'active' AND expires_at > ?
                """,
                (timestamp,),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            try:
                result.append(
                    {"id": row["id"], "embedding": json.loads(row["embedding_json"])}
                )
            except (TypeError, json.JSONDecodeError):
                logger.warning("Skipping a cache row with malformed persisted embedding")
                continue
        return result

    def entries_for_candidates(
        self,
        ids: Sequence[str],
        *,
        user_scope: str,
        context_hash: str,
        model_id: str,
        prompt_version: str,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        if not ids:
            return []
        timestamp = time.time() if now is None else now
        placeholders = ",".join("?" for _ in ids)
        parameters: list[Any] = [
            user_scope,
            context_hash,
            model_id,
            prompt_version,
            timestamp,
            *ids,
        ]
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT id, original_query, response, created_at, last_accessed,
                       access_count, similarity_threshold, last_similarity, expires_at,
                       input_tokens_est, output_tokens_est
                FROM cache_entries
                WHERE user_scope = ? AND context_hash = ? AND model_id = ?
                  AND prompt_version = ? AND status = 'active' AND expires_at > ?
                  AND id IN ({placeholders})
                """,
                parameters,
            ).fetchall()
        return [dict(row) for row in rows]

    def insert_entry(
        self,
        entry: dict[str, Any],
        *,
        max_entries: int,
    ) -> tuple[str, bool]:
        entry_id = str(uuid.uuid4())
        now = float(entry["created_at"])
        with self._lock, self._connect() as connection:
            existing = connection.execute(
                """
                SELECT id FROM cache_entries
                WHERE normalized_query = ? AND model_id = ? AND prompt_version = ?
                  AND user_scope = ? AND context_hash = ? AND status = 'active'
                  AND expires_at > ?
                """,
                (
                    entry["normalized_query"],
                    entry["model_id"],
                    entry["prompt_version"],
                    entry["user_scope"],
                    entry["context_hash"],
                    now,
                ),
            ).fetchone()
            if existing:
                return str(existing["id"]), False

            connection.execute(
                """
                INSERT INTO cache_entries (
                    id, original_query, normalized_query, embedding_json, response,
                    created_at, last_accessed, access_count, similarity_threshold,
                    last_similarity, model_id, prompt_version, user_scope,
                    context_hash, expires_at, status, input_tokens_est, output_tokens_est
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, 1.0, ?, ?, ?, ?, ?, 'active', ?, ?)
                """,
                (
                    entry_id,
                    entry["original_query"],
                    entry["normalized_query"],
                    json.dumps(entry["embedding"], separators=(",", ":")),
                    entry["response"],
                    now,
                    now,
                    entry["similarity_threshold"],
                    entry["model_id"],
                    entry["prompt_version"],
                    entry["user_scope"],
                    entry["context_hash"],
                    entry["expires_at"],
                    entry["input_tokens_est"],
                    entry["output_tokens_est"],
                ),
            )
            excess = connection.execute(
                """
                SELECT id FROM cache_entries
                WHERE status = 'active'
                ORDER BY last_accessed DESC, created_at DESC
                LIMIT -1 OFFSET ?
                """,
                (max_entries,),
            ).fetchall()
            if excess:
                ids = [row["id"] for row in excess]
                placeholders = ",".join("?" for _ in ids)
                connection.execute(
                    f"DELETE FROM cache_entries WHERE id IN ({placeholders})", ids
                )
                connection.execute(
                    "UPDATE cache_counters SET value = value + ? WHERE key = 'invalidated_entries'",
                    (len(ids),),
                )
                if entry_id in ids:
                    return entry_id, False
        return entry_id, True

    def trim_entries(self, max_entries: int) -> int:
        with self._lock, self._connect() as connection:
            excess = connection.execute(
                """
                SELECT id FROM cache_entries
                WHERE status = 'active'
                ORDER BY last_accessed DESC, created_at DESC
                LIMIT -1 OFFSET ?
                """,
                (max_entries,),
            ).fetchall()
            if not excess:
                return 0
            ids = [row["id"] for row in excess]
            placeholders = ",".join("?" for _ in ids)
            connection.execute(
                f"DELETE FROM cache_entries WHERE id IN ({placeholders})", ids
            )
            connection.execute(
                "UPDATE cache_counters SET value = value + ? WHERE key = 'invalidated_entries'",
                (len(ids),),
            )
            return len(ids)

    def touch_entry(self, entry_id: str, similarity: float, now: float | None = None) -> None:
        timestamp = now or time.time()
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                UPDATE cache_entries
                SET last_accessed = ?, access_count = access_count + 1,
                    last_similarity = ?
                WHERE id = ? AND status = 'active'
                """,
                (timestamp, similarity, entry_id),
            )

    def get_entry(self, entry_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM cache_entries WHERE id = ?", (entry_id,)
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result.pop("embedding_json", None)
        return result

    def list_entries(
        self,
        *,
        search: str,
        status: str,
        sort_by: str,
        descending: bool,
        limit: int,
        offset: int,
    ) -> tuple[list[dict[str, Any]], int]:
        allowed_sort = {
            "created_at",
            "last_accessed",
            "access_count",
            "last_similarity",
            "expires_at",
        }
        order_column = sort_by if sort_by in allowed_sort else "created_at"
        clauses = ["status = ?"]
        values: list[Any] = [status]
        if search:
            clauses.append("(original_query LIKE ? OR response LIKE ?)")
            needle = f"%{search[:120]}%"
            values.extend((needle, needle))
        where = " AND ".join(clauses)
        direction = "DESC" if descending else "ASC"
        with self._lock, self._connect() as connection:
            total = int(
                connection.execute(
                    f"SELECT COUNT(*) FROM cache_entries WHERE {where}", values
                ).fetchone()[0]
            )
            rows = connection.execute(
                f"""
                SELECT id, original_query, substr(response, 1, 320) AS response_preview,
                       last_similarity, created_at, last_accessed, access_count,
                       expires_at, status
                FROM cache_entries WHERE {where}
                ORDER BY {order_column} {direction}
                LIMIT ? OFFSET ?
                """,
                [*values, limit, offset],
            ).fetchall()
        return [dict(row) for row in rows], total

    def delete_entry(self, entry_id: str) -> bool:
        with self._lock, self._connect() as connection:
            cursor = connection.execute("DELETE FROM cache_entries WHERE id = ?", (entry_id,))
            deleted = cursor.rowcount > 0
            if deleted:
                connection.execute(
                    "UPDATE cache_counters SET value = value + 1 WHERE key = 'invalidated_entries'"
                )
        return deleted

    def clear_all(self) -> int:
        with self._lock, self._connect() as connection:
            count = int(connection.execute("SELECT COUNT(*) FROM cache_entries").fetchone()[0])
            connection.execute("DELETE FROM cache_entries")
            if count:
                connection.execute(
                    "UPDATE cache_counters SET value = value + ? WHERE key = 'invalidated_entries'",
                    (count,),
                )
        return count

    def clear_expired(self, now: float | None = None) -> int:
        self.expire_entries(now)
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM cache_entries WHERE status = 'expired'"
            )
            return cursor.rowcount

    def counters(self) -> dict[str, int]:
        with self._lock, self._connect() as connection:
            rows = connection.execute("SELECT key, value FROM cache_counters").fetchall()
            active = connection.execute(
                "SELECT COUNT(*) FROM cache_entries WHERE status = 'active'"
            ).fetchone()[0]
            expired = connection.execute(
                "SELECT COUNT(*) FROM cache_entries WHERE status = 'expired'"
            ).fetchone()[0]
        result = {row["key"]: int(row["value"]) for row in rows}
        result["active_entries"] = int(active)
        result["expired_entries_current"] = int(expired)
        return result

    def add_request_log(self, log: dict[str, Any]) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO request_logs (
                    id, created_at, query_id, outcome, similarity, lookup_ms,
                    generation_ms, total_ms, latency_saved_ms, bypass_reason,
                    cache_entry_id, input_tokens_est, output_tokens_est, estimated_cost_usd
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    log["created_at"],
                    log["query_id"],
                    log["outcome"],
                    log.get("similarity"),
                    log.get("lookup_ms", 0),
                    log.get("generation_ms"),
                    log["total_ms"],
                    log.get("latency_saved_ms", 0),
                    log.get("bypass_reason"),
                    log.get("cache_entry_id"),
                    log.get("input_tokens_est", 0),
                    log.get("output_tokens_est", 0),
                    log.get("estimated_cost_usd"),
                ),
            )

    def request_logs(
        self,
        *,
        since: float | None = None,
        until: float | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        values: list[Any] = []
        if since is not None:
            clauses.append("created_at >= ?")
            values.append(since)
        if until is not None:
            clauses.append("created_at < ?")
            values.append(until)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = " LIMIT ?" if limit is not None else ""
        if limit is not None:
            values.append(limit)
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                f"SELECT * FROM request_logs {where} ORDER BY created_at DESC{limit_sql}",
                values,
            ).fetchall()
        return [dict(row) for row in rows]

    def average_response_ms(self, outcome: str) -> float | None:
        if outcome not in {"hit", "miss"}:
            raise ValueError("Average response latency supports hits or misses.")
        with self._lock, self._connect() as connection:
            value = connection.execute(
                "SELECT AVG(total_ms) FROM request_logs WHERE outcome = ?",
                (outcome,),
            ).fetchone()[0]
        return float(value) if value is not None else None

    def storage_info(self) -> dict[str, Any]:
        counters = self.counters()
        with self._lock, self._connect() as connection:
            logs = int(connection.execute("SELECT COUNT(*) FROM request_logs").fetchone()[0])
        return {
            "database_size_bytes": self.path.stat().st_size if self.path.exists() else 0,
            "request_log_entries": logs,
            **counters,
        }
