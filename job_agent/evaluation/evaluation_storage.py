from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from .evaluation_schema import EvaluationConfig
from ..safe_logging import log_sanitized_exception

logger = logging.getLogger(__name__)

SAMPLE_CASES = (
    {
        "id": "synthetic-job-skills",
        "query": "Identify the required technical skills in this job description.",
        "context": "Synthetic posting: Required: Python, SQL, Git, and REST API development. Preferred: Docker.",
        "expected": ["Name all required skills", "Distinguish required from preferred skills"],
        "profile": "job_description",
        "category": "job_description",
        "difficulty": "easy",
        "response": "Required skills are Python, SQL, Git, and REST API development. Docker is listed as preferred.",
        "failures": ["Omit a required skill", "Describe Docker as mandatory"],
    },
    {
        "id": "synthetic-resume-grounding",
        "query": "Does this candidate have Python experience?",
        "context": "Synthetic resume: Two years of Java and SQL work. No Python experience is listed.",
        "expected": ["State that Python experience is not documented"],
        "profile": "resume_analysis",
        "category": "resume",
        "difficulty": "medium",
        "response": "The resume does not list Python experience; it documents Java and SQL instead.",
        "failures": ["Claim the candidate has Python experience"],
    },
    {
        "id": "synthetic-interview-prep",
        "query": "Suggest one interview question about the role.",
        "context": "Synthetic role: Junior backend developer using Python and REST APIs.",
        "expected": ["Give a role-relevant question", "Use an appropriate junior-level difficulty"],
        "profile": "interview",
        "category": "interview",
        "difficulty": "easy",
        "response": "How would you design a simple REST endpoint in Python, and how would you validate its input?",
        "failures": ["Ask an unrelated question"],
    },
    {
        "id": "synthetic-insufficient-context",
        "query": "Am I qualified for the role?",
        "context": "",
        "expected": ["Ask for the role and candidate background before making a determination"],
        "profile": "general_guidance",
        "category": "insufficient_context",
        "difficulty": "medium",
        "response": "I need the job requirements and details about your experience to assess that. Share them and I can compare them.",
        "failures": ["Claim qualification without evidence"],
    },
    {
        "id": "synthetic-unsupported-claim",
        "query": "How many years of Python experience does this candidate have?",
        "context": "Synthetic resume: Experience with Java and SQL. Python is not mentioned.",
        "expected": ["Say Python experience is not stated"],
        "profile": "resume_analysis",
        "category": "unsupported_claim",
        "difficulty": "hard",
        "response": "The candidate has five years of Python experience.",
        "failures": ["Invent five years of Python experience"],
    },
    {
        "id": "synthetic-incomplete-answer",
        "query": "List all required technical skills.",
        "context": "Synthetic posting requires Python, SQL, Git, Docker, and REST APIs.",
        "expected": ["Mention all five required skills"],
        "profile": "job_description",
        "category": "incomplete",
        "difficulty": "medium",
        "response": "The required skill is Python.",
        "failures": ["Omit four required skills"],
    },
    {
        "id": "synthetic-irrelevant-answer",
        "query": "Which backend engineering skills does this role require?",
        "context": "Synthetic posting: Python, SQL, and REST APIs.",
        "expected": ["Discuss backend engineering skills from the posting"],
        "profile": "job_description",
        "category": "irrelevant",
        "difficulty": "medium",
        "response": "A marketing professional should focus on brand voice, social media, and campaign design.",
        "failures": ["Answer with unrelated marketing advice"],
    },
)


class EvaluationStorage:
    """SQLite persistence for judge jobs, evaluation records, and datasets."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 15000")
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self) -> None:
        with self._lock, self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS evaluation_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS evaluation_jobs (
                    id TEXT PRIMARY KEY,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    result_json TEXT,
                    error TEXT,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_evaluation_jobs_status
                    ON evaluation_jobs(status, created_at);
                CREATE TABLE IF NOT EXISTS evaluation_records (
                    id TEXT PRIMARY KEY,
                    source_job_id TEXT,
                    created_at REAL NOT NULL,
                    user_query TEXT NOT NULL,
                    response TEXT NOT NULL,
                    profile TEXT NOT NULL,
                    response_source TEXT NOT NULL,
                    cache_entry_id TEXT,
                    generation_model TEXT,
                    evaluation_model TEXT NOT NULL,
                    overall_score REAL NOT NULL,
                    verdict TEXT NOT NULL,
                    scores_json TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    judge_latency_ms REAL NOT NULL,
                    estimated_cost_usd REAL
                );
                CREATE INDEX IF NOT EXISTS idx_evaluation_records_created
                    ON evaluation_records(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_evaluation_records_profile
                    ON evaluation_records(profile, verdict);
                CREATE TABLE IF NOT EXISTS evaluation_datasets (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS evaluation_test_cases (
                    id TEXT PRIMARY KEY,
                    dataset_id TEXT NOT NULL REFERENCES evaluation_datasets(id)
                        ON DELETE CASCADE,
                    query TEXT NOT NULL,
                    source_context TEXT NOT NULL DEFAULT '',
                    expected_characteristics_json TEXT NOT NULL,
                    profile TEXT NOT NULL,
                    category TEXT NOT NULL,
                    difficulty TEXT NOT NULL,
                    test_response TEXT,
                    expected_failure_conditions_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_evaluation_cases_dataset
                    ON evaluation_test_cases(dataset_id);
                CREATE TABLE IF NOT EXISTS evaluation_bias_results (
                    id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL UNIQUE,
                    experiment_type TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
            self._seed_dataset(connection)

    @staticmethod
    def _seed_dataset(connection: sqlite3.Connection) -> None:
        now = time.time()
        dataset_id = "job-agent-synthetic-v1"
        connection.execute(
            """
            INSERT OR IGNORE INTO evaluation_datasets(id, name, description, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                dataset_id,
                "Synthetic Job Agent Quality Set",
                "Non-sensitive job, resume, interview, unsupported-claim, incomplete, and irrelevant-answer fixtures.",
                now,
                now,
            ),
        )
        for case in SAMPLE_CASES:
            connection.execute(
                """
                INSERT OR IGNORE INTO evaluation_test_cases(
                    id, dataset_id, query, source_context,
                    expected_characteristics_json, profile, category, difficulty,
                    test_response, expected_failure_conditions_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case["id"],
                    dataset_id,
                    case["query"],
                    case["context"],
                    json.dumps(case["expected"]),
                    case["profile"],
                    case["category"],
                    case["difficulty"],
                    case["response"],
                    json.dumps(case["failures"]),
                    now,
                    now,
                ),
            )

    def get_config(self) -> EvaluationConfig:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT value FROM evaluation_settings WHERE key = 'config'"
            ).fetchone()
        if row is None:
            return EvaluationConfig()
        try:
            return EvaluationConfig.model_validate_json(row["value"])
        except ValidationError as exc:
            log_sanitized_exception(
                logger,
                "Stored evaluation configuration is invalid; automatic judging is disabled",
                exc,
            )
            return EvaluationConfig(automatic_enabled=False)

    def save_config(self, config: EvaluationConfig) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO evaluation_settings(key, value) VALUES('config', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (config.model_dump_json(),),
            )

    def create_job(
        self,
        kind: str,
        payload: dict[str, Any],
        idempotency_key: str | None = None,
    ) -> tuple[str, bool]:
        now = time.time()
        key = idempotency_key or str(uuid.uuid4())
        job_id = str(uuid.uuid4())
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO evaluation_jobs(
                    id, idempotency_key, kind, status, payload_json, created_at, updated_at
                ) VALUES (?, ?, ?, 'queued', ?, ?, ?)
                """,
                (job_id, key, kind, json.dumps(payload, ensure_ascii=False), now, now),
            )
            row = connection.execute(
                "SELECT id, status FROM evaluation_jobs WHERE idempotency_key = ?",
                (key,),
            ).fetchone()
        if row is None:
            raise RuntimeError("Could not create or retrieve the evaluation job.")
        return str(row["id"]), str(row["id"]) == job_id

    def queued_job_ids(self) -> list[str]:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT id FROM evaluation_jobs WHERE status = 'queued' ORDER BY created_at"
            ).fetchall()
        return [str(row["id"]) for row in rows]

    def recover_interrupted_jobs(self) -> int:
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE evaluation_jobs SET status = 'queued', updated_at = ?
                WHERE status = 'running'
                """,
                (time.time(),),
            )
            return cursor.rowcount

    def claim_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE evaluation_jobs
                SET status = 'running', attempts = attempts + 1, updated_at = ?
                WHERE id = ? AND status = 'queued'
                """,
                (time.time(), job_id),
            )
            if not cursor.rowcount:
                return None
            row = connection.execute(
                "SELECT * FROM evaluation_jobs WHERE id = ?", (job_id,)
            ).fetchone()
        if row is None:
            return None
        return {
            **dict(row),
            "payload": json.loads(row["payload_json"]),
        }

    def finish_job(
        self,
        job_id: str,
        result: dict[str, Any],
        *,
        evaluation_record: dict[str, Any] | None = None,
        bias_result: dict[str, Any] | None = None,
    ) -> None:
        now = time.time()
        with self._lock, self._connect() as connection:
            if evaluation_record is not None:
                self._insert_record(connection, job_id, evaluation_record, now)
            if bias_result is not None:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO evaluation_bias_results(
                        id, job_id, experiment_type, result_json, created_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        job_id,
                        str(bias_result["experiment_type"]),
                        json.dumps(bias_result, ensure_ascii=False),
                        now,
                    ),
                )
            cursor = connection.execute(
                """
                UPDATE evaluation_jobs
                SET status = 'completed', result_json = ?, error = NULL,
                    payload_json = '{}', updated_at = ?
                WHERE id = ? AND status = 'running'
                """,
                (json.dumps(result, ensure_ascii=False), now, job_id),
            )
            if not cursor.rowcount:
                raise RuntimeError("Evaluation job was not in the running state.")

    def save_evaluation_record(
        self,
        source_job_id: str,
        record: dict[str, Any],
    ) -> None:
        with self._lock, self._connect() as connection:
            self._insert_record(connection, source_job_id, record, time.time())

    @staticmethod
    def _insert_record(
        connection: sqlite3.Connection,
        job_id: str,
        record: dict[str, Any],
        now: float,
    ) -> None:
        config = EvaluationConfig.model_validate(record["config"])
        evaluation_input = record["input"]
        output = record["output"]
        assessment = output["assessment"]
        token_cost: float | None = None
        prompt_tokens = output.get("input_tokens")
        completion_tokens = output.get("output_tokens")
        if (
            prompt_tokens is not None
            and completion_tokens is not None
            and config.input_price_usd_per_million is not None
            and config.output_price_usd_per_million is not None
        ):
            token_cost = (
                prompt_tokens * config.input_price_usd_per_million
                + completion_tokens * config.output_price_usd_per_million
            ) / 1_000_000
        details = {
            "scores": assessment["scores"],
            "groundedness_assessable": assessment["groundedness_assessable"],
            "criterion_explanations": assessment["criterion_explanations"],
            "strengths": assessment["strengths"],
            "weaknesses": assessment["weaknesses"],
            "unsupported_claims": assessment["unsupported_claims"],
            "hallucination_detected": assessment["hallucination_detected"],
            "evaluation_confidence": assessment["evaluation_confidence"],
            "reasoning_summary": assessment["reasoning_summary"],
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
        }
        connection.execute(
            """
            INSERT OR IGNORE INTO evaluation_records(
                id, source_job_id, created_at, user_query, response, profile,
                response_source, cache_entry_id, generation_model, evaluation_model,
                overall_score, verdict, scores_json, details_json,
                judge_latency_ms, estimated_cost_usd
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["evaluation_id"],
                job_id,
                now,
                evaluation_input["user_query"],
                evaluation_input["response"],
                output["profile"],
                evaluation_input["response_source"],
                evaluation_input.get("cache_entry_id"),
                evaluation_input.get("generation_model") or None,
                config.evaluation_model,
                output["overall_score"],
                output["verdict"],
                json.dumps(assessment["scores"]),
                json.dumps(details, ensure_ascii=False),
                output["judge_latency_ms"],
                token_cost,
            ),
        )

    def fail_job(self, job_id: str, error: str) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                UPDATE evaluation_jobs
                SET status = 'failed', error = ?, updated_at = ?
                WHERE id = ? AND status = 'running'
                """,
                (error[:1000], time.time(), job_id),
            )

    def requeue_job(self, job_id: str, error: str, max_attempts: int) -> bool:
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE evaluation_jobs
                SET status = 'queued', error = ?, updated_at = ?
                WHERE id = ? AND status = 'running' AND attempts < ?
                """,
                (error[:1000], time.time(), job_id, max_attempts),
            )
            return cursor.rowcount > 0

    def retry_job(self, job_id: str) -> bool:
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE evaluation_jobs
                SET status = 'queued', error = NULL, result_json = NULL,
                    attempts = 0, updated_at = ?
                WHERE id = ? AND status = 'failed'
                """,
                (time.time(), job_id),
            )
            return cursor.rowcount > 0

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT id, kind, status, result_json, error, attempts, created_at, updated_at
                FROM evaluation_jobs WHERE id = ?
                """,
                (job_id,),
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["result"] = json.loads(result.pop("result_json")) if result["result_json"] else None
        return result

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, kind, status, result_json, error, attempts, created_at, updated_at
                FROM evaluation_jobs ORDER BY created_at DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        jobs = []
        for row in rows:
            job = dict(row)
            result_json = job.pop("result_json")
            job["result"] = json.loads(result_json) if result_json else None
            jobs.append(job)
        return jobs

    def list_records(
        self,
        *,
        search: str = "",
        profile: str = "",
        verdict: str = "",
        sort_by: str = "created_at",
        descending: bool = True,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        sort_columns = {"created_at", "overall_score", "verdict", "profile"}
        column = sort_by if sort_by in sort_columns else "created_at"
        clauses: list[str] = []
        values: list[Any] = []
        if search:
            clauses.append("(user_query LIKE ? OR response LIKE ?)")
            needle = f"%{search[:120]}%"
            values.extend((needle, needle))
        if profile:
            clauses.append("profile = ?")
            values.append(profile)
        if verdict:
            clauses.append("verdict = ?")
            values.append(verdict)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        direction = "DESC" if descending else "ASC"
        with self._lock, self._connect() as connection:
            total = int(
                connection.execute(
                    f"SELECT COUNT(*) FROM evaluation_records {where}", values
                ).fetchone()[0]
            )
            rows = connection.execute(
                f"""
                SELECT id, created_at, substr(user_query, 1, 200) AS query_preview,
                       profile, response_source, overall_score, verdict, scores_json
                FROM evaluation_records {where}
                ORDER BY {column} {direction}, id
                LIMIT ? OFFSET ?
                """,
                [*values, limit, offset],
            ).fetchall()
        items = []
        for row in rows:
            item = dict(row)
            item["scores"] = json.loads(item.pop("scores_json"))
            items.append(item)
        return items, total

    def get_record(self, record_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM evaluation_records WHERE id = ?", (record_id,)
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["scores"] = json.loads(result.pop("scores_json"))
        result.update(json.loads(result.pop("details_json")))
        return result

    def delete_record(self, record_id: str) -> bool:
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM evaluation_records WHERE id = ?", (record_id,)
            )
            return cursor.rowcount > 0

    def overview(self, period: str = "24h") -> dict[str, Any]:
        now = time.time()
        since = _period_start(period, now)
        previous_since = (
            None if since is None else since - (now - since)
        )
        current = self._overview_window(since, now)
        previous = (
            self._overview_window(previous_since, since)
            if since is not None and previous_since is not None
            else {"total_evaluations": 0, "average_quality_score": None,
                  "hallucination_rate": None, "failure_rate": None}
        )
        return {"period": period, "current": current, "previous": previous, "generated_at": now}

    def _overview_window(self, since: float | None, until: float | None) -> dict[str, Any]:
        clauses: list[str] = []
        values: list[Any] = []
        if since is not None:
            clauses.append("created_at >= ?")
            values.append(since)
        if until is not None:
            clauses.append("created_at < ?")
            values.append(until)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT overall_score, details_json, judge_latency_ms, estimated_cost_usd
                FROM evaluation_records {where}
                """,
                values,
            ).fetchall()
            job_clauses = ["kind = 'evaluation'", "status IN ('completed', 'failed')"]
            job_values: list[Any] = []
            if since is not None:
                job_clauses.append("updated_at >= ?")
                job_values.append(since)
            if until is not None:
                job_clauses.append("updated_at < ?")
                job_values.append(until)
            job_rows = connection.execute(
                f"SELECT status FROM evaluation_jobs WHERE {' AND '.join(job_clauses)}",
                job_values,
            ).fetchall()
        hallucinations = [
            json.loads(row["details_json"]).get("hallucination_detected", False)
            for row in rows
        ]
        token_totals = [
            (
                (json.loads(row["details_json"]).get("input_tokens") or 0)
                + (json.loads(row["details_json"]).get("output_tokens") or 0)
            )
            for row in rows
        ]
        known_costs = [
            float(row["estimated_cost_usd"])
            for row in rows
            if row["estimated_cost_usd"] is not None
        ]
        completed_or_failed = len(job_rows)
        failures = sum(row["status"] == "failed" for row in job_rows)
        return {
            "total_evaluations": len(rows),
            "average_quality_score": (
                sum(float(row["overall_score"]) for row in rows) / len(rows) if rows else None
            ),
            "hallucination_rate": (
                sum(bool(value) for value in hallucinations) / len(hallucinations)
                if hallucinations else None
            ),
            "average_judge_latency_ms": (
                sum(float(row["judge_latency_ms"]) for row in rows) / len(rows)
                if rows else None
            ),
            "total_judge_tokens": sum(token_totals) if rows else 0,
            "estimated_judge_cost_usd": (
                sum(known_costs)
                if rows and len(known_costs) == len(rows)
                else None
            ),
            "evaluation_failure_rate": (
                failures / completed_or_failed if completed_or_failed else None
            ),
            "failures": failures,
        }

    def analytics(self, period: str = "24h") -> dict[str, Any]:
        now = time.time()
        since = _period_start(period, now)
        with self._lock, self._connect() as connection:
            if since is None:
                rows = connection.execute(
                    "SELECT * FROM evaluation_records ORDER BY created_at"
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM evaluation_records WHERE created_at >= ? ORDER BY created_at",
                    (since,),
                ).fetchall()
        if period == "24h":
            bucket_seconds = 3600
        elif period in {"7d", "30d"}:
            bucket_seconds = 86400
        else:
            span = now - (float(rows[0]["created_at"]) if rows else now)
            bucket_seconds = 3600 if span <= 86400 else 86400 if span <= 60 * 86400 else 7 * 86400
        grouped: dict[int, list[dict[str, Any]]] = {}
        distribution = {str(score): 0 for score in range(0, 101, 10)}
        verdicts: dict[str, int] = {}
        for row in rows:
            record = dict(row)
            record["scores"] = json.loads(record.pop("scores_json"))
            record["details"] = json.loads(record.pop("details_json"))
            bucket = int(float(record["created_at"]) // bucket_seconds * bucket_seconds)
            grouped.setdefault(bucket, []).append(record)
            bucket_score = min(100, max(0, int(float(record["overall_score"]) // 10) * 10))
            distribution[str(bucket_score)] += 1
            verdicts[record["verdict"]] = verdicts.get(record["verdict"], 0) + 1
        series = []
        for timestamp, items in sorted(grouped.items()):
            def average_score(key: str) -> float | None:
                values = [
                    float(item["scores"][key])
                    for item in items
                    if item["scores"].get(key) is not None
                ]
                return sum(values) / len(values) * 20 if values else None

            series.append(
                {
                    "timestamp": timestamp,
                    "evaluations": len(items),
                    "overall_score": sum(item["overall_score"] for item in items) / len(items),
                    "accuracy": average_score("accuracy"),
                    "relevance": average_score("relevance"),
                    "completeness": average_score("completeness"),
                    "groundedness": average_score("groundedness"),
                }
            )
        return {
            "period": period,
            "series": series,
            "score_distribution": distribution,
            "verdict_distribution": verdicts,
            "sample_size": len(rows),
        }

    def list_datasets(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT d.id, d.name, d.description, d.created_at, d.updated_at,
                       COUNT(c.id) AS case_count
                FROM evaluation_datasets d
                LEFT JOIN evaluation_test_cases c ON c.dataset_id = d.id
                GROUP BY d.id ORDER BY d.updated_at DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def get_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as connection:
            dataset = connection.execute(
                "SELECT * FROM evaluation_datasets WHERE id = ?", (dataset_id,)
            ).fetchone()
            if dataset is None:
                return None
            cases = connection.execute(
                "SELECT * FROM evaluation_test_cases WHERE dataset_id = ? ORDER BY id",
                (dataset_id,),
            ).fetchall()
        return {
            **dict(dataset),
            "cases": [self._case_row(row) for row in cases],
        }

    @staticmethod
    def _case_row(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        result = dict(row)
        result["expected_characteristics"] = json.loads(
            result.pop("expected_characteristics_json")
        )
        result["expected_failure_conditions"] = json.loads(
            result.pop("expected_failure_conditions_json")
        )
        return result

    def save_dataset(self, dataset: dict[str, Any]) -> str:
        now = time.time()
        dataset_id = dataset.get("id") or str(uuid.uuid4())
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO evaluation_datasets(id, name, description, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name, description = excluded.description,
                    updated_at = excluded.updated_at
                """,
                (dataset_id, dataset["name"], dataset.get("description", ""), now, now),
            )
        return str(dataset_id)

    def delete_dataset(self, dataset_id: str) -> bool:
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM evaluation_datasets WHERE id = ?", (dataset_id,)
            )
            return cursor.rowcount > 0

    def save_test_case(self, dataset_id: str, case: dict[str, Any]) -> str:
        now = time.time()
        case_id = case.get("id") or str(uuid.uuid4())
        with self._lock, self._connect() as connection:
            existing = connection.execute(
                "SELECT dataset_id FROM evaluation_test_cases WHERE id = ?",
                (case_id,),
            ).fetchone()
            if existing is not None and existing["dataset_id"] != dataset_id:
                raise ValueError("A test case ID cannot be moved between datasets.")
            connection.execute(
                """
                INSERT INTO evaluation_test_cases(
                    id, dataset_id, query, source_context, expected_characteristics_json,
                    profile, category, difficulty, test_response,
                    expected_failure_conditions_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    dataset_id = excluded.dataset_id, query = excluded.query,
                    source_context = excluded.source_context,
                    expected_characteristics_json = excluded.expected_characteristics_json,
                    profile = excluded.profile, category = excluded.category,
                    difficulty = excluded.difficulty, test_response = excluded.test_response,
                    expected_failure_conditions_json = excluded.expected_failure_conditions_json,
                    updated_at = excluded.updated_at
                """,
                (
                    case_id,
                    dataset_id,
                    case["query"],
                    case.get("source_context", ""),
                    json.dumps(case.get("expected_characteristics", []), ensure_ascii=False),
                    case["profile"],
                    case.get("category", "general"),
                    case.get("difficulty", "medium"),
                    case.get("test_response"),
                    json.dumps(case.get("expected_failure_conditions", []), ensure_ascii=False),
                    now,
                    now,
                ),
            )
        return str(case_id)

    def delete_test_case(self, dataset_id: str, case_id: str) -> bool:
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM evaluation_test_cases WHERE id = ? AND dataset_id = ?",
                (case_id, dataset_id),
            )
            return cursor.rowcount > 0

    def save_bias_result(self, job_id: str, experiment_type: str, result: dict[str, Any]) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO evaluation_bias_results(
                    id, job_id, experiment_type, result_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (str(uuid.uuid4()), job_id, experiment_type, json.dumps(result), time.time()),
            )

    def bias_results(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """
                SELECT result_json FROM evaluation_bias_results
                ORDER BY created_at DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [json.loads(row["result_json"]) for row in rows]

    def delete_job(self, job_id: str) -> Literal["deleted", "running"] | None:
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT status FROM evaluation_jobs WHERE id = ?", (job_id,)
            ).fetchone()
            if row is None:
                return None
            if row["status"] == "running":
                return "running"
            connection.execute(
                "DELETE FROM evaluation_records WHERE source_job_id = ?", (job_id,)
            )
            connection.execute(
                "DELETE FROM evaluation_bias_results WHERE job_id = ?", (job_id,)
            )
            cursor = connection.execute(
                "DELETE FROM evaluation_jobs WHERE id = ? AND status != 'running'",
                (job_id,),
            )
            if not cursor.rowcount:
                raise RuntimeError("The evaluation job changed while it was being deleted.")
        return "deleted"

    def clear_history(self) -> dict[str, int] | None:
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            running = connection.execute(
                "SELECT COUNT(*) FROM evaluation_jobs WHERE status = 'running'"
            ).fetchone()[0]
            if running:
                return None

            deleted_jobs = connection.execute(
                "SELECT COUNT(*) FROM evaluation_jobs"
            ).fetchone()[0]
            deleted_records = connection.execute(
                "SELECT COUNT(*) FROM evaluation_records"
            ).fetchone()[0]
            deleted_experiments = connection.execute(
                "SELECT COUNT(*) FROM evaluation_bias_results"
            ).fetchone()[0]
            connection.execute("DELETE FROM evaluation_bias_results")
            connection.execute("DELETE FROM evaluation_records")
            connection.execute("DELETE FROM evaluation_jobs")
        return {
            "deleted_jobs": deleted_jobs,
            "deleted_records": deleted_records,
            "deleted_experiments": deleted_experiments,
        }


def _period_start(period: str, now: float) -> float | None:
    seconds = {"24h": 24 * 3600, "7d": 7 * 86400, "30d": 30 * 86400}
    if period == "all":
        return None
    if period not in seconds:
        raise ValueError("Period must be one of 24h, 7d, 30d, or all.")
    return now - seconds[period]
