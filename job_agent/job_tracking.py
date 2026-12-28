from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Literal, TypedDict

JobStatus = Literal[
    "saved",
    "preparing",
    "applied",
    "interviewing",
    "offer",
    "rejected",
    "withdrawn",
]

JOB_STATUSES: tuple[JobStatus, ...] = (
    "saved",
    "preparing",
    "applied",
    "interviewing",
    "offer",
    "rejected",
    "withdrawn",
)

_REQUIRED_TEXT_LIMITS = {"company": 200, "role_title": 200}
_OPTIONAL_TEXT_LIMITS = {
    "location": 200,
    "source_url": 2048,
    "job_description": 20000,
    "notes": 10000,
}


class JobRecord(TypedDict):
    id: str
    company: str
    role_title: str
    location: str | None
    source_url: str | None
    job_description: str | None
    notes: str | None
    status: JobStatus
    archived: bool
    created_at: float
    updated_at: float


def _required_text(field: str, value: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field.replace('_', ' ').capitalize()} must be text.")
    value = value.strip()
    if not value:
        raise ValueError(f"{field.replace('_', ' ').capitalize()} is required.")
    if len(value) > _REQUIRED_TEXT_LIMITS[field]:
        raise ValueError(
            f"{field.replace('_', ' ').capitalize()} must be "
            f"{_REQUIRED_TEXT_LIMITS[field]} characters or shorter."
        )
    return value


def _optional_text(field: str, value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field.replace('_', ' ').capitalize()} must be text.")
    value = value.strip()
    if not value:
        return None
    if len(value) > _OPTIONAL_TEXT_LIMITS[field]:
        raise ValueError(
            f"{field.replace('_', ' ').capitalize()} must be "
            f"{_OPTIONAL_TEXT_LIMITS[field]} characters or shorter."
        )
    return value


def _validate_status(status: str) -> JobStatus:
    if status not in JOB_STATUSES:
        raise ValueError("The application status is invalid.")
    return status


def _record_from_row(row: sqlite3.Row) -> JobRecord:
    return {
        "id": str(row["id"]),
        "company": str(row["company"]),
        "role_title": str(row["role_title"]),
        "location": row["location"],
        "source_url": row["source_url"],
        "job_description": row["job_description"],
        "notes": row["notes"],
        "status": row["status"],
        "archived": bool(row["archived"]),
        "created_at": float(row["created_at"]),
        "updated_at": float(row["updated_at"]),
    }


class JobTrackingStorage:
    """Local SQLite storage for user-managed job application records."""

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
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS job_records (
                    id TEXT PRIMARY KEY,
                    company TEXT NOT NULL CHECK(length(trim(company)) > 0),
                    role_title TEXT NOT NULL CHECK(length(trim(role_title)) > 0),
                    location TEXT,
                    source_url TEXT,
                    job_description TEXT,
                    notes TEXT,
                    status TEXT NOT NULL CHECK(status IN (
                        'saved', 'preparing', 'applied', 'interviewing',
                        'offer', 'rejected', 'withdrawn'
                    )),
                    archived INTEGER NOT NULL DEFAULT 0
                        CHECK(archived IN (0, 1)),
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_job_records_updated
                    ON job_records(archived, updated_at DESC)
                """
            )

    @staticmethod
    def _normalize_record_fields(
        *,
        company: str,
        role_title: str,
        location: str | None,
        source_url: str | None,
        job_description: str | None,
        notes: str | None,
        status: str,
        archived: bool,
    ) -> dict[str, Any]:
        if not isinstance(archived, bool):
            raise ValueError("Archived must be a boolean.")
        return {
            "company": _required_text("company", company),
            "role_title": _required_text("role_title", role_title),
            "location": _optional_text("location", location),
            "source_url": _optional_text("source_url", source_url),
            "job_description": _optional_text("job_description", job_description),
            "notes": _optional_text("notes", notes),
            "status": _validate_status(status),
            "archived": int(archived),
        }

    def create_job(
        self,
        *,
        company: str,
        role_title: str,
        location: str | None = None,
        source_url: str | None = None,
        job_description: str | None = None,
        notes: str | None = None,
        status: JobStatus = "saved",
    ) -> JobRecord:
        fields = self._normalize_record_fields(
            company=company,
            role_title=role_title,
            location=location,
            source_url=source_url,
            job_description=job_description,
            notes=notes,
            status=status,
            archived=False,
        )
        job_id = str(uuid.uuid4())
        now = time.time()
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO job_records(
                    id, company, role_title, location, source_url,
                    job_description, notes, status, archived, created_at, updated_at
                ) VALUES (
                    :id, :company, :role_title, :location, :source_url,
                    :job_description, :notes, :status, :archived, :created_at, :updated_at
                )
                """,
                {**fields, "id": job_id, "created_at": now, "updated_at": now},
            )
            row = connection.execute(
                "SELECT * FROM job_records WHERE id = ?", (job_id,)
            ).fetchone()
        if row is None:
            raise RuntimeError("The saved job record could not be retrieved.")
        return _record_from_row(row)

    def list_jobs(
        self,
        *,
        include_archived: bool = False,
        status: JobStatus | None = None,
    ) -> list[JobRecord]:
        if status is not None:
            _validate_status(status)
        conditions: list[str] = []
        parameters: list[object] = []
        if not include_archived:
            conditions.append("archived = 0")
        if status is not None:
            conditions.append("status = ?")
            parameters.append(status)
        where_clause = f" WHERE {' AND '.join(conditions)}" if conditions else ""
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM job_records"
                + where_clause
                + " ORDER BY updated_at DESC, created_at DESC, id",
                parameters,
            ).fetchall()
        return [_record_from_row(row) for row in rows]

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM job_records WHERE id = ?", (job_id,)
            ).fetchone()
        return _record_from_row(row) if row is not None else None

    def update_job(
        self,
        job_id: str,
        changes: dict[str, Any],
    ) -> JobRecord | None:
        allowed_fields = {
            "company",
            "role_title",
            "location",
            "source_url",
            "job_description",
            "notes",
            "status",
            "archived",
        }
        if not changes or not set(changes).issubset(allowed_fields):
            raise ValueError("At least one valid job field must be provided.")

        normalized: dict[str, Any] = {}
        for field, value in changes.items():
            if field in _REQUIRED_TEXT_LIMITS:
                normalized[field] = _required_text(field, value)
            elif field in _OPTIONAL_TEXT_LIMITS:
                normalized[field] = _optional_text(field, value)
            elif field == "status":
                normalized[field] = _validate_status(value)
            elif field == "archived":
                if not isinstance(value, bool):
                    raise ValueError("Archived must be a boolean.")
                normalized[field] = int(value)

        assignments = ", ".join(f"{field} = ?" for field in normalized)
        values = list(normalized.values())
        values.extend((time.time(), job_id))
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                f"UPDATE job_records SET {assignments}, updated_at = ? WHERE id = ?",
                values,
            )
            if not cursor.rowcount:
                return None
            row = connection.execute(
                "SELECT * FROM job_records WHERE id = ?", (job_id,)
            ).fetchone()
        if row is None:
            raise RuntimeError("The updated job record could not be retrieved.")
        return _record_from_row(row)

    def delete_job(self, job_id: str) -> bool:
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM job_records WHERE id = ?", (job_id,)
            )
        return cursor.rowcount > 0

    def clear_jobs(self) -> int:
        with self._lock, self._connect() as connection:
            cursor = connection.execute("DELETE FROM job_records")
        return cursor.rowcount
