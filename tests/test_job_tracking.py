from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from job_agent.job_tracking import JobTrackingStorage
import web


def test_job_tracking_create_get_update_and_filters(tmp_path) -> None:
    storage = JobTrackingStorage(tmp_path / "jobs.sqlite3")
    created = storage.create_job(
        company="  Example Co ",
        role_title=" Backend Engineer ",
        location=" Remote ",
        source_url=" https://example.test/jobs/123 ",
        job_description=" Python and API experience ",
        notes=" Follow up next week ",
    )

    assert created["company"] == "Example Co"
    assert created["role_title"] == "Backend Engineer"
    assert created["location"] == "Remote"
    assert created["source_url"] == "https://example.test/jobs/123"
    assert created["job_description"] == "Python and API experience"
    assert created["notes"] == "Follow up next week"
    assert created["status"] == "saved"
    assert created["archived"] is False
    assert storage.get_job(created["id"]) == created

    updated = storage.update_job(
        created["id"],
        {"status": "applied", "notes": None, "archived": True},
    )

    assert updated is not None
    assert updated["status"] == "applied"
    assert updated["notes"] is None
    assert updated["archived"] is True
    assert storage.list_jobs() == []
    assert storage.list_jobs(include_archived=True, status="applied") == [updated]

    unarchived = storage.update_job(created["id"], {"archived": False})
    assert unarchived is not None
    assert storage.list_jobs(status="applied") == [unarchived]


def test_job_tracking_delete_one_and_clear_all(tmp_path) -> None:
    storage = JobTrackingStorage(tmp_path / "jobs.sqlite3")
    first = storage.create_job(company="One", role_title="Engineer")
    second = storage.create_job(company="Two", role_title="Analyst")

    assert storage.delete_job(first["id"]) is True
    assert storage.delete_job(first["id"]) is False
    assert storage.clear_jobs() == 1
    assert storage.list_jobs(include_archived=True) == []
    assert storage.get_job(second["id"]) is None


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"company": "  ", "role_title": "Engineer"}, "Company is required"),
        ({"company": "Example", "role_title": "  "}, "Role title is required"),
        ({"company": "Example", "role_title": "Engineer", "status": "unknown"}, "status"),
    ],
)
def test_job_tracking_rejects_invalid_record_values(
    tmp_path, fields: dict[str, str], message: str
) -> None:
    storage = JobTrackingStorage(tmp_path / "jobs.sqlite3")
    with pytest.raises(ValueError, match=message):
        storage.create_job(**fields)


def test_job_tracking_update_rejects_empty_or_unknown_fields(tmp_path) -> None:
    storage = JobTrackingStorage(tmp_path / "jobs.sqlite3")
    created = storage.create_job(company="Example", role_title="Engineer")

    with pytest.raises(ValueError, match="At least one valid job field"):
        storage.update_job(created["id"], {})
    with pytest.raises(ValueError, match="At least one valid job field"):
        storage.update_job(created["id"], {"created_at": 0})


def test_job_tracking_data_survives_storage_reopen(tmp_path) -> None:
    path = tmp_path / "jobs.sqlite3"
    storage = JobTrackingStorage(path)
    created = storage.create_job(company="Example", role_title="Engineer")

    reopened = JobTrackingStorage(path)

    assert reopened.get_job(created["id"]) == created


def test_job_tracking_api_crud_filters_and_confirmed_clear(
    tmp_path, monkeypatch
) -> None:
    storage = JobTrackingStorage(tmp_path / "jobs.sqlite3")
    monkeypatch.setattr(web, "job_tracking_storage", storage)

    with TestClient(
        web.app,
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 50000),
    ) as client:
        rejected_origin = client.get(
            "/api/jobs",
            headers={"Origin": "http://evil.example"},
        )
        created = client.post(
            "/api/jobs",
            json={
                "company": " Example Co ",
                "role_title": "Backend Engineer",
                "job_description": "Python and API experience.",
                "notes": "Follow up next week.",
            },
        )
        created_second = client.post(
            "/api/jobs",
            json={"company": "Other Co", "role_title": "Analyst"},
        )
        job_id = created.json()["job"]["id"]
        listed = client.get("/api/jobs")
        fetched = client.get(f"/api/jobs/{job_id}")
        updated = client.patch(
            f"/api/jobs/{job_id}",
            json={"status": "applied", "notes": None, "archived": True},
        )
        default_list = client.get("/api/jobs")
        archived_list = client.get(
            "/api/jobs",
            params={"include_archived": "true", "status": "applied"},
        )
        unconfirmed_clear = client.post(
            "/api/jobs/clear",
            json={"confirmed": False},
        )
        remaining_before_clear = client.get("/api/jobs")
        confirmed_clear = client.post(
            "/api/jobs/clear",
            json={"confirmed": True},
        )
        deleted_after_clear = client.delete(f"/api/jobs/{job_id}")

    assert rejected_origin.status_code == 403
    assert created.status_code == created_second.status_code == 201
    created_job = created.json()["job"]
    assert created_job["company"] == "Example Co"
    assert created_job["status"] == "saved"
    assert listed.json()["count"] == 2
    assert fetched.json()["job"]["id"] == job_id
    assert updated.json()["job"]["status"] == "applied"
    assert updated.json()["job"]["notes"] is None
    assert updated.json()["job"]["archived"] is True
    assert default_list.json()["count"] == 1
    assert archived_list.json()["jobs"][0]["id"] == job_id
    assert unconfirmed_clear.status_code == 400
    assert remaining_before_clear.json()["count"] == 1
    assert confirmed_clear.json()["deleted"] == 2
    assert deleted_after_clear.status_code == 404


def test_job_tracking_api_trusts_only_configured_docker_gateway(
    tmp_path, monkeypatch
) -> None:
    storage = JobTrackingStorage(tmp_path / "jobs.sqlite3")
    monkeypatch.setattr(web, "job_tracking_storage", storage)
    monkeypatch.delenv("TRUST_DOCKER_GATEWAY", raising=False)
    monkeypatch.setattr(web, "_is_docker_gateway", lambda remote_ip: remote_ip.is_loopback)

    with TestClient(
        web.app,
        base_url="http://127.0.0.1",
        client=("172.18.0.1", 50000),
    ) as client:
        untrusted = client.get("/api/jobs")
        monkeypatch.setenv("TRUST_DOCKER_GATEWAY", "1")
        monkeypatch.setattr(web, "_is_docker_gateway", lambda remote_ip: remote_ip.is_private)
        trusted = client.get(
            "/api/jobs",
            headers={"Origin": "http://127.0.0.1"},
        )
        foreign_origin = client.get(
            "/api/jobs",
            headers={"Origin": "http://evil.example"},
        )

    assert untrusted.status_code == 403
    assert trusted.status_code == 200
    assert foreign_origin.status_code == 403


@pytest.mark.parametrize(
    "payload",
    [
        {"company": " ", "role_title": "Engineer"},
        {"company": "Example", "role_title": "Engineer", "status": "unknown"},
        {"company": "Example", "role_title": "Engineer", "extra": "not allowed"},
    ],
)
def test_job_tracking_api_rejects_invalid_create_payloads(
    tmp_path, monkeypatch, payload: dict[str, str]
) -> None:
    monkeypatch.setattr(
        web,
        "job_tracking_storage",
        JobTrackingStorage(tmp_path / "jobs.sqlite3"),
    )

    with TestClient(
        web.app,
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 50000),
    ) as client:
        response = client.post("/api/jobs", json=payload)

    assert response.status_code == 422


def test_job_tracking_api_rejects_empty_or_null_updates(
    tmp_path, monkeypatch
) -> None:
    storage = JobTrackingStorage(tmp_path / "jobs.sqlite3")
    created = storage.create_job(company="Example", role_title="Engineer")
    monkeypatch.setattr(web, "job_tracking_storage", storage)

    with TestClient(
        web.app,
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 50000),
    ) as client:
        empty_update = client.patch(f"/api/jobs/{created['id']}", json={})
        null_status = client.patch(
            f"/api/jobs/{created['id']}",
            json={"status": None},
        )
        deleted = client.delete(f"/api/jobs/{created['id']}")
        missing = client.get(f"/api/jobs/{created['id']}")

    assert empty_update.status_code == 422
    assert null_status.status_code == 422
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert missing.status_code == 404
