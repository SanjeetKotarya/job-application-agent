from __future__ import annotations

import asyncio
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from google.adk.events import Event
from google.adk.sessions import InMemorySessionService
from google.genai import types

import web
from job_agent.cache import SemanticCache
from job_agent.chat_history import ChatHistory
from job_agent.pdf_parser import (
    EncryptedPdfError,
    PdfPageLimitError,
    PdfParserError,
    PdfTextLimitError,
)


class MemoryUpload:
    def __init__(self, filename: str, content: bytes) -> None:
        self.filename = filename
        self.content = content
        self.read_limit: int | None = None

    async def read(self, size: int) -> bytes:
        self.read_limit = size
        return self.content[:size]


def fake_pdf_parser(page_text: list[str]):
    def parse(content: bytes, *, max_pages: int, max_text_chars: int) -> list[str]:
        assert content
        assert max_pages == web.MAX_RESUME_PAGES
        assert max_text_chars == web.MAX_RESUME_TEXT_CHARS
        return page_text

    return parse


def test_health_check_reports_application_liveness() -> None:
    with TestClient(web.app) as client:
        response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_rejects_multipart_request_over_total_body_limit() -> None:
    with TestClient(web.app) as client:
        response = client.post(
            "/api/chat",
            content=b"x" * (web.MAX_MULTIPART_REQUEST_SIZE + 1),
            headers={"content-type": "multipart/form-data; boundary=example"},
        )

    assert response.status_code == 413
    assert "complete multipart request" in response.json()["detail"]


def test_extract_uploaded_resume_accepts_bounded_pdf_text(monkeypatch) -> None:
    monkeypatch.setattr(
        web,
        "parse_pdf_in_isolated_process",
        fake_pdf_parser(["First page.", "Second page."]),
    )
    upload = MemoryUpload("resume.PDF", b"pdf fixture")

    filename, page_text = asyncio.run(web.extract_uploaded_resume_pages(upload))

    assert filename == "resume.PDF"
    assert page_text == ["First page.", "Second page."]
    assert upload.read_limit == web.MAX_RESUME_SIZE + 1


def test_extract_uploaded_resume_rejects_oversized_file_before_pdf_parsing(
    monkeypatch,
) -> None:
    def reject_pdf(content: bytes, *, max_pages: int, max_text_chars: int) -> list[str]:
        assert content
        assert max_pages > 0
        assert max_text_chars > 0
        pytest.fail("Oversized upload reached the PDF parser.")

    monkeypatch.setattr(
        web,
        "parse_pdf_in_isolated_process",
        reject_pdf,
    )
    upload = MemoryUpload("resume.pdf", b"x" * (web.MAX_RESUME_SIZE + 1))

    with pytest.raises(HTTPException) as error:
        asyncio.run(web.extract_uploaded_resume_pages(upload))

    assert error.value.status_code == 413


def test_extract_uploaded_resume_rejects_encrypted_pdf(monkeypatch) -> None:
    def reject_encrypted(
        content: bytes,
        *,
        max_pages: int,
        max_text_chars: int,
    ) -> list[str]:
        assert content
        assert max_pages > 0
        assert max_text_chars > 0
        raise EncryptedPdfError

    monkeypatch.setattr(web, "parse_pdf_in_isolated_process", reject_encrypted)
    with pytest.raises(HTTPException) as error:
        asyncio.run(
            web.extract_uploaded_resume_pages(
                MemoryUpload("synthetic.pdf", b"pdf")
            )
        )

    assert error.value.status_code == 400
    assert "encrypted" in error.value.detail.lower()


def test_extract_uploaded_resume_rejects_page_and_extracted_text_limits(
    monkeypatch,
) -> None:
    def reject_page_limit(
        content: bytes,
        *,
        max_pages: int,
        max_text_chars: int,
    ) -> list[str]:
        assert content
        assert max_pages > 0
        assert max_text_chars > 0
        raise PdfPageLimitError

    monkeypatch.setattr(web, "parse_pdf_in_isolated_process", reject_page_limit)
    with pytest.raises(HTTPException) as page_error:
        asyncio.run(web.extract_uploaded_resume_pages(MemoryUpload("resume.pdf", b"pdf")))
    assert page_error.value.status_code == 413

    def reject_text_limit(
        content: bytes,
        *,
        max_pages: int,
        max_text_chars: int,
    ) -> list[str]:
        assert content
        assert max_pages > 0
        assert max_text_chars > 0
        raise PdfTextLimitError

    monkeypatch.setattr(web, "parse_pdf_in_isolated_process", reject_text_limit)
    with pytest.raises(HTTPException) as text_error:
        asyncio.run(web.extract_uploaded_resume_pages(MemoryUpload("resume.pdf", b"pdf")))
    assert text_error.value.status_code == 413


def test_extract_uploaded_resume_rejects_non_pdf_extension_before_read() -> None:
    upload = MemoryUpload("resume.txt", b"not a PDF")

    with pytest.raises(HTTPException) as error:
        asyncio.run(web.extract_uploaded_resume_pages(upload))

    assert error.value.status_code == 415
    assert upload.read_limit is None


def test_extract_uploaded_resume_hides_parser_exception_details(monkeypatch) -> None:
    def reject_pdf(
        content: bytes,
        *,
        max_pages: int,
        max_text_chars: int,
    ) -> list[str]:
        assert content
        assert max_pages > 0
        assert max_text_chars > 0
        raise PdfParserError("private parser exception details")

    monkeypatch.setattr(web, "parse_pdf_in_isolated_process", reject_pdf)

    with pytest.raises(HTTPException) as error:
        asyncio.run(web.extract_uploaded_resume_pages(MemoryUpload("resume.pdf", b"pdf")))

    assert error.value.status_code == 400
    assert "private parser exception details" not in error.value.detail


class FixedEmbedder:
    def encode(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]


class BrokenEmbedder:
    def encode(self, text: str) -> list[float]:
        raise RuntimeError("model unavailable")


class FakeRunner:
    def __init__(self) -> None:
        self.calls = 0
        self.messages: list[str] = []
        self.session_histories: list[list[str]] = []
        self.state_deltas: list[dict[str, object] | None] = []
        self.run_configs: list[object | None] = []

    def run_async(
        self,
        *,
        user_id: str,
        session_id: str,
        new_message: types.Content,
        state_delta: dict[str, object] | None = None,
        run_config=None,
    ):
        async def generate():
            self.calls += 1
            self.state_deltas.append(state_delta)
            self.run_configs.append(run_config)
            session = await web.session_service.get_session(
                app_name=web.APP_NAME,
                user_id=web.USER_ID,
                session_id=session_id,
            )
            self.session_histories.append(
                [
                    part.text or ""
                    for event in (session.events if session is not None else [])
                    for part in (event.content.parts if event.content else [])
                ]
            )
            self.messages.append(
                "\n".join(
                    part.text or ""
                    for part in new_message.parts or []
                    if part.text is not None
                )
            )
            yield Event(
                invocation_id=f"fake-{self.calls}",
                author=web.root_agent.name,
                content=types.Content(
                    role="model",
                    parts=[types.Part(text="Python is a programming language.")],
                ),
                turn_complete=True,
            )

        return generate()


def build_cache(tmp_path: Path) -> SemanticCache:
    return SemanticCache(
        tmp_path / "cache.sqlite3",
        tmp_path / "cache.faiss",
        embedder=FixedEmbedder(),
    )


def test_chat_cache_hit_skips_runner_and_chat_resets_after_response(
    tmp_path: Path, monkeypatch
) -> None:
    cache = build_cache(tmp_path)
    runner = FakeRunner()
    session_service = InMemorySessionService()
    monkeypatch.setattr(
        web, "chat_history", ChatHistory(tmp_path / "chat_history.sqlite3")
    )
    monkeypatch.setattr(web, "semantic_cache", cache)
    monkeypatch.setattr(web, "runner", runner)
    monkeypatch.setattr(web, "session_service", session_service)

    with TestClient(
        web.app,
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 50000),
    ) as client:
        first = client.post(
            "/api/chat",
            data={"message": "What is Python?", "session_id": str(uuid4())},
        )
        hit_session_id = str(uuid4())
        second = client.post(
            "/api/chat",
            data={"message": "What is Python?", "session_id": hit_session_id},
        )
        follow_up = client.post(
            "/api/chat",
            data={"message": "Can you show an example?", "session_id": hit_session_id},
        )

    assert first.status_code == second.status_code == follow_up.status_code == 200
    assert first.json()["reply"] == second.json()["reply"]
    assert runner.calls == 2
    session = asyncio.run(
        session_service.get_session(
            app_name=web.APP_NAME,
            user_id=web.USER_ID,
            session_id=hit_session_id,
        )
    )
    assert session is None
    overview = cache.overview("all")["current"]
    assert overview["hits"] == 1
    assert overview["misses"] == 1
    assert overview["bypasses"] == 1


def test_chat_discards_uploaded_resume_session_after_agent_failure(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    class FailingRunner:
        def run_async(self, **_kwargs):
            async def generate():
                if _kwargs:
                    raise RuntimeError("synthetic model failure")
                yield Event(
                    invocation_id="synthetic",
                    author=web.root_agent.name,
                    content=types.Content(role="model", parts=[]),
                )

            return generate()

    history = ChatHistory(tmp_path / "chat_history.sqlite3")
    session_service = InMemorySessionService()
    monkeypatch.setattr(web, "chat_history", history)
    monkeypatch.setattr(web, "semantic_cache", build_cache(tmp_path))
    monkeypatch.setattr(web, "runner", FailingRunner())
    monkeypatch.setattr(web, "session_service", session_service)

    async def fake_extract_resume_pages(_file):
        return "synthetic.pdf", ["SECRET SYNTHETIC RESUME TEXT"]

    monkeypatch.setattr(
        web, "extract_uploaded_resume_pages", fake_extract_resume_pages
    )
    chat_id = str(uuid4())

    with TestClient(
        web.app,
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 50000),
    ) as client:
        response = client.post(
            "/api/chat",
            data={
                "message": "Review this resume.",
                "session_id": chat_id,
                "consent": "true",
            },
            files={"resume": ("synthetic.pdf", b"pdf fixture", "application/pdf")},
        )

    session = asyncio.run(
        session_service.get_session(
            app_name=web.APP_NAME,
            user_id=web.USER_ID,
            session_id=chat_id,
        )
    )
    assert response.status_code == 502
    assert session is None
    assert "SECRET SYNTHETIC RESUME TEXT" not in repr(
        history.get_conversation(chat_id)
    )
    assert "The ADK agent request failed" in caplog.text
    assert "RuntimeError" in caplog.text
    assert "synthetic model failure" not in caplog.text
    assert "SECRET SYNTHETIC RESUME TEXT" not in caplog.text


def test_cache_admin_rejects_foreign_origin(tmp_path: Path, monkeypatch) -> None:
    cache = build_cache(tmp_path)
    monkeypatch.setattr(web, "semantic_cache", cache)

    with TestClient(
        web.app,
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 50000),
    ) as client:
        allowed = client.get(
            "/api/cache/config",
            headers={"Origin": "http://127.0.0.1"},
        )
        denied = client.get(
            "/api/cache/config",
            headers={"Origin": "http://evil.example"},
        )
        updated = client.put(
            "/api/cache/config",
            json={
                "enabled": False,
                "similarity_threshold": 0.85,
                "ttl_hours": 12,
                "max_entries": 500,
                "min_query_chars": 10,
                "input_price_usd_per_million": 1.0,
                "output_price_usd_per_million": 2.0,
            },
        )

    assert allowed.status_code == 200
    assert denied.status_code == 403
    assert updated.status_code == 200
    assert updated.json()["enabled"] is False
    assert updated.json()["similarity_threshold"] == 0.85


def test_embedding_failure_falls_back_to_agent(
    tmp_path: Path, monkeypatch
) -> None:
    cache = SemanticCache(
        tmp_path / "cache.sqlite3",
        tmp_path / "cache.faiss",
        embedder=BrokenEmbedder(),
    )
    runner = FakeRunner()
    monkeypatch.setattr(
        web, "chat_history", ChatHistory(tmp_path / "chat_history.sqlite3")
    )
    monkeypatch.setattr(web, "semantic_cache", cache)
    monkeypatch.setattr(web, "runner", runner)
    monkeypatch.setattr(web, "session_service", InMemorySessionService())

    with TestClient(web.app) as client:
        response = client.post(
            "/api/chat",
            data={"message": "What is Python?", "session_id": str(uuid4())},
        )

    assert response.status_code == 200
    assert response.json()["reply"] == "Python is a programming language."
    assert runner.calls == 1
    assert cache.list_entries(status="active")[1] == 0
    assert cache.overview("all")["current"]["bypasses"] == 1


def test_chat_history_persists_and_restores_without_resume_text(
    tmp_path: Path, monkeypatch
) -> None:
    history_path = tmp_path / "chat_history.sqlite3"
    history = ChatHistory(history_path)
    runner = FakeRunner()
    session_service = InMemorySessionService()
    monkeypatch.setattr(web, "chat_history", history)
    monkeypatch.setattr(web, "semantic_cache", build_cache(tmp_path))
    monkeypatch.setattr(web, "runner", runner)
    monkeypatch.setattr(web, "session_service", session_service)

    async def fake_extract_resume_pages(file):
        return "private-resume.pdf", ["SECRET EXTRACTED RESUME TEXT"]

    monkeypatch.setattr(
        web, "extract_uploaded_resume_pages", fake_extract_resume_pages
    )
    chat_id = str(uuid4())

    with TestClient(
        web.app,
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 50000),
    ) as client:
        first = client.post(
            "/api/chat",
            data={
                "message": "What roles suit this resume?",
                "session_id": chat_id,
                "consent": "true",
            },
            files={"resume": ("private-resume.pdf", b"pdf fixture", "application/pdf")},
        )
        upload_session = asyncio.run(
            session_service.get_session(
                app_name=web.APP_NAME,
                user_id=web.USER_ID,
                session_id=chat_id,
            )
        )
        chats = client.get("/api/chats")
        transcript = client.get(f"/api/chats/{chat_id}")

        restarted_session_service = InMemorySessionService()
        restarted_history = ChatHistory(history_path)
        monkeypatch.setattr(web, "session_service", restarted_session_service)
        monkeypatch.setattr(web, "chat_history", restarted_history)
        follow_up = client.post(
            "/api/chat",
            data={"message": "Can you explain your suggestions?", "session_id": chat_id},
        )

    assert first.status_code == follow_up.status_code == 200
    assert upload_session is None
    assert chats.status_code == transcript.status_code == 200
    assert chats.json()["chats"][0]["id"] == chat_id
    saved_messages = transcript.json()["messages"]
    assert saved_messages[0]["resume_attached"] is True
    assert saved_messages[0]["content"] == (
        "What roles suit this resume?\n📎 private-resume.pdf"
    )
    assert "SECRET EXTRACTED RESUME TEXT" not in repr(saved_messages)
    assert runner.messages[0].endswith("SECRET EXTRACTED RESUME TEXT\n</resume>")
    assert runner.state_deltas[0] == {
        "temp:resume_pages": ["SECRET EXTRACTED RESUME TEXT"],
        "temp:resume_provider_consent": True,
    }
    assert runner.run_configs[0].max_llm_calls == 4

    restored_session = asyncio.run(
        restarted_session_service.get_session(
            app_name=web.APP_NAME,
            user_id=web.USER_ID,
            session_id=chat_id,
        )
    )
    assert restored_session is None
    restored_text = "\n".join(runner.session_histories[-1])
    assert "What roles suit this resume?" in restored_text
    assert "Python is a programming language." in restored_text
    assert "SECRET EXTRACTED RESUME TEXT" not in restored_text
    assert "Can you explain your suggestions?" in runner.messages[-1]


def test_chat_resume_requires_consent_before_extraction(
    tmp_path: Path, monkeypatch
) -> None:
    runner = FakeRunner()
    extracted: list[str] = []

    async def fake_extract_resume_pages(file):
        extracted.append(file.filename)
        return file.filename, ["Resume text."]

    monkeypatch.setattr(web, "extract_uploaded_resume_pages", fake_extract_resume_pages)
    monkeypatch.setattr(web, "runner", runner)
    monkeypatch.setattr(web, "chat_history", ChatHistory(tmp_path / "history.sqlite3"))

    with TestClient(
        web.app,
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 50000),
    ) as client:
        response = client.post(
            "/api/chat",
            data={"message": "Review this resume.", "session_id": str(uuid4())},
            files={"resume": ("resume.pdf", b"pdf fixture", "application/pdf")},
        )

    assert response.status_code == 400
    assert "consent" in response.json()["detail"].lower()
    assert extracted == []
    assert runner.calls == 0


def test_saved_chat_can_be_deleted(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(web, "chat_history", ChatHistory(tmp_path / "chats.sqlite3"))
    chat_id = str(uuid4())
    web.chat_history.add_message(chat_id, "user", "A locally saved message")

    with TestClient(
        web.app,
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 50000),
    ) as client:
        deleted = client.delete(f"/api/chats/{chat_id}")
        missing = client.get(f"/api/chats/{chat_id}")

    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert missing.status_code == 404
