from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from job_agent import mcp_server
from job_agent.request_limits import SlidingWindowRateLimiter


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_job_analysis_validates_input_and_runs_locally() -> None:
    result = mcp_server.analyze_job_description(
        "Python and SQL experience; 3 years preferred."
    )
    assert result["status"] == "complete"
    assert result["analysis"]["skills_found"] == ["python", "sql"]
    assert result["analysis"]["experience_requirements"] == ["3 years"]

    empty = mcp_server.analyze_job_description("  ")
    assert empty["error_code"] == "JOB_DESCRIPTION_REQUIRED"

    too_long = mcp_server.analyze_job_description("x" * 20_001)
    assert too_long["error_code"] == "JOB_DESCRIPTION_TOO_LONG"


def test_resume_match_requires_consent_before_creating_matcher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_matcher() -> None:
        pytest.fail("The matcher must not be initialized without consent.")

    monkeypatch.setattr(mcp_server, "_get_resume_matcher", unexpected_matcher)
    result = asyncio.run(
        mcp_server.match_resume_to_job(
            ["resume text"],
            "Python developer",
            consent_to_send_resume=False,
        )
    )
    assert result["status"] == "needs_input"
    assert result["error_code"] == "RESUME_CONSENT_REQUIRED"


def test_resume_match_validates_inputs_before_calling_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_matcher() -> None:
        pytest.fail("Invalid inputs must not initialize the matcher.")

    monkeypatch.setattr(mcp_server, "_get_resume_matcher", unexpected_matcher)
    result = asyncio.run(
        mcp_server.match_resume_to_job(
            ["resume text"],
            " ",
            consent_to_send_resume=True,
        )
    )
    assert result["error_code"] == "JOB_DESCRIPTION_REQUIRED"

    too_many_pages = asyncio.run(
        mcp_server.match_resume_to_job(
            ["resume text"] * (mcp_server.MAX_RESUME_PAGES + 1),
            "Python developer",
            consent_to_send_resume=True,
        )
    )
    assert too_many_pages["error_code"] == "TOO_MANY_RESUME_PAGES"


def test_resume_match_passes_consented_text_to_matcher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeMatcher:
        def __init__(self) -> None:
            self.received: tuple[list[str], str] | None = None

        async def match(
            self,
            resume_pages: list[str],
            job_description: str,
        ) -> dict[str, object]:
            self.received = (resume_pages, job_description)
            return {"summary": "synthetic result"}

    matcher = FakeMatcher()
    monkeypatch.setattr(mcp_server, "_get_resume_matcher", lambda: matcher)
    result = asyncio.run(
        mcp_server.match_resume_to_job(
            ["synthetic resume text"],
            "synthetic Python role",
            consent_to_send_resume=True,
        )
    )
    assert result == {"status": "complete", "match": {"summary": "synthetic result"}}
    assert matcher.received == (["synthetic resume text"], "synthetic Python role")


def test_resume_match_rate_limits_provider_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeMatcher:
        def __init__(self) -> None:
            self.calls = 0
            self.received: tuple[list[str], str] | None = None

        async def match(
            self,
            _resume_pages: list[str],
            _job_description: str,
        ) -> dict[str, object]:
            self.calls += 1
            self.received = (_resume_pages, _job_description)
            return {"summary": "synthetic result"}

    matcher = FakeMatcher()
    monkeypatch.setattr(mcp_server, "_get_resume_matcher", lambda: matcher)
    monkeypatch.setattr(
        mcp_server,
        "_provider_request_rate_limiter",
        SlidingWindowRateLimiter(max_requests=1, window_seconds=60),
    )
    arguments = (
        ["synthetic resume text"],
        "synthetic Python role",
    )

    first = asyncio.run(
        mcp_server.match_resume_to_job(
            *arguments,
            consent_to_send_resume=True,
        )
    )
    limited = asyncio.run(
        mcp_server.match_resume_to_job(
            *arguments,
            consent_to_send_resume=True,
        )
    )

    assert first["status"] == "complete"
    assert limited["status"] == "rate_limited"
    assert limited["retry_after_seconds"] == 60
    assert matcher.calls == 1
    assert matcher.received == arguments


def test_resume_match_returns_safe_error_without_exception_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingMatcher:
        async def match(
            self,
            _resume_pages: list[str],
            _job_description: str,
        ) -> dict[str, object]:
            _ = (_resume_pages, _job_description)
            raise RuntimeError("synthetic private input in exception")

    monkeypatch.setattr(mcp_server, "_get_resume_matcher", FailingMatcher)
    result = asyncio.run(
        mcp_server.match_resume_to_job(
            ["synthetic resume text"],
            "synthetic Python role",
            consent_to_send_resume=True,
        )
    )
    assert result == {
        "status": "failed",
        "error_code": "MATCH_FAILED",
        "message": "Resume matching failed. Please try again.",
    }


def test_stdio_transport_lists_and_calls_local_analysis_tool() -> None:
    async def call_server() -> tuple[list[str], object, object]:
        parameters = StdioServerParameters(
            command=sys.executable,
            args=["-m", "job_agent.mcp_server"],
            cwd=str(PROJECT_ROOT),
        )
        async with stdio_client(parameters) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools = await session.list_tools()
                match_tool = next(
                    tool for tool in tools.tools if tool.name == "match_resume_to_job"
                )
                assert "consent_to_send_resume" in match_tool.inputSchema["required"]
                analysis_result = await session.call_tool(
                    "analyze_job_description",
                    {"job_description": "Python and SQL; 3 years experience."},
                )
                consent_result = await session.call_tool(
                    "match_resume_to_job",
                    {
                        "resume_pages": ["synthetic resume text"],
                        "job_description": "synthetic Python role",
                        "consent_to_send_resume": False,
                    },
                )
                return [tool.name for tool in tools.tools], analysis_result, consent_result

    names, analysis_result, consent_result = asyncio.run(call_server())
    assert names == ["analyze_job_description", "match_resume_to_job"]
    payload = _tool_payload(analysis_result)
    assert payload["status"] == "complete"
    analysis = payload["analysis"]
    assert isinstance(analysis, dict)
    assert analysis["skills_found"] == ["python", "sql"]

    consent_payload = _tool_payload(consent_result)
    assert consent_payload["status"] == "needs_input"
    assert consent_payload["error_code"] == "RESUME_CONSENT_REQUIRED"


def _tool_payload(result: object) -> dict[str, object]:
    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict):
        return structured
    content = getattr(result, "content")
    text = next(item.text for item in content if hasattr(item, "text"))
    payload = json.loads(text)
    assert isinstance(payload, dict)
    return payload
