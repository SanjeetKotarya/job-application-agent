from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import AsyncGenerator

import pytest
from fastapi.testclient import TestClient
from google.adk.events import Event
from google.adk.models import BaseLlm, LlmCapabilities, LlmRequest, LlmResponse
from google.adk.runners import RunConfig, Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import FunctionTool
from google.genai import types
from google.genai.errors import ServerError

import web
import job_agent.tools as agent_tools
from job_agent.agent import root_agent
from job_agent.resume_matching import (
    MATCH_REQUEST_ATTEMPTS,
    MATCH_RETRYABLE_STATUS_CODES,
    MatchJudgment,
    ResumeMatcher,
)


class KeywordEmbedder:
    def encode(self, text: str) -> list[float]:
        lowered = text.lower()
        return [float("python" in lowered), float("java" in lowered)]


class FakeModels:
    def __init__(self, *, invalid_citation: bool = False) -> None:
        self.payload: dict[str, object] | None = None
        self.invalid_citation = invalid_citation

    async def generate_content(self, *, model, contents, config):
        self.payload = json.loads(contents)
        requirements = []
        for excerpt in self.payload["job_excerpts"]:
            evidence = excerpt["retrieved_resume_evidence"]
            evidence_ids = (
                ["R999"]
                if self.invalid_citation
                else [evidence[0]["evidence_id"]]
                if evidence
                else []
            )
            requirements.append(
                {
                    "source_id": excerpt["source_id"],
                    "is_requirement": True,
                    "priority": "required",
                    "status": "supported" if evidence_ids else "not_found",
                    "evidence_ids": evidence_ids,
                    "rationale": "The excerpt is compared with the supplied resume evidence.",
                }
            )
        return SimpleNamespace(
            text=json.dumps(
                {
                    "summary": "The resume contains evidence relevant to some job requirements.",
                    "requirements": requirements,
                }
            )
        )


class FakeClient:
    def __init__(self, models: FakeModels) -> None:
        self.aio = SimpleNamespace(models=models)


class SequencedModels(FakeModels):
    def __init__(self, responses: list[str]) -> None:
        super().__init__()
        self.responses = responses
        self.calls = 0

    async def generate_content(self, *, model, contents, config):
        self.calls += 1
        if not self.responses:
            raise AssertionError("Unexpected additional model invocation.")
        return SimpleNamespace(text=self.responses.pop(0))


def test_matcher_client_retries_transient_provider_failures(monkeypatch) -> None:
    captured = {}

    class FakeGenaiClient:
        def __init__(self, *, http_options) -> None:
            captured["http_options"] = http_options

    monkeypatch.setattr("job_agent.resume_matching.genai.Client", FakeGenaiClient)
    matcher = ResumeMatcher(embedder=KeywordEmbedder())

    matcher._get_client()

    retry_options = captured["http_options"].retry_options
    assert retry_options.attempts == MATCH_REQUEST_ATTEMPTS == 3
    assert retry_options.initial_delay == 0.5
    assert retry_options.max_delay == 2.0
    assert retry_options.http_status_codes == MATCH_RETRYABLE_STATUS_CODES


def test_gemini_response_schema_uses_unconstrained_fields_and_arrays() -> None:
    unsupported_constraints = {
        "additionalProperties",
        "enum",
        "format",
        "maxItems",
        "maxLength",
        "maximum",
        "minItems",
        "minLength",
        "minimum",
        "pattern",
    }

    def find_constraints(value) -> set[str]:
        if isinstance(value, dict):
            found = unsupported_constraints.intersection(value)
            for item in value.values():
                found.update(find_constraints(item))
            return found
        if isinstance(value, list):
            found: set[str] = set()
            for item in value:
                found.update(find_constraints(item))
            return found
        return set()

    assert find_constraints(MatchJudgment.model_json_schema()) == set()


def test_match_retrieves_page_cited_evidence_and_calculates_coverage() -> None:
    models = FakeModels()
    matcher = ResumeMatcher(embedder=KeywordEmbedder(), client=FakeClient(models))

    result = asyncio.run(
        matcher.match(
            [
                "Python developer with REST API experience.",
                "Java developer with backend experience.",
            ],
            "Python programming experience is required.",
        )
    )

    assert result["coverage_score"] == 100
    assert result["counts"]["supported"] == 1
    assert result["evidence"][0]["page"] == 1
    assert "Python developer" in result["evidence"][0]["text"]
    assert models.payload["job_excerpts"][0]["retrieved_resume_evidence"][0][
        "evidence_id"
    ] == result["evidence"][0]["evidence_id"]


def test_match_retries_once_after_schema_validation_error() -> None:
    valid_response = json.dumps(
        {
            "summary": "The resume contains relevant evidence.",
            "requirements": [
                {
                    "source_id": "J001",
                    "is_requirement": True,
                    "priority": "required",
                    "status": "supported",
                    "evidence_ids": ["R001"],
                    "rationale": "The resume documents the required Python experience.",
                }
            ],
        }
    )
    models = SequencedModels(["{}", valid_response])
    matcher = ResumeMatcher(embedder=KeywordEmbedder(), client=FakeClient(models))

    result = asyncio.run(
        matcher.match(
            ["Python developer experience."],
            "Python programming experience is required.",
        )
    )

    assert models.calls == 2
    assert result["counts"]["supported"] == 1


def test_match_fails_clearly_after_schema_validation_retry() -> None:
    models = SequencedModels(["{}", "{}"])
    matcher = ResumeMatcher(embedder=KeywordEmbedder(), client=FakeClient(models))

    with pytest.raises(
        RuntimeError,
        match="invalid structured response after one schema-validation retry",
    ):
        asyncio.run(
            matcher.match(
                ["Python developer experience."],
                "Python programming experience is required.",
            )
        )

    assert models.calls == 2


def test_match_rejects_model_citation_not_in_retrieved_evidence() -> None:
    matcher = ResumeMatcher(
        embedder=KeywordEmbedder(),
        client=FakeClient(FakeModels(invalid_citation=True)),
    )

    with pytest.raises(RuntimeError, match="cited evidence"):
        asyncio.run(
            matcher.match(
                ["Python developer experience."],
                "Python programming experience is required.",
            )
        )


def test_missing_retrieved_evidence_is_not_supported() -> None:
    matcher = ResumeMatcher(
        embedder=KeywordEmbedder(),
        client=FakeClient(FakeModels()),
    )

    result = asyncio.run(
        matcher.match(
            ["Python development experience."],
            "Python experience is required.\nJava experience is required.",
        )
    )

    assert result["coverage_score"] == 50
    assert result["counts"]["supported"] == 1
    assert result["counts"]["not_found"] == 1
    java_result = next(
        item for item in result["requirements"] if "Java" in item["requirement"]
    )
    assert java_result["status"] == "not_found"
    assert java_result["evidence_ids"] == []


def test_job_matching_tool_requires_server_side_resume_consent(monkeypatch) -> None:
    class FakeMatcher:
        calls = 0

        async def match(self, _resume_pages, _job_description):
            self.calls += 1
            return {"summary": "A test match."}

    matcher = FakeMatcher()
    monkeypatch.setattr(agent_tools, "_resume_matcher", matcher)

    result = asyncio.run(
        agent_tools.match_resume_to_job(
            "Python experience is required.",
            SimpleNamespace(
                state={
                    "temp:resume_pages": ["Python service development."],
                    "temp:resume_provider_consent": False,
                }
            ),
        )
    )

    assert result["status"] == "needs_input"
    assert result["error_code"] == "RESUME_CONSENT_REQUIRED"
    assert matcher.calls == 0


def test_job_matching_tool_uses_only_request_scoped_resume_pages(monkeypatch) -> None:
    class FakeMatcher:
        def __init__(self) -> None:
            self.call: tuple[list[str], str] | None = None

        async def match(self, resume_pages, _job_description):
            self.call = (resume_pages, _job_description)
            return {"summary": "A test match."}

    matcher = FakeMatcher()
    monkeypatch.setattr(agent_tools, "_resume_matcher", matcher)
    tool_context = SimpleNamespace(
        state={
            "temp:resume_pages": ["Python service development."],
            "temp:resume_provider_consent": True,
        }
    )

    result = asyncio.run(
        agent_tools.match_resume_to_job(
            "Python experience is required.",
            tool_context,
        )
    )
    second_result = asyncio.run(
        agent_tools.match_resume_to_job(
            "Python experience is required.",
            tool_context,
        )
    )

    assert result == {
        "status": "complete",
        "match": {"summary": "A test match."},
    }
    assert matcher.call == (
        ["Python service development."],
        "Python experience is required.",
    )
    assert second_result["error_code"] == "MATCH_CALL_LIMIT_REACHED"


def test_job_matching_tool_reports_matcher_failure(monkeypatch) -> None:
    class BrokenMatcher:
        async def match(self, _resume_pages, _job_description):
            raise RuntimeError("provider unavailable")

    monkeypatch.setattr(agent_tools, "_resume_matcher", BrokenMatcher())
    tool_context = SimpleNamespace(
        state={
            "temp:resume_pages": ["Python service development."],
            "temp:resume_provider_consent": True,
        }
    )

    result = asyncio.run(
        agent_tools.match_resume_to_job(
            "Python experience is required.",
            tool_context,
        )
    )

    assert result["status"] == "failed"
    assert result["error_code"] == "MATCH_FAILED"


def test_job_matching_tool_times_out(monkeypatch) -> None:
    class SlowMatcher:
        async def match(self, _resume_pages, _job_description):
            await asyncio.sleep(0.01)
            return {"summary": "A test match."}

    monkeypatch.setattr(agent_tools, "_resume_matcher", SlowMatcher())
    monkeypatch.setattr(agent_tools, "MATCH_TOOL_TIMEOUT_SECONDS", 0.001)
    tool_context = SimpleNamespace(
        state={
            "temp:resume_pages": ["Python service development."],
            "temp:resume_provider_consent": True,
        }
    )

    result = asyncio.run(
        agent_tools.match_resume_to_job(
            "Python experience is required.",
            tool_context,
        )
    )

    assert result["status"] == "failed"
    assert result["error_code"] == "MATCH_TIMEOUT"


def test_adk_tool_schemas_exclude_injected_tool_context() -> None:
    tool = FunctionTool(func=agent_tools.match_resume_to_job)
    declaration = tool._get_declaration()

    assert set(declaration.parameters_json_schema["properties"]) == {
        "job_description"
    }


def test_root_agent_has_four_bounded_specialists() -> None:
    specialist_names = {agent.name for agent in root_agent.sub_agents}

    assert root_agent.name == "job_application_agent"
    assert specialist_names == {
        "resume_agent",
        "job_matching_agent",
        "interview_agent",
        "career_agent",
    }
    assert root_agent.timeout == 120
    assert all(agent.timeout is not None for agent in root_agent.sub_agents)
    assert root_agent.retry_config.max_attempts == 1
    assert all(
        agent.retry_config.max_attempts == 1
        for agent in root_agent.sub_agents
    )
    assert next(
        agent for agent in root_agent.sub_agents if agent.name == "resume_agent"
    ).tools == []
    for agent_name in {"interview_agent", "career_agent"}:
        agent = next(
            agent for agent in root_agent.sub_agents if agent.name == agent_name
        )
        assert agent.tools == [agent_tools.match_resume_to_job]
        assert "current request" in agent.instruction.lower()


@pytest.mark.parametrize(
    ("target_agent", "expected_reply"),
    [
        ("resume_agent", "Resume specialist response."),
        ("job_matching_agent", "Job matching specialist response."),
        ("interview_agent", "Interview specialist response."),
        ("career_agent", "Career specialist response."),
    ],
)
def test_adk_runner_transfers_to_selected_specialist(
    target_agent: str,
    expected_reply: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ScriptedModel(BaseLlm):
        responses: list[LlmResponse]
        requests: list[LlmRequest] = []

        @property
        def capabilities(self) -> LlmCapabilities:
            return LlmCapabilities(output_schema_and_tools=True)

        async def generate_content_async(
            self,
            llm_request: LlmRequest,
            stream: bool = False,
        ) -> AsyncGenerator[LlmResponse, None]:
            self.requests.append(llm_request)
            if stream:
                raise AssertionError("Streaming was not requested.")
            if not self.responses:
                raise AssertionError("Unexpected model invocation.")
            yield self.responses.pop(0)

    def text_response(text: str) -> LlmResponse:
        return LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part(text=text)],
            )
        )

    async def run_agent() -> tuple[list[Event], ScriptedModel, dict[str, ScriptedModel]]:
        coordinator_model = ScriptedModel(
            model="coordinator-scripted",
            responses=[
                LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part(
                                function_call=types.FunctionCall(
                                    name="transfer_to_agent",
                                    args={"agent_name": target_agent},
                                )
                            )
                        ],
                    )
                )
            ],
        )
        specialist_models = {
            "resume_agent": ScriptedModel(
                model="resume-scripted",
                responses=[text_response("Resume specialist response.")],
            ),
            "job_matching_agent": ScriptedModel(
                model="job-matching-scripted",
                responses=[text_response("Job matching specialist response.")],
            ),
            "interview_agent": ScriptedModel(
                model="interview-scripted",
                responses=[text_response("Interview specialist response.")],
            ),
            "career_agent": ScriptedModel(
                model="career-scripted",
                responses=[text_response("Career specialist response.")],
            ),
        }
        monkeypatch.setattr(root_agent, "model", coordinator_model)
        specialists = {agent.name: agent for agent in root_agent.sub_agents}
        for agent_name, model in specialist_models.items():
            monkeypatch.setattr(specialists[agent_name], "model", model)
        session_service = InMemorySessionService()
        await session_service.create_session(
            app_name="orchestration_test",
            user_id="test_user",
            session_id="test_session",
        )
        runner = Runner(
            app_name="orchestration_test",
            agent=root_agent,
            session_service=session_service,
        )
        events = [
            event
            async for event in runner.run_async(
                user_id="test_user",
                session_id="test_session",
                new_message=types.Content(
                    role="user",
                    parts=[types.Part(text="Please review this request.")],
                ),
                run_config=RunConfig(max_llm_calls=4),
            )
        ]
        return events, coordinator_model, specialist_models

    events, coordinator_model, specialist_models = asyncio.run(run_agent())
    final_response = next(event for event in events if event.is_final_response())
    assert final_response.content is not None
    assert final_response.content.parts

    assert any(
        event.actions.transfer_to_agent == target_agent for event in events
    )
    assert final_response.author == target_agent
    assert final_response.content.parts[0].text == expected_reply
    assert len(coordinator_model.requests) == 1
    assert all(
        len(model.requests) == (agent_name == target_agent)
        for agent_name, model in specialist_models.items()
    )


def test_resume_match_api_requires_consent_before_processing(
    monkeypatch,
) -> None:
    extracted: list[str] = []

    async def extract_pages(file):
        extracted.append(file.filename)
        return file.filename, ["Resume page text."]

    class FakeMatcher:
        async def match(self, _pages, _job_description):
            return {"coverage_score": None, "requirements": [], "evidence": []}

    monkeypatch.setattr(web, "extract_uploaded_resume_pages", extract_pages)
    monkeypatch.setattr(web, "resume_matcher", FakeMatcher())

    with TestClient(
        web.app,
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 50000),
    ) as client:
        denied = client.post(
            "/api/resume-match",
            data={
                "job_description": "Python experience is required.",
                "consent": "false",
            },
            files={"resume": ("resume.pdf", b"fixture", "application/pdf")},
        )
        allowed = client.post(
            "/api/resume-match",
            data={
                "job_description": "Python experience is required.",
                "consent": "true",
            },
            files={"resume": ("resume.pdf", b"fixture", "application/pdf")},
        )

    assert denied.status_code == 400
    assert allowed.status_code == 200
    assert extracted == ["resume.pdf"]


def test_resume_match_api_reports_provider_outage_without_leaking_details(
    monkeypatch,
    caplog,
) -> None:
    async def extract_pages(file):
        return file.filename, ["Synthetic resume page."]

    class FailingMatcher:
        async def match(self, _pages, _job_description):
            raise ServerError(
                500,
                {"error": {"status": "INTERNAL", "message": "PRIVATE_PROVIDER_RESPONSE"}},
            )

    monkeypatch.setattr(web, "extract_uploaded_resume_pages", extract_pages)
    monkeypatch.setattr(web, "resume_matcher", FailingMatcher())

    with TestClient(
        web.app,
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 50000),
    ) as client:
        response = client.post(
            "/api/resume-match",
            data={
                "job_description": "Synthetic Python role.",
                "consent": "true",
            },
            files={"resume": ("resume.pdf", b"fixture", "application/pdf")},
        )

    assert response.status_code == 503
    assert "temporarily unavailable" in response.json()["detail"]
    assert "PRIVATE_PROVIDER_RESPONSE" not in response.text
    assert "status_code=500" in caplog.text
    assert "PRIVATE_PROVIDER_RESPONSE" not in caplog.text
