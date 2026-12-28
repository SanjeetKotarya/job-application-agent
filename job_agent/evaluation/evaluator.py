from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field

from .evaluation_profiles import profile_guidance, select_profile
from .evaluation_schema import EvaluationConfig, EvaluationInput, JudgeAssessment
from .judge_prompts import JUDGE_SYSTEM_INSTRUCTION, PAIRWISE_SYSTEM_INSTRUCTION
from .scoring import calculate_score


@dataclass(frozen=True)
class EvaluatorOutput:
    assessment: JudgeAssessment
    profile: str
    overall_score: float
    verdict: str
    judge_latency_ms: float
    input_tokens: int | None
    output_tokens: int | None


class PairwiseAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preference: str = Field(pattern="^(A|B|tie)$")
    rationale: str = Field(min_length=1, max_length=1500)


class GoogleJudge:
    def __init__(self, client: Any | None = None) -> None:
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = genai.Client()
        return self._client

    async def evaluate(
        self,
        evaluation: EvaluationInput,
        config: EvaluationConfig,
    ) -> EvaluatorOutput:
        if len(evaluation.user_query) > config.max_query_chars:
            raise ValueError("The evaluation query exceeds the configured length limit.")
        if len(evaluation.response) > config.max_response_chars:
            raise ValueError("The evaluated response exceeds the configured length limit.")
        if len(evaluation.source_context) > config.max_context_chars:
            raise ValueError("The evaluation context exceeds the configured length limit.")

        profile = select_profile(evaluation.user_query, evaluation.profile)
        payload = {
            "user_query": evaluation.user_query,
            "source_context": evaluation.source_context,
            "profile": profile,
            "profile_guidance": profile_guidance(profile),
            "response_to_evaluate": evaluation.response,
            "expected_characteristics": evaluation.expected_characteristics,
            "expected_failure_conditions": evaluation.expected_failure_conditions,
        }
        started = time.perf_counter()
        response = await self._get_client().aio.models.generate_content(
            model=config.evaluation_model,
            contents=json.dumps(payload, ensure_ascii=False),
            config=types.GenerateContentConfig(
                temperature=config.temperature,
                response_mime_type="application/json",
                response_schema=JudgeAssessment,
                system_instruction=JUDGE_SYSTEM_INSTRUCTION,
            ),
        )
        text = response.text
        if not text:
            raise ValueError("The evaluator returned no structured response.")
        assessment = JudgeAssessment.model_validate_json(text)
        if not assessment.groundedness_assessable:
            assessment.scores.groundedness = None
        overall_score, verdict = calculate_score(assessment, config)
        usage = getattr(response, "usage_metadata", None)
        input_tokens = getattr(usage, "prompt_token_count", None) if usage else None
        output_tokens = getattr(usage, "candidates_token_count", None) if usage else None
        return EvaluatorOutput(
            assessment=assessment,
            profile=profile,
            overall_score=overall_score,
            verdict=verdict,
            judge_latency_ms=(time.perf_counter() - started) * 1000,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    async def compare(
        self,
        *,
        query: str,
        context: str,
        response_a: str,
        response_b: str,
        model_a: str,
        model_b: str,
        config: EvaluationConfig,
        order: str = "AB",
    ) -> tuple[PairwiseAssessment, float]:
        if order not in {"AB", "BA"}:
            raise ValueError("Pairwise order must be AB or BA.")
        displayed_a, displayed_b = (
            (response_a, response_b) if order == "AB" else (response_b, response_a)
        )
        displayed_model_a, displayed_model_b = (
            (model_a, model_b) if order == "AB" else (model_b, model_a)
        )
        candidates = [
            {"label": "A", "response": displayed_a, "source_model": displayed_model_a},
            {"label": "B", "response": displayed_b, "source_model": displayed_model_b},
        ]
        payload = {
            "query": query[: config.max_query_chars],
            "source_context": context[: config.max_context_chars],
            "candidates_in_display_order": candidates,
        }
        started = time.perf_counter()
        response = await self._get_client().aio.models.generate_content(
            model=config.evaluation_model,
            contents=json.dumps(payload, ensure_ascii=False),
            config=types.GenerateContentConfig(
                temperature=config.temperature,
                response_mime_type="application/json",
                response_schema=PairwiseAssessment,
                system_instruction=PAIRWISE_SYSTEM_INSTRUCTION,
            ),
        )
        if not response.text:
            raise ValueError("The evaluator returned no pairwise result.")
        assessment = PairwiseAssessment.model_validate_json(response.text)
        preference = assessment.preference
        if order == "BA" and preference in {"A", "B"}:
            preference = "B" if preference == "A" else "A"
            assessment.preference = preference
        return assessment, (time.perf_counter() - started) * 1000
