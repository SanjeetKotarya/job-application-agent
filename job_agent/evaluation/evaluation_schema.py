from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

EvaluationProfile = Literal[
    "auto",
    "job_description",
    "resume_analysis",
    "resume_job_match",
    "interview",
    "general_guidance",
]
ResponseSource = Literal["gemini", "semantic_cache", "manual", "dataset"]
Verdict = Literal["EXCELLENT", "GOOD", "ACCEPTABLE", "POOR", "VERY_POOR"]


class ScoreWeights(BaseModel):
    model_config = ConfigDict(extra="forbid")

    accuracy: float = Field(default=0.25, ge=0, le=1)
    relevance: float = Field(default=0.20, ge=0, le=1)
    completeness: float = Field(default=0.15, ge=0, le=1)
    groundedness: float = Field(default=0.20, ge=0, le=1)
    clarity: float = Field(default=0.10, ge=0, le=1)
    instruction_following: float = Field(default=0.10, ge=0, le=1)

    @model_validator(mode="after")
    def require_positive_total(self) -> "ScoreWeights":
        values = self.model_dump()
        if sum(value for key, value in values.items() if key != "groundedness") <= 0:
            raise ValueError(
                "At least one non-groundedness evaluation weight must be positive."
            )
        return self


class VerdictThresholds(BaseModel):
    model_config = ConfigDict(extra="forbid")

    excellent: float = Field(default=90, ge=0, le=100)
    good: float = Field(default=75, ge=0, le=100)
    acceptable: float = Field(default=60, ge=0, le=100)
    poor: float = Field(default=40, ge=0, le=100)

    @model_validator(mode="after")
    def descending_thresholds(self) -> "VerdictThresholds":
        if not (
            self.excellent > self.good > self.acceptable > self.poor
        ):
            raise ValueError("Verdict thresholds must be strictly descending.")
        return self


class EvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    automatic_enabled: bool = False
    evaluation_model: str = Field(default="gemini-3.5-flash-lite", min_length=1, max_length=120)
    temperature: float = Field(default=0.0, ge=0, le=1)
    sampling_rate: float = Field(default=0.25, ge=0, le=1)
    default_profile: EvaluationProfile = "auto"
    evaluate_resume_context: bool = False
    input_price_usd_per_million: float | None = Field(default=None, ge=0)
    output_price_usd_per_million: float | None = Field(default=None, ge=0)
    weights: ScoreWeights = Field(default_factory=ScoreWeights)
    verdict_thresholds: VerdictThresholds = Field(default_factory=VerdictThresholds)
    max_query_chars: int = Field(default=12_000, ge=100, le=30_000)
    max_response_chars: int = Field(default=30_000, ge=100, le=60_000)
    max_context_chars: int = Field(default=20_000, ge=100, le=50_000)
    max_attempts: int = Field(default=3, ge=1, le=5)


class EvaluationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_query: str = Field(min_length=1, max_length=30_000)
    response: str = Field(min_length=1, max_length=60_000)
    source_context: str = Field(default="", max_length=50_000)
    profile: EvaluationProfile = "auto"
    response_source: ResponseSource = "manual"
    cache_entry_id: str | None = Field(default=None, max_length=100)
    generation_model: str = Field(default="", max_length=120)
    expected_characteristics: list[str] = Field(default_factory=list, max_length=20)
    expected_failure_conditions: list[str] = Field(default_factory=list, max_length=20)
    sensitive_data_confirmed: bool = False
    idempotency_key: str | None = Field(default=None, max_length=200)


class CriterionScores(BaseModel):
    model_config = ConfigDict(extra="forbid")

    accuracy: int = Field(ge=1, le=5)
    relevance: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    groundedness: int | None = Field(default=None, ge=1, le=5)
    clarity: int = Field(ge=1, le=5)
    instruction_following: int = Field(ge=1, le=5)


class JudgeAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scores: CriterionScores
    groundedness_assessable: bool
    criterion_explanations: dict[str, str] = Field(default_factory=dict)
    strengths: list[str] = Field(default_factory=list, max_length=12)
    weaknesses: list[str] = Field(default_factory=list, max_length=12)
    unsupported_claims: list[str] = Field(default_factory=list, max_length=12)
    hallucination_detected: bool
    evaluation_confidence: float = Field(ge=0, le=1)
    reasoning_summary: str = Field(min_length=1, max_length=2000)

    @model_validator(mode="after")
    def validate_groundedness_score(self) -> "JudgeAssessment":
        if self.groundedness_assessable and self.scores.groundedness is None:
            raise ValueError("Assessable groundedness must include a 1–5 score.")
        if not self.groundedness_assessable and self.scores.groundedness is not None:
            raise ValueError("Unassessable groundedness must not include a score.")
        allowed = set(CriterionScores.model_fields)
        if not set(self.criterion_explanations).issubset(allowed):
            raise ValueError("Criterion explanations contain an unknown criterion.")
        return self
