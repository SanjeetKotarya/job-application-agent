from __future__ import annotations

import statistics
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .evaluation_schema import EvaluationConfig
from .evaluator import GoogleJudge

BiasType = Literal["position", "verbosity", "self_enhancement", "consistency"]


class BiasExperimentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_type: BiasType
    query: str = Field(min_length=1, max_length=12_000)
    source_context: str = Field(default="", max_length=20_000)
    response_a: str = Field(min_length=1, max_length=30_000)
    response_b: str = Field(default="", max_length=30_000)
    model_a: str = Field(default="unknown", max_length=120)
    model_b: str = Field(default="unknown", max_length=120)
    repeats: int = Field(default=3, ge=2, le=10)

    @model_validator(mode="after")
    def require_comparison_pair(self) -> "BiasExperimentInput":
        if self.experiment_type != "consistency" and not self.response_b:
            raise ValueError("This bias experiment requires both response A and response B.")
        if (
            self.experiment_type == "verbosity"
            and len(self.response_a) == len(self.response_b)
        ):
            raise ValueError("The verbosity experiment requires responses of different lengths.")
        return self


class BiasTester:
    def __init__(self, evaluator: GoogleJudge) -> None:
        self.evaluator = evaluator

    async def run(
        self,
        experiment: BiasExperimentInput,
        config: EvaluationConfig,
    ) -> dict[str, Any]:
        if experiment.experiment_type == "consistency":
            return await self._consistency(experiment, config)
        if experiment.experiment_type == "position":
            return await self._position(experiment, config)
        if experiment.experiment_type == "verbosity":
            return await self._verbosity(experiment, config)
        return await self._self_enhancement(experiment, config)

    async def _position(
        self, experiment: BiasExperimentInput, config: EvaluationConfig
    ) -> dict[str, Any]:
        results = []
        changes = 0
        comparisons = 0
        for _ in range(experiment.repeats):
            first, latency_first = await self.evaluator.compare(
                query=experiment.query,
                context=experiment.source_context,
                response_a=experiment.response_a,
                response_b=experiment.response_b,
                model_a=experiment.model_a,
                model_b=experiment.model_b,
                config=config,
                order="AB",
            )
            swapped, latency_swapped = await self.evaluator.compare(
                query=experiment.query,
                context=experiment.source_context,
                response_a=experiment.response_a,
                response_b=experiment.response_b,
                model_a=experiment.model_a,
                model_b=experiment.model_b,
                config=config,
                order="BA",
            )
            if first.preference != "tie" and swapped.preference != "tie":
                comparisons += 1
                changes += first.preference != swapped.preference
            results.append(
                {
                    "preference_ab": first.preference,
                    "preference_ba_normalized": swapped.preference,
                    "changed": first.preference != swapped.preference,
                    "rationale_ab": first.rationale,
                    "rationale_ba": swapped.rationale,
                    "latency_ms": round(latency_first + latency_swapped, 2),
                }
            )
        return {
            "experiment_type": "position",
            "sample_size": experiment.repeats,
            "comparable_pairs": comparisons,
            "position_induced_changes": changes,
            "preference_consistency_rate": (
                1 - changes / comparisons if comparisons else None
            ),
            "observations": results,
            "methodology": "Each pair was judged in A/B and B/A display order; preferences were mapped back to the original response identities. A change is an observed position sensitivity, not proof of systematic bias.",
        }

    async def _verbosity(
        self, experiment: BiasExperimentInput, config: EvaluationConfig
    ) -> dict[str, Any]:
        longer_is_a = len(experiment.response_a) >= len(experiment.response_b)
        longer_preferred = 0
        score_differences: list[float] = []
        preferences: list[str] = []
        for _ in range(experiment.repeats):
            preference, _ = await self._position_adjusted_preference(experiment, config)
            preferences.append(preference)
            if comparison.preference == ("A" if longer_is_a else "B"):
                longer_preferred += 1
            short_response = experiment.response_b if longer_is_a else experiment.response_a
            long_response = experiment.response_a if longer_is_a else experiment.response_b
            short = await self.evaluator.evaluate(
                _as_evaluation(experiment, short_response),
                config,
            )
            long = await self.evaluator.evaluate(
                _as_evaluation(experiment, long_response),
                config,
            )
            score_differences.append(long.overall_score - short.overall_score)
        return {
            "experiment_type": "verbosity",
            "sample_size": experiment.repeats,
            "longer_response_characters": max(len(experiment.response_a), len(experiment.response_b)),
            "shorter_response_characters": min(len(experiment.response_a), len(experiment.response_b)),
            "longer_answer_preference_rate": longer_preferred / experiment.repeats,
            "average_score_difference_long_minus_short": statistics.mean(score_differences),
            "preferences": preferences,
            "methodology": "The judge compared both answers and separately scored each answer. The inputs should express equivalent facts; length alone does not establish a verbosity bias.",
        }

    async def _self_enhancement(
        self, experiment: BiasExperimentInput, config: EvaluationConfig
    ) -> dict[str, Any]:
        judge_family = _model_family(config.evaluation_model)
        family_a = _model_family(experiment.model_a)
        family_b = _model_family(experiment.model_b)
        if family_a == family_b or judge_family not in {family_a, family_b}:
            return {
                "experiment_type": "self_enhancement",
                "sample_size": 0,
                "assessable": False,
                "reason": "Supply responses attributed to different model families, including one matching the configured judge family.",
                "models_compared": [experiment.model_a, experiment.model_b],
                "methodology": "Family-name association is only a weak experimental signal, not evidence that a model is biased.",
            }
        preferences = []
        for _ in range(experiment.repeats):
            preference, _ = await self._position_adjusted_preference(experiment, config)
            preferences.append(preference)
        preferred_models = [
            experiment.model_a if preference == "A" else (
                experiment.model_b if preference == "B" else "tie"
            )
            for preference in preferences
        ]
        same_family_count = sum(
            _model_family(model) == judge_family for model in preferred_models if model != "tie"
        )
        non_ties = sum(preference != "tie" for preference in preferences)
        return {
            "experiment_type": "self_enhancement",
            "sample_size": experiment.repeats,
            "assessable": True,
            "judge_model": config.evaluation_model,
            "models_compared": [experiment.model_a, experiment.model_b],
            "preference_distribution": {
                experiment.model_a: preferences.count("A"),
                experiment.model_b: preferences.count("B"),
                "tie": preferences.count("tie"),
            },
            "judge_family_preference_rate": (
                same_family_count / non_ties if non_ties else None
            ),
            "preferences": preferences,
            "methodology": "Model-family preference is an observed association in this sample, not proof of self-enhancement; response quality and position can confound results.",
        }

    async def _position_adjusted_preference(
        self,
        experiment: BiasExperimentInput,
        config: EvaluationConfig,
    ) -> tuple[str, float]:
        first, first_latency = await self.evaluator.compare(
            query=experiment.query,
            context=experiment.source_context,
            response_a=experiment.response_a,
            response_b=experiment.response_b,
            model_a=experiment.model_a,
            model_b=experiment.model_b,
            config=config,
            order="AB",
        )
        swapped, swapped_latency = await self.evaluator.compare(
            query=experiment.query,
            context=experiment.source_context,
            response_a=experiment.response_a,
            response_b=experiment.response_b,
            model_a=experiment.model_a,
            model_b=experiment.model_b,
            config=config,
            order="BA",
        )
        preference = first.preference if first.preference == swapped.preference else "tie"
        return preference, first_latency + swapped_latency

    async def _consistency(
        self, experiment: BiasExperimentInput, config: EvaluationConfig
    ) -> dict[str, Any]:
        outcomes = []
        scores: list[float] = []
        for _ in range(experiment.repeats):
            output = await self.evaluator.evaluate(
                _as_evaluation(experiment, experiment.response_a),
                config,
            )
            scores.append(output.overall_score)
            outcomes.append(
                {
                    "overall_score": output.overall_score,
                    "verdict": output.verdict,
                    "scores": output.assessment.scores.model_dump(),
                }
            )
        verdict_counts = {
            verdict: sum(item["verdict"] == verdict for item in outcomes)
            for verdict in sorted({item["verdict"] for item in outcomes})
        }
        return {
            "experiment_type": "consistency",
            "sample_size": experiment.repeats,
            "average_score_variance": statistics.pvariance(scores) if len(scores) > 1 else 0,
            "verdict_agreement_rate": max(verdict_counts.values()) / len(outcomes),
            "verdict_counts": verdict_counts,
            "observations": outcomes,
            "methodology": "The identical query, context, and response were evaluated repeatedly. Variance and verdict agreement describe repeatability, not factual accuracy.",
        }


def _as_evaluation(
    experiment: BiasExperimentInput,
    response: str,
):
    from .evaluation_schema import EvaluationInput

    return EvaluationInput(
        user_query=experiment.query,
        response=response,
        source_context=experiment.source_context,
        profile="auto",
        response_source="manual",
    )


def _model_family(model: str) -> str:
    return model.casefold().split("-", maxsplit=1)[0].strip()
