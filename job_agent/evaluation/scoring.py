from __future__ import annotations

from .evaluation_schema import EvaluationConfig, JudgeAssessment


def calculate_score(
    assessment: JudgeAssessment,
    config: EvaluationConfig,
) -> tuple[float, str]:
    scores = assessment.scores.model_dump()
    weights = config.weights.model_dump()
    applicable = {
        key: (score, weights[key])
        for key, score in scores.items()
        if score is not None
        and (key != "groundedness" or assessment.groundedness_assessable)
    }
    denominator = sum(weight for _, weight in applicable.values())
    if denominator <= 0:
        raise ValueError("No configured evaluation weights apply to this result.")
    weighted_score = sum(
        float(score) * weight for score, weight in applicable.values()
    ) / denominator
    overall = round(weighted_score * 20, 2)

    thresholds = config.verdict_thresholds
    if overall >= thresholds.excellent:
        verdict = "EXCELLENT"
    elif overall >= thresholds.good:
        verdict = "GOOD"
    elif overall >= thresholds.acceptable:
        verdict = "ACCEPTABLE"
    elif overall >= thresholds.poor:
        verdict = "POOR"
    else:
        verdict = "VERY_POOR"
    return overall, verdict
