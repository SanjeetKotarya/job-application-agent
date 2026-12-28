from __future__ import annotations

import argparse
import asyncio
import json
import statistics
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from job_agent.evaluation.evaluation_schema import EvaluationConfig, EvaluationInput
from job_agent.evaluation.evaluation_storage import EvaluationStorage
from job_agent.evaluation.evaluator import GoogleJudge

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_DATASET_ID = "job-agent-synthetic-v1"


async def run_benchmark(
    *,
    storage: EvaluationStorage,
    dataset_id: str,
    config: EvaluationConfig,
    repeats: int,
    limit: int | None,
) -> dict[str, Any]:
    dataset = storage.get_dataset(dataset_id)
    if dataset is None:
        raise ValueError(f"Dataset not found: {dataset_id}")
    cases = [case for case in dataset["cases"] if case["test_response"]]
    if limit is not None:
        cases = cases[:limit]
    if not cases:
        raise ValueError("The selected dataset has no cases with a stored response.")

    judge = GoogleJudge()
    scores: list[float] = []
    latencies: list[float] = []
    verdicts: dict[str, int] = {}
    hallucinations = 0
    evaluated = 0
    for case in cases:
        evaluation = EvaluationInput(
            user_query=case["query"],
            source_context=case["source_context"],
            response=case["test_response"],
            profile=case["profile"],
            response_source="dataset",
            expected_characteristics=case["expected_characteristics"],
            expected_failure_conditions=case["expected_failure_conditions"],
        )
        for _ in range(repeats):
            output = await judge.evaluate(evaluation, config)
            scores.append(output.overall_score)
            latencies.append(output.judge_latency_ms)
            verdicts[output.verdict] = verdicts.get(output.verdict, 0) + 1
            hallucinations += int(output.assessment.hallucination_detected)
            evaluated += 1

    return {
        "benchmark_type": "LLM-as-a-Judge synthetic quality benchmark",
        "dataset_id": dataset_id,
        "dataset_name": dataset["name"],
        "evaluated_cases": len(cases),
        "repeats_per_case": repeats,
        "judge_calls": evaluated,
        "evaluation_model": config.evaluation_model,
        "average_overall_score": round(statistics.mean(scores), 2),
        "score_standard_deviation": round(statistics.pstdev(scores), 2),
        "average_judge_latency_ms": round(statistics.mean(latencies), 2),
        "verdict_distribution": verdicts,
        "judge_reported_hallucination_rate": round(hallucinations / evaluated, 4),
        "limitations": [
            "Results measure this judge's assessments, not independently verified assistant quality.",
            "No application-response generation is included.",
            "Repeated evaluations may vary and incur provider charges.",
            "No benchmark has been run automatically; this report is produced only when explicitly invoked.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-id", default=SYNTHETIC_DATASET_ID)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--confirm-custom-data",
        action="store_true",
        help="Required before sending any non-built-in dataset content to the judge.",
    )
    parser.add_argument("--output", type=Path, help="Optional path for JSON output.")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 10:
        parser.error("--repeats must be between 1 and 10")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.dataset_id != SYNTHETIC_DATASET_ID and not args.confirm_custom_data:
        parser.error("Pass --confirm-custom-data to evaluate a custom dataset.")

    load_dotenv(PROJECT_ROOT / "job_agent" / ".env")
    storage = EvaluationStorage(PROJECT_ROOT / ".cache" / "evaluation.sqlite3")
    result = asyncio.run(
        run_benchmark(
            storage=storage,
            dataset_id=args.dataset_id,
            config=storage.get_config(),
            repeats=args.repeats,
            limit=args.limit,
        )
    )
    rendered = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
